#include "MatteProcessor.h"
#include "OrtEngine.h"
#include "ofxCore.h"

#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cmath>
#include <dlfcn.h>
#include <iostream>

using namespace aimask;

static cv::Mat makeSyntheticScene(int w, int h) {
    cv::Mat rgb(h, w, CV_32FC3);
    for (int y = 0; y < h; ++y) {
        float fy = static_cast<float>(y) / static_cast<float>(h);
        cv::Vec3f* row = rgb.ptr<cv::Vec3f>(y);
        for (int x = 0; x < w; ++x) {
            if (fy < 0.45f) {
                // Blue sky gradient at top
                row[x] = cv::Vec3f(0.35f + 0.35f * fy, 0.55f + 0.25f * fy, 0.92f);
            } else {
                // Ground plane at bottom
                float g = (fy - 0.45f) / 0.55f;
                row[x] = cv::Vec3f(0.22f + 0.20f * g, 0.32f + 0.15f * g, 0.18f + 0.10f * g);
            }
        }
    }
    // Foreground person-like silhouette in center
    cv::circle(rgb, cv::Point(w / 2, h * 38 / 100), h / 8, cv::Scalar(0.82f, 0.64f, 0.52f), -1, cv::LINE_AA);
    cv::ellipse(rgb, cv::Point(w / 2, h * 72 / 100), cv::Size(w / 7, h / 4), 0.0, 0.0, 360.0,
                cv::Scalar(0.75f, 0.15f, 0.15f), -1, cv::LINE_AA);
    return rgb;
}

int main(int argc, char** argv) {
    const std::string modelsDir = (argc > 1) ? argv[1] : OrtEngine::defaultModelsDir();
    const std::string ofxPath = (argc > 2) ? argv[2] : "";

    std::cout << "Models dir: " << modelsDir << "\n";

    // 1. Verify OFX binary loads cleanly and exports expected symbols
    if (!ofxPath.empty()) {
        void* h = dlopen(ofxPath.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            std::cerr << "FAIL: dlopen(" << ofxPath << "): " << dlerror() << "\n";
            return 1;
        }
        using NumFn = int (*)();
        using GetFn = OfxPlugin* (*)(int);
        auto numFn = reinterpret_cast<NumFn>(dlsym(h, "OfxGetNumberOfPlugins"));
        auto getFn = reinterpret_cast<GetFn>(dlsym(h, "OfxGetPlugin"));
        if (!numFn || !getFn || numFn() != 1) {
            std::cerr << "FAIL: Missing OFX entry points\n";
            return 1;
        }
        OfxPlugin* plug = getFn(0);
        if (!plug || !plug->pluginIdentifier) {
            std::cerr << "FAIL: Invalid OfxPlugin struct\n";
            return 1;
        }
        std::cout << "PASS: OFX bundle loaded -> " << plug->pluginIdentifier
                  << " v" << plug->pluginVersionMajor << "." << plug->pluginVersionMinor << "\n";
        dlclose(h);
    }

    cv::Mat rgb = makeSyntheticScene(640, 360);
    cv::Mat luma(rgb.rows, rgb.cols, CV_32FC1);
    for (int y = 0; y < rgb.rows; ++y) {
        const cv::Vec3f* s = rgb.ptr<cv::Vec3f>(y);
        float* d = luma.ptr<float>(y);
        for (int x = 0; x < rgb.cols; ++x) {
            d[x] = 0.2126f * s[x][0] + 0.7152f * s[x][1] + 0.0722f * s[x][2];
        }
    }

    OrtEngine engine;

    auto runMode = [&](ModelMode mode, const char* label) -> bool {
        ModelConfig cfg;
        cfg.mode = mode;
        cfg.device = ComputeDevice::AutoGPU;
        cfg.modelsDir = modelsDir;
        cfg.depthLongSide = 504;
        cfg.skyToFar = true;

        std::string status;
        if (!engine.ensureLoaded(cfg, status)) {
            std::cerr << "FAIL [" << label << "] load: " << status << "\n";
            return false;
        }
        std::cout << "Loaded [" << label << "]: " << status << "\n";

        auto t0 = std::chrono::steady_clock::now();
        RawInferenceResult r = engine.infer(rgb, cfg);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (!r.ok || r.matte32f.empty()) {
            std::cerr << "FAIL [" << label << "] infer: " << r.error << "\n";
            return false;
        }

        double mn = 0.0, mx = 0.0;
        cv::minMaxLoc(r.matte32f, &mn, &mx);
        cv::Scalar meanVal = cv::mean(r.matte32f);
        if (!std::isfinite(mn) || !std::isfinite(mx) || mn < -1e-4 || mx > 1.0001) {
            std::cerr << "FAIL [" << label << "] invalid range: " << mn << ".." << mx << "\n";
            return false;
        }

        cv::Mat refined = MatteProcessor::refineWithGuide(r.matte32f, luma, 0.6f);
        MatteShapeParams sp;
        sp.nearCut = 0.05f;
        sp.farCut = 0.95f;
        sp.feather = 2.0f;
        cv::Mat shaped = MatteProcessor::shapeMatte(refined, sp);
        double smn = 0.0, smx = 0.0;
        cv::minMaxLoc(shaped, &smn, &smx);

        std::cout << "PASS [" << label << "] provider=" << engine.activeProvider()
                  << " raw=" << r.matte32f.cols << "x" << r.matte32f.rows
                  << " time=" << ms << "ms"
                  << " range=[" << mn << ", " << mx << "] mean=" << meanVal[0]
                  << " shaped=" << shaped.cols << "x" << shaped.rows
                  << " [" << smn << ", " << smx << "]\n";
        return true;
    };

    bool ok1 = runMode(ModelMode::Subject, "Subject/BiRefNet");
    bool ok2 = runMode(ModelMode::Depth,   "Depth/DA3");
    return (ok1 && ok2) ? 0 : 1;
}
