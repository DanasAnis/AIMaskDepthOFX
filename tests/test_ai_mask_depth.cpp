#include "AimaskGL.h"
#include "MatteProcessor.h"
#include "OrtEngine.h"
#include "ofxCore.h"

#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <dlfcn.h>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace aimask;

static cv::Mat makeSyntheticScene(int w, int h, int shiftX = 0) {
    cv::Mat rgb(h, w, CV_32FC3);
    for (int y = 0; y < h; ++y) {
        float fy = static_cast<float>(y) / static_cast<float>(h);
        cv::Vec3f* row = rgb.ptr<cv::Vec3f>(y);
        for (int x = 0; x < w; ++x) {
            if (fy < 0.45f) {
                row[x] = cv::Vec3f(0.35f + 0.35f * fy, 0.55f + 0.25f * fy, 0.92f);
            } else {
                float g = (fy - 0.45f) / 0.55f;
                row[x] = cv::Vec3f(0.22f + 0.20f * g, 0.32f + 0.15f * g, 0.18f + 0.10f * g);
            }
        }
    }
    cv::circle(rgb, cv::Point(w / 2 + shiftX, h * 38 / 100), h / 8, cv::Scalar(0.82f, 0.64f, 0.52f), -1, cv::LINE_AA);
    cv::ellipse(rgb, cv::Point(w / 2 + shiftX, h * 72 / 100), cv::Size(w / 7, h / 4), 0.0, 0.0, 360.0,
                cv::Scalar(0.75f, 0.15f, 0.15f), -1, cv::LINE_AA);
    return rgb;
}

static cv::Mat rgbToLuma(const cv::Mat& rgb) {
    cv::Mat luma(rgb.rows, rgb.cols, CV_32FC1);
    for (int y = 0; y < rgb.rows; ++y) {
        const cv::Vec3f* s = rgb.ptr<cv::Vec3f>(y);
        float* d = luma.ptr<float>(y);
        for (int x = 0; x < rgb.cols; ++x) {
            d[x] = 0.2126f * s[x][0] + 0.7152f * s[x][1] + 0.0722f * s[x][2];
        }
    }
    return luma;
}

static std::vector<float> rgbToOfxFloatRGBA(const cv::Mat& rgb, bool flipY) {
    const int w = rgb.cols, h = rgb.rows;
    std::vector<float> buf(static_cast<size_t>(w) * h * 4, 1.0f);
    for (int y = 0; y < h; ++y) {
        const int dstY = flipY ? (h - 1 - y) : y;
        const cv::Vec3f* sr = rgb.ptr<cv::Vec3f>(y);
        float* dr = buf.data() + static_cast<size_t>(dstY) * w * 4;
        for (int x = 0; x < w; ++x) {
            dr[x * 4 + 0] = sr[x][0];
            dr[x * 4 + 1] = sr[x][1];
            dr[x * 4 + 2] = sr[x][2];
            dr[x * 4 + 3] = 1.0f;
        }
    }
    return buf;
}

static std::vector<float> cpuRenderFloatRGBA(const cv::Mat& rgb, const cv::Mat& luma,
                                             const cv::Mat& rawMatte, const MatteShapeParams& sp,
                                             int outputMode, bool flipY) {
    const int w = rgb.cols, h = rgb.rows;
    cv::Mat refined = MatteProcessor::refineWithGuide(rawMatte, luma, sp.edgeSnap);
    cv::Mat shaped = MatteProcessor::shapeMatte(refined, sp);

    std::vector<float> out(static_cast<size_t>(w) * h * 4, 1.0f);
    for (int ofxY = 0; ofxY < h; ++ofxY) {
        const int matY = flipY ? (h - 1 - ofxY) : ofxY;
        const cv::Vec3f* sr = rgb.ptr<cv::Vec3f>(matY);
        const float* mr = shaped.ptr<float>(matY);
        float* dr = out.data() + static_cast<size_t>(ofxY) * w * 4;
        for (int x = 0; x < w; ++x) {
            float r = sr[x][0], g = sr[x][1], b = sr[x][2], a = 1.0f;
            float m = mr[x];
            if (outputMode == 0) {
                dr[x * 4 + 0] = r * m; dr[x * 4 + 1] = g * m; dr[x * 4 + 2] = b * m; dr[x * 4 + 3] = a * m;
            } else if (outputMode == 1) {
                dr[x * 4 + 0] = r; dr[x * 4 + 1] = g; dr[x * 4 + 2] = b; dr[x * 4 + 3] = a * m;
            } else if (outputMode == 2) {
                dr[x * 4 + 0] = m; dr[x * 4 + 1] = m; dr[x * 4 + 2] = m; dr[x * 4 + 3] = 1.0f;
            } else {
                float tint = m * 0.55f;
                dr[x * 4 + 0] = r * (1.0f - tint) + 1.0f * tint;
                dr[x * 4 + 1] = g * (1.0f - tint) + 0.12f * tint;
                dr[x * 4 + 2] = b * (1.0f - tint) + 0.12f * tint;
                dr[x * 4 + 3] = a;
            }
        }
    }
    return out;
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
    cv::Mat luma = rgbToLuma(rgb);
    OrtEngine engine;

    auto runMode = [&](ModelMode mode, const char* label, cv::Mat& outRaw) -> bool {
        ModelConfig cfg;
        cfg.mode = mode;
        cfg.device = ComputeDevice::AutoGPU;
        cfg.modelsDir = modelsDir;
        cfg.depthLongSide = 504;
        cfg.skyToFar = true;
        cfg.frameIndex = 10;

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
        if (mode == ModelMode::PeopleRvm && mx < 0.05) {
            std::cerr << "FAIL [" << label << "] blank RVM mask (max=" << mx << ")\n";
            return false;
        }

        outRaw = r.matte32f.clone();
        std::cout << "PASS [" << label << "] provider=" << r.provider
                  << " model=" << r.modelName
                  << " raw=" << r.matte32f.cols << "x" << r.matte32f.rows
                  << " time=" << std::fixed << std::setprecision(1) << ms << "ms"
                  << " range=[" << std::setprecision(3) << mn << ", " << mx << "] mean=" << meanVal[0] << "\n";
        return true;
    };

    cv::Mat rawSub, rawDepth, rawRvm;
    bool okSub   = runMode(ModelMode::Subject,   "Subject/BiRefNet", rawSub);
    bool okDepth = runMode(ModelMode::Depth,     "Depth/DA2-DA3",    rawDepth);
    bool okRvm   = runMode(ModelMode::PeopleRvm, "People/RVM",       rawRvm);
    if (!okSub || !okDepth || !okRvm) return 1;

    // 2. Verify Cinema 3-Plane Depth & Video-Motion-Gated Temporal EMA
    {
        cv::Mat cinema = MatteProcessor::simplifyDepthCinemaPlanes(rawDepth);
        double mn = 0, mx = 0;
        cv::minMaxLoc(cinema, &mn, &mx);
        if (!std::isfinite(mn) || !std::isfinite(mx) || mn < -1e-4 || mx > 1.0001) {
            std::cerr << "FAIL [Cinema 3-Plane] invalid range\n";
            return 1;
        }

        MatteCache cache(64);
        uint64_t h1 = MatteProcessor::computeFrameHash(luma);
        cache.put(1, h1, rawDepth);
        cv::Mat got;
        if (!cache.get(1, h1, got) || cache.get(1, h1 ^ 12345ULL, got)) {
            std::cerr << "FAIL [MatteCache] frame hash guard failed\n";
            return 1;
        }
        // Static scene with synthetic depth flicker -> EMA should suppress flicker!
        cv::Mat noisyDepth = cv::min(1.0f, cv::max(0.0f, rawDepth + 0.12f));
        cv::Mat s1 = cache.temporalBlend(1, rawDepth, 0.8f, luma);
        cv::Mat s2 = cache.temporalBlend(2, noisyDepth, 0.8f, luma);
        double diffNoisy = cv::mean(cv::abs(noisyDepth - rawDepth))[0];
        double diffStab  = cv::mean(cv::abs(s2 - s1))[0];
        if (diffStab >= diffNoisy * 0.45) {
            std::cerr << "FAIL [Temporal EMA] static flicker not suppressed (" << diffStab << " vs " << diffNoisy << ")\n";
            return 1;
        }
        // Hard scene cut -> EMA must reset immediately!
        cv::Mat darkLuma(luma.size(), CV_32FC1, cv::Scalar(0.02f));
        cv::Mat cutDepth(rawDepth.size(), CV_32FC1, cv::Scalar(0.95f));
        cv::Mat sCut = cache.temporalBlend(3, cutDepth, 0.8f, darkLuma);
        double diffCut = cv::mean(cv::abs(sCut - cutDepth))[0];
        if (diffCut > 1e-4) {
            std::cerr << "FAIL [Temporal EMA] scene cut did not reset (" << diffCut << ")\n";
            return 1;
        }
        std::cout << "PASS [Cinema3P + TemporalEMA] flicker " << std::setprecision(4) << diffNoisy
                  << " -> " << diffStab << ", scene-cut err=" << diffCut << "\n";
    }

    // 3. Verify GPU (AimaskGL) vs CPU Parity + 4K 16-bit Benchmark!
    if (AimaskGL::instance().isAvailable()) {
        std::cout << "GPU EGL Hardware: " << AimaskGL::instance().gpuName() << "\n";

        auto checkParity = [&](const char* tag, const MatteShapeParams& sp, int outputMode, double tol) -> bool {
            const int w = 640, h = 360;
            std::vector<float> srcRGBA = rgbToOfxFloatRGBA(rgb, true);
            std::vector<float> gpuRGBA(static_cast<size_t>(w) * h * 4, 0.0f);
            std::vector<float> cpuRGBA = cpuRenderFloatRGBA(rgb, luma, rawDepth, sp, outputMode, true);

            bool ok = AimaskGL::instance().renderCpuOffload(
                reinterpret_cast<const uint8_t*>(srcRGBA.data()), w * 16,
                reinterpret_cast<uint8_t*>(gpuRGBA.data()), w * 16,
                PixelDepth::Float32, w, h, true, sp, outputMode, 640,
                [&](const cv::Mat&, const cv::Mat&) { return rawDepth; });
            if (!ok) {
                std::cerr << "FAIL [Parity/" << tag << "] GPU render returned false\n";
                return false;
            }

            double sumAbs = 0.0;
            int nans = 0;
            const size_t total = gpuRGBA.size();
            for (size_t i = 0; i < total; ++i) {
                if (!std::isfinite(gpuRGBA[i])) { ++nans; continue; }
                sumAbs += std::abs(gpuRGBA[i] - cpuRGBA[i]);
            }
            double meanAbs = sumAbs / static_cast<double>(total);
            std::cout << "PASS [Parity/" << tag << "] meanAbs=" << std::setprecision(5) << meanAbs
                      << " nans=" << nans << "\n";
            if (nans > 0 || meanAbs > tol) {
                std::cerr << "FAIL [Parity/" << tag << "] exceeded tolerance " << tol << "\n";
                return false;
            }
            return true;
        };

        MatteShapeParams spFast;
        spFast.nearCut = 0.08f; spFast.farCut = 0.92f; spFast.gamma = 1.25f; spFast.edgeSnap = 0.65f;
        if (!checkParity("Fast-BW", spFast, 2, 0.002)) return 1;
        if (!checkParity("Fast-Premul", spFast, 0, 0.002)) return 1;
        if (!checkParity("Fast-RedOverlay", spFast, 3, 0.002)) return 1;

        MatteShapeParams spShaped = spFast;
        spShaped.choke = -3.0f; spShaped.feather = 4.0f; spShaped.invert = true;
        if (!checkParity("Choke+Feather+Invert", spShaped, 2, 0.004)) return 1;

        // 4. 4K 16-bit (3840x2160 U16) Live Uncached & Cached Slider-Drag Benchmark
        const int W4K = 3840, H4K = 2160;
        cv::Mat rgb4k = makeSyntheticScene(W4K, H4K);
        std::vector<uint16_t> srcU16(static_cast<size_t>(W4K) * H4K * 4);
        std::vector<uint16_t> dstU16(static_cast<size_t>(W4K) * H4K * 4);
        for (int y = 0; y < H4K; ++y) {
            const cv::Vec3f* sr = rgb4k.ptr<cv::Vec3f>(H4K - 1 - y);
            uint16_t* dr = srcU16.data() + static_cast<size_t>(y) * W4K * 4;
            for (int x = 0; x < W4K; ++x) {
                dr[x * 4 + 0] = static_cast<uint16_t>(sr[x][0] * 65535.0f);
                dr[x * 4 + 1] = static_cast<uint16_t>(sr[x][1] * 65535.0f);
                dr[x * 4 + 2] = static_cast<uint16_t>(sr[x][2] * 65535.0f);
                dr[x * 4 + 3] = 65535;
            }
        }

        // Warm-up 1 frame to allocate 4K textures
        GpuTiming gt;
        AimaskGL::instance().renderCpuOffload(
            reinterpret_cast<const uint8_t*>(srcU16.data()), W4K * 8,
            reinterpret_cast<uint8_t*>(dstU16.data()), W4K * 8,
            PixelDepth::Short16, W4K, H4K, true, spFast, 2, 640,
            [&](const cv::Mat&, const cv::Mat&) { return rawDepth; }, &gt);

        // Bench A: 4K U16 Cached Slider-Drag (Fast Path)
        AimaskGL::instance().renderCpuOffload(
            reinterpret_cast<const uint8_t*>(srcU16.data()), W4K * 8,
            reinterpret_cast<uint8_t*>(dstU16.data()), W4K * 8,
            PixelDepth::Short16, W4K, H4K, true, spFast, 2, 640,
            [&](const cv::Mat&, const cv::Mat&) { return rawDepth; }, &gt);
        std::cout << "BENCH [4K U16 Cached Fast] " << std::setprecision(1) << gt.totalMs << "ms ("
                  << (1000.0 / std::max(0.1, gt.totalMs)) << " fps) "
                  << "[up " << gt.upMs << " + AI " << gt.aiMs << " + gpu " << gt.gpuMs << " + rd " << gt.rdMs << "]\n";

        // Bench B: 4K U16 Cached Slider-Drag (Choke=-3 + Feather=4)
        AimaskGL::instance().renderCpuOffload(
            reinterpret_cast<const uint8_t*>(srcU16.data()), W4K * 8,
            reinterpret_cast<uint8_t*>(dstU16.data()), W4K * 8,
            PixelDepth::Short16, W4K, H4K, true, spShaped, 0, 640,
            [&](const cv::Mat&, const cv::Mat&) { return rawDepth; }, &gt);
        std::cout << "BENCH [4K U16 Cached Choke+Feather] " << std::setprecision(1) << gt.totalMs << "ms ("
                  << (1000.0 / std::max(0.1, gt.totalMs)) << " fps) "
                  << "[up " << gt.upMs << " + AI " << gt.aiMs << " + gpu " << gt.gpuMs << " + rd " << gt.rdMs << "]\n";

        // Bench C: 4K U16 Live Uncached (People RVM Video)
        ModelConfig rvmCfg;
        rvmCfg.mode = ModelMode::PeopleRvm;
        rvmCfg.device = ComputeDevice::AutoGPU;
        rvmCfg.modelsDir = modelsDir;
        rvmCfg.depthLongSide = 384;
        rvmCfg.frameIndex = 100;
        AimaskGL::instance().renderCpuOffload(
            reinterpret_cast<const uint8_t*>(srcU16.data()), W4K * 8,
            reinterpret_cast<uint8_t*>(dstU16.data()), W4K * 8,
            PixelDepth::Short16, W4K, H4K, true, spFast, 0, 640,
            [&](const cv::Mat& tinyRgb, const cv::Mat&) { return engine.infer(tinyRgb, rvmCfg).matte32f; }, &gt);
        std::cout << "BENCH [4K U16 Uncached RVM 384px] " << std::setprecision(1) << gt.totalMs << "ms ("
                  << (1000.0 / std::max(0.1, gt.totalMs)) << " fps) "
                  << "[up " << gt.upMs << " + AI " << gt.aiMs << " + gpu " << gt.gpuMs << " + rd " << gt.rdMs << "]\n";

        // Bench D: 4K U16 Live Uncached (3D Depth DA2 Small Balanced)
        ModelConfig dCfg;
        dCfg.mode = ModelMode::Depth;
        dCfg.device = ComputeDevice::AutoGPU;
        dCfg.modelsDir = modelsDir;
        dCfg.depthLongSide = 504;
        dCfg.frameIndex = 100;
        AimaskGL::instance().renderCpuOffload(
            reinterpret_cast<const uint8_t*>(srcU16.data()), W4K * 8,
            reinterpret_cast<uint8_t*>(dstU16.data()), W4K * 8,
            PixelDepth::Short16, W4K, H4K, true, spFast, 2, 640,
            [&](const cv::Mat& tinyRgb, const cv::Mat&) { return engine.infer(tinyRgb, dCfg).matte32f; }, &gt);
        std::cout << "BENCH [4K U16 Uncached Depth 504px] " << std::setprecision(1) << gt.totalMs << "ms ("
                  << (1000.0 / std::max(0.1, gt.totalMs)) << " fps) "
                  << "[up " << gt.upMs << " + AI " << gt.aiMs << " + gpu " << gt.gpuMs << " + rd " << gt.rdMs << "]\n";
    } else {
        std::cout << "INFO: Headless hardware EGL not available in this environment; skipped GPU tests.\n";
    }

    return 0;
}
