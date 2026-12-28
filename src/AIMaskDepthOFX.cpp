#include "AimaskGL.h"
#include "MatteProcessor.h"
#include "OrtEngine.h"

#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxParam.h"
#include "ofxProperty.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

using namespace aimask;

constexpr const char* kPluginName       = "AI Mask & Depth";
constexpr const char* kPluginShortName  = "AIMaskDepth";
constexpr const char* kPluginLongName   = "AI Mask & Depth (GPU + Local ONNX)";
constexpr const char* kPluginGrouping   = "Key";
constexpr const char* kPluginIdentifier = "com.aimaskdepth.StandaloneONNX";
constexpr int kPluginVersionMajor       = 2;
constexpr int kPluginVersionMinor       = 0;

// Parameter names (existing names preserved 100% for backwards compatibility!)
constexpr const char* kParamMode            = "aiMode";
constexpr const char* kParamOutputMode      = "outputMode";
constexpr const char* kParamDevice          = "computeDevice";
constexpr const char* kParamDepthModel      = "depthModel";
constexpr const char* kParamDepthQuality    = "depthQuality";
constexpr const char* kParamModelsDir       = "modelsDir";
constexpr const char* kParamBrowseDirBtn    = "browseDirBtn";
constexpr const char* kParamCustomModel     = "customModelFile";
constexpr const char* kParamBrowseFileBtn   = "browseFileBtn";
constexpr const char* kParamClearCustomBtn  = "clearCustomBtn";
constexpr const char* kParamReloadBtn       = "reloadModelBtn";
constexpr const char* kParamClearCacheBtn   = "clearCacheBtn";
constexpr const char* kParamStatus          = "statusMsg";

constexpr const char* kParamNearCut         = "nearCut";
constexpr const char* kParamFarCut          = "farCut";
constexpr const char* kParamMatteGamma      = "matteGamma";
constexpr const char* kParamEdgeSnap        = "edgeSnap";
constexpr const char* kParamEdgeChoke       = "edgeChoke";
constexpr const char* kParamEdgeFeather     = "edgeFeather";
constexpr const char* kParamTemporalSmooth  = "temporalSmooth";
constexpr const char* kParamCinemaPlanes    = "cinemaPlanes";
constexpr const char* kParamSkyToFar        = "skyToFar";
constexpr const char* kParamInvertMatte     = "invertMatte";
constexpr const char* kParamFlipInputY      = "flipInputY";
constexpr const char* kParamRefreshRev      = "refreshRev";

// Host suites
static OfxHost*               gHost        = nullptr;
static OfxImageEffectSuiteV1* gEffectSuite = nullptr;
static OfxPropertySuiteV1*    gPropSuite   = nullptr;
static OfxParameterSuiteV1*   gParamSuite  = nullptr;

// Shared process-wide ONNX engine (immortal singleton: prevents WebGPU/Dawn teardown
// crashes when Lightworks exits or unloads shared libraries alongside Kinema!)
static OrtEngine& sharedEngine() {
    static OrtEngine* engine = new OrtEngine();
    return *engine;
}

struct InstanceData {
    MatteCache cache{600};
    std::mutex statusMtx;
    std::string lastStatus = "Ready (GPU + Local ONNX)";
};

InstanceData* getInstanceData(OfxImageEffectHandle instance) {
    OfxPropertySetHandle props = nullptr;
    if (gEffectSuite->getPropertySet(instance, &props) != kOfxStatOK || !props) return nullptr;
    void* ptr = nullptr;
    gPropSuite->propGetPointer(props, kOfxPropInstanceData, 0, &ptr);
    return static_cast<InstanceData*>(ptr);
}

int getIntParam(OfxParamSetHandle pSet, const char* name, double time, int defVal) {
    OfxParamHandle h = nullptr;
    if (gParamSuite->paramGetHandle(pSet, name, &h, nullptr) != kOfxStatOK || !h) return defVal;
    int v = defVal;
    if (gParamSuite->paramGetValueAtTime(h, time, &v) != kOfxStatOK) {
        gParamSuite->paramGetValue(h, &v);
    }
    return v;
}

double getDoubleParam(OfxParamSetHandle pSet, const char* name, double time, double defVal) {
    OfxParamHandle h = nullptr;
    if (gParamSuite->paramGetHandle(pSet, name, &h, nullptr) != kOfxStatOK || !h) return defVal;
    double v = defVal;
    if (gParamSuite->paramGetValueAtTime(h, time, &v) != kOfxStatOK) {
        gParamSuite->paramGetValue(h, &v);
    }
    return v;
}

std::string getStringParam(OfxParamSetHandle pSet, const char* name) {
    OfxParamHandle h = nullptr;
    if (gParamSuite->paramGetHandle(pSet, name, &h, nullptr) != kOfxStatOK || !h) return {};
    char* s = nullptr;
    if (gParamSuite->paramGetValue(h, &s) == kOfxStatOK && s) {
        return std::string(s);
    }
    return {};
}

void setStringParam(OfxParamSetHandle pSet, const char* name, const std::string& val) {
    OfxParamHandle h = nullptr;
    if (gParamSuite->paramGetHandle(pSet, name, &h, nullptr) == kOfxStatOK && h) {
        gParamSuite->paramSetValue(h, val.c_str());
    }
}

void bumpRefreshParam(OfxParamSetHandle pSet) {
    OfxParamHandle h = nullptr;
    if (gParamSuite->paramGetHandle(pSet, kParamRefreshRev, &h, nullptr) == kOfxStatOK && h) {
        int rev = 0;
        gParamSuite->paramGetValue(h, &rev);
        gParamSuite->paramSetValue(h, rev + 1);
    }
}

// Launch native Linux folder or .onnx file picker safely via fork/exec (no shell invocation).
std::string runLinuxPicker(bool pickDirectory, const std::string& startDir) {
    auto execTool = [](const std::vector<std::string>& args) -> std::pair<bool, std::string> {
        int pipefd[2];
        if (pipe(pipefd) != 0) return {false, {}};

        pid_t pid = fork();
        if (pid < 0) {
            close(pipefd[0]);
            close(pipefd[1]);
            return {false, {}};
        }
        if (pid == 0) {
            close(pipefd[0]);
            dup2(pipefd[1], STDOUT_FILENO);
            close(pipefd[1]);
            FILE* devnull = std::fopen("/dev/null", "w");
            if (devnull) {
                dup2(fileno(devnull), STDERR_FILENO);
                std::fclose(devnull);
            }
            std::vector<char*> argv;
            argv.reserve(args.size() + 1);
            for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
            argv.push_back(nullptr);
            execvp(argv[0], argv.data());
            _exit(127);
        }

        close(pipefd[1]);
        std::string out;
        char buf[512];
        ssize_t n = 0;
        while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
            out.append(buf, static_cast<size_t>(n));
        }
        close(pipefd[0]);

        int status = 0;
        waitpid(pid, &status, 0);
        if (!WIFEXITED(status)) return {false, {}};
        int code = WEXITSTATUS(status);
        if (code == 127) return {false, {}};

        while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
        return {true, (code == 0) ? out : std::string{}};
    };

    std::string init = startDir;
    if (init.empty()) {
        const char* home = std::getenv("HOME");
        init = (home && *home) ? std::string(home) : std::string("/");
    }

    if (pickDirectory) {
        auto r1 = execTool({"kdialog", "--title", "Select AI Models Folder", "--getexistingdirectory", init});
        if (r1.first) return r1.second;
        auto r2 = execTool({"zenity", "--file-selection", "--directory", "--title=Select AI Models Folder",
                            "--filename=" + init + "/"});
        if (r2.first) return r2.second;
    } else {
        auto r1 = execTool({"kdialog", "--title", "Select ONNX Model (.onnx)", "--getopenfilename", init,
                            "ONNX Models (*.onnx)"});
        if (r1.first) return r1.second;
        auto r2 = execTool({"zenity", "--file-selection", "--title=Select ONNX Model (.onnx)",
                            "--file-filter=ONNX Models (*.onnx) | *.onnx",
                            "--filename=" + init + "/"});
        if (r2.first) return r2.second;
    }
    return {};
}

ModelConfig readModelConfig(OfxParamSetHandle pSet, double time) {
    ModelConfig cfg;
    const int modeIdx = getIntParam(pSet, kParamMode, time, 0);
    if (modeIdx == 1) cfg.mode = ModelMode::Depth;
    else if (modeIdx == 2) cfg.mode = ModelMode::PeopleRvm;
    else cfg.mode = ModelMode::Subject;

    const int devIdx = getIntParam(pSet, kParamDevice, time, 0);
    if (devIdx == 1) cfg.device = ComputeDevice::CpuOnly;
    else if (devIdx == 2) cfg.device = ComputeDevice::WebGpuOnly;
    else cfg.device = ComputeDevice::AutoGPU;

    cfg.modelsDir = getStringParam(pSet, kParamModelsDir);
    cfg.customModelFile = getStringParam(pSet, kParamCustomModel);

    const int qual = getIntParam(pSet, kParamDepthQuality, time, 1);
    if (qual == 0) cfg.depthLongSide = 364;
    else if (qual == 2) cfg.depthLongSide = 644;
    else cfg.depthLongSide = 504;

    cfg.preferAccurateDepth = (getIntParam(pSet, kParamDepthModel, time, 0) == 1);
    cfg.skyToFar = (getIntParam(pSet, kParamSkyToFar, time, 1) != 0);
    cfg.frameIndex = static_cast<int>(std::lround(time));
    return cfg;
}

std::string buildCacheSignature(const ModelConfig& cfg, const std::string& resolvedPath) {
    std::ostringstream oss;
    oss << static_cast<int>(cfg.mode) << "|"
        << resolvedPath << "|"
        << cfg.depthLongSide << "|"
        << (cfg.skyToFar ? 1 : 0);
    return oss.str();
}

PixelDepth parsePixelDepth(const char* depthStr) {
    if (!depthStr) return PixelDepth::Unknown;
    if (std::strcmp(depthStr, kOfxBitDepthFloat) == 0) return PixelDepth::Float32;
    if (std::strcmp(depthStr, kOfxBitDepthShort) == 0) return PixelDepth::Short16;
    if (std::strcmp(depthStr, kOfxBitDepthByte) == 0)  return PixelDepth::Byte8;
    return PixelDepth::Unknown;
}

const char* depthTag(PixelDepth d) {
    if (d == PixelDepth::Float32) return "F32";
    if (d == PixelDepth::Short16) return "U16";
    if (d == PixelDepth::Byte8)   return "U8";
    return "?";
}

inline const uint8_t* ofxRowPtr(const uint8_t* base, int rowIdx, int rowBytes) {
    return base + static_cast<ptrdiff_t>(rowIdx) * static_cast<ptrdiff_t>(rowBytes);
}
inline uint8_t* ofxRowPtr(uint8_t* base, int rowIdx, int rowBytes) {
    return base + static_cast<ptrdiff_t>(rowIdx) * static_cast<ptrdiff_t>(rowBytes);
}

// CPU fallback: convert OpenFX RGBA image to top-down RGB CV_32FC3 [0..1] + Luma CV_32FC1 [0..1]
void extractRgbAndLuma(const uint8_t* srcData, int srcRowBytes, PixelDepth depth,
                       int w, int h, bool flipY, cv::Mat& outRgb32f, cv::Mat& outLuma32f) {
    outRgb32f.create(h, w, CV_32FC3);
    outLuma32f.create(h, w, CV_32FC1);

    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const int srcY = flipY ? (h - 1 - y) : y;
            const uint8_t* sRow = ofxRowPtr(srcData, srcY, srcRowBytes);
            cv::Vec3f* rgbRow = outRgb32f.ptr<cv::Vec3f>(y);
            float* lumRow = outLuma32f.ptr<float>(y);

            if (depth == PixelDepth::Float32) {
                const float* pf = reinterpret_cast<const float*>(sRow);
                for (int x = 0; x < w; ++x) {
                    float r = std::max(0.0f, std::min(1.0f, pf[x * 4 + 0]));
                    float g = std::max(0.0f, std::min(1.0f, pf[x * 4 + 1]));
                    float b = std::max(0.0f, std::min(1.0f, pf[x * 4 + 2]));
                    rgbRow[x] = cv::Vec3f(r, g, b);
                    lumRow[x] = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                }
            } else if (depth == PixelDepth::Short16) {
                const uint16_t* ps = reinterpret_cast<const uint16_t*>(sRow);
                constexpr float inv = 1.0f / 65535.0f;
                for (int x = 0; x < w; ++x) {
                    float r = ps[x * 4 + 0] * inv;
                    float g = ps[x * 4 + 1] * inv;
                    float b = ps[x * 4 + 2] * inv;
                    rgbRow[x] = cv::Vec3f(r, g, b);
                    lumRow[x] = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                }
            } else {
                constexpr float inv = 1.0f / 255.0f;
                for (int x = 0; x < w; ++x) {
                    float r = sRow[x * 4 + 0] * inv;
                    float g = sRow[x * 4 + 1] * inv;
                    float b = sRow[x * 4 + 2] * inv;
                    rgbRow[x] = cv::Vec3f(r, g, b);
                    lumRow[x] = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                }
            }
        }
    });
}

void writeOutputFrame(const uint8_t* srcData, int srcRowBytes,
                      uint8_t* dstData, int dstRowBytes, PixelDepth depth,
                      int w, int h, bool flipY, const cv::Mat& matte32f, int outputMode) {
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int ofxY = range.start; ofxY < range.end; ++ofxY) {
            const int matY = flipY ? (h - 1 - ofxY) : ofxY;
            const uint8_t* sRow = ofxRowPtr(srcData, ofxY, srcRowBytes);
            uint8_t* dRow = ofxRowPtr(dstData, ofxY, dstRowBytes);
            const float* mRow = matte32f.empty() ? nullptr : matte32f.ptr<float>(matY);

            if (outputMode == 4 || !mRow) {
                const size_t copyBytes = static_cast<size_t>(w) * 4 *
                    ((depth == PixelDepth::Float32) ? 4 : (depth == PixelDepth::Short16 ? 2 : 1));
                std::memcpy(dRow, sRow, copyBytes);
                continue;
            }

            if (depth == PixelDepth::Float32) {
                const float* sp = reinterpret_cast<const float*>(sRow);
                float* dp = reinterpret_cast<float*>(dRow);
                for (int x = 0; x < w; ++x) {
                    const float r = sp[x * 4 + 0];
                    const float g = sp[x * 4 + 1];
                    const float b = sp[x * 4 + 2];
                    const float a = sp[x * 4 + 3];
                    const float m = mRow[x];
                    if (outputMode == 0) {
                        dp[x * 4 + 0] = r * m;
                        dp[x * 4 + 1] = g * m;
                        dp[x * 4 + 2] = b * m;
                        dp[x * 4 + 3] = a * m;
                    } else if (outputMode == 1) {
                        dp[x * 4 + 0] = r;
                        dp[x * 4 + 1] = g;
                        dp[x * 4 + 2] = b;
                        dp[x * 4 + 3] = a * m;
                    } else if (outputMode == 2) {
                        dp[x * 4 + 0] = m;
                        dp[x * 4 + 1] = m;
                        dp[x * 4 + 2] = m;
                        dp[x * 4 + 3] = 1.0f;
                    } else {
                        const float tint = m * 0.55f;
                        dp[x * 4 + 0] = r * (1.0f - tint) + 1.0f * tint;
                        dp[x * 4 + 1] = g * (1.0f - tint) + 0.12f * tint;
                        dp[x * 4 + 2] = b * (1.0f - tint) + 0.12f * tint;
                        dp[x * 4 + 3] = a;
                    }
                }
            } else if (depth == PixelDepth::Short16) {
                const uint16_t* sp = reinterpret_cast<const uint16_t*>(sRow);
                uint16_t* dp = reinterpret_cast<uint16_t*>(dRow);
                auto toU16 = [](float v) -> uint16_t {
                    return static_cast<uint16_t>(std::max(0.0f, std::min(1.0f, v)) * 65535.0f + 0.5f);
                };
                constexpr float inv = 1.0f / 65535.0f;
                for (int x = 0; x < w; ++x) {
                    const float r = sp[x * 4 + 0] * inv;
                    const float g = sp[x * 4 + 1] * inv;
                    const float b = sp[x * 4 + 2] * inv;
                    const float a = sp[x * 4 + 3] * inv;
                    const float m = mRow[x];
                    if (outputMode == 0) {
                        dp[x * 4 + 0] = toU16(r * m);
                        dp[x * 4 + 1] = toU16(g * m);
                        dp[x * 4 + 2] = toU16(b * m);
                        dp[x * 4 + 3] = toU16(a * m);
                    } else if (outputMode == 1) {
                        dp[x * 4 + 0] = sp[x * 4 + 0];
                        dp[x * 4 + 1] = sp[x * 4 + 1];
                        dp[x * 4 + 2] = sp[x * 4 + 2];
                        dp[x * 4 + 3] = toU16(a * m);
                    } else if (outputMode == 2) {
                        uint16_t mv = toU16(m);
                        dp[x * 4 + 0] = mv;
                        dp[x * 4 + 1] = mv;
                        dp[x * 4 + 2] = mv;
                        dp[x * 4 + 3] = 65535;
                    } else {
                        const float tint = m * 0.55f;
                        dp[x * 4 + 0] = toU16(r * (1.0f - tint) + 1.0f * tint);
                        dp[x * 4 + 1] = toU16(g * (1.0f - tint) + 0.12f * tint);
                        dp[x * 4 + 2] = toU16(b * (1.0f - tint) + 0.12f * tint);
                        dp[x * 4 + 3] = sp[x * 4 + 3];
                    }
                }
            } else {
                auto toU8 = [](float v) -> uint8_t {
                    return static_cast<uint8_t>(std::max(0.0f, std::min(1.0f, v)) * 255.0f + 0.5f);
                };
                constexpr float inv = 1.0f / 255.0f;
                for (int x = 0; x < w; ++x) {
                    const float r = sRow[x * 4 + 0] * inv;
                    const float g = sRow[x * 4 + 1] * inv;
                    const float b = sRow[x * 4 + 2] * inv;
                    const float a = sRow[x * 4 + 3] * inv;
                    const float m = mRow[x];
                    if (outputMode == 0) {
                        dRow[x * 4 + 0] = toU8(r * m);
                        dRow[x * 4 + 1] = toU8(g * m);
                        dRow[x * 4 + 2] = toU8(b * m);
                        dRow[x * 4 + 3] = toU8(a * m);
                    } else if (outputMode == 1) {
                        dRow[x * 4 + 0] = sRow[x * 4 + 0];
                        dRow[x * 4 + 1] = sRow[x * 4 + 1];
                        dRow[x * 4 + 2] = sRow[x * 4 + 2];
                        dRow[x * 4 + 3] = toU8(a * m);
                    } else if (outputMode == 2) {
                        uint8_t mv = toU8(m);
                        dRow[x * 4 + 0] = mv;
                        dRow[x * 4 + 1] = mv;
                        dRow[x * 4 + 2] = mv;
                        dRow[x * 4 + 3] = 255;
                    } else {
                        const float tint = m * 0.55f;
                        dRow[x * 4 + 0] = toU8(r * (1.0f - tint) + 1.0f * tint);
                        dRow[x * 4 + 1] = toU8(g * (1.0f - tint) + 0.12f * tint);
                        dRow[x * 4 + 2] = toU8(b * (1.0f - tint) + 0.12f * tint);
                        dRow[x * 4 + 3] = sRow[x * 4 + 3];
                    }
                }
            }
        }
    });
}

// --- OpenFX Actions ---

OfxStatus actionLoad() {
    if (!gHost || !gHost->fetchSuite) return kOfxStatErrMissingHostFeature;
    gEffectSuite = reinterpret_cast<OfxImageEffectSuiteV1*>(
        const_cast<void*>(gHost->fetchSuite(gHost->host, kOfxImageEffectSuite, 1)));
    gPropSuite = reinterpret_cast<OfxPropertySuiteV1*>(
        const_cast<void*>(gHost->fetchSuite(gHost->host, kOfxPropertySuite, 1)));
    gParamSuite = reinterpret_cast<OfxParameterSuiteV1*>(
        const_cast<void*>(gHost->fetchSuite(gHost->host, kOfxParameterSuite, 1)));
    return (gEffectSuite && gPropSuite && gParamSuite) ? kOfxStatOK : kOfxStatErrMissingHostFeature;
}

OfxStatus actionDescribe(OfxImageEffectHandle effect) {
    OfxPropertySetHandle props = nullptr;
    gEffectSuite->getPropertySet(effect, &props);

    gPropSuite->propSetString(props, kOfxPropLabel, 0, kPluginName);
    gPropSuite->propSetString(props, kOfxPropShortLabel, 0, kPluginShortName);
    gPropSuite->propSetString(props, kOfxPropLongLabel, 0, kPluginLongName);
    gPropSuite->propSetString(props, kOfxPropPluginDescription, 0,
        "GPU-accelerated standalone ONNX AI People Video Matting (RVM), Subject Cutout (BiRefNet/RMBG), "
        "and flicker-free 3D Depth Map (Depth Anything V2/DA3) with GPU Guided Filter and Cinema 3-Plane depth.");
    gPropSuite->propSetString(props, kOfxImageEffectPluginPropGrouping, 0, kPluginGrouping);

    gPropSuite->propSetString(props, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextFilter);

    gPropSuite->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
    gPropSuite->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 1, kOfxBitDepthShort);
    gPropSuite->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 2, kOfxBitDepthByte);

    gPropSuite->propSetInt(props, kOfxImageEffectPluginPropSingleInstance, 0, 0);
    gPropSuite->propSetInt(props, kOfxImageEffectPluginPropHostFrameThreading, 0, 0);
    gPropSuite->propSetInt(props, kOfxImageEffectPropSupportsMultiResolution, 0, 0);
    gPropSuite->propSetInt(props, kOfxImageEffectPropSupportsMultipleClipPARs, 0, 0);
    gPropSuite->propSetInt(props, kOfxImageEffectPropSupportsTiles, 0, 0);
    gPropSuite->propSetInt(props, kOfxImageEffectPropTemporalClipAccess, 0, 0);
    gPropSuite->propSetString(props, kOfxImageEffectPluginRenderThreadSafety, 0, kOfxImageEffectRenderInstanceSafe);
    return kOfxStatOK;
}

OfxStatus actionDescribeInContext(OfxImageEffectHandle effect, OfxPropertySetHandle /*inArgs*/) {
    OfxPropertySetHandle srcProps = nullptr, dstProps = nullptr;
    gEffectSuite->clipDefine(effect, kOfxImageEffectSimpleSourceClipName, &srcProps);
    gPropSuite->propSetString(srcProps, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    gPropSuite->propSetInt(srcProps, kOfxImageEffectPropSupportsTiles, 0, 0);

    gEffectSuite->clipDefine(effect, kOfxImageEffectOutputClipName, &dstProps);
    gPropSuite->propSetString(dstProps, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    gPropSuite->propSetInt(dstProps, kOfxImageEffectPropSupportsTiles, 0, 0);

    OfxParamSetHandle pSet = nullptr;
    gEffectSuite->getParamSet(effect, &pSet);

    auto defineGroup = [&](const char* name, const char* label, bool openByDef, const char* hint) {
        OfxPropertySetHandle gp = nullptr;
        gParamSuite->paramDefine(pSet, kOfxParamTypeGroup, name, &gp);
        gPropSuite->propSetString(gp, kOfxPropLabel, 0, label);
        if (hint) gPropSuite->propSetString(gp, kOfxParamPropHint, 0, hint);
        gPropSuite->propSetInt(gp, kOfxParamPropGroupOpen, 0, openByDef ? 1 : 0);
    };

    auto defineDouble = [&](const char* name, const char* label, const char* hint,
                            double defVal, double minVal, double maxVal,
                            double dispMin, double dispMax, bool animates, const char* parent = nullptr) {
        OfxPropertySetHandle p = nullptr;
        gParamSuite->paramDefine(pSet, kOfxParamTypeDouble, name, &p);
        gPropSuite->propSetString(p, kOfxPropLabel, 0, label);
        gPropSuite->propSetString(p, kOfxParamPropHint, 0, hint);
        gPropSuite->propSetDouble(p, kOfxParamPropDefault, 0, defVal);
        gPropSuite->propSetDouble(p, kOfxParamPropMin, 0, minVal);
        gPropSuite->propSetDouble(p, kOfxParamPropMax, 0, maxVal);
        gPropSuite->propSetDouble(p, kOfxParamPropDisplayMin, 0, dispMin);
        gPropSuite->propSetDouble(p, kOfxParamPropDisplayMax, 0, dispMax);
        gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, animates ? 1 : 0);
        if (parent) gPropSuite->propSetString(p, kOfxParamPropParent, 0, parent);
    };

    auto defineBool = [&](const char* name, const char* label, const char* hint, int defVal, const char* parent = nullptr) {
        OfxPropertySetHandle p = nullptr;
        gParamSuite->paramDefine(pSet, kOfxParamTypeBoolean, name, &p);
        gPropSuite->propSetString(p, kOfxPropLabel, 0, label);
        gPropSuite->propSetString(p, kOfxParamPropHint, 0, hint);
        gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, defVal);
        gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
        if (parent) gPropSuite->propSetString(p, kOfxParamPropParent, 0, parent);
    };

    OfxPropertySetHandle p = nullptr;
    constexpr const char* kGrpMatte = "grpMatte";
    constexpr const char* kGrpAI    = "grpAICache";

    // --- 0. Live Status Telemetry (top-level, non-persistent, zero re-render trigger) ---
    const std::string defDir = OrtEngine::defaultModelsDir();
    gParamSuite->paramDefine(pSet, kOfxParamTypeString, kParamStatus, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Engine Status");
    gPropSuite->propSetString(p, kOfxParamPropDefault, 0,
        defDir.empty() ? "Select Models folder in AI & Cache" : "Ready (GPU + Local ONNX)");
    gPropSuite->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsSingleLine);
    gPropSuite->propSetInt(p, kOfxParamPropEnabled, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropPersistant, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);

    // --- 1. Mode & Output ---
    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamMode, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Mode");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Subject (BiRefNet/RMBG), 3D Depth (DA2 Small / DA3), or fast recurrent People (RVM Video)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "Subject (BiRefNet)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "3D Depth (DA2/DA3)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 2, "People (RVM Video)");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamOutputMode, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Output");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Use RGBA Cutout for direct compositing, or B&W Matte to feed Lightworks Masked Blend");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "RGBA Premultiplied");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "RGBA Straight");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 2, "B&W Matte");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 3, "Red Overlay");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 4, "Pass-Through");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 2);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    // --- 2. Matte & Depth Refinement (all nested labels <= 11 chars for Lightworks!) ---
    defineGroup(kGrpMatte, "Matte", true, "Cutoff, gamma, edge snapping, choke, feather & temporal smoothing");
    defineDouble(kParamNearCut, "Near Cut",
                 "Matte/depth values below this become pure black (0.0)",
                 0.0, 0.0, 0.98, 0.0, 1.0, true, kGrpMatte);
    defineDouble(kParamFarCut, "Far Cut",
                 "Matte/depth values above this become pure white (1.0)",
                 1.0, 0.02, 1.0, 0.0, 1.0, true, kGrpMatte);
    defineDouble(kParamMatteGamma, "Gamma",
                 "Adjust midtone falloff of the depth or subject matte",
                 1.0, 0.2, 4.0, 0.25, 3.0, true, kGrpMatte);
    defineDouble(kParamEdgeSnap, "Edge Snap",
                 "GPU Fast Guided Filter snapping AI matte edges cleanly to full-res video",
                 0.60, 0.0, 1.0, 0.0, 1.0, false, kGrpMatte);
    defineDouble(kParamEdgeChoke, "Choke",
                 "Negative shrinks matte inward; positive expands matte outward (px)",
                 0.0, -20.0, 20.0, -10.0, 10.0, true, kGrpMatte);
    defineDouble(kParamEdgeFeather, "Feather",
                 "Soft Gaussian feather applied to matte edges (px)",
                 0.0, 0.0, 40.0, 0.0, 20.0, true, kGrpMatte);
    defineDouble(kParamTemporalSmooth, "Temporal",
                 "Video-motion-gated EMA stabilizer (locks static areas, instant update on motion & scene cuts)",
                 0.45, 0.0, 1.0, 0.0, 1.0, false, kGrpMatte);
    defineBool(kParamCinemaPlanes, "Cinema 3P",
               "In 3D Depth mode, keep foreground subject crisp while smoothing noisy background & floor", 0, kGrpMatte);
    defineBool(kParamSkyToFar, "Sky Far",
               "In Depth Anything 3 mode, blend detected sky cleanly to white (1.0)", 1, kGrpMatte);
    defineBool(kParamInvertMatte, "Invert",
               "Flip matte black/white", 0, kGrpMatte);

    // --- 3. Model Location & Compute (all nested labels <= 11 chars!) ---
    defineGroup(kGrpAI, "AI & Cache", false, "Models folder, GPU backend, AI quality & cache");
    gParamSuite->paramDefine(pSet, kOfxParamTypeString, kParamModelsDir, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Models");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Directory containing .onnx models (auto-scans up to 2 subfolder levels)");
    gPropSuite->propSetString(p, kOfxParamPropDefault, 0, defDir.c_str());
    gPropSuite->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsDirectoryPath);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gPropSuite->propSetString(p, kOfxParamPropParent, 0, kGrpAI);

    gParamSuite->paramDefine(pSet, kOfxParamTypePushButton, kParamBrowseDirBtn, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Browse Models...");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Open folder picker to choose where your .onnx AI models are stored");
    gPropSuite->propSetString(p, kOfxParamPropParent, 0, kGrpAI);

    gParamSuite->paramDefine(pSet, kOfxParamTypeString, kParamCustomModel, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Custom ONNX");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Override auto-detection by pointing directly to a specific .onnx file");
    gPropSuite->propSetString(p, kOfxParamPropDefault, 0, "");
    gPropSuite->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsFilePath);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gPropSuite->propSetString(p, kOfxParamPropParent, 0, kGrpAI);

    gParamSuite->paramDefine(pSet, kOfxParamTypePushButton, kParamBrowseFileBtn, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Browse Model...");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Pick a specific .onnx model file directly");
    gPropSuite->propSetString(p, kOfxParamPropParent, 0, kGrpAI);

    gParamSuite->paramDefine(pSet, kOfxParamTypePushButton, kParamClearCustomBtn, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Auto-Detect");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Clear the custom .onnx file override and auto-detect from Models Folder");
    gPropSuite->propSetString(p, kOfxParamPropParent, 0, kGrpAI);

    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamDevice, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Backend");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "Auto (GPU -> CPU)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "CPU");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 2, "WebGPU -> CPU");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gPropSuite->propSetString(p, kOfxParamPropParent, 0, kGrpAI);

    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamDepthModel, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Depth AI");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Fast (DA2 Small, 30+ fps) vs High Accuracy (DA3 Metric Large + Sky)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "Auto Fast (DA2 Small)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "Accurate (DA3 Large)");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gPropSuite->propSetString(p, kOfxParamPropParent, 0, kGrpAI);

    gParamSuite->paramDefine(pSet, kOfxParamTypeChoice, kParamDepthQuality, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "AI Quality");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 0, "Fast (364/384px)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 1, "Balanced (504/448px)");
    gPropSuite->propSetString(p, kOfxParamPropChoiceOption, 2, "High (644/512px)");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 1);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gPropSuite->propSetString(p, kOfxParamPropParent, 0, kGrpAI);

    defineBool(kParamFlipInputY, "Flip Y",
               "Enabled by default for bottom-up OpenFX hosts (Lightworks)", 1, kGrpAI);

    gParamSuite->paramDefine(pSet, kOfxParamTypePushButton, kParamReloadBtn, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Verify Model");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Load the selected ONNX model now and display runtime/device status");
    gPropSuite->propSetString(p, kOfxParamPropParent, 0, kGrpAI);

    gParamSuite->paramDefine(pSet, kOfxParamTypePushButton, kParamClearCacheBtn, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "Clear Cache");
    gPropSuite->propSetString(p, kOfxParamPropHint, 0,
        "Clear cached per-frame raw AI mattes from RAM");
    gPropSuite->propSetString(p, kOfxParamPropParent, 0, kGrpAI);

    // Hidden trigger param to force host re-render after Browse/Reload/Clear buttons
    gParamSuite->paramDefine(pSet, kOfxParamTypeInteger, kParamRefreshRev, &p);
    gPropSuite->propSetString(p, kOfxPropLabel, 0, "RefreshRev");
    gPropSuite->propSetInt(p, kOfxParamPropDefault, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropSecret, 0, 1);
    gPropSuite->propSetInt(p, kOfxParamPropPersistant, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    gPropSuite->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 1);

    return kOfxStatOK;
}

OfxStatus actionCreateInstance(OfxImageEffectHandle instance) {
    OfxPropertySetHandle props = nullptr;
    gEffectSuite->getPropertySet(instance, &props);
    auto* data = new InstanceData();
    gPropSuite->propSetPointer(props, kOfxPropInstanceData, 0, data);
    return kOfxStatOK;
}

OfxStatus actionDestroyInstance(OfxImageEffectHandle instance) {
    InstanceData* data = getInstanceData(instance);
    delete data;
    return kOfxStatOK;
}

OfxStatus actionInstanceChanged(OfxImageEffectHandle instance,
                                OfxPropertySetHandle inArgs,
                                OfxPropertySetHandle /*outArgs*/) {
    char* paramName = nullptr;
    gPropSuite->propGetString(inArgs, kOfxPropName, 0, &paramName);
    if (!paramName) return kOfxStatReplyDefault;

    InstanceData* inst = getInstanceData(instance);
    if (!inst) return kOfxStatReplyDefault;

    OfxParamSetHandle pSet = nullptr;
    if (gEffectSuite->getParamSet(instance, &pSet) != kOfxStatOK || !pSet) return kOfxStatReplyDefault;

    double time = 0.0;
    gPropSuite->propGetDouble(inArgs, kOfxPropTime, 0, &time);

    if (std::strcmp(paramName, kParamBrowseDirBtn) == 0) {
        std::string curDir = getStringParam(pSet, kParamModelsDir);
        std::string chosen = runLinuxPicker(true, curDir);
        if (!chosen.empty()) {
            setStringParam(pSet, kParamModelsDir, chosen);
            OrtEngine::invalidateResolveCache();
            inst->cache.clear();
            ModelConfig cfg = readModelConfig(pSet, time);
            std::string status;
            sharedEngine().ensureLoaded(cfg, status);
            setStringParam(pSet, kParamStatus, status);
            bumpRefreshParam(pSet);
        }
        return kOfxStatOK;
    }

    if (std::strcmp(paramName, kParamBrowseFileBtn) == 0) {
        std::string curFile = getStringParam(pSet, kParamCustomModel);
        std::string startDir = !curFile.empty() ? fs::path(curFile).parent_path().string()
                                                : getStringParam(pSet, kParamModelsDir);
        std::string chosen = runLinuxPicker(false, startDir);
        if (!chosen.empty()) {
            setStringParam(pSet, kParamCustomModel, chosen);
            OrtEngine::invalidateResolveCache();
            inst->cache.clear();
            ModelConfig cfg = readModelConfig(pSet, time);
            std::string status;
            sharedEngine().ensureLoaded(cfg, status);
            setStringParam(pSet, kParamStatus, status);
            bumpRefreshParam(pSet);
        }
        return kOfxStatOK;
    }

    if (std::strcmp(paramName, kParamClearCustomBtn) == 0) {
        setStringParam(pSet, kParamCustomModel, "");
        OrtEngine::invalidateResolveCache();
        inst->cache.clear();
        ModelConfig cfg = readModelConfig(pSet, time);
        std::string status;
        sharedEngine().ensureLoaded(cfg, status);
        setStringParam(pSet, kParamStatus, status);
        bumpRefreshParam(pSet);
        return kOfxStatOK;
    }

    if (std::strcmp(paramName, kParamReloadBtn) == 0) {
        inst->cache.clear();
        sharedEngine().unloadSession();
        ModelConfig cfg = readModelConfig(pSet, time);
        std::string status;
        sharedEngine().ensureLoaded(cfg, status);
        setStringParam(pSet, kParamStatus, status);
        bumpRefreshParam(pSet);
        return kOfxStatOK;
    }

    if (std::strcmp(paramName, kParamClearCacheBtn) == 0) {
        inst->cache.clear();
        sharedEngine().resetTemporalStates();
        setStringParam(pSet, kParamStatus, "Frame cache cleared (0 frames)");
        bumpRefreshParam(pSet);
        return kOfxStatOK;
    }

    if (std::strcmp(paramName, kParamMode) == 0 ||
        std::strcmp(paramName, kParamModelsDir) == 0 ||
        std::strcmp(paramName, kParamCustomModel) == 0 ||
        std::strcmp(paramName, kParamDevice) == 0 ||
        std::strcmp(paramName, kParamDepthModel) == 0 ||
        std::strcmp(paramName, kParamDepthQuality) == 0 ||
        std::strcmp(paramName, kParamSkyToFar) == 0) {
        OrtEngine::invalidateResolveCache();
        inst->cache.clear();
        ModelConfig cfg = readModelConfig(pSet, time);
        std::string resolved = OrtEngine::resolveModelPath(cfg.mode, cfg.modelsDir, cfg.customModelFile, cfg.preferAccurateDepth);
        if (resolved.empty()) {
            setStringParam(pSet, kParamStatus, "No matching .onnx model found - click Browse");
        } else {
            setStringParam(pSet, kParamStatus, "Selected: " + fs::path(resolved).filename().string());
        }
        return kOfxStatOK;
    }

    return kOfxStatReplyDefault;
}

OfxStatus actionRender(OfxImageEffectHandle instance,
                       OfxPropertySetHandle inArgs,
                       OfxPropertySetHandle /*outArgs*/) {
    InstanceData* inst = getInstanceData(instance);
    if (!inst) return kOfxStatFailed;

    double time = 0.0;
    gPropSuite->propGetDouble(inArgs, kOfxPropTime, 0, &time);

    OfxParamSetHandle pSet = nullptr;
    if (gEffectSuite->getParamSet(instance, &pSet) != kOfxStatOK || !pSet) return kOfxStatFailed;

    OfxImageClipHandle srcClip = nullptr, dstClip = nullptr;
    gEffectSuite->clipGetHandle(instance, kOfxImageEffectSimpleSourceClipName, &srcClip, nullptr);
    gEffectSuite->clipGetHandle(instance, kOfxImageEffectOutputClipName, &dstClip, nullptr);
    if (!srcClip || !dstClip) return kOfxStatFailed;

    OfxPropertySetHandle srcImg = nullptr, dstImg = nullptr;
    if (gEffectSuite->clipGetImage(srcClip, time, nullptr, &srcImg) != kOfxStatOK || !srcImg) {
        return kOfxStatFailed;
    }
    if (gEffectSuite->clipGetImage(dstClip, time, nullptr, &dstImg) != kOfxStatOK || !dstImg) {
        gEffectSuite->clipReleaseImage(srcImg);
        return kOfxStatFailed;
    }

    void* srcDataRaw = nullptr;
    void* dstDataRaw = nullptr;
    int srcRowBytes = 0, dstRowBytes = 0;
    int srcBounds[4] = {0, 0, 0, 0};
    int dstBounds[4] = {0, 0, 0, 0};
    char* pixelDepthStr = nullptr;

    gPropSuite->propGetPointer(srcImg, kOfxImagePropData, 0, &srcDataRaw);
    gPropSuite->propGetInt(srcImg, kOfxImagePropRowBytes, 0, &srcRowBytes);
    gPropSuite->propGetIntN(srcImg, kOfxImagePropBounds, 4, srcBounds);
    gPropSuite->propGetString(srcImg, kOfxImageEffectPropPixelDepth, 0, &pixelDepthStr);

    gPropSuite->propGetPointer(dstImg, kOfxImagePropData, 0, &dstDataRaw);
    gPropSuite->propGetInt(dstImg, kOfxImagePropRowBytes, 0, &dstRowBytes);
    gPropSuite->propGetIntN(dstImg, kOfxImagePropBounds, 4, dstBounds);

    const PixelDepth depth = parsePixelDepth(pixelDepthStr);
    const int w = std::min(srcBounds[2] - srcBounds[0], dstBounds[2] - dstBounds[0]);
    const int h = std::min(srcBounds[3] - srcBounds[1], dstBounds[3] - dstBounds[1]);

    if (!srcDataRaw || !dstDataRaw || w <= 0 || h <= 0 || depth == PixelDepth::Unknown) {
        gEffectSuite->clipReleaseImage(srcImg);
        gEffectSuite->clipReleaseImage(dstImg);
        return kOfxStatFailed;
    }

    const int outputMode = std::clamp(getIntParam(pSet, kParamOutputMode, time, 2), 0, 4);
    const bool flipY = (getIntParam(pSet, kParamFlipInputY, time, 1) != 0);

    // Zero-cost Pass-Through OR tiny UI effect-browser thumbnails (<= 320x240)
    if (outputMode == 4 || (w <= 320 && h <= 240)) {
        writeOutputFrame(static_cast<const uint8_t*>(srcDataRaw), srcRowBytes,
                         static_cast<uint8_t*>(dstDataRaw), dstRowBytes,
                         depth, w, h, flipY, cv::Mat(), 4);
        gEffectSuite->clipReleaseImage(srcImg);
        gEffectSuite->clipReleaseImage(dstImg);
        return kOfxStatOK;
    }

    const ModelConfig cfg = readModelConfig(pSet, time);
    const std::string resolved = OrtEngine::resolveModelPath(cfg.mode, cfg.modelsDir, cfg.customModelFile, cfg.preferAccurateDepth);
    inst->cache.setSignature(buildCacheSignature(cfg, resolved));

    const int frameIdx = cfg.frameIndex;
    const float tempSmooth = static_cast<float>(getDoubleParam(pSet, kParamTemporalSmooth, time, 0.45));
    const bool cinemaPlanes = (cfg.mode == ModelMode::Depth) &&
                              (getIntParam(pSet, kParamCinemaPlanes, time, 0) != 0);

    MatteShapeParams sp;
    sp.nearCut  = static_cast<float>(getDoubleParam(pSet, kParamNearCut, time, 0.0));
    sp.farCut   = static_cast<float>(getDoubleParam(pSet, kParamFarCut, time, 1.0));
    sp.gamma    = static_cast<float>(getDoubleParam(pSet, kParamMatteGamma, time, 1.0));
    sp.edgeSnap = static_cast<float>(getDoubleParam(pSet, kParamEdgeSnap, time, 0.60));
    sp.choke    = static_cast<float>(getDoubleParam(pSet, kParamEdgeChoke, time, 0.0));
    sp.feather  = static_cast<float>(getDoubleParam(pSet, kParamEdgeFeather, time, 0.0));
    sp.invert   = (getIntParam(pSet, kParamInvertMatte, time, 0) != 0);

    std::string aiErr;
    bool fromCache = false;
    std::string aiProvider;
    std::string aiModel;

    // Shared AI stage callback (runs on caller thread with GPU lock FREE!)
    auto runAiStage = [&](const cv::Mat& rgbForAi, const cv::Mat& lumaForAi) -> cv::Mat {
        const uint64_t fHash = MatteProcessor::computeFrameHash(lumaForAi);
        cv::Mat rawMatte;
        bool haveMatte = inst->cache.get(frameIdx, fHash, rawMatte);
        if (haveMatte) {
            fromCache = true;
            aiProvider = "Cached";
            aiModel = resolved.empty() ? "" : fs::path(resolved).filename().string();
        } else {
            RawInferenceResult inf = sharedEngine().infer(rgbForAi, cfg);
            if (inf.ok && !inf.matte32f.empty()) {
                rawMatte = inf.matte32f;
                inst->cache.put(frameIdx, fHash, rawMatte);
                haveMatte = true;
                aiProvider = inf.provider;
                aiModel = inf.modelName;
            } else {
                aiErr = inf.error.empty() ? "Inference error" : inf.error;
                return cv::Mat();
            }
        }

        // Video-motion-gated running EMA stabilization (zero flicker on static areas, zero ghosting!)
        cv::Mat stabilized = inst->cache.temporalBlend(frameIdx, rawMatte, tempSmooth, lumaForAi);

        // Optional Cinema 3-Plane Depth simplification (crisp foreground, calm background & floor)
        if (cinemaPlanes) {
            stabilized = MatteProcessor::simplifyDepthCinemaPlanes(stabilized);
        }
        return stabilized;
    };

    auto updateStatus = [&](const std::string& msg) {
        if (std::getenv("AIMASK_DIAG_LOG")) {
            if (FILE* f = std::fopen("/tmp/aimask_diag.txt", "a")) {
                std::fprintf(f, "[AIMaskDepth] %s\n", msg.c_str());
                std::fclose(f);
            }
        }
        std::lock_guard<std::mutex> lk(inst->statusMtx);
        if (inst->lastStatus != msg) {
            inst->lastStatus = msg;
            setStringParam(pSet, kParamStatus, msg);
        }
    };

    // Fast Path: Headless Persistent EGL Hardware GPU Pipeline (unless user explicitly chose CPU backend)
    const bool allowGpuPipeline = (cfg.device != ComputeDevice::CpuOnly) && !std::getenv("AIMASK_FORCE_CPU");
    if (allowGpuPipeline) {
        const int aiLong = (cfg.mode == ModelMode::Subject) ? 1024 : 640;
        GpuTiming gt;
        if (AimaskGL::instance().renderCpuOffload(
                static_cast<const uint8_t*>(srcDataRaw), srcRowBytes,
                static_cast<uint8_t*>(dstDataRaw), dstRowBytes,
                depth, w, h, flipY, sp, outputMode, aiLong, runAiStage, &gt)) {
            char buf[256];
            if (!aiErr.empty()) {
                std::snprintf(buf, sizeof(buf), "GPU(EGL) Pass-Through | %s", aiErr.c_str());
            } else {
                std::snprintf(buf, sizeof(buf),
                    "GPU(EGL) %.1fms [up %.1f + AI %.1f + gpu %.1f + rd %.1f] %dx%d %s | %s",
                    gt.totalMs, gt.upMs, gt.aiMs, gt.gpuMs, gt.rdMs,
                    w, h, depthTag(depth),
                    fromCache ? "Cached" : aiProvider.c_str());
            }
            updateStatus(buf);
            gEffectSuite->clipReleaseImage(srcImg);
            gEffectSuite->clipReleaseImage(dstImg);
            return kOfxStatOK;
        }
    }

    // Portable CPU Fallback (1:1 visual parity with GPU)
    const auto tCpu0 = std::chrono::steady_clock::now();
    cv::Mat rgb32f, luma32f;
    extractRgbAndLuma(static_cast<const uint8_t*>(srcDataRaw), srcRowBytes, depth, w, h, flipY, rgb32f, luma32f);

    const auto tAi0 = std::chrono::steady_clock::now();
    cv::Mat stabilizedRaw = runAiStage(rgb32f, luma32f);
    const auto tAi1 = std::chrono::steady_clock::now();

    if (stabilizedRaw.empty()) {
        writeOutputFrame(static_cast<const uint8_t*>(srcDataRaw), srcRowBytes,
                         static_cast<uint8_t*>(dstDataRaw), dstRowBytes,
                         depth, w, h, flipY, cv::Mat(), 4);
        updateStatus(aiErr.empty() ? "No .onnx model loaded" : aiErr);
        gEffectSuite->clipReleaseImage(srcImg);
        gEffectSuite->clipReleaseImage(dstImg);
        return kOfxStatOK;
    }

    cv::Mat refined = MatteProcessor::refineWithGuide(stabilizedRaw, luma32f, sp.edgeSnap);
    cv::Mat finalMatte = MatteProcessor::shapeMatte(refined, sp);

    writeOutputFrame(static_cast<const uint8_t*>(srcDataRaw), srcRowBytes,
                     static_cast<uint8_t*>(dstDataRaw), dstRowBytes,
                     depth, w, h, flipY, finalMatte, outputMode);
    const auto tCpu1 = std::chrono::steady_clock::now();

    char buf[256];
    const double totalMs = std::chrono::duration<double, std::milli>(tCpu1 - tCpu0).count();
    const double aiMs = std::chrono::duration<double, std::milli>(tAi1 - tAi0).count();
    std::snprintf(buf, sizeof(buf), "CPU %.1fms [AI %.1f] %dx%d %s | %s",
                  totalMs, aiMs, w, h, depthTag(depth),
                  fromCache ? "Cached" : aiProvider.c_str());
    updateStatus(buf);

    gEffectSuite->clipReleaseImage(srcImg);
    gEffectSuite->clipReleaseImage(dstImg);
    return kOfxStatOK;
}

OfxStatus pluginMain(const char* action, const void* handle,
                     OfxPropertySetHandle inArgs, OfxPropertySetHandle outArgs) {
    if (!action) return kOfxStatReplyDefault;
    auto eff = reinterpret_cast<OfxImageEffectHandle>(const_cast<void*>(handle));

    if (std::strcmp(action, kOfxActionLoad) == 0)                     return actionLoad();
    if (std::strcmp(action, kOfxActionUnload) == 0)                   return kOfxStatOK;
    if (std::strcmp(action, kOfxActionDescribe) == 0)                 return actionDescribe(eff);
    if (std::strcmp(action, kOfxImageEffectActionDescribeInContext) == 0) return actionDescribeInContext(eff, inArgs);
    if (std::strcmp(action, kOfxActionCreateInstance) == 0)           return actionCreateInstance(eff);
    if (std::strcmp(action, kOfxActionDestroyInstance) == 0)          return actionDestroyInstance(eff);
    if (std::strcmp(action, kOfxActionInstanceChanged) == 0)          return actionInstanceChanged(eff, inArgs, outArgs);
    if (std::strcmp(action, kOfxImageEffectActionRender) == 0)        return actionRender(eff, inArgs, outArgs);
    if (std::strcmp(action, kOfxImageEffectActionIsIdentity) == 0)    return kOfxStatReplyDefault;
    return kOfxStatReplyDefault;
}

void setHostFunc(OfxHost* hostStruct) {
    gHost = hostStruct;
}

static OfxPlugin gPlugin = {
    kOfxImageEffectPluginApi,
    1,
    kPluginIdentifier,
    kPluginVersionMajor,
    kPluginVersionMinor,
    setHostFunc,
    pluginMain
};

} // namespace

extern "C" {

__attribute__((visibility("default")))
int OfxGetNumberOfPlugins(void) {
    return 1;
}

__attribute__((visibility("default")))
OfxPlugin* OfxGetPlugin(int nth) {
    return (nth == 0) ? &gPlugin : nullptr;
}

} // extern "C"
