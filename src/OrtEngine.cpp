#include "OrtEngine.h"
#include "SharedOrtBridge.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <thread>

namespace fs = std::filesystem;

SHARED_ORT_BRIDGE_DEFINE_EXPORT()

namespace aimask {

namespace {

SharedOrtBridge* sharedOrtBridge() {
    static SharedOrtBridge* b = getCanonicalSharedOrtBridge();
    return b;
}

constexpr float kImageNetMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kImageNetStd[3]  = {0.229f, 0.224f, 0.225f};

std::string toLowerAscii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

bool checkOrt(const OrtMinApi& api, OrtStatusPtr st, std::string& err) {
    if (!st) return true;
    const char* msg = api.GetErrorMessage(st);
    err = msg ? msg : "Unknown ONNX Runtime error";
    api.ReleaseStatus(st);
    return false;
}

int roundToMultiple(float v, int m) {
    int r = static_cast<int>(std::lround(v / static_cast<float>(m))) * m;
    return std::max(m, r);
}

} // namespace

OrtEngine::OrtEngine() = default;

OrtEngine::~OrtEngine() {
    SharedOrtLockGuard lk(sharedOrtBridge());
    releaseSessionLocked();
    // Intentionally do NOT release shared OrtEnv / cpuMemInfo or dlclose libonnxruntime/libwebgpu_dawn:
    // peer OFX plugins (e.g. Kinema) share the same process-wide OrtEnv & Dawn WebGPU device.
}

std::string OrtEngine::expandHome(const std::string& path) {
    if (path.empty()) return path;
    if (path[0] == '~' && (path.size() == 1 || path[1] == '/')) {
        const char* home = std::getenv("HOME");
        if (home && *home) {
            return std::string(home) + path.substr(1);
        }
    }
    return path;
}

std::string OrtEngine::pluginBinaryDir() {
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&OrtEngine::pluginBinaryDir), &info) && info.dli_fname) {
        std::error_code ec;
        fs::path p = fs::canonical(info.dli_fname, ec);
        if (ec) p = fs::path(info.dli_fname);
        return p.parent_path().string();
    }
    return {};
}

std::string OrtEngine::defaultModelsDir() {
    const char* envDir = std::getenv("AIMASK_MODELS_DIR");
    if (envDir && *envDir && fs::is_directory(envDir)) {
        return envDir;
    }
    const char* home = std::getenv("HOME");
    if (home && *home) {
        const std::vector<std::string> candidates = {
            std::string(home) + "/.local/share/aimaskdepth/models",
            std::string(home) + "/.cache/greycard/models",
            std::string(home) + "/models"
        };
        for (const auto& c : candidates) {
            std::error_code ec;
            if (fs::is_directory(c, ec)) return c;
        }
    }
    return {};
}

std::string OrtEngine::resolveModelPath(ModelMode mode, const std::string& modelsDir, const std::string& customFile) {
    std::error_code ec;
    const std::string expFile = expandHome(customFile);
    if (!expFile.empty() && fs::is_regular_file(expFile, ec)) {
        return expFile;
    }

    std::string dir = expandHome(modelsDir);
    if (dir.empty() || !fs::is_directory(dir, ec)) {
        dir = defaultModelsDir();
    }
    if (dir.empty() || !fs::is_directory(dir, ec)) {
        return {};
    }

    // Collect .onnx files up to depth 2
    std::vector<fs::path> onnxFiles;
    auto scanDir = [&](const fs::path& d, int depth, auto&& self) -> void {
        std::error_code lec;
        for (const auto& entry : fs::directory_iterator(d, lec)) {
            if (lec) break;
            if (entry.is_regular_file(lec)) {
                if (toLowerAscii(entry.path().extension().string()) == ".onnx") {
                    onnxFiles.push_back(entry.path());
                }
            } else if (depth < 2 && entry.is_directory(lec)) {
                self(entry.path(), depth + 1, self);
            }
        }
    };
    scanDir(fs::path(dir), 0, scanDir);

    if (onnxFiles.empty()) return {};

    auto scorePath = [&](const fs::path& p) -> int {
        const std::string full = toLowerAscii(p.string());
        if (mode == ModelMode::Subject) {
            if (full.find("birefnet") != std::string::npos && full.find("webgpu") != std::string::npos) return 100;
            if (full.find("birefnet") != std::string::npos) return 90;
            if (full.find("rmbg") != std::string::npos) return 80;
            if (full.find("isnet") != std::string::npos) return 70;
            if (full.find("u2net") != std::string::npos) return 60;
            if (full.find("subject") != std::string::npos || full.find("matte") != std::string::npos) return 50;
            return 0;
        } else {
            if (full.find("da3") != std::string::npos && full.find("metric") != std::string::npos) return 100;
            if (full.find("depth_anything") != std::string::npos || full.find("depth-anything") != std::string::npos) return 90;
            if (full.find("da3") != std::string::npos) return 85;
            if (full.find("depth") != std::string::npos) return 70;
            return 0;
        }
    };

    int bestScore = 0;
    fs::path bestPath;
    for (const auto& p : onnxFiles) {
        int s = scorePath(p);
        if (s > bestScore) {
            bestScore = s;
            bestPath = p;
        }
    }
    return bestScore > 0 ? bestPath.string() : std::string{};
}

bool OrtEngine::ensureRuntimeLocked(std::string& outErr) {
    if (ortHandle_ && api_.tbl && env_) return true;

    // Adopt already-initialized process-wide ONNX Runtime & OrtEnv from peer OFX plugins (e.g. Kinema)
    SharedOrtBridge* bridge = sharedOrtBridge();
    if (bridge && bridge->apiTable && bridge->env && bridge->cpuMemInfo && bridge->defaultAlloc) {
        dawnHandle_   = bridge->dawnHandle;
        ortHandle_    = bridge->ortHandle;
        api_.tbl      = bridge->apiTable;
        env_          = static_cast<OrtEnv*>(bridge->env);
        cpuMemInfo_   = static_cast<OrtMemoryInfo*>(bridge->cpuMemInfo);
        defaultAlloc_ = static_cast<OrtAllocator*>(bridge->defaultAlloc);
        hasWebGPU_    = (bridge->hasWebGPU != 0);
        ortVersion_   = bridge->ortVersion;
        return true;
    }

    std::vector<std::string> searchDirs;
    const char* envLib = std::getenv("AIMASK_ORT_LIB");
    if (envLib && *envLib) {
        fs::path p(envLib);
        if (fs::is_regular_file(p)) {
            searchDirs.push_back(p.parent_path().string());
        } else if (fs::is_directory(p)) {
            searchDirs.push_back(p.string());
        }
    }

    const std::string binDir = pluginBinaryDir();
    if (!binDir.empty()) {
        searchDirs.push_back(binDir);
        searchDirs.push_back(binDir + "/lib");
    }

    std::string lastDlErr;
    auto tryLoadFromDir = [&](const std::string& d) -> bool {
        fs::path ortPath = fs::path(d) / "libonnxruntime.so";
        std::error_code ec;
        if (!fs::exists(ortPath, ec)) return false;

        fs::path dawnPath = fs::path(d) / "libwebgpu_dawn.so";
        if (fs::exists(dawnPath, ec) && !dawnHandle_) {
            dawnHandle_ = dlopen(dawnPath.c_str(), RTLD_NOW | RTLD_GLOBAL);
        }
        ortHandle_ = dlopen(ortPath.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!ortHandle_) {
            const char* e = dlerror();
            lastDlErr = e ? e : "dlopen failed";
            return false;
        }
        return true;
    };

    for (const auto& d : searchDirs) {
        if (tryLoadFromDir(d)) break;
    }

    // Final fallback: system library path
    if (!ortHandle_) {
        ortHandle_ = dlopen("libonnxruntime.so", RTLD_NOW | RTLD_LOCAL);
        if (!ortHandle_) {
            const char* e = dlerror();
            lastDlErr = e ? e : "libonnxruntime.so not found";
        }
    }

    if (!ortHandle_) {
        outErr = "libonnxruntime.so not found next to plugin or on system (" + lastDlErr + ")";
        return false;
    }

    using GetApiBaseFn = const OrtApiBase* (*)(void);
    auto getBase = reinterpret_cast<GetApiBaseFn>(dlsym(ortHandle_, "OrtGetApiBase"));
    if (!getBase) {
        outErr = "OrtGetApiBase symbol missing in libonnxruntime.so";
        return false;
    }
    const OrtApiBase* base = getBase();
    if (!base || !base->GetApi) {
        outErr = "Invalid OrtApiBase";
        return false;
    }
    if (base->GetVersionString) {
        ortVersion_ = base->GetVersionString();
    }

    const void* rawApi = nullptr;
    for (uint32_t v : {24u, 22u, 20u, 18u, 17u}) {
        rawApi = base->GetApi(v);
        if (rawApi) break;
    }
    if (!rawApi) {
        outErr = "Unsupported ONNX Runtime API version (" + ortVersion_ + ")";
        return false;
    }
    api_.tbl = reinterpret_cast<const void* const*>(rawApi);

    if (!checkOrt(api_, api_.CreateEnv(ORT_LOGGING_LEVEL_ERROR, "OFXSharedORT", &env_), outErr)) {
        return false;
    }
    if (!checkOrt(api_, api_.CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &cpuMemInfo_), outErr)) {
        return false;
    }
    if (!checkOrt(api_, api_.GetAllocatorWithDefaultOptions(&defaultAlloc_), outErr)) {
        return false;
    }

    // Discover available execution providers
    hasWebGPU_ = false;
    bool hasCuda = false;
    char** providers = nullptr;
    int numProviders = 0;
    std::string provErr;
    if (checkOrt(api_, api_.GetAvailableProviders(&providers, &numProviders), provErr) && providers) {
        for (int i = 0; i < numProviders; ++i) {
            if (!providers[i]) continue;
            std::string lo = toLowerAscii(providers[i]);
            if (lo.find("webgpu") != std::string::npos) hasWebGPU_ = true;
            if (lo.find("cuda") != std::string::npos) hasCuda = true;
        }
        std::string relErr;
        checkOrt(api_, api_.ReleaseAvailableProviders(providers, numProviders), relErr);
    }

    // Publish to process-wide bridge so peer plugins (e.g. Kinema) share one OrtEnv & WebGPU queue!
    if (bridge) {
        bridge->dawnHandle   = dawnHandle_;
        bridge->ortHandle    = ortHandle_;
        bridge->apiTable     = api_.tbl;
        bridge->env          = env_;
        bridge->cpuMemInfo   = cpuMemInfo_;
        bridge->defaultAlloc = defaultAlloc_;
        bridge->hasCuda      = hasCuda ? 1 : 0;
        bridge->hasWebGPU    = hasWebGPU_ ? 1 : 0;
        std::snprintf(bridge->ortVersion, sizeof(bridge->ortVersion), "%s", ortVersion_.c_str());
    }

    return true;
}

void OrtEngine::releaseSessionLocked() {
    if (session_ && api_.tbl) {
        api_.ReleaseSession(session_);
        session_ = nullptr;
    }
    loadedModelPath_.clear();
    inputName_.clear();
    inputDims_.clear();
    outputNames_.clear();
    activeProvider_ = "Not loaded";
}

bool OrtEngine::createSessionLocked(const std::string& modelPath, ComputeDevice device, std::string& outErr) {
    releaseSessionLocked();

    auto tryCreate = [&](bool useWebGPU, std::string& err) -> bool {
        OrtSessionOptions* opts = nullptr;
        if (!checkOrt(api_, api_.CreateSessionOptions(&opts), err)) return false;

        int threads = std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency())));
        std::string ign;
        checkOrt(api_, api_.SetIntraOpNumThreads(opts, threads), ign);
        checkOrt(api_, api_.SetInterOpNumThreads(opts, 1), ign);
        checkOrt(api_, api_.SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL), ign);

        if (useWebGPU) {
            if (!checkOrt(api_, api_.SessionOptionsAppendExecutionProvider(opts, "WebGPU", nullptr, nullptr, 0), err)) {
                api_.ReleaseSessionOptions(opts);
                return false;
            }
        }

        OrtSession* sess = nullptr;
        bool ok = checkOrt(api_, api_.CreateSession(env_, modelPath.c_str(), opts, &sess), err);
        api_.ReleaseSessionOptions(opts);
        if (!ok || !sess) return false;

        session_ = sess;
        return true;
    };

    bool wantGpu = (device == ComputeDevice::AutoGPU) && hasWebGPU_;
    std::string gpuErr;
    if (wantGpu && tryCreate(true, gpuErr)) {
        activeProvider_ = "WebGPU (GPU)";
    } else {
        std::string cpuErr;
        if (!tryCreate(false, cpuErr)) {
            outErr = wantGpu ? ("WebGPU: " + gpuErr + " | CPU: " + cpuErr) : cpuErr;
            return false;
        }
        activeProvider_ = wantGpu ? "CPU (WebGPU fallback)" : "CPU";
    }

    // Query input tensor metadata
    size_t inCount = 0;
    if (!checkOrt(api_, api_.SessionGetInputCount(session_, &inCount), outErr) || inCount == 0) {
        releaseSessionLocked();
        if (outErr.empty()) outErr = "Model has zero inputs";
        return false;
    }

    char* rawInName = nullptr;
    if (!checkOrt(api_, api_.SessionGetInputName(session_, 0, defaultAlloc_, &rawInName), outErr) || !rawInName) {
        releaseSessionLocked();
        return false;
    }
    inputName_ = rawInName;
    std::string freeErr;
    checkOrt(api_, api_.AllocatorFree(defaultAlloc_, rawInName), freeErr);

    OrtTypeInfo* inTypeInfo = nullptr;
    if (checkOrt(api_, api_.SessionGetInputTypeInfo(session_, 0, &inTypeInfo), outErr) && inTypeInfo) {
        const OrtTensorTypeAndShapeInfo* tInfo = nullptr;
        if (checkOrt(api_, api_.CastTypeInfoToTensorInfo(inTypeInfo, &tInfo), outErr) && tInfo) {
            checkOrt(api_, api_.GetTensorElementType(tInfo, &inputElemType_), outErr);
            size_t nDims = 0;
            if (checkOrt(api_, api_.GetDimensionsCount(tInfo, &nDims), outErr) && nDims > 0 && nDims <= 8) {
                inputDims_.resize(nDims, -1);
                checkOrt(api_, api_.GetDimensions(tInfo, inputDims_.data(), nDims), outErr);
            }
        }
        api_.ReleaseTypeInfo(inTypeInfo);
    }

    // Query output tensor names
    size_t outCount = 0;
    if (!checkOrt(api_, api_.SessionGetOutputCount(session_, &outCount), outErr) || outCount == 0) {
        releaseSessionLocked();
        if (outErr.empty()) outErr = "Model has zero outputs";
        return false;
    }
    outputNames_.clear();
    outputNames_.reserve(outCount);
    for (size_t i = 0; i < outCount; ++i) {
        char* rawOut = nullptr;
        if (checkOrt(api_, api_.SessionGetOutputName(session_, i, defaultAlloc_, &rawOut), outErr) && rawOut) {
            outputNames_.emplace_back(rawOut);
            checkOrt(api_, api_.AllocatorFree(defaultAlloc_, rawOut), freeErr);
        }
    }

    loadedModelPath_ = modelPath;
    loadedDevice_ = device;
    return true;
}

bool OrtEngine::ensureLoaded(const ModelConfig& cfg, std::string& outStatus) {
    SharedOrtLockGuard lk(sharedOrtBridge());

    std::string err;
    if (!ensureRuntimeLocked(err)) {
        outStatus = "Runtime error: " + err;
        return false;
    }

    const std::string resolved = resolveModelPath(cfg.mode, cfg.modelsDir, cfg.customModelFile);
    if (resolved.empty()) {
        releaseSessionLocked();
        outStatus = (cfg.mode == ModelMode::Subject)
            ? "No Subject .onnx model found (click Browse Models Folder or Browse .onnx File)"
            : "No Depth .onnx model found (click Browse Models Folder or Browse .onnx File)";
        return false;
    }

    if (session_ && loadedModelPath_ == resolved && loadedDevice_ == cfg.device) {
        outStatus = "Ready [" + activeProvider_ + "] " + fs::path(loadedModelPath_).filename().string();
        return true;
    }

    if (!createSessionLocked(resolved, cfg.device, err)) {
        outStatus = "Load failed: " + err;
        return false;
    }

    outStatus = "Ready [" + activeProvider_ + "] " + fs::path(loadedModelPath_).filename().string();
    return true;
}

void OrtEngine::unloadSession() {
    SharedOrtLockGuard lk(sharedOrtBridge());
    releaseSessionLocked();
}

uint16_t OrtEngine::floatToHalf(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

float OrtEngine::halfToFloat(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

RawInferenceResult OrtEngine::infer(const cv::Mat& rgb32f, const ModelConfig& cfg) {
    RawInferenceResult res;
    if (rgb32f.empty() || rgb32f.type() != CV_32FC3) {
        res.error = "Invalid input image (expected CV_32FC3)";
        return res;
    }

    SharedOrtLockGuard lk(sharedOrtBridge());

    std::string status;
    if (!ensureRuntimeLocked(status)) {
        res.error = status;
        return res;
    }
    const std::string resolved = resolveModelPath(cfg.mode, cfg.modelsDir, cfg.customModelFile);
    if (resolved.empty()) {
        res.error = "Model file not found";
        return res;
    }
    if (!session_ || loadedModelPath_ != resolved || loadedDevice_ != cfg.device) {
        if (!createSessionLocked(resolved, cfg.device, status)) {
            res.error = status;
            return res;
        }
    }

    // Determine target H, W for the loaded model
    int inH = 0, inW = 0;
    if (inputDims_.size() == 4 && inputDims_[2] > 0 && inputDims_[3] > 0) {
        inH = static_cast<int>(inputDims_[2]);
        inW = static_cast<int>(inputDims_[3]);
    } else if (cfg.mode == ModelMode::Subject) {
        inH = 1024;
        inW = 1024;
    } else {
        // Depth Anything 3: long side = depthLongSide (504 or 364), each side nearest multiple of 14
        const int longSide = std::max(224, std::min(700, cfg.depthLongSide));
        const float srcW = static_cast<float>(rgb32f.cols);
        const float srcH = static_cast<float>(rgb32f.rows);
        const float scale = static_cast<float>(longSide) / std::max(srcW, srcH);
        inW = roundToMultiple(srcW * scale, 14);
        inH = roundToMultiple(srcH * scale, 14);
    }

    cv::Mat resized;
    if (rgb32f.cols == inW && rgb32f.rows == inH) {
        resized = rgb32f;
    } else {
        int interp = (inW < rgb32f.cols || inH < rgb32f.rows) ? cv::INTER_AREA : cv::INTER_LINEAR;
        cv::resize(rgb32f, resized, cv::Size(inW, inH), 0.0, 0.0, interp);
    }

    // Pack NCHW ImageNet-normalized tensor
    const size_t planeSize = static_cast<size_t>(inH) * static_cast<size_t>(inW);
    const int64_t shape[4] = {1, 3, inH, inW};

    std::vector<float> bufF32;
    std::vector<uint16_t> bufF16;
    OrtValue* inTensor = nullptr;
    std::string err;

    const float invStd0 = 1.0f / kImageNetStd[0];
    const float invStd1 = 1.0f / kImageNetStd[1];
    const float invStd2 = 1.0f / kImageNetStd[2];

    if (inputElemType_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        bufF16.resize(3 * planeSize);
        cv::parallel_for_(cv::Range(0, inH), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const cv::Vec3f* row = resized.ptr<cv::Vec3f>(y);
                const size_t rowOff = static_cast<size_t>(y) * static_cast<size_t>(inW);
                uint16_t* p0 = bufF16.data() + 0 * planeSize + rowOff;
                uint16_t* p1 = bufF16.data() + 1 * planeSize + rowOff;
                uint16_t* p2 = bufF16.data() + 2 * planeSize + rowOff;
                for (int x = 0; x < inW; ++x) {
                    const cv::Vec3f& p = row[x];
                    p0[x] = floatToHalf((p[0] - kImageNetMean[0]) * invStd0);
                    p1[x] = floatToHalf((p[1] - kImageNetMean[1]) * invStd1);
                    p2[x] = floatToHalf((p[2] - kImageNetMean[2]) * invStd2);
                }
            }
        });
        if (!checkOrt(api_, api_.CreateTensorWithDataAsOrtValue(
                cpuMemInfo_, bufF16.data(), bufF16.size() * sizeof(uint16_t),
                shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &inTensor), err)) {
            res.error = "CreateTensor(f16): " + err;
            return res;
        }
    } else {
        bufF32.resize(3 * planeSize);
        cv::parallel_for_(cv::Range(0, inH), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const cv::Vec3f* row = resized.ptr<cv::Vec3f>(y);
                const size_t rowOff = static_cast<size_t>(y) * static_cast<size_t>(inW);
                float* p0 = bufF32.data() + 0 * planeSize + rowOff;
                float* p1 = bufF32.data() + 1 * planeSize + rowOff;
                float* p2 = bufF32.data() + 2 * planeSize + rowOff;
                for (int x = 0; x < inW; ++x) {
                    const cv::Vec3f& p = row[x];
                    p0[x] = (p[0] - kImageNetMean[0]) * invStd0;
                    p1[x] = (p[1] - kImageNetMean[1]) * invStd1;
                    p2[x] = (p[2] - kImageNetMean[2]) * invStd2;
                }
            }
        });
        if (!checkOrt(api_, api_.CreateTensorWithDataAsOrtValue(
                cpuMemInfo_, bufF32.data(), bufF32.size() * sizeof(float),
                shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inTensor), err)) {
            res.error = "CreateTensor(f32): " + err;
            return res;
        }
    }

    // Select outputs to fetch
    std::vector<const char*> outNamePtrs;
    int primaryOutIdx = 0;
    int skyOutIdx = -1;

    if (cfg.mode == ModelMode::Depth) {
        int depthFound = -1;
        int skyFound = -1;
        for (size_t i = 0; i < outputNames_.size(); ++i) {
            std::string lo = toLowerAscii(outputNames_[i]);
            if (lo == "depth" || (depthFound < 0 && lo.find("depth") != std::string::npos)) depthFound = static_cast<int>(i);
            if (lo == "sky" || (skyFound < 0 && lo.find("sky") != std::string::npos)) skyFound = static_cast<int>(i);
        }
        if (depthFound < 0) depthFound = 0;
        outNamePtrs.push_back(outputNames_[depthFound].c_str());
        primaryOutIdx = 0;
        if (skyFound >= 0 && skyFound != depthFound) {
            outNamePtrs.push_back(outputNames_[skyFound].c_str());
            skyOutIdx = 1;
        }
    } else {
        int subFound = -1;
        for (size_t i = 0; i < outputNames_.size(); ++i) {
            std::string lo = toLowerAscii(outputNames_[i]);
            if (lo == "output_image" || lo == "output" || lo == "mask" || lo == "matte") {
                subFound = static_cast<int>(i);
                break;
            }
        }
        if (subFound < 0) subFound = static_cast<int>(outputNames_.size()) - 1;
        outNamePtrs.push_back(outputNames_[subFound].c_str());
        primaryOutIdx = 0;
    }

    const char* inNamePtr = inputName_.c_str();
    std::vector<OrtValue*> outputs(outNamePtrs.size(), nullptr);

    bool runOk = checkOrt(api_, api_.Run(session_, nullptr, &inNamePtr, &inTensor, 1,
                                         outNamePtrs.data(), outNamePtrs.size(), outputs.data()), err);
    api_.ReleaseValue(inTensor);

    if (!runOk) {
        for (auto* v : outputs) {
            if (v) api_.ReleaseValue(v);
        }
        // If WebGPU failed at first Run(), automatically retry once on CPU!
        if (activeProvider_.find("WebGPU") != std::string::npos && cfg.device == ComputeDevice::AutoGPU) {
            std::string fbErr;
            if (createSessionLocked(resolved, ComputeDevice::CpuOnly, fbErr)) {
                loadedDevice_ = cfg.device;
                activeProvider_ = "CPU (WebGPU run fallback)";
                // Re-run via CPU recursively? Unlock not held; handle cleanly by returning retryable or re-running inline.
                // Re-running inline:
                OrtValue* inT2 = nullptr;
                bool okT2 = (inputElemType_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
                    ? checkOrt(api_, api_.CreateTensorWithDataAsOrtValue(
                          cpuMemInfo_, bufF16.data(), bufF16.size() * sizeof(uint16_t),
                          shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &inT2), fbErr)
                    : checkOrt(api_, api_.CreateTensorWithDataAsOrtValue(
                          cpuMemInfo_, bufF32.data(), bufF32.size() * sizeof(float),
                          shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inT2), fbErr);
                if (okT2 && inT2) {
                    std::fill(outputs.begin(), outputs.end(), nullptr);
                    runOk = checkOrt(api_, api_.Run(session_, nullptr, &inNamePtr, &inT2, 1,
                                                    outNamePtrs.data(), outNamePtrs.size(), outputs.data()), err);
                    api_.ReleaseValue(inT2);
                }
            }
        }
        if (!runOk) {
            res.error = "Run failed: " + err;
            return res;
        }
    }

    auto extractFloatMat = [&](OrtValue* val, cv::Mat& outMat, std::string& e) -> bool {
        if (!val) {
            e = "Null output tensor";
            return false;
        }
        OrtTensorTypeAndShapeInfo* info = nullptr;
        if (!checkOrt(api_, api_.GetTensorTypeAndShape(val, &info), e)) return false;

        ONNXTensorElementDataType elemType = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        size_t nDims = 0;
        std::vector<int64_t> dims;
        bool metaOk = checkOrt(api_, api_.GetTensorElementType(info, &elemType), e)
                   && checkOrt(api_, api_.GetDimensionsCount(info, &nDims), e);
        if (metaOk && nDims > 0 && nDims <= 8) {
            dims.resize(nDims, 1);
            metaOk = checkOrt(api_, api_.GetDimensions(info, dims.data(), nDims), e);
        }
        api_.ReleaseTensorTypeAndShapeInfo(info);
        if (!metaOk || dims.size() < 2) {
            e = "Unexpected output tensor rank";
            return false;
        }

        int outH = static_cast<int>(dims[dims.size() - 2]);
        int outW = static_cast<int>(dims[dims.size() - 1]);
        if (outH <= 0 || outW <= 0) {
            e = "Invalid output spatial dims";
            return false;
        }

        void* rawPtr = nullptr;
        if (!checkOrt(api_, api_.GetTensorMutableData(val, &rawPtr), e) || !rawPtr) return false;

        outMat.create(outH, outW, CV_32FC1);
        const size_t total = static_cast<size_t>(outH) * static_cast<size_t>(outW);
        float* dst = outMat.ptr<float>(0);
        if (elemType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            const uint16_t* src16 = static_cast<const uint16_t*>(rawPtr);
            for (size_t i = 0; i < total; ++i) dst[i] = halfToFloat(src16[i]);
        } else {
            const float* src32 = static_cast<const float*>(rawPtr);
            std::memcpy(dst, src32, total * sizeof(float));
        }
        return true;
    };

    cv::Mat primaryMat;
    cv::Mat skyMat;
    bool exOk = extractFloatMat(outputs[primaryOutIdx], primaryMat, err);
    if (exOk && skyOutIdx >= 0 && outputs[skyOutIdx]) {
        std::string skyErr;
        extractFloatMat(outputs[skyOutIdx], skyMat, skyErr);
    }
    for (auto* v : outputs) {
        if (v) api_.ReleaseValue(v);
    }

    if (!exOk) {
        res.error = "Extract failed: " + err;
        return res;
    }

    const int H = primaryMat.rows;
    const int W = primaryMat.cols;
    const size_t N = static_cast<size_t>(H) * static_cast<size_t>(W);
    float* p = primaryMat.ptr<float>(0);

    if (cfg.mode == ModelMode::Subject) {
        // Detect if raw logits vs [0..1] probabilities
        float mn = p[0], mx = p[0];
        for (size_t i = 1; i < N; ++i) {
            if (p[i] < mn) mn = p[i];
            if (p[i] > mx) mx = p[i];
        }
        const bool isLogits = (mn < -0.05f || mx > 1.05f);
        if (isLogits) {
            for (size_t i = 0; i < N; ++i) {
                float v = std::max(-30.0f, std::min(30.0f, p[i]));
                p[i] = 1.0f / (1.0f + std::exp(-v));
            }
        } else {
            for (size_t i = 0; i < N; ++i) {
                p[i] = std::max(0.0f, std::min(1.0f, p[i]));
            }
        }
        res.matte32f = primaryMat;
    } else {
        // Depth Anything 3 log-depth normalization: near = 0.0, far = 1.0, optional sky -> 1.0
        const bool hasSky = !skyMat.empty() && skyMat.rows == H && skyMat.cols == W;
        const float* skyPtr = hasSky ? skyMat.ptr<float>(0) : nullptr;

        std::vector<float> groundLogs;
        groundLogs.reserve(N);
        std::vector<float> logDepth(N);
        for (size_t i = 0; i < N; ++i) {
            float ld = std::log(std::max(1e-4f, p[i]));
            logDepth[i] = ld;
            if (!hasSky || skyPtr[i] < 0.3f) {
                groundLogs.push_back(ld);
            }
        }
        if (groundLogs.size() < 16) {
            groundLogs = logDepth;
        }

        const size_t idxLo = static_cast<size_t>(groundLogs.size() * 0.01);
        const size_t idxHi = std::min(groundLogs.size() - 1, static_cast<size_t>(groundLogs.size() * 0.99));
        std::nth_element(groundLogs.begin(), groundLogs.begin() + idxLo, groundLogs.end());
        float lo = groundLogs[idxLo];
        std::nth_element(groundLogs.begin(), groundLogs.begin() + idxHi, groundLogs.end());
        float hi = groundLogs[idxHi];

        // Floor span at log(1.4) so flat walls don't stretch tiny noise across [0..1]
        constexpr float kMinSpan = 0.33647224f; // ln(1.4)
        if ((hi - lo) < kMinSpan) {
            float mid = 0.5f * (lo + hi);
            lo = mid - 0.5f * kMinSpan;
            hi = mid + 0.5f * kMinSpan;
        }
        const float invSpan = 1.0f / std::max(1e-5f, hi - lo);

        cv::Mat normDepth(H, W, CV_32FC1);
        float* dst = normDepth.ptr<float>(0);
        for (size_t i = 0; i < N; ++i) {
            float d = std::max(0.0f, std::min(1.0f, (logDepth[i] - lo) * invSpan));
            if (hasSky && cfg.skyToFar) {
                // Soft sky blend over sky score 0.2..0.4
                float t = std::max(0.0f, std::min(1.0f, (skyPtr[i] - 0.2f) / 0.2f));
                float skyW = t * t * (3.0f - 2.0f * t);
                d = d + (1.0f - d) * skyW;
            }
            dst[i] = d;
        }
        res.matte32f = normDepth;
    }

    res.ok = true;
    return res;
}

std::string OrtEngine::activeModelPath() const {
    SharedOrtLockGuard lk(sharedOrtBridge());
    return loadedModelPath_;
}

std::string OrtEngine::activeProvider() const {
    SharedOrtLockGuard lk(sharedOrtBridge());
    return activeProvider_;
}

std::string OrtEngine::runtimeVersion() const {
    SharedOrtLockGuard lk(sharedOrtBridge());
    return ortVersion_;
}

} // namespace aimask
