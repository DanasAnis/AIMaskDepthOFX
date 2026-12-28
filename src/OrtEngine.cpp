#include "OrtEngine.h"
#include "SharedOrtBridge.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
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

struct ResolveCacheEntry {
    std::string resolved;
    std::chrono::steady_clock::time_point ts;
};

std::mutex& resolveCacheMutex() {
    static std::mutex m;
    return m;
}

std::unordered_map<std::string, ResolveCacheEntry>& resolveCacheMap() {
    static std::unordered_map<std::string, ResolveCacheEntry> c;
    return c;
}

} // namespace

OrtEngine::OrtEngine() = default;

OrtEngine::~OrtEngine() {
    SharedOrtLockGuard lk(sharedOrtBridge());
    for (auto& s : sessions_) releaseSessionObjLocked(s);
    sessions_.clear();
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

void OrtEngine::invalidateResolveCache() {
    std::lock_guard<std::mutex> lk(resolveCacheMutex());
    resolveCacheMap().clear();
}

std::string OrtEngine::resolveModelPath(ModelMode mode, const std::string& modelsDir,
                                        const std::string& customFile, bool preferAccurateDepth) {
    const std::string cacheKey = std::to_string(static_cast<int>(mode)) + "|" +
                                 (preferAccurateDepth ? "1" : "0") + "|" + modelsDir + "|" + customFile;
    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(resolveCacheMutex());
        auto& cmap = resolveCacheMap();
        auto it = cmap.find(cacheKey);
        if (it != cmap.end() &&
            std::chrono::duration_cast<std::chrono::seconds>(now - it->second.ts).count() < 5) {
            return it->second.resolved;
        }
    }

    auto storeAndReturn = [&](const std::string& result) -> std::string {
        std::lock_guard<std::mutex> lk(resolveCacheMutex());
        auto& cmap = resolveCacheMap();
        if (cmap.size() > 64) cmap.clear();
        cmap[cacheKey] = ResolveCacheEntry{result, now};
        return result;
    };

    std::error_code ec;
    const std::string expFile = expandHome(customFile);
    if (!expFile.empty() && fs::is_regular_file(expFile, ec)) {
        return storeAndReturn(expFile);
    }

    std::string dir = expandHome(modelsDir);
    if (dir.empty() || !fs::is_directory(dir, ec)) {
        dir = defaultModelsDir();
    }
    if (dir.empty() || !fs::is_directory(dir, ec)) {
        return storeAndReturn({});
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

    if (onnxFiles.empty()) return storeAndReturn({});

    auto scorePath = [&](const fs::path& p) -> int {
        const std::string full = toLowerAscii(p.string());
        if (mode == ModelMode::PeopleRvm) {
            // Prefer ultra-fast recurrent Robust Video Matting (RVM MobileNetV3 FP32, ~15-22ms on CPU, ~6ms on CUDA)
            if (full.find("rvm") != std::string::npos && full.find("fp32") != std::string::npos) return 120;
            if (full.find("rvm") != std::string::npos) return 110;
            // Graceful fallback to general Subject cutout if RVM isn't installed
            if (full.find("birefnet") != std::string::npos && full.find("webgpu") != std::string::npos) return 75;
            if (full.find("birefnet") != std::string::npos) return 70;
            if (full.find("rmbg") != std::string::npos) return 60;
            return 0;
        }
        if (mode == ModelMode::Subject) {
            if (full.find("birefnet") != std::string::npos && full.find("webgpu") != std::string::npos) return 100;
            if (full.find("birefnet") != std::string::npos) return 90;
            if (full.find("rmbg") != std::string::npos) return 80;
            if (full.find("isnet") != std::string::npos) return 70;
            if (full.find("u2net") != std::string::npos) return 60;
            if (full.find("subject") != std::string::npos || full.find("matte") != std::string::npos) return 50;
            return 0;
        }
        // ModelMode::Depth: support Accurate (DA3 Large) or Fast (DA2 Small / DA3 Small)
        if (preferAccurateDepth) {
            if (full.find("da3") != std::string::npos && full.find("metric") != std::string::npos) return 125;
            if (full.find("da3") != std::string::npos && full.find("large") != std::string::npos) return 120;
            if (full.find("da3") != std::string::npos && full.find("small") != std::string::npos) return 110;
            if ((full.find("depth_anything_v2") != std::string::npos || full.find("depth-anything-v2") != std::string::npos) &&
                (full.find("small") != std::string::npos || full.find("vits") != std::string::npos)) return 100;
            if (full.find("depth_anything") != std::string::npos || full.find("depth-anything") != std::string::npos) return 90;
            if (full.find("da3") != std::string::npos) return 85;
            if (full.find("depth") != std::string::npos) return 70;
            return 0;
        }
        if (full.find("da3") != std::string::npos && full.find("small") != std::string::npos) return 115;
        if ((full.find("depth_anything_v2") != std::string::npos || full.find("depth-anything-v2") != std::string::npos) &&
            (full.find("small") != std::string::npos || full.find("vits") != std::string::npos)) return 110;
        if (full.find("da3") != std::string::npos && full.find("metric") != std::string::npos) return 100;
        if (full.find("depth_anything") != std::string::npos || full.find("depth-anything") != std::string::npos) return 90;
        if (full.find("da3") != std::string::npos) return 85;
        if (full.find("depth") != std::string::npos) return 70;
        return 0;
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
    return storeAndReturn(bestScore > 0 ? bestPath.string() : std::string{});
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
        hasCuda_      = (bridge->hasCuda != 0);
        hasWebGPU_    = (bridge->hasWebGPU != 0);
        ortVersion_   = bridge->ortVersion;
        return true;
    }

    std::vector<std::string> searchDirs;
    for (const char* var : {"AIMASK_ORT_LIB", "KINEMA_ORT_LIB"}) {
        const char* envLib = std::getenv(var);
        if (envLib && *envLib) {
            fs::path p(envLib);
            if (fs::is_regular_file(p)) {
                searchDirs.push_back(p.parent_path().string());
            } else if (fs::is_directory(p)) {
                searchDirs.push_back(p.string());
            }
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
    hasCuda_ = false;
    char** providers = nullptr;
    int numProviders = 0;
    std::string provErr;
    if (checkOrt(api_, api_.GetAvailableProviders(&providers, &numProviders), provErr) && providers) {
        for (int i = 0; i < numProviders; ++i) {
            if (!providers[i]) continue;
            std::string lo = toLowerAscii(providers[i]);
            if (lo.find("webgpu") != std::string::npos) hasWebGPU_ = true;
            if (lo.find("cuda") != std::string::npos) hasCuda_ = true;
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
        bridge->hasCuda      = hasCuda_ ? 1 : 0;
        bridge->hasWebGPU    = hasWebGPU_ ? 1 : 0;
        std::snprintf(bridge->ortVersion, sizeof(bridge->ortVersion), "%s", ortVersion_.c_str());
    }

    return true;
}

void OrtEngine::releaseSessionObjLocked(LoadedSession& s) {
    if (s.session && api_.tbl) {
        api_.ReleaseSession(s.session);
        s.session = nullptr;
    }
}

OrtEngine::LoadedSession* OrtEngine::getOrCreateSessionLocked(
    const std::string& modelPath, ComputeDevice device, std::string& outErr) {
    for (auto it = sessions_.begin(); it != sessions_.end(); ++it) {
        if (it->modelPath == modelPath && it->requestedDevice == device && it->session) {
            sessions_.splice(sessions_.begin(), sessions_, it);
            lastModelPath_ = sessions_.front().modelPath;
            lastProvider_ = sessions_.front().activeProvider;
            return &sessions_.front();
        }
    }

    // Keep up to 4 warm sessions simultaneously (Subject + Depth + RVM + Custom)
    while (sessions_.size() >= 4) {
        releaseSessionObjLocked(sessions_.back());
        sessions_.pop_back();
    }

    auto tryCreate = [&](const char* epName, OrtSession** outSess, std::string& err) -> bool {
        OrtSessionOptions* opts = nullptr;
        if (!checkOrt(api_, api_.CreateSessionOptions(&opts), err)) return false;

        int threads = std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency())));
        std::string ign;
        checkOrt(api_, api_.SetIntraOpNumThreads(opts, threads), ign);
        checkOrt(api_, api_.SetInterOpNumThreads(opts, 1), ign);
        checkOrt(api_, api_.SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL), ign);

        if (epName && *epName) {
            if (!checkOrt(api_, api_.SessionOptionsAppendExecutionProvider(opts, epName, nullptr, nullptr, 0), err)) {
                api_.ReleaseSessionOptions(opts);
                return false;
            }
        }

        bool ok = checkOrt(api_, api_.CreateSession(env_, modelPath.c_str(), opts, outSess), err);
        api_.ReleaseSessionOptions(opts);
        return ok && (*outSess != nullptr);
    };

    // ORT WebGPU EP has a known dynamic-Resize/ConvGRU bug on RVM producing blank masks -> skip WebGPU for RVM!
    const std::string lowPath = toLowerAscii(modelPath);
    const bool isRvmModel = (lowPath.find("rvm") != std::string::npos);
    const bool allowWebGpu = hasWebGPU_ && !isRvmModel;

    std::vector<std::pair<const char*, std::string>> order;
    if (device == ComputeDevice::AutoGPU) {
        if (hasCuda_) order.push_back({"CUDA", "CUDA (NVIDIA GPU)"});
        if (allowWebGpu) order.push_back({"WebGPU", "WebGPU (GPU)"});
        order.push_back({"", isRvmModel ? "CPU (RVM Fast)" : "CPU"});
    } else if (device == ComputeDevice::WebGpuOnly) {
        if (allowWebGpu) order.push_back({"WebGPU", "WebGPU (GPU)"});
        order.push_back({"", isRvmModel ? "CPU (RVM Fast)" : "CPU (Fallback)"});
    } else {
        order.push_back({"", "CPU"});
    }

    LoadedSession ls;
    ls.modelPath = modelPath;
    ls.requestedDevice = device;

    std::string combinedErr;
    for (const auto& [ep, label] : order) {
        std::string e;
        if (tryCreate(ep, &ls.session, e)) {
            ls.activeProvider = label;
            break;
        }
        if (!combinedErr.empty()) combinedErr += " | ";
        combinedErr += label + ": " + e;
    }

    if (!ls.session) {
        outErr = combinedErr.empty() ? "Failed to create ORT session" : combinedErr;
        return nullptr;
    }

    // Query input tensor metadata
    size_t inCount = 0;
    if (!checkOrt(api_, api_.SessionGetInputCount(ls.session, &inCount), outErr) || inCount == 0) {
        releaseSessionObjLocked(ls);
        if (outErr.empty()) outErr = "Model has zero inputs";
        return nullptr;
    }

    std::string freeErr;
    ls.inputNames.reserve(inCount);
    for (size_t i = 0; i < inCount; ++i) {
        char* rawInName = nullptr;
        if (!checkOrt(api_, api_.SessionGetInputName(ls.session, i, defaultAlloc_, &rawInName), outErr) || !rawInName) {
            releaseSessionObjLocked(ls);
            return nullptr;
        }
        ls.inputNames.emplace_back(rawInName);
        checkOrt(api_, api_.AllocatorFree(defaultAlloc_, rawInName), freeErr);
    }
    ls.inputName = ls.inputNames[0];

    OrtTypeInfo* inTypeInfo = nullptr;
    if (checkOrt(api_, api_.SessionGetInputTypeInfo(ls.session, 0, &inTypeInfo), outErr) && inTypeInfo) {
        const OrtTensorTypeAndShapeInfo* tInfo = nullptr;
        if (checkOrt(api_, api_.CastTypeInfoToTensorInfo(inTypeInfo, &tInfo), outErr) && tInfo) {
            checkOrt(api_, api_.GetTensorElementType(tInfo, &ls.inputElemType), outErr);
            size_t nDims = 0;
            if (checkOrt(api_, api_.GetDimensionsCount(tInfo, &nDims), outErr) && nDims > 0 && nDims <= 8) {
                ls.inputDims.resize(nDims, -1);
                checkOrt(api_, api_.GetDimensions(tInfo, ls.inputDims.data(), nDims), outErr);
            }
        }
        api_.ReleaseTypeInfo(inTypeInfo);
    }

    // Query output tensor names
    size_t outCount = 0;
    if (!checkOrt(api_, api_.SessionGetOutputCount(ls.session, &outCount), outErr) || outCount == 0) {
        releaseSessionObjLocked(ls);
        if (outErr.empty()) outErr = "Model has zero outputs";
        return nullptr;
    }
    ls.outputNames.reserve(outCount);
    for (size_t i = 0; i < outCount; ++i) {
        char* rawOut = nullptr;
        if (checkOrt(api_, api_.SessionGetOutputName(ls.session, i, defaultAlloc_, &rawOut), outErr) && rawOut) {
            ls.outputNames.emplace_back(rawOut);
            checkOrt(api_, api_.AllocatorFree(defaultAlloc_, rawOut), freeErr);
        }
    }

    lastModelPath_ = ls.modelPath;
    lastProvider_ = ls.activeProvider;
    sessions_.push_front(std::move(ls));
    return &sessions_.front();
}

bool OrtEngine::ensureLoaded(const ModelConfig& cfg, std::string& outStatus) {
    SharedOrtLockGuard lk(sharedOrtBridge());

    std::string err;
    if (!ensureRuntimeLocked(err)) {
        outStatus = "Runtime error: " + err;
        return false;
    }

    const std::string resolved = resolveModelPath(cfg.mode, cfg.modelsDir, cfg.customModelFile, cfg.preferAccurateDepth);
    if (resolved.empty()) {
        if (cfg.mode == ModelMode::Depth) {
            outStatus = "No Depth .onnx found (click Browse Models...)";
        } else if (cfg.mode == ModelMode::PeopleRvm) {
            outStatus = "No RVM/Subject .onnx found (click Browse Models...)";
        } else {
            outStatus = "No Subject .onnx found (click Browse Models...)";
        }
        return false;
    }

    LoadedSession* s = getOrCreateSessionLocked(resolved, cfg.device, err);
    if (!s) {
        outStatus = "Load failed: " + err;
        return false;
    }

    outStatus = "Ready [" + s->activeProvider + "] " + fs::path(s->modelPath).filename().string();
    return true;
}

void OrtEngine::unloadSession() {
    SharedOrtLockGuard lk(sharedOrtBridge());
    for (auto& s : sessions_) releaseSessionObjLocked(s);
    sessions_.clear();
    rvmStates_.clear();
    lastModelPath_.clear();
    lastProvider_ = "Not loaded";
    {
        std::lock_guard<std::mutex> dlk(depthRangeMutex_);
        depthRangeStates_.clear();
    }
    invalidateResolveCache();
}

void OrtEngine::resetTemporalStates() {
    SharedOrtLockGuard lk(sharedOrtBridge());
    rvmStates_.clear();
    std::lock_guard<std::mutex> dlk(depthRangeMutex_);
    depthRangeStates_.clear();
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

bool OrtEngine::runRvmSessionLocked(LoadedSession& s, const cv::Mat& rgb32f, const ModelConfig& cfg,
                                    cv::Mat& outMatte32f, std::string& outErr) {
    // Robust Video Matting (RVM MobileNetV3):
    // Inputs: src [1,3,H,W] in [0..1], r1i..r4i recurrent memory, downsample_ratio [1] (always FP32)
    // Outputs: fgr, pha [1,1,H,W], r1o..r4o
    int longSide = 448;
    if (cfg.depthLongSide <= 384) longSide = 384;
    else if (cfg.depthLongSide >= 560) longSide = 512;

    const float sw = static_cast<float>(rgb32f.cols);
    const float sh = static_cast<float>(rgb32f.rows);
    const float sc = std::min(1.0f, static_cast<float>(longSide) / std::max(sw, sh));
    const int inW = std::max(64, roundToMultiple(sw * sc, 16));
    const int inH = std::max(64, roundToMultiple(sh * sc, 16));

    cv::Mat prepared;
    if (rgb32f.cols == inW && rgb32f.rows == inH) prepared = rgb32f;
    else cv::resize(rgb32f, prepared, cv::Size(inW, inH), 0.0, 0.0, cv::INTER_AREA);

    // Tiny luma for scene-cut detection so recurrent state resets cleanly on hard edits!
    cv::Mat tinyRgb, tinyLuma(36, 64, CV_32FC1);
    cv::resize(prepared, tinyRgb, cv::Size(64, 36), 0.0, 0.0, cv::INTER_AREA);
    for (int y = 0; y < 36; ++y) {
        const cv::Vec3f* sr = tinyRgb.ptr<cv::Vec3f>(y);
        float* dr = tinyLuma.ptr<float>(y);
        for (int x = 0; x < 64; ++x) dr[x] = 0.2126f * sr[x][0] + 0.7152f * sr[x][1] + 0.0722f * sr[x][2];
    }

    const bool isF16 = (s.inputElemType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    const std::string stateKey = s.modelPath + "|" + std::to_string(inW) + "x" + std::to_string(inH);
    RvmRecurrentState& st = rvmStates_[stateKey];
    bool resetRec = !st.valid || st.w != inW || st.h != inH || st.prevTinyLuma.empty() ||
                    (std::abs(cfg.frameIndex - st.lastFrameIdx) > 6);
    if (!resetRec) {
        double meanDiff = cv::mean(cv::abs(tinyLuma - st.prevTinyLuma))[0];
        if (meanDiff > 0.14) resetRec = true;
    }
    const bool advanceState = resetRec || (cfg.frameIndex >= st.lastFrameIdx);
    if (resetRec) {
        for (int k = 0; k < 4; ++k) {
            st.dims[k] = {1, 1, 1, 1};
            st.rF32[k].assign(1, 0.0f);
            st.rF16[k].assign(1, 0);
        }
        st.w = inW;
        st.h = inH;
        st.valid = false;
    }

    const size_t plane = static_cast<size_t>(inH) * static_cast<size_t>(inW);
    const int64_t srcShape[4] = {1, 3, inH, inW};
    std::vector<float> srcF32;
    std::vector<uint16_t> srcF16;
    OrtValue* inVals[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    auto releaseInputs = [&]() {
        for (auto* v : inVals) if (v) api_.ReleaseValue(v);
    };

    if (isF16) {
        srcF16.resize(3 * plane);
        cv::parallel_for_(cv::Range(0, inH), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const cv::Vec3f* row = prepared.ptr<cv::Vec3f>(y);
                const size_t off = static_cast<size_t>(y) * inW;
                uint16_t* p0 = srcF16.data() + 0 * plane + off;
                uint16_t* p1 = srcF16.data() + 1 * plane + off;
                uint16_t* p2 = srcF16.data() + 2 * plane + off;
                for (int x = 0; x < inW; ++x) {
                    p0[x] = floatToHalf(std::max(0.0f, std::min(1.0f, row[x][0])));
                    p1[x] = floatToHalf(std::max(0.0f, std::min(1.0f, row[x][1])));
                    p2[x] = floatToHalf(std::max(0.0f, std::min(1.0f, row[x][2])));
                }
            }
        });
        if (!checkOrt(api_, api_.CreateTensorWithDataAsOrtValue(
                cpuMemInfo_, srcF16.data(), srcF16.size() * sizeof(uint16_t),
                srcShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &inVals[0]), outErr)) {
            releaseInputs(); return false;
        }
        for (int k = 0; k < 4; ++k) {
            if (!checkOrt(api_, api_.CreateTensorWithDataAsOrtValue(
                    cpuMemInfo_, st.rF16[k].data(), st.rF16[k].size() * sizeof(uint16_t),
                    st.dims[k].data(), st.dims[k].size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &inVals[1 + k]), outErr)) {
                releaseInputs(); return false;
            }
        }
    } else {
        srcF32.resize(3 * plane);
        cv::parallel_for_(cv::Range(0, inH), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const cv::Vec3f* row = prepared.ptr<cv::Vec3f>(y);
                const size_t off = static_cast<size_t>(y) * inW;
                float* p0 = srcF32.data() + 0 * plane + off;
                float* p1 = srcF32.data() + 1 * plane + off;
                float* p2 = srcF32.data() + 2 * plane + off;
                for (int x = 0; x < inW; ++x) {
                    p0[x] = std::max(0.0f, std::min(1.0f, row[x][0]));
                    p1[x] = std::max(0.0f, std::min(1.0f, row[x][1]));
                    p2[x] = std::max(0.0f, std::min(1.0f, row[x][2]));
                }
            }
        });
        if (!checkOrt(api_, api_.CreateTensorWithDataAsOrtValue(
                cpuMemInfo_, srcF32.data(), srcF32.size() * sizeof(float),
                srcShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inVals[0]), outErr)) {
            releaseInputs(); return false;
        }
        for (int k = 0; k < 4; ++k) {
            if (!checkOrt(api_, api_.CreateTensorWithDataAsOrtValue(
                    cpuMemInfo_, st.rF32[k].data(), st.rF32[k].size() * sizeof(float),
                    st.dims[k].data(), st.dims[k].size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inVals[1 + k]), outErr)) {
                releaseInputs(); return false;
            }
        }
    }

    float dsRatio = 0.5f;
    const int64_t dsShape[1] = {1};
    if (!checkOrt(api_, api_.CreateTensorWithDataAsOrtValue(
            cpuMemInfo_, &dsRatio, sizeof(float), dsShape, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inVals[5]), outErr)) {
        releaseInputs(); return false;
    }

    const char* inNames[6] = {"src", "r1i", "r2i", "r3i", "r4i", "downsample_ratio"};
    const char* outNames[5] = {"pha", "r1o", "r2o", "r3o", "r4o"};
    OrtValue* outVals[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};

    bool runOk = checkOrt(api_, api_.Run(s.session, nullptr, inNames, inVals, 6, outNames, 5, outVals), outErr);
    releaseInputs();
    if (!runOk) {
        for (auto* v : outVals) if (v) api_.ReleaseValue(v);
        return false;
    }

    bool ok = false;
    {
        OrtTensorTypeAndShapeInfo* info = nullptr;
        if (outVals[0] && checkOrt(api_, api_.GetTensorTypeAndShape(outVals[0], &info), outErr) && info) {
            ONNXTensorElementDataType et = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
            size_t nd = 0;
            std::vector<int64_t> dims;
            if (checkOrt(api_, api_.GetTensorElementType(info, &et), outErr) &&
                checkOrt(api_, api_.GetDimensionsCount(info, &nd), outErr) && nd >= 2 && nd <= 6) {
                dims.resize(nd, 1);
                checkOrt(api_, api_.GetDimensions(info, dims.data(), nd), outErr);
            }
            api_.ReleaseTensorTypeAndShapeInfo(info);
            if (dims.size() >= 2) {
                int H = static_cast<int>(dims[dims.size() - 2]);
                int W = static_cast<int>(dims[dims.size() - 1]);
                size_t N = static_cast<size_t>(H) * W;
                void* raw = nullptr;
                if (H > 0 && W > 0 && checkOrt(api_, api_.GetTensorMutableData(outVals[0], &raw), outErr) && raw) {
                    outMatte32f.create(H, W, CV_32FC1);
                    float* dst = outMatte32f.ptr<float>(0);
                    if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
                        const uint16_t* s16 = static_cast<const uint16_t*>(raw);
                        for (size_t i = 0; i < N; ++i) dst[i] = std::max(0.0f, std::min(1.0f, halfToFloat(s16[i])));
                    } else {
                        const float* s32 = static_cast<const float*>(raw);
                        for (size_t i = 0; i < N; ++i) dst[i] = std::max(0.0f, std::min(1.0f, s32[i]));
                    }
                    ok = true;
                }
            }
        }
    }

    if (ok && advanceState) {
        bool recOk = true;
        for (int k = 0; k < 4; ++k) {
            OrtValue* rv = outVals[1 + k];
            OrtTensorTypeAndShapeInfo* info = nullptr;
            if (!rv || !checkOrt(api_, api_.GetTensorTypeAndShape(rv, &info), outErr) || !info) { recOk = false; break; }
            ONNXTensorElementDataType et = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
            size_t nd = 0;
            api_.GetTensorElementType(info, &et);
            api_.GetDimensionsCount(info, &nd);
            std::vector<int64_t> dims(nd, 1);
            if (nd > 0) api_.GetDimensions(info, dims.data(), nd);
            api_.ReleaseTensorTypeAndShapeInfo(info);
            size_t total = 1;
            for (int64_t d : dims) total *= static_cast<size_t>(std::max<int64_t>(1, d));
            void* raw = nullptr;
            if (!checkOrt(api_, api_.GetTensorMutableData(rv, &raw), outErr) || !raw) { recOk = false; break; }
            st.dims[k] = dims;
            if (isF16) {
                st.rF16[k].resize(total);
                if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
                    std::memcpy(st.rF16[k].data(), raw, total * sizeof(uint16_t));
                } else {
                    const float* s32 = static_cast<const float*>(raw);
                    for (size_t i = 0; i < total; ++i) st.rF16[k][i] = floatToHalf(s32[i]);
                }
            } else {
                st.rF32[k].resize(total);
                if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
                    const uint16_t* s16 = static_cast<const uint16_t*>(raw);
                    for (size_t i = 0; i < total; ++i) st.rF32[k][i] = halfToFloat(s16[i]);
                } else {
                    std::memcpy(st.rF32[k].data(), raw, total * sizeof(float));
                }
            }
        }
        st.valid = recOk;
        st.lastFrameIdx = cfg.frameIndex;
        st.prevTinyLuma = tinyLuma;
    }

    for (auto* v : outVals) if (v) api_.ReleaseValue(v);
    return ok;
}

bool OrtEngine::runStandardSessionLocked(LoadedSession& s, const cv::Mat& rgb32f, const ModelConfig& cfg,
                                         cv::Mat& outMatte32f, std::string& outErr) {
    // Dispatch directly to native recurrent RVM runner when using a Robust Video Matting model!
    if (s.inputNames.size() >= 6 && s.inputNames[0] == "src") {
        return runRvmSessionLocked(s, rgb32f, cfg, outMatte32f, outErr);
    }

    // Determine target H, W for the loaded model
    int inH = 0, inW = 0;
    if (s.inputDims.size() == 4 && s.inputDims[2] > 0 && s.inputDims[3] > 0) {
        inH = static_cast<int>(s.inputDims[2]);
        inW = static_cast<int>(s.inputDims[3]);
    } else if (cfg.mode != ModelMode::Depth) {
        inH = 1024;
        inW = 1024;
    } else {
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

    const size_t planeSize = static_cast<size_t>(inH) * static_cast<size_t>(inW);
    const int64_t shape[4] = {1, 3, inH, inW};

    std::vector<float> bufF32;
    std::vector<uint16_t> bufF16;
    OrtValue* inTensor = nullptr;

    const float invStd0 = 1.0f / kImageNetStd[0];
    const float invStd1 = 1.0f / kImageNetStd[1];
    const float invStd2 = 1.0f / kImageNetStd[2];

    if (s.inputElemType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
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
                shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &inTensor), outErr)) {
            return false;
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
                shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inTensor), outErr)) {
            return false;
        }
    }

    std::vector<const char*> outNamePtrs;
    int primaryOutIdx = 0;
    int skyOutIdx = -1;

    if (cfg.mode == ModelMode::Depth) {
        int depthFound = -1;
        int skyFound = -1;
        for (size_t i = 0; i < s.outputNames.size(); ++i) {
            std::string lo = toLowerAscii(s.outputNames[i]);
            if (lo == "depth" || (depthFound < 0 && lo.find("depth") != std::string::npos)) depthFound = static_cast<int>(i);
            if (lo == "sky" || (skyFound < 0 && lo.find("sky") != std::string::npos)) skyFound = static_cast<int>(i);
        }
        if (depthFound < 0) depthFound = 0;
        outNamePtrs.push_back(s.outputNames[depthFound].c_str());
        primaryOutIdx = 0;
        if (skyFound >= 0 && skyFound != depthFound) {
            outNamePtrs.push_back(s.outputNames[skyFound].c_str());
            skyOutIdx = 1;
        }
    } else {
        int subFound = -1;
        for (size_t i = 0; i < s.outputNames.size(); ++i) {
            std::string lo = toLowerAscii(s.outputNames[i]);
            if (lo == "output_image" || lo == "output" || lo == "mask" || lo == "matte") {
                subFound = static_cast<int>(i);
                break;
            }
        }
        if (subFound < 0) subFound = static_cast<int>(s.outputNames.size()) - 1;
        outNamePtrs.push_back(s.outputNames[subFound].c_str());
        primaryOutIdx = 0;
    }

    const char* inNamePtr = s.inputName.c_str();
    std::vector<OrtValue*> outputs(outNamePtrs.size(), nullptr);

    bool runOk = checkOrt(api_, api_.Run(s.session, nullptr, &inNamePtr, &inTensor, 1,
                                         outNamePtrs.data(), outNamePtrs.size(), outputs.data()), outErr);
    api_.ReleaseValue(inTensor);

    if (!runOk) {
        for (auto* v : outputs) if (v) api_.ReleaseValue(v);
        return false;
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
    bool exOk = extractFloatMat(outputs[primaryOutIdx], primaryMat, outErr);
    if (exOk && skyOutIdx >= 0 && outputs[skyOutIdx]) {
        std::string skyErr;
        extractFloatMat(outputs[skyOutIdx], skyMat, skyErr);
    }
    for (auto* v : outputs) if (v) api_.ReleaseValue(v);

    if (!exOk) return false;

    const int H = primaryMat.rows;
    const int W = primaryMat.cols;
    const size_t N = static_cast<size_t>(H) * static_cast<size_t>(W);
    float* p = primaryMat.ptr<float>(0);

    if (cfg.mode != ModelMode::Depth) {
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
        outMatte32f = primaryMat;
    } else {
        // Auto-detect inverse-depth (disparity) models like Depth Anything V2 / MiDaS / DPT
        // where higher value = CLOSER, vs DA3 metric where higher = FARTHER.
        const bool hasSky = !skyMat.empty() && skyMat.rows == H && skyMat.cols == W;
        const float* skyPtr = hasSky ? skyMat.ptr<float>(0) : nullptr;

        const std::string loPath = toLowerAscii(s.modelPath);
        const std::string loOut = (!outNamePtrs.empty() && outNamePtrs[0]) ? toLowerAscii(outNamePtrs[0]) : std::string{};
        const bool isInverseDisparity =
            (!hasSky) && (loPath.find("v2") != std::string::npos ||
                          loPath.find("midas") != std::string::npos ||
                          loPath.find("dpt") != std::string::npos ||
                          loOut == "predicted_depth");

        std::vector<float> vals(N);
        std::vector<float> ground;
        ground.reserve(N);
        if (isInverseDisparity) {
            // Convert inverse depth (disparity ~ 1/z) into perceptual log-disparity: log(disp + eps) ~ -log(z).
            // Matches DA3 Metric Large's log-depth space so close foreground objects don't wash out midrange subjects!
            std::vector<float> posDisp;
            posDisp.reserve(N / 4 + 16);
            for (size_t i = 0; i < N; i += 4) {
                if (p[i] > 0.0f) posDisp.push_back(p[i]);
            }
            float refHi = 1.0f;
            if (posDisp.size() >= 16) {
                size_t i95 = std::min(posDisp.size() - 1, static_cast<size_t>(posDisp.size() * 0.95));
                std::nth_element(posDisp.begin(), posDisp.begin() + i95, posDisp.end());
                refHi = std::max(1e-3f, posDisp[i95]);
            }
            const float eps = 0.08f * refHi;
            for (size_t i = 0; i < N; ++i) {
                float ld = std::log(std::max(0.0f, p[i]) + eps);
                vals[i] = ld;
                ground.push_back(ld);
            }
        } else {
            for (size_t i = 0; i < N; ++i) {
                float ld = std::log(std::max(1e-4f, p[i]));
                vals[i] = ld;
                if (!hasSky || skyPtr[i] < 0.3f) {
                    ground.push_back(ld);
                }
            }
        }
        if (ground.size() < 16) ground = vals;

        // Robust 5th-95th percentiles + 8% pad (prevents edge limbs/objects from pumping global depth!)
        const size_t idxLo = static_cast<size_t>(ground.size() * 0.05);
        const size_t idxHi = std::min(ground.size() - 1, static_cast<size_t>(ground.size() * 0.95));
        std::nth_element(ground.begin(), ground.begin() + idxLo, ground.end());
        float rawLo = ground[idxLo];
        std::nth_element(ground.begin(), ground.begin() + idxHi, ground.end());
        float rawHi = ground[idxHi];

        const float pad = 0.08f * std::max(1e-4f, rawHi - rawLo);
        rawLo -= pad;
        rawHi += pad;

        const float minSpan = 0.33647224f; // ln(1.4) in log space for both DA3 and DA2 log-disparity
        if ((rawHi - rawLo) < minSpan) {
            float mid = 0.5f * (rawLo + rawHi);
            rawLo = mid - 0.5f * minSpan;
            rawHi = mid + 0.5f * minSpan;
        }

        // Temporally lock (lo, hi) across consecutive frames with deadzone & out-of-order safety!
        float lo = rawLo;
        float hi = rawHi;
        {
            cv::Mat tinyRgb, tinyLuma(36, 64, CV_32FC1);
            cv::resize(resized, tinyRgb, cv::Size(64, 36), 0.0, 0.0, cv::INTER_AREA);
            for (int y = 0; y < 36; ++y) {
                const cv::Vec3f* sr = tinyRgb.ptr<cv::Vec3f>(y);
                float* dr = tinyLuma.ptr<float>(y);
                for (int x = 0; x < 64; ++x) dr[x] = 0.2126f * sr[x][0] + 0.7152f * sr[x][1] + 0.0722f * sr[x][2];
            }

            const std::string rKey = s.modelPath + "|" + std::to_string(cfg.depthLongSide);
            std::lock_guard<std::mutex> lk(depthRangeMutex_);
            DepthRangeState& st = depthRangeStates_[rKey];
            bool sceneCut = !st.initialized || st.prevTinyLuma.empty() ||
                            (std::abs(cfg.frameIndex - st.lastFrameIdx) > 8);
            if (!sceneCut) {
                double meanDiff = cv::mean(cv::abs(tinyLuma - st.prevTinyLuma))[0];
                if (meanDiff > 0.14) sceneCut = true;
            }
            if (sceneCut) {
                st.emaLo = rawLo;
                st.emaHi = rawHi;
                st.initialized = true;
                st.lastFrameIdx = cfg.frameIndex;
                st.prevTinyLuma = tinyLuma;
            } else if (cfg.frameIndex > st.lastFrameIdx) {
                const float curSpan = std::max(minSpan, st.emaHi - st.emaLo);
                const float dz = 0.018f * curSpan;
                constexpr float kAlpha = 0.04f;
                if (std::abs(rawLo - st.emaLo) > dz) {
                    st.emaLo = st.emaLo * (1.0f - kAlpha) + rawLo * kAlpha;
                }
                if (std::abs(rawHi - st.emaHi) > dz) {
                    st.emaHi = st.emaHi * (1.0f - kAlpha) + rawHi * kAlpha;
                }
                st.lastFrameIdx = cfg.frameIndex;
                st.prevTinyLuma = tinyLuma;
            }
            lo = st.emaLo;
            hi = st.emaHi;
        }

        const float invSpan = 1.0f / std::max(1e-5f, hi - lo);

        cv::Mat normDepth(H, W, CV_32FC1);
        float* dst = normDepth.ptr<float>(0);
        for (size_t i = 0; i < N; ++i) {
            float d = std::max(0.0f, std::min(1.0f, (vals[i] - lo) * invSpan));
            if (isInverseDisparity) d = 1.0f - d; // near = 0, far = 1 (matches DA3!)
            if (hasSky && cfg.skyToFar) {
                float t = std::max(0.0f, std::min(1.0f, (skyPtr[i] - 0.2f) / 0.2f));
                float skyW = t * t * (3.0f - 2.0f * t);
                d = d + (1.0f - d) * skyW;
            }
            dst[i] = d;
        }
        outMatte32f = normDepth;
    }

    return true;
}

RawInferenceResult OrtEngine::infer(const cv::Mat& rgb32f, const ModelConfig& cfg) {
    RawInferenceResult res;
    if (rgb32f.empty() || rgb32f.type() != CV_32FC3) {
        res.error = "Invalid input image (expected CV_32FC3)";
        return res;
    }

    SharedOrtLockGuard lk(sharedOrtBridge());

    std::string err;
    if (!ensureRuntimeLocked(err)) {
        res.error = err;
        return res;
    }
    const std::string resolved = resolveModelPath(cfg.mode, cfg.modelsDir, cfg.customModelFile, cfg.preferAccurateDepth);
    if (resolved.empty()) {
        res.error = "Model file not found";
        return res;
    }
    res.modelName = fs::path(resolved).filename().string();

    LoadedSession* sess = getOrCreateSessionLocked(resolved, cfg.device, err);
    if (!sess) {
        res.error = err;
        return res;
    }

    cv::Mat matte;
    if (!runStandardSessionLocked(*sess, rgb32f, cfg, matte, err)) {
        // Automatic fallback to CPU if GPU Run() fails on a specific model
        if (sess->activeProvider.find("CPU") == std::string::npos && cfg.device != ComputeDevice::CpuOnly) {
            std::string fbErr;
            LoadedSession* cpuSess = getOrCreateSessionLocked(resolved, ComputeDevice::CpuOnly, fbErr);
            if (cpuSess && runStandardSessionLocked(*cpuSess, rgb32f, cfg, matte, fbErr)) {
                sess = cpuSess;
            } else {
                res.error = "Run failed: " + err;
                return res;
            }
        } else {
            res.error = "Run failed: " + err;
            return res;
        }
    }

    res.matte32f = matte;
    res.provider = sess->activeProvider;
    res.ok = true;
    return res;
}

std::string OrtEngine::activeModelPath() const {
    SharedOrtLockGuard lk(sharedOrtBridge());
    return lastModelPath_;
}

std::string OrtEngine::activeProvider() const {
    SharedOrtLockGuard lk(sharedOrtBridge());
    return lastProvider_;
}

std::string OrtEngine::runtimeVersion() const {
    SharedOrtLockGuard lk(sharedOrtBridge());
    return ortVersion_;
}

} // namespace aimask
