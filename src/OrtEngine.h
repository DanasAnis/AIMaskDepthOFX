#pragma once

#include "OrtMinApi.h"
#include <opencv2/core.hpp>

#include <array>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace aimask {

enum class ModelMode : int {
    Subject = 0,
    Depth = 1,
    PeopleRvm = 2
};

enum class ComputeDevice : int {
    AutoGPU = 0,
    CpuOnly = 1,
    WebGpuOnly = 2
};

struct ModelConfig {
    ModelMode mode = ModelMode::Subject;
    ComputeDevice device = ComputeDevice::AutoGPU;
    std::string modelsDir;
    std::string customModelFile;
    int depthLongSide = 504; // Depth: 364/504/644; RVM: 384/448/512
    bool preferAccurateDepth = false; // true => prefer DA3 Metric Large over DA2 Small
    bool skyToFar = true;
    int frameIndex = 0;      // Used for RVM recurrent state & temporally locked depth bounds
};

struct RawInferenceResult {
    cv::Mat matte32f;   // Model-resolution CV_32FC1 in [0, 1]
    bool ok = false;
    std::string provider;
    std::string modelName;
    std::string error;
};

class OrtEngine {
public:
    OrtEngine();
    ~OrtEngine();

    OrtEngine(const OrtEngine&) = delete;
    OrtEngine& operator=(const OrtEngine&) = delete;

    // Locate default models directory (returns empty if none exists).
    static std::string defaultModelsDir();

    // Resolve a .onnx file path given mode, folder, and optional explicit file override.
    // Uses a fast in-memory 5s TTL cache to avoid disk scans on every slider drag.
    static std::string resolveModelPath(ModelMode mode, const std::string& modelsDir, const std::string& customFile,
                                        bool preferAccurateDepth = false);

    // Clear the in-memory model path scan cache (e.g., after Browse or Verify buttons).
    static void invalidateResolveCache();

    // Ensure runtime + session are loaded for cfg. Thread-safe.
    bool ensureLoaded(const ModelConfig& cfg, std::string& outStatus);

    // Force unload all cached sessions and recurrent/depth-bound states so next call reloads cleanly.
    void unloadSession();

    // Reset temporal depth bounds and RVM recurrent memory (e.g. when clearing cache).
    void resetTemporalStates();

    // Run inference on an RGB float32 image (CV_32FC3 in [0..1], top-to-bottom). Thread-safe.
    RawInferenceResult infer(const cv::Mat& rgb32f, const ModelConfig& cfg);

    std::string activeModelPath() const;
    std::string activeProvider() const;
    std::string runtimeVersion() const;

private:
    struct LoadedSession {
        std::string modelPath;
        ComputeDevice requestedDevice = ComputeDevice::AutoGPU;
        std::string activeProvider = "Not loaded";
        OrtSession* session = nullptr;

        std::string inputName;
        std::vector<std::string> inputNames;
        ONNXTensorElementDataType inputElemType = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        std::vector<int64_t> inputDims;
        std::vector<std::string> outputNames;
    };

    struct RvmRecurrentState {
        bool valid = false;
        int lastFrameIdx = -1000000;
        int w = 0;
        int h = 0;
        cv::Mat prevTinyLuma; // 64x36 CV_32FC1 for instant scene-cut resets
        std::array<std::vector<int64_t>, 4> dims;
        std::array<std::vector<float>, 4> rF32;
        std::array<std::vector<uint16_t>, 4> rF16;
    };

    struct DepthRangeState {
        bool initialized = false;
        int lastFrameIdx = -1000000;
        float emaLo = 0.0f;
        float emaHi = 1.0f;
        cv::Mat prevTinyLuma; // 64x36 CV_32FC1 for scene-cut reset
    };

    bool ensureRuntimeLocked(std::string& outErr);
    void releaseSessionObjLocked(LoadedSession& s);
    LoadedSession* getOrCreateSessionLocked(const std::string& modelPath, ComputeDevice device, std::string& outErr);
    bool runRvmSessionLocked(LoadedSession& s, const cv::Mat& rgb32f, const ModelConfig& cfg,
                             cv::Mat& outMatte32f, std::string& outErr);
    bool runStandardSessionLocked(LoadedSession& s, const cv::Mat& rgb32f, const ModelConfig& cfg,
                                  cv::Mat& outMatte32f, std::string& outErr);

    static std::string expandHome(const std::string& path);
    static std::string pluginBinaryDir();
    static uint16_t floatToHalf(float f);
    static float halfToFloat(uint16_t h);

    void* dawnHandle_ = nullptr;
    void* ortHandle_ = nullptr;
    OrtMinApi api_{};
    OrtEnv* env_ = nullptr;
    OrtMemoryInfo* cpuMemInfo_ = nullptr;
    OrtAllocator* defaultAlloc_ = nullptr;
    std::string ortVersion_;
    bool hasCuda_ = false;
    bool hasWebGPU_ = false;

    // Warm LRU session pool (up to 4 simultaneous sessions: Subject + Depth + RVM + Custom)
    std::list<LoadedSession> sessions_;
    std::string lastModelPath_;
    std::string lastProvider_ = "Not loaded";

    std::unordered_map<std::string, RvmRecurrentState> rvmStates_;
    std::mutex depthRangeMutex_;
    std::unordered_map<std::string, DepthRangeState> depthRangeStates_;
};

} // namespace aimask
