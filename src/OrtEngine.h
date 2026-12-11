#pragma once

#include "OrtMinApi.h"
#include <opencv2/core.hpp>

#include <mutex>
#include <string>
#include <vector>

namespace aimask {

enum class ModelMode : int {
    Subject = 0,
    Depth = 1
};

enum class ComputeDevice : int {
    AutoGPU = 0,
    CpuOnly = 1
};

struct ModelConfig {
    ModelMode mode = ModelMode::Subject;
    ComputeDevice device = ComputeDevice::AutoGPU;
    std::string modelsDir;
    std::string customModelFile;
    int depthLongSide = 504; // 364 (Fast) or 504 (Balanced)
    bool skyToFar = true;
};

struct RawInferenceResult {
    cv::Mat matte32f;   // Model-resolution CV_32FC1 in [0, 1]
    bool ok = false;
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
    static std::string resolveModelPath(ModelMode mode, const std::string& modelsDir, const std::string& customFile);

    // Ensure runtime + session are loaded for cfg. Thread-safe.
    bool ensureLoaded(const ModelConfig& cfg, std::string& outStatus);

    // Force unload current session so next call reloads cleanly.
    void unloadSession();

    // Run inference on an RGB float32 image (CV_32FC3 in [0..1], top-to-bottom). Thread-safe.
    RawInferenceResult infer(const cv::Mat& rgb32f, const ModelConfig& cfg);

    std::string activeModelPath() const;
    std::string activeProvider() const;
    std::string runtimeVersion() const;

private:
    bool ensureRuntimeLocked(std::string& outErr);
    void releaseSessionLocked();
    bool createSessionLocked(const std::string& modelPath, ComputeDevice device, std::string& outErr);

    static std::string expandHome(const std::string& path);
    static std::string pluginBinaryDir();
    static uint16_t floatToHalf(float f);
    static float halfToFloat(uint16_t h);

    mutable std::mutex mutex_;

    void* dawnHandle_ = nullptr;
    void* ortHandle_ = nullptr;
    OrtMinApi api_{};
    OrtEnv* env_ = nullptr;
    OrtMemoryInfo* cpuMemInfo_ = nullptr;
    OrtAllocator* defaultAlloc_ = nullptr;
    std::string ortVersion_;
    bool hasWebGPU_ = false;

    OrtSession* session_ = nullptr;
    std::string loadedModelPath_;
    ComputeDevice loadedDevice_ = ComputeDevice::AutoGPU;
    std::string activeProvider_ = "Not loaded";

    std::string inputName_;
    ONNXTensorElementDataType inputElemType_ = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    std::vector<int64_t> inputDims_;

    std::vector<std::string> outputNames_;
};

} // namespace aimask
