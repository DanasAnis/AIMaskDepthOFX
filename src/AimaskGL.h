#pragma once

#include "MatteProcessor.h"

#include <opencv2/core.hpp>

#include <cstdint>
#include <functional>
#include <string>

namespace aimask {

enum class PixelDepth : int {
    Byte8 = 0,
    Short16 = 1,
    Float32 = 2,
    Unknown = 3
};

struct GpuTiming {
    double upMs = 0.0;
    double aiMs = 0.0;
    double gpuMs = 0.0;
    double rdMs = 0.0;
    double totalMs = 0.0;
    bool usedGpu = false;
    std::string gpuName;
};

// Headless Hardware OpenGL 3.3 Core + Dedicated Persistent EGL GPU Worker Thread.
// Dynamically loads libEGL.so.1 & libGL.so.1 via dlopen() (zero extra DT_NEEDED),
// explicitly skips software llvmpipe, and uses a 2-slot VRAM texture pool so
// ONNX AI inference never stalls concurrent GPU threads.
class AimaskGL {
public:
    static AimaskGL& instance();

    // Ensure headless hardware EGL worker thread is initialized. Returns false on software-only systems.
    bool isAvailable();
    std::string gpuName();

    // 3-Stage GPU Offload Pipeline for CPU-buffer OpenFX hosts (e.g. Lightworks):
    //   Stage 1 (EGL thread): Upload src -> GPU downsample <= 640px RGB+Luma for AI
    //   Stage 2 (Caller thread, GPU lock FREE): Run aiCallback(tinyRgb32f, tinyLuma32f) -> rawMatte32f
    //   Stage 3 (EGL thread): GPU Guided Filter + Matte Shaping + Choke/Feather + Compositing -> readback dst
    // Returns false if hardware EGL is unavailable (caller should fall back to CPU).
    // If aiCallback returns an empty cv::Mat, GPU writes pass-through and returns true.
    bool renderCpuOffload(
        const uint8_t* srcData, int srcRowBytes,
        uint8_t* dstData, int dstRowBytes,
        PixelDepth depth, int w, int h, bool flipY,
        const MatteShapeParams& shape,
        int outputMode,
        int aiMaxLongSide,
        const std::function<cv::Mat(const cv::Mat& tinyRgb32f, const cv::Mat& tinyLuma32f)>& aiCallback,
        GpuTiming* outTiming = nullptr);

private:
    AimaskGL() = default;
    AimaskGL(const AimaskGL&) = delete;
    AimaskGL& operator=(const AimaskGL&) = delete;
};

} // namespace aimask
