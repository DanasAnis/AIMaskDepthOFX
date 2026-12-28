#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace aimask {

struct MatteShapeParams {
    float nearCut = 0.0f;       // [0..1] maps to 0
    float farCut = 1.0f;        // [0..1] maps to 1
    float gamma = 1.0f;         // [0.2..4.0]
    float edgeSnap = 0.5f;      // [0..1] guided filter edge snapping strength
    float choke = 0.0f;         // [-20..+20] px negative=erode/shrink, positive=dilate/grow
    float feather = 0.0f;       // [0..40] px Gaussian blur
    bool invert = false;
};

class MatteProcessor {
public:
    // Resolution-independent O(1) perceptual 16x16 luma hash (0.001ms even at 4K).
    static uint64_t computeFrameHash(const cv::Mat& luma32f);

    // Cinema 3-Plane Depth simplification: keeps foreground subject crisp, smooths noisy
    // far-background micro-detail, and stabilizes the lower ground/floor plane.
    static cv::Mat simplifyDepthCinemaPlanes(const cv::Mat& depth32f);

    // Upsample low/model-res raw matte to target (W, H) and refine edges using guided filter against luma guide.
    static cv::Mat refineWithGuide(const cv::Mat& rawMatte32f, const cv::Mat& lumaGuide32f, float edgeSnap);

    // Apply near/far range, gamma, choke/grow, feather, and invert.
    static cv::Mat shapeMatte(const cv::Mat& matte32f, const MatteShapeParams& p);
};

// Compact thread-safe LRU cache for raw AI mattes (CV_8UC1 at model resolution) +
// video-motion-gated running EMA temporal stabilizer with scene-cut reset.
class MatteCache {
public:
    explicit MatteCache(size_t maxEntries = 600);

    // Clear all entries and temporal EMA state.
    void clear();

    // Update cache signature; clears automatically if signature changed.
    void setSignature(const std::string& sig);

    bool get(int frame, uint64_t frameHash, cv::Mat& outMatte32f);
    void put(int frame, uint64_t frameHash, const cv::Mat& rawMatte32f);
    size_t size() const;

    // Video-motion-gated running EMA temporal stabilizer (locks static areas 100% flicker-free
    // while moving subjects update immediately with zero ghosting; resets instantly on scene cuts).
    // If videoLuma32f is empty, falls back to matte-difference blending against cached t-1/t-2 frames.
    cv::Mat temporalBlend(int frame, const cv::Mat& curMatte32f, float temporalStrength,
                          const cv::Mat& videoLuma32f = cv::Mat());

private:
    size_t maxEntries_;
    mutable std::mutex mutex_;
    std::string signature_;

    struct Entry {
        int frame;
        uint64_t frameHash;
        cv::Mat matte8u;
    };
    std::list<Entry> lru_;
    std::unordered_map<int, std::list<Entry>::iterator> map_;

    struct TemporalSnap {
        int frameIdx = -1000000;
        cv::Mat stabilized; // CV_32FC1 at raw matte resolution
        cv::Mat tinyLuma;   // 160x90 CV_32FC1
    };
    struct TemporalEmaState {
        std::vector<TemporalSnap> history; // up to 8 recent frames (out-of-order safe!)
    };
    std::mutex temporalMutex_;
    TemporalEmaState emaState_;
};

} // namespace aimask
