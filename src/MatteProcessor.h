#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>

namespace aimask {

struct MatteShapeParams {
    float nearCut = 0.0f;       // [0..1] maps to 0
    float farCut = 1.0f;        // [0..1] maps to 1
    float gamma = 1.0f;         // [0.2..4.0]
    float edgeSnap = 0.5f;      // [0..1] guided filter edge snapping strength
    float choke = 0.0f;         // [-15..+15] px negative=erode/shrink, positive=dilate/grow
    float feather = 0.0f;       // [0..40] px Gaussian blur
    bool invert = false;
};

class MatteProcessor {
public:
    // Upsample low/model-res raw matte to target (W, H) and refine edges using guided filter against luma guide.
    static cv::Mat refineWithGuide(const cv::Mat& rawMatte32f, const cv::Mat& lumaGuide32f, float edgeSnap);

    // Apply near/far range, gamma, choke/grow, feather, and invert.
    static cv::Mat shapeMatte(const cv::Mat& matte32f, const MatteShapeParams& p);
};

// Compact thread-safe LRU cache for raw AI mattes (stored as single-channel 8-bit CV_8UC1 at model resolution).
class MatteCache {
public:
    explicit MatteCache(size_t maxEntries = 600);

    // Clear all entries (e.g., when model or mode changes).
    void clear();

    // Update cache signature; clears automatically if signature changed.
    void setSignature(const std::string& sig);

    bool get(int frame, cv::Mat& outMatte32f);
    void put(int frame, const cv::Mat& rawMatte32f);
    size_t size() const;

    // Edge-aware temporal blend with cached previous frames (t-1, t-2) if present.
    cv::Mat temporalBlend(int frame, const cv::Mat& curMatte32f, float temporalStrength);

private:
    size_t maxEntries_;
    mutable std::mutex mutex_;
    std::string signature_;

    struct Entry {
        int frame;
        cv::Mat matte8u;
    };
    std::list<Entry> lru_;
    std::unordered_map<int, std::list<Entry>::iterator> map_;
};

} // namespace aimask
