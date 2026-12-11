#include "MatteProcessor.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace aimask {

cv::Mat MatteProcessor::refineWithGuide(const cv::Mat& rawMatte32f, const cv::Mat& lumaGuide32f, float edgeSnap) {
    cv::Mat upsampled;
    if (rawMatte32f.size() == lumaGuide32f.size()) {
        upsampled = rawMatte32f.clone();
    } else {
        cv::resize(rawMatte32f, upsampled, lumaGuide32f.size(), 0.0, 0.0, cv::INTER_LINEAR);
    }

    const float snap = std::max(0.0f, std::min(1.0f, edgeSnap));
    if (snap <= 0.005f || lumaGuide32f.empty()) {
        return upsampled;
    }

    // Fast Guided Filter (He et al.): O(1) via boxFilter at working resolution
    // Scale radius with image size (~6..14 px at 1080p)
    const int longSide = std::max(lumaGuide32f.cols, lumaGuide32f.rows);
    int r = std::max(3, std::min(18, static_cast<int>(std::lround(longSide * (0.004f + 0.006f * snap)))));
    const cv::Size ksize(2 * r + 1, 2 * r + 1);
    const float eps = 0.012f * (1.0f - snap) + 0.0008f * snap;

    cv::Mat meanI, meanP, corrI, corrIP;
    cv::boxFilter(lumaGuide32f, meanI, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);
    cv::boxFilter(upsampled, meanP, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);

    cv::Mat II = lumaGuide32f.mul(lumaGuide32f);
    cv::Mat IP = lumaGuide32f.mul(upsampled);
    cv::boxFilter(II, corrI, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);
    cv::boxFilter(IP, corrIP, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);

    cv::Mat varI = corrI - meanI.mul(meanI);
    cv::Mat covIP = corrIP - meanI.mul(meanP);

    cv::Mat a = covIP / (varI + eps);
    cv::Mat b = meanP - a.mul(meanI);

    cv::Mat meanA, meanB;
    cv::boxFilter(a, meanA, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);
    cv::boxFilter(b, meanB, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);

    cv::Mat guided = meanA.mul(lumaGuide32f) + meanB;

    // Blend guided result with raw upsampled according to snap strength
    cv::Mat out;
    cv::addWeighted(upsampled, 1.0f - snap, guided, snap, 0.0, out);
    cv::threshold(out, out, 1.0, 1.0, cv::THRESH_TRUNC);
    cv::max(out, 0.0f, out);
    return out;
}

cv::Mat MatteProcessor::shapeMatte(const cv::Mat& matte32f, const MatteShapeParams& p) {
    cv::Mat out = matte32f.clone();

    const float lo = std::max(0.0f, std::min(0.99f, p.nearCut));
    const float hi = std::max(lo + 0.01f, std::min(1.0f, p.farCut));
    const float invSpan = 1.0f / (hi - lo);
    const float invGamma = 1.0f / std::max(0.15f, std::min(5.0f, p.gamma));

    const bool needRemap = (lo > 0.0001f || hi < 0.9999f || std::abs(invGamma - 1.0f) > 0.001f);
    if (needRemap) {
        const size_t n = static_cast<size_t>(out.rows) * static_cast<size_t>(out.cols);
        float* ptr = out.ptr<float>(0);
        for (size_t i = 0; i < n; ++i) {
            float v = (ptr[i] - lo) * invSpan;
            v = std::max(0.0f, std::min(1.0f, v));
            if (std::abs(invGamma - 1.0f) > 0.001f) {
                v = std::pow(v, invGamma);
            }
            ptr[i] = v;
        }
    }

    // Soft Edge Choke (<0 shrinks matte, >0 expands matte)
    if (std::abs(p.choke) > 0.25f) {
        int rad = std::max(1, std::min(25, static_cast<int>(std::lround(std::abs(p.choke)))));
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * rad + 1, 2 * rad + 1));
        cv::Mat morphed;
        if (p.choke < 0.0f) {
            cv::erode(out, morphed, kernel, cv::Point(-1, -1), 1, cv::BORDER_REPLICATE);
        } else {
            cv::dilate(out, morphed, kernel, cv::Point(-1, -1), 1, cv::BORDER_REPLICATE);
        }
        // Subtle 1px soften to avoid crisp stairsteps from morphological ops
        cv::GaussianBlur(morphed, out, cv::Size(3, 3), 0.75, 0.75, cv::BORDER_REPLICATE);
    }

    // Edge Feather
    if (p.feather > 0.25f) {
        double sigma = std::max(0.3, static_cast<double>(p.feather) * 0.5);
        int k = std::max(3, static_cast<int>(std::ceil(sigma * 3.0)) * 2 + 1);
        k = std::min(k, 81);
        cv::GaussianBlur(out, out, cv::Size(k, k), sigma, sigma, cv::BORDER_REPLICATE);
    }

    if (p.invert) {
        out = 1.0f - out;
    }

    cv::threshold(out, out, 1.0, 1.0, cv::THRESH_TRUNC);
    cv::max(out, 0.0f, out);
    return out;
}

// --- MatteCache ---

MatteCache::MatteCache(size_t maxEntries) : maxEntries_(std::max<size_t>(16, maxEntries)) {}

void MatteCache::clear() {
    std::lock_guard<std::mutex> lk(mutex_);
    lru_.clear();
    map_.clear();
}

void MatteCache::setSignature(const std::string& sig) {
    std::lock_guard<std::mutex> lk(mutex_);
    if (signature_ != sig) {
        signature_ = sig;
        lru_.clear();
        map_.clear();
    }
}

bool MatteCache::get(int frame, cv::Mat& outMatte32f) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = map_.find(frame);
    if (it == map_.end()) return false;
    lru_.splice(lru_.begin(), lru_, it->second);
    it->second->matte8u.convertTo(outMatte32f, CV_32FC1, 1.0 / 255.0);
    return true;
}

void MatteCache::put(int frame, const cv::Mat& rawMatte32f) {
    if (rawMatte32f.empty()) return;
    cv::Mat m8;
    rawMatte32f.convertTo(m8, CV_8UC1, 255.0);

    std::lock_guard<std::mutex> lk(mutex_);
    auto it = map_.find(frame);
    if (it != map_.end()) {
        it->second->matte8u = m8;
        lru_.splice(lru_.begin(), lru_, it->second);
        return;
    }
    lru_.push_front(Entry{frame, m8});
    map_[frame] = lru_.begin();
    while (lru_.size() > maxEntries_) {
        map_.erase(lru_.back().frame);
        lru_.pop_back();
    }
}

size_t MatteCache::size() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return lru_.size();
}

cv::Mat MatteCache::temporalBlend(int frame, const cv::Mat& curMatte32f, float temporalStrength) {
    const float t = std::max(0.0f, std::min(1.0f, temporalStrength));
    if (t <= 0.005f) return curMatte32f;

    cv::Mat prev1, prev2;
    bool hasP1 = get(frame - 1, prev1) && prev1.size() == curMatte32f.size();
    bool hasP2 = get(frame - 2, prev2) && prev2.size() == curMatte32f.size();
    if (!hasP1 && !hasP2) return curMatte32f;

    // Motion-adaptive temporal filter: blends static/slow regions smoothly while rejecting fast motion ghosting
    cv::Mat out = curMatte32f.clone();
    const size_t n = static_cast<size_t>(out.rows) * static_cast<size_t>(out.cols);
    const float* curPtr = curMatte32f.ptr<float>(0);
    const float* p1Ptr = hasP1 ? prev1.ptr<float>(0) : nullptr;
    const float* p2Ptr = hasP2 ? prev2.ptr<float>(0) : nullptr;
    float* dst = out.ptr<float>(0);

    const float motionThresh = 0.25f;
    for (size_t i = 0; i < n; ++i) {
        float c = curPtr[i];
        float acc = c;
        float wSum = 1.0f;
        if (p1Ptr) {
            float d1 = std::abs(p1Ptr[i] - c);
            float m1 = std::max(0.0f, 1.0f - d1 / motionThresh);
            float w1 = t * 0.65f * m1 * m1;
            acc += p1Ptr[i] * w1;
            wSum += w1;
        }
        if (p2Ptr) {
            float d2 = std::abs(p2Ptr[i] - c);
            float m2 = std::max(0.0f, 1.0f - d2 / motionThresh);
            float w2 = t * 0.35f * m2 * m2;
            acc += p2Ptr[i] * w2;
            wSum += w2;
        }
        dst[i] = acc / wSum;
    }
    return out;
}

} // namespace aimask
