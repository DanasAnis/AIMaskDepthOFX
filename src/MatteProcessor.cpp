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

    // He & Sun (2015) Fast Guided Filter: compute box-filter linear model at 0.5x for >= 720p (~3.5-4x faster)
    // while applying against FULL-RES lumaGuide32f so edges stay 100% pixel-sharp!
    const int fullW = lumaGuide32f.cols;
    const int fullH = lumaGuide32f.rows;
    const bool useSub = (std::max(fullW, fullH) >= 960);

    cv::Mat guideW = lumaGuide32f;
    cv::Mat matteW = upsampled;
    if (useSub) {
        const cv::Size subSz(std::max(16, fullW / 2), std::max(16, fullH / 2));
        cv::resize(lumaGuide32f, guideW, subSz, 0.0, 0.0, cv::INTER_AREA);
        cv::resize(upsampled, matteW, subSz, 0.0, 0.0, cv::INTER_AREA);
    }

    const int workLong = std::max(guideW.cols, guideW.rows);
    int r = std::max(2, std::min(14, static_cast<int>(std::lround(workLong * (0.004f + 0.006f * snap)))));
    const cv::Size ksize(2 * r + 1, 2 * r + 1);
    const float eps = 0.012f * (1.0f - snap) + 0.0008f * snap;

    cv::Mat meanI, meanP, corrI, corrIP;
    cv::boxFilter(guideW, meanI, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);
    cv::boxFilter(matteW, meanP, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);

    cv::Mat II = guideW.mul(guideW);
    cv::Mat IP = guideW.mul(matteW);
    cv::boxFilter(II, corrI, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);
    cv::boxFilter(IP, corrIP, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);

    cv::Mat varI = corrI - meanI.mul(meanI);
    cv::Mat covIP = corrIP - meanI.mul(meanP);

    cv::Mat a = covIP / (varI + eps);
    cv::Mat b = meanP - a.mul(meanI);

    cv::Mat meanA, meanB;
    cv::boxFilter(a, meanA, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);
    cv::boxFilter(b, meanB, CV_32F, ksize, cv::Point(-1, -1), true, cv::BORDER_REPLICATE);

    if (useSub) {
        cv::Mat upA, upB;
        cv::resize(meanA, upA, lumaGuide32f.size(), 0.0, 0.0, cv::INTER_LINEAR);
        cv::resize(meanB, upB, lumaGuide32f.size(), 0.0, 0.0, cv::INTER_LINEAR);
        meanA = std::move(upA);
        meanB = std::move(upB);
    }

    cv::Mat out(fullH, fullW, CV_32FC1);
    const float invSnap = 1.0f - snap;
    cv::parallel_for_(cv::Range(0, fullH), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const float* uRow = upsampled.ptr<float>(y);
            const float* iRow = lumaGuide32f.ptr<float>(y);
            const float* aRow = meanA.ptr<float>(y);
            const float* bRow = meanB.ptr<float>(y);
            float* oRow = out.ptr<float>(y);
            for (int x = 0; x < fullW; ++x) {
                float g = aRow[x] * iRow[x] + bRow[x];
                float v = uRow[x] * invSnap + g * snap;
                oRow[x] = (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
            }
        }
    });
    return out;
}

cv::Mat MatteProcessor::shapeMatte(const cv::Mat& matte32f, const MatteShapeParams& p) {
    cv::Mat out = matte32f.clone();

    const float lo = std::max(0.0f, std::min(0.99f, p.nearCut));
    const float hi = std::max(lo + 0.01f, std::min(1.0f, p.farCut));
    const float invSpan = 1.0f / (hi - lo);
    const float invGamma = 1.0f / std::max(0.15f, std::min(5.0f, p.gamma));
    const bool useGamma = (std::abs(invGamma - 1.0f) > 0.001f);

    if (lo > 0.0001f || hi < 0.9999f || useGamma) {
        constexpr int kLutN = 1024;
        float lut[kLutN + 1];
        if (useGamma) {
            for (int i = 0; i <= kLutN; ++i) {
                lut[i] = std::pow(static_cast<float>(i) / static_cast<float>(kLutN), invGamma);
            }
        }
        const int h = out.rows;
        const int w = out.cols;
        cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                float* row = out.ptr<float>(y);
                for (int x = 0; x < w; ++x) {
                    float v = (row[x] - lo) * invSpan;
                    v = (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
                    if (useGamma) {
                        float f = v * static_cast<float>(kLutN);
                        int i0 = static_cast<int>(f);
                        int i1 = (i0 < kLutN) ? (i0 + 1) : kLutN;
                        float t = f - static_cast<float>(i0);
                        v = lut[i0] * (1.0f - t) + lut[i1] * t;
                    }
                    row[x] = v;
                }
            }
        });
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

    // Motion-adaptive temporal filter (parallelized across rows)
    cv::Mat out(curMatte32f.rows, curMatte32f.cols, CV_32FC1);
    const int h = out.rows;
    const int w = out.cols;
    const float invThresh = 1.0f / 0.25f;
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const float* curPtr = curMatte32f.ptr<float>(y);
            const float* p1Ptr  = hasP1 ? prev1.ptr<float>(y) : nullptr;
            const float* p2Ptr  = hasP2 ? prev2.ptr<float>(y) : nullptr;
            float* dst          = out.ptr<float>(y);
            for (int x = 0; x < w; ++x) {
                float c = curPtr[x];
                float acc = c;
                float wSum = 1.0f;
                if (p1Ptr) {
                    float d1 = std::abs(p1Ptr[x] - c);
                    float m1 = std::max(0.0f, 1.0f - d1 * invThresh);
                    float w1 = t * 0.65f * m1 * m1;
                    acc += p1Ptr[x] * w1;
                    wSum += w1;
                }
                if (p2Ptr) {
                    float d2 = std::abs(p2Ptr[x] - c);
                    float m2 = std::max(0.0f, 1.0f - d2 * invThresh);
                    float w2 = t * 0.35f * m2 * m2;
                    acc += p2Ptr[x] * w2;
                    wSum += w2;
                }
                dst[x] = acc / wSum;
            }
        }
    });
    return out;
}

} // namespace aimask
