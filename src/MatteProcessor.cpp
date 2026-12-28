#include "MatteProcessor.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace aimask {

namespace {

uint64_t fnv1a64(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace

uint64_t MatteProcessor::computeFrameHash(const cv::Mat& luma32f) {
    if (luma32f.empty()) return 0;
    const int w = luma32f.cols;
    const int h = luma32f.rows;
    uint8_t quant[256];
    for (int gy = 0; gy < 16; ++gy) {
        const int y = (gy * h + h / 2) / 16;
        const float* row = luma32f.ptr<float>(std::min(h - 1, y));
        for (int gx = 0; gx < 16; ++gx) {
            const int x = (gx * w + w / 2) / 16;
            float val = row[std::min(w - 1, x)];
            int v = static_cast<int>(std::max(0.0f, std::min(1.0f, val)) * 63.0f + 0.5f);
            quant[gy * 16 + gx] = static_cast<uint8_t>(v);
        }
    }
    return fnv1a64(quant, sizeof(quant));
}

cv::Mat MatteProcessor::simplifyDepthCinemaPlanes(const cv::Mat& depth32f) {
    if (depth32f.empty()) return depth32f;
    const int w = depth32f.cols;
    const int h = depth32f.rows;

    // 1. Estimate adaptive foreground cutoff (p25 + margin) so DA2-Small & DA3-Large both keep
    //    foreground subjects razor-sharp without background haze bleeding in!
    std::vector<float> samp;
    const int stepY = std::max(1, h / 32);
    const int stepX = std::max(1, w / 32);
    samp.reserve(1200);
    for (int y = 0; y < h; y += stepY) {
        const float* r = depth32f.ptr<float>(y);
        for (int x = 0; x < w; x += stepX) samp.push_back(r[x]);
    }
    float fgCut = 0.48f;
    if (samp.size() >= 16) {
        const size_t i25 = samp.size() / 4;
        std::nth_element(samp.begin(), samp.begin() + i25, samp.end());
        fgCut = std::max(0.42f, std::min(0.62f, samp[i25] + 0.16f));
    }

    // 2. Foreground-masked normalized Gaussian for halo-free background smoothing
    cv::Mat bgWeight(h, w, CV_32FC1);
    cv::Mat bgWeighted(h, w, CV_32FC1);
    const float cutLo = fgCut - 0.08f;
    const float invCutSpan = 1.0f / 0.22f;
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const float* dRow = depth32f.ptr<float>(y);
            float* wRow = bgWeight.ptr<float>(y);
            float* wdRow = bgWeighted.ptr<float>(y);
            for (int x = 0; x < w; ++x) {
                float d = dRow[x];
                float t = std::max(0.0f, std::min(1.0f, (d - cutLo) * invCutSpan));
                float bw = t * t * (3.0f - 2.0f * t);
                wRow[x] = bw;
                wdRow[x] = d * bw;
            }
        }
    });

    const double bgSig = std::max(3.0, static_cast<double>(std::max(w, h)) * 0.036);
    cv::Mat blurW, blurWD;
    cv::GaussianBlur(bgWeight, blurW, cv::Size(0, 0), bgSig, bgSig, cv::BORDER_REPLICATE);
    cv::GaussianBlur(bgWeighted, blurWD, cv::Size(0, 0), bgSig, bgSig, cv::BORDER_REPLICATE);

    // 3. Subtle foreground micro-calm (keeps subject silhouette 100% crisp)
    const double fgSig = std::max(0.8, static_cast<double>(std::max(w, h)) * 0.0035);
    cv::Mat fgCalm;
    cv::GaussianBlur(depth32f, fgCalm, cv::Size(0, 0), fgSig, fgSig, cv::BORDER_REPLICATE);

    // 4. Foreground-masked horizontal floor-plane stabilizer
    const double flSigX = std::max(4.0, static_cast<double>(w) * 0.050);
    const double flSigY = std::max(1.5, static_cast<double>(h) * 0.014);
    cv::Mat flBlurW, flBlurWD;
    cv::GaussianBlur(bgWeight, flBlurW, cv::Size(0, 0), flSigX, flSigY, cv::BORDER_REPLICATE);
    cv::GaussianBlur(bgWeighted, flBlurWD, cv::Size(0, 0), flSigX, flSigY, cv::BORDER_REPLICATE);

    cv::Mat out(h, w, CV_32FC1);
    const float invH = 1.0f / static_cast<float>(std::max(1, h - 1));
    cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const float* fgRow  = fgCalm.ptr<float>(y);
            const float* bwRow  = bgWeight.ptr<float>(y);
            const float* bWRow  = blurW.ptr<float>(y);
            const float* bWDRow = blurWD.ptr<float>(y);
            const float* fWRow  = flBlurW.ptr<float>(y);
            const float* fWDRow = flBlurWD.ptr<float>(y);
            float* oRow         = out.ptr<float>(y);
            const float ny = static_cast<float>(y) * invH;
            float floorT = std::max(0.0f, std::min(1.0f, (ny - 0.68f) * (1.0f / 0.28f)));
            floorT = floorT * floorT * (3.0f - 2.0f * floorT);

            for (int x = 0; x < w; ++x) {
                float dFg = fgRow[x];
                float bgW = bwRow[x];
                float dBg = (bWRow[x] > 1e-3f) ? (bWDRow[x] / bWRow[x]) : dFg;

                float d = dFg * (1.0f - bgW * 0.85f) + dBg * (bgW * 0.85f);

                if (floorT > 0.001f && bgW > 0.05f && fWRow[x] > 1e-3f) {
                    float dFl = fWDRow[x] / fWRow[x];
                    float fw = floorT * 0.45f * bgW;
                    d = d * (1.0f - fw) + dFl * fw;
                }

                float s = d * d * (3.0f - 2.0f * d);
                d = d * 0.70f + s * 0.30f;
                oRow[x] = (d < 0.0f) ? 0.0f : ((d > 1.0f) ? 1.0f : d);
            }
        }
    });
    return out;
}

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

    // He & Sun (2015) Fast Guided Filter: compute box-filter linear model at <= 640px long side
    // while applying against FULL-RES lumaGuide32f so edges stay 100% pixel-sharp (matches GPU exact params!)
    const int fullW = lumaGuide32f.cols;
    const int fullH = lumaGuide32f.rows;
    const int maxDim = std::max(fullW, fullH);
    int subW = fullW, subH = fullH;
    if (maxDim > 640) {
        const float sc = 640.0f / static_cast<float>(maxDim);
        subW = std::max(32, static_cast<int>(std::lround(fullW * sc)));
        subH = std::max(32, static_cast<int>(std::lround(fullH * sc)));
    }
    const bool useSub = (subW != fullW || subH != fullH);

    cv::Mat guideW = lumaGuide32f;
    cv::Mat matteW;
    if (useSub) {
        cv::resize(lumaGuide32f, guideW, cv::Size(subW, subH), 0.0, 0.0, cv::INTER_AREA);
    }
    if (rawMatte32f.cols == subW && rawMatte32f.rows == subH) {
        matteW = rawMatte32f;
    } else {
        int interp = (subW < rawMatte32f.cols || subH < rawMatte32f.rows) ? cv::INTER_AREA : cv::INTER_LINEAR;
        cv::resize(rawMatte32f, matteW, cv::Size(subW, subH), 0.0, 0.0, interp);
    }

    const int workLong = std::max(subW, subH);
    const int r = std::max(2, std::min(12, static_cast<int>(std::lround(workLong * (0.005f + 0.007f * snap)))));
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

    cv::Mat a = covIP / (cv::max(varI, 0.0f) + eps);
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
    {
        std::lock_guard<std::mutex> lk(mutex_);
        lru_.clear();
        map_.clear();
    }
    {
        std::lock_guard<std::mutex> tlk(temporalMutex_);
        emaState_ = TemporalEmaState{};
    }
}

void MatteCache::setSignature(const std::string& sig) {
    bool changed = false;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (signature_ != sig) {
            signature_ = sig;
            lru_.clear();
            map_.clear();
            changed = true;
        }
    }
    if (changed) {
        std::lock_guard<std::mutex> tlk(temporalMutex_);
        emaState_ = TemporalEmaState{};
    }
}

bool MatteCache::get(int frame, uint64_t frameHash, cv::Mat& outMatte32f) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = map_.find(frame);
    if (it == map_.end()) return false;
    if (frameHash != 0 && it->second->frameHash != 0 && it->second->frameHash != frameHash) {
        return false;
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    it->second->matte8u.convertTo(outMatte32f, CV_32FC1, 1.0 / 255.0);
    return true;
}

void MatteCache::put(int frame, uint64_t frameHash, const cv::Mat& rawMatte32f) {
    if (rawMatte32f.empty()) return;
    cv::Mat m8;
    rawMatte32f.convertTo(m8, CV_8UC1, 255.0);

    std::lock_guard<std::mutex> lk(mutex_);
    auto it = map_.find(frame);
    if (it != map_.end()) {
        it->second->frameHash = frameHash;
        it->second->matte8u = m8;
        lru_.splice(lru_.begin(), lru_, it->second);
        return;
    }
    lru_.push_front(Entry{frame, frameHash, m8});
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

cv::Mat MatteCache::temporalBlend(int frame, const cv::Mat& curMatte32f, float temporalStrength,
                                  const cv::Mat& videoLuma32f) {
    const float t = std::max(0.0f, std::min(1.0f, temporalStrength));
    if (t <= 0.005f || curMatte32f.empty()) return curMatte32f;

    // Video-motion-gated running EMA stabilizer with 8-frame ring history:
    // Gates blending by ACTUAL video luminance change |luma_t - luma_neighbor| instead of matte flicker,
    // AND handles out-of-order multi-threaded host rendering (e.g. 0, 2, 1, 4, 3) without ever wiping EMA!
    if (!videoLuma32f.empty()) {
        cv::Mat curTiny;
        cv::resize(videoLuma32f, curTiny, cv::Size(160, 90), 0.0, 0.0, cv::INTER_AREA);

        std::lock_guard<std::mutex> lk(temporalMutex_);
        TemporalEmaState& st = emaState_;

        // 1. Slider drag / re-render on exact same frame: return previously stabilized matte (zero double-blend!)
        for (const auto& snap : st.history) {
            if (snap.frameIdx == frame && snap.stabilized.size() == curMatte32f.size() && !snap.tinyLuma.empty()) {
                double sameDiff = cv::mean(cv::abs(curTiny - snap.tinyLuma))[0];
                if (sameDiff < 0.005) {
                    return snap.stabilized.clone();
                }
            }
        }

        // 2. Find temporally closest same-scene neighbor within +-6 frames (prefers past frame on ties)
        int bestIdx = -1;
        int bestDist = 999999;
        bool bestIsPast = false;
        cv::Mat bestLumaDiff;
        for (int i = 0; i < static_cast<int>(st.history.size()); ++i) {
            const auto& snap = st.history[i];
            if (snap.frameIdx == frame || snap.stabilized.size() != curMatte32f.size() || snap.tinyLuma.empty()) continue;
            const int dist = std::abs(frame - snap.frameIdx);
            if (dist < 1 || dist > 6) continue;
            cv::Mat ld = cv::abs(curTiny - snap.tinyLuma);
            double meanSceneDiff = cv::mean(ld)[0];
            if (meanSceneDiff > 0.14) continue; // Hard scene cut -> ignore!
            const bool isPast = (snap.frameIdx < frame);
            if (dist < bestDist || (dist == bestDist && isPast && !bestIsPast)) {
                bestDist = dist;
                bestIsPast = isPast;
                bestIdx = i;
                bestLumaDiff = std::move(ld);
            }
        }

        auto storeSnap = [&](const cv::Mat& stab) {
            for (auto& snap : st.history) {
                if (snap.frameIdx == frame) {
                    snap.stabilized = stab.clone();
                    snap.tinyLuma = curTiny;
                    return;
                }
            }
            if (st.history.size() >= 8) {
                int evictIdx = 0;
                int maxDist = -1;
                for (int i = 0; i < static_cast<int>(st.history.size()); ++i) {
                    int d = std::abs(frame - st.history[i].frameIdx);
                    if (d > maxDist) { maxDist = d; evictIdx = i; }
                }
                st.history[evictIdx] = TemporalSnap{frame, stab.clone(), curTiny};
            } else {
                st.history.push_back(TemporalSnap{frame, stab.clone(), curTiny});
            }
        };

        if (bestIdx < 0) {
            storeSnap(curMatte32f);
            return curMatte32f;
        }

        cv::GaussianBlur(bestLumaDiff, bestLumaDiff, cv::Size(5, 5), 1.1, 1.1, cv::BORDER_REPLICATE);
        cv::Mat motionMap;
        cv::resize(bestLumaDiff, motionMap, curMatte32f.size(), 0.0, 0.0, cv::INTER_LINEAR);

        const cv::Mat& refStab = st.history[bestIdx].stabilized;
        cv::Mat out(curMatte32f.size(), CV_32FC1);
        const int h = curMatte32f.rows;
        const int w = curMatte32f.cols;
        const float distDecay = (bestDist <= 1) ? 1.0f : std::pow(0.86f, static_cast<float>(bestDist - 1));
        const float maxKeep = std::min(0.94f, (0.30f + 0.64f * t) * distDecay);

        cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const float* cRow = curMatte32f.ptr<float>(y);
                const float* pRow = refStab.ptr<float>(y);
                const float* mRow = motionMap.ptr<float>(y);
                float* dRow       = out.ptr<float>(y);
                for (int x = 0; x < w; ++x) {
                    float c = cRow[x];
                    float p = pRow[x];
                    float ld = mRow[x];
                    float mt = std::max(0.0f, std::min(1.0f, (ld - 0.02f) * (1.0f / 0.08f)));
                    float motion = mt * mt * (3.0f - 2.0f * mt);
                    float keep = maxKeep * (1.0f - motion);
                    float dd = std::abs(c - p);
                    if (dd > 0.35f && ld > 0.012f) {
                        keep *= 0.25f;
                    }
                    dRow[x] = p * keep + c * (1.0f - keep);
                }
            }
        });

        storeSnap(out);
        return out;
    }

    // Legacy fallback when video luma is not provided
    cv::Mat prev1, prev2;
    bool hasP1 = get(frame - 1, 0, prev1) && prev1.size() == curMatte32f.size();
    bool hasP2 = get(frame - 2, 0, prev2) && prev2.size() == curMatte32f.size();
    if (!hasP1 && !hasP2) return curMatte32f;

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
