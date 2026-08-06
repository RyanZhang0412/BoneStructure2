#include "PoseEstimator.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>

#include <opencv2/imgproc.hpp>

namespace bs2 {

namespace {

constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kStd[3]  = {0.229f, 0.224f, 0.225f};

}  // namespace

PoseEstimator::PoseEstimator(Ort::Env& env) : env_(env) {}
PoseEstimator::~PoseEstimator() = default;

bool PoseEstimator::load(const Config& cfg) {
    cfg_ = cfg;

    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(std::max(1, cfg.num_threads));
    opts.SetInterOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    auto loadOne = [&](const std::string& path, Ort::Session& sess,
                       std::vector<std::string>& inN, std::vector<std::string>& outN) -> bool {
        if (path.empty()) return false;
        try {
            std::wstring wpath(path.begin(), path.end());
            sess = Ort::Session(env_, wpath.c_str(), opts);
        } catch (const Ort::Exception& e) {
            std::cerr << "[PoseEstimator] load failed: " << path << "\n  " << e.what() << "\n";
            return false;
        }
        Ort::AllocatorWithDefaultOptions a;
        inN.clear();
        outN.clear();
        for (size_t i = 0; i < sess.GetInputCount(); ++i)
            inN.emplace_back(sess.GetInputNameAllocated(i, a).get());
        for (size_t i = 0; i < sess.GetOutputCount(); ++i)
            outN.emplace_back(sess.GetOutputNameAllocated(i, a).get());
        return true;
    };

    if (!loadOne(cfg.rtmdet_model, det_, det_in_, det_out_)) return false;
    if (!loadOne(cfg.rtmpose_model, rtmpose_, rtp_in_, rtp_out_)) return false;

    auto readInSize = [](Ort::Session& s, int& W, int& H) {
        if (s.GetInputCount() == 0) return;
        auto shape = s.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (shape.size() == 4) {
            if (shape[2] > 0) H = (int)shape[2];
            if (shape[3] > 0) W = (int)shape[3];
        }
    };
    readInSize(det_, det_W_, det_H_);
    readInSize(rtmpose_, rtp_W_, rtp_H_);
    if (det_W_ <= 0) det_W_ = 320;
    if (det_H_ <= 0) det_H_ = 320;

    std::cerr << "[PoseEstimator] rtmdet+rtmpose"
              << " mode=" << (isDualMode() ? "dual" : "single")
              << " det_in=" << det_W_ << "x" << det_H_
              << " rtm_in=" << rtp_W_ << "x" << rtp_H_
              << " det_max=" << std::max(1, cfg.det_max) << "\n";
    if (isDualMode())
        cfg_.max_persons = std::max(2, cfg_.max_persons);
    return true;
}

bool PoseEstimator::parseDualMode(const std::string& s) {
    std::string t;
    t.reserve(s.size());
    for (char c : s) {
        if (c >= 'A' && c <= 'Z') t.push_back((char)(c - 'A' + 'a'));
        else t.push_back(c);
    }
    return t == "dual" || t == "two" || t == "2" || t == "multi";
}

bool PoseEstimator::isDualMode() const {
    return parseDualMode(cfg_.person_mode) || cfg_.max_persons >= 2;
}

void PoseEstimator::setPersonMode(const std::string& mode) {
    cfg_.person_mode = mode;
    if (isDualMode()) {
        cfg_.max_persons = std::max(2, cfg_.max_persons);
        clearLock();  // single-person ID does not apply in dual
    } else {
        cfg_.max_persons = 1;
        clearLock();
    }
}

float PoseEstimator::iouOf(const Detection& a, const Detection& b) {
    float ax1 = a.cx - a.w / 2.f, ay1 = a.cy - a.h / 2.f;
    float ax2 = a.cx + a.w / 2.f, ay2 = a.cy + a.h / 2.f;
    float bx1 = b.cx - b.w / 2.f, by1 = b.cy - b.h / 2.f;
    float bx2 = b.cx + b.w / 2.f, by2 = b.cy + b.h / 2.f;
    float ix = std::max(0.f, std::min(ax2, bx2) - std::max(ax1, bx1));
    float iy = std::max(0.f, std::min(ay2, by2) - std::max(ay1, by1));
    float inter = ix * iy;
    float ua = a.w * a.h + b.w * b.h - inter;
    return ua > 0 ? inter / ua : 0.f;
}

float PoseEstimator::medianDepthMm(const cv::Mat& depth, const Detection& box) const {
    if (depth.empty() || depth.type() != CV_16UC1) return -1.f;
    const int W = depth.cols, H = depth.rows;
    float x1 = box.cx - 0.22f * box.w;
    float x2 = box.cx + 0.22f * box.w;
    float y1 = box.cy - 0.15f * box.h;
    float y2 = box.cy + 0.20f * box.h;
    int ix1 = std::clamp((int)std::floor(x1), 0, W - 1);
    int ix2 = std::clamp((int)std::ceil(x2), 0, W - 1);
    int iy1 = std::clamp((int)std::floor(y1), 0, H - 1);
    int iy2 = std::clamp((int)std::ceil(y2), 0, H - 1);
    if (ix2 <= ix1 || iy2 <= iy1) return -1.f;

    // Wide range for display / nearest ranking; pose lock still uses depthInRange().
    constexpr float zmin = 200.f;
    constexpr float zmax = 8000.f;
    std::vector<uint16_t> vals;
    vals.reserve((size_t)(ix2 - ix1 + 1) * (iy2 - iy1 + 1) / 4);
    for (int y = iy1; y <= iy2; y += 2) {
        const uint16_t* row = depth.ptr<uint16_t>(y);
        for (int x = ix1; x <= ix2; x += 2) {
            uint16_t z = row[x];
            if (z >= zmin && z <= zmax) vals.push_back(z);
        }
    }
    if (vals.size() < 8) return -1.f;
    size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + (std::ptrdiff_t)mid, vals.end());
    return (float)vals[mid];
}

int PoseEstimator::pickNearest(const cv::Mat& depth,
                               const std::vector<Detection>& dets,
                               int imgW) const {
    auto idxs = pickNearestN(depth, dets, imgW, 1, /*enforceXBand=*/true);
    return idxs.empty() ? -1 : idxs.front();
}

std::vector<int> PoseEstimator::pickNearestN(const cv::Mat& depth,
                                             const std::vector<Detection>& dets,
                                             int imgW, int n,
                                             bool enforceXBand) const {
    std::vector<int> out;
    if (dets.empty() || n <= 0) return out;
    struct Cand { int i; float z; };
    std::vector<Cand> cands;
    cands.reserve(dets.size());
    for (int i = 0; i < (int)dets.size(); ++i) {
        if (enforceXBand && !inValidXBand(dets[i].cx, imgW)) continue;
        float z = medianDepthMm(depth, dets[i]);
        if (z < cfg_.min_depth_mm || z > cfg_.max_depth_mm) continue;
        cands.push_back({i, z});
    }
    std::sort(cands.begin(), cands.end(),
              [](const Cand& a, const Cand& b) { return a.z < b.z; });
    const int take = std::min(n, (int)cands.size());
    out.reserve((size_t)take);
    for (int k = 0; k < take; ++k) out.push_back(cands[k].i);
    return out;
}

cv::Rect PoseEstimator::featureRoi(const Detection& box, int imgW, int imgH) {
    float x1 = box.cx - 0.35f * box.w;
    float x2 = box.cx + 0.35f * box.w;
    float y1 = box.cy - 0.50f * box.h;
    float y2 = box.cy - 0.02f * box.h;
    cv::Rect r((int)std::floor(x1), (int)std::floor(y1),
               (int)std::ceil(x2 - x1), (int)std::ceil(y2 - y1));
    return r & cv::Rect(0, 0, imgW, imgH);
}

bool PoseEstimator::makeFeature(const cv::Mat& bgr, const Detection& box, cv::Mat& outHist) {
    if (bgr.empty()) return false;
    cv::Rect roi = featureRoi(box, bgr.cols, bgr.rows);
    if (roi.width < 12 || roi.height < 12) return false;
    cv::Mat hsv;
    cv::cvtColor(bgr(roi), hsv, cv::COLOR_BGR2HSV);
    const int hBins = 30, sBins = 32;
    int histSize[] = {hBins, sBins};
    float hRange[] = {0.f, 180.f};
    float sRange[] = {0.f, 256.f};
    const float* ranges[] = {hRange, sRange};
    int channels[] = {0, 1};
    cv::calcHist(&hsv, 1, channels, cv::Mat(), outHist, 2, histSize, ranges, true, false);
    cv::normalize(outHist, outHist, 0, 1, cv::NORM_MINMAX);
    return true;
}

float PoseEstimator::featureScore(const cv::Mat& bgr, const Detection& box) const {
    if (feat_hist_.empty() || bgr.empty()) return 0.f;
    cv::Mat hist;
    if (!makeFeature(bgr, box, hist)) return 0.f;
    double corr = cv::compareHist(feat_hist_, hist, cv::HISTCMP_CORREL);
    return (float)std::clamp(corr, 0.0, 1.0);
}

int PoseEstimator::pickByFeature(const cv::Mat& bgr, const std::vector<Detection>& dets) {
    if (dets.empty() || feat_hist_.empty()) return -1;
    int best = -1;
    float bestScore = -1.f;
    float bestFeat = 0.f;
    for (int i = 0; i < (int)dets.size(); ++i) {
        if (!inValidXBand(dets[i].cx, bgr.cols)) continue;
        float feat = featureScore(bgr, dets[i]);
        // Hard gate: never accept on IoU alone (that steals lock onto neighbors).
        if (feat < cfg_.lock_min_feat) continue;

        float iou = iouOf(dets[i], tracked_);
        float score = cfg_.lock_w_feat * feat + cfg_.lock_w_iou * iou;
        if (score > bestScore) {
            bestScore = score;
            bestFeat = feat;
            best = i;
        }
    }
    last_feat_score_ = best >= 0 ? bestFeat : 0.f;
    if (best >= 0 && bestScore < cfg_.lock_min_score) return -1;
    return best;
}

bool PoseEstimator::depthInRange(float z) const {
    return z >= cfg_.min_depth_mm && z <= cfg_.max_depth_mm;
}

bool PoseEstimator::inValidXBand(float cx, int imgW) const {
    // Dual mode: full frame is valid (no side band).
    if (isDualMode()) return true;
    if (imgW <= 0) return true;
    float lo = std::clamp(cfg_.valid_x_min_frac, 0.f, 1.f);
    float hi = std::clamp(cfg_.valid_x_max_frac, 0.f, 1.f);
    if (hi < lo) std::swap(lo, hi);
    // Disabled when band covers full width.
    if (lo <= 0.f && hi >= 1.f) return true;
    const float nx = cx / (float)imgW;
    return nx >= lo && nx <= hi;
}

bool PoseEstimator::tryAutoLock(const cv::Mat& bgr, const Detection& d) {
    // Only when no registered identity yet.
    if (!feat_hist_.empty()) return false;
    if (!makeFeature(bgr, d, feat_hist_)) return false;
    tracked_ = d;
    locked_ = true;
    awaiting_return_ = false;
    lost_frames_ = 0;
    last_feat_score_ = 1.f;
    return true;
}

void PoseEstimator::pauseForReturn() {
    // Keep appearance ID; stop measuring until the same person returns.
    if (!awaiting_return_)
        lost_since_ = std::chrono::steady_clock::now();
    locked_ = false;
    awaiting_return_ = true;
    last_pose_complete_ = false;
    lost_frames_ = 0;
}

bool PoseEstimator::returnTimedOut() const {
    if (!awaiting_return_ || cfg_.lock_return_timeout_sec <= 0.f) return false;
    const float sec = std::chrono::duration<float>(
        std::chrono::steady_clock::now() - lost_since_).count();
    return sec >= cfg_.lock_return_timeout_sec;
}

void PoseEstimator::clearLock() {
    locked_ = false;
    awaiting_return_ = false;
    feat_hist_.release();
    lost_frames_ = 0;
    last_feat_score_ = 0.f;
    last_pose_complete_ = false;
}

std::vector<PersonPose> PoseEstimator::detect(const cv::Mat& bgr, const cv::Mat& depth) {
    std::vector<PersonPose> out;
    last_dets_.clear();
    last_depth_mm_ = -1.f;
    last_pose_complete_ = false;
    last_sel_ = -1;
    if (bgr.empty()) return out;

    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

    std::vector<Detection> dets;
    runRtmDet(bgr, dets);

    const int detMax = std::max(1, cfg_.det_max);
    if ((int)dets.size() > detMax) dets.resize((size_t)detMax);

    for (const auto& d : dets) {
        PersonBox pb{};
        pb.cx = d.cx; pb.cy = d.cy; pb.w = d.w; pb.h = d.h; pb.score = d.score;
        pb.depth_mm = medianDepthMm(depth, d);
        last_dets_.push_back(pb);
    }

    if (isDualMode())
        return detectDual(bgr, rgb, depth, dets);

    const bool hasTarget = !feat_hist_.empty();

    // No detections: registered person left the frame → wait for return (do NOT clear ID).
    if (dets.empty()) {
        if (hasTarget) {
            pauseForReturn();
            if (returnTimedOut())
                clearLock();
        }
        return out;
    }

    int sel = -1;
    bool following = false;

    if (hasTarget) {
        // Already registered someone: ONLY follow that person by feature.
        // Never auto-grab a different person who happens to be in range —
        // unless they have been gone longer than lock_return_timeout_sec.
        sel = pickByFeature(bgr, dets);
        if (sel < 0) {
            pauseForReturn();
            if (!returnTimedOut())
                return out;
            clearLock();
            // Fall through to acquire nearest valid person.
        } else {
            const float z = last_dets_[sel].depth_mm;
            last_depth_mm_ = z;
            tracked_ = dets[sel];
            last_sel_ = sel;

            if (!depthInRange(z)) {
                // Same person but outside 2.0–2.8 m → pause; wait for them.
                pauseForReturn();
                if (!returnTimedOut())
                    return out;
                clearLock();
            } else {
                // Registered person is back in working range.
                awaiting_return_ = false;
                locked_ = true;
                lost_frames_ = 0;
                following = true;
            }
        }
    }

    if (!following) {
        // No identity yet (or timeout cleared ID): acquire nearest full-body in range.
        sel = pickNearest(depth, dets, bgr.cols);
        if (sel < 0) return out;
        last_depth_mm_ = last_dets_[sel].depth_mm;
        if (!depthInRange(last_depth_mm_)) return out;
        tracked_ = dets[sel];
        last_sel_ = sel;
    }

    Detection chosen = dets[sel];
    // Keep RTM crop tight to the same box we highlight (avoid oversized ROI
    // swallowing a neighbor and returning their pose).
    Detection rtmBox = chosen;
    rtmBox.w *= 1.08f;
    rtmBox.h *= 1.08f;

    PersonPose p{};
    p.num_kpts = KP_COCO17;
    p.bbox = last_dets_[sel];
    runRtmSimcc(rgb, rtmBox, p);

    // Sanity: pose center should stay near the selected detection box.
    if (!poseAlignedToBox(p, chosen)) {
        last_pose_complete_ = false;
        return out;
    }

    last_pose_complete_ = !cfg_.require_fullbody ||
                          isFullBodyVisible(p, bgr.cols, bgr.rows);

    if (feat_hist_.empty() && last_pose_complete_)
        tryAutoLock(bgr, dets[sel]);

    // Only refresh appearance when feature still matches strongly (don't pollute ID).
    if (locked_ && last_pose_complete_ && !feat_hist_.empty() &&
        cfg_.lock_feat_ema > 0.f && last_feat_score_ >= cfg_.lock_min_feat) {
        cv::Mat neu;
        if (makeFeature(bgr, dets[sel], neu) && neu.size() == feat_hist_.size()) {
            const float a = std::clamp(cfg_.lock_feat_ema, 0.f, 0.5f);
            feat_hist_ = (1.f - a) * feat_hist_ + a * neu;
            cv::normalize(feat_hist_, feat_hist_, 0, 1, cv::NORM_MINMAX);
        }
    }

    // At most one green box, ever.
    for (auto& pb : last_dets_) pb.locked = false;

    if (!locked_ || !last_pose_complete_) {
        if (locked_) last_dets_[sel].locked = true;
        return out;
    }

    last_dets_[sel].locked = true;
    p.bbox = last_dets_[sel];
    p.bbox.locked = true;
    p.locked = true;
    out.push_back(p);
    return out;
}

bool PoseEstimator::poseAlignedToBox(const PersonPose& pose, const Detection& box) const {
    float sx = 0.f, sy = 0.f;
    int n = 0;
    for (int k = 0; k < pose.num_kpts && k < KP_COCO17; ++k) {
        const auto& kp = pose.kpts2d[k];
        if (kp.confidence < 0.25f || kp.x < 0.f || kp.y < 0.f) continue;
        sx += kp.x; sy += kp.y; ++n;
    }
    if (n < 4) return true;  // not enough evidence to reject
    sx /= (float)n; sy /= (float)n;
    const float maxDist = 0.55f * std::max(box.w, box.h);
    const float dx = sx - box.cx, dy = sy - box.cy;
    return dx * dx + dy * dy <= maxDist * maxDist;
}

std::vector<PersonPose> PoseEstimator::detectDual(const cv::Mat& bgr, const cv::Mat& rgb,
                                                  const cv::Mat& depth,
                                                  std::vector<Detection>& dets) {
    std::vector<PersonPose> out;
    // Dual: no single-person feature ID / X-band. Pose up to 2 nearest in depth.
    locked_ = false;
    awaiting_return_ = false;
    feat_hist_.release();
    last_feat_score_ = 0.f;

    const int want = std::max(2, cfg_.max_persons);
    auto sels = pickNearestN(depth, dets, bgr.cols, want, /*enforceXBand=*/false);
    if (sels.empty()) {
        last_pose_complete_ = false;
        return out;
    }

    float depthSum = 0.f;
    int depthN = 0;
    for (auto& pb : last_dets_) pb.locked = false;

    for (int sel : sels) {
        if (sel < 0 || sel >= (int)dets.size()) continue;
        last_depth_mm_ = last_dets_[sel].depth_mm;
        if (last_depth_mm_ > 0.f) { depthSum += last_depth_mm_; ++depthN; }

        Detection chosen = dets[sel];
        Detection rtmBox = chosen;
        rtmBox.w *= 1.08f;
        rtmBox.h *= 1.08f;

        PersonPose p{};
        p.num_kpts = KP_COCO17;
        p.bbox = last_dets_[sel];
        runRtmSimcc(rgb, rtmBox, p);

        if (!poseAlignedToBox(p, chosen)) continue;
        if (cfg_.require_fullbody && !isFullBodyVisible(p, bgr.cols, bgr.rows))
            continue;

        last_dets_[sel].locked = true;
        p.bbox = last_dets_[sel];
        p.bbox.locked = true;
        p.locked = true;
        out.push_back(p);
    }

    if (depthN > 0) last_depth_mm_ = depthSum / (float)depthN;
    last_pose_complete_ = !out.empty();
    locked_ = !out.empty();
    // Stable draw order: left → right
    std::sort(out.begin(), out.end(),
              [](const PersonPose& a, const PersonPose& b) {
                  return a.bbox.cx < b.bbox.cx;
              });
    return out;
}

bool PoseEstimator::isFullBodyVisible(const PersonPose& pose, int imgW, int imgH) const {
    if (imgW <= 0 || imgH <= 0) return false;
    const float confMin = cfg_.fullbody_conf;
    const float m = std::max(0.f, cfg_.fullbody_margin_px);
    static constexpr int kRequired[] = {
        KP_NOSE, KP_LEFT_EYE, KP_RIGHT_EYE,
        KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER,
        KP_LEFT_ELBOW, KP_RIGHT_ELBOW,
        KP_LEFT_WRIST, KP_RIGHT_WRIST,
        KP_LEFT_HIP, KP_RIGHT_HIP,
        KP_LEFT_KNEE, KP_RIGHT_KNEE,
        KP_LEFT_ANKLE, KP_RIGHT_ANKLE,
    };
    for (int id : kRequired) {
        if (id < 0 || id >= pose.num_kpts) return false;
        const auto& kp = pose.kpts2d[id];
        if (kp.confidence < confMin) return false;
        if (kp.x < m || kp.y < m || kp.x >= (float)imgW - m || kp.y >= (float)imgH - m)
            return false;
    }
    return true;
}

PoseEstimator::LetterboxInfo PoseEstimator::letterbox(const cv::Mat& src, cv::Mat& dst,
                                                      int targetW, int targetH) {
    float s = std::min((float)targetW / src.cols, (float)targetH / src.rows);
    int nw = std::max(1, (int)std::round(src.cols * s));
    int nh = std::max(1, (int)std::round(src.rows * s));
    cv::Mat resized;
    cv::resize(src, resized, cv::Size(nw, nh));
    int padW = (targetW - nw) / 2;
    int padH = (targetH - nh) / 2;
    cv::copyMakeBorder(resized, dst, padH, targetH - nh - padH, padW, targetW - nw - padW,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    return {s, padW, padH};
}

PoseEstimator::LetterboxInfo PoseEstimator::letterboxTopLeft(const cv::Mat& src, cv::Mat& dst,
                                                             int targetW, int targetH) {
    float s = std::min((float)targetW / src.cols, (float)targetH / src.rows);
    int nw = std::max(1, (int)std::round(src.cols * s));
    int nh = std::max(1, (int)std::round(src.rows * s));
    cv::Mat resized;
    cv::resize(src, resized, cv::Size(nw, nh));
    cv::copyMakeBorder(resized, dst, 0, targetH - nh, 0, targetW - nw,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    return {s, 0, 0};
}

void PoseEstimator::toPlanar(const cv::Mat& rgb, int W, int H,
                             bool normalize, std::vector<float>& out) {
    out.assign((size_t)3 * H * W, 0.f);
    for (int y = 0; y < H; ++y) {
        const cv::Vec3b* p = rgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < W; ++x) {
            for (int c = 0; c < 3; ++c) {
                float v = p[x][c] / 255.f;
                if (normalize) v = (v - kMean[c]) / kStd[c];
                out[(c * H + y) * W + x] = v;
            }
        }
    }
}

void PoseEstimator::toPlanarBgrMmdet(const cv::Mat& bgr, int W, int H,
                                    std::vector<float>& out) {
    // MMDet BGR normalize (pipeline.json: mean/std in 0..255, to_rgb=false).
    static constexpr float kMeanBgr[3] = {103.53f, 116.28f, 123.675f};
    static constexpr float kStdBgr[3]  = {57.375f, 57.12f, 58.395f};
    out.assign((size_t)3 * H * W, 0.f);
    for (int y = 0; y < H; ++y) {
        const cv::Vec3b* p = bgr.ptr<cv::Vec3b>(y);
        for (int x = 0; x < W; ++x) {
            for (int c = 0; c < 3; ++c) {
                float v = ((float)p[x][c] - kMeanBgr[c]) / kStdBgr[c];
                out[(c * H + y) * W + x] = v;
            }
        }
    }
}

void PoseEstimator::runRtmDet(const cv::Mat& bgr, std::vector<Detection>& dets) {
    dets.clear();
    if (bgr.empty()) return;

    cv::Mat lb;
    auto lbInfo = letterboxTopLeft(bgr, lb, det_W_, det_H_);

    std::vector<float> blob;
    toPlanarBgrMmdet(lb, det_W_, det_H_, blob);

    std::vector<int64_t> inShape = {1, 3, det_H_, det_W_};
    Ort::Value in = Ort::Value::CreateTensor<float>(mem_, blob.data(), blob.size(),
                                                    inShape.data(), inShape.size());
    const char* inN = det_in_.front().c_str();
    std::vector<const char*> outN(det_out_.size());
    for (size_t i = 0; i < det_out_.size(); ++i) outN[i] = det_out_[i].c_str();

    auto outs = det_.Run(Ort::RunOptions{nullptr}, &inN, &in, 1, outN.data(), outN.size());
    if (outs.empty()) return;

    // MMDeploy end2end: dets [1,N,5] = x1,y1,x2,y2,score (letterbox space).
    float* data = outs[0].GetTensorMutableData<float>();
    auto shape = outs[0].GetTensorTypeAndShapeInfo().GetShape();
    int N = 0, C = 5;
    if (shape.size() == 3) {
        N = (int)shape[1];
        C = (int)shape[2];
    } else if (shape.size() == 2) {
        N = (int)shape[0];
        C = (int)shape[1];
    }
    if (N <= 0 || C < 5) return;

    std::vector<Detection> raw;
    raw.reserve((size_t)N);
    for (int i = 0; i < N; ++i) {
        const float* row = data + (size_t)i * C;
        float score = row[4];
        if (score < cfg_.detector_conf) continue;
        float x1 = (row[0] - lbInfo.padW) / lbInfo.scale;
        float y1 = (row[1] - lbInfo.padH) / lbInfo.scale;
        float x2 = (row[2] - lbInfo.padW) / lbInfo.scale;
        float y2 = (row[3] - lbInfo.padH) / lbInfo.scale;
        Detection d{};
        d.cx = 0.5f * (x1 + x2);
        d.cy = 0.5f * (y1 + y2);
        d.w  = std::max(1.f, x2 - x1);
        d.h  = std::max(1.f, y2 - y1);
        d.score = score;
        raw.push_back(d);
    }

    // end2end already NMS'd; optional second pass if config asks.
    if (cfg_.nms && raw.size() > 1) {
        auto keep = nms(raw, cfg_.iou_thresh);
        for (int i : keep) dets.push_back(raw[i]);
    } else {
        dets.swap(raw);
    }

    std::sort(dets.begin(), dets.end(),
              [](const Detection& a, const Detection& b) { return a.score > b.score; });
}

void PoseEstimator::runRtmSimcc(const cv::Mat& rgb, const Detection& box, PersonPose& out) {
    float aspect = (float)rtp_W_ / rtp_H_;
    float cx = box.cx, cy = box.cy, w = box.w, h = box.h;
    if (w / h < aspect) w = h * aspect;
    else                h = w / aspect;
    float scale = std::max(w / rtp_W_, h / rtp_H_) * 1.25f;

    int cropW = (int)std::round(rtp_W_ * scale);
    int cropH = (int)std::round(rtp_H_ * scale);
    cv::Rect roi((int)(cx - cropW / 2.f), (int)(cy - cropH / 2.f), cropW, cropH);
    roi &= cv::Rect(0, 0, rgb.cols, rgb.rows);

    cv::Mat crop;
    try { crop = rgb(roi); } catch (...) { return; }
    if (crop.empty()) return;

    cv::Mat lb;
    auto lbInfo = letterbox(crop, lb, rtp_W_, rtp_H_);

    std::vector<float> blob;
    toPlanar(lb, rtp_W_, rtp_H_, /*normalize=*/true, blob);

    std::vector<int64_t> inShape = {1, 3, rtp_H_, rtp_W_};
    Ort::Value in = Ort::Value::CreateTensor<float>(mem_, blob.data(), blob.size(),
                                                    inShape.data(), inShape.size());
    const char* inN = rtp_in_.front().c_str();
    std::vector<const char*> outN(rtp_out_.size());
    for (size_t i = 0; i < rtp_out_.size(); ++i) outN[i] = rtp_out_[i].c_str();

    auto outs = rtmpose_.Run(Ort::RunOptions{nullptr}, &inN, &in, 1, outN.data(), outN.size());
    int ix = 0, iy = 1;
    if (rtp_out_.size() >= 2) {
        for (size_t i = 0; i < rtp_out_.size(); ++i) {
            if (rtp_out_[i] == "simcc_x") ix = (int)i;
            if (rtp_out_[i] == "simcc_y") iy = (int)i;
        }
    }

    float* sx = outs[ix].GetTensorMutableData<float>();
    float* sy = outs[iy].GetTensorMutableData<float>();
    auto sxShape = outs[ix].GetTensorTypeAndShapeInfo().GetShape();
    auto syShape = outs[iy].GetTensorTypeAndShapeInfo().GetShape();
    const int K  = (int)sxShape[1];
    const int Sx = (int)sxShape[2];
    const int Sy = (int)syShape[2];

    out.num_kpts = std::min(K, KP_MAX);
    for (int k = 0; k < out.num_kpts; ++k) {
        int bx = 0, by = 0;
        float max_x = -1e9f, max_y = -1e9f;
        const float* px = sx + k * Sx;
        const float* py = sy + k * Sy;
        for (int i = 0; i < Sx; ++i) if (px[i] > max_x) { max_x = px[i]; bx = i; }
        for (int i = 0; i < Sy; ++i) if (py[i] > max_y) { max_y = py[i]; by = i; }

        float ux = (bx / 2.f - lbInfo.padW) / lbInfo.scale + (float)roi.x;
        float uy = (by / 2.f - lbInfo.padH) / lbInfo.scale + (float)roi.y;
        float conf = std::min(1.f, std::max(0.f, std::max(max_x, max_y)));
        if (max_x > 5.f || max_y > 5.f)
            conf = 1.f / (1.f + std::exp(-std::max(max_x, max_y)));

        out.kpts2d[k].x = ux;
        out.kpts2d[k].y = uy;
        out.kpts2d[k].confidence = conf;
    }
}

std::vector<int> PoseEstimator::nms(const std::vector<Detection>& dets, float iou) {
    std::vector<int> order(dets.size());
    for (size_t i = 0; i < dets.size(); ++i) order[i] = (int)i;
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return dets[a].score > dets[b].score; });

    std::vector<int> result;
    std::vector<char> suppressed(order.size(), 0);
    for (size_t i = 0; i < order.size(); ++i) {
        if (suppressed[i]) continue;
        result.push_back(order[i]);
        for (size_t j = i + 1; j < order.size(); ++j) {
            if (suppressed[j]) continue;
            if (iouOf(dets[order[i]], dets[order[j]]) > iou) suppressed[j] = 1;
        }
    }
    return result;
}

}  // namespace bs2
