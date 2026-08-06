#pragma once

#include "Types.h"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <chrono>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace bs2 {

// RTMDet person boxes + RTMPose SimCC → COCO-17 keypoints.
// Lock: upper-body appearance feature + IoU.
class PoseEstimator {
public:
    struct Config {
        std::string rtmdet_model  = "models/rtmdet_nano_person_320.onnx";
        std::string rtmpose_model = "models/rtmpose_t_coco.onnx";
        // "single" (center band + 1 lock) | "dual" (no X band, up to 2 people)
        std::string person_mode   = "single";

        int   num_threads   = 2;
        float detector_conf = 0.45f;
        float keypoint_conf = 0.30f;
        bool  nms           = true;
        float iou_thresh    = 0.50f;
        int   max_persons   = 1;
        int   det_max       = 5;
        int   det_interval  = 1;
        float track_pad     = 0.32f;
        float min_depth_mm  = 2000.f;  // 2.0 m
        float max_depth_mm  = 2800.f;  // 2.8 m
        float valid_x_min_frac = 0.25f;
        float valid_x_max_frac = 0.75f;
        bool  require_fullbody = true;
        float fullbody_conf = 0.32f;
        float fullbody_margin_px = 6.f;
        float search_box_w_frac = 0.55f;
        float search_box_h_frac = 0.85f;
        float lock_w_iou   = 0.35f;
        float lock_w_feat  = 0.65f;
        float lock_min_feat = 0.45f;
        float lock_min_iou  = 0.12f;
        float lock_min_score = 0.40f;
        float lock_feat_ema = 0.08f;
        int   lock_lost_max = 15;
        float lock_return_timeout_sec = 8.f;
    };

    explicit PoseEstimator(Ort::Env& env);
    ~PoseEstimator();

    bool load(const Config& cfg);
    const Config& config() const { return cfg_; }
    bool isDualMode() const;
    void setPersonMode(const std::string& mode);

    std::vector<PersonPose> detect(const cv::Mat& bgr, const cv::Mat& depth = {});

    void clearLock();
    bool isLocked() const { return locked_; }
    bool hasTarget() const { return !feat_hist_.empty(); }
    bool isAwaitingReturn() const { return awaiting_return_; }
    float lastFeatScore() const { return last_feat_score_; }
    float lastDepthMm() const { return last_depth_mm_; }
    bool lastPoseComplete() const { return last_pose_complete_; }
    const std::vector<PersonBox>& lastDets() const { return last_dets_; }

private:
    struct Detection {
        float cx = 0.f, cy = 0.f, w = 0.f, h = 0.f, score = 0.f;
    };

    struct LetterboxInfo { float scale; int padW, padH; };
    static LetterboxInfo letterbox(const cv::Mat& src, cv::Mat& dst,
                                   int targetW, int targetH);
    static LetterboxInfo letterboxTopLeft(const cv::Mat& src, cv::Mat& dst,
                                          int targetW, int targetH);
    static void toPlanar(const cv::Mat& rgb, int W, int H,
                         bool normalize, std::vector<float>& out);
    static void toPlanarBgrMmdet(const cv::Mat& bgr, int W, int H,
                                std::vector<float>& out);
    static float iouOf(const Detection& a, const Detection& b);
    static std::vector<int> nms(const std::vector<Detection>& dets, float iou);
    static bool parseDualMode(const std::string& s);

    void runRtmDet(const cv::Mat& bgr, std::vector<Detection>& dets);
    void runRtmSimcc(const cv::Mat& rgb, const Detection& box, PersonPose& out);
    bool poseAlignedToBox(const PersonPose& pose, const Detection& box) const;
    std::vector<PersonPose> detectDual(const cv::Mat& bgr, const cv::Mat& rgb,
                                       const cv::Mat& depth,
                                       std::vector<Detection>& dets);
    float medianDepthMm(const cv::Mat& depth, const Detection& box) const;
    int pickNearest(const cv::Mat& depth, const std::vector<Detection>& dets,
                    int imgW) const;
    std::vector<int> pickNearestN(const cv::Mat& depth,
                                  const std::vector<Detection>& dets,
                                  int imgW, int n, bool enforceXBand) const;
    int pickByFeature(const cv::Mat& bgr, const std::vector<Detection>& dets);
    bool isFullBodyVisible(const PersonPose& pose, int imgW, int imgH) const;
    static cv::Rect featureRoi(const Detection& box, int imgW, int imgH);
    static bool makeFeature(const cv::Mat& bgr, const Detection& box, cv::Mat& outHist);
    float featureScore(const cv::Mat& bgr, const Detection& box) const;
    bool tryAutoLock(const cv::Mat& bgr, const Detection& d);
    void pauseForReturn();
    bool returnTimedOut() const;
    bool depthInRange(float z) const;
    bool inValidXBand(float cx, int imgW) const;

    Ort::Env&                  env_;
    Ort::Session               det_{nullptr};      // RTMDet
    Ort::Session               rtmpose_{nullptr};
    Ort::MemoryInfo            mem_{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};

    Config                     cfg_{};
    std::vector<std::string>   det_in_, det_out_;
    std::vector<std::string>   rtp_in_,  rtp_out_;

    int det_W_ = 320, det_H_ = 320;
    int rtp_W_  = 192, rtp_H_ = 256;

    float last_depth_mm_ = -1.f;
    float last_feat_score_ = 0.f;
    bool  last_pose_complete_ = false;
    bool  locked_ = false;
    bool  awaiting_return_ = false;
    int   lost_frames_ = 0;
    int   last_sel_ = -1;
    Detection tracked_{};
    cv::Mat feat_hist_;
    std::vector<PersonBox> last_dets_;
    std::chrono::steady_clock::time_point lost_since_{};
};

}  // namespace bs2
