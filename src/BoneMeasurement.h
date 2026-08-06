#pragma once

#include "Types.h"

#include <array>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace bs2 {

// 2D + 3D pose / bone length estimator with occlusion-aware depth sampling.
//
// Depth is aligned to the color grid. Occlusion (limb behind torso, edge of
// depth hole) is the main source of small jitter and bad bone lengths: the 2D
// pose net still invents a joint, but the depth patch hits background / a
// depth cliff. We reject those samples and hold the last good 3D point.
class BoneMeasurement {
public:
    struct Config {
        int   patch_radius            = 3;
        float min_depth_mm            = 200.f;
        float max_depth_mm            = 5000.f;
        int   temporal_window         = 11;
        float keypoint_conf           = 0.30f;

        // Depth-patch quality (occlusion / edge rejection)
        float min_valid_depth_ratio   = 0.40f;  // fraction of non-zero in patch
        float max_depth_mad_mm        = 35.f;   // median abs-dev; cliffs → high MAD
        float max_depth_jump_mm       = 100.f;  // vs previous good depth
        float max_torso_delta_mm      = 650.f;  // extremity vs torso median depth
        int   hold_frames             = 20;     // keep last good 3D this many frames
        // If the joint pixel is on a hole/edge, search only a few nearby pixels.
        // Keep this small: large radius / along-bone samples shift UV and make
        // the skeleton wobble in image space.
        int   depth_search_radius_px  = 3;
        int   depth_search_step_px    = 1;

        // Temporal smoothing
        float kpt2d_min_cutoff        = 1.0f;   // One Euro (Hz), lower = smoother
        float kpt2d_beta              = 0.007f; // One Euro speed coefficient
        float kpt2d_d_cutoff          = 1.0f;
        float kpt3d_ema               = 0.30f;  // 3D EMA: new = a*meas + (1-a)*prev
        float bone_outlier_frac       = 0.12f;  // reject length if >12% off median
    };

    explicit BoneMeasurement(Config cfg = {});

    static std::vector<BoneSample> loadBoneDef(const std::string& jsonPath);

    // One Euro filter on 2D keypoints (call after detect, before draw/backProject).
    void smoothPose2D(PersonPose& pose, float dt_sec);

    // Call when the tracked person identity/box jumps (avoids skeleton sticking
    // to the previous person after a lock switch).
    void resetPoseFilters();

    // Back-project with occlusion checks + hold-last + 3D EMA.
    void backProject(const CameraIntrinsics& K, const cv::Mat& depth, PersonPose& pose);

    std::vector<BoneSample> measure(const PersonPose& pose,
                                    const std::vector<BoneSample>& boneDef) const;

    // Temporal median on bone lengths, with outlier rejection before insert.
    std::vector<BoneSample> smooth(const std::vector<BoneSample>& frame);

private:
    struct JointState {
        Keypoint3D last3d{};
        float      last_depth_mm = -1.f;
        int        hold_left     = 0;
        // One Euro state (2D)
        float x = 0, y = 0, dx = 0, dy = 0;
        bool  inited2d = false;
        bool  inited3d = false;
    };

    struct DepthHit {
        bool  ok = false;
        float z_mm = -1.f;
        float mad_mm = 0.f;
        int   u = 0;
        int   v = 0;
    };

    static float oneEuro(float x, float& hat_x, float& hat_dx,
                         float dt, float min_cutoff, float beta, float d_cutoff);

    DepthHit tryDepthPatch(const cv::Mat& depth, int u, int v,
                           float zLo, float zHi) const;
    DepthHit sampleDepthRobust(const cv::Mat& depth, float u0, float v0,
                               float zLo, float zHi, float refZ_mm,
                               float lastZ_mm, float parentU, float parentV,
                               bool haveParent) const;

    Config                     cfg_;
    std::array<JointState, KP_MAX> joints_{};
    std::vector<float>         history_;
    size_t                     head_ = 0;
};

}  // namespace bs2
