#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace bs2 {

constexpr int KP_COCO17 = 17;
constexpr int KP_MAX = KP_COCO17;

// COCO 17-keypoint indices.
enum KeypointId : int {
    KP_NOSE = 0,
    KP_LEFT_EYE,
    KP_RIGHT_EYE,
    KP_LEFT_EAR,
    KP_RIGHT_EAR,
    KP_LEFT_SHOULDER,
    KP_RIGHT_SHOULDER,
    KP_LEFT_ELBOW,
    KP_RIGHT_ELBOW,
    KP_LEFT_WRIST,
    KP_RIGHT_WRIST,
    KP_LEFT_HIP,
    KP_RIGHT_HIP,
    KP_LEFT_KNEE,
    KP_RIGHT_KNEE,
    KP_LEFT_ANKLE,
    KP_RIGHT_ANKLE,
    KP_COUNT = 17,
};

inline constexpr std::array<const char*, KP_COCO17> kKeypointNames = {
    "nose",          "left_eye",        "right_eye",       "left_ear",        "right_ear",
    "left_shoulder", "right_shoulder",  "left_elbow",      "right_elbow",     "left_wrist",
    "right_wrist",   "left_hip",        "right_hip",       "left_knee",       "right_knee",
    "left_ankle",    "right_ankle",
};

struct Keypoint2D {
    float x = -1.f;
    float y = -1.f;
    float confidence = 0.f;
};

struct Keypoint3D {
    float x = 0.f;
    float y = 0.f;
    float z = 0.f;
    bool  valid = false;
};

struct PersonBox {
    float cx = 0.f, cy = 0.f, w = 0.f, h = 0.f;
    float score = 0.f;
    float depth_mm = -1.f;  // distance to camera (mm); <0 if unknown
    bool  locked = false;
};

struct PersonPose {
    int num_kpts = KP_COCO17;
    std::array<Keypoint2D, KP_MAX> kpts2d{};
    std::array<Keypoint3D, KP_MAX> kpts3d{};
    PersonBox bbox{};
    bool locked = false;
};

struct BoneSample {
    std::string name;
    int    a = -1;
    int    b = -1;
    float  length_mm = 0.f;
    bool   valid = false;
    float  std_mm = 0.f;     // rolling stddev over temporal_window (0 if <2 samples)
    int    n_samples = 0;    // how many valid frames in the window
};

struct CameraIntrinsics {
    float fx = 0.f, fy = 0.f;
    float cx = 0.f, cy = 0.f;
    int   width = 0, height = 0;
    bool  valid = false;
};

}  // namespace bs2
