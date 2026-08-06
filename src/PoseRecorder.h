#pragma once

#include "Types.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace bs2 {

struct PoseFramePerson {
    int  id = 0;
    bool locked = false;
    PersonBox bbox{};
    std::array<Keypoint2D, KP_MAX> kpts2d{};
    std::array<Keypoint3D, KP_MAX> kpts3d{};
};

struct PoseFrame {
    double t_ms = 0.0;  // ms since recording start
    int    frame = 0;
    std::vector<PoseFramePerson> persons;
};

struct PoseRecordingMeta {
    float fx = 0.f, fy = 0.f, cx = 0.f, cy = 0.f;
    int   width = 0, height = 0;
    std::string created;
};

// Live JSONL writer: one meta line, then one frame object per append.
class PoseRecorder {
public:
    bool start(const std::filesystem::path& logsDir, const CameraIntrinsics& K);
    void stop();
    bool isRecording() const { return recording_; }
    const std::string& path() const { return path_; }

    // Append locked persons (or all if none locked). Coordinates: mm camera frame.
    void append(int frameId, const std::vector<PersonPose>& persons);

private:
    bool recording_ = false;
    std::ofstream out_;
    std::string path_;
    std::chrono::steady_clock::time_point t0_{};
};

bool loadPoseRecording(const std::string& path,
                       PoseRecordingMeta& meta,
                       std::vector<PoseFrame>& frames);

// Offline OpenCV viewer: interactive 3D orbit (mouse drag). Returns exit code.
int runPoseReplay(const std::string& path);

}  // namespace bs2
