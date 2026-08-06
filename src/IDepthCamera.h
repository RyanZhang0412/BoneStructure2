#pragma once

#include "Types.h"

#include <memory>
#include <opencv2/core.hpp>
#include <string>

namespace bs2 {

// RGB-D camera interface (Astra+ / OpenNI2).
class IDepthCamera {
public:
    virtual ~IDepthCamera() = default;

    virtual bool start() = 0;
    virtual void stop() = 0;
    virtual bool grab(cv::Mat& color_bgr, cv::Mat& depth_mm) = 0;
    virtual CameraIntrinsics colorIntrinsics() const = 0;
};

struct DepthCameraConfig {
    int  color_width  = 0;
    int  color_height = 0;
    int  color_fps    = 0;
    int  depth_width  = 0;
    int  depth_height = 0;
    int  depth_fps    = 0;

    // Folder containing OpenNI2.dll + OpenNI2/Drivers
    std::string openni_redist =
        "F:/Orbbec/OpenNI_2.3.0.86_202210111950_4c8f5aa4_beta6_windows/Win64-Release/sdk/libs";

    // Astra+ color UVC selection (DirectShow DevicePath substring).
    std::string color_usb_match = "vid_2bc5&pid_0532";

    // Flip color to match depth: -1=auto, 0=off, 1=on.
    int color_mirror = -1;
};

std::unique_ptr<IDepthCamera> createDepthCamera(const DepthCameraConfig& cfg);

}  // namespace bs2
