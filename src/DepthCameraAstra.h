#pragma once

#include "IDepthCamera.h"

#include <atomic>
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <string>

namespace bs2 {

// Orbbec OpenNI2 backend for Astra+ / Astra series.
//
// On Astra+ the color stream is a separate UVC camera (VID_2BC5&PID_0532&MI_00)
// and is NOT exposed through the Orbbec OpenNI driver. So this backend uses:
//   - OpenNI2  for depth (the only stream the orbbec.dll driver exposes)
//   - OpenCV VideoCapture (CAP_MSMF / DSHOW) for color via the system UVC stack
// and then software-aligns depth -> color using registration + nearest resize.
class DepthCameraAstra final : public IDepthCamera {
public:
    explicit DepthCameraAstra(DepthCameraConfig cfg);
    ~DepthCameraAstra() override;

    bool start() override;
    void stop() override;
    bool grab(cv::Mat& color_bgr, cv::Mat& depth_mm) override;
    CameraIntrinsics colorIntrinsics() const override;

private:
    bool ensureIntrinsics(int w, int h);
    bool openColorCamera();
    int  probeColorBackend();
    bool alignDepthToColor(const cv::Mat& rawDepth, const cv::Size& colorSize, cv::Mat& outDepth);
    int  pickMirror(const cv::Mat& color, const cv::Mat& depth);

    DepthCameraConfig    cfg_;
    CameraIntrinsics     intrinsics_{};
    std::atomic<bool>    running_{false};
    bool                 openni_inited_ = false;
    bool                 color_flip_    = false;  // horizontal flip applied each grab

    cv::VideoCapture     colorCap_;
    int                  colorBackend_ = -1;
    int                  colorIdx_     = -1;

    // Opaque OpenNI handles kept in .cpp to avoid leaking OpenNI.h to all TUs.
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace bs2
