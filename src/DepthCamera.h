#pragma once

#include "IDepthCamera.h"

#include <memory>
#include <opencv2/core.hpp>

namespace bs2 {

// Thin facade for main.cpp — Astra+ / OpenNI2 only.
class DepthCamera {
public:
    using Config = DepthCameraConfig;

    DepthCamera() = default;
    ~DepthCamera() { stop(); }

    bool start(const Config& cfg = {}) {
        stop();
        impl_ = createDepthCamera(cfg);
        if (!impl_) return false;
        return impl_->start();
    }

    void stop() {
        if (impl_) {
            impl_->stop();
            impl_.reset();
        }
    }

    bool grab(cv::Mat& color_bgr, cv::Mat& depth_mm) {
        return impl_ ? impl_->grab(color_bgr, depth_mm) : false;
    }

    CameraIntrinsics colorIntrinsics() const {
        return impl_ ? impl_->colorIntrinsics() : CameraIntrinsics{};
    }

private:
    std::unique_ptr<IDepthCamera> impl_;
};

}  // namespace bs2
