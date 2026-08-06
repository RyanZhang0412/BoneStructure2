#include "IDepthCamera.h"

#include "DepthCameraAstra.h"

#include <iostream>

namespace bs2 {

std::unique_ptr<IDepthCamera> createDepthCamera(const DepthCameraConfig& cfg) {
    std::cerr << "[createDepthCamera] backend=astra (OpenNI2)\n";
    return std::make_unique<DepthCameraAstra>(cfg);
}

}  // namespace bs2
