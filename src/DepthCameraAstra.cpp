#include "DepthCameraAstra.h"

#include <OpenNI.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <iostream>
#include <opencv2/imgproc.hpp>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <objbase.h>
#include <dshow.h>
#pragma comment(lib, "strmiids.lib")
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "oleaut32.lib")
#endif

namespace bs2 {

struct DepthCameraAstra::Impl {
    openni::Device      device;
    openni::VideoStream depth;
    bool                depth_ok = false;
};

namespace {

bool endsWithSlash(const std::string& p) {
    return !p.empty() && (p.back() == '/' || p.back() == '\\');
}

std::string resolveRedist(const std::string& hint) {
    auto tryDir = [](const std::string& d) -> std::string {
        if (d.empty()) return {};
        const std::string dll = endsWithSlash(d) ? (d + "OpenNI2.dll") : (d + "/OpenNI2.dll");
#ifdef _WIN32
        const DWORD attr = GetFileAttributesA(dll.c_str());
        if (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY))
            return d;
#else
        (void)dll;
#endif
        return {};
    };

    if (auto ok = tryDir(hint); !ok.empty()) return ok;

    const std::string candidates[] = {
        hint + "/Win64-Release/sdk/libs",
        hint + "/OpenNI_2.3.0.86_202210111950_4c8f5aa4_beta6_windows/Win64-Release/sdk/libs",
        "F:/Orbbec/OpenNI2/OpenNI_2.3.0.86_202210111950_4c8f5aa4_beta6_windows/Win64-Release/sdk/libs",
        "F:/Orbbec/OpenNI2/Win64-Release/sdk/libs",
    };
    for (const auto& c : candidates) {
        if (auto ok = tryDir(c); !ok.empty()) return ok;
    }
    return hint;
}

#ifdef _WIN32
bool prependPath(const std::string& dir) {
    if (dir.empty()) return false;
    char buf[32768];
    const DWORD n = GetEnvironmentVariableA("PATH", buf, (DWORD)sizeof(buf));
    std::string path = dir;
    if (n > 0 && n < sizeof(buf)) {
        path.push_back(';');
        path.append(buf, n);
    }
    return SetEnvironmentVariableA("PATH", path.c_str()) != 0;
}

std::string lowerStr(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return (char)std::tolower(c); });
    return s;
}

std::string wideToUtf8(const wchar_t* w) {
    if (!w) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string out(n - 1, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, &out[0], n, nullptr, nullptr);
    return out;
}

// Enumerate DirectShow video input devices; return index whose DevicePath
// contains `needle` (case-insensitive). Index order matches OpenCV CAP_DSHOW.
int findColorIndexByDevicePath(const std::string& needle) {
    if (needle.empty()) return -1;
    const std::string n = lowerStr(needle);

    HRESULT hrInit = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool needUninit = SUCCEEDED(hrInit) || hrInit == S_FALSE || hrInit == RPC_E_CHANGED_MODE;

    ICreateDevEnum* pDevEnum = nullptr;
    IEnumMoniker*   pEnum    = nullptr;
    int             found    = -1;
    int             idx      = 0;

    HRESULT hr = CoCreateInstance(CLSID_SystemDeviceEnum, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_ICreateDevEnum, (void**)&pDevEnum);
    if (FAILED(hr) || !pDevEnum) goto done;

    hr = pDevEnum->CreateClassEnumerator(CLSID_VideoInputDeviceCategory, &pEnum, 0);
    if (hr != S_OK || !pEnum) goto done;

    {
        IMoniker* pMon = nullptr;
        while (pEnum->Next(1, &pMon, nullptr) == S_OK && pMon) {
            IPropertyBag* pProp = nullptr;
            if (SUCCEEDED(pMon->BindToStorage(0, 0, IID_IPropertyBag, (void**)&pProp)) && pProp) {
                VARIANT varName; VariantInit(&varName);
                VARIANT varPath; VariantInit(&varPath);
                std::string friendly;
                std::string path;

                if (SUCCEEDED(pProp->Read(L"FriendlyName", &varName, 0)) &&
                    varName.vt == VT_BSTR && varName.bstrVal) {
                    friendly = wideToUtf8(varName.bstrVal);
                }
                if (SUCCEEDED(pProp->Read(L"DevicePath", &varPath, 0)) &&
                    varPath.vt == VT_BSTR && varPath.bstrVal) {
                    path = wideToUtf8(varPath.bstrVal);
                }

                const std::string pathLow = lowerStr(path);
                std::cerr << "[DepthCameraAstra] DSHOW cam[" << idx << "] \"" << friendly
                          << "\" path=" << path << "\n";

                if (found < 0 && pathLow.find(n) != std::string::npos) {
                    found = idx;
                    std::cerr << "[DepthCameraAstra] matched Astra+ color at DSHOW idx=" << idx << "\n";
                }

                VariantClear(&varName);
                VariantClear(&varPath);
                pProp->Release();
            }
            pMon->Release();
            ++idx;
        }
    }

done:
    if (pEnum) pEnum->Release();
    if (pDevEnum) pDevEnum->Release();
    // Do not CoUninitialize if we joined an existing apartment (RPC_E_CHANGED_MODE),
    // and avoid uninit while OpenCV may still use COM.
    (void)needUninit;
    return found;
}
#endif

}  // namespace

DepthCameraAstra::DepthCameraAstra(DepthCameraConfig cfg) : cfg_(std::move(cfg)) {
    impl_ = new Impl();
}

DepthCameraAstra::~DepthCameraAstra() {
    stop();
    delete impl_;
    impl_ = nullptr;
}

bool DepthCameraAstra::start() {
    if (!impl_) return false;
    stop();

    const std::string redist = resolveRedist(cfg_.openni_redist);
    std::cerr << "[DepthCameraAstra] OpenNI redist: " << redist << "\n";

#ifdef _WIN32
    if (!prependPath(redist)) {
        std::cerr << "[DepthCameraAstra] could not prepend PATH for " << redist << "\n";
    }
#endif

    openni::Status rc = openni::OpenNI::initialize();
    if (rc != openni::STATUS_OK) {
        std::cerr << "[DepthCameraAstra] OpenNI::initialize failed: "
                  << openni::OpenNI::getExtendedError() << "\n";
        return false;
    }
    openni_inited_ = true;

    rc = impl_->device.open(openni::ANY_DEVICE);
    if (rc != openni::STATUS_OK) {
        std::cerr << "[DepthCameraAstra] device.open failed: "
                  << openni::OpenNI::getExtendedError() << "\n"
                  << "  Tip: Astra+ needs Orbbec SensorDriver + OpenNI2 (not OrbbecViewer v2).\n";
        stop();
        return false;
    }

    const openni::DeviceInfo& info = impl_->device.getDeviceInfo();
    std::cerr << "[DepthCameraAstra] device: " << info.getName()
              << "  uri=" << info.getUri() << "\n";

    if (!impl_->device.hasSensor(openni::SENSOR_DEPTH)) {
        std::cerr << "[DepthCameraAstra] no depth sensor\n";
        stop();
        return false;
    }
    rc = impl_->depth.create(impl_->device, openni::SENSOR_DEPTH);
    if (rc != openni::STATUS_OK) {
        std::cerr << "[DepthCameraAstra] depth.create: " << openni::OpenNI::getExtendedError() << "\n";
        stop();
        return false;
    }
    impl_->depth_ok = true;

    if (cfg_.depth_width > 0 && cfg_.depth_height > 0) {
        const openni::SensorInfo* si = impl_->device.getSensorInfo(openni::SENSOR_DEPTH);
        if (si) {
            const openni::Array<openni::VideoMode>& modes = si->getSupportedVideoModes();
            for (int i = 0; i < modes.getSize(); ++i) {
                const auto& m = modes[i];
                if (m.getResolutionX() == cfg_.depth_width &&
                    m.getResolutionY() == cfg_.depth_height &&
                    (cfg_.depth_fps <= 0 || m.getFps() == cfg_.depth_fps)) {
                    impl_->depth.setVideoMode(m);
                    break;
                }
            }
        }
    }

    if (impl_->device.isImageRegistrationModeSupported(openni::IMAGE_REGISTRATION_DEPTH_TO_COLOR)) {
        rc = impl_->device.setImageRegistrationMode(openni::IMAGE_REGISTRATION_DEPTH_TO_COLOR);
        if (rc == openni::STATUS_OK)
            std::cerr << "[DepthCameraAstra] IMAGE_REGISTRATION_DEPTH_TO_COLOR on\n";
        else
            std::cerr << "[DepthCameraAstra] setImageRegistrationMode failed: "
                      << openni::OpenNI::getExtendedError() << "\n";
    }

    impl_->depth.setMirroringEnabled(false);

    rc = impl_->depth.start();
    if (rc != openni::STATUS_OK) {
        std::cerr << "[DepthCameraAstra] depth.start: " << openni::OpenNI::getExtendedError() << "\n";
        stop();
        return false;
    }

    if (!openColorCamera()) {
        std::cerr << "[DepthCameraAstra] failed to open Astra+ color UVC camera\n";
        stop();
        return false;
    }

    // Decide color horizontal flip vs depth (UVC/OpenNI mirror mismatch).
    {
        openni::VideoFrameRef dFrame;
        cv::Mat color;
        for (int i = 0; i < 10; ++i) {
            if (impl_->depth.readFrame(&dFrame) == openni::STATUS_OK && dFrame.isValid() &&
                colorCap_.read(color) && !color.empty())
                break;
        }
        if (!color.empty() && dFrame.isValid()) {
            cv::Mat rawDepth(dFrame.getHeight(), dFrame.getWidth(), CV_16UC1,
                             (void*)dFrame.getData());
            cv::Mat depthAligned;
            alignDepthToColor(rawDepth, color.size(), depthAligned);
            if (cfg_.color_mirror < 0) {
                color_flip_ = pickMirror(color, depthAligned) != 0;
            } else {
                color_flip_ = cfg_.color_mirror != 0;
            }
            std::cerr << "[DepthCameraAstra] color_mirror="
                      << (color_flip_ ? "on" : "off")
                      << (cfg_.color_mirror < 0 ? " (auto)" : " (config)") << "\n";
        }
    }

    running_ = true;
    const auto dm = impl_->depth.getVideoMode();
    std::cerr << "[DepthCameraAstra] started  depth=" << dm.getResolutionX() << "x" << dm.getResolutionY()
              << "@" << dm.getFps()
              << "  color=" << colorCap_.get(cv::CAP_PROP_FRAME_WIDTH) << "x"
              << colorCap_.get(cv::CAP_PROP_FRAME_HEIGHT)
              << "  backend=" << colorBackend_ << " idx=" << colorIdx_ << "\n";
    return true;
}

int DepthCameraAstra::probeColorBackend() {
#ifdef _WIN32
    return (int)cv::CAP_DSHOW;
#else
    return (int)cv::CAP_ANY;
#endif
}

bool DepthCameraAstra::openColorCamera() {
    // OpenCV Astra tutorial: both color and depth at VGA 640x480 for registration.
    // Using 1280x720 (16:9) against registered 640x480 (4:3) depth causes severe
    // misalignment → joint depth samples jump ("飘").
    const int targetW = cfg_.color_width  > 0 ? cfg_.color_width  : 640;
    const int targetH = cfg_.color_height > 0 ? cfg_.color_height : 480;
    const int targetF = cfg_.color_fps    > 0 ? cfg_.color_fps    : 30;

    auto tryOpen = [&](int backend, int idx, const char* tag) -> bool {
        cv::VideoCapture c(idx + backend);
        if (!c.isOpened()) return false;
        c.set(cv::CAP_PROP_FRAME_WIDTH,  targetW);
        c.set(cv::CAP_PROP_FRAME_HEIGHT, targetH);
        c.set(cv::CAP_PROP_FPS,          targetF);
        // Drain a few buffered frames so we don't start with stale color.
        cv::Mat t;
        bool ok = false;
        for (int n = 0; n < 5; ++n) {
            if (c.read(t) && !t.empty()) ok = true;
        }
        if (!ok) {
            c.release();
            return false;
        }
        // Prefer exact target size; accept if close (some drivers refuse VGA).
        if (t.cols != targetW || t.rows != targetH) {
            std::cerr << "[DepthCameraAstra] color got " << t.cols << "x" << t.rows
                      << " (wanted " << targetW << "x" << targetH << ")\n";
        }
        colorCap_     = std::move(c);
        colorBackend_ = backend;
        colorIdx_     = idx;
        std::cerr << "[DepthCameraAstra] color opened: " << tag
                  << " backend=" << backend << " idx=" << idx
                  << " " << t.cols << "x" << t.rows << "\n";
        return true;
    };

#ifdef _WIN32
    const int astraIdx = findColorIndexByDevicePath(cfg_.color_usb_match);
    if (astraIdx >= 0) {
        if (tryOpen((int)cv::CAP_DSHOW, astraIdx, "Astra+")) return true;
        if (tryOpen((int)cv::CAP_MSMF,  astraIdx, "Astra+(MSMF)")) return true;
        std::cerr << "[DepthCameraAstra] matched idx=" << astraIdx
                  << " but open failed; falling back\n";
    } else {
        std::cerr << "[DepthCameraAstra] no camera DevicePath matching \""
                  << cfg_.color_usb_match << "\" — falling back\n";
    }

    const int backends[] = {(int)cv::CAP_DSHOW, (int)cv::CAP_MSMF};
#else
    const int backends[] = {(int)cv::CAP_V4L2};
#endif

    for (int be : backends) {
        for (int i = 0; i < 4; ++i) {
            if (tryOpen(be, i, "fallback")) return true;
        }
    }
    return false;
}

void DepthCameraAstra::stop() {
    running_ = false;
    color_flip_ = false;
    if (colorCap_.isOpened()) colorCap_.release();
    colorBackend_ = -1;
    colorIdx_     = -1;

    if (impl_) {
        if (impl_->depth_ok) {
            try { impl_->depth.stop(); } catch (...) {}
            try { impl_->depth.destroy(); } catch (...) {}
            impl_->depth_ok = false;
        }
        if (impl_->device.isValid()) {
            try { impl_->device.close(); } catch (...) {}
        }
    }
    if (openni_inited_) {
        try { openni::OpenNI::shutdown(); } catch (...) {}
        openni_inited_ = false;
    }
    intrinsics_ = {};
}

bool DepthCameraAstra::alignDepthToColor(const cv::Mat& rawDepth, const cv::Size& colorSize, cv::Mat& outDepth) {
    if (rawDepth.empty()) return false;
    if (rawDepth.size() == colorSize) {
        outDepth = rawDepth.clone();
        return true;
    }
    const double arD = rawDepth.cols / (double)std::max(1, rawDepth.rows);
    const double arC = colorSize.width / (double)std::max(1, colorSize.height);
    if (std::abs(arD - arC) > 0.08) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::cerr << "[DepthCameraAstra] WARNING: depth aspect " << arD
                      << " vs color aspect " << arC
                      << " — use 640x480 color for registration\n";
        }
    }
    cv::resize(rawDepth, outDepth, colorSize, 0, 0, cv::INTER_NEAREST);
    return !outDepth.empty();
}

int DepthCameraAstra::pickMirror(const cv::Mat& color, const cv::Mat& depth) {
    if (color.empty() || depth.empty() || depth.type() != CV_16UC1) return 0;

    auto edgeScore = [&](bool flip) -> double {
        cv::Mat gray, edgesC, dMask, edgesD;
        cv::Mat col = color;
        cv::Mat flipped;
        if (flip) {
            cv::flip(color, flipped, 1);
            col = flipped;
        }
        cv::cvtColor(col, gray, cv::COLOR_BGR2GRAY);
        cv::Canny(gray, edgesC, 50, 150);

        dMask = cv::Mat::zeros(depth.size(), CV_8UC1);
        for (int y = 0; y < depth.rows; ++y) {
            const uint16_t* src = depth.ptr<uint16_t>(y);
            uint8_t* dst = dMask.ptr<uint8_t>(y);
            for (int x = 0; x < depth.cols; ++x)
                dst[x] = (src[x] > 200 && src[x] < 5000) ? 255 : 0;
        }
        if (dMask.size() != edgesC.size())
            cv::resize(dMask, dMask, edgesC.size(), 0, 0, cv::INTER_NEAREST);
        cv::Canny(dMask, edgesD, 50, 150);

        const int w = edgesC.cols, h = edgesC.rows;
        const int x0 = w / 6, x1 = (5 * w) / 6;
        const int y0 = h / 6, y1 = (5 * h) / 6;
        double hit = 0, tot = 0;
        for (int y = y0; y < y1; ++y) {
            const uint8_t* ec = edgesC.ptr<uint8_t>(y);
            const uint8_t* ed = edgesD.ptr<uint8_t>(y);
            for (int x = x0; x < x1; ++x) {
                if (ed[x]) {
                    ++tot;
                    if (ec[x]) ++hit;
                }
            }
        }
        return tot > 0 ? hit / tot : 0.0;
    };

    const double s0 = edgeScore(false);
    const double s1 = edgeScore(true);
    std::cerr << "[DepthCameraAstra] mirror edge-score off=" << s0 << " on=" << s1 << "\n";
    return (s1 > s0 * 1.05) ? 1 : 0;
}

bool DepthCameraAstra::ensureIntrinsics(int w, int h) {
    if (intrinsics_.valid && intrinsics_.width == w && intrinsics_.height == h)
        return true;
    if (!impl_ || !impl_->depth_ok) return false;

    float hfov = 66.1f * (float)CV_PI / 180.f;
    float vfov = 49.5f * (float)CV_PI / 180.f;

    try {
        const float dh = impl_->depth.getHorizontalFieldOfView();
        const float dv = impl_->depth.getVerticalFieldOfView();
        if (dh > 0.01f && dv > 0.01f) {
            hfov = dh;
            vfov = dv;
        }
    } catch (...) {
    }

    intrinsics_.fx     = (float)(w / (2.0 * std::tan(hfov * 0.5)));
    intrinsics_.fy     = (float)(h / (2.0 * std::tan(vfov * 0.5)));
    intrinsics_.cx     = (w - 1) * 0.5f;
    intrinsics_.cy     = (h - 1) * 0.5f;
    intrinsics_.width  = w;
    intrinsics_.height = h;
    intrinsics_.valid  = true;
    std::cerr << "[DepthCameraAstra] intrinsics " << w << "x" << h
              << " fx=" << intrinsics_.fx << " fy=" << intrinsics_.fy
              << " hfov=" << (hfov * 180.f / (float)CV_PI)
              << " vfov=" << (vfov * 180.f / (float)CV_PI) << "\n";
    return true;
}

bool DepthCameraAstra::grab(cv::Mat& color_bgr, cv::Mat& depth_mm) {
    if (!running_ || !impl_ || !impl_->depth_ok || !colorCap_.isOpened())
        return false;

    openni::VideoFrameRef dFrame;
    int spin = 0;
    while (running_) {
        const openni::Status rc = impl_->depth.readFrame(&dFrame);
        if (rc == openni::STATUS_OK && dFrame.isValid()) break;
        if (++spin > 10) return false;
    }
    if (!dFrame.isValid()) return false;

    cv::Mat rawDepth(dFrame.getHeight(), dFrame.getWidth(), CV_16UC1, (void*)dFrame.getData());

    cv::Mat color;
    int cspin = 0;
    while (running_) {
        if (colorCap_.read(color) && !color.empty()) break;
        if (++cspin > 5) return false;
    }
    if (color.empty()) return false;
    if (color_flip_) cv::flip(color, color, 1);

    cv::Mat aligned;
    if (!alignDepthToColor(rawDepth, color.size(), aligned)) return false;

    ensureIntrinsics(color.cols, color.rows);
    color_bgr = color;
    depth_mm  = aligned;
    return true;
}

CameraIntrinsics DepthCameraAstra::colorIntrinsics() const { return intrinsics_; }

}  // namespace bs2
