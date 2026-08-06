#include "PoseRecorder.h"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace bs2 {
namespace {

std::string stampNow(const char* fmt) {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char buf[64];
    std::strftime(buf, sizeof(buf), fmt, &tm);
    return buf;
}

void writePerson(std::ostream& os, int id, const PersonPose& p) {
    os << "{\"id\":" << id
       << ",\"locked\":" << (p.locked ? 1 : 0)
       << ",\"bbox\":[" << std::fixed << std::setprecision(2)
       << p.bbox.cx << ',' << p.bbox.cy << ',' << p.bbox.w << ',' << p.bbox.h
       << ',' << std::setprecision(3) << p.bbox.score << ']'
       << ",\"k2\":[";
    for (int k = 0; k < KP_COCO17; ++k) {
        if (k) os << ',';
        const auto& a = p.kpts2d[k];
        os << '[' << std::setprecision(2) << a.x << ',' << a.y << ','
           << std::setprecision(3) << a.confidence << ']';
    }
    os << "],\"k3\":[";
    for (int k = 0; k < KP_COCO17; ++k) {
        if (k) os << ',';
        const auto& a = p.kpts3d[k];
        if (a.valid) {
            os << '[' << std::setprecision(1) << a.x << ',' << a.y << ',' << a.z << ",1]";
        } else {
            os << "[0,0,0,0]";
        }
    }
    os << "]}";
}

// Minimal JSON helpers for our fixed schema.
void skipWs(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

bool parseNumber(const std::string& s, size_t& i, double& out) {
    skipWs(s, i);
    size_t start = i;
    while (i < s.size() && (s[i] == '-' || s[i] == '+' || s[i] == '.' ||
                            (s[i] >= '0' && s[i] <= '9') || s[i] == 'e' || s[i] == 'E'))
        ++i;
    if (start == i) return false;
    try {
        out = std::stod(s.substr(start, i - start));
        return true;
    } catch (...) {
        return false;
    }
}

bool findKeyValue(const std::string& s, const std::string& key, size_t& valuePos) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = s.find(needle);
    if (pos == std::string::npos) return false;
    pos = s.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    valuePos = pos + 1;
    return true;
}

bool parseFloatArray(const std::string& s, size_t& i, std::vector<double>& out, int expect = -1) {
    out.clear();
    skipWs(s, i);
    if (i >= s.size() || s[i] != '[') return false;
    ++i;
    while (true) {
        skipWs(s, i);
        if (i < s.size() && s[i] == ']') { ++i; break; }
        double v = 0;
        if (!parseNumber(s, i, v)) return false;
        out.push_back(v);
        skipWs(s, i);
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == ']') { ++i; break; }
        return false;
    }
    if (expect >= 0 && (int)out.size() != expect) return false;
    return true;
}

// Parse nested [[x,y,c],...]
bool parseK2(const std::string& s, size_t& i, std::array<Keypoint2D, KP_MAX>& out) {
    skipWs(s, i);
    if (i >= s.size() || s[i] != '[') return false;
    ++i;
    for (int k = 0; k < KP_COCO17; ++k) {
        skipWs(s, i);
        std::vector<double> v;
        if (!parseFloatArray(s, i, v) || v.size() < 3) return false;
        out[k].x = (float)v[0];
        out[k].y = (float)v[1];
        out[k].confidence = (float)v[2];
        skipWs(s, i);
        if (k + 1 < KP_COCO17) {
            if (i >= s.size() || s[i] != ',') return false;
            ++i;
        }
    }
    skipWs(s, i);
    if (i >= s.size() || s[i] != ']') return false;
    ++i;
    return true;
}

bool parseK3(const std::string& s, size_t& i, std::array<Keypoint3D, KP_MAX>& out) {
    skipWs(s, i);
    if (i >= s.size() || s[i] != '[') return false;
    ++i;
    for (int k = 0; k < KP_COCO17; ++k) {
        skipWs(s, i);
        std::vector<double> v;
        if (!parseFloatArray(s, i, v) || v.size() < 4) return false;
        out[k].x = (float)v[0];
        out[k].y = (float)v[1];
        out[k].z = (float)v[2];
        out[k].valid = v[3] > 0.5;
        skipWs(s, i);
        if (k + 1 < KP_COCO17) {
            if (i >= s.size() || s[i] != ',') return false;
            ++i;
        }
    }
    skipWs(s, i);
    if (i >= s.size() || s[i] != ']') return false;
    ++i;
    return true;
}

bool parsePersonObject(const std::string& s, size_t& i, PoseFramePerson& p) {
    skipWs(s, i);
    if (i >= s.size() || s[i] != '{') return false;
    // Find matching brace span for this object (simple depth count).
    size_t start = i;
    int depth = 0;
    bool inStr = false;
    for (; i < s.size(); ++i) {
        char c = s[i];
        if (c == '"' && (i == 0 || s[i - 1] != '\\')) inStr = !inStr;
        if (inStr) continue;
        if (c == '{') ++depth;
        else if (c == '}') {
            --depth;
            if (depth == 0) { ++i; break; }
        }
    }
    if (depth != 0) return false;
    const std::string obj = s.substr(start, i - start);

    size_t vpos = 0;
    double num = 0;
    if (findKeyValue(obj, "id", vpos) && parseNumber(obj, vpos, num)) p.id = (int)num;
    if (findKeyValue(obj, "locked", vpos) && parseNumber(obj, vpos, num)) p.locked = num > 0.5;
    if (findKeyValue(obj, "bbox", vpos)) {
        std::vector<double> b;
        if (parseFloatArray(obj, vpos, b) && b.size() >= 4) {
            p.bbox.cx = (float)b[0];
            p.bbox.cy = (float)b[1];
            p.bbox.w = (float)b[2];
            p.bbox.h = (float)b[3];
            if (b.size() >= 5) p.bbox.score = (float)b[4];
            p.bbox.locked = p.locked;
        }
    }
    if (findKeyValue(obj, "k2", vpos)) parseK2(obj, vpos, p.kpts2d);
    if (findKeyValue(obj, "k3", vpos)) parseK3(obj, vpos, p.kpts3d);
    return true;
}

bool parseFrameLine(const std::string& line, PoseFrame& fr) {
    size_t vpos = 0;
    double num = 0;
    if (findKeyValue(line, "t_ms", vpos) && parseNumber(line, vpos, num)) fr.t_ms = num;
    if (findKeyValue(line, "frame", vpos) && parseNumber(line, vpos, num)) fr.frame = (int)num;

    if (!findKeyValue(line, "persons", vpos)) return false;
    skipWs(line, vpos);
    if (vpos >= line.size() || line[vpos] != '[') return false;
    ++vpos;
    fr.persons.clear();
    while (true) {
        skipWs(line, vpos);
        if (vpos < line.size() && line[vpos] == ']') break;
        PoseFramePerson p{};
        if (!parsePersonObject(line, vpos, p)) return false;
        fr.persons.push_back(p);
        skipWs(line, vpos);
        if (vpos < line.size() && line[vpos] == ',') { ++vpos; continue; }
        if (vpos < line.size() && line[vpos] == ']') break;
        return false;
    }
    return true;  // empty persons still a valid frame
}

static const std::vector<std::pair<int, int>> kBodyBones = {
    {5, 7}, {7, 9}, {6, 8}, {8, 10},
    {5, 11}, {6, 12}, {11, 13}, {13, 15}, {12, 14}, {14, 16},
    {5, 6}, {11, 12}, {0, 5}, {0, 6}
};

struct Bounds3 {
    float xmin = 1e9f, xmax = -1e9f;
    float ymin = 1e9f, ymax = -1e9f;
    float zmin = 1e9f, zmax = -1e9f;
    bool empty = true;
    void add(float x, float y, float z) {
        empty = false;
        xmin = std::min(xmin, x); xmax = std::max(xmax, x);
        ymin = std::min(ymin, y); ymax = std::max(ymax, y);
        zmin = std::min(zmin, z); zmax = std::max(zmax, z);
    }
    void inflate(float frac) {
        if (empty) return;
        float dx = std::max(50.f, (xmax - xmin) * frac);
        float dy = std::max(50.f, (ymax - ymin) * frac);
        float dz = std::max(50.f, (zmax - zmin) * frac);
        xmin -= dx; xmax += dx;
        ymin -= dy; ymax += dy;
        zmin -= dz; zmax += dz;
    }
};

Bounds3 computeBounds(const std::vector<PoseFrame>& frames) {
    Bounds3 b;
    for (const auto& fr : frames) {
        for (const auto& p : fr.persons) {
            for (int k = 0; k < KP_COCO17; ++k) {
                if (p.kpts3d[k].valid) b.add(p.kpts3d[k].x, p.kpts3d[k].y, p.kpts3d[k].z);
            }
        }
    }
    if (b.empty) {
        b.add(-500, -1000, 1500);
        b.add(500, 500, 3000);
        b.empty = false;
    }
    b.inflate(0.12f);
    return b;
}

// Display-Y of the ground plane: put the grid under the lowest ankles (camera Y-down → display -Y).
float groundYFromPersons(const std::vector<PoseFramePerson>& persons, float fallbackDispY) {
    float maxCamY = -1e9f;
    bool anyAnkle = false;
    for (const auto& p : persons) {
        for (int id : {KP_LEFT_ANKLE, KP_RIGHT_ANKLE}) {
            if (p.kpts3d[id].valid) {
                maxCamY = std::max(maxCamY, p.kpts3d[id].y);
                anyAnkle = true;
            }
        }
    }
    if (!anyAnkle) {
        for (const auto& p : persons) {
            for (int k = 0; k < KP_COCO17; ++k) {
                if (p.kpts3d[k].valid) maxCamY = std::max(maxCamY, p.kpts3d[k].y);
            }
        }
        if (maxCamY < -1e8f) return fallbackDispY;
    }
    return -maxCamY;  // feet sit exactly on the plane
}

float groundYFromRecording(const std::vector<PoseFrame>& frames, float fallbackDispY) {
    float maxCamY = -1e9f;
    bool any = false;
    for (const auto& fr : frames) {
        for (const auto& p : fr.persons) {
            for (int id : {KP_LEFT_ANKLE, KP_RIGHT_ANKLE}) {
                if (p.kpts3d[id].valid) {
                    maxCamY = std::max(maxCamY, p.kpts3d[id].y);
                    any = true;
                }
            }
        }
    }
    return any ? -maxCamY : fallbackDispY;
}

void putHud(cv::Mat& img, const std::string& text, cv::Point org, cv::Scalar color) {
    cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, 0.55, {0, 0, 0}, 3, cv::LINE_AA);
    cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv::LINE_AA);
}

// Camera-frame mm (X right, Y down, Z forward) → display frame (X right, Y up, Z forward).
inline cv::Vec3f toDisplay(float x, float y, float z) {
    return {x, -y, z};
}

struct OrbitCam {
    float yawDeg = 35.f;     // orbit around world-up
    float pitchDeg = -12.f;  // look down a bit
    float distMm = 2800.f;
    cv::Vec3f target{0.f, 0.f, 2400.f};
    float fovDeg = 50.f;

    void fit(const Bounds3& b) {
        target = {
            0.5f * (b.xmin + b.xmax),
            -0.5f * (b.ymin + b.ymax),  // display Y
            0.5f * (b.zmin + b.zmax)
        };
        const float dx = b.xmax - b.xmin;
        const float dy = b.ymax - b.ymin;
        const float dz = b.zmax - b.zmin;
        const float span = std::max({dx, dy, dz, 800.f});
        distMm = span * 2.4f;
    }

    cv::Vec3f eye() const {
        const float yaw = yawDeg * (float)CV_PI / 180.f;
        const float pitch = pitchDeg * (float)CV_PI / 180.f;
        const float cp = std::cos(pitch), sp = std::sin(pitch);
        const float cy = std::cos(yaw), sy = std::sin(yaw);
        // Spherical offset in display frame; pitch=0 looks along -Z toward scene.
        return {
            target[0] + distMm * cp * sy,
            target[1] + distMm * sp,
            target[2] + distMm * cp * cy
        };
    }

    // Build camera basis (right, up, forward) looking at target.
    void basis(cv::Vec3f& right, cv::Vec3f& up, cv::Vec3f& forward) const {
        const cv::Vec3f e = eye();
        forward = target - e;
        const float fl = (float)cv::norm(forward);
        if (fl < 1e-3f) {
            forward = {0.f, 0.f, -1.f};
        } else {
            forward *= 1.f / fl;
        }
        const cv::Vec3f worldUp{0.f, 1.f, 0.f};
        right = forward.cross(worldUp);
        float rl = (float)cv::norm(right);
        if (rl < 1e-3f) {
            // Looking straight up/down — pick an arbitrary side vector.
            right = forward.cross({0.f, 0.f, 1.f});
            rl = (float)cv::norm(right);
        }
        right *= 1.f / std::max(rl, 1e-6f);
        up = right.cross(forward);
        const float ul = (float)cv::norm(up);
        if (ul > 1e-6f) up *= 1.f / ul;
    }

    bool project(const cv::Vec3f& worldDisp, int W, int H, cv::Point& out, float& depth) const {
        cv::Vec3f right, up, forward;
        basis(right, up, forward);
        const cv::Vec3f e = eye();
        const cv::Vec3f rel = worldDisp - e;
        // Camera local: +X right, +Y up, +Z toward scene (along forward).
        const float cx = rel.dot(right);
        const float cy = rel.dot(up);
        const float cz = rel.dot(forward);
        if (cz < 50.f) return false;  // behind / too close
        const float f = 0.5f * (float)H / std::tan(0.5f * fovDeg * (float)CV_PI / 180.f);
        out.x = (int)std::lround(0.5f * (float)W + f * (cx / cz));
        out.y = (int)std::lround(0.5f * (float)H - f * (cy / cz));
        depth = cz;
        return true;
    }
};

struct ReplayUiState {
    OrbitCam cam;
    bool dragging = false;
    bool panning = false;
    int lastX = 0, lastY = 0;
    bool needRedraw = true;
};

ReplayUiState* g_replayUi = nullptr;

void onReplayMouse(int event, int x, int y, int flags, void*) {
    if (!g_replayUi) return;
    auto& ui = *g_replayUi;
    if (event == cv::EVENT_LBUTTONDOWN) {
        ui.dragging = true;
        ui.panning = false;
        ui.lastX = x;
        ui.lastY = y;
    } else if (event == cv::EVENT_RBUTTONDOWN || event == cv::EVENT_MBUTTONDOWN) {
        ui.panning = true;
        ui.dragging = false;
        ui.lastX = x;
        ui.lastY = y;
    } else if (event == cv::EVENT_LBUTTONUP) {
        ui.dragging = false;
    } else if (event == cv::EVENT_RBUTTONUP || event == cv::EVENT_MBUTTONUP) {
        ui.panning = false;
    } else if (event == cv::EVENT_MOUSEMOVE && (ui.dragging || ui.panning)) {
        const float dx = (float)(x - ui.lastX);
        const float dy = (float)(y - ui.lastY);
        ui.lastX = x;
        ui.lastY = y;
        if (ui.dragging) {
            ui.cam.yawDeg += dx * 0.35f;
            ui.cam.pitchDeg -= dy * 0.35f;
            ui.cam.pitchDeg = std::clamp(ui.cam.pitchDeg, -89.f, 89.f);
        } else {
            cv::Vec3f right, up, forward;
            ui.cam.basis(right, up, forward);
            const float scale = ui.cam.distMm * 0.0012f;
            ui.cam.target -= right * (dx * scale);
            ui.cam.target += up * (dy * scale);
        }
        ui.needRedraw = true;
    } else if (event == cv::EVENT_MOUSEWHEEL) {
        const int delta = cv::getMouseWheelDelta(flags);
        const float factor = (delta > 0) ? 0.90f : 1.11f;
        ui.cam.distMm = std::clamp(ui.cam.distMm * factor, 400.f, 20000.f);
        ui.needRedraw = true;
    }
}

void drawGroundGrid(cv::Mat& canvas, const OrbitCam& cam, const Bounds3& b,
                    float yFloor, int W, int H) {
    const float x0 = b.xmin - 200.f, x1 = b.xmax + 200.f;
    const float z0 = b.zmin - 200.f, z1 = b.zmax + 200.f;
    const float step = 200.f;  // 20 cm
    auto drawSeg = [&](cv::Vec3f a, cv::Vec3f bpt, cv::Scalar col) {
        cv::Point pa, pb;
        float da = 0, db = 0;
        if (!cam.project(a, W, H, pa, da) || !cam.project(bpt, W, H, pb, db)) return;
        cv::line(canvas, pa, pb, col, 1, cv::LINE_AA);
    };
    for (float x = std::floor(x0 / step) * step; x <= x1 + 0.5f; x += step)
        drawSeg({x, yFloor, z0}, {x, yFloor, z1}, {45, 45, 45});
    for (float z = std::floor(z0 / step) * step; z <= z1 + 0.5f; z += step)
        drawSeg({x0, yFloor, z}, {x1, yFloor, z}, {45, 45, 45});
}

void drawAxes(cv::Mat& canvas, const OrbitCam& cam, float yFloor, float originX, float originZ,
              int W, int H) {
    const cv::Vec3f o{originX, yFloor, originZ};
    const float L = 300.f;
    auto axis = [&](cv::Vec3f dir, cv::Scalar col, const char* label) {
        cv::Point p0, p1;
        float d0 = 0, d1 = 0;
        if (!cam.project(o, W, H, p0, d0)) return;
        if (!cam.project(o + dir * L, W, H, p1, d1)) return;
        cv::line(canvas, p0, p1, col, 2, cv::LINE_AA);
        cv::putText(canvas, label, p1 + cv::Point(4, -4),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv::LINE_AA);
    };
    axis({1, 0, 0}, {60, 60, 220}, "X");
    axis({0, 1, 0}, {60, 200, 60}, "Y up");
    axis({0, 0, 1}, {220, 140, 40}, "Z");
}

struct DrawSeg {
    cv::Point a, b;
    float depth = 0.f;
    cv::Scalar color;
    int thickness = 2;
    bool isJoint = false;
    cv::Point joint;
    std::string label;
};

void drawPersonOrbit(cv::Mat& /*canvas*/, const PoseFramePerson& person,
                     const OrbitCam& cam, int W, int H,
                     bool showLens, cv::Scalar boneColor,
                     std::vector<DrawSeg>& out) {
    cv::Point pts[KP_COCO17];
    float depths[KP_COCO17];
    bool ok[KP_COCO17]{};
    for (int k = 0; k < KP_COCO17; ++k) {
        if (!person.kpts3d[k].valid) continue;
        const auto& kp = person.kpts3d[k];
        ok[k] = cam.project(toDisplay(kp.x, kp.y, kp.z), W, H, pts[k], depths[k]);
    }
    for (auto [ia, ib] : kBodyBones) {
        if (!ok[ia] || !ok[ib]) continue;
        DrawSeg s;
        s.a = pts[ia];
        s.b = pts[ib];
        s.depth = 0.5f * (depths[ia] + depths[ib]);
        s.color = boneColor;
        s.thickness = 3;
        if (showLens) {
            const auto& A = person.kpts3d[ia];
            const auto& C = person.kpts3d[ib];
            const float dx = A.x - C.x, dy = A.y - C.y, dz = A.z - C.z;
            const float lenMm = std::sqrt(dx * dx + dy * dy + dz * dz);
            std::ostringstream os;
            os << std::fixed << std::setprecision(1) << (lenMm / 10.f);
            s.label = os.str();
        }
        out.push_back(std::move(s));
    }
    for (int k = 0; k < KP_COCO17; ++k) {
        if (!ok[k]) continue;
        DrawSeg s;
        s.isJoint = true;
        s.joint = pts[k];
        s.depth = depths[k];
        s.color = {0, 0, 255};
        out.push_back(std::move(s));
    }
}

}  // namespace

bool PoseRecorder::start(const std::filesystem::path& logsDir, const CameraIntrinsics& K) {
    stop();
    std::error_code ec;
    std::filesystem::create_directories(logsDir, ec);
    path_ = (logsDir / ("pose3d_" + stampNow("%Y%m%d_%H%M%S") + ".jsonl")).string();
    out_.open(path_, std::ios::out | std::ios::trunc);
    if (!out_) {
        std::cerr << "[pose-rec] failed to open " << path_ << "\n";
        path_.clear();
        return false;
    }
    out_ << std::fixed;
    out_ << "{\"type\":\"meta\""
         << ",\"created\":\"" << stampNow("%Y-%m-%d %H:%M:%S") << "\""
         << ",\"fx\":" << std::setprecision(3) << K.fx
         << ",\"fy\":" << K.fy
         << ",\"cx\":" << K.cx
         << ",\"cy\":" << K.cy
         << ",\"w\":" << K.width
         << ",\"h\":" << K.height
         << ",\"unit\":\"mm\"}\n";
    out_.flush();
    t0_ = std::chrono::steady_clock::now();
    recording_ = true;
    std::cerr << "[pose-rec] RECORDING -> " << path_ << "\n";
    return true;
}

void PoseRecorder::stop() {
    if (recording_ && out_) {
        out_.flush();
        out_.close();
        std::cerr << "[pose-rec] stopped: " << path_ << "\n";
    }
    recording_ = false;
    if (out_.is_open()) out_.close();
}

void PoseRecorder::append(int frameId, const std::vector<PersonPose>& persons) {
    if (!recording_ || !out_) return;

    std::vector<int> indices;
    indices.reserve(persons.size());
    for (int i = 0; i < (int)persons.size(); ++i) {
        if (persons[i].locked) indices.push_back(i);
    }
    if (indices.empty()) {
        // Still measuring transition: skip empty frames to keep file small.
        return;
    }

    const auto now = std::chrono::steady_clock::now();
    const double t_ms =
        std::chrono::duration<double, std::milli>(now - t0_).count();

    out_ << "{\"t_ms\":" << std::setprecision(2) << t_ms
         << ",\"frame\":" << frameId
         << ",\"persons\":[";
    for (size_t n = 0; n < indices.size(); ++n) {
        if (n) out_ << ',';
        const int id = indices[n];
        writePerson(out_, id, persons[id]);
    }
    out_ << "]}\n";
    // Flush periodically (every ~15 frames) to limit I/O cost.
    if ((frameId % 15) == 0) out_.flush();
}

bool loadPoseRecording(const std::string& path,
                       PoseRecordingMeta& meta,
                       std::vector<PoseFrame>& frames) {
    frames.clear();
    meta = {};
    std::ifstream in(path);
    if (!in) {
        std::cerr << "[pose-replay] cannot open " << path << "\n";
        return false;
    }
    std::string line;
    int lineNo = 0;
    while (std::getline(in, line)) {
        ++lineNo;
        if (line.empty()) continue;
        // Strip UTF-8 BOM on first line.
        if (lineNo == 1 && line.size() >= 3 &&
            (unsigned char)line[0] == 0xEF &&
            (unsigned char)line[1] == 0xBB &&
            (unsigned char)line[2] == 0xBF) {
            line.erase(0, 3);
        }

        size_t vpos = 0;
        if (line.find("\"type\"") != std::string::npos &&
            line.find("\"meta\"") != std::string::npos) {
            double num = 0;
            if (findKeyValue(line, "fx", vpos) && parseNumber(line, vpos, num)) meta.fx = (float)num;
            if (findKeyValue(line, "fy", vpos) && parseNumber(line, vpos, num)) meta.fy = (float)num;
            if (findKeyValue(line, "cx", vpos) && parseNumber(line, vpos, num)) meta.cx = (float)num;
            if (findKeyValue(line, "cy", vpos) && parseNumber(line, vpos, num)) meta.cy = (float)num;
            if (findKeyValue(line, "w", vpos) && parseNumber(line, vpos, num)) meta.width = (int)num;
            if (findKeyValue(line, "h", vpos) && parseNumber(line, vpos, num)) meta.height = (int)num;
            continue;
        }

        PoseFrame fr;
        if (!parseFrameLine(line, fr)) {
            std::cerr << "[pose-replay] skip bad line " << lineNo << "\n";
            continue;
        }
        frames.push_back(std::move(fr));
    }
    std::cerr << "[pose-replay] loaded " << frames.size() << " frames from " << path << "\n";
    return !frames.empty();
}

int runPoseReplay(const std::string& path) {
    PoseRecordingMeta meta;
    std::vector<PoseFrame> frames;
    if (!loadPoseRecording(path, meta, frames)) return 10;
    (void)meta;

    const Bounds3 bounds = computeBounds(frames);
    const float fallbackFloor = groundYFromRecording(frames, -0.5f * (bounds.ymin + bounds.ymax));
    const int W = 1280, H = 720;

    ReplayUiState ui;
    ui.cam.fit(bounds);
    g_replayUi = &ui;

    const std::string win = "BoneStructure2 Replay 3D";
    cv::namedWindow(win, cv::WINDOW_NORMAL);
    cv::resizeWindow(win, W, H);
    cv::setMouseCallback(win, onReplayMouse, nullptr);

    bool paused = true;  // start paused so user can orbit freely
    bool showLens = true;
    float speed = 1.f;
    int idx = 0;

    std::cerr << "[pose-replay] LMB drag=orbit  RMB/MMB drag=pan  wheel=zoom\n"
              << "              Space=pause  arrows/A D=seek  L=lengths  R=reset view\n"
              << "              +/- speed  [ ] jump  ESC=quit\n";

    while (true) {
        const PoseFrame& fr = frames[(size_t)idx];
        // Snap ground to this frame's ankles so feet aren't floating above the grid.
        const float yFloor = groundYFromPersons(fr.persons, fallbackFloor);

        cv::Mat canvas(H, W, CV_8UC3, cv::Scalar(22, 22, 24));
        drawGroundGrid(canvas, ui.cam, bounds, yFloor, W, H);
        drawAxes(canvas, ui.cam, yFloor, ui.cam.target[0], ui.cam.target[2], W, H);

        static const cv::Scalar colors[] = {
            {0, 220, 0}, {0, 180, 255}, {255, 160, 0}, {200, 100, 255}
        };
        std::vector<DrawSeg> segs;
        segs.reserve(64);
        for (size_t pi = 0; pi < fr.persons.size(); ++pi) {
            drawPersonOrbit(canvas, fr.persons[pi], ui.cam, W, H, showLens,
                            colors[pi % 4], segs);
        }
        // Far → near so nearer bones/joints paint on top.
        std::sort(segs.begin(), segs.end(),
                  [](const DrawSeg& a, const DrawSeg& b) { return a.depth > b.depth; });
        for (const auto& s : segs) {
            if (s.isJoint) {
                cv::circle(canvas, s.joint, 5, s.color, -1, cv::LINE_AA);
                cv::circle(canvas, s.joint, 5, {255, 255, 255}, 1, cv::LINE_AA);
            } else {
                cv::line(canvas, s.a, s.b, s.color, s.thickness, cv::LINE_AA);
                if (!s.label.empty()) {
                    const cv::Point mid((s.a.x + s.b.x) / 2, (s.a.y + s.b.y) / 2);
                    cv::putText(canvas, s.label, mid + cv::Point(4, -4),
                                cv::FONT_HERSHEY_SIMPLEX, 0.4, {0, 255, 255}, 1, cv::LINE_AA);
                }
            }
        }

        {
            std::ostringstream os;
            os << "frame " << (idx + 1) << "/" << frames.size()
               << "  t=" << std::fixed << std::setprecision(1) << fr.t_ms << " ms"
               << "  persons=" << fr.persons.size()
               << "  " << (paused ? "PAUSED" : "PLAY")
               << "  x" << std::setprecision(2) << speed
               << "  yaw=" << std::setprecision(0) << ui.cam.yawDeg
               << " pitch=" << ui.cam.pitchDeg;
            putHud(canvas, os.str(), {12, H - 16}, {0, 255, 255});
            putHud(canvas,
                   "LMB orbit | RMB pan | wheel zoom | Space pause | arrows seek | L lengths | R reset | ESC",
                   {12, H - 40}, {180, 180, 180});
            putHud(canvas, "3D orbit view (camera mm: X right, Y up shown flipped, Z depth)",
                   {12, 28}, {160, 160, 160});
        }

        cv::imshow(win, canvas);
        ui.needRedraw = false;

        int delayMs = 16;
        if (!paused && idx + 1 < (int)frames.size()) {
            const double dt = frames[(size_t)idx + 1].t_ms - fr.t_ms;
            delayMs = (int)std::lround(std::clamp(dt / (double)speed, 1.0, 200.0));
        }

        const int key = cv::waitKeyEx(delayMs);
        if (key < 0) {
            if (!paused && idx + 1 < (int)frames.size()) ++idx;
            else if (!paused && idx + 1 >= (int)frames.size()) paused = true;
            continue;
        }

        const int k = key & 0xFFFF;
        if (k == 27) break;
        if (k == ' ') paused = !paused;
        if (k == 'l' || k == 'L') showLens = !showLens;
        if (k == 'r' || k == 'R') {
            ui.cam.fit(bounds);
            ui.cam.yawDeg = 35.f;
            ui.cam.pitchDeg = -12.f;
        }
        if (k == '+' || k == '=') speed = std::min(4.f, speed * 1.25f);
        if (k == '-' || k == '_') speed = std::max(0.25f, speed / 1.25f);
        if (k == '[') idx = 0;
        if (k == ']') idx = (int)frames.size() - 1;

        const bool left = (key == 2424832) || (k == 81) || (k == 'a') || (k == 'A');
        const bool right = (key == 2555904) || (k == 83) || (k == 'd') || (k == 'D');
        if (left) {
            paused = true;
            idx = std::max(0, idx - 1);
        }
        if (right) {
            paused = true;
            idx = std::min((int)frames.size() - 1, idx + 1);
        }
    }

    g_replayUi = nullptr;
    cv::destroyWindow(win);
    return 0;
}

}  // namespace bs2
