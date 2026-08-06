// BoneStructure2 — depth-camera body measurement, CPU only.
//
// Pipeline per frame:
//   Astra+ RGB-D (OpenNI2) ──▶ RTMDet + RTMPose (CPU) ──▶ keypoints
//                                                     ──▶ back-project
//                                                     ──▶ bone length (mm)

#include "BoneMeasurement.h"
#include "DepthCamera.h"
#include "PoseEstimator.h"
#include "PoseRecorder.h"
#include "Types.h"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#ifdef _WIN32
#include <windows.h>   // Sleep(), GetProcessTimes, ...
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <ctime>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>

using namespace bs2;

namespace {
std::atomic<bool> g_running{true};
void onSignal(int) { g_running = false; }

// Rolling FPS + this-process CPU% (share of all logical cores, 0..100).
struct PerfHud {
    using clock = std::chrono::steady_clock;
    clock::time_point lastTick_ = clock::now();
    float fps_ = 0.f;
    float cpuProc_ = 0.f;
    float cpuSys_ = 0.f;
    int   cores_ = 1;

#ifdef _WIN32
    ULARGE_INTEGER lastWall_{};
    ULARGE_INTEGER lastProcKernel_{};
    ULARGE_INTEGER lastProcUser_{};
    ULARGE_INTEGER lastSysIdle_{};
    ULARGE_INTEGER lastSysKernel_{};
    ULARGE_INTEGER lastSysUser_{};
    bool seeded_ = false;
#endif

    PerfHud() {
#ifdef _WIN32
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        cores_ = std::max(1, (int)si.dwNumberOfProcessors);
        sampleCpu(true);
#endif
    }

    void tick() {
        const auto now = clock::now();
        const float dt = std::chrono::duration<float>(now - lastTick_).count();
        lastTick_ = now;
        if (dt > 1e-4f) {
            const float inst = 1.f / dt;
            fps_ = (fps_ <= 1e-3f) ? inst : (0.85f * fps_ + 0.15f * inst);
        }
#ifdef _WIN32
        sampleCpu(false);
#endif
    }

    std::string line() const {
        std::ostringstream os;
        os << std::fixed << std::setprecision(1)
           << "FPS " << fps_
           << "  |  CPU proc " << std::setprecision(0) << cpuProc_ << "%"
           << "  sys " << cpuSys_ << "%"
           << "  (" << cores_ << " cores)";
        return os.str();
    }

#ifdef _WIN32
    static ULARGE_INTEGER toU64(const FILETIME& ft) {
        ULARGE_INTEGER u;
        u.LowPart = ft.dwLowDateTime;
        u.HighPart = ft.dwHighDateTime;
        return u;
    }

    void sampleCpu(bool seedOnly) {
        FILETIME wallFt{}, create{}, exit{}, kern{}, user{};
        FILETIME idle{}, sysKern{}, sysUser{};
        GetSystemTimeAsFileTime(&wallFt);
        if (!GetProcessTimes(GetCurrentProcess(), &create, &exit, &kern, &user)) return;
        if (!GetSystemTimes(&idle, &sysKern, &sysUser)) return;

        ULARGE_INTEGER wall = toU64(wallFt);
        ULARGE_INTEGER pk = toU64(kern);
        ULARGE_INTEGER pu = toU64(user);
        ULARGE_INTEGER si = toU64(idle);
        ULARGE_INTEGER sk = toU64(sysKern);
        ULARGE_INTEGER su = toU64(sysUser);

        if (!seeded_ || seedOnly) {
            lastWall_ = wall;
            lastProcKernel_ = pk;
            lastProcUser_ = pu;
            lastSysIdle_ = si;
            lastSysKernel_ = sk;
            lastSysUser_ = su;
            seeded_ = true;
            return;
        }

        const ULONGLONG dWall = wall.QuadPart - lastWall_.QuadPart;
        if (dWall == 0) return;

        const ULONGLONG dProc =
            (pk.QuadPart - lastProcKernel_.QuadPart) + (pu.QuadPart - lastProcUser_.QuadPart);
        // Process share of the whole machine (all cores).
        cpuProc_ = (float)(100.0 * (double)dProc / ((double)dWall * (double)cores_));

        // On Windows, kernel time includes idle.
        const ULONGLONG dSysKern = sk.QuadPart - lastSysKernel_.QuadPart;
        const ULONGLONG dSysUser = su.QuadPart - lastSysUser_.QuadPart;
        const ULONGLONG dIdle = si.QuadPart - lastSysIdle_.QuadPart;
        const ULONGLONG dSysTotal = dSysKern + dSysUser;
        if (dSysTotal > 0) {
            const ULONGLONG dBusy = (dSysTotal > dIdle) ? (dSysTotal - dIdle) : 0;
            cpuSys_ = (float)(100.0 * (double)dBusy / (double)dSysTotal);
        }

        if (cpuProc_ < 0.f) cpuProc_ = 0.f;
        if (cpuProc_ > 100.f) cpuProc_ = 100.f;
        if (cpuSys_ < 0.f) cpuSys_ = 0.f;
        if (cpuSys_ > 100.f) cpuSys_ = 100.f;

        lastWall_ = wall;
        lastProcKernel_ = pk;
        lastProcUser_ = pu;
        lastSysIdle_ = si;
        lastSysKernel_ = sk;
        lastSysUser_ = su;
    }
#endif
};

// Tiny JSON-ish config reader so we don't pull a JSON lib into a tiny tool.
// Keys we care about are flat primitives; nested objects are matched by key.
struct AppConfig {
    DepthCamera::Config      camera;
    PoseEstimator::Config    pose;
    BoneMeasurement::Config  measure;
    std::string              bones_file = "config/bones.json";
    float                    target_fps = 0.f;  // 0 = uncapped
};

std::string readStr(const std::string& s, size_t& i) {
    std::string out;
    if (i < s.size() && s[i] == '"') ++i;
    while (i < s.size() && s[i] != '"') out += s[i++];
    if (i < s.size()) ++i;
    return out;
}
double readNum(const std::string& s, size_t& i) {
    // skip whitespace
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    // tolerate "true" / "false" — JSON booleans arrive as identifiers.
    if (i + 4 <= s.size() && s.substr(i, 4) == "true")  { i += 4; return 1.0; }
    if (i + 5 <= s.size() && s.substr(i, 5) == "false") { i += 5; return 0.0; }
    size_t start = i;
    while (i < s.size() && (s[i] == '-' || s[i] == '+' || s[i] == '.' ||
                            (s[i] >= '0' && s[i] <= '9') || s[i] == 'e' || s[i] == 'E')) ++i;
    if (start == i) {
        // No digits found — leave i past the char and return 0 instead of throwing.
        if (i < s.size()) ++i;
        return 0.0;
    }
    try {
        return std::stod(s.substr(start, i - start));
    } catch (...) {
        return 0.0;
    }
}
bool findKey(const std::string& s, size_t& i, const std::string& key) {
    size_t pos = s.find("\"" + key + "\"", i);
    if (pos == std::string::npos) return false;
    pos = s.find(':', pos);
    if (pos == std::string::npos) return false;
    i = pos + 1;
    return true;
}

AppConfig loadConfig(const std::string& path) {
    AppConfig c{};
    std::ifstream f(path);
    if (!f) {
        std::cerr << "[main] cannot open " << path << ", using defaults\n";
        return c;
    }
    std::stringstream ss; ss << f.rdbuf();
    std::string s = ss.str();
    if (s.size() >= 3 &&
        (unsigned char)s[0] == 0xEF &&
        (unsigned char)s[1] == 0xBB &&
        (unsigned char)s[2] == 0xBF) {
        s.erase(0, 3);
    }
    std::cerr << "[main] config: " << s.size() << " bytes from " << path << "\n";

    // Each lookup uses its own cursor so an exception in one field does not
    // corrupt later reads.
    auto getStr = [&](const std::string& key, std::string& out) {
        size_t j = 0;
        if (findKey(s, j, key)) {
            while (j < s.size() && (s[j] == ' ' || s[j] == '\t')) ++j;
            try { out = readStr(s, j); } catch (...) {}
        }
    };
    auto getNum = [&](const std::string& key, double& out) {
        size_t j = 0;
        if (findKey(s, j, key)) {
            try { out = readNum(s, j); } catch (...) {}
        }
    };
    auto getBool = [&](const std::string& key, bool& out) {
        size_t j = 0;
        if (findKey(s, j, key)) {
            try { out = readNum(s, j) > 0.5; } catch (...) {}
        }
    };

    auto asInt = [](double v) { return (int)v; };

    {
        double v;
        v = 0; getNum("color_width",  v); c.camera.color_width  = asInt(v);
        v = 0; getNum("color_height", v); c.camera.color_height = asInt(v);
        v = 0; getNum("color_fps",    v); c.camera.color_fps    = asInt(v);
        v = 0; getNum("depth_width",  v); c.camera.depth_width  = asInt(v);
        v = 0; getNum("depth_height", v); c.camera.depth_height = asInt(v);
        v = 0; getNum("depth_fps",    v); c.camera.depth_fps    = asInt(v);
    }
    getStr("openni_redist",   c.camera.openni_redist);
    getStr("color_usb_match", c.camera.color_usb_match);
    {
        double v = -1;
        getNum("color_mirror", v);
        // Absent key leaves default (-1=auto). Explicit 0/1 forces.
        size_t j = 0;
        if (findKey(s, j, "color_mirror")) c.camera.color_mirror = asInt(v);
    }

    getStr("rtmdet_model",  c.pose.rtmdet_model);
    getStr("rtmpose_model", c.pose.rtmpose_model);
    getStr("person_mode",   c.pose.person_mode);
    {
        double v;
        v = 0; getNum("num_threads",   v); c.pose.num_threads   = asInt(v);
        v = 0; getNum("detector_conf", v); c.pose.detector_conf = (float)v;
        v = 0; getNum("keypoint_conf", v); c.pose.keypoint_conf = (float)v;
        v = 0; getNum("iou_thresh",    v); c.pose.iou_thresh    = (float)v;
        v = 0; getNum("max_persons",   v); c.pose.max_persons   = asInt(v);
        v = c.pose.det_max; getNum("det_max", v); c.pose.det_max = std::max(1, asInt(v));
        v = 1; getNum("det_interval",  v); c.pose.det_interval  = std::max(1, asInt(v));
        v = c.pose.track_pad; getNum("track_pad", v); c.pose.track_pad = (float)v;
    // Prefer new keys; fall back to old lock_* names if present.
        // Nested measure.min/max_depth_mm share the same key names — read pose
        // band from dedicated pose_* keys when present.
        v = c.pose.min_depth_mm;
        getNum("pose_min_depth_mm", v);
        getNum("lock_min_depth_mm", v);
        c.pose.min_depth_mm = (float)v;
        v = c.pose.max_depth_mm;
        getNum("pose_max_depth_mm", v);
        getNum("lock_max_depth_mm", v);
        c.pose.max_depth_mm = (float)v;
        getBool("require_fullbody", c.pose.require_fullbody);
        v = c.pose.fullbody_conf;
        getNum("fullbody_conf", v); c.pose.fullbody_conf = (float)v;
        v = c.pose.fullbody_margin_px;
        getNum("fullbody_margin_px", v); c.pose.fullbody_margin_px = (float)v;
        v = c.pose.search_box_w_frac;
        getNum("search_box_w_frac", v); c.pose.search_box_w_frac = (float)v;
        v = c.pose.search_box_h_frac;
        getNum("search_box_h_frac", v); c.pose.search_box_h_frac = (float)v;
        v = c.pose.valid_x_min_frac;
        getNum("valid_x_min_frac", v); c.pose.valid_x_min_frac = (float)v;
        v = c.pose.valid_x_max_frac;
        getNum("valid_x_max_frac", v); c.pose.valid_x_max_frac = (float)v;
        v = c.pose.lock_w_iou;
        getNum("lock_w_iou", v); c.pose.lock_w_iou = (float)v;
        v = c.pose.lock_w_feat;
        getNum("lock_w_feat", v); c.pose.lock_w_feat = (float)v;
        v = c.pose.lock_min_feat;
        getNum("lock_min_feat", v); c.pose.lock_min_feat = (float)v;
        v = c.pose.lock_min_iou;
        getNum("lock_min_iou", v); c.pose.lock_min_iou = (float)v;
        v = c.pose.lock_min_score;
        getNum("lock_min_score", v); c.pose.lock_min_score = (float)v;
        v = c.pose.lock_feat_ema;
        getNum("lock_feat_ema", v); c.pose.lock_feat_ema = (float)v;
        v = c.pose.lock_lost_max;
        getNum("lock_lost_max", v); c.pose.lock_lost_max = asInt(v);
        v = c.pose.lock_return_timeout_sec;
        getNum("lock_return_timeout_sec", v); c.pose.lock_return_timeout_sec = (float)v;
    }
    getBool("nms", c.pose.nms);

    {
        double v;
        v = 0; getNum("patch_radius",    v); c.measure.patch_radius    = asInt(v);
        v = 0; getNum("min_depth_mm",    v); c.measure.min_depth_mm    = (float)v;
        v = 0; getNum("max_depth_mm",    v); c.measure.max_depth_mm    = (float)v;
        v = 0; getNum("temporal_window", v); c.measure.temporal_window = asInt(v);
        v = c.measure.keypoint_conf; getNum("keypoint_conf", v);
        c.measure.keypoint_conf = (float)v;
        c.pose.keypoint_conf    = (float)v;

        v = c.measure.min_valid_depth_ratio; getNum("min_valid_depth_ratio", v);
        c.measure.min_valid_depth_ratio = (float)v;
        v = c.measure.max_depth_mad_mm; getNum("max_depth_mad_mm", v);
        c.measure.max_depth_mad_mm = (float)v;
        v = c.measure.max_depth_jump_mm; getNum("max_depth_jump_mm", v);
        c.measure.max_depth_jump_mm = (float)v;
        v = c.measure.max_torso_delta_mm; getNum("max_torso_delta_mm", v);
        c.measure.max_torso_delta_mm = (float)v;
        v = c.measure.hold_frames; getNum("hold_frames", v);
        c.measure.hold_frames = asInt(v);
        v = c.measure.depth_search_radius_px;
        getNum("depth_search_radius_px", v); c.measure.depth_search_radius_px = asInt(v);
        v = c.measure.depth_search_step_px;
        getNum("depth_search_step_px", v); c.measure.depth_search_step_px = asInt(v);
        v = c.measure.kpt2d_min_cutoff; getNum("kpt2d_min_cutoff", v);
        c.measure.kpt2d_min_cutoff = (float)v;
        v = c.measure.kpt2d_beta; getNum("kpt2d_beta", v);
        c.measure.kpt2d_beta = (float)v;
        v = c.measure.kpt3d_ema; getNum("kpt3d_ema", v);
        c.measure.kpt3d_ema = (float)v;
        v = c.measure.bone_outlier_frac; getNum("bone_outlier_frac", v);
        c.measure.bone_outlier_frac = (float)v;
    }
    getStr("bones_file", c.bones_file);
    {
        double v = 0;
        getNum("target_fps", v);
        c.target_fps = (float)std::max(0.0, v);
    }

    return c;
}

std::filesystem::path g_logsDir = "logs";

std::filesystem::path resolveProjectRoot(int argc, char** argv) {
    namespace fs = std::filesystem;
    for (int i = 1; i < argc; ++i) {
        fs::path p(argv[i]);
        if (p.extension() == ".json") {
            std::error_code ec;
            auto abs = fs::weakly_canonical(fs::absolute(p), ec);
            if (!ec && abs.parent_path().filename() == "config")
                return abs.parent_path().parent_path();
        }
    }
    if (argc > 0) {
        std::error_code ec;
        auto exe = fs::weakly_canonical(fs::absolute(argv[0]), ec);
        if (!ec) {
            auto dir = exe.parent_path();  // .../build/Release
            if (dir.filename() == "Release" || dir.filename() == "Debug") {
                auto build = dir.parent_path();
                if (build.filename() == "build") return build.parent_path();
            }
        }
    }
    return fs::current_path();
}

std::string nowStamp(const char* fmt) {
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

std::ofstream openBoneSessionLog(const std::vector<BoneSample>& boneDef,
                                 std::string& outPath) {
    namespace fs = std::filesystem;
    fs::create_directories(g_logsDir);
    outPath = (g_logsDir / ("session_" + nowStamp("%Y%m%d_%H%M%S") + ".csv")).string();
    std::ofstream f(outPath, std::ios::out | std::ios::trunc);
    if (!f) return f;
    f << "frame,time,infer_ms,bone,length_cm,sigma_cm,n,valid\n";
    (void)boneDef;
    return f;
}

void appendBoneRow(std::ofstream& f, int frame, float inferMs,
                   const std::vector<BoneSample>& bones) {
    if (!f) return;
    const std::string t = nowStamp("%Y-%m-%d %H:%M:%S");
    for (const auto& b : bones) {
        f << frame << ',' << t << ',' << std::fixed << std::setprecision(1) << inferMs
          << ',' << b.name << ',';
        if (b.valid) {
            f << std::setprecision(2) << (b.length_mm / 10.f) << ','
              << (b.std_mm / 10.f) << ',' << b.n_samples << ",1\n";
        } else {
            f << ",,," << b.n_samples << ",0\n";
        }
    }
    f.flush();
}

bool saveBoneSnapshot(const std::vector<BoneSample>& bones, int frame,
                      const cv::Mat& view) {
    namespace fs = std::filesystem;
    fs::create_directories(g_logsDir);
    const std::string stamp = nowStamp("%Y%m%d_%H%M%S");
    const std::string base = "snapshot_" + stamp + "_f" + std::to_string(frame);
    const std::string csvPath = (g_logsDir / (base + ".csv")).string();
    const std::string pngPath = (g_logsDir / (base + ".png")).string();

    std::ofstream f(csvPath);
    if (!f) return false;
    f << "bone,length_cm,sigma_cm,n,valid\n";
    for (const auto& b : bones) {
        f << b.name << ',';
        if (b.valid) {
            f << std::fixed << std::setprecision(2) << (b.length_mm / 10.f) << ','
              << (b.std_mm / 10.f) << ',' << b.n_samples << ",1\n";
        } else {
            f << ",,," << b.n_samples << ",0\n";
        }
    }
    if (!view.empty()) cv::imwrite(pngPath, view);
    std::cerr << "[main] saved " << csvPath << " and " << pngPath << "\n";
    return true;
}

void drawSkeleton(cv::Mat& img, const PersonPose& pose) {
    static const std::vector<std::pair<int,int>> body = {
        {5,7},{7,9},{6,8},{8,10},
        {5,11},{6,12},{11,13},{13,15},{12,14},{14,16},
        {5,6},{11,12}
    };
    auto drawPairs = [&](const std::vector<std::pair<int,int>>& pairs, cv::Scalar color) {
        for (auto [a, b] : pairs) {
            if (a >= pose.num_kpts || b >= pose.num_kpts) continue;
            const auto& ka = pose.kpts2d[a];
            const auto& kb = pose.kpts2d[b];
            if (ka.confidence < 0.3f || kb.confidence < 0.3f) continue;
            cv::line(img, {(int)ka.x, (int)ka.y}, {(int)kb.x, (int)kb.y}, color, 2);
        }
    };
    drawPairs(body, {0, 255, 0});
    for (int k = 0; k < pose.num_kpts; ++k) {
        const auto& kp = pose.kpts2d[k];
        if (kp.confidence < 0.3f) continue;
        cv::circle(img, {(int)kp.x, (int)kp.y}, 4, {0, 0, 255}, -1);
    }
}

void putOutlinedText(cv::Mat& img, const std::string& text, cv::Point org,
                     double scale, cv::Scalar color, int thickness = 1) {
    cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, {0, 0, 0}, thickness + 2, cv::LINE_AA);
    cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv::LINE_AA);
}

// Bone lengths at segment midpoints; joint angles at elbows/knees/shoulders/hips.
void drawBoneOverlay(cv::Mat& img, const PersonPose& pose,
                     const std::vector<BoneSample>& bones) {
    for (const auto& b : bones) {
        if (!b.valid || b.a < 0 || b.b < 0 ||
            b.a >= pose.num_kpts || b.b >= pose.num_kpts) continue;
        const auto& ka = pose.kpts2d[b.a];
        const auto& kb = pose.kpts2d[b.b];
        if (ka.confidence < 0.3f || kb.confidence < 0.3f) continue;
        const int mx = (int)std::lround(0.5f * (ka.x + kb.x));
        const int my = (int)std::lround(0.5f * (ka.y + kb.y));
        std::ostringstream os;
        os << std::fixed << std::setprecision(1) << (b.length_mm / 10.f) << "cm";
        putOutlinedText(img, os.str(), {mx + 4, my - 4}, 0.42, {0, 255, 255});
    }

    // Spatial joint angle in camera 3D (mm). Never fall back to image-plane
    // angle — that looks "flat" and misleads when the limb bends toward camera.
    auto angleAt3D = [&](int a, int b, int c, float& outDeg) -> bool {
        if (a < 0 || b < 0 || c < 0 ||
            a >= pose.num_kpts || b >= pose.num_kpts || c >= pose.num_kpts)
            return false;
        const auto& A = pose.kpts3d[a];
        const auto& B = pose.kpts3d[b];
        const auto& C = pose.kpts3d[c];
        if (!A.valid || !B.valid || !C.valid) return false;

        const double bax = (double)A.x - B.x, bay = (double)A.y - B.y, baz = (double)A.z - B.z;
        const double bcx = (double)C.x - B.x, bcy = (double)C.y - B.y, bcz = (double)C.z - B.z;
        const double na = std::sqrt(bax * bax + bay * bay + baz * baz);
        const double nc = std::sqrt(bcx * bcx + bcy * bcy + bcz * bcz);
        if (na < 1.0 || nc < 1.0) return false;  // <1 mm → junk
        double cosv = (bax * bcx + bay * bcy + baz * bcz) / (na * nc);
        cosv = std::clamp(cosv, -1.0, 1.0);
        outDeg = (float)(std::acos(cosv) * 180.0 / 3.141592653589793);
        return true;
    };

    struct JointAng { int a, b, c; };
    static const JointAng kAngles[] = {
        {KP_LEFT_SHOULDER,  KP_LEFT_ELBOW,  KP_LEFT_WRIST},   // elbow L
        {KP_RIGHT_SHOULDER, KP_RIGHT_ELBOW, KP_RIGHT_WRIST},  // elbow R
        {KP_LEFT_HIP,       KP_LEFT_KNEE,   KP_LEFT_ANKLE},   // knee L
        {KP_RIGHT_HIP,      KP_RIGHT_KNEE,  KP_RIGHT_ANKLE},  // knee R
        {KP_LEFT_ELBOW,     KP_LEFT_SHOULDER, KP_LEFT_HIP},   // shoulder L
        {KP_RIGHT_ELBOW,    KP_RIGHT_SHOULDER, KP_RIGHT_HIP}, // shoulder R
        {KP_LEFT_SHOULDER,  KP_LEFT_HIP,    KP_LEFT_KNEE},    // hip L
        {KP_RIGHT_SHOULDER, KP_RIGHT_HIP,   KP_RIGHT_KNEE},   // hip R
    };
    for (const auto& j : kAngles) {
        float deg = 0.f;
        if (!angleAt3D(j.a, j.b, j.c, deg)) continue;
        const auto& kp = pose.kpts2d[j.b];
        if (kp.confidence < 0.3f) continue;
        std::ostringstream os;
        os << (int)std::lround(deg) << " deg";
        putOutlinedText(img, os.str(), {(int)kp.x + 6, (int)kp.y + 14}, 0.40, {255, 200, 0});
    }
}

void drawPersonBoxes(cv::Mat& img, const std::vector<PersonBox>& boxes) {
    for (const auto& b : boxes) {
        if (b.w < 1.f || b.h < 1.f) continue;
        int x1 = (int)std::lround(b.cx - 0.5f * b.w);
        int y1 = (int)std::lround(b.cy - 0.5f * b.h);
        int x2 = (int)std::lround(b.cx + 0.5f * b.w);
        int y2 = (int)std::lround(b.cy + 0.5f * b.h);
        cv::Scalar color = b.locked ? cv::Scalar(0, 255, 0) : cv::Scalar(160, 160, 160);
        int thickness = b.locked ? 3 : 2;
        cv::rectangle(img, {x1, y1}, {x2, y2}, color, thickness);

        std::ostringstream os;
        os << std::fixed << std::setprecision(2);
        if (b.depth_mm > 0.f)
            os << (b.depth_mm / 1000.f) << " m";
        else
            os << "-- m";
        os << "  conf=" << std::setprecision(2) << b.score;
        const std::string label = os.str();
        const int ty = std::max(16, y1 - 6);
        cv::putText(img, label, {x1, ty}, cv::FONT_HERSHEY_SIMPLEX, 0.50, {0, 0, 0}, 3, cv::LINE_AA);
        cv::putText(img, label, {x1, ty}, cv::FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv::LINE_AA);
    }
}

// Vertical guides for the horizontal working band (person center must be inside).
void drawValidXBand(cv::Mat& img, float xMinFrac, float xMaxFrac) {
    if (img.empty()) return;
    float lo = std::clamp(xMinFrac, 0.f, 1.f);
    float hi = std::clamp(xMaxFrac, 0.f, 1.f);
    if (hi < lo) std::swap(lo, hi);
    if (lo <= 0.f && hi >= 1.f) return;
    const int x0 = (int)std::lround(lo * img.cols);
    const int x1 = (int)std::lround(hi * img.cols);
    const cv::Scalar guide(80, 180, 255);
    cv::line(img, {x0, 0}, {x0, img.rows - 1}, guide, 1, cv::LINE_AA);
    cv::line(img, {x1, 0}, {x1, img.rows - 1}, guide, 1, cv::LINE_AA);
    // Light dim outside the band.
    cv::Mat overlay = img.clone();
    if (x0 > 0)
        cv::rectangle(overlay, {0, 0}, {x0, img.rows - 1}, {0, 0, 0}, -1);
    if (x1 < img.cols - 1)
        cv::rectangle(overlay, {x1, 0}, {img.cols - 1, img.rows - 1}, {0, 0, 0}, -1);
    cv::addWeighted(overlay, 0.28, img, 0.72, 0, img);
}

// Person-to-camera distance from the nearest valid joints (median of up to 3 closest).
float distanceMmFromNearestJoints(const PersonPose& pose) {
    std::vector<float> zs;
    zs.reserve((size_t)pose.num_kpts);
    for (int k = 0; k < pose.num_kpts && k < KP_COCO17; ++k) {
        const auto& kp = pose.kpts3d[k];
        if (!kp.valid || kp.z < 100.f) continue;
        zs.push_back(kp.z);
    }
    if (zs.empty()) return -1.f;
    std::sort(zs.begin(), zs.end());
    const int n = std::min(3, (int)zs.size());
    float sum = 0.f;
    for (int i = 0; i < n; ++i) sum += zs[(size_t)i];
    return sum / (float)n;
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, onSignal);
#ifdef _WIN32
    std::signal(SIGBREAK, onSignal);
#endif

    // CLI:  BoneStructure2.exe [config.json] [--offline image.jpg]
    //       BoneStructure2.exe --replay logs/pose3d_YYYYMMDD_HHMMSS.jsonl
    //       If --offline is given, run pose + visualize on that single image
    //       instead of opening the camera. Useful for smoke tests.
    std::string cfgPath = "config/app.json";
    std::string offlineImage;
    std::string replayPath;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--offline" && i + 1 < argc) { offlineImage = argv[++i]; }
        else if (a == "--replay" && i + 1 < argc) { replayPath = argv[++i]; }
        else if (a.rfind("--", 0) != 0)        { cfgPath = a; }
    }

    // Always run relative to project root so config/models/logs resolve even
    // when the exe is launched from another cwd.
    {
        namespace fs = std::filesystem;
        const auto root = resolveProjectRoot(argc, argv);
        std::error_code ec;
        fs::current_path(root, ec);
        g_logsDir = root / "logs";
        fs::create_directories(g_logsDir, ec);
        std::cerr << "[main] project root: " << root.string() << "\n";
        std::cerr << "[main] logs dir: " << g_logsDir.string() << "\n";
    }

    // Replay needs no camera / ORT — exit before model load.
    if (!replayPath.empty()) {
        namespace fs = std::filesystem;
        fs::path p(replayPath);
        if (!p.is_absolute()) p = g_logsDir.parent_path() / p;
        if (!fs::exists(p) && fs::exists(g_logsDir / replayPath))
            p = g_logsDir / replayPath;
        if (!fs::exists(p) && fs::exists(fs::path(replayPath)))
            p = fs::path(replayPath);
        std::cerr << "[main] replay mode: " << p.string() << "\n";
        return runPoseReplay(p.string());
    }

    AppConfig cfg = loadConfig(cfgPath);
    // Honor config thread count for OpenCV + ONNX; affinity matches that budget.
    const int nThreads = std::clamp(cfg.pose.num_threads > 0 ? cfg.pose.num_threads : 4, 1, 8);
    cfg.pose.num_threads = nThreads;
    cv::setNumThreads(nThreads);
#ifdef _WIN32
    {
        DWORD_PTR processMask = 0, systemMask = 0;
        if (GetProcessAffinityMask(GetCurrentProcess(), &processMask, &systemMask)) {
            DWORD_PTR mask = 0;
            int n = 0;
            for (DWORD_PTR bit = 1; bit != 0 && n < nThreads; bit <<= 1) {
                if (systemMask & bit) { mask |= bit; ++n; }
            }
            if (mask) {
                SetProcessAffinityMask(GetCurrentProcess(), mask);
                std::cerr << "[main] process affinity limited to " << n << " cores\n";
            }
        }
    }
#endif
    std::cerr << "[main] compute threads=" << nThreads << "\n";
    if (cfg.target_fps > 0.f)
        std::cerr << "[main] target_fps=" << cfg.target_fps << "\n";

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "BoneStructure2");
    PoseEstimator poseEst(env);
    if (!poseEst.load(cfg.pose)) {
        std::cerr << "[main] pose model load failed\n";
        return 1;
    }
    std::cerr << "[main] pose models loaded (rtmdet+rtmpose, mode="
              << (poseEst.isDualMode() ? "dual" : "single") << ")\n";
    // Ensure dual/single from config is applied (clears ID when dual).
    poseEst.setPersonMode(cfg.pose.person_mode);

    // ---- Offline smoke-test path: load an image, run pose, write overlay. ----
    if (!offlineImage.empty()) {
        cv::Mat img = cv::imread(offlineImage, cv::IMREAD_COLOR);
        if (img.empty()) {
            std::cerr << "[main] cannot read " << offlineImage << "\n";
            return 4;
        }

        auto t0 = std::chrono::steady_clock::now();
        std::vector<PersonPose> persons;
        try {
            persons = poseEst.detect(img);
        } catch (const std::exception& e) {
            std::cerr << "[main] pose.detect threw: " << e.what() << "\n";
            return 5;
        }
        auto t1 = std::chrono::steady_clock::now();
        std::cerr << "[main] pose inference: "
                  << std::chrono::duration<float, std::milli>(t1 - t0).count()
                  << " ms, persons=" << persons.size() << "\n";

        if (!persons.empty()) {
            const auto& p = persons.front();
            for (int k = 0; k < p.num_kpts && k < KP_COCO17; ++k) {
                const auto& kp = p.kpts2d[k];
                std::cerr << "  " << kKeypointNames[k]
                          << "  (" << (int)kp.x << "," << (int)kp.y << ")"
                          << "  conf=" << kp.confidence << "\n";
            }
            drawSkeleton(img, p);
        }

        cv::imwrite("offline_out.png", img);
        std::cerr << "[main] wrote offline_out.png\n";
        return 0;
    }

    // ---- Live camera path. ----
    DepthCamera cam;
    if (!cam.start(cfg.camera)) {
        std::cerr << "[main] camera start failed (device connected?)\n";
        return 2;
    }
    const CameraIntrinsics K0 = cam.colorIntrinsics();
    std::cerr << "[main] color intrinsics (at start) fx=" << K0.fx << " fy=" << K0.fy
              << " cx=" << K0.cx << " cy=" << K0.cy
              << " (" << K0.width << "x" << K0.height << ")"
              << " valid=" << (K0.valid ? "yes" : "deferred-to-first-frame") << "\n";

    BoneMeasurement meas0(cfg.measure);
    BoneMeasurement meas1(cfg.measure);
    BoneMeasurement* measSlots[2] = {&meas0, &meas1};
    float slotCx[2] = {-1.f, -1.f};
    float slotCy[2] = {-1.f, -1.f};
    auto boneDef = BoneMeasurement::loadBoneDef(cfg.bones_file);
    if (boneDef.empty()) {
        std::cerr << "[main] no bone definitions loaded\n";
        return 3;
    }

    cv::namedWindow("BoneStructure2", cv::WINDOW_NORMAL);
    int frameCount = 0;
    int grabSpin = 0;
    std::string sessionPath;
    std::ofstream sessionLog = openBoneSessionLog(boneDef, sessionPath);
    if (sessionLog) {
        std::cerr << "[main] logging bones to " << sessionPath
                  << "  (U=unlock  S=snapshot  ESC=quit)\n";
    } else {
        std::cerr << "[main] WARNING: could not open session log under logs/\n";
    }
    std::cerr << "[main] mode=" << (poseEst.isDualMode() ? "dual (no X-band, up to 2)" : "single (center band)")
              << "  D=toggle  U=clear ID  S=save  R=record pose3d  ESC=quit\n";

    std::vector<BoneSample> lastBones;
    cv::Mat lastView;
    cv::Mat lastColor;
    PersonPose lastPose{};
    bool hasLastPose = false;
    PerfHud perf;
    PoseRecorder poseRec;
    CameraIntrinsics lastK = K0;

    auto handleKeys = [&](int k) -> bool {
        if (k == 27) return false;
        if ((k == 's' || k == 'S') && !lastBones.empty())
            saveBoneSnapshot(lastBones, frameCount, lastView);
        if (k == 'u' || k == 'U') {
            poseEst.clearLock();
            meas0.resetPoseFilters();
            meas1.resetPoseFilters();
            slotCx[0] = slotCx[1] = -1.f;
            std::cerr << "[main] cleared registered ID (new person can auto-lock)\n";
        }
        if (k == 'd' || k == 'D') {
            if (poseEst.isDualMode()) {
                poseEst.setPersonMode("single");
                cfg.pose.person_mode = "single";
                std::cerr << "[main] switched to SINGLE (center band + 1 lock)\n";
            } else {
                poseEst.setPersonMode("dual");
                cfg.pose.person_mode = "dual";
                std::cerr << "[main] switched to DUAL (no X-band, up to 2)\n";
            }
            meas0.resetPoseFilters();
            meas1.resetPoseFilters();
            slotCx[0] = slotCx[1] = -1.f;
        }
        if (k == 'r' || k == 'R') {
            if (poseRec.isRecording()) {
                poseRec.stop();
            } else {
                if (!poseRec.start(g_logsDir, lastK.valid ? lastK : K0))
                    std::cerr << "[main] pose3d record failed to start\n";
            }
        }
        return true;
    };

    auto tPrev = std::chrono::steady_clock::now();
    auto tFrameBudgetStart = std::chrono::steady_clock::now();
    const auto paceToTargetFps = [&]() {
        if (cfg.target_fps <= 0.f) return;
        const auto period = std::chrono::duration<double>(1.0 / (double)cfg.target_fps);
        const auto deadline = tFrameBudgetStart +
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(period);
        const auto now = std::chrono::steady_clock::now();
        if (now < deadline) {
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            if (ms > 0) Sleep((DWORD)ms);
        }
        tFrameBudgetStart = std::chrono::steady_clock::now();
    };

    while (g_running) {
        cv::Mat color, depth;
        bool got = false;
        try { got = cam.grab(color, depth); }
        catch (const std::exception& e) {
            std::cerr << "[main] cam.grab threw: " << e.what() << "\n";
            break;
        }
        if (!got) {
            if (++grabSpin == 1 || grabSpin % 200 == 0) {
                std::cerr << "[main] grab spin " << grabSpin << "...\n"; std::cerr.flush();
            }
            Sleep(5);
            int k = cv::waitKey(1);
            if (!handleKeys(k)) break;
            continue;
        }
        grabSpin = 0;
        lastColor = color;
        perf.tick();
        // Refresh K after grab — DepthCamera fills/scales intrinsics from the
        // live color frame (start-time profile can disagree with resolution).
        const CameraIntrinsics K = cam.colorIntrinsics();
        if (K.valid) lastK = K;
        if (++frameCount == 1 || frameCount % 30 == 0) {
            std::cerr << "[main] frame " << frameCount
                      << " color=" << color.cols << "x" << color.rows
                      << " type=" << color.type()
                      << " depth=" << depth.cols << "x" << depth.rows
                      << " type=" << depth.type()
                      << " K=" << K.width << "x" << K.height
                      << " fx=" << K.fx
                      << "  " << perf.line() << "\n";
        }

        try {
            auto t0 = std::chrono::steady_clock::now();
            auto persons = poseEst.detect(color, depth);
            auto t1 = std::chrono::steady_clock::now();
            const float ms = std::chrono::duration<float, std::milli>(t1 - t0).count();

            auto drawHudChrome = [&](cv::Mat& view, float inferMs) {
                int y = 24;
                auto txt = [&](const std::string& s, cv::Scalar c) {
                    cv::putText(view, s, {12, y}, cv::FONT_HERSHEY_SIMPLEX, 0.6, c, 1);
                    y += 22;
                };
                txt(perf.line(), {0, 255, 255});
                txt(std::string("infer ") + std::to_string((int)inferMs)
                        + " ms  |  D=mode  U=clear  S=save  R=rec  ESC  ["
                        + (poseEst.isDualMode() ? "DUAL" : "SINGLE") + "]"
                        + (poseRec.isRecording() ? "  REC" : ""),
                    poseRec.isRecording() ? cv::Scalar(0, 0, 255) : cv::Scalar(255, 255, 255));
                if (poseRec.isRecording()) {
                    txt(std::string("RECORDING pose3d -> ") + poseRec.path(), {0, 0, 255});
                }
                if (poseEst.isDualMode()) {
                    if (poseEst.isLocked() && poseEst.lastPoseComplete()) {
                        txt("DUAL LOCKED — no X-band, up to 2 full-body @ 2.0-2.8 m", {0, 255, 0});
                    } else {
                        txt("DUAL — wait full-body persons in 2.0-2.8 m (full frame)", {0, 200, 255});
                    }
                } else if (poseEst.isLocked() && poseEst.lastPoseComplete()) {
                    std::ostringstream os;
                    os << "LOCKED";
                    if (poseEst.lastDepthMm() > 0.f)
                        os << "  " << std::fixed << std::setprecision(2)
                           << (poseEst.lastDepthMm() / 1000.f) << " m";
                    if (poseEst.lastFeatScore() > 0.f)
                        os << "  feat=" << std::setprecision(2) << poseEst.lastFeatScore();
                    txt(os.str(), {0, 255, 0});
                } else if (poseEst.isAwaitingReturn() ||
                           (poseEst.hasTarget() && !poseEst.isLocked())) {
                    txt("waiting registered person (auto-relock after timeout)", {0, 200, 255});
                } else if (poseEst.lastDepthMm() > 0.f) {
                    txt("in band + 2.0-2.8 m — need ALL joints to auto-register", {0, 200, 255});
                } else {
                    txt("stand in center band (25%-75%) @ 2.0-2.8 m", {200, 200, 200});
                }
                return y;
            };

            if (persons.empty()) {
                cv::Mat view = color.clone();
                if (!poseEst.isDualMode())
                    drawValidXBand(view, cfg.pose.valid_x_min_frac, cfg.pose.valid_x_max_frac);
                drawPersonBoxes(view, poseEst.lastDets());
                drawHudChrome(view, ms);
                cv::imshow("BoneStructure2", view);
                int k = cv::waitKey(1);
                if (!handleKeys(k)) break;
                paceToTargetFps();
                continue;
            }

            auto tNow = std::chrono::steady_clock::now();
            float dt = std::chrono::duration<float>(tNow - tPrev).count();
            tPrev = tNow;
            if (dt < 1e-3f || dt > 0.2f) dt = 1.f / 30.f;

            lastPose = persons.front();
            hasLastPose = true;

            // Assign each posed person to a measurement slot (left/right by cx,
            // sticky via nearest previous slot center).
            int assign[2] = {-1, -1};
            bool usedSlot[2] = {false, false};
            for (int pi = 0; pi < (int)persons.size() && pi < 2; ++pi) {
                int best = -1;
                float bestD2 = 1e30f;
                for (int s = 0; s < 2; ++s) {
                    if (usedSlot[s] || slotCx[s] < 0.f) continue;
                    float dx = persons[pi].bbox.cx - slotCx[s];
                    float dy = persons[pi].bbox.cy - slotCy[s];
                    float d2 = dx * dx + dy * dy;
                    if (d2 < bestD2) { bestD2 = d2; best = s; }
                }
                if (best < 0) {
                    for (int s = 0; s < 2; ++s) {
                        if (!usedSlot[s]) { best = s; break; }
                    }
                }
                if (best < 0) best = pi % 2;
                // Jump → reset that slot's filters
                if (slotCx[best] >= 0.f) {
                    float dx = persons[pi].bbox.cx - slotCx[best];
                    float dy = persons[pi].bbox.cy - slotCy[best];
                    float thr = 0.45f * std::max(persons[pi].bbox.w, persons[pi].bbox.h);
                    if (dx * dx + dy * dy > thr * thr)
                        measSlots[best]->resetPoseFilters();
                }
                usedSlot[best] = true;
                assign[pi] = best;
                slotCx[best] = persons[pi].bbox.cx;
                slotCy[best] = persons[pi].bbox.cy;
            }
            for (int s = 0; s < 2; ++s) {
                if (!usedSlot[s]) {
                    slotCx[s] = -1.f;
                    slotCy[s] = -1.f;
                    measSlots[s]->resetPoseFilters();
                }
            }

            cv::Mat view = color.clone();
            if (!poseEst.isDualMode())
                drawValidXBand(view, cfg.pose.valid_x_min_frac, cfg.pose.valid_x_max_frac);

            auto boxes = poseEst.lastDets();
            for (auto& b : boxes) b.locked = false;
            for (const auto& p : persons) {
                if (!p.locked) continue;
                int best = -1;
                float bestD2 = 1e30f;
                for (int i = 0; i < (int)boxes.size(); ++i) {
                    const float dx = boxes[i].cx - p.bbox.cx;
                    const float dy = boxes[i].cy - p.bbox.cy;
                    const float d2 = dx * dx + dy * dy;
                    if (d2 < bestD2) { bestD2 = d2; best = i; }
                }
                if (best >= 0) boxes[best].locked = true;
            }

            std::vector<BoneSample> bones;
            for (int pi = 0; pi < (int)persons.size(); ++pi) {
                auto& p = persons[pi];
                const int slot = (pi < 2 && assign[pi] >= 0) ? assign[pi] : (pi % 2);
                BoneMeasurement& meas = *measSlots[slot];
                meas.smoothPose2D(p, dt);
                drawSkeleton(view, p);
                if (!p.locked) continue;

                meas.backProject(K, depth, p);
                auto b = meas.measure(p, boneDef);
                b = meas.smooth(b);
                appendBoneRow(sessionLog, frameCount, ms, b);
                if (pi == 0) bones = b;
                else bones.insert(bones.end(), b.begin(), b.end());

                const float distMm = distanceMmFromNearestJoints(p);
                for (auto& box : boxes) {
                    const float dx = box.cx - p.bbox.cx, dy = box.cy - p.bbox.cy;
                    const float thr = 0.25f * std::max(p.bbox.w, p.bbox.h);
                    if (box.locked && dx * dx + dy * dy < thr * thr && distMm > 0.f)
                        box.depth_mm = distMm;
                }
                drawBoneOverlay(view, p, b);
            }

            if (poseRec.isRecording())
                poseRec.append(frameCount, persons);

            // Redraw boxes last so labels stay readable
            drawPersonBoxes(view, boxes);

            drawHudChrome(view, ms);

            lastBones = bones;
            lastView = view.clone();
            cv::imshow("BoneStructure2", view);
            int k = cv::waitKey(1);
            if (!handleKeys(k)) break;
            paceToTargetFps();
        } catch (const std::exception& e) {
            std::cerr << "[main] frame " << frameCount
                      << " pipeline threw: " << e.what() << "\n";
            int k = cv::waitKey(1);
            if (!handleKeys(k)) break;
            paceToTargetFps();
        }
    }

    if (poseRec.isRecording()) poseRec.stop();
    if (sessionLog) {
        sessionLog.close();
        std::cerr << "[main] session log closed: " << sessionPath << "\n";
    }
    cam.stop();
    return 0;
}
