#include "BoneMeasurement.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>

namespace {

bool skipWs(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    return i < s.size();
}
std::string readStr(const std::string& s, size_t& i) {
    std::string out;
    if (s[i] != '"') return out;
    ++i;
    while (i < s.size() && s[i] != '"') out += s[i++];
    if (i < s.size()) ++i;
    return out;
}
int readInt(const std::string& s, size_t& i) {
    int sign = 1;
    if (i < s.size() && s[i] == '-') { sign = -1; ++i; }
    int v = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') { v = v * 10 + (s[i] - '0'); ++i; }
    return v * sign;
}

float medianSorted(std::vector<float>& v) {
    if (v.empty()) return -1.f;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

namespace bs2 {

BoneMeasurement::BoneMeasurement(Config cfg) : cfg_(std::move(cfg)) {}

std::vector<BoneSample> BoneMeasurement::loadBoneDef(const std::string& jsonPath) {
    std::vector<BoneSample> out;
    std::ifstream f(jsonPath);
    if (!f) {
        std::cerr << "[BoneMeasurement] cannot open " << jsonPath << "\n";
        return out;
    }
    std::stringstream ss; ss << f.rdbuf();
    std::string s = ss.str();
    // Strip UTF-8 BOM if present (PowerShell Set-Content -Encoding UTF8 writes one).
    if (s.size() >= 3 &&
        (unsigned char)s[0] == 0xEF &&
        (unsigned char)s[1] == 0xBB &&
        (unsigned char)s[2] == 0xBF) {
        s.erase(0, 3);
    }
    size_t i = 0;

    auto match = [&](char c) {
        skipWs(s, i);
        if (i < s.size() && s[i] == c) { ++i; return true; }
        return false;
    };

    if (!match('[')) return out;
    skipWs(s, i);
    while (i < s.size() && s[i] == '{') {
        BoneSample b{};
        match('{');
        while (i < s.size()) {
            skipWs(s, i);
            if (s[i] == '}') { ++i; break; }
            std::string key = readStr(s, i);
            skipWs(s, i);
            if (i < s.size() && s[i] == ':') ++i;
            skipWs(s, i);
            if (key == "name")      b.name = readStr(s, i);
            else if (key == "a")    b.a = readInt(s, i);
            else if (key == "b")    b.b = readInt(s, i);
            skipWs(s, i);
            if (i < s.size() && s[i] == ',') ++i;
        }
        if (b.a >= 0 && b.b >= 0) out.push_back(b);
        skipWs(s, i);
        if (i < s.size() && s[i] == ',') ++i;
        skipWs(s, i);
    }
    return out;
}

float BoneMeasurement::oneEuro(float x, float& hat_x, float& hat_dx,
                               float dt, float min_cutoff, float beta, float d_cutoff) {
    if (dt <= 1e-6f) dt = 1.f / 30.f;
    auto alpha = [](float cutoff, float dt) {
        const float tau = 1.f / (2.f * 3.14159265f * std::max(cutoff, 1e-3f));
        return 1.f / (1.f + tau / dt);
    };
    const float dx = (x - hat_x) / dt;
    hat_dx = alpha(d_cutoff, dt) * dx + (1.f - alpha(d_cutoff, dt)) * hat_dx;
    const float cutoff = min_cutoff + beta * std::fabs(hat_dx);
    hat_x = alpha(cutoff, dt) * x + (1.f - alpha(cutoff, dt)) * hat_x;
    return hat_x;
}

void BoneMeasurement::smoothPose2D(PersonPose& pose, float dt_sec) {
    if (dt_sec <= 0.f) dt_sec = 1.f / 30.f;
    auto isLimb = [](int k) {
        return k == KP_LEFT_ELBOW || k == KP_RIGHT_ELBOW ||
               k == KP_LEFT_WRIST || k == KP_RIGHT_WRIST ||
               k == KP_LEFT_KNEE || k == KP_RIGHT_KNEE ||
               k == KP_LEFT_ANKLE || k == KP_RIGHT_ANKLE;
    };
    for (int k = 0; k < pose.num_kpts && k < KP_MAX; ++k) {
        auto& kp = pose.kpts2d[k];
        auto& st = joints_[k];
        if (kp.confidence < cfg_.keypoint_conf || kp.x < 0.f || kp.y < 0.f) {
            st.inited2d = false;
            continue;
        }
        if (!st.inited2d) {
            st.x = kp.x; st.y = kp.y; st.dx = 0; st.dy = 0;
            st.inited2d = true;
            continue;
        }
        // Limbs: less lag so fast hand/foot motion keeps up.
        const float minCut = isLimb(k) ? cfg_.kpt2d_min_cutoff * 2.2f
                                       : cfg_.kpt2d_min_cutoff;
        const float beta   = isLimb(k) ? cfg_.kpt2d_beta * 4.f
                                       : cfg_.kpt2d_beta;
        kp.x = oneEuro(kp.x, st.x, st.dx, dt_sec, minCut, beta, cfg_.kpt2d_d_cutoff);
        kp.y = oneEuro(kp.y, st.y, st.dy, dt_sec, minCut, beta, cfg_.kpt2d_d_cutoff);
    }
}

void BoneMeasurement::resetPoseFilters() {
    for (auto& st : joints_) {
        st = JointState{};
    }
    history_.clear();
    head_ = 0;
}

BoneMeasurement::DepthHit BoneMeasurement::tryDepthPatch(const cv::Mat& depth,
                                                         int u, int v,
                                                         float zLo, float zHi) const {
    DepthHit hit;
    if (depth.empty() || depth.type() != CV_16UC1) return hit;
    const int R = std::max(1, cfg_.patch_radius);
    if (u < R || v < R || u >= depth.cols - R || v >= depth.rows - R) return hit;

    const int patchArea = (2 * R + 1) * (2 * R + 1);
    std::vector<float> patch;
    patch.reserve((size_t)patchArea);
    int nonzero = 0;
    for (int dy = -R; dy <= R; ++dy) {
        const uint16_t* row = depth.ptr<uint16_t>(v + dy);
        for (int dx = -R; dx <= R; ++dx) {
            uint16_t d = row[u + dx];
            if (d != 0) {
                ++nonzero;
                patch.push_back((float)d);
            }
        }
    }
    const float validRatio = nonzero / (float)patchArea;
    if (validRatio < cfg_.min_valid_depth_ratio || patch.empty()) return hit;

    std::sort(patch.begin(), patch.end());
    const float Dmm = patch[patch.size() / 2];
    if (Dmm < zLo || Dmm > zHi) return hit;

    float mad = 0.f;
    {
        std::vector<float> absdev;
        absdev.reserve(patch.size());
        for (float d : patch) absdev.push_back(std::fabs(d - Dmm));
        mad = medianSorted(absdev);
    }
    if (mad > cfg_.max_depth_mad_mm) return hit;

    hit.ok = true;
    hit.z_mm = Dmm;
    hit.mad_mm = mad;
    hit.u = u;
    hit.v = v;
    return hit;
}

BoneMeasurement::DepthHit BoneMeasurement::sampleDepthRobust(
        const cv::Mat& depth, float u0, float v0,
        float zLo, float zHi, float refZ_mm, float lastZ_mm,
        float parentU, float parentV, bool haveParent) const {
    const int iu0 = (int)std::lround(u0);
    const int iv0 = (int)std::lround(v0);

    auto scoreHit = [&](const DepthHit& h) -> float {
        if (!h.ok) return -1e9f;
        // Prefer low MAD, close to ref/last, and near the original joint pixel.
        float s = -h.mad_mm;
        const float du = (float)(h.u - iu0), dv = (float)(h.v - iv0);
        s -= 0.15f * std::sqrt(du * du + dv * dv);
        if (refZ_mm > 0.f) s -= 0.02f * std::fabs(h.z_mm - refZ_mm);
        if (lastZ_mm > 0.f) {
            const float jump = std::fabs(h.z_mm - lastZ_mm);
            if (jump > cfg_.max_depth_jump_mm) return -1e9f;
            s -= 0.01f * jump;
        }
        return s;
    };

    DepthHit best = tryDepthPatch(depth, iu0, iv0, zLo, zHi);
    float bestScore = scoreHit(best);

    // Neighborhood only: a few pixels around the joint (no long along-bone grabs).
    const int searchR = std::max(0, cfg_.depth_search_radius_px);
    const int step = std::max(1, cfg_.depth_search_step_px);
    if (searchR > 0 && (!best.ok || best.mad_mm > cfg_.max_depth_mad_mm * 0.6f)) {
        for (int r = step; r <= searchR; r += step) {
            for (int dy = -r; dy <= r; dy += step) {
                for (int dx = -r; dx <= r; dx += step) {
                    if (std::max(std::abs(dx), std::abs(dy)) < r - step + 1) continue;
                    DepthHit h = tryDepthPatch(depth, iu0 + dx, iv0 + dy, zLo, zHi);
                    const float sc = scoreHit(h);
                    if (sc > bestScore) { bestScore = sc; best = h; }
                }
            }
            if (best.ok && best.mad_mm <= cfg_.max_depth_mad_mm * 0.5f && bestScore > -50.f)
                break;
        }
    }

    // Optional micro-nudge toward parent (1..min(2,radius) px only) if still bad.
    if (haveParent && (!best.ok || best.mad_mm > cfg_.max_depth_mad_mm * 0.6f)) {
        const float pdu = parentU - u0, pdv = parentV - v0;
        const float plen = std::sqrt(pdu * pdu + pdv * pdv);
        if (plen > 1.f) {
            const float ux = pdu / plen, uy = pdv / plen;
            const int nMax = std::min(2, searchR > 0 ? searchR : 2);
            for (int n = 1; n <= nMax; ++n) {
                DepthHit h = tryDepthPatch(depth,
                    (int)std::lround(u0 + ux * (float)n),
                    (int)std::lround(v0 + uy * (float)n),
                    zLo, zHi);
                const float sc = scoreHit(h);
                if (sc > bestScore) { bestScore = sc; best = h; }
            }
        }
    }

    // Always report the joint pixel as sample UV — we only borrow Z from neighbors.
    // Using offset UV for back-project made limbs slide/jump across the image.
    if (best.ok) {
        best.u = iu0;
        best.v = iv0;
    }
    return best;
}

void BoneMeasurement::backProject(const CameraIntrinsics& K, const cv::Mat& depth,
                                  PersonPose& pose) {
    if (!K.valid || depth.empty()) return;

    // Reconstruction band: slightly wider than lock/measure band so wrists/ankles
    // a bit nearer/farther than the torso still get valid 3D (spatial angles).
    const float zLo = std::max(200.f, cfg_.min_depth_mm - 600.f);
    const float zHi = std::min(8000.f, cfg_.max_depth_mm + 600.f);

    // COCO parent toward torso (for inward depth rescue).
    static constexpr int kParent[KP_COCO17] = {
        /*nose*/ KP_LEFT_SHOULDER, // will blend with right below if needed
        KP_NOSE, KP_NOSE, KP_LEFT_EYE, KP_RIGHT_EYE,
        KP_LEFT_HIP, KP_RIGHT_HIP,           // shoulders → hips (stable)
        KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER, // elbows
        KP_LEFT_ELBOW, KP_RIGHT_ELBOW,       // wrists
        KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER, // hips → shoulders
        KP_LEFT_HIP, KP_RIGHT_HIP,           // knees
        KP_LEFT_KNEE, KP_RIGHT_KNEE          // ankles
    };

    std::array<float, KP_MAX> rawZ{};
    std::array<bool, KP_MAX>  rawOk{};
    std::array<float, KP_MAX> sampleU{};
    std::array<float, KP_MAX> sampleV{};
    rawZ.fill(-1.f);
    rawOk.fill(false);

    // Pass 1: robust depth at each joint (neighborhood + toward parent).
    for (int k = 0; k < pose.num_kpts && k < KP_MAX; ++k) {
        auto& kp2 = pose.kpts2d[k];
        pose.kpts3d[k].valid = false;
        if (kp2.confidence < cfg_.keypoint_conf) continue;

        float parentU = kp2.x, parentV = kp2.y;
        bool haveParent = false;
        if (k < KP_COCO17) {
            int p = kParent[k];
            // Nose: use mid-shoulder when both exist.
            if (k == KP_NOSE) {
                const auto& ls = pose.kpts2d[KP_LEFT_SHOULDER];
                const auto& rs = pose.kpts2d[KP_RIGHT_SHOULDER];
                if (ls.confidence >= cfg_.keypoint_conf && rs.confidence >= cfg_.keypoint_conf) {
                    parentU = 0.5f * (ls.x + rs.x);
                    parentV = 0.5f * (ls.y + rs.y);
                    haveParent = true;
                }
            } else if (p >= 0 && p < pose.num_kpts &&
                       pose.kpts2d[p].confidence >= cfg_.keypoint_conf) {
                parentU = pose.kpts2d[p].x;
                parentV = pose.kpts2d[p].y;
                haveParent = true;
            }
        }

        const float lastZ = joints_[k].last_depth_mm;
        DepthHit hit = sampleDepthRobust(depth, kp2.x, kp2.y, zLo, zHi,
                                         /*refZ*/ lastZ, lastZ,
                                         parentU, parentV, haveParent);
        if (!hit.ok) continue;
        rawZ[k] = hit.z_mm;
        rawOk[k] = true;
        sampleU[k] = (float)hit.u;
        sampleV[k] = (float)hit.v;
    }

    // Torso reference depth (shoulders + hips).
    float torsoZ = -1.f;
    {
        std::vector<float> tz;
        const int torsoIds[] = {
            KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER, KP_LEFT_HIP, KP_RIGHT_HIP
        };
        for (int id : torsoIds) {
            if (id < pose.num_kpts && rawOk[id]) tz.push_back(rawZ[id]);
        }
        if (!tz.empty()) torsoZ = medianSorted(tz);
    }

    // Pass 2: reject / rescue extremities that look like background leaks.
    const int extremityIds[] = {
        KP_LEFT_ELBOW, KP_RIGHT_ELBOW, KP_LEFT_WRIST, KP_RIGHT_WRIST,
        KP_LEFT_KNEE, KP_RIGHT_KNEE, KP_LEFT_ANKLE, KP_RIGHT_ANKLE,
        KP_LEFT_EAR, KP_RIGHT_EAR, KP_NOSE,
        KP_LEFT_EYE, KP_RIGHT_EYE
    };
    if (torsoZ > 0.f) {
        for (int id : extremityIds) {
            if (id >= pose.num_kpts) continue;
            auto& kp2 = pose.kpts2d[id];
            if (kp2.confidence < cfg_.keypoint_conf) continue;

            const bool badBg = rawOk[id] && (rawZ[id] - torsoZ > cfg_.max_torso_delta_mm);
            if (rawOk[id] && !badBg) continue;

            // Rescue: search again preferring depths near torso.
            float parentU = kp2.x, parentV = kp2.y;
            bool haveParent = false;
            if (id < KP_COCO17) {
                int p = kParent[id];
                if (id == KP_NOSE) {
                    const auto& ls = pose.kpts2d[KP_LEFT_SHOULDER];
                    const auto& rs = pose.kpts2d[KP_RIGHT_SHOULDER];
                    if (ls.confidence >= cfg_.keypoint_conf &&
                        rs.confidence >= cfg_.keypoint_conf) {
                        parentU = 0.5f * (ls.x + rs.x);
                        parentV = 0.5f * (ls.y + rs.y);
                        haveParent = true;
                    }
                } else if (p >= 0 && p < pose.num_kpts &&
                           pose.kpts2d[p].confidence >= cfg_.keypoint_conf) {
                    parentU = pose.kpts2d[p].x;
                    parentV = pose.kpts2d[p].y;
                    haveParent = true;
                }
            }
            DepthHit hit = sampleDepthRobust(depth, kp2.x, kp2.y, zLo, zHi,
                                             torsoZ, joints_[id].last_depth_mm,
                                             parentU, parentV, haveParent);
            if (hit.ok && (hit.z_mm - torsoZ) <= cfg_.max_torso_delta_mm) {
                rawZ[id] = hit.z_mm;
                rawOk[id] = true;
                sampleU[id] = (float)hit.u;
                sampleV[id] = (float)hit.v;
            } else if (badBg) {
                rawOk[id] = false;
            }
        }
    }

    // Pass 3: write 3D using the reliable sample pixel (not necessarily joint UV).
    for (int k = 0; k < pose.num_kpts && k < KP_MAX; ++k) {
        auto& kp2 = pose.kpts2d[k];
        auto& kp3 = pose.kpts3d[k];
        auto& st  = joints_[k];
        kp3.valid = false;

        if (rawOk[k]) {
            const float zMeas = rawZ[k];
            const float uu = sampleU[k];
            const float vv = sampleV[k];
            float x = (uu - K.cx) * zMeas / K.fx;
            float y = (vv - K.cy) * zMeas / K.fy;
            float z = zMeas;

            if (st.inited3d && cfg_.kpt3d_ema > 0.f && cfg_.kpt3d_ema < 1.f) {
                const float a = cfg_.kpt3d_ema;
                x = a * x + (1.f - a) * st.last3d.x;
                y = a * y + (1.f - a) * st.last3d.y;
                z = a * z + (1.f - a) * st.last3d.z;
            }
            kp3.x = x; kp3.y = y; kp3.z = z;
            kp3.valid = true;
            st.last3d = kp3;
            st.last_depth_mm = zMeas;
            st.hold_left = cfg_.hold_frames;
            st.inited3d = true;
            (void)kp2;
        } else if (st.inited3d && st.hold_left > 0) {
            kp3 = st.last3d;
            kp3.valid = true;
            --st.hold_left;
        } else {
            st.inited3d = false;
            st.last_depth_mm = -1.f;
        }
    }
}

std::vector<BoneSample> BoneMeasurement::measure(const PersonPose& pose,
                                                 const std::vector<BoneSample>& boneDef) const {
    std::vector<BoneSample> out;
    out.reserve(boneDef.size());
    for (const auto& b : boneDef) {
        BoneSample s = b;
        s.valid = false;
        if (b.a < 0 || b.b < 0 || b.a >= KP_MAX || b.b >= KP_MAX ||
            b.a >= pose.num_kpts || b.b >= pose.num_kpts) {
            out.push_back(s);
            continue;
        }
        const auto& A = pose.kpts3d[b.a];
        const auto& B = pose.kpts3d[b.b];
        if (A.valid && B.valid) {
            float dx = A.x - B.x, dy = A.y - B.y, dz = A.z - B.z;
            s.length_mm = std::sqrt(dx * dx + dy * dy + dz * dz);
            s.valid = true;
        }
        out.push_back(s);
    }
    return out;
}

std::vector<BoneSample> BoneMeasurement::smooth(const std::vector<BoneSample>& frame) {
    if (cfg_.temporal_window <= 1) return frame;

    const size_t W = (size_t)cfg_.temporal_window;
    if (history_.size() != frame.size() * W) {
        history_.assign(frame.size() * W, -1.f);
        head_ = 0;
    }

    std::vector<BoneSample> out = frame;
    std::vector<float> tmp;
    tmp.reserve(W);

    for (size_t i = 0; i < frame.size(); ++i) {
        // Current median of history (before insert) for outlier gate.
        tmp.clear();
        for (size_t j = 0; j < W; ++j) {
            float v = history_[i * W + j];
            if (v > 0.f) tmp.push_back(v);
        }
        float med = tmp.empty() ? -1.f : medianSorted(tmp);

        float write = -1.f;
        if (frame[i].valid) {
            write = frame[i].length_mm;
            if (med > 0.f && cfg_.bone_outlier_frac > 0.f) {
                const float lim = med * cfg_.bone_outlier_frac;
                if (std::fabs(write - med) > std::max(lim, 25.f)) {
                    // Outlier: do not pollute the window (occlusion spike).
                    write = -1.f;
                }
            }
        }
        history_[i * W + head_] = write;
    }
    head_ = (head_ + 1) % W;

    for (size_t i = 0; i < out.size(); ++i) {
        tmp.clear();
        for (size_t j = 0; j < W; ++j) {
            float v = history_[i * W + j];
            if (v > 0.f) tmp.push_back(v);
        }
        out[i].n_samples = (int)tmp.size();
        out[i].std_mm = 0.f;
        if (tmp.empty()) {
            out[i].valid = false;
        } else {
            std::sort(tmp.begin(), tmp.end());
            out[i].length_mm = tmp[tmp.size() / 2];
            out[i].valid = true;
            if (tmp.size() >= 2) {
                double sum = 0.0;
                for (float v : tmp) sum += v;
                double mean = sum / (double)tmp.size();
                double acc = 0.0;
                for (float v : tmp) {
                    double d = (double)v - mean;
                    acc += d * d;
                }
                out[i].std_mm = (float)std::sqrt(acc / (double)tmp.size());
            }
        }
    }
    return out;
}

}  // namespace bs2
