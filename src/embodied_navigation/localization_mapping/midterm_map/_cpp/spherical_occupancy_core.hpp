#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <unordered_map>
#include <vector>

namespace midterm_occ {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;
constexpr double kDegToRad = kPi / 180.0;
constexpr int64_t kAxisBits = 21;
constexpr int64_t kAxisOffset = int64_t{1} << (kAxisBits - 1);
constexpr int64_t kAxisMask = (int64_t{1} << kAxisBits) - 1;

enum class LifecycleState : uint8_t {
    Candidate = 0,
    Active = 1,
    Verified = 2,
    Disputed = 3,
    Evicted = 4,
};

struct ProjectionProfile {
    int az_bins = 1024;
    int el_bins = 64;
    double el_min_deg = -25.0;
    double el_max_deg = 4.5;
    double az_min_deg = -180.0;
    double az_max_deg = 180.0;
    double max_range = 50.0;
    double support_cell_size = 1.8;
    bool full_360 = true;
    int min_free_votes = 3;
};

inline ProjectionProfile make_profile_kitti64() { return {}; }
inline ProjectionProfile make_profile_os1_32() {
    ProjectionProfile p;
    p.az_bins = 1024; p.el_bins = 32; p.el_min_deg = -22.5; p.el_max_deg = 22.5;
    p.max_range = 30.0; p.support_cell_size = 0.8; p.full_360 = true; p.min_free_votes = 2;
    return p;
}
inline ProjectionProfile make_profile_mid360() {
    ProjectionProfile p;
    p.az_bins = 512; p.el_bins = 32; p.el_min_deg = -7.0; p.el_max_deg = 52.0;
    p.max_range = 35.0; p.support_cell_size = 1.2; p.full_360 = true; p.min_free_votes = 3;
    return p;
}
inline ProjectionProfile make_profile_avia() {
    ProjectionProfile p;
    p.az_bins = 320; p.el_bins = 128; p.el_min_deg = -39.0; p.el_max_deg = 39.0;
    p.az_min_deg = -35.5; p.az_max_deg = 35.5;
    p.max_range = 40.0; p.support_cell_size = 1.2; p.full_360 = false; p.min_free_votes = 3;
    return p;
}

// 线性插值分位数（与 numpy.percentile 默认 linear 语义一致）。
inline double percentile_linear(std::vector<double> &vals, double q_pct) {
    if (vals.empty())
        return 0.0;
    std::sort(vals.begin(), vals.end());
    if (vals.size() == 1)
        return vals[0];
    const double pos = std::max(0.0, std::min(100.0, q_pct)) * 0.01 * static_cast<double>(vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(vals.size() - 1, lo + 1);
    const double frac = pos - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

// 由实测点云自动标定视场、线束垂直角间距与投影分辨率（镜像 Python auto_calibrate_profile）。
inline ProjectionProfile auto_calibrate_profile(const float *pts_lidar, size_t n_pts,
                                                double max_range_opt = -1.0) {
    if (!pts_lidar || n_pts < 64)
        return make_profile_os1_32();
    std::vector<double> r_valid;
    r_valid.reserve(n_pts);
    for (size_t i = 0; i < n_pts; ++i) {
        const double x = pts_lidar[3 * i];
        const double y = pts_lidar[3 * i + 1];
        const double z = pts_lidar[3 * i + 2];
        const double r = std::sqrt(x * x + y * y + z * z);
        if (std::isfinite(r) && r > 0.5)
            r_valid.push_back(r);
    }
    if (r_valid.empty())
        return make_profile_os1_32();

    double max_r = max_range_opt;
    if (max_r <= 0.0) {
        const double p985 = percentile_linear(r_valid, 98.5);
        max_r = std::max(15.0, std::min(60.0, p985));
    }

    std::vector<double> az_vec;
    std::vector<double> el_vec;
    az_vec.reserve(n_pts);
    el_vec.reserve(n_pts);
    for (int pass = 0; pass < 2; ++pass) {
        az_vec.clear();
        el_vec.clear();
        const bool apply_max = (pass == 0);
        for (size_t i = 0; i < n_pts; ++i) {
            const double x = pts_lidar[3 * i];
            const double y = pts_lidar[3 * i + 1];
            const double z = pts_lidar[3 * i + 2];
            const double r = std::sqrt(x * x + y * y + z * z);
            if (!std::isfinite(r) || r <= 0.5)
                continue;
            if (apply_max && r > max_r)
                continue;
            const double az = std::atan2(y, x) * kRadToDeg;
            const double s = std::max(-1.0, std::min(1.0, z / std::max(r, 1e-6)));
            const double el = std::asin(s) * kRadToDeg;
            az_vec.push_back(az);
            el_vec.push_back(el);
        }
        if (az_vec.size() >= 64 || !apply_max)
            break;
    }
    const size_t n_eff = az_vec.size();
    std::vector<double> el_sort = el_vec;
    const double el_lo = percentile_linear(el_sort, 0.5);
    const double el_hi = percentile_linear(el_sort, 99.5);
    double el_min = std::max(-89.0, el_lo - 1.5);
    double el_max = std::min(89.0, el_hi + 1.5);
    if (el_max - el_min < 5.0) {
        el_min = -15.0;
        el_max = 15.0;
    }

    // 按 36 个 10° 扇区判别是否为 360° 全周扫描雷达。
    std::array<uint8_t, 36> sec_occ{};
    for (double az : az_vec) {
        int s = static_cast<int>(std::floor((az + 180.0) / 10.0));
        s = std::max(0, std::min(35, s));
        sec_occ[s] = 1;
    }
    int occ_sec = 0;
    for (uint8_t v : sec_occ) occ_sec += v;
    const bool full_360 = (occ_sec >= 30);

    double az_min = -180.0, az_max = 180.0;
    std::array<double, 4> centers{};
    if (full_360) {
        centers = {-90.0, 0.0, 90.0, 180.0};
    } else {
        std::vector<double> az_sort = az_vec;
        const double az_lo = percentile_linear(az_sort, 0.5);
        const double az_hi = percentile_linear(az_sort, 99.5);
        az_min = std::max(-180.0, az_lo - 2.0);
        az_max = std::min(180.0, az_hi + 2.0);
        const double c0 = az_min + 5.0;
        const double c3 = az_max - 5.0;
        for (int i = 0; i < 4; ++i)
            centers[i] = c0 + (c3 - c0) * (static_cast<double>(i) / 3.0);
    }

    // 在 4 个窄方位楔形内排序俯仰角，用中位差估计真实线束垂直角间距。
    std::vector<double> diffs;
    std::vector<double> wedge;
    diffs.reserve(4096);
    wedge.reserve(1024);
    for (double c : centers) {
        wedge.clear();
        for (size_t i = 0; i < n_eff; ++i) {
            double d = std::fmod(az_vec[i] - c + 180.0, 360.0);
            if (d < 0.0) d += 360.0;
            if (std::abs(d - 180.0) < 2.0)
                wedge.push_back(el_vec[i]);
        }
        if (wedge.size() >= 6) {
            std::sort(wedge.begin(), wedge.end());
            for (size_t k = 1; k < wedge.size(); ++k) {
                const double de = wedge[k] - wedge[k - 1];
                if (de >= 0.15 && de <= 5.0)
                    diffs.push_back(de);
            }
        }
    }
    double d_el = 1.0;
    if (!diffs.empty()) {
        std::sort(diffs.begin(), diffs.end());
        const size_t mid = diffs.size() / 2;
        d_el = (diffs.size() % 2 == 1) ? diffs[mid] : 0.5 * (diffs[mid - 1] + diffs[mid]);
    }
    d_el = std::max(0.25, std::min(3.0, d_el));

    // 全周旋转雷达上限 64 线防双雷达交错过采样挤占方位分辨率；窄视场固态雷达允许至 128。
    const int el_cap = full_360 ? 64 : 128;
    const int el_bins = std::max(16, std::min(el_cap, static_cast<int>(std::rint((el_max - el_min) / d_el))));
    const double az_raw = std::rint(static_cast<double>(n_eff) / std::max(1.0, 0.85 * static_cast<double>(el_bins)));
    const int az_bins = std::max(256, std::min(1024, static_cast<int>(std::rint(az_raw / 32.0) * 32.0)));
    const double support_cell = std::max(0.8, std::min(2.0, 0.03 * max_r));

    ProjectionProfile prof;
    prof.az_bins = az_bins;
    prof.el_bins = el_bins;
    prof.el_min_deg = el_min;
    prof.el_max_deg = el_max;
    prof.az_min_deg = az_min;
    prof.az_max_deg = az_max;
    prof.max_range = max_r;
    prof.support_cell_size = support_cell;
    prof.full_360 = full_360;
    prof.min_free_votes = 3;
    return prof;
}

struct Config {
    ProjectionProfile profile;
    int max_keyframes = 10;
    // 关键帧留存策略：0=fifo（兼容基线），1=multiscale（三层等预算留存）。
    int kf_retention_policy = 0;
    double ms_recent_s = 0.5;
    double ms_mid_s = 3.0;
    double ms_far_s = 12.0;
    int64_t kf_min_dt_ns = 250000000LL;
    double kf_min_trans_m = 0.30;
    double kf_min_rot_deg = 5.0;
    int64_t near_kf_min_dt_ns = 180000000LL;
    // 传感器物理参数（与 Python SphericalOccupancyConfig 100% 对齐）。
    bool auto_calibrate_sensor = false;
    double min_range = 0.5;
    double sigma_r_m = 0.02;
    double sigma_beam_rad = 0.002;
    double sigma_pose_m = 0.015;
    double voxel_downsample_m = 0.05;
    double k_sigma = 2.5;
    double min_incidence_cos = 0.25;
    int min_valid_neighbors = 2;
    int min_free_votes = -1;
    int min_dynamic_neighbors_5x5 = 4;
    bool enable_exact_pixel_hit = true;
    // SPRT 序贯似然比打分。
    bool enable_sprt = true;
    double sprt_l_free = 2.83;
    double sprt_l_hit = -1.85;
    double sprt_t_dyn = 6.86;
    double sprt_t_static = -3.5;
    // 静态结构屏障模式：0=sprt, 1=strong_hit, 2=none。
    int barrier_mode = 0;
    // 物理掠射角参考正切上限（约 65° 入射角，tan(65°)=2.1445）。
    double grazing_tan = 2.1445;
    // 单次纯几何 26-邻域体素切簇 + 簇级双向投票。
    bool enable_cluster_voting = true;
    double cluster_voxel_m = 0.0;
    int cluster_min_points = 6;
    int cluster_min_seeds = 6;
    double cluster_promote_ratio = 0.20;
    double cluster_suppress_ratio = 0.10;
    double cluster_max_xy_m = 16.0;
    double cluster_max_z_m = 5.0;
    // 反向实->空表面清退与局部拆分门限。
    int verify_hit_frames = 3;
    int dispute_free_streak = 2;
    int retire_free_streak = 4;
    int64_t retire_min_span_ns = 300000000LL;
    int mixed_min_hit_frames = 3;
    int mixed_min_free_frames = 3;
    double mixed_split_min_sep_m = 0.12;
    // 局部静态支撑面保护上限（实际容差由格内拟合残差 sigma_plane 自适应推导）。
    double support_max_tilt_deg = 35.0;
    double support_plane_tol_m = 0.12;
    bool adaptive_support_tol = true;
    // Step 2/3T：早期旁路候选簇与安全续跟参数（默认关闭保持原 C ABI 逐点兼容）。
    bool enable_shadow_candidates = false;
    int shadow_min_seeds = 3;
    int shadow_min_weak_free = 6;
    double long_static_hit_age_s = 1.5;
};

struct ShadowClusterCandidateC {
    double center[3] = {0.0, 0.0, 0.0};
    double extent_xyz[3] = {0.15, 0.15, 0.15};
    int seed_count = 0;
    int weak_free_count = 0;
    int point_count = 0;
    double void_ratio = 0.0;
    uint32_t first_point_idx = 0;
    bool continuation_only = false;
    std::vector<uint32_t> point_indices;
    // 均匀降采样上限 96 点（扁平 3*K），供可观测子空间刚体运动检验使用。
    std::vector<double> icp_pts;
};

struct MovingTrackPredC {
    int32_t track_id = 0;
    double pred_center[3] = {0.0, 0.0, 0.0};
    double velocity[3] = {0.0, 0.0, 0.0};
    double extent_xyz[3] = {0.15, 0.15, 0.15};
};

struct DynamicClusterC {
    double center[3] = {0.0, 0.0, 0.0};
    double extent_xyz[3] = {0.15, 0.15, 0.15};
    int seed_count = 0;
    int point_count = 0;
    uint32_t first_point_idx = 0;
    // 均匀降采样上限 48 点的三维坐标（扁平 3*K），供 C++17 Track 做轻量 trimmed ICP。
    std::vector<double> icp_pts;
};

struct SurfaceInput {
    int64_t surface_id = 0;
    double cx = 0.0, cy = 0.0, cz = 0.0;
    double nx = 0.0, ny = 0.0, nz = 1.0;
    double radius = 0.3;
    int hit_count = 0;
    int64_t last_hit_ns = 0;
    bool frozen = false;
};

struct SurfaceTemporalState {
    int hit_frames = 0;
    int free_frames = 0;
    int free_streak = 0;
    int occluded_frames = 0;
    int64_t last_hit_ns = 0;
    int64_t first_free_ns = 0;
    int64_t last_free_ns = 0;
    int64_t last_eval_frame_id = -1;
    double hit_sum[3] = {0.0, 0.0, 0.0};
    int hit_centroid_frames = 0;
    double free_sum[3] = {0.0, 0.0, 0.0};
    int free_centroid_frames = 0;
    LifecycleState lifecycle = LifecycleState::Active;
};

struct BackwardResult {
    std::vector<int64_t> evicted_ids;
    std::vector<int64_t> disputed_ids;
    std::vector<int64_t> split_ids;
};

struct Keyframe {
    int64_t frame_id = -1;
    int64_t stamp_ns = 0;
    double R_w_l[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double t_w_l[3] = {0, 0, 0};
    std::vector<float> depth;
    std::vector<float> min_3x3;
    std::vector<float> max_3x3;
    std::vector<uint8_t> cnt_3x3;

    void resize(int h, int w) {
        const size_t n = static_cast<size_t>(h) * static_cast<size_t>(w);
        depth.assign(n, 0.0f);
        min_3x3.assign(n, std::numeric_limits<float>::infinity());
        max_3x3.assign(n, -1.0f);
        cnt_3x3.assign(n, 0);
    }
};

// 将世界系点逆变换至雷达系。
inline void world_to_lidar(const double R_w_l[9], const double t_w_l[3],
                           double wx, double wy, double wz,
                           double &lx, double &ly, double &lz) {
    const double dx = wx - t_w_l[0];
    const double dy = wy - t_w_l[1];
    const double dz = wz - t_w_l[2];
    lx = R_w_l[0] * dx + R_w_l[3] * dy + R_w_l[6] * dz;
    ly = R_w_l[1] * dx + R_w_l[4] * dy + R_w_l[7] * dz;
    lz = R_w_l[2] * dx + R_w_l[5] * dy + R_w_l[8] * dz;
}

inline bool project_lidar_point(double x, double y, double z, const ProjectionProfile &p,
                                int &v_out, int &u_out, float &r_out) {
    const double r = std::sqrt(x * x + y * y + z * z);
    r_out = static_cast<float>(r);
    if (!std::isfinite(r) || r <= 1e-4 || r > p.max_range)
        return false;
    const double az = std::atan2(y, x) * kRadToDeg;
    const double s = std::max(-1.0, std::min(1.0, z / r));
    const double el = std::asin(s) * kRadToDeg;
    const double vf = (el - p.el_min_deg) / (p.el_max_deg - p.el_min_deg) * p.el_bins;
    if (vf < 0.0 || vf >= p.el_bins)
        return false;
    const double uf = (az - p.az_min_deg) / (p.az_max_deg - p.az_min_deg) * p.az_bins;
    int u = static_cast<int>(std::floor(uf));
    if (p.full_360) {
        u %= p.az_bins;
        if (u < 0)
            u += p.az_bins;
    } else if (uf < 0.0 || uf >= p.az_bins) {
        return false;
    }
    v_out = static_cast<int>(std::floor(vf));
    u_out = u;
    return true;
}

// 水平格网局部静态支撑面估计（含格内残差 RMS 自适应容差与最小离地物体高度门限）。
inline void estimate_support_mask(const double *pts_w, size_t n_pts,
                                  double cell_size, double max_tilt_deg, double plane_tol_m,
                                  uint8_t *out_mask, double *out_height_opt = nullptr,
                                  double sigma_r_m = 0.02, bool adaptive_residual_tol = true,
                                  double *out_min_obj_h_opt = nullptr) {
    std::fill_n(out_mask, n_pts, uint8_t{0});
    if (out_height_opt)
        std::fill_n(out_height_opt, n_pts, 0.0);
    if (out_min_obj_h_opt)
        std::fill_n(out_min_obj_h_opt, n_pts, std::max(2.0 * sigma_r_m, 0.04));
    if (n_pts == 0 || cell_size <= 0.0)
        return;

    const double max_tan = std::tan(max_tilt_deg * kDegToRad);
    const double sub_size = cell_size / 3.0;
    auto pack2d = [](int64_t gx, int64_t gy) -> uint64_t {
        return (static_cast<uint64_t>(gx + (1LL << 31)) << 32) |
               static_cast<uint32_t>(gy + (1LL << 31));
    };
    struct CellPts { std::vector<size_t> idx; };
    std::unordered_map<uint64_t, CellPts> cells;
    cells.reserve(n_pts / 16 + 16);
    for (size_t i = 0; i < n_pts; ++i) {
        const double x = pts_w[3 * i], y = pts_w[3 * i + 1], z = pts_w[3 * i + 2];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
            continue;
        const int64_t gx = static_cast<int64_t>(std::floor(x / cell_size));
        const int64_t gy = static_cast<int64_t>(std::floor(y / cell_size));
        cells[pack2d(gx, gy)].idx.push_back(i);
    }

    auto solve3 = [](double A[3][3], double b[3], double x[3]) -> bool {
        double M[3][4] = {
            {A[0][0], A[0][1], A[0][2], b[0]},
            {A[1][0], A[1][1], A[1][2], b[1]},
            {A[2][0], A[2][1], A[2][2], b[2]},
        };
        for (int col = 0; col < 3; ++col) {
            int piv = col;
            double best = std::abs(M[col][col]);
            for (int r = col + 1; r < 3; ++r) {
                if (std::abs(M[r][col]) > best) {
                    best = std::abs(M[r][col]);
                    piv = r;
                }
            }
            if (best < 1e-12)
                return false;
            if (piv != col) {
                for (int k = col; k < 4; ++k)
                    std::swap(M[col][k], M[piv][k]);
            }
            const double inv = 1.0 / M[col][col];
            for (int r = col + 1; r < 3; ++r) {
                const double f = M[r][col] * inv;
                for (int k = col; k < 4; ++k)
                    M[r][k] -= f * M[col][k];
            }
        }
        for (int r = 2; r >= 0; --r) {
            double s = M[r][3];
            for (int k = r + 1; k < 3; ++k)
                s -= M[r][k] * x[k];
            x[r] = s / M[r][r];
        }
        return std::isfinite(x[0]) && std::isfinite(x[1]) && std::isfinite(x[2]);
    };

    std::vector<size_t> fit_pts;
    std::vector<uint8_t> inliers;
    std::vector<uint8_t> new_inliers;
    std::vector<double> last_res;
    std::vector<size_t> z_order;
    std::vector<double> cur_z;
    for (const auto &kv : cells) {
        const auto &idxs = kv.second.idx;
        if (idxs.size() < 3)
            continue;
        fit_pts.clear();
        std::array<size_t, 9> best_idx{};
        std::array<double, 9> best_z{};
        best_z.fill(std::numeric_limits<double>::infinity());
        const double x_base = std::floor(pts_w[3 * idxs[0]] / cell_size) * cell_size;
        const double y_base = std::floor(pts_w[3 * idxs[0] + 1] / cell_size) * cell_size;
        for (size_t i : idxs) {
            const int sx = std::max(0, std::min(2, static_cast<int>(std::floor((pts_w[3 * i] - x_base) / sub_size))));
            const int sy = std::max(0, std::min(2, static_cast<int>(std::floor((pts_w[3 * i + 1] - y_base) / sub_size))));
            const int slot = sx * 3 + sy;
            const double z = pts_w[3 * i + 2];
            if (z < best_z[slot]) {
                best_z[slot] = z;
                best_idx[slot] = i;
            }
        }
        for (int s = 0; s < 9; ++s) {
            if (std::isfinite(best_z[s]))
                fit_pts.push_back(best_idx[s]);
        }
        if (fit_pts.size() < 3) {
            z_order.assign(idxs.begin(), idxs.end());
            const size_t keep = std::max<size_t>(3, std::min(idxs.size(), static_cast<size_t>(std::ceil(idxs.size() * 0.4))));
            std::partial_sort(z_order.begin(), z_order.begin() + keep, z_order.end(),
                              [pts_w](size_t l, size_t r) { return pts_w[3 * l + 2] < pts_w[3 * r + 2]; });
            fit_pts.assign(z_order.begin(), z_order.begin() + keep);
        }

        double x0 = 0.0, y0 = 0.0;
        for (size_t i : idxs) {
            x0 += pts_w[3 * i];
            y0 += pts_w[3 * i + 1];
        }
        x0 /= static_cast<double>(idxs.size());
        y0 /= static_cast<double>(idxs.size());

        inliers.assign(fit_pts.size(), uint8_t{1});
        new_inliers.assign(fit_pts.size(), uint8_t{0});
        last_res.assign(fit_pts.size(), 0.0);
        bool has_plane = false;
        double a = 0.0, b = 0.0, c = 0.0;
        const double ref_tol = std::max(plane_tol_m * 1.5, 0.12);
        for (int it = 0; it < 3; ++it) {
            double A[3][3] = {{0}}, rhs[3] = {0}, sol[3] = {0};
            size_t cur_cnt = 0;
            cur_z.clear();
            for (size_t k = 0; k < fit_pts.size(); ++k) {
                if (!inliers[k]) continue;
                const size_t i = fit_pts[k];
                const double dx = pts_w[3 * i] - x0;
                const double dy = pts_w[3 * i + 1] - y0;
                const double z = pts_w[3 * i + 2];
                A[0][0] += dx * dx; A[0][1] += dx * dy; A[0][2] += dx;
                A[1][1] += dy * dy; A[1][2] += dy; A[2][2] += 1.0;
                rhs[0] += dx * z; rhs[1] += dy * z; rhs[2] += z;
                ++cur_cnt;
            }
            if (cur_cnt < 3)
                break;
            A[1][0] = A[0][1]; A[2][0] = A[0][2]; A[2][1] = A[1][2];
            if (solve3(A, rhs, sol)) {
                a = sol[0]; b = sol[1]; c = sol[2];
            } else {
                cur_z.reserve(cur_cnt);
                for (size_t k = 0; k < fit_pts.size(); ++k)
                    if (inliers[k]) cur_z.push_back(pts_w[3 * fit_pts[k] + 2]);
                std::sort(cur_z.begin(), cur_z.end());
                a = 0.0; b = 0.0;
                c = (cur_cnt % 2 == 1) ? cur_z[cur_cnt / 2] : 0.5 * (cur_z[cur_cnt / 2 - 1] + cur_z[cur_cnt / 2]);
            }
            has_plane = true;
            const double inv_n = 1.0 / std::sqrt(a * a + b * b + 1.0);
            size_t new_cnt = 0;
            bool same = true;
            for (size_t k = 0; k < fit_pts.size(); ++k) {
                const size_t i = fit_pts[k];
                const double res = std::abs((pts_w[3 * i] - x0) * a + (pts_w[3 * i + 1] - y0) * b + c - pts_w[3 * i + 2]) * inv_n;
                last_res[k] = res;
                const uint8_t ok = res <= ref_tol ? 1 : 0;
                new_inliers[k] = ok;
                new_cnt += ok;
                if (ok != inliers[k]) same = false;
            }
            if (same || new_cnt < 3)
                break;
            inliers.swap(new_inliers);
        }
        if (!has_plane || std::hypot(a, b) > max_tan)
            continue;

        double res_sq_sum = 0.0;
        size_t res_cnt = 0;
        for (size_t k = 0; k < fit_pts.size(); ++k) {
            if (inliers[k]) {
                res_sq_sum += last_res[k] * last_res[k];
                ++res_cnt;
            }
        }
        if (res_cnt == 0 && !last_res.empty()) {
            for (double r : last_res) res_sq_sum += r * r;
            res_cnt = last_res.size();
        }
        const double sigma_plane = res_cnt > 0 ? std::sqrt(res_sq_sum / static_cast<double>(res_cnt)) : sigma_r_m;
        const double tol_c = adaptive_residual_tol
                                 ? std::min(plane_tol_m, std::max({0.05, 3.0 * sigma_r_m, 2.5 * sigma_plane}))
                                 : plane_tol_m;
        const double h_gate_c = std::max(2.0 * sigma_r_m, 2.0 * sigma_plane);

        const double inv_n = 1.0 / std::sqrt(a * a + b * b + 1.0);
        int in_cnt = 0;
        for (size_t i : idxs) {
            const double dist = std::abs((pts_w[3 * i] - x0) * a + (pts_w[3 * i + 1] - y0) * b + c - pts_w[3 * i + 2]) * inv_n;
            if (dist <= tol_c)
                ++in_cnt;
        }
        if (in_cnt >= 3) {
            for (size_t i : idxs) {
                const double signed_h =
                    (pts_w[3 * i + 2] - ((pts_w[3 * i] - x0) * a + (pts_w[3 * i + 1] - y0) * b + c)) * inv_n;
                if (std::abs(signed_h) <= tol_c) {
                    out_mask[i] = 1;
                    if (out_height_opt)
                        out_height_opt[i] = signed_h;
                    if (out_min_obj_h_opt)
                        out_min_obj_h_opt[i] = h_gate_c;
                }
            }
        }
    }
}

class SphericalOccupancyCore {
  public:
    explicit SphericalOccupancyCore(const Config &cfg) : cfg_(cfg) {
        profile_calibrated_ = !cfg_.auto_calibrate_sensor;
        resize_grids();
        cur_v_.reserve(140000);
        cur_u_.reserve(140000);
        cur_r_.reserve(140000);
        cur_ok_.reserve(140000);
        cur_wx_.reserve(140000);
        cur_wy_.reserve(140000);
        cur_wz_.reserve(140000);
        seed_mask_.reserve(140000);
        barrier_mask_.reserve(140000);
    }

    const Config &config() const noexcept { return cfg_; }
    void set_kf_retention_policy(int policy) noexcept { cfg_.kf_retention_policy = policy; }
    void set_enable_shadow_candidates(bool enabled) noexcept { cfg_.enable_shadow_candidates = enabled; }
    size_t keyframe_count() const noexcept { return keyframes_.size(); }
    const std::vector<DynamicClusterC> &last_dynamic_clusters() const noexcept { return last_clusters_; }
    const std::vector<ShadowClusterCandidateC> &last_shadow_candidates() const noexcept { return last_shadow_cands_; }

    // 若开启自适应标定且尚未完成，则由首帧实测点云自动标定投影轮廓。
    bool ensure_calibrated(const float *pts_lidar, size_t n_pts) {
        if (profile_calibrated_ || !pts_lidar || n_pts < 64)
            return profile_calibrated_;
        cfg_.profile = auto_calibrate_profile(pts_lidar, n_pts, cfg_.profile.max_range);
        profile_calibrated_ = true;
        resize_grids();
        return true;
    }

    size_t forget_surfaces(const std::vector<int64_t> &ids) {
        size_t removed = 0;
        for (auto id : ids)
            removed += states_.erase(id);
        return removed;
    }

    void reset() {
        keyframes_.clear();
        has_near_ = false;
        states_.clear();
        last_clusters_.clear();
        last_shadow_cands_.clear();
    }

    // 处理单帧：输入雷达系点云与传感器位姿，输出逐点动态掩码、完整动态簇及活跃面元演进结果。
    void process_frame(int64_t frame_id, int64_t stamp_ns,
                       const double R_w_l[9], const double t_w_l[3],
                       const float *pts_lidar, size_t n_pts,
                       const uint8_t *support_mask_opt,
                       const SurfaceInput *surfaces, size_t n_surfaces,
                       uint8_t *out_dynamic_mask,
                       BackwardResult *out_backward = nullptr,
                       const double *support_height_opt = nullptr,
                       const double *support_min_obj_h_opt = nullptr) {
        std::fill_n(out_dynamic_mask, n_pts, uint8_t{0});
        last_clusters_.clear();
        last_shadow_cands_.clear();
        if (!profile_calibrated_ && n_pts >= 64)
            ensure_calibrated(pts_lidar, n_pts);

        const ProjectionProfile &prof = cfg_.profile;
        const int h = prof.el_bins;
        const int w = prof.az_bins;
        const size_t hw = static_cast<size_t>(h) * static_cast<size_t>(w);

        // 复用预分配关键帧缓冲，消除每帧 1MB+ 缺页与分配抖动。
        Keyframe cur_kf;
        if (!recycled_kf_.depth.empty()) {
            cur_kf = std::move(recycled_kf_);
        }
        cur_kf.frame_id = frame_id;
        cur_kf.stamp_ns = stamp_ns;
        std::copy_n(R_w_l, 9, cur_kf.R_w_l);
        std::copy_n(t_w_l, 3, cur_kf.t_w_l);
        cur_kf.resize(h, w);

        cur_v_.resize(n_pts);
        cur_u_.resize(n_pts);
        cur_r_.resize(n_pts);
        cur_ok_.resize(n_pts);
        cur_wx_.resize(n_pts);
        cur_wy_.resize(n_pts);
        cur_wz_.resize(n_pts);
        seed_mask_.assign(n_pts, 0);
        barrier_mask_.assign(n_pts, 0);
        if (cfg_.enable_shadow_candidates) {
            weak_free_mask_.assign(n_pts, 0);
            long_static_mask_.assign(n_pts, 0);
            true_ground_mask_.assign(n_pts, 0);
        }

        std::vector<float> &dmap = cur_kf.depth;
        const float inf = std::numeric_limits<float>::infinity();
        std::fill(dmap.begin(), dmap.end(), inf);

        for (size_t i = 0; i < n_pts; ++i) {
            const double fx = pts_lidar[3 * i];
            const double fy = pts_lidar[3 * i + 1];
            const double fz = pts_lidar[3 * i + 2];
            int v = 0, u = 0;
            float r = 0.0f;
            const bool ok = project_lidar_point(fx, fy, fz, prof, v, u, r);
            cur_v_[i] = v;
            cur_u_[i] = u;
            cur_r_[i] = r;
            cur_ok_[i] = ok ? 1 : 0;
            cur_wx_[i] = R_w_l[0] * fx + R_w_l[1] * fy + R_w_l[2] * fz + t_w_l[0];
            cur_wy_[i] = R_w_l[3] * fx + R_w_l[4] * fy + R_w_l[5] * fz + t_w_l[1];
            cur_wz_[i] = R_w_l[6] * fx + R_w_l[7] * fy + R_w_l[8] * fz + t_w_l[2];
            if (ok && r >= static_cast<float>(cfg_.min_range)) {
                const size_t idx = static_cast<size_t>(v) * w + u;
                if (r < dmap[idx])
                    dmap[idx] = r;
            }
        }
        for (size_t i = 0; i < hw; ++i) {
            if (!std::isfinite(dmap[i]))
                dmap[i] = 0.0f;
        }
        compute_3x3_stats(cur_kf);

        // 按时间戳升序收集历史参考帧（含近滞后帧）。
        std::vector<const Keyframe *> hist;
        hist.reserve(keyframes_.size() + 1);
        for (const auto &kf : keyframes_)
            hist.push_back(&kf);
        if (has_near_ && (stamp_ns - near_kf_.stamp_ns) >= cfg_.near_kf_min_dt_ns) {
            bool dup = false;
            for (const auto *k : hist) {
                if (k->frame_id == near_kf_.frame_id) { dup = true; break; }
            }
            if (!dup)
                hist.push_back(&near_kf_);
        }
        std::sort(hist.begin(), hist.end(),
                  [](const Keyframe *a, const Keyframe *b) { return a->stamp_ns < b->stamp_ns; });

        // 前向查 空->实：SPRT 高精度种子 + 静态屏障。
        if (hist.size() >= 2 && n_pts > 0) {
            const double d_az = (prof.az_max_deg - prof.az_min_deg) / std::max(1, prof.az_bins) * kDegToRad;
            const double d_el = (prof.el_max_deg - prof.el_min_deg) / std::max(1, prof.el_bins) * kDegToRad;
            const double d_eff = std::min(std::max(d_az, d_el), 0.025);
            const double proj_coeff = std::tan(d_eff) * cfg_.grazing_tan;
            const double base_sq = cfg_.sigma_r_m * cfg_.sigma_r_m + cfg_.sigma_pose_m * cfg_.sigma_pose_m;
            const double vox_half_diag = 0.5 * std::sqrt(3.0) * cfg_.voxel_downsample_m;
            const int min_vc = cfg_.min_valid_neighbors;
            const double t_dyn = effective_sprt_t_dyn();
            const int need_free = std::min(
                cfg_.min_free_votes > 0 ? cfg_.min_free_votes : prof.min_free_votes,
                static_cast<int>(hist.size()));

            const double r_max_sq = prof.max_range * prof.max_range;
            const double sin_el_min = std::sin(prof.el_min_deg * kDegToRad);
            const double sin_el_max = std::sin(prof.el_max_deg * kDegToRad);
            const double ang_coeff_sq = cfg_.sigma_beam_rad * cfg_.sigma_beam_rad + proj_coeff * proj_coeff;
            const double el_span_inv = static_cast<double>(h) / (prof.el_max_deg - prof.el_min_deg);
            const double az_span_inv = static_cast<double>(w) / (prof.az_max_deg - prof.az_min_deg);
            bool any_raw_seed = false;
            bool any_weak_free = false;
            const int64_t long_static_age_ns = static_cast<int64_t>(cfg_.long_static_hit_age_s * 1e9);
            for (size_t i = 0; i < n_pts; ++i) {
                if (!cur_ok_[i] || cur_r_[i] < static_cast<float>(cfg_.min_range))
                    continue;
                if (support_mask_opt && support_mask_opt[i])
                    continue;
                const double wx = cur_wx_[i];
                const double wy = cur_wy_[i];
                const double wz = cur_wz_[i];
                int fv = 0, hv = 0;
                int64_t oldest_hit_ns = -1;
                double llr = 0.0;
                const int n_hist = static_cast<int>(hist.size());
                for (int hi = 0; hi < n_hist; ++hi) {
                    const Keyframe *kf = hist[hi];
                    double kx, ky, kz;
                    world_to_lidar(kf->R_w_l, kf->t_w_l, wx, wy, wz, kx, ky, kz);
                    const double r2 = kx * kx + ky * ky + kz * kz;
                    if (!std::isfinite(r2) || r2 <= 1e-8 || r2 > r_max_sq)
                        continue;
                    const double r_raw = std::sqrt(r2);
                    const double sin_el = std::max(-1.0, std::min(1.0, kz / r_raw));
                    if (sin_el < sin_el_min - 1e-4 || sin_el > sin_el_max + 1e-4)
                        continue;
                    const double el = std::asin(sin_el) * kRadToDeg;
                    const double vf = (el - prof.el_min_deg) * el_span_inv;
                    if (vf < 0.0 || vf >= h)
                        continue;
                    const double az = std::atan2(ky, kx) * kRadToDeg;
                    const double uf = (az - prof.az_min_deg) * az_span_inv;
                    int uk = static_cast<int>(std::floor(uf));
                    if (prof.full_360) {
                        uk %= w;
                        if (uk < 0) uk += w;
                    } else if (uf < 0.0 || uf >= w) {
                        continue;
                    }
                    const int vk = static_cast<int>(std::floor(vf));
                    const size_t kidx = static_cast<size_t>(vk) * w + uk;
                    if (kf->cnt_3x3[kidx] < min_vc)
                        continue;
                    const double r_min = kf->min_3x3[kidx];
                    const double r_max = kf->max_3x3[kidx];
                    const double r_d = static_cast<double>(static_cast<float>(r_raw));
                    const double margin = vox_half_diag + cfg_.k_sigma * std::sqrt(base_sq + r_d * r_d * ang_coeff_sq);

                    bool is_hit = (r_min <= r_d + margin && r_max >= r_d - margin);
                    if (is_hit && cfg_.enable_exact_pixel_hit) {
                        const float d0 = kf->depth[kidx];
                        bool matched = (d0 > 0.0f && std::abs(static_cast<double>(d0) - r_d) <= margin);
                        for (int dy = -1; dy <= 1 && !matched; ++dy) {
                            const int ny = vk + dy;
                            if (ny < 0 || ny >= h) continue;
                            const size_t row = static_cast<size_t>(ny) * w;
                            for (int dx = -1; dx <= 1; ++dx) {
                                if (dy == 0 && dx == 0) continue;
                                int nx = uk + dx;
                                if (prof.full_360) {
                                    if (nx < 0) nx += w;
                                    else if (nx >= w) nx -= w;
                                } else if (nx < 0 || nx >= w) {
                                    continue;
                                }
                                const float d = kf->depth[row + nx];
                                if (d > 0.0f && std::abs(static_cast<double>(d) - r_d) <= margin) {
                                    matched = true;
                                    break;
                                }
                            }
                        }
                        is_hit = matched;
                    }
                    const bool is_free = (r_min > r_d + margin);
                    if (is_free) {
                        ++fv;
                        llr += cfg_.sprt_l_free;
                    }
                    if (is_hit) {
                        ++hv;
                        if (oldest_hit_ns < 0)
                            oldest_hit_ns = kf->stamp_ns;
                        llr += cfg_.sprt_l_hit;
                    }
                    // SPRT 精确上下界早停：剩余关键帧即使全 FREE 或全 HIT 也无法改变种子与屏障判定时提前退出。
                    if (cfg_.enable_sprt && cfg_.barrier_mode == 0 &&
                        cfg_.sprt_l_free > 0.0 && cfg_.sprt_l_hit < 0.0) {
                        const double rem = static_cast<double>(n_hist - 1 - hi);
                        const double hi_llr = llr + rem * cfg_.sprt_l_free;
                        const double lo_llr = llr + rem * cfg_.sprt_l_hit;
                        const bool wf_settled = !cfg_.enable_shadow_candidates ||
                                                (fv >= 2 && lo_llr > 0.0) ||
                                                (hi_llr <= 0.0) ||
                                                (fv + (n_hist - 1 - hi) < 2);
                        if (wf_settled && lo_llr >= t_dyn && lo_llr > cfg_.sprt_t_static)
                            break;
                        if (wf_settled && hi_llr < t_dyn && (hi_llr <= cfg_.sprt_t_static || lo_llr > cfg_.sprt_t_static))
                            break;
                    }
                }
                if (cfg_.enable_sprt) {
                    if (llr >= t_dyn) {
                        seed_mask_[i] = 1;
                        any_raw_seed = true;
                    }
                } else {
                    const int tot = fv + hv;
                    if (fv >= need_free && tot > 0 && (static_cast<double>(fv) / static_cast<double>(tot)) >= 0.55) {
                        seed_mask_[i] = 1;
                        any_raw_seed = true;
                    }
                }
                if (cfg_.barrier_mode == 0) {
                    if (llr <= cfg_.sprt_t_static)
                        barrier_mask_[i] = 1;
                } else if (cfg_.barrier_mode == 1) {
                    if (hv >= 3 && fv == 0)
                        barrier_mask_[i] = 1;
                }
                if (cfg_.enable_shadow_candidates) {
                    if (fv >= 2 && llr > 0.0) {
                        weak_free_mask_[i] = 1;
                        any_weak_free = true;
                    }
                    if (barrier_mask_[i] && fv == 0 && oldest_hit_ns >= 0 &&
                        (stamp_ns - oldest_hit_ns) >= long_static_age_ns) {
                        long_static_mask_[i] = 1;
                    }
                }
            }

            if (any_raw_seed)
                apply_5x5_filter(seed_mask_.data(), n_pts, h, w, prof.full_360);

            bool any_seed = false;
            if (any_raw_seed) {
                for (size_t i = 0; i < n_pts; ++i) {
                    if (seed_mask_[i]) { any_seed = true; break; }
                }
            }
            if (cfg_.enable_cluster_voting && (any_seed || (cfg_.enable_shadow_candidates && any_weak_free))) {
                cluster_and_vote(n_pts, support_mask_opt, support_height_opt, support_min_obj_h_opt, out_dynamic_mask);
            } else {
                std::copy_n(seed_mask_.data(), n_pts, out_dynamic_mask);
            }
        }

        // 反向查 实->空。
        if (n_surfaces > 0 && out_backward != nullptr) {
            backward_surface_check(cur_kf, frame_id, stamp_ns, surfaces, n_surfaces, *out_backward);
        }

        push_keyframe(std::move(cur_kf));
    }

  private:
    void resize_grids() {
        const size_t hw = static_cast<size_t>(cfg_.profile.el_bins) * static_cast<size_t>(cfg_.profile.az_bins);
        dyn_grid_.assign(hw, 0);
        row_sum_.assign(hw, 0);
        acc_grid_.assign(hw, 0);
    }

    double effective_sprt_t_dyn() const noexcept {
        if (cfg_.min_free_votes > 0)
            return std::min(cfg_.sprt_t_dyn, static_cast<double>(cfg_.min_free_votes) * cfg_.sprt_l_free - 0.05);
        return cfg_.sprt_t_dyn;
    }

    double physical_margin(double r, double inc_cos = -1.0) const noexcept {
        const ProjectionProfile &prof = cfg_.profile;
        const double d_az = (prof.az_max_deg - prof.az_min_deg) / std::max(1, prof.az_bins) * kDegToRad;
        const double d_el = (prof.el_max_deg - prof.el_min_deg) / std::max(1, prof.el_bins) * kDegToRad;
        const double d_eff = std::min(std::max(d_az, d_el), 0.025);
        const double base_sq = cfg_.sigma_r_m * cfg_.sigma_r_m + cfg_.sigma_pose_m * cfg_.sigma_pose_m;
        double term_base = base_sq;
        if (inc_cos >= 0.0) {
            const double c = std::max(inc_cos, cfg_.min_incidence_cos);
            term_base = base_sq / (c * c);
        }
        const double p_str = r * std::tan(d_eff) * cfg_.grazing_tan;
        const double b_err = r * cfg_.sigma_beam_rad;
        return (0.5 * std::sqrt(3.0) * cfg_.voxel_downsample_m) +
               cfg_.k_sigma * std::sqrt(term_base + b_err * b_err + p_str * p_str);
    }

    static inline uint64_t hash_u64(uint64_t x) noexcept {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }

    // 单次 O(N) 26-邻域体素并查集切簇 + 簇级双向投票（同时输出完整动簇供 Track 消费）。
    void cluster_and_vote(size_t n_pts,
                          const uint8_t *support_mask,
                          const double *support_height,
                          const double *support_min_obj_h,
                          uint8_t *out_dynamic_mask) {
        const double cvox = cfg_.cluster_voxel_m > 0.0
                                ? cfg_.cluster_voxel_m
                                : std::max(0.20, 2.0 * cfg_.voxel_downsample_m);
        const double inv_cvox = 1.0 / cvox;
        const double default_min_h = std::max(2.0 * cfg_.sigma_r_m, 0.04);
        const float min_r = static_cast<float>(cfg_.min_range);

        cand_idx_.clear();
        cand_vox_id_.clear();
        if (cand_idx_.capacity() < n_pts / 2) {
            cand_idx_.reserve(n_pts / 2);
            cand_vox_id_.reserve(n_pts / 2);
        }

        // 先收集候选点，计算规模以确定 2 次幂开放寻址哈希表容量。
        for (size_t i = 0; i < n_pts; ++i) {
            bool is_tg = false;
            if (support_mask && support_mask[i]) {
                if (!support_height) {
                    is_tg = true;
                } else {
                    const double mh = support_min_obj_h ? support_min_obj_h[i] : default_min_h;
                    if (support_height[i] < mh)
                        is_tg = true;
                }
            }
            if (cfg_.enable_shadow_candidates)
                true_ground_mask_[i] = is_tg ? 1 : 0;
            if (!cur_ok_[i] || cur_r_[i] < min_r || barrier_mask_[i] || is_tg)
                continue;
            cand_idx_.push_back(static_cast<uint32_t>(i));
        }
        if (cand_idx_.empty())
            return;

        size_t cap = 64;
        const size_t target_cap = cand_idx_.size() * 2 + 16;
        while (cap < target_cap) cap <<= 1;
        const size_t mask = cap - 1;
        constexpr uint64_t kEmpty = std::numeric_limits<uint64_t>::max();
        ht_keys_.assign(cap, kEmpty);
        ht_vals_.assign(cap, -1);

        vox_x_.clear();
        vox_y_.clear();
        vox_z_.clear();
        cand_vox_id_.resize(cand_idx_.size());

        bool any_valid_key = false;
        for (size_t k = 0; k < cand_idx_.size(); ++k) {
            const uint32_t pi = cand_idx_[k];
            const int64_t vx = static_cast<int64_t>(std::floor(cur_wx_[pi] * inv_cvox));
            const int64_t vy = static_cast<int64_t>(std::floor(cur_wy_[pi] * inv_cvox));
            const int64_t vz = static_cast<int64_t>(std::floor(cur_wz_[pi] * inv_cvox));
            const int64_t sx = vx + kAxisOffset;
            const int64_t sy = vy + kAxisOffset;
            const int64_t sz = vz + kAxisOffset;
            if (sx < 0 || sx > kAxisMask || sy < 0 || sy > kAxisMask || sz < 0 || sz > kAxisMask) {
                cand_vox_id_[k] = -1;
                continue;
            }
            any_valid_key = true;
            const uint64_t key = (static_cast<uint64_t>(sx) << (2 * kAxisBits)) |
                                 (static_cast<uint64_t>(sy) << kAxisBits) |
                                 static_cast<uint64_t>(sz);
            size_t slot = static_cast<size_t>(hash_u64(key)) & mask;
            while (ht_keys_[slot] != kEmpty && ht_keys_[slot] != key)
                slot = (slot + 1) & mask;
            if (ht_keys_[slot] == kEmpty) {
                const int32_t vid = static_cast<int32_t>(vox_x_.size());
                ht_keys_[slot] = key;
                ht_vals_[slot] = vid;
                vox_x_.push_back(static_cast<int32_t>(vx));
                vox_y_.push_back(static_cast<int32_t>(vy));
                vox_z_.push_back(static_cast<int32_t>(vz));
                cand_vox_id_[k] = vid;
            } else {
                cand_vox_id_[k] = ht_vals_[slot];
            }
        }
        if (!any_valid_key) {
            std::copy_n(seed_mask_.data(), n_pts, out_dynamic_mask);
            return;
        }

        const size_t n_vox = vox_x_.size();
        uf_parent_.resize(n_vox);
        for (size_t i = 0; i < n_vox; ++i)
            uf_parent_[i] = static_cast<int32_t>(i);
        auto find_root = [this](int32_t x) -> int32_t {
            while (uf_parent_[x] != x) {
                uf_parent_[x] = uf_parent_[uf_parent_[x]];
                x = uf_parent_[x];
            }
            return x;
        };

        // 13 个半空间偏移完成 26-邻域体素并查集合并。
        static constexpr int8_t kHalf[13][3] = {
            {0, 0, 1}, {0, 1, -1}, {0, 1, 0}, {0, 1, 1},
            {1, -1, -1}, {1, -1, 0}, {1, -1, 1},
            {1, 0, -1}, {1, 0, 0}, {1, 0, 1},
            {1, 1, -1}, {1, 1, 0}, {1, 1, 1},
        };
        for (size_t vi = 0; vi < n_vox; ++vi) {
            const int64_t vx = vox_x_[vi];
            const int64_t vy = vox_y_[vi];
            const int64_t vz = vox_z_[vi];
            for (const auto &off : kHalf) {
                const int64_t nx = vx + off[0] + kAxisOffset;
                const int64_t ny = vy + off[1] + kAxisOffset;
                const int64_t nz = vz + off[2] + kAxisOffset;
                if (nx < 0 || nx > kAxisMask || ny < 0 || ny > kAxisMask || nz < 0 || nz > kAxisMask)
                    continue;
                const uint64_t nk = (static_cast<uint64_t>(nx) << (2 * kAxisBits)) |
                                    (static_cast<uint64_t>(ny) << kAxisBits) |
                                    static_cast<uint64_t>(nz);
                size_t slot = static_cast<size_t>(hash_u64(nk)) & mask;
                while (ht_keys_[slot] != kEmpty && ht_keys_[slot] != nk)
                    slot = (slot + 1) & mask;
                if (ht_keys_[slot] == nk) {
                    const int32_t ra = find_root(static_cast<int32_t>(vi));
                    const int32_t rb = find_root(ht_vals_[slot]);
                    if (ra != rb)
                        uf_parent_[rb] = ra;
                }
            }
        }

        // 将含至少 1 个种子或弱穿空点的连通分量映射到紧凑分量 ID，零哈希开销完成统计。
        root_to_comp_.assign(n_vox, -1);
        struct CompStat {
            int count = 0;
            int seed_count = 0;
            int weak_free_count = 0;
            uint32_t first_idx = std::numeric_limits<uint32_t>::max();
            double sum[3] = {0.0, 0.0, 0.0};
            double lo[3] = {1e30, 1e30, 1e30};
            double hi[3] = {-1e30, -1e30, -1e30};
            uint8_t decision = 0; // 0=洗回静态, 1=仅保种子, 2=整簇提升并输出
            int32_t cluster_slot = -1;
            int32_t shadow_slot = -1;
        };
        std::vector<CompStat> comps;
        comps.reserve(128);
        cand_comp_.assign(cand_idx_.size(), -1);

        for (size_t k = 0; k < cand_idx_.size(); ++k) {
            const int32_t vid = cand_vox_id_[k];
            if (vid < 0) continue;
            const uint32_t pi = cand_idx_[k];
            const bool trig = (seed_mask_[pi] != 0) || (cfg_.enable_shadow_candidates && weak_free_mask_[pi] != 0);
            if (!trig) continue;
            const int32_t rt = find_root(vid);
            if (root_to_comp_[rt] < 0) {
                root_to_comp_[rt] = static_cast<int32_t>(comps.size());
                comps.emplace_back();
            }
        }
        if (comps.empty())
            return;

        for (size_t k = 0; k < cand_idx_.size(); ++k) {
            const int32_t vid = cand_vox_id_[k];
            if (vid < 0) continue;
            const int32_t rt = find_root(vid);
            const int32_t cid = root_to_comp_[rt];
            if (cid < 0) continue;
            cand_comp_[k] = cid;
            CompStat &st = comps[cid];
            const uint32_t pi = cand_idx_[k];
            const double x = cur_wx_[pi], y = cur_wy_[pi], z = cur_wz_[pi];
            st.count += 1;
            st.seed_count += seed_mask_[pi] ? 1 : 0;
            if (cfg_.enable_shadow_candidates)
                st.weak_free_count += weak_free_mask_[pi] ? 1 : 0;
            if (pi < st.first_idx) st.first_idx = pi;
            st.sum[0] += x; st.sum[1] += y; st.sum[2] += z;
            if (x < st.lo[0]) st.lo[0] = x;
            if (y < st.lo[1]) st.lo[1] = y;
            if (z < st.lo[2]) st.lo[2] = z;
            if (x > st.hi[0]) st.hi[0] = x;
            if (y > st.hi[1]) st.hi[1] = y;
            if (z > st.hi[2]) st.hi[2] = z;
        }

        // 执行与 Python _cluster_and_vote 一致的 4 分支判定，并同步导出 2a 弱异常旁路候选簇。
        for (CompStat &st : comps) {
            if (st.count == 0) continue;
            const double ex = st.hi[0] - st.lo[0];
            const double ey = st.hi[1] - st.lo[1];
            const double ez = st.hi[2] - st.lo[2];
            const bool oversized = (std::max(ex, ey) > cfg_.cluster_max_xy_m || ez > cfg_.cluster_max_z_m);
            if (cfg_.enable_shadow_candidates && !oversized && st.count >= cfg_.cluster_min_points &&
                (st.seed_count >= cfg_.shadow_min_seeds || st.weak_free_count >= cfg_.shadow_min_weak_free)) {
                st.shadow_slot = static_cast<int32_t>(last_shadow_cands_.size());
                ShadowClusterCandidateC sc;
                const double inv_n = 1.0 / static_cast<double>(st.count);
                sc.center[0] = st.sum[0] * inv_n;
                sc.center[1] = st.sum[1] * inv_n;
                sc.center[2] = st.sum[2] * inv_n;
                sc.extent_xyz[0] = std::max(ex, 0.15);
                sc.extent_xyz[1] = std::max(ey, 0.15);
                sc.extent_xyz[2] = std::max(ez, 0.15);
                sc.seed_count = st.seed_count;
                sc.weak_free_count = st.weak_free_count;
                sc.point_count = st.count;
                sc.void_ratio = static_cast<double>(st.seed_count + st.weak_free_count) / static_cast<double>(st.count);
                sc.first_point_idx = st.first_idx;
                sc.point_indices.reserve(static_cast<size_t>(st.count));
                sc.icp_pts.reserve(static_cast<size_t>(std::min(st.count, 96)) * 3);
                last_shadow_cands_.push_back(std::move(sc));
            }
            if (st.seed_count == 0) continue;
            if (oversized) {
                st.decision = 1;
                continue;
            }
            const double ratio = static_cast<double>(st.seed_count) / static_cast<double>(st.count);
            if (st.count >= cfg_.cluster_min_points &&
                st.seed_count >= cfg_.cluster_min_seeds &&
                ratio >= cfg_.cluster_promote_ratio) {
                st.decision = 2;
                st.cluster_slot = static_cast<int32_t>(last_clusters_.size());
                DynamicClusterC cl;
                const double inv_n = 1.0 / static_cast<double>(st.count);
                cl.center[0] = st.sum[0] * inv_n;
                cl.center[1] = st.sum[1] * inv_n;
                cl.center[2] = st.sum[2] * inv_n;
                cl.extent_xyz[0] = std::max(ex, 0.15);
                cl.extent_xyz[1] = std::max(ey, 0.15);
                cl.extent_xyz[2] = std::max(ez, 0.15);
                cl.seed_count = st.seed_count;
                cl.point_count = st.count;
                cl.first_point_idx = st.first_idx;
                cl.icp_pts.reserve(static_cast<size_t>(std::min(st.count, 48)) * 3);
                last_clusters_.push_back(std::move(cl));
            } else if (st.seed_count < cfg_.cluster_min_seeds || ratio < cfg_.cluster_suppress_ratio) {
                st.decision = 0;
            } else {
                st.decision = 1;
            }
        }

        // 写回逐点动态掩码，并按均匀步长抽取每簇代表点供 Track 做 ICP。
        std::vector<int> seen_cnt(comps.size(), 0);
        std::vector<int> seen_sh(comps.size(), 0);
        for (size_t k = 0; k < cand_idx_.size(); ++k) {
            const int32_t cid = cand_comp_[k];
            if (cid < 0) continue;
            const uint32_t pi = cand_idx_[k];
            const CompStat &st = comps[cid];
            if (st.shadow_slot >= 0) {
                auto &sc = last_shadow_cands_[st.shadow_slot];
                sc.point_indices.push_back(pi);
                const int li = seen_sh[cid]++;
                bool take = (st.count <= 96);
                if (!take) {
                    const int cur_b = (li * 96) / st.count;
                    const int prev_b = (li == 0) ? -1 : ((li - 1) * 96) / st.count;
                    take = (cur_b != prev_b);
                }
                if (take && sc.icp_pts.size() < 96 * 3) {
                    sc.icp_pts.push_back(cur_wx_[pi]);
                    sc.icp_pts.push_back(cur_wy_[pi]);
                    sc.icp_pts.push_back(cur_wz_[pi]);
                }
            }
            if (st.decision == 2) {
                out_dynamic_mask[pi] = 1;
                const int local_i = seen_cnt[cid]++;
                auto &icp = last_clusters_[st.cluster_slot].icp_pts;
                bool take = (st.count <= 48);
                if (!take) {
                    const int cur_b = (local_i * 48) / st.count;
                    const int prev_b = (local_i == 0) ? -1 : ((local_i - 1) * 48) / st.count;
                    take = (cur_b != prev_b);
                }
                if (take && icp.size() < 48 * 3) {
                    icp.push_back(cur_wx_[pi]);
                    icp.push_back(cur_wy_[pi]);
                    icp.push_back(cur_wz_[pi]);
                }
            } else if (st.decision == 1 && seed_mask_[pi]) {
                out_dynamic_mask[pi] = 1;
            }
        }

        std::sort(last_clusters_.begin(), last_clusters_.end(),
                  [](const DynamicClusterC &a, const DynamicClusterC &b) {
                      if (a.point_count != b.point_count)
                          return a.point_count > b.point_count;
                      return a.first_point_idx < b.first_point_idx;
                  });
        if (!last_shadow_cands_.empty()) {
            std::sort(last_shadow_cands_.begin(), last_shadow_cands_.end(),
                      [](const ShadowClusterCandidateC &a, const ShadowClusterCandidateC &b) {
                          if (a.point_count != b.point_count)
                              return a.point_count > b.point_count;
                          return a.first_point_idx < b.first_point_idx;
                      });
        }
    }

  public:
    // 仅在已确认 MOVING 轨迹的局部预测球内提取安全续跟候选簇（低开销、排除地面与长期静态屏障）。
    void extract_continuation_candidates(const std::vector<MovingTrackPredC> &moving_preds,
                                         double assoc_max_dist_m,
                                         std::vector<ShadowClusterCandidateC> &out_cands) {
        if (moving_preds.empty() || !cfg_.enable_shadow_candidates || cur_ok_.empty())
            return;
        const size_t n_pts = cur_ok_.size();
        const float min_r = static_cast<float>(cfg_.min_range);
        std::vector<uint8_t> used(n_pts, 0);
        for (const auto &sc : last_shadow_cands_) {
            for (uint32_t pi : sc.point_indices)
                if (pi < n_pts) used[pi] = 1;
        }
        std::vector<uint32_t> loc_idx;
        loc_idx.reserve(1024);
        for (size_t i = 0; i < n_pts; ++i) {
            if (!cur_ok_[i] || cur_r_[i] < min_r || used[i] || true_ground_mask_[i] || long_static_mask_[i])
                continue;
            const double x = cur_wx_[i], y = cur_wy_[i], z = cur_wz_[i];
            bool near = false;
            for (const auto &mp : moving_preds) {
                const double en = std::sqrt(mp.extent_xyz[0] * mp.extent_xyz[0] + mp.extent_xyz[1] * mp.extent_xyz[1] + mp.extent_xyz[2] * mp.extent_xyz[2]);
                const double vn = std::sqrt(mp.velocity[0] * mp.velocity[0] + mp.velocity[1] * mp.velocity[1] + mp.velocity[2] * mp.velocity[2]);
                const double rad = std::max(assoc_max_dist_m, 0.5 * en + 0.8) + 0.35 * vn;
                const double dx = x - mp.pred_center[0], dy = y - mp.pred_center[1], dz = z - mp.pred_center[2];
                if (dx * dx + dy * dy + dz * dz <= rad * rad) {
                    near = true;
                    break;
                }
            }
            if (near)
                loc_idx.push_back(static_cast<uint32_t>(i));
        }
        if (static_cast<int>(loc_idx.size()) < cfg_.cluster_min_points)
            return;

        const double cvox = cfg_.cluster_voxel_m > 0.0 ? cfg_.cluster_voxel_m : std::max(0.20, 2.0 * cfg_.voxel_downsample_m);
        const double inv_cvox = 1.0 / cvox;
        std::unordered_map<uint64_t, int32_t> vmap;
        vmap.reserve(loc_idx.size() * 2);
        std::vector<int32_t> vx_v, vy_v, vz_v, p_vid(loc_idx.size(), -1);
        for (size_t k = 0; k < loc_idx.size(); ++k) {
            const uint32_t pi = loc_idx[k];
            const int64_t vx = static_cast<int64_t>(std::floor(cur_wx_[pi] * inv_cvox));
            const int64_t vy = static_cast<int64_t>(std::floor(cur_wy_[pi] * inv_cvox));
            const int64_t vz = static_cast<int64_t>(std::floor(cur_wz_[pi] * inv_cvox));
            const int64_t sx = vx + kAxisOffset, sy = vy + kAxisOffset, sz = vz + kAxisOffset;
            if (sx < 0 || sx > kAxisMask || sy < 0 || sy > kAxisMask || sz < 0 || sz > kAxisMask)
                continue;
            const uint64_t key = (static_cast<uint64_t>(sx) << (2 * kAxisBits)) | (static_cast<uint64_t>(sy) << kAxisBits) | static_cast<uint64_t>(sz);
            auto it = vmap.find(key);
            if (it == vmap.end()) {
                const int32_t id = static_cast<int32_t>(vx_v.size());
                vmap.emplace(key, id);
                vx_v.push_back(static_cast<int32_t>(vx));
                vy_v.push_back(static_cast<int32_t>(vy));
                vz_v.push_back(static_cast<int32_t>(vz));
                p_vid[k] = id;
            } else {
                p_vid[k] = it->second;
            }
        }
        const size_t nv = vx_v.size();
        if (nv == 0) return;
        std::vector<int32_t> parent(nv);
        for (size_t i = 0; i < nv; ++i) parent[i] = static_cast<int32_t>(i);
        auto find_r = [&](int32_t x) {
            while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
            return x;
        };
        static constexpr int kHalf[13][3] = {
            {0, 0, 1}, {0, 1, -1}, {0, 1, 0}, {0, 1, 1},
            {1, -1, -1}, {1, -1, 0}, {1, -1, 1},
            {1, 0, -1}, {1, 0, 0}, {1, 0, 1},
            {1, 1, -1}, {1, 1, 0}, {1, 1, 1},
        };
        for (size_t vi = 0; vi < nv; ++vi) {
            for (const auto &off : kHalf) {
                const int64_t nx = vx_v[vi] + off[0] + kAxisOffset;
                const int64_t ny = vy_v[vi] + off[1] + kAxisOffset;
                const int64_t nz = vz_v[vi] + off[2] + kAxisOffset;
                if (nx < 0 || nx > kAxisMask || ny < 0 || ny > kAxisMask || nz < 0 || nz > kAxisMask) continue;
                const uint64_t nk = (static_cast<uint64_t>(nx) << (2 * kAxisBits)) | (static_cast<uint64_t>(ny) << kAxisBits) | static_cast<uint64_t>(nz);
                auto it = vmap.find(nk);
                if (it != vmap.end()) {
                    const int32_t ra = find_r(static_cast<int32_t>(vi)), rb = find_r(it->second);
                    if (ra != rb) parent[rb] = ra;
                }
            }
        }
        std::unordered_map<int32_t, std::vector<uint32_t>> groups;
        for (size_t k = 0; k < loc_idx.size(); ++k) {
            if (p_vid[k] >= 0) groups[find_r(p_vid[k])].push_back(loc_idx[k]);
        }
        for (auto &kv : groups) {
            auto &pts_i = kv.second;
            const int cnt = static_cast<int>(pts_i.size());
            if (cnt < cfg_.cluster_min_points) continue;
            double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30}, sum[3] = {0.0, 0.0, 0.0};
            uint32_t first_i = std::numeric_limits<uint32_t>::max();
            for (uint32_t pi : pts_i) {
                const double x = cur_wx_[pi], y = cur_wy_[pi], z = cur_wz_[pi];
                sum[0] += x; sum[1] += y; sum[2] += z;
                lo[0] = std::min(lo[0], x); lo[1] = std::min(lo[1], y); lo[2] = std::min(lo[2], z);
                hi[0] = std::max(hi[0], x); hi[1] = std::max(hi[1], y); hi[2] = std::max(hi[2], z);
                if (pi < first_i) first_i = pi;
            }
            const double ex = hi[0] - lo[0], ey = hi[1] - lo[1], ez = hi[2] - lo[2];
            if (std::max(ex, ey) > 14.0 || ez > 4.5) continue;
            ShadowClusterCandidateC sc;
            sc.center[0] = sum[0] / cnt; sc.center[1] = sum[1] / cnt; sc.center[2] = sum[2] / cnt;
            sc.extent_xyz[0] = std::max(ex, 0.15); sc.extent_xyz[1] = std::max(ey, 0.15); sc.extent_xyz[2] = std::max(ez, 0.15);
            sc.point_count = cnt;
            sc.first_point_idx = first_i;
            sc.continuation_only = true;
            sc.point_indices = std::move(pts_i);
            sc.icp_pts.reserve(static_cast<size_t>(std::min(cnt, 96)) * 3);
            for (int li = 0; li < cnt; ++li) {
                bool take = (cnt <= 96);
                if (!take) {
                    const int cb = (li * 96) / cnt, pb = (li == 0) ? -1 : ((li - 1) * 96) / cnt;
                    take = (cb != pb);
                }
                if (take && sc.icp_pts.size() < 96 * 3) {
                    const uint32_t pi = sc.point_indices[li];
                    sc.icp_pts.push_back(cur_wx_[pi]);
                    sc.icp_pts.push_back(cur_wy_[pi]);
                    sc.icp_pts.push_back(cur_wz_[pi]);
                }
            }
            out_cands.push_back(std::move(sc));
        }
    }

  private:

    void compute_3x3_stats(Keyframe &kf) const {
        const int h = cfg_.profile.el_bins;
        const int w = cfg_.profile.az_bins;
        const bool wrap = cfg_.profile.full_360;
        const float inf = std::numeric_limits<float>::infinity();
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float rmin = inf;
                float rmax = -1.0f;
                uint8_t cnt = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    const int ny = y + dy;
                    if (ny < 0 || ny >= h)
                        continue;
                    const size_t row = static_cast<size_t>(ny) * w;
                    for (int dx = -1; dx <= 1; ++dx) {
                        int nx = x + dx;
                        if (wrap) {
                            if (nx < 0) nx += w;
                            else if (nx >= w) nx -= w;
                        } else if (nx < 0 || nx >= w) {
                            continue;
                        }
                        const float d = kf.depth[row + nx];
                        if (d > 0.0f && std::isfinite(d)) {
                            if (d < rmin) rmin = d;
                            if (d > rmax) rmax = d;
                            ++cnt;
                        }
                    }
                }
                const size_t out = static_cast<size_t>(y) * w + x;
                kf.min_3x3[out] = rmin;
                kf.max_3x3[out] = rmax;
                kf.cnt_3x3[out] = cnt;
            }
        }
    }

    void apply_5x5_filter(uint8_t *dyn_mask, size_t n_pts, int h, int w, bool wrap) {
        const int min_nb = cfg_.min_dynamic_neighbors_5x5;
        if (min_nb <= 1)
            return;
        std::fill(dyn_grid_.begin(), dyn_grid_.end(), int16_t{0});
        bool any = false;
        for (size_t i = 0; i < n_pts; ++i) {
            if (dyn_mask[i] && cur_ok_[i]) {
                dyn_grid_[static_cast<size_t>(cur_v_[i]) * w + cur_u_[i]] += 1;
                any = true;
            }
        }
        if (!any)
            return;
        std::fill(row_sum_.begin(), row_sum_.end(), int16_t{0});
        for (int y = 0; y < h; ++y) {
            for (int dy = -2; dy <= 2; ++dy) {
                const int ny = y + dy;
                if (ny < 0 || ny >= h) continue;
                const size_t dst = static_cast<size_t>(y) * w;
                const size_t src = static_cast<size_t>(ny) * w;
                for (int x = 0; x < w; ++x)
                    row_sum_[dst + x] += dyn_grid_[src + x];
            }
        }
        std::fill(acc_grid_.begin(), acc_grid_.end(), int16_t{0});
        for (int y = 0; y < h; ++y) {
            const size_t row = static_cast<size_t>(y) * w;
            for (int x = 0; x < w; ++x) {
                int16_t s = 0;
                for (int dx = -2; dx <= 2; ++dx) {
                    int nx = x + dx;
                    if (wrap) {
                        if (nx < 0) nx += w;
                        else if (nx >= w) nx -= w;
                    } else if (nx < 0 || nx >= w) {
                        continue;
                    }
                    s += row_sum_[row + nx];
                }
                acc_grid_[row + x] = s;
            }
        }
        for (size_t i = 0; i < n_pts; ++i) {
            if (dyn_mask[i]) {
                if (!cur_ok_[i] || acc_grid_[static_cast<size_t>(cur_v_[i]) * w + cur_u_[i]] < min_nb)
                    dyn_mask[i] = 0;
            }
        }
    }

    void backward_surface_check(const Keyframe &kf, int64_t frame_id, int64_t stamp_ns,
                                const SurfaceInput *surfaces, size_t n_surfaces,
                                BackwardResult &out) {
        out.evicted_ids.clear();
        out.disputed_ids.clear();
        out.split_ids.clear();
        const ProjectionProfile &prof = cfg_.profile;
        const int w = prof.az_bins;

        for (size_t i = 0; i < n_surfaces; ++i) {
            const SurfaceInput &s = surfaces[i];
            double lx, ly, lz;
            world_to_lidar(kf.R_w_l, kf.t_w_l, s.cx, s.cy, s.cz, lx, ly, lz);
            int v = 0, u = 0;
            float r_plane = 0.0f;
            if (!project_lidar_point(lx, ly, lz, prof, v, u, r_plane))
                continue;
            if (r_plane < static_cast<float>(cfg_.min_range))
                continue;
            const size_t kidx = static_cast<size_t>(v) * w + u;
            if (kf.cnt_3x3[kidx] < cfg_.min_valid_neighbors)
                continue;
            const double dx = s.cx - kf.t_w_l[0];
            const double dy = s.cy - kf.t_w_l[1];
            const double dz = s.cz - kf.t_w_l[2];
            const double norm_d = std::max(std::sqrt(dx * dx + dy * dy + dz * dz), 1e-6);
            const double inc_cos = std::abs(s.nx * (dx / norm_d) + s.ny * (dy / norm_d) + s.nz * (dz / norm_d));
            if (inc_cos < cfg_.min_incidence_cos)
                continue;
            const double r_min = kf.min_3x3[kidx];
            const double r_max = kf.max_3x3[kidx];
            const double margin = physical_margin(static_cast<double>(r_plane), inc_cos);

            const bool is_hit = (r_min <= r_plane + margin) && (r_max >= r_plane - margin);
            const bool is_free = (r_min > r_plane + margin);
            const bool is_occ = (r_max < r_plane - margin) && (!is_hit);
            if (!is_hit && !is_free && !is_occ)
                continue;

            auto &st = states_[s.surface_id];
            if (st.last_eval_frame_id == -1) {
                st.hit_frames = std::max(0, s.hit_count);
                st.last_hit_ns = s.last_hit_ns;
                st.lifecycle = LifecycleState::Active;
            }
            if (st.last_eval_frame_id == frame_id)
                continue;
            st.last_eval_frame_id = frame_id;

            if (is_hit) {
                st.hit_frames += 1;
                st.last_hit_ns = std::max(st.last_hit_ns, stamp_ns);
                st.free_streak = 0;
                const double scale = r_min / norm_d;
                st.hit_sum[0] += kf.t_w_l[0] + dx * scale;
                st.hit_sum[1] += kf.t_w_l[1] + dy * scale;
                st.hit_sum[2] += kf.t_w_l[2] + dz * scale;
                st.hit_centroid_frames += 1;
                if (st.hit_frames >= cfg_.verify_hit_frames)
                    st.lifecycle = LifecycleState::Verified;
                else if (st.lifecycle == LifecycleState::Candidate)
                    st.lifecycle = LifecycleState::Active;
            } else if (is_occ) {
                st.occluded_frames += 1;
            } else if (is_free) {
                // 即使 frozen=true 也持续累计穿空证据。
                st.free_frames += 1;
                st.free_streak += 1;
                if (st.first_free_ns == 0)
                    st.first_free_ns = stamp_ns;
                st.last_free_ns = std::max(st.last_free_ns, stamp_ns);
                const double scale = r_plane / norm_d;
                st.free_sum[0] += kf.t_w_l[0] + dx * scale;
                st.free_sum[1] += kf.t_w_l[1] + dy * scale;
                st.free_sum[2] += kf.t_w_l[2] + dz * scale;
                st.free_centroid_frames += 1;
                const int64_t span = st.last_free_ns - st.first_free_ns;

                if (st.free_streak >= cfg_.dispute_free_streak && st.last_free_ns > st.last_hit_ns) {
                    st.lifecycle = LifecycleState::Disputed;
                    out.disputed_ids.push_back(s.surface_id);
                }
                if (st.hit_centroid_frames >= cfg_.mixed_min_hit_frames &&
                    st.free_centroid_frames >= cfg_.mixed_min_free_frames &&
                    span >= cfg_.retire_min_span_ns) {
                    const double hcx = st.hit_sum[0] / st.hit_centroid_frames;
                    const double hcy = st.hit_sum[1] / st.hit_centroid_frames;
                    const double hcz = st.hit_sum[2] / st.hit_centroid_frames;
                    const double fcx = st.free_sum[0] / st.free_centroid_frames;
                    const double fcy = st.free_sum[1] / st.free_centroid_frames;
                    const double fcz = st.free_sum[2] / st.free_centroid_frames;
                    const double sep = std::sqrt((hcx - fcx) * (hcx - fcx) +
                                                 (hcy - fcy) * (hcy - fcy) +
                                                 (hcz - fcz) * (hcz - fcz));
                    if (sep >= cfg_.mixed_split_min_sep_m) {
                        st.free_sum[0] = st.free_sum[1] = st.free_sum[2] = 0.0;
                        st.free_centroid_frames = 0;
                        st.free_streak = 0;
                        st.first_free_ns = 0;
                        st.lifecycle = LifecycleState::Verified;
                        out.split_ids.push_back(s.surface_id);
                        continue;
                    }
                }
                if (st.free_streak >= cfg_.retire_free_streak &&
                    span >= cfg_.retire_min_span_ns &&
                    st.last_free_ns > st.last_hit_ns) {
                    st.lifecycle = LifecycleState::Evicted;
                    out.evicted_ids.push_back(s.surface_id);
                }
            }
        }
    }

    void evict_multiscale(const int64_t now_ts, const double now_pos[3]) {
        const int cap = std::max(1, cfg_.max_keyframes);
        const double max_r2 = cfg_.profile.max_range * cfg_.profile.max_range;
        const int64_t far_ns = static_cast<int64_t>(cfg_.ms_far_s * 1e9);
        const int64_t rec_ns = static_cast<int64_t>(cfg_.ms_recent_s * 1e9);
        const int64_t mid_ns = static_cast<int64_t>(cfg_.ms_mid_s * 1e9);

        // 先剔除超距或超最老时限的历史帧（保护刚压入的最新帧 keyframes_.back()）。
        if (keyframes_.size() > 1) {
            std::deque<Keyframe> kept;
            for (size_t i = 0; i + 1 < keyframes_.size(); ++i) {
                const auto &k = keyframes_[i];
                const double dx = k.t_w_l[0] - now_pos[0];
                const double dy = k.t_w_l[1] - now_pos[1];
                const double dz = k.t_w_l[2] - now_pos[2];
                if ((now_ts - k.stamp_ns) <= far_ns && (dx * dx + dy * dy + dz * dz) <= max_r2) {
                    kept.push_back(std::move(keyframes_[i]));
                } else {
                    recycled_kf_ = std::move(keyframes_[i]);
                }
            }
            kept.push_back(std::move(keyframes_.back()));
            keyframes_ = std::move(kept);
        }
        std::sort(keyframes_.begin(), keyframes_.end(),
                  [](const Keyframe &a, const Keyframe &b) { return a.stamp_ns < b.stamp_ns; });
        if (static_cast<int>(keyframes_.size()) <= cap)
            return;

        const int n_rec = std::max(2, cap * 3 / 10);
        const int n_mid = std::max(2, cap * 4 / 10);
        const int n_far = std::max(1, cap - n_rec - n_mid);

        auto pick_victim = [&](const std::vector<size_t> &idxs, bool allow_oldest) -> size_t {
            if (allow_oldest || idxs.size() == 1)
                return idxs[0];
            size_t best = idxs[1];
            int64_t best_gap = (best + 1 < keyframes_.size())
                                   ? (keyframes_[best + 1].stamp_ns - keyframes_[best].stamp_ns)
                                   : 0;
            for (size_t m = 2; m < idxs.size(); ++m) {
                const size_t j = idxs[m];
                const int64_t gap = (j + 1 < keyframes_.size())
                                        ? (keyframes_[j + 1].stamp_ns - keyframes_[j].stamp_ns)
                                        : 0;
                if (gap < best_gap) {
                    best_gap = gap;
                    best = j;
                }
            }
            return best;
        };

        while (static_cast<int>(keyframes_.size()) > cap) {
            std::vector<size_t> recent_idx, mid_idx, far_idx;
            for (size_t i = 0; i + 1 < keyframes_.size(); ++i) {
                const int64_t age = now_ts - keyframes_[i].stamp_ns;
                if (age <= rec_ns) recent_idx.push_back(i);
                else if (age <= mid_ns) mid_idx.push_back(i);
                else far_idx.push_back(i);
            }
            size_t victim = 0;
            if (static_cast<int>(recent_idx.size()) + 1 > n_rec && !recent_idx.empty()) {
                victim = pick_victim(recent_idx, static_cast<int>(mid_idx.size()) >= n_mid);
            } else if (static_cast<int>(mid_idx.size()) > n_mid && !mid_idx.empty()) {
                victim = pick_victim(mid_idx, static_cast<int>(far_idx.size()) >= n_far);
            } else if (static_cast<int>(far_idx.size()) > n_far && !far_idx.empty()) {
                victim = far_idx[0];
            } else if (!recent_idx.empty()) {
                victim = pick_victim(recent_idx, false);
            } else if (!mid_idx.empty()) {
                victim = pick_victim(mid_idx, false);
            } else if (!far_idx.empty()) {
                victim = far_idx[0];
            }
            recycled_kf_ = std::move(keyframes_[victim]);
            keyframes_.erase(keyframes_.begin() + static_cast<std::ptrdiff_t>(victim));
        }
    }

    void push_keyframe(Keyframe &&kf) {
        bool promote = keyframes_.empty();
        if (!promote) {
            const Keyframe &last = keyframes_.back();
            const int64_t dt_ns = kf.stamp_ns - last.stamp_ns;
            const double dx = kf.t_w_l[0] - last.t_w_l[0];
            const double dy = kf.t_w_l[1] - last.t_w_l[1];
            const double dz = kf.t_w_l[2] - last.t_w_l[2];
            const double trans = std::sqrt(dx * dx + dy * dy + dz * dz);
            double tr = 0.0;
            for (int i = 0; i < 9; ++i)
                tr += last.R_w_l[i] * kf.R_w_l[i];
            const double cos_r = std::max(-1.0, std::min(1.0, (tr - 1.0) * 0.5));
            const double rot_deg = std::acos(cos_r) * kRadToDeg;
            promote = (dt_ns >= cfg_.kf_min_dt_ns || trans >= cfg_.kf_min_trans_m || rot_deg >= cfg_.kf_min_rot_deg);
        }
        if (promote) {
            near_kf_ = kf;
            has_near_ = true;
            const int64_t now_ts = kf.stamp_ns;
            const double now_pos[3] = {kf.t_w_l[0], kf.t_w_l[1], kf.t_w_l[2]};
            if (cfg_.kf_retention_policy == 1) {
                keyframes_.push_back(std::move(kf));
                evict_multiscale(now_ts, now_pos);
            } else {
                if (static_cast<int>(keyframes_.size()) >= cfg_.max_keyframes) {
                    recycled_kf_ = std::move(keyframes_.front());
                    keyframes_.pop_front();
                }
                keyframes_.push_back(std::move(kf));
            }
        } else {
            if (has_near_)
                recycled_kf_ = std::move(near_kf_);
            near_kf_ = std::move(kf);
            has_near_ = true;
        }
    }

    Config cfg_;
    bool profile_calibrated_ = true;
    std::deque<Keyframe> keyframes_;
    Keyframe near_kf_;
    Keyframe recycled_kf_;
    bool has_near_ = false;
    std::unordered_map<int64_t, SurfaceTemporalState> states_;
    std::vector<DynamicClusterC> last_clusters_;
    std::vector<ShadowClusterCandidateC> last_shadow_cands_;
    std::vector<int> cur_v_;
    std::vector<int> cur_u_;
    std::vector<float> cur_r_;
    std::vector<uint8_t> cur_ok_;
    std::vector<double> cur_wx_;
    std::vector<double> cur_wy_;
    std::vector<double> cur_wz_;
    std::vector<uint8_t> seed_mask_;
    std::vector<uint8_t> barrier_mask_;
    std::vector<uint8_t> weak_free_mask_;
    std::vector<uint8_t> long_static_mask_;
    std::vector<uint8_t> true_ground_mask_;
    std::vector<int16_t> dyn_grid_;
    std::vector<int16_t> row_sum_;
    std::vector<int16_t> acc_grid_;
    // 体素并查集切簇复用缓冲（避免逐帧小对象堆分配）。
    std::vector<uint32_t> cand_idx_;
    std::vector<int32_t> cand_vox_id_;
    std::vector<int32_t> cand_comp_;
    std::vector<uint64_t> ht_keys_;
    std::vector<int32_t> ht_vals_;
    std::vector<int32_t> vox_x_;
    std::vector<int32_t> vox_y_;
    std::vector<int32_t> vox_z_;
    std::vector<int32_t> uf_parent_;
    std::vector<int32_t> root_to_comp_;
};

} // namespace midterm_occ
