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

struct Config {
    ProjectionProfile profile;
    int max_keyframes = 10;
    int64_t kf_min_dt_ns = 250000000LL;
    double kf_min_trans_m = 0.30;
    double kf_min_rot_deg = 5.0;
    int64_t near_kf_min_dt_ns = 180000000LL;
    double min_range = 0.5;
    double margin_base_m = 0.25;
    double margin_range_coeff = 0.015;
    double sigma_r_m = 0.02;
    double sigma_pose_m = 0.015;
    double k_sigma = 2.0;
    double min_incidence_cos = 0.25;
    int min_valid_neighbors = 2;
    int min_free_votes = -1;
    int max_hit_votes = 10;
    double min_free_vote_ratio = 0.55;
    int min_dynamic_neighbors_5x5 = 4;
    double neighbor_depth_spread_ratio = 0.0;
    int verify_hit_frames = 3;
    int dispute_free_streak = 2;
    int retire_free_streak = 4;
    int64_t retire_min_span_ns = 300000000LL;
    int mixed_min_hit_frames = 3;
    int mixed_min_free_frames = 3;
    double mixed_split_min_sep_m = 0.12;
    double support_max_tilt_deg = 35.0;
    double support_plane_tol_m = 0.12;
    // 真实单像素命中校验（消除近处路面与远处背景组成的跨区间假 HIT）。
    bool enable_exact_pixel_hit = true;
    // 时间单调性“早空晚实”降权（仅对全部 HIT 均在近期窗内且翻转<=1 次的点生效）。
    bool enable_temporal_monotonicity = true;
    int max_monotonic_flips = 1;
    int64_t recent_hit_window_ns = 500000000LL;
    double recent_hit_weight = 0.25;
    // 仅向下有界支撑面回收（吸收位于动态种子正下方、高于拟合地面>=4cm 的轮胎/脚底点）。
    bool enable_downward_support_recovery = true;
    int support_recovery_max_hops = 3;
    double support_recovery_max_3d_dist_m = 0.35;
    double support_recovery_depth_base_m = 0.25;
    double support_recovery_depth_range_coeff = 0.01;
    double support_recovery_max_seed_dist_m = 0.80;
    double support_recovery_min_height_m = 0.04;
    double support_recovery_max_xy_m = 0.50;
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

// 将 3x3 旋转与平移作用在局部点上，或逆变换世界点至雷达系。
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

// 轻量水平格网局部静态支撑面估计（兼容斜坡/楼梯，不写死 z==0）。
inline void estimate_support_mask(const double *pts_w, size_t n_pts,
                                  double cell_size, double max_tilt_deg, double plane_tol_m,
                                  uint8_t *out_mask, double *out_height_opt = nullptr) {
    std::fill_n(out_mask, n_pts, uint8_t{0});
    if (out_height_opt)
        std::fill_n(out_height_opt, n_pts, 0.0);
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

    // 3x3 对称线性方程组求解（用于低点稳健拟合 z = a*x + b*y + c）。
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
    std::vector<size_t> z_order;
    for (const auto &kv : cells) {
        const auto &idxs = kv.second.idx;
        if (idxs.size() < 3)
            continue;
        fit_pts.clear();
        // 提取 3x3 子格内的局部最低点（与 dynamic_occupancy.py 严格对齐）。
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
            // 采样稀疏时退回格内最低 ceil(0.4*N) 个候选点（至少 3 点）。
            z_order.assign(idxs.begin(), idxs.end());
            const size_t keep = std::max<size_t>(3, std::min(idxs.size(), static_cast<size_t>(std::ceil(idxs.size() * 0.4))));
            std::partial_sort(z_order.begin(), z_order.begin() + keep, z_order.end(),
                              [pts_w](size_t l, size_t r) { return pts_w[3 * l + 2] < pts_w[3 * r + 2]; });
            fit_pts.assign(z_order.begin(), z_order.begin() + keep);
        }

        // 计算单元格水平质心以消除大坐标处的病态条件数。
        double x0 = 0.0, y0 = 0.0;
        for (size_t i : idxs) {
            x0 += pts_w[3 * i];
            y0 += pts_w[3 * i + 1];
        }
        x0 /= static_cast<double>(idxs.size());
        y0 /= static_cast<double>(idxs.size());

        inliers.assign(fit_pts.size(), uint8_t{1});
        new_inliers.assign(fit_pts.size(), uint8_t{0});
        bool has_plane = false;
        double a = 0.0, b = 0.0, c = 0.0;
        const double ref_tol = std::max(plane_tol_m * 1.5, 0.12);
        // 仅在 fit_pts 上执行 3 轮内点精修，防止车辆/行人上部点抬高拟合平面。
        for (int it = 0; it < 3; ++it) {
            double A[3][3] = {{0}}, rhs[3] = {0}, sol[3] = {0};
            size_t cur_cnt = 0;
            std::vector<double> cur_z;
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
        const double inv_n = 1.0 / std::sqrt(a * a + b * b + 1.0);
        int in_cnt = 0;
        for (size_t i : idxs) {
            const double dist = std::abs((pts_w[3 * i] - x0) * a + (pts_w[3 * i + 1] - y0) * b + c - pts_w[3 * i + 2]) * inv_n;
            if (dist <= plane_tol_m)
                ++in_cnt;
        }
        if (in_cnt >= 3) {
            for (size_t i : idxs) {
                const double signed_h =
                    (pts_w[3 * i + 2] - ((pts_w[3 * i] - x0) * a + (pts_w[3 * i + 1] - y0) * b + c)) * inv_n;
                if (std::abs(signed_h) <= plane_tol_m) {
                    out_mask[i] = 1;
                    if (out_height_opt)
                        out_height_opt[i] = signed_h;
                }
            }
        }
    }
}

class SphericalOccupancyCore {
  public:
    explicit SphericalOccupancyCore(const Config &cfg) : cfg_(cfg) {
        const int h = cfg_.profile.el_bins;
        const int w = cfg_.profile.az_bins;
        const size_t hw = static_cast<size_t>(h) * static_cast<size_t>(w);
        cur_v_.reserve(140000);
        cur_u_.reserve(140000);
        cur_r_.reserve(140000);
        cur_ok_.reserve(140000);
        cur_wx_.reserve(140000);
        cur_wy_.reserve(140000);
        cur_wz_.reserve(140000);
        cur_rep_idx_.assign(hw, -1);
        seed_rep_.assign(hw, -1);
        seed_r_.assign(hw, std::numeric_limits<float>::infinity());
        grown_.assign(hw, 0);
        seed_px_.assign(hw, 0.0);
        seed_py_.assign(hw, 0.0);
        seed_pz_.assign(hw, 0.0);
        dyn_grid_.assign(hw, 0);
        row_sum_.assign(hw, 0);
        acc_grid_.assign(hw, 0);
    }

    const Config &config() const noexcept { return cfg_; }
    size_t keyframe_count() const noexcept { return keyframes_.size(); }

    void reset() {
        keyframes_.clear();
        has_near_ = false;
        states_.clear();
    }

    // 处理单帧：输入雷达系点云与传感器位姿，输出逐点动态掩码 (0/1) 及活跃面元演进结果。
    void process_frame(int64_t frame_id, int64_t stamp_ns,
                       const double R_w_l[9], const double t_w_l[3],
                       const float *pts_lidar, size_t n_pts,
                       const uint8_t *support_mask_opt,
                       const SurfaceInput *surfaces, size_t n_surfaces,
                       uint8_t *out_dynamic_mask,
                       BackwardResult *out_backward = nullptr,
                       const double *support_height_opt = nullptr) {
        std::fill_n(out_dynamic_mask, n_pts, uint8_t{0});
        const ProjectionProfile &prof = cfg_.profile;
        const int h = prof.el_bins;
        const int w = prof.az_bins;
        const size_t hw = static_cast<size_t>(h) * static_cast<size_t>(w);

        Keyframe cur_kf;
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
        cur_rep_idx_.assign(hw, -1);

        std::vector<float> &dmap = cur_kf.depth;
        const float inf = std::numeric_limits<float>::infinity();
        std::fill(dmap.begin(), dmap.end(), inf);

        for (size_t i = 0; i < n_pts; ++i) {
            const float fx = pts_lidar[3 * i];
            const float fy = pts_lidar[3 * i + 1];
            const float fz = pts_lidar[3 * i + 2];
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
                if (r < dmap[idx]) {
                    dmap[idx] = r;
                    cur_rep_idx_[idx] = static_cast<int32_t>(i);
                }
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

        // 前向查 空->实。
        if (hist.size() >= 2 && n_pts > 0) {
            const double base_sig = std::hypot(cfg_.sigma_r_m, cfg_.sigma_pose_m);
            const double margin_c = cfg_.margin_base_m + cfg_.k_sigma * base_sig;
            const int min_vc = cfg_.min_valid_neighbors;
            const double spread = cfg_.neighbor_depth_spread_ratio;
            const int need_free = std::min(
                cfg_.min_free_votes > 0 ? cfg_.min_free_votes : prof.min_free_votes,
                static_cast<int>(hist.size()));

            for (size_t i = 0; i < n_pts; ++i) {
                if (!cur_ok_[i] || cur_r_[i] < static_cast<float>(cfg_.min_range))
                    continue;
                if (support_mask_opt && support_mask_opt[i])
                    continue;
                const double wx = cur_wx_[i];
                const double wy = cur_wy_[i];
                const double wz = cur_wz_[i];
                int fv = 0, hv = 0, early_fv = 0, recent_hv = 0, flips = 0;
                bool seen_hit = false;
                uint8_t last_state = 0;
                for (const Keyframe *kf : hist) {
                    double kx, ky, kz;
                    world_to_lidar(kf->R_w_l, kf->t_w_l, wx, wy, wz, kx, ky, kz);
                    int vk = 0, uk = 0;
                    float rk = 0.0f;
                    if (!project_lidar_point(kx, ky, kz, prof, vk, uk, rk))
                        continue;
                    const size_t kidx = static_cast<size_t>(vk) * w + uk;
                    if (kf->cnt_3x3[kidx] < min_vc)
                        continue;
                    const double r_min = kf->min_3x3[kidx];
                    const double r_max = kf->max_3x3[kidx];
                    const double margin = margin_c + cfg_.margin_range_coeff * rk;
                    bool is_hit = (r_min <= rk + margin && r_max >= rk - margin);
                    if (is_hit && cfg_.enable_exact_pixel_hit) {
                        const float d0 = kf->depth[kidx];
                        bool matched = (d0 > 0.0f && std::abs(static_cast<double>(d0) - static_cast<double>(rk)) <= margin);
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
                                if (d > 0.0f && std::abs(static_cast<double>(d) - static_cast<double>(rk)) <= margin) {
                                    matched = true;
                                    break;
                                }
                            }
                        }
                        is_hit = matched;
                    }
                    bool is_free = (r_min > rk + margin);
                    if (is_free && spread > 0.0 && (r_max - r_min) > std::max(0.6, spread * r_min))
                        is_free = false;
                    if (is_free) {
                        ++fv;
                        if (cfg_.enable_temporal_monotonicity) {
                            if (!seen_hit) ++early_fv;
                            if (last_state == 2) ++flips;
                            last_state = 1;
                        }
                    }
                    if (is_hit) {
                        ++hv;
                        if (cfg_.enable_temporal_monotonicity) {
                            if ((stamp_ns - kf->stamp_ns) <= cfg_.recent_hit_window_ns)
                                ++recent_hv;
                            seen_hit = true;
                            if (last_state == 1) ++flips;
                            last_state = 2;
                        }
                    }
                }
                double eff_hv = static_cast<double>(hv);
                if (cfg_.enable_temporal_monotonicity && flips <= cfg_.max_monotonic_flips &&
                    early_fv >= need_free && hv == recent_hv) {
                    eff_hv = cfg_.recent_hit_weight * static_cast<double>(recent_hv);
                }
                const double tot = static_cast<double>(fv) + eff_hv;
                if (fv >= need_free && hv <= cfg_.max_hit_votes && tot > 0.0 &&
                    (static_cast<double>(fv) / tot) >= cfg_.min_free_vote_ratio) {
                    out_dynamic_mask[i] = 1;
                }
            }
            apply_5x5_filter(out_dynamic_mask, n_pts, h, w, prof.full_360);
            if (cfg_.enable_downward_support_recovery && support_mask_opt && support_height_opt) {
                recover_support_below_seeds(cur_kf, n_pts, support_mask_opt, support_height_opt, out_dynamic_mask);
            }
        }

        // 反向查 实->空。
        if (n_surfaces > 0 && out_backward != nullptr) {
            backward_surface_check(cur_kf, frame_id, stamp_ns, surfaces, n_surfaces, *out_backward);
        }

        push_keyframe(std::move(cur_kf));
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

    void recover_support_below_seeds(const Keyframe &kf, size_t n_pts,
                                     const uint8_t *support_mask,
                                     const double *support_height,
                                     uint8_t *dyn_mask) {
        const ProjectionProfile &prof = cfg_.profile;
        const int h = prof.el_bins;
        const int w = prof.az_bins;
        const size_t hw = static_cast<size_t>(h) * static_cast<size_t>(w);
        const double max_3d_sq = cfg_.support_recovery_max_3d_dist_m * cfg_.support_recovery_max_3d_dist_m;
        const double max_seed_sq = cfg_.support_recovery_max_seed_dist_m * cfg_.support_recovery_max_seed_dist_m;
        const double min_h = cfg_.support_recovery_min_height_m;
        const double max_xy_sq = cfg_.support_recovery_max_xy_m * cfg_.support_recovery_max_xy_m;

        seed_rep_.assign(hw, -1);
        seed_r_.assign(hw, std::numeric_limits<float>::infinity());
        bool any_seed = false;
        for (size_t i = 0; i < n_pts; ++i) {
            if (!dyn_mask[i] || !cur_ok_[i]) continue;
            const size_t pidx = static_cast<size_t>(cur_v_[i]) * w + cur_u_[i];
            if (cur_r_[i] < seed_r_[pidx]) {
                seed_r_[pidx] = cur_r_[i];
                seed_rep_[pidx] = static_cast<int32_t>(i);
                any_seed = true;
            }
        }
        if (!any_seed)
            return;

        grown_.assign(hw, 0);
        struct GrowNode { int v; int u; int hop; double sx; double sy; double sz; };
        std::vector<GrowNode> q;
        q.reserve(1024);
        // 严格按行主序入队保证 Python 与 C++17 逐像素一致。
        for (int v0 = 0; v0 < h; ++v0) {
            const size_t row = static_cast<size_t>(v0) * w;
            for (int u0 = 0; u0 < w; ++u0) {
                const int32_t si = seed_rep_[row + u0];
                if (si < 0) continue;
                grown_[row + u0] = 1;
                const double sx = cur_wx_[si];
                const double sy = cur_wy_[si];
                const double sz = cur_wz_[si];
                seed_px_[row + u0] = sx;
                seed_py_[row + u0] = sy;
                seed_pz_[row + u0] = sz;
                q.push_back({v0, u0, 0, sx, sy, sz});
            }
        }

        for (size_t head = 0; head < q.size(); ++head) {
            const GrowNode nd = q[head];
            if (nd.hop >= cfg_.support_recovery_max_hops)
                continue;
            const size_t pidx = static_cast<size_t>(nd.v) * w + nd.u;
            const double rp = kf.depth[pidx];
            const int32_t pi = cur_rep_idx_[pidx];
            if (rp <= 0.0 || pi < 0)
                continue;
            const double px = cur_wx_[pi], py = cur_wy_[pi], pz = cur_wz_[pi];
            const double d_tol = cfg_.support_recovery_depth_base_m + cfg_.support_recovery_depth_range_coeff * rp;
            // 严格仅向同排或更低仰角（vn <= vp）的支撑面像素扩展，绝不碰触非支撑点。
            for (int dy = -1; dy <= 0; ++dy) {
                const int vn = nd.v + dy;
                if (vn < 0 || vn >= h) continue;
                const size_t nrow = static_cast<size_t>(vn) * w;
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dy == 0 && dx == 0) continue;
                    int un = nd.u + dx;
                    if (prof.full_360) {
                        if (un < 0) un += w;
                        else if (un >= w) un -= w;
                    } else if (un < 0 || un >= w) {
                        continue;
                    }
                    const size_t nidx = nrow + un;
                    if (grown_[nidx]) continue;
                    const double rq = kf.depth[nidx];
                    const int32_t qi = cur_rep_idx_[nidx];
                    if (rq <= 0.0 || qi < 0 || std::abs(rq - rp) > d_tol) continue;
                    if (!support_mask[qi] || support_height[qi] < min_h) continue;
                    const double qx = cur_wx_[qi], qy = cur_wy_[qi], qz = cur_wz_[qi];
                    if (qz >= nd.sz) continue;
                    const double xy_sq = (qx - nd.sx) * (qx - nd.sx) + (qy - nd.sy) * (qy - nd.sy);
                    if (xy_sq > max_xy_sq) continue;
                    const double d3_sq = (qx - px) * (qx - px) + (qy - py) * (qy - py) + (qz - pz) * (qz - pz);
                    if (d3_sq > max_3d_sq) continue;
                    const double s_sq = xy_sq + (qz - nd.sz) * (qz - nd.sz);
                    if (s_sq > max_seed_sq) continue;
                    grown_[nidx] = 1;
                    seed_px_[nidx] = nd.sx;
                    seed_py_[nidx] = nd.sy;
                    seed_pz_[nidx] = nd.sz;
                    q.push_back({vn, un, nd.hop + 1, nd.sx, nd.sy, nd.sz});
                }
            }
        }

        for (size_t i = 0; i < n_pts; ++i) {
            if (!cur_ok_[i] || dyn_mask[i] || !support_mask[i]) continue;
            const size_t idx = static_cast<size_t>(cur_v_[i]) * w + cur_u_[i];
            if (!grown_[idx]) continue;
            const double rd = kf.depth[idx];
            const double rj = cur_r_[i];
            if (std::abs(rj - rd) > (cfg_.support_recovery_depth_base_m + cfg_.support_recovery_depth_range_coeff * rd))
                continue;
            if (support_height[i] < min_h) continue;
            const double px = cur_wx_[i], py = cur_wy_[i], pz = cur_wz_[i];
            const double sx = seed_px_[idx], sy = seed_py_[idx], sz = seed_pz_[idx];
            if (pz >= sz) continue;
            const double xy_sq = (px - sx) * (px - sx) + (py - sy) * (py - sy);
            if (xy_sq > max_xy_sq) continue;
            if (xy_sq + (pz - sz) * (pz - sz) > max_seed_sq) continue;
            dyn_mask[i] = 1;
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
        const double base_sigma = std::hypot(cfg_.sigma_r_m, cfg_.sigma_pose_m);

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
            const double sigma_e = base_sigma / std::max(inc_cos, cfg_.min_incidence_cos);
            const double margin = cfg_.margin_base_m + cfg_.margin_range_coeff * r_plane + cfg_.k_sigma * sigma_e;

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

    void push_keyframe(Keyframe &&kf) {
        near_kf_ = kf;
        has_near_ = true;
        if (keyframes_.empty()) {
            keyframes_.push_back(std::move(kf));
            return;
        }
        const Keyframe &last = keyframes_.back();
        const int64_t dt_ns = kf.stamp_ns - last.stamp_ns;
        const double dx = kf.t_w_l[0] - last.t_w_l[0];
        const double dy = kf.t_w_l[1] - last.t_w_l[1];
        const double dz = kf.t_w_l[2] - last.t_w_l[2];
        const double trans = std::sqrt(dx * dx + dy * dy + dz * dz);
        // trace(R_last^T * R_cur) = sum_ij R_last[i,j] * R_cur[i,j]。
        double tr = 0.0;
        for (int i = 0; i < 9; ++i)
            tr += last.R_w_l[i] * kf.R_w_l[i];
        const double cos_r = std::max(-1.0, std::min(1.0, (tr - 1.0) * 0.5));
        const double rot_deg = std::acos(cos_r) * kRadToDeg;
        if (dt_ns >= cfg_.kf_min_dt_ns || trans >= cfg_.kf_min_trans_m || rot_deg >= cfg_.kf_min_rot_deg) {
            if (static_cast<int>(keyframes_.size()) >= cfg_.max_keyframes)
                keyframes_.pop_front();
            keyframes_.push_back(std::move(kf));
        }
    }

    Config cfg_;
    std::deque<Keyframe> keyframes_;
    Keyframe near_kf_;
    bool has_near_ = false;
    std::unordered_map<int64_t, SurfaceTemporalState> states_;
    std::vector<int> cur_v_;
    std::vector<int> cur_u_;
    std::vector<float> cur_r_;
    std::vector<uint8_t> cur_ok_;
    std::vector<double> cur_wx_;
    std::vector<double> cur_wy_;
    std::vector<double> cur_wz_;
    std::vector<int32_t> cur_rep_idx_;
    std::vector<int32_t> seed_rep_;
    std::vector<float> seed_r_;
    std::vector<uint8_t> grown_;
    std::vector<double> seed_px_;
    std::vector<double> seed_py_;
    std::vector<double> seed_pz_;
    std::vector<int16_t> dyn_grid_;
    std::vector<int16_t> row_sum_;
    std::vector<int16_t> acc_grid_;
};

} // namespace midterm_occ
