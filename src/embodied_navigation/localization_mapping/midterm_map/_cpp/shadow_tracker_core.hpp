#pragma once

// Wave 2A Step 4：零外部依赖 C++17 早期多维证据跟踪核（严格镜像 Python shadow_tracker.py 3_T 胜出方案）。
// 核心能力：共同可见裁剪 + 3x3 法向可观测子空间投影 + 静止/运动双假设守卫 + 独立生命周期 + 安全跨窗续跟。

#include "dynamic_tracker_core.hpp"
#include "spherical_occupancy_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <optional>
#include <vector>

namespace midterm_shadow {

enum class MotionVerdict : uint8_t {
    ObservableMoving = 0,
    ObservableStatic = 1,
    Indeterminate = 2,
};

enum class Lifecycle : uint8_t {
    Suspect = 0,
    Moving = 1,
    Stopped = 2,
    Coasting = 3,
    Dormant = 4,
    Exited = 5,
};

struct ShadowConfig {
    int max_active_tracks = 64;
    int max_dormant_tracks = 64;
    int max_anchor_points = 32;
    double max_coast_s = 1.5;
    double max_dormant_s = 10.0;
    double rebirth_suppress_s = 2.0;
    double rebirth_suppress_radius_m = 1.2;
    double sigma_r_m = 0.02;
    double sigma_pose_m = 0.015;
    double min_eff_dt_s = 0.15;
    double assoc_max_dist_m = 1.5;
    double assoc_size_weight = 0.5;
    double dormant_revive_dist_m = 1.8;
    double suspect_budget_n_eff = 6.0;
    int confirm_min_motion_obs = 2;
    int confirm_min_void_frames = 1;
    int exit_static_streak = 3;
    int stop_static_streak = 3;
    int icp_max_iters = 8;
    double icp_trim_ratio = 0.8;
    double min_obs_eig_ratio = 0.10;
    double min_static_rmse_m = 0.06;
    double min_rmse_drop_m = 0.03;
    double min_rmse_drop_ratio = 0.35;
    double min_obs_disp_m = 0.08;
    double min_motion_cos = 0.5;
    double max_speed_mps = 35.0;
    double max_cov_trace_m2 = 25.0;
    bool enable_moving_continuation = true;
    double continuation_max_ext_ratio = 0.45;
    double continuation_max_xy_scale = 1.35;
    double continuation_min_xy_cap_m = 6.0;
};

struct MotionEstimate {
    MotionVerdict verdict = MotionVerdict::Indeterminate;
    double delta_raw[3] = {0.0, 0.0, 0.0};
    double delta_obs[3] = {0.0, 0.0, 0.0};
    int obs_rank = 0;
    double rmse_static = 0.0;
    double rmse_moving = 0.0;
    double rmse_obs = 0.0;
    double overlap_ratio = 0.0;
};

namespace detail {

// 3x3 实对称矩阵 Jacobi 特征分解（输出升序特征值 evals[0..2] 及列特征向量 V[r][c]）。
inline void jacobi_eigh_3x3(const double A_in[3][3], double evals[3], double V[3][3]) noexcept {
    double A[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            A[i][j] = A_in[i][j];
            V[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (int it = 0; it < 20; ++it) {
        int p = 0, q = 1;
        double max_off = std::abs(A[0][1]);
        if (std::abs(A[0][2]) > max_off) { p = 0; q = 2; max_off = std::abs(A[0][2]); }
        if (std::abs(A[1][2]) > max_off) { p = 1; q = 2; max_off = std::abs(A[1][2]); }
        if (max_off < 1e-12)
            break;
        const double app = A[p][p], aqq = A[q][q], apq = A[p][q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                      : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        for (int k = 0; k < 3; ++k) {
            if (k == p || k == q) continue;
            const double akp = A[k][p], akq = A[k][q];
            A[k][p] = A[p][k] = c * akp - s * akq;
            A[k][q] = A[q][k] = s * akp + c * akq;
        }
        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = A[q][p] = 0.0;
        for (int k = 0; k < 3; ++k) {
            const double vkp = V[k][p], vkq = V[k][q];
            V[k][p] = c * vkp - s * vkq;
            V[k][q] = s * vkp + c * vkq;
        }
    }
    evals[0] = A[0][0]; evals[1] = A[1][1]; evals[2] = A[2][2];
    for (int i = 0; i < 2; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            if (evals[j] < evals[i]) {
                std::swap(evals[i], evals[j]);
                for (int r = 0; r < 3; ++r)
                    std::swap(V[r][i], V[r][j]);
            }
        }
    }
}

inline std::vector<double> subsample_pts(const std::vector<double> &pts, int max_pts) {
    const size_t n = pts.size() / 3;
    if (static_cast<int>(n) <= max_pts || max_pts <= 0)
        return pts;
    std::vector<double> out;
    out.reserve(static_cast<size_t>(max_pts) * 3);
    for (int i = 0; i < max_pts; ++i) {
        const size_t idx = (max_pts == 1)
                               ? 0
                               : static_cast<size_t>((static_cast<double>(i) * static_cast<double>(n - 1)) /
                                                     static_cast<double>(max_pts - 1));
        out.push_back(pts[3 * idx]);
        out.push_back(pts[3 * idx + 1]);
        out.push_back(pts[3 * idx + 2]);
    }
    return out;
}

// 共同角视场轻量裁剪，削弱视场边缘截断导致的伪质心偏移。
inline void common_fov_crop(const std::vector<double> &ref_pts,
                            const std::vector<double> &cur_pts,
                            const double *ref_orig,
                            std::vector<double> &out_ref,
                            std::vector<double> &out_cur) {
    const size_t nr = ref_pts.size() / 3, nc = cur_pts.size() / 3;
    if (!ref_orig || nr < 6 || nc < 6) {
        out_ref = ref_pts;
        out_cur = cur_pts;
        return;
    }
    std::vector<double> az_r(nr), el_r(nr), az_c(nc), el_c(nc);
    double az_r_min = 1e9, az_r_max = -1e9, el_r_min = 1e9, el_r_max = -1e9;
    double az_c_min = 1e9, az_c_max = -1e9, el_c_min = 1e9, el_c_max = -1e9;
    for (size_t i = 0; i < nr; ++i) {
        const double dx = ref_pts[3 * i] - ref_orig[0];
        const double dy = ref_pts[3 * i + 1] - ref_orig[1];
        const double dz = ref_pts[3 * i + 2] - ref_orig[2];
        const double r = std::max(1e-6, std::sqrt(dx * dx + dy * dy + dz * dz));
        const double az = std::atan2(dy, dx);
        const double el = std::asin(std::max(-1.0, std::min(1.0, dz / r)));
        az_r[i] = az; el_r[i] = el;
        az_r_min = std::min(az_r_min, az); az_r_max = std::max(az_r_max, az);
        el_r_min = std::min(el_r_min, el); el_r_max = std::max(el_r_max, el);
    }
    if ((az_r_max - az_r_min) >= midterm_occ::kPi) {
        out_ref = ref_pts;
        out_cur = cur_pts;
        return;
    }
    for (size_t i = 0; i < nc; ++i) {
        const double dx = cur_pts[3 * i] - ref_orig[0];
        const double dy = cur_pts[3 * i + 1] - ref_orig[1];
        const double dz = cur_pts[3 * i + 2] - ref_orig[2];
        const double r = std::max(1e-6, std::sqrt(dx * dx + dy * dy + dz * dz));
        const double az = std::atan2(dy, dx);
        const double el = std::asin(std::max(-1.0, std::min(1.0, dz / r)));
        az_c[i] = az; el_c[i] = el;
        az_c_min = std::min(az_c_min, az); az_c_max = std::max(az_c_max, az);
        el_c_min = std::min(el_c_min, el); el_c_max = std::max(el_c_max, el);
    }
    const double pad = 1.5 * midterm_occ::kDegToRad;
    const double az_lo = std::max(az_r_min, az_c_min) - pad;
    const double az_hi = std::min(az_r_max, az_c_max) + pad;
    const double el_lo = std::max(el_r_min, el_c_min) - pad;
    const double el_hi = std::min(el_r_max, el_c_max) + pad;
    out_ref.clear(); out_cur.clear();
    for (size_t i = 0; i < nr; ++i) {
        if (az_r[i] >= az_lo && az_r[i] <= az_hi && el_r[i] >= el_lo && el_r[i] <= el_hi) {
            out_ref.push_back(ref_pts[3 * i]);
            out_ref.push_back(ref_pts[3 * i + 1]);
            out_ref.push_back(ref_pts[3 * i + 2]);
        }
    }
    for (size_t i = 0; i < nc; ++i) {
        if (az_c[i] >= az_lo && az_c[i] <= az_hi && el_c[i] >= el_lo && el_c[i] <= el_hi) {
            out_cur.push_back(cur_pts[3 * i]);
            out_cur.push_back(cur_pts[3 * i + 1]);
            out_cur.push_back(cur_pts[3 * i + 2]);
        }
    }
    if (out_ref.size() < 18 || out_cur.size() < 18) {
        out_ref = ref_pts;
        out_cur = cur_pts;
    }
}

inline void trimmed_nn_rmse(const std::vector<double> &src,
                            const std::vector<double> &dst,
                            const double delta[3],
                            double trim_ratio,
                            double &out_rmse,
                            double &out_overlap) {
    const size_t ns = src.size() / 3, nd = dst.size() / 3;
    std::vector<double> d2(ns);
    size_t inliers = 0;
    for (size_t i = 0; i < ns; ++i) {
        const double sx = src[3 * i] + delta[0];
        const double sy = src[3 * i + 1] + delta[1];
        const double sz = src[3 * i + 2] + delta[2];
        double best = std::numeric_limits<double>::infinity();
        for (size_t j = 0; j < nd; ++j) {
            const double dx = dst[3 * j] - sx;
            const double dy = dst[3 * j + 1] - sy;
            const double dz = dst[3 * j + 2] - sz;
            const double v = dx * dx + dy * dy + dz * dz;
            if (v < best) best = v;
        }
        d2[i] = best;
        if (best <= 0.15 * 0.15) ++inliers;
    }
    const size_t k = std::min(ns, std::max<size_t>(3, static_cast<size_t>(std::ceil(static_cast<double>(ns) * std::max(0.2, std::min(1.0, trim_ratio))))));
    if (k < ns)
        std::nth_element(d2.begin(), d2.begin() + static_cast<std::ptrdiff_t>(k), d2.end());
    double s = 0.0;
    for (size_t i = 0; i < k; ++i) s += d2[i];
    out_rmse = std::sqrt(s / static_cast<double>(k));
    out_overlap = static_cast<double>(inliers) / static_cast<double>(ns);
}

inline int observable_subspace(const std::vector<double> &pts, double min_eig_ratio, double P_obs[3][3]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) P_obs[i][j] = 0.0;
    const size_t n = pts.size() / 3;
    if (n < 6) return 0;
    const size_t k_nb = std::min<size_t>(8, n);
    double H[3][3]{};
    int used = 0;
    std::vector<std::pair<double, size_t>> dists(n);
    for (size_t i = 0; i < n; ++i) {
        const double px = pts[3 * i], py = pts[3 * i + 1], pz = pts[3 * i + 2];
        for (size_t j = 0; j < n; ++j) {
            const double dx = pts[3 * j] - px, dy = pts[3 * j + 1] - py, dz = pts[3 * j + 2] - pz;
            dists[j] = {dx * dx + dy * dy + dz * dz, j};
        }
        std::nth_element(dists.begin(), dists.begin() + static_cast<std::ptrdiff_t>(k_nb), dists.end());
        double mu[3] = {0.0, 0.0, 0.0};
        for (size_t m = 0; m < k_nb; ++m) {
            const size_t j = dists[m].second;
            mu[0] += pts[3 * j]; mu[1] += pts[3 * j + 1]; mu[2] += pts[3 * j + 2];
        }
        const double inv_k = 1.0 / static_cast<double>(k_nb);
        mu[0] *= inv_k; mu[1] *= inv_k; mu[2] *= inv_k;
        double cov[3][3]{};
        for (size_t m = 0; m < k_nb; ++m) {
            const size_t j = dists[m].second;
            const double d[3] = {pts[3 * j] - mu[0], pts[3 * j + 1] - mu[1], pts[3 * j + 2] - mu[2]};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) cov[r][c] += d[r] * d[c];
        }
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) cov[r][c] *= inv_k;
        double ev[3], V[3][3];
        jacobi_eigh_3x3(cov, ev, V);
        const double tr = ev[0] + ev[1] + ev[2];
        if (tr <= 1e-9) continue;
        if (ev[0] / tr <= 0.12) {
            const double nvec[3] = {V[0][0], V[1][0], V[2][0]};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) H[r][c] += nvec[r] * nvec[c];
            ++used;
        }
    }
    if (used < 3) return 0;
    double hev[3], hV[3][3];
    jacobi_eigh_3x3(H, hev, hV);
    const double lmax = hev[2];
    if (lmax <= 1e-6) return 0;
    int rank = 0;
    for (int col = 0; col < 3; ++col) {
        if (hev[col] >= min_eig_ratio * lmax) {
            ++rank;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) P_obs[r][c] += hV[r][col] * hV[c][col];
        }
    }
    return rank;
}

} // namespace detail

// 可观测子空间刚体运动校验（与 Python estimate_observable_cluster_motion 物理等价）。
inline MotionEstimate estimate_observable_cluster_motion(const std::vector<double> &ref_pts,
                                                         const std::vector<double> &curr_pts,
                                                         const double *ref_origin,
                                                         const ShadowConfig &cfg) {
    MotionEstimate out;
    if (ref_pts.size() < 18 || curr_pts.size() < 18) {
        out.verdict = MotionVerdict::Indeterminate;
        return out;
    }
    std::vector<double> rc, cc;
    detail::common_fov_crop(ref_pts, curr_pts, ref_origin, rc, cc);
    std::vector<double> r_sub = detail::subsample_pts(rc, std::max(cfg.max_anchor_points, 48));
    std::vector<double> c_sub = detail::subsample_pts(cc, std::max(cfg.max_anchor_points, 96));

    const double z3[3] = {0.0, 0.0, 0.0};
    double rmse_s = 0.0, ov_s = 0.0;
    detail::trimmed_nn_rmse(r_sub, c_sub, z3, cfg.icp_trim_ratio, rmse_s, ov_s);
    const double static_tol = std::max(cfg.min_static_rmse_m, 1.5 * cfg.sigma_r_m);
    double P_obs[3][3];
    const int rank = detail::observable_subspace(r_sub, cfg.min_obs_eig_ratio, P_obs);
    out.obs_rank = rank;
    out.rmse_static = rmse_s;
    out.rmse_moving = rmse_s;
    out.rmse_obs = rmse_s;
    out.overlap_ratio = ov_s;

    if (rmse_s <= static_tol) {
        out.verdict = (rank == 3 && ov_s >= 0.70) ? MotionVerdict::ObservableStatic : MotionVerdict::Indeterminate;
        return out;
    }

    // 分别从 0 与质心差初始化 trimmed ICP，取残差更小者。
    double v0[3], r0 = 1e9, v1[3], r1 = 1e9;
    midterm_track::detail::estimate_velocity_icp(r_sub, c_sub, 1.0, z3, cfg.icp_max_iters, cfg.icp_trim_ratio, v0, r0);
    double mu_r[3]{}, mu_c[3]{};
    for (size_t i = 0; i < r_sub.size() / 3; ++i) { mu_r[0] += r_sub[3 * i]; mu_r[1] += r_sub[3 * i + 1]; mu_r[2] += r_sub[3 * i + 2]; }
    for (size_t i = 0; i < c_sub.size() / 3; ++i) { mu_c[0] += c_sub[3 * i]; mu_c[1] += c_sub[3 * i + 1]; mu_c[2] += c_sub[3 * i + 2]; }
    const double dm[3] = {
        mu_c[0] / (c_sub.size() / 3) - mu_r[0] / (r_sub.size() / 3),
        mu_c[1] / (c_sub.size() / 3) - mu_r[1] / (r_sub.size() / 3),
        mu_c[2] / (c_sub.size() / 3) - mu_r[2] / (r_sub.size() / 3),
    };
    midterm_track::detail::estimate_velocity_icp(r_sub, c_sub, 1.0, dm, cfg.icp_max_iters, cfg.icp_trim_ratio, v1, r1);
    double d_icp[3];
    double rmse_m = r0;
    if (r1 < r0) {
        rmse_m = r1;
        d_icp[0] = v1[0]; d_icp[1] = v1[1]; d_icp[2] = v1[2];
    } else {
        d_icp[0] = v0[0]; d_icp[1] = v0[1]; d_icp[2] = v0[2];
    }
    out.delta_raw[0] = d_icp[0]; out.delta_raw[1] = d_icp[1]; out.delta_raw[2] = d_icp[2];
    out.rmse_moving = rmse_m;

    const double min_drop = std::max(cfg.min_rmse_drop_m, cfg.min_rmse_drop_ratio * rmse_s);
    if ((rmse_s - rmse_m) < min_drop) {
        out.verdict = (rank >= 2 && ov_s >= 0.65 && rmse_s <= 2.5 * static_tol)
                          ? MotionVerdict::ObservableStatic
                          : MotionVerdict::Indeterminate;
        return out;
    }

    double d_obs[3] = {0.0, 0.0, 0.0};
    if (rank > 0) {
        for (int r = 0; r < 3; ++r)
            d_obs[r] = P_obs[r][0] * d_icp[0] + P_obs[r][1] * d_icp[1] + P_obs[r][2] * d_icp[2];
    }
    out.delta_obs[0] = d_obs[0]; out.delta_obs[1] = d_obs[1]; out.delta_obs[2] = d_obs[2];
    const double obs_disp = std::sqrt(d_obs[0] * d_obs[0] + d_obs[1] * d_obs[1] + d_obs[2] * d_obs[2]);
    const double disp_tol = std::max(cfg.min_obs_disp_m, 3.0 * std::hypot(cfg.sigma_r_m, cfg.sigma_pose_m));
    if (rank == 0 || obs_disp < disp_tol) {
        out.verdict = MotionVerdict::Indeterminate;
        return out;
    }

    double rmse_o = 0.0, ov_o = 0.0;
    detail::trimmed_nn_rmse(r_sub, c_sub, d_obs, cfg.icp_trim_ratio, rmse_o, ov_o);
    out.rmse_obs = rmse_o;
    out.overlap_ratio = ov_o;
    if ((rmse_s - rmse_o) < min_drop) {
        out.verdict = MotionVerdict::Indeterminate;
        return out;
    }
    out.verdict = MotionVerdict::ObservableMoving;
    return out;
}

// 点号只索引去畸变、降采样后的跟踪输入，不能当成原始束号。
// 两套坐标按 xyz 平铺，里程计系坐标使用该帧激光更新前的预测位姿。
struct CandidateFrame {
    int64_t frame_id = -1;
    int64_t stamp_ns = 0;
    // 有图像配对时 stamp_ns 是曝光时刻，原始消息时间只用于定位对应图像。
    std::optional<uint64_t> image_stamp_ns;
    std::vector<float> points_lidar;
    std::vector<double> points_odom;
    std::vector<uint8_t> dynamic_mask;
    std::vector<midterm_occ::ShadowClusterCandidateC> candidates;
    std::vector<int32_t> point_track_ids;
    std::vector<int32_t> candidate_track_ids;
    std::vector<uint32_t> lio_to_input;

    void clear() {
        frame_id = -1;
        stamp_ns = 0;
        image_stamp_ns.reset();
        points_lidar.clear();
        points_odom.clear();
        dynamic_mask.clear();
        candidates.clear();
        point_track_ids.clear();
        candidate_track_ids.clear();
        lio_to_input.clear();
    }

    void begin(int64_t id, int64_t stamp, size_t count,
               std::optional<uint64_t> image_stamp = std::nullopt) {
        image_stamp_ns = image_stamp;
        frame_id = id;
        stamp_ns = stamp;
        points_lidar.resize(count * 3);
        points_odom.resize(count * 3);
        dynamic_mask.resize(count);
        point_track_ids.assign(count, -1);
        candidate_track_ids.assign(count, -1);
    }

    // 使用同一索引真正构造配准点云，未过滤时保留恒等映射。
    void index_lio_points(bool filtered) {
        lio_to_input.clear();
        lio_to_input.reserve(dynamic_mask.size());
        for (size_t i = 0; i < dynamic_mask.size(); ++i) {
            if (!filtered || !dynamic_mask[i])
                lio_to_input.push_back(static_cast<uint32_t>(i));
        }
    }
};

class ShadowMidtermTrackerCore {
  public:
    explicit ShadowMidtermTrackerCore(const ShadowConfig &cfg = ShadowConfig{}) : cfg_(cfg) {}

    const ShadowConfig &config() const noexcept { return cfg_; }
    size_t active_count() const noexcept { return active_.size(); }
    size_t dormant_count() const noexcept { return dormant_.size(); }

    void reset() {
        active_.clear();
        dormant_.clear();
        suppress_.clear();
        next_id_ = 1;
    }

    std::vector<midterm_occ::MovingTrackPredC> moving_predictions(int64_t stamp_ns) const {
        std::vector<midterm_occ::MovingTrackPredC> out;
        for (const auto &kv : active_) {
            const auto &rec = kv.second;
            if (rec.lifecycle != Lifecycle::Moving) continue;
            const double dt = std::max(0.0, static_cast<double>(stamp_ns - rec.last_stamp_ns) * 1e-9);
            midterm_occ::MovingTrackPredC mp;
            mp.track_id = rec.track_id;
            for (int i = 0; i < 3; ++i) {
                mp.pred_center[i] = rec.center[i] + rec.velocity[i] * dt;
                mp.velocity[i] = rec.velocity[i];
                mp.extent_xyz[i] = rec.extent_xyz[i];
            }
            out.push_back(mp);
        }
        return out;
    }

    // 在实例关联前收集两路候选，未匹配的续跟簇仍可按其输入点号复查。
    std::vector<midterm_occ::ShadowClusterCandidateC> collect_candidates(
        midterm_occ::SphericalOccupancyCore &core, int64_t stamp_ns) const {
        auto candidates = core.last_shadow_candidates();
        if (cfg_.enable_moving_continuation)
            core.extract_continuation_candidates(moving_predictions(stamp_ns), cfg_.assoc_max_dist_m, candidates);
        return candidates;
    }

    // 更新跟踪器并按确认 MOVING 轨迹叠加 out_dynamic_mask，可选导出逐点确认实例 ID 与候选实例 ID（-1 为未跟踪）。
    std::vector<midterm_track::DynamicTrackSnapshotC> update(
        const std::vector<midterm_occ::ShadowClusterCandidateC> &cands,
        int64_t stamp_ns,
        const double sensor_origin[3],
        uint8_t *out_dynamic_mask,
        size_t n_pts,
        int32_t *out_point_track_ids = nullptr,
        int32_t *out_candidate_track_ids = nullptr) {
        // 清理过期抑制区与休眠摘要。
        const int64_t keep_sup_ns = static_cast<int64_t>(cfg_.rebirth_suppress_s * 1e9);
        suppress_.erase(
            std::remove_if(suppress_.begin(), suppress_.end(),
                           [&](const SuppressZone &z) { return (stamp_ns - z.stamp_ns) > keep_sup_ns; }),
            suppress_.end());
        const int64_t max_dorm_ns = static_cast<int64_t>(cfg_.max_dormant_s * 1e9);
        for (auto it = dormant_.begin(); it != dormant_.end();) {
            if ((stamp_ns - it->second.last_seen_ns) > max_dorm_ns ||
                it->second.cov_pos_trace > cfg_.max_cov_trace_m2) {
                it = dormant_.erase(it);
            } else {
                ++it;
            }
        }

        std::vector<int32_t> act_ids;
        act_ids.reserve(active_.size());
        std::vector<std::array<double, 3>> pred_c;
        pred_c.reserve(active_.size());
        for (auto &kv : active_) {
            auto &rec = kv.second;
            const double dt = std::max(0.0, static_cast<double>(stamp_ns - rec.last_stamp_ns) * 1e-9);
            std::array<double, 3> pc = {rec.center[0], rec.center[1], rec.center[2]};
            if (rec.lifecycle == Lifecycle::Moving || rec.lifecycle == Lifecycle::Coasting) {
                for (int i = 0; i < 3; ++i) pc[i] += rec.velocity[i] * dt;
                rec.cov_pos_trace = std::min(cfg_.max_cov_trace_m2 + 1.0, rec.cov_pos_trace + 0.5 * dt);
            } else {
                rec.cov_pos_trace = std::min(cfg_.max_cov_trace_m2 + 1.0, rec.cov_pos_trace + 0.08 * dt);
            }
            act_ids.push_back(kv.first);
            pred_c.push_back(pc);
        }

        std::vector<uint8_t> matched_t(act_ids.size(), 0);
        std::vector<uint8_t> matched_c(cands.size(), 0);
        std::vector<std::pair<int32_t, size_t>> pairs;
        if (!act_ids.empty() && !cands.empty()) {
            const size_t nr = act_ids.size(), nc = cands.size();
            constexpr double kInf = 1e6;
            std::vector<double> cost(nr * nc, kInf);
            for (size_t ti = 0; ti < nr; ++ti) {
                const auto &rec = active_.at(act_ids[ti]);
                const double ne = std::max(0.5, std::sqrt(rec.extent_xyz[0] * rec.extent_xyz[0] + rec.extent_xyz[1] * rec.extent_xyz[1] + rec.extent_xyz[2] * rec.extent_xyz[2]));
                const double vn = std::sqrt(rec.velocity[0] * rec.velocity[0] + rec.velocity[1] * rec.velocity[1] + rec.velocity[2] * rec.velocity[2]);
                const double gate = cfg_.assoc_max_dist_m + 0.3 * vn;
                for (size_t ci = 0; ci < nc; ++ci) {
                    const auto &cl = cands[ci];
                    if (cl.continuation_only && (!cfg_.enable_moving_continuation || rec.lifecycle != Lifecycle::Moving))
                        continue;
                    const double dx = cl.center[0] - pred_c[ti][0];
                    const double dy = cl.center[1] - pred_c[ti][1];
                    const double dz = cl.center[2] - pred_c[ti][2];
                    const double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                    if (dist > gate) continue;
                    const double ex = rec.extent_xyz[0] - cl.extent_xyz[0];
                    const double ey = rec.extent_xyz[1] - cl.extent_xyz[1];
                    const double ez = rec.extent_xyz[2] - cl.extent_xyz[2];
                    const double s_diff = std::sqrt(ex * ex + ey * ey + ez * ez) / ne;
                    if (cl.continuation_only) {
                        const double max_xy_c = std::max(cl.extent_xyz[0], cl.extent_xyz[1]);
                        const double max_xy_t = std::max(rec.extent_xyz[0], rec.extent_xyz[1]);
                        if (s_diff > cfg_.continuation_max_ext_ratio ||
                            max_xy_c > std::max(max_xy_t * cfg_.continuation_max_xy_scale, cfg_.continuation_min_xy_cap_m)) {
                            continue;
                        }
                    }
                    cost[ti * nc + ci] = dist + cfg_.assoc_size_weight * s_diff;
                }
            }
            auto assign = midterm_track::detail::hungarian_assign(cost, static_cast<int>(nr), static_cast<int>(nc));
            for (size_t ti = 0; ti < nr; ++ti) {
                const int ci = assign[ti];
                if (ci < 0 || cost[ti * nc + static_cast<size_t>(ci)] >= kInf * 0.5) continue;
                matched_t[ti] = 1;
                matched_c[static_cast<size_t>(ci)] = 1;
                const int32_t tid = act_ids[ti];
                pairs.emplace_back(tid, static_cast<size_t>(ci));
                update_matched(active_.at(tid), cands[static_cast<size_t>(ci)], stamp_ns, sensor_origin);
            }
        }

        // 未匹配活跃轨迹转 COASTING -> DORMANT / EXITED。
        const int64_t max_coast_ns = static_cast<int64_t>(cfg_.max_coast_s * 1e9);
        for (size_t ti = 0; ti < act_ids.size(); ++ti) {
            if (matched_t[ti]) continue;
            const int32_t tid = act_ids[ti];
            auto it = active_.find(tid);
            if (it == active_.end()) continue;
            auto &rec = it->second;
            if (!rec.has_coast) { rec.has_coast = true; rec.coast_since_ns = stamp_ns; }
            rec.lifecycle = Lifecycle::Coasting;
            rec.last_stamp_ns = stamp_ns;
            if ((stamp_ns - rec.coast_since_ns) > max_coast_ns || rec.cov_pos_trace > cfg_.max_cov_trace_m2) {
                if (rec.ever_confirmed_moving)
                    move_to_dormant(rec);
                active_.erase(it);
            }
        }

        // 未匹配非续跟候选尝试复活休眠摘要或新建 SUSPECT。
        std::vector<std::pair<int32_t, size_t>> all_pairs = pairs;
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            if (matched_c[ci] || cands[ci].continuation_only) continue;
            const int32_t revived_tid = try_revive_dormant(cands[ci], stamp_ns, sensor_origin);
            if (revived_tid > 0) {
                all_pairs.emplace_back(revived_tid, ci);
                continue;
            }
            if (is_suppressed(cands[ci].center) && cands[ci].void_ratio < 0.25) continue;
            if (static_cast<int>(active_.size()) >= cfg_.max_active_tracks) {
                int32_t victim = -1;
                int v_void = std::numeric_limits<int>::max();
                int64_t v_ts = std::numeric_limits<int64_t>::max();
                for (const auto &kv : active_) {
                    if (kv.second.lifecycle != Lifecycle::Suspect) continue;
                    if (kv.second.void_frames < v_void || (kv.second.void_frames == v_void && kv.second.last_seen_ns < v_ts)) {
                        victim = kv.first; v_void = kv.second.void_frames; v_ts = kv.second.last_seen_ns;
                    }
                }
                if (victim < 0) continue;
                active_.erase(victim);
            }
            TrackRec rec;
            rec.track_id = next_id_++;
            rec.lifecycle = Lifecycle::Suspect;
            for (int i = 0; i < 3; ++i) {
                rec.center[i] = cands[ci].center[i];
                rec.extent_xyz[i] = cands[ci].extent_xyz[i];
                rec.anchor_origin[i] = sensor_origin ? sensor_origin[i] : 0.0;
                rec.prev_eff_origin[i] = rec.anchor_origin[i];
            }
            rec.has_origin = (sensor_origin != nullptr);
            rec.anchor_pts = detail::subsample_pts(cands[ci].icp_pts, cfg_.max_anchor_points);
            rec.prev_eff_pts = rec.anchor_pts;
            rec.anchor_stamp_ns = stamp_ns;
            rec.last_stamp_ns = stamp_ns;
            rec.last_eff_obs_ns = stamp_ns;
            rec.last_seen_ns = stamp_ns;
            rec.void_frames = (cands[ci].void_ratio > 0.0) ? 1 : 0;
            rec.last_void_ns = (cands[ci].void_ratio > 0.0) ? stamp_ns : -1;
            rec.n_eff = 1.0;
            const int32_t born_tid = rec.track_id;
            active_.emplace(born_tid, std::move(rec));
            all_pairs.emplace_back(born_tid, ci);
        }

        // 写出逐点确认动态掩码及逐点实例 ID（-1 表示非跟踪/静态）。
        if (out_point_track_ids) std::fill(out_point_track_ids, out_point_track_ids + n_pts, -1);
        if (out_candidate_track_ids) std::fill(out_candidate_track_ids, out_candidate_track_ids + n_pts, -1);
        if (out_candidate_track_ids) {
            for (const auto &pr : all_pairs) {
                if (active_.find(pr.first) == active_.end()) continue;
                const auto &cl = cands[pr.second];
                for (uint32_t pi : cl.point_indices) {
                    if (pi < n_pts) out_candidate_track_ids[pi] = pr.first;
                }
            }
        }
        if (out_dynamic_mask || out_point_track_ids) {
            for (const auto &pr : pairs) {
                auto it = active_.find(pr.first);
                if (it == active_.end() || it->second.lifecycle != Lifecycle::Moving) continue;
                const auto &cl = cands[pr.second];
                for (uint32_t pi : cl.point_indices) {
                    if (pi < n_pts) {
                        if (out_dynamic_mask) out_dynamic_mask[pi] = 1;
                        if (out_point_track_ids) out_point_track_ids[pi] = pr.first;
                    }
                }
            }
        }

        std::vector<midterm_track::DynamicTrackSnapshotC> snaps;
        for (const auto &kv : active_) {
            const auto &rec = kv.second;
            if (rec.lifecycle != Lifecycle::Moving) continue;
            midterm_track::DynamicTrackSnapshotC sn;
            sn.track_id = rec.track_id;
            sn.stamp_ns = stamp_ns;
            for (int i = 0; i < 3; ++i) {
                sn.center_odom[i] = rec.center[i];
                sn.velocity_odom[i] = rec.velocity[i];
                sn.extent_xyz[i] = rec.extent_xyz[i];
            }
            sn.confidence = std::max(0.05, std::min(0.99, 0.5 + 0.1 * static_cast<double>(rec.motion_frames)));
            snaps.push_back(sn);
        }
        return snaps;
    }

  private:
    struct SuppressZone {
        double center[3];
        int64_t stamp_ns;
    };

    struct DormantRec {
        int32_t track_id = 0;
        double center[3] = {0.0, 0.0, 0.0};
        double extent_xyz[3] = {0.15, 0.15, 0.15};
        int64_t last_seen_ns = 0;
        double cov_pos_trace = 0.2;
        bool ever_confirmed_moving = false;
    };

    struct TrackRec {
        int32_t track_id = 0;
        Lifecycle lifecycle = Lifecycle::Suspect;
        double center[3] = {0.0, 0.0, 0.0};
        double velocity[3] = {0.0, 0.0, 0.0};
        double extent_xyz[3] = {0.15, 0.15, 0.15};
        std::vector<double> anchor_pts;
        double anchor_origin[3] = {0.0, 0.0, 0.0};
        int64_t anchor_stamp_ns = 0;
        std::vector<double> prev_eff_pts;
        double prev_eff_origin[3] = {0.0, 0.0, 0.0};
        bool has_origin = false;
        int64_t last_stamp_ns = 0;
        int64_t last_eff_obs_ns = 0;
        int64_t last_seen_ns = 0;
        bool has_coast = false;
        int64_t coast_since_ns = 0;
        double cov_pos_trace = 0.1;
        int void_frames = 0;
        int64_t last_void_ns = -1;
        int motion_frames = 0;
        int static_streak = 0;
        double n_eff = 0.0;
        bool ever_confirmed_moving = false;
        std::deque<std::pair<bool, std::array<double, 3>>> recent_motion;
    };

    bool is_suppressed(const double c[3]) const noexcept {
        const double r2 = cfg_.rebirth_suppress_radius_m * cfg_.rebirth_suppress_radius_m;
        for (const auto &z : suppress_) {
            const double dx = c[0] - z.center[0], dy = c[1] - z.center[1], dz = c[2] - z.center[2];
            if (dx * dx + dy * dy + dz * dz <= r2) return true;
        }
        return false;
    }

    void move_to_dormant(const TrackRec &rec) {
        DormantRec d;
        d.track_id = rec.track_id;
        for (int i = 0; i < 3; ++i) { d.center[i] = rec.center[i]; d.extent_xyz[i] = rec.extent_xyz[i]; }
        d.last_seen_ns = rec.last_seen_ns;
        d.cov_pos_trace = rec.cov_pos_trace;
        d.ever_confirmed_moving = rec.ever_confirmed_moving;
        dormant_[d.track_id] = d;
        while (static_cast<int>(dormant_.size()) > cfg_.max_dormant_tracks) {
            auto oldest = dormant_.begin();
            for (auto it = dormant_.begin(); it != dormant_.end(); ++it) {
                if (it->second.last_seen_ns < oldest->second.last_seen_ns) oldest = it;
            }
            dormant_.erase(oldest);
        }
    }

    int32_t try_revive_dormant(const midterm_occ::ShadowClusterCandidateC &cl, int64_t ts, const double *orig) {
        int32_t best_id = -1;
        double best_d = cfg_.dormant_revive_dist_m;
        for (const auto &kv : dormant_) {
            const double dx = cl.center[0] - kv.second.center[0];
            const double dy = cl.center[1] - kv.second.center[1];
            const double dz = cl.center[2] - kv.second.center[2];
            const double d = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (d <= best_d) { best_d = d; best_id = kv.first; }
        }
        if (best_id < 0) return -1;
        const DormantRec d = dormant_.at(best_id);
        dormant_.erase(best_id);
        if (static_cast<int>(active_.size()) >= cfg_.max_active_tracks) return -1;
        TrackRec rec;
        rec.track_id = best_id;
        rec.lifecycle = Lifecycle::Suspect; // 复活红线：不得直接继承删除授权。
        for (int i = 0; i < 3; ++i) {
            rec.center[i] = cl.center[i];
            rec.extent_xyz[i] = 0.5 * d.extent_xyz[i] + 0.5 * cl.extent_xyz[i];
            rec.anchor_origin[i] = orig ? orig[i] : 0.0;
            rec.prev_eff_origin[i] = rec.anchor_origin[i];
        }
        rec.has_origin = (orig != nullptr);
        rec.anchor_pts = detail::subsample_pts(cl.icp_pts, cfg_.max_anchor_points);
        rec.prev_eff_pts = rec.anchor_pts;
        rec.anchor_stamp_ns = ts;
        rec.last_stamp_ns = ts;
        rec.last_eff_obs_ns = ts;
        rec.last_seen_ns = ts;
        rec.void_frames = (cl.void_ratio > 0.0) ? 1 : 0;
        rec.last_void_ns = (cl.void_ratio > 0.0) ? ts : -1;
        rec.n_eff = 1.0;
        rec.ever_confirmed_moving = d.ever_confirmed_moving;
        active_.emplace(best_id, std::move(rec));
        return best_id;
    }

    void update_matched(TrackRec &rec, const midterm_occ::ShadowClusterCandidateC &cl, int64_t ts, const double *orig) {
        const double dt_anchor = std::max(0.0, static_cast<double>(ts - rec.anchor_stamp_ns) * 1e-9);
        const double dt_eff = std::max(0.0, static_cast<double>(ts - rec.last_eff_obs_ns) * 1e-9);
        const bool is_eff = (dt_eff >= cfg_.min_eff_dt_s);
        if (is_eff) { rec.n_eff += 1.0; rec.last_eff_obs_ns = ts; }
        if (cl.void_ratio > 0.0 && ts > rec.last_void_ns) {
            rec.void_frames += 1;
            rec.last_void_ns = ts;
        }
        const MotionEstimate est = estimate_observable_cluster_motion(
            rec.anchor_pts, cl.icp_pts, rec.has_origin ? rec.anchor_origin : nullptr, cfg_);
        bool prev_static = false;
        if (is_eff && rec.lifecycle == Lifecycle::Moving) {
            const MotionEstimate ep = estimate_observable_cluster_motion(
                rec.prev_eff_pts, cl.icp_pts, rec.has_origin ? rec.prev_eff_origin : nullptr, cfg_);
            prev_static = (ep.verdict == MotionVerdict::ObservableStatic);
        }

        if (est.verdict == MotionVerdict::ObservableMoving && dt_anchor > 1e-3) {
            const double disp = std::sqrt(est.delta_obs[0] * est.delta_obs[0] + est.delta_obs[1] * est.delta_obs[1] + est.delta_obs[2] * est.delta_obs[2]);
            if (disp / dt_anchor <= cfg_.max_speed_mps) {
                const std::array<double, 3> ud = {est.delta_obs[0] / std::max(disp, 1e-9), est.delta_obs[1] / std::max(disp, 1e-9), est.delta_obs[2] / std::max(disp, 1e-9)};
                if (rec.recent_motion.size() >= 3) rec.recent_motion.pop_front();
                rec.recent_motion.push_back({true, ud});
                rec.motion_frames += 1;
                rec.static_streak = 0;
                for (int i = 0; i < 3; ++i)
                    rec.velocity[i] = 0.5 * rec.velocity[i] + 0.5 * (est.delta_obs[i] / dt_anchor);
                int aligned = 0;
                for (const auto &rm : rec.recent_motion) {
                    if (rm.first && (rm.second[0] * ud[0] + rm.second[1] * ud[1] + rm.second[2] * ud[2]) >= cfg_.min_motion_cos)
                        ++aligned;
                }
                if (aligned >= cfg_.confirm_min_motion_obs && rec.void_frames >= cfg_.confirm_min_void_frames) {
                    rec.lifecycle = Lifecycle::Moving;
                    rec.ever_confirmed_moving = true;
                }
                rec.anchor_pts = detail::subsample_pts(cl.icp_pts, cfg_.max_anchor_points);
                if (orig) { for (int i = 0; i < 3; ++i) rec.anchor_origin[i] = orig[i]; }
                rec.anchor_stamp_ns = ts;
            }
        } else if (est.verdict == MotionVerdict::ObservableStatic || prev_static) {
            if (rec.recent_motion.size() >= 3) rec.recent_motion.pop_front();
            rec.recent_motion.push_back({false, {0.0, 0.0, 0.0}});
            if (is_eff) rec.static_streak += 1;
            if (rec.lifecycle == Lifecycle::Moving && rec.static_streak >= cfg_.stop_static_streak) {
                rec.lifecycle = Lifecycle::Stopped;
                rec.velocity[0] = rec.velocity[1] = rec.velocity[2] = 0.0;
                rec.anchor_pts = detail::subsample_pts(cl.icp_pts, cfg_.max_anchor_points);
                if (orig) { for (int i = 0; i < 3; ++i) rec.anchor_origin[i] = orig[i]; }
                rec.anchor_stamp_ns = ts;
            } else if (rec.lifecycle == Lifecycle::Suspect && rec.static_streak >= cfg_.exit_static_streak && cl.void_ratio == 0.0) {
                suppress_.push_back({{rec.center[0], rec.center[1], rec.center[2]}, ts});
                active_.erase(rec.track_id);
                return;
            }
        } else if (rec.lifecycle == Lifecycle::Suspect && rec.n_eff >= cfg_.suspect_budget_n_eff) {
            suppress_.push_back({{rec.center[0], rec.center[1], rec.center[2]}, ts});
            active_.erase(rec.track_id);
            return;
        }

        if (is_eff) {
            rec.prev_eff_pts = detail::subsample_pts(cl.icp_pts, cfg_.max_anchor_points);
            if (orig) { for (int i = 0; i < 3; ++i) rec.prev_eff_origin[i] = orig[i]; }
        }
        if (rec.lifecycle == Lifecycle::Coasting)
            rec.lifecycle = rec.ever_confirmed_moving ? Lifecycle::Stopped : Lifecycle::Suspect;
        rec.has_coast = false;
        for (int i = 0; i < 3; ++i) {
            rec.center[i] = cl.center[i];
            rec.extent_xyz[i] = 0.7 * rec.extent_xyz[i] + 0.3 * cl.extent_xyz[i];
        }
        rec.last_stamp_ns = ts;
        rec.last_seen_ns = ts;
        rec.cov_pos_trace = std::max(0.05, rec.cov_pos_trace * 0.5);
    }

    ShadowConfig cfg_;
    std::map<int32_t, TrackRec> active_;
    std::map<int32_t, DormantRec> dormant_;
    std::vector<SuppressZone> suppress_;
    int32_t next_id_ = 1;
};

} // namespace midterm_shadow
