#pragma once

#include "spherical_occupancy_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <vector>

namespace midterm_track {

struct TrackerConfig {
    bool enabled = true;
    bool read_only = true;
    int min_cluster_points = 6;
    double max_mahalanobis = 9.0;
    double size_weight = 0.5;
    int confirm_hits = 3;
    double min_cumulative_disp_m = 0.35;
    int max_coast_frames = 3;
    int icp_max_iters = 8;
    double icp_trim_ratio = 0.8;
    int icp_max_points = 48;
    double stationary_speed_thresh = 0.15;
    double stationary_handoff_s = 5.0;
};

struct DynamicTrackSnapshotC {
    int32_t track_id = 0;
    int64_t stamp_ns = 0;
    double center_odom[3] = {0.0, 0.0, 0.0};
    double velocity_odom[3] = {0.0, 0.0, 0.0};
    double extent_xyz[3] = {0.15, 0.15, 0.15};
    double confidence = 0.0;
};

namespace detail {

// 定长方阵 Cholesky 分解（返回是否正定与对数行列式）。
template <int N>
inline bool cholesky_decomp(const double A[N][N], double L[N][N], double &logdet_out) {
    logdet_out = 0.0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) L[i][j] = 0.0;
    }
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            if (i == j) {
                if (!(s > 1e-18) || !std::isfinite(s))
                    return false;
                L[i][i] = std::sqrt(s);
                logdet_out += 2.0 * std::log(L[i][i]);
            } else {
                L[i][j] = s / L[j][j];
            }
        }
    }
    return true;
}

template <int N>
inline void cholesky_solve(const double L[N][N], const double b[N], double x[N]) {
    double y[N]{};
    for (int i = 0; i < N; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }
    for (int i = N - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < N; ++k) s -= L[k][i] * x[k];
        x[i] = s / L[i][i];
    }
}

// 精确矩形匈牙利算法（返回行 i 匹配到的列下标，未匹配为 -1）。
inline std::vector<int> hungarian_assign(const std::vector<double> &cost, int n_rows, int n_cols) {
    std::vector<int> result(static_cast<size_t>(n_rows), -1);
    if (n_rows <= 0 || n_cols <= 0)
        return result;

    const bool transposed = (n_rows > n_cols);
    const int n = transposed ? n_cols : n_rows;
    const int m = transposed ? n_rows : n_cols;

    auto get_cost = [&](int r1, int c1) -> double {
        const int ri = transposed ? (c1 - 1) : (r1 - 1);
        const int ci = transposed ? (r1 - 1) : (c1 - 1);
        return cost[static_cast<size_t>(ri) * static_cast<size_t>(n_cols) + static_cast<size_t>(ci)];
    };

    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> u(static_cast<size_t>(n) + 1, 0.0);
    std::vector<double> v(static_cast<size_t>(m) + 1, 0.0);
    std::vector<int> p(static_cast<size_t>(m) + 1, 0);
    std::vector<int> way(static_cast<size_t>(m) + 1, 0);

    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(static_cast<size_t>(m) + 1, inf);
        std::vector<uint8_t> used(static_cast<size_t>(m) + 1, 0);
        do {
            used[j0] = 1;
            const int i0 = p[j0];
            double delta = inf;
            int j1 = 0;
            for (int j = 1; j <= m; ++j) {
                if (!used[j]) {
                    const double cur = get_cost(i0, j) - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for (int j = 0; j <= m; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            const int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    for (int j = 1; j <= m; ++j) {
        if (p[j] <= 0) continue;
        if (!transposed)
            result[static_cast<size_t>(p[j] - 1)] = j - 1;
        else
            result[static_cast<size_t>(j - 1)] = p[j] - 1;
    }
    return result;
}

// 轻量 trimmed 平移 ICP（<= 48 点，暴力最近邻零建树开销）。
inline bool estimate_velocity_icp(const std::vector<double> &prev_pts,
                                  const std::vector<double> &curr_pts,
                                  double dt_s,
                                  const double init_delta[3],
                                  int max_iters,
                                  double trim_ratio,
                                  double out_vel[3],
                                  double &out_rmse) {
    out_vel[0] = out_vel[1] = out_vel[2] = 0.0;
    out_rmse = std::numeric_limits<double>::infinity();
    const size_t n_prev = prev_pts.size() / 3;
    const size_t n_curr = curr_pts.size() / 3;
    if (n_prev < 3 || n_curr < 3 || !std::isfinite(dt_s) || dt_s <= 1e-6)
        return false;

    double delta[3] = {init_delta[0], init_delta[1], init_delta[2]};
    const double keep_ratio = std::max(0.2, std::min(1.0, trim_ratio));
    const size_t k_keep = std::min(n_prev, std::max<size_t>(3, static_cast<size_t>(std::ceil(static_cast<double>(n_prev) * keep_ratio))));
    std::vector<double> d2_buf(n_prev);
    std::vector<size_t> nn_buf(n_prev);
    std::vector<size_t> order(n_prev);

    const int iters = std::max(1, max_iters);
    for (int it = 0; it < iters; ++it) {
        for (size_t i = 0; i < n_prev; ++i) {
            const double sx = prev_pts[3 * i] + delta[0];
            const double sy = prev_pts[3 * i + 1] + delta[1];
            const double sz = prev_pts[3 * i + 2] + delta[2];
            double best_d2 = std::numeric_limits<double>::infinity();
            size_t best_j = 0;
            for (size_t j = 0; j < n_curr; ++j) {
                const double dx = curr_pts[3 * j] - sx;
                const double dy = curr_pts[3 * j + 1] - sy;
                const double dz = curr_pts[3 * j + 2] - sz;
                const double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_j = j;
                }
            }
            d2_buf[i] = best_d2;
            nn_buf[i] = best_j;
            order[i] = i;
        }
        if (k_keep < n_prev) {
            std::nth_element(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k_keep), order.end(),
                             [&](size_t a, size_t b) { return d2_buf[a] < d2_buf[b]; });
        }
        double step[3] = {0.0, 0.0, 0.0};
        double sum_d2 = 0.0;
        for (size_t m = 0; m < k_keep; ++m) {
            const size_t i = order[m];
            const size_t j = nn_buf[i];
            step[0] += curr_pts[3 * j] - (prev_pts[3 * i] + delta[0]);
            step[1] += curr_pts[3 * j + 1] - (prev_pts[3 * i + 1] + delta[1]);
            step[2] += curr_pts[3 * j + 2] - (prev_pts[3 * i + 2] + delta[2]);
            sum_d2 += d2_buf[i];
        }
        const double inv_k = 1.0 / static_cast<double>(k_keep);
        step[0] *= inv_k; step[1] *= inv_k; step[2] *= inv_k;
        delta[0] += step[0]; delta[1] += step[1]; delta[2] += step[2];
        out_rmse = std::sqrt(sum_d2 * inv_k);
        if (std::sqrt(step[0] * step[0] + step[1] * step[1] + step[2] * step[2]) < 1e-4)
            break;
    }
    const double inv_dt = 1.0 / dt_s;
    out_vel[0] = delta[0] * inv_dt;
    out_vel[1] = delta[1] * inv_dt;
    out_vel[2] = delta[2] * inv_dt;
    return true;
}

} // namespace detail

// 双模型（CV + CTRV）交互多模型滤波，严格镜像 Python IMMTrackFilter。
class IMMTrackFilterC {
  public:
    explicit IMMTrackFilterC(const double init_pos[3]) {
        const double cov_diag[6] = {0.08 * 0.08, 0.08 * 0.08, 0.08 * 0.08, 100.0, 100.0, 4.0};
        for (int m = 0; m < 2; ++m) {
            for (int i = 0; i < 6; ++i) {
                x_[m][i] = (i < 3) ? init_pos[i] : 0.0;
                for (int j = 0; j < 6; ++j) P_[m][i][j] = (i == j) ? cov_diag[i] : 0.0;
            }
        }
        mu_[0] = 0.5; mu_[1] = 0.5;
        yaw_rate_ = 0.0;
        has_prev_yaw_ = false;
        prev_yaw_ = 0.0;
    }

    void mean_state(double out[6]) const noexcept {
        for (int i = 0; i < 6; ++i)
            out[i] = mu_[0] * x_[0][i] + mu_[1] * x_[1][i];
    }

    void position(double out[3]) const noexcept {
        for (int i = 0; i < 3; ++i)
            out[i] = mu_[0] * x_[0][i] + mu_[1] * x_[1][i];
    }

    void velocity(double out[3]) const noexcept {
        for (int i = 0; i < 3; ++i)
            out[i] = mu_[0] * x_[0][i + 3] + mu_[1] * x_[1][i + 3];
    }

    void transform_frame(const double R[9], const double t[3]) noexcept {
        double R6[6][6]{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                R6[r][c] = R[3 * r + c];
                R6[r + 3][c + 3] = R[3 * r + c];
            }
        }
        for (int m = 0; m < 2; ++m) {
            const double px = x_[m][0], py = x_[m][1], pz = x_[m][2];
            const double vx = x_[m][3], vy = x_[m][4], vz = x_[m][5];
            x_[m][0] = R[0] * px + R[1] * py + R[2] * pz + t[0];
            x_[m][1] = R[3] * px + R[4] * py + R[5] * pz + t[1];
            x_[m][2] = R[6] * px + R[7] * py + R[8] * pz + t[2];
            x_[m][3] = R[0] * vx + R[1] * vy + R[2] * vz;
            x_[m][4] = R[3] * vx + R[4] * vy + R[5] * vz;
            x_[m][5] = R[6] * vx + R[7] * vy + R[8] * vz;

            double tmp[6][6]{};
            double pn[6][6]{};
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 6; ++j)
                    for (int k = 0; k < 6; ++k) tmp[i][j] += R6[i][k] * P_[m][k][j];
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 6; ++j)
                    for (int k = 0; k < 6; ++k) pn[i][j] += tmp[i][k] * R6[j][k];
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 6; ++j) P_[m][i][j] = pn[i][j];
        }
        if (has_prev_yaw_) {
            const double cy = std::cos(prev_yaw_);
            const double sy = std::sin(prev_yaw_);
            const double rx = R[0] * cy + R[1] * sy;
            const double ry = R[3] * cy + R[4] * sy;
            prev_yaw_ = std::atan2(ry, rx);
        }
    }

    void predict(double dt) {
        if (!std::isfinite(dt) || dt <= 1e-6)
            return;
        static constexpr double kPI[2][2] = {{0.90, 0.10}, {0.15, 0.85}};
        double c_bar[2] = {
            std::max(1e-9, kPI[0][0] * mu_[0] + kPI[1][0] * mu_[1]),
            std::max(1e-9, kPI[0][1] * mu_[0] + kPI[1][1] * mu_[1]),
        };
        double x_mix[2][6]{};
        double P_mix[2][6][6]{};
        for (int j = 0; j < 2; ++j) {
            const double w0 = (kPI[0][j] * mu_[0]) / c_bar[j];
            const double w1 = (kPI[1][j] * mu_[1]) / c_bar[j];
            const double w[2] = {w0, w1};
            for (int a = 0; a < 6; ++a)
                x_mix[j][a] = w0 * x_[0][a] + w1 * x_[1][a];
            for (int i = 0; i < 2; ++i) {
                double d[6];
                for (int a = 0; a < 6; ++a) d[a] = x_[i][a] - x_mix[j][a];
                for (int a = 0; a < 6; ++a)
                    for (int b = 0; b < 6; ++b)
                        P_mix[j][a][b] += w[i] * (P_[i][a][b] + d[a] * d[b]);
            }
        }

        // CV 模型预测。
        double F_cv[6][6]{};
        for (int i = 0; i < 6; ++i) F_cv[i][i] = 1.0;
        F_cv[0][3] = dt; F_cv[1][4] = dt; F_cv[2][5] = dt;
        const double q_cv_p = 0.08 * dt * dt;
        const double q_cv_v = 0.45 * dt;
        const double Q_cv[6] = {q_cv_p, q_cv_p, 0.5 * q_cv_p, q_cv_v, q_cv_v, 0.25 * q_cv_v};
        apply_linear_pred(0, F_cv, x_mix[0], P_mix[0], Q_cv);
        for (int i = 0; i < 3; ++i) x_[0][i] = x_mix[0][i] + dt * x_mix[0][i + 3];
        for (int i = 3; i < 6; ++i) x_[0][i] = x_mix[0][i];

        // CTRV 模型预测。
        double F_ct[6][6]{};
        double x_ct[6]{};
        ctrv_step(x_mix[1], dt, x_ct, F_ct);
        const double q_ct_p = 0.12 * dt * dt;
        const double q_ct_v = 1.6 * dt;
        const double Q_ct[6] = {q_ct_p, q_ct_p, 0.5 * q_ct_p, q_ct_v, q_ct_v, 0.3 * q_ct_v};
        apply_linear_pred(1, F_ct, x_mix[1], P_mix[1], Q_ct);
        for (int i = 0; i < 6; ++i) x_[1][i] = x_ct[i];

        const double sum_c = c_bar[0] + c_bar[1];
        mu_[0] = c_bar[0] / sum_c;
        mu_[1] = c_bar[1] / sum_c;
    }

    double mahalanobis_distance(const double pos[3]) const noexcept {
        double mean[6];
        mean_state(mean);
        double S[3][3]{};
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                S[a][b] = (a == b ? 0.12 * 0.12 : 0.0);
        for (int m = 0; m < 2; ++m) {
            double d[3] = {x_[m][0] - mean[0], x_[m][1] - mean[1], x_[m][2] - mean[2]};
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    S[a][b] += mu_[m] * (P_[m][a][b] + d[a] * d[b]);
        }
        double L[3][3], logdet = 0.0;
        if (!detail::cholesky_decomp<3>(S, L, logdet))
            return std::numeric_limits<double>::infinity();
        const double y[3] = {pos[0] - mean[0], pos[1] - mean[1], pos[2] - mean[2]};
        double inv_y[3]{};
        detail::cholesky_solve<3>(L, y, inv_y);
        const double d2 = y[0] * inv_y[0] + y[1] * inv_y[1] + y[2] * inv_y[2];
        return std::sqrt(std::max(0.0, d2));
    }

    void update(const double pos[3], double dt_s, const double *vel_obs_opt, double vel_std = 0.25) {
        static constexpr double kTwoPiLog = 1.8378770664093453; // ln(2*pi)
        double lik[2] = {1e-12, 1e-12};
        const bool has_vel = (vel_obs_opt != nullptr);

        for (int m = 0; m < 2; ++m) {
            if (!has_vel) {
                double y[3] = {pos[0] - x_[m][0], pos[1] - x_[m][1], pos[2] - x_[m][2]};
                double S[3][3]{};
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b)
                        S[a][b] = P_[m][a][b] + (a == b ? 0.12 * 0.12 : 0.0);
                double L[3][3], logdet = 0.0;
                if (!detail::cholesky_decomp<3>(S, L, logdet))
                    continue;
                double inv_Sy[3]{};
                detail::cholesky_solve<3>(L, y, inv_Sy);
                const double m2 = y[0] * inv_Sy[0] + y[1] * inv_Sy[1] + y[2] * inv_Sy[2];
                const double log_l = -0.5 * (m2 + logdet + 3.0 * kTwoPiLog);
                lik[m] = std::max(std::exp(std::max(log_l, -60.0)), 1e-12);

                double K[6][3]{};
                for (int i = 0; i < 6; ++i) {
                    const double rhs[3] = {P_[m][0][i], P_[m][1][i], P_[m][2][i]};
                    double col[3]{};
                    detail::cholesky_solve<3>(L, rhs, col);
                    K[i][0] = col[0]; K[i][1] = col[1]; K[i][2] = col[2];
                }
                for (int i = 0; i < 6; ++i)
                    x_[m][i] += K[i][0] * y[0] + K[i][1] * y[1] + K[i][2] * y[2];

                double I_KH[6][6]{};
                for (int i = 0; i < 6; ++i) {
                    I_KH[i][i] = 1.0;
                    for (int c = 0; c < 3; ++c) I_KH[i][c] -= K[i][c];
                }
                double tmp[6][6]{};
                double pn[6][6]{};
                for (int i = 0; i < 6; ++i)
                    for (int j = 0; j < 6; ++j)
                        for (int k = 0; k < 6; ++k) tmp[i][j] += I_KH[i][k] * P_[m][k][j];
                for (int i = 0; i < 6; ++i)
                    for (int j = 0; j < 6; ++j) {
                        double s = 0.0;
                        for (int k = 0; k < 6; ++k) s += tmp[i][k] * I_KH[j][k];
                        for (int c = 0; c < 3; ++c) s += K[i][c] * (0.12 * 0.12) * K[j][c];
                        pn[i][j] = s;
                    }
                for (int i = 0; i < 6; ++i)
                    for (int j = 0; j < 6; ++j) P_[m][i][j] = pn[i][j];
            } else {
                const double r_diag[6] = {
                    0.12 * 0.12, 0.12 * 0.12, 0.12 * 0.12,
                    vel_std * vel_std, vel_std * vel_std, vel_std * vel_std,
                };
                const double y[6] = {
                    pos[0] - x_[m][0], pos[1] - x_[m][1], pos[2] - x_[m][2],
                    vel_obs_opt[0] - x_[m][3], vel_obs_opt[1] - x_[m][4], vel_obs_opt[2] - x_[m][5],
                };
                double S[6][6]{};
                for (int a = 0; a < 6; ++a)
                    for (int b = 0; b < 6; ++b)
                        S[a][b] = P_[m][a][b] + (a == b ? r_diag[a] : 0.0);
                double L[6][6], logdet = 0.0;
                if (!detail::cholesky_decomp<6>(S, L, logdet))
                    continue;
                double inv_Sy[6]{};
                detail::cholesky_solve<6>(L, y, inv_Sy);
                double m2 = 0.0;
                for (int i = 0; i < 6; ++i) m2 += y[i] * inv_Sy[i];
                const double log_l = -0.5 * (m2 + logdet + 6.0 * kTwoPiLog);
                lik[m] = std::max(std::exp(std::max(log_l, -60.0)), 1e-12);

                double K[6][6]{};
                for (int i = 0; i < 6; ++i) {
                    double rhs[6];
                    for (int r = 0; r < 6; ++r) rhs[r] = P_[m][r][i];
                    double col[6]{};
                    detail::cholesky_solve<6>(L, rhs, col);
                    for (int r = 0; r < 6; ++r) K[i][r] = col[r];
                }
                for (int i = 0; i < 6; ++i)
                    for (int c = 0; c < 6; ++c) x_[m][i] += K[i][c] * y[c];

                double I_KH[6][6]{};
                for (int i = 0; i < 6; ++i)
                    for (int j = 0; j < 6; ++j)
                        I_KH[i][j] = (i == j ? 1.0 : 0.0) - K[i][j];
                double tmp[6][6]{};
                double pn[6][6]{};
                for (int i = 0; i < 6; ++i)
                    for (int j = 0; j < 6; ++j)
                        for (int k = 0; k < 6; ++k) tmp[i][j] += I_KH[i][k] * P_[m][k][j];
                for (int i = 0; i < 6; ++i)
                    for (int j = 0; j < 6; ++j) {
                        double s = 0.0;
                        for (int k = 0; k < 6; ++k) s += tmp[i][k] * I_KH[j][k];
                        for (int c = 0; c < 6; ++c) s += K[i][c] * r_diag[c] * K[j][c];
                        pn[i][j] = s;
                    }
                for (int i = 0; i < 6; ++i)
                    for (int j = 0; j < 6; ++j) P_[m][i][j] = pn[i][j];
            }
        }

        const double w0 = mu_[0] * lik[0];
        const double w1 = mu_[1] * lik[1];
        const double total = w0 + w1;
        if (total > 0.0 && std::isfinite(total)) {
            mu_[0] = w0 / total;
            mu_[1] = w1 / total;
        }

        double vel[3];
        velocity(vel);
        const double speed_xy = std::hypot(vel[0], vel[1]);
        if (speed_xy > 0.4 && dt_s > 1e-4) {
            const double yaw = std::atan2(vel[1], vel[0]);
            if (has_prev_yaw_) {
                const double dyaw = std::atan2(std::sin(yaw - prev_yaw_), std::cos(yaw - prev_yaw_));
                const double inst_w = std::max(-2.5, std::min(2.5, dyaw / dt_s));
                yaw_rate_ = 0.55 * inst_w + 0.45 * yaw_rate_;
            }
            prev_yaw_ = yaw;
            has_prev_yaw_ = true;
        } else {
            yaw_rate_ *= 0.8;
        }
    }

  private:
    void apply_linear_pred(int m, const double F[6][6], const double /*xm*/[6],
                           const double Pm[6][6], const double Q_diag[6]) noexcept {
        double tmp[6][6]{};
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                for (int k = 0; k < 6; ++k) tmp[i][j] += F[i][k] * Pm[k][j];
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j) {
                double s = (i == j ? Q_diag[i] : 0.0);
                for (int k = 0; k < 6; ++k) s += tmp[i][k] * F[j][k];
                P_[m][i][j] = s;
            }
    }

    void ctrv_step(const double x[6], double dt, double x_next[6], double F[6][6]) const noexcept {
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j) F[i][j] = (i == j ? 1.0 : 0.0);
        const double px = x[0], py = x[1], pz = x[2], vx = x[3], vy = x[4], vz = x[5];
        if (std::abs(yaw_rate_ * dt) < 1e-4) {
            x_next[0] = px + vx * dt; x_next[1] = py + vy * dt; x_next[2] = pz + vz * dt;
            x_next[3] = vx; x_next[4] = vy; x_next[5] = vz;
            F[0][3] = dt; F[1][4] = dt; F[2][5] = dt;
            return;
        }
        const double s = std::sin(yaw_rate_ * dt);
        const double c = std::cos(yaw_rate_ * dt);
        const double inv_w = 1.0 / yaw_rate_;
        x_next[0] = px + inv_w * (s * vx - (1.0 - c) * vy);
        x_next[1] = py + inv_w * ((1.0 - c) * vx + s * vy);
        x_next[2] = pz + vz * dt;
        x_next[3] = c * vx - s * vy;
        x_next[4] = s * vx + c * vy;
        x_next[5] = vz;
        F[0][3] = s * inv_w; F[0][4] = -(1.0 - c) * inv_w;
        F[1][3] = (1.0 - c) * inv_w; F[1][4] = s * inv_w;
        F[2][5] = dt;
        F[3][3] = c; F[3][4] = -s;
        F[4][3] = s; F[4][4] = c;
    }

    double x_[2][6]{};
    double P_[2][6][6]{};
    double mu_[2] = {0.5, 0.5};
    double yaw_rate_ = 0.0;
    bool has_prev_yaw_ = false;
    double prev_yaw_ = 0.0;
};

// 只读中端动态目标跟踪器（匈牙利关联 + IMM + trimmed ICP，严格不反写静态点）。
class MidtermDynamicTrackerCore {
  public:
    explicit MidtermDynamicTrackerCore(const TrackerConfig &cfg = TrackerConfig{}) : cfg_(cfg) {}

    const TrackerConfig &config() const noexcept { return cfg_; }

    void reset() {
        tracks_.clear();
        next_track_id_ = 1;
    }

    std::vector<DynamicTrackSnapshotC> update_from_clusters(
        const std::vector<midterm_occ::DynamicClusterC> &clusters_in,
        int64_t stamp_ns,
        const double *R_curr_prev = nullptr,
        const double *t_curr_prev = nullptr) {
        if (!cfg_.enabled)
            return {};

        // 自车运动补偿：把上一帧轨迹状态与参考点云旋转平移至当前帧坐标系。
        if (R_curr_prev && t_curr_prev && !tracks_.empty()) {
            for (auto &kv : tracks_) {
                TrackRec &rec = kv.second;
                rec.imm.transform_frame(R_curr_prev, t_curr_prev);
                const double bx = rec.birth_center[0], by = rec.birth_center[1], bz = rec.birth_center[2];
                rec.birth_center[0] = R_curr_prev[0] * bx + R_curr_prev[1] * by + R_curr_prev[2] * bz + t_curr_prev[0];
                rec.birth_center[1] = R_curr_prev[3] * bx + R_curr_prev[4] * by + R_curr_prev[5] * bz + t_curr_prev[1];
                rec.birth_center[2] = R_curr_prev[6] * bx + R_curr_prev[7] * by + R_curr_prev[8] * bz + t_curr_prev[2];
                const size_t np = rec.prev_pts.size() / 3;
                for (size_t i = 0; i < np; ++i) {
                    const double px = rec.prev_pts[3 * i];
                    const double py = rec.prev_pts[3 * i + 1];
                    const double pz = rec.prev_pts[3 * i + 2];
                    rec.prev_pts[3 * i] = R_curr_prev[0] * px + R_curr_prev[1] * py + R_curr_prev[2] * pz + t_curr_prev[0];
                    rec.prev_pts[3 * i + 1] = R_curr_prev[3] * px + R_curr_prev[4] * py + R_curr_prev[5] * pz + t_curr_prev[1];
                    rec.prev_pts[3 * i + 2] = R_curr_prev[6] * px + R_curr_prev[7] * py + R_curr_prev[8] * pz + t_curr_prev[2];
                }
            }
        }

        std::vector<const midterm_occ::DynamicClusterC *> clusters;
        clusters.reserve(clusters_in.size());
        for (const auto &c : clusters_in) {
            if (c.point_count >= cfg_.min_cluster_points)
                clusters.push_back(&c);
        }

        // 预测全部既有轨迹到当前时刻。
        std::vector<int32_t> track_ids;
        track_ids.reserve(tracks_.size());
        for (auto &kv : tracks_) {
            track_ids.push_back(kv.first);
            const double dt_s = static_cast<double>(stamp_ns - kv.second.last_stamp_ns) * 1e-9;
            if (dt_s > 0.0)
                kv.second.imm.predict(dt_s);
        }

        std::vector<uint8_t> matched_t(track_ids.size(), 0);
        std::vector<uint8_t> matched_c(clusters.size(), 0);
        constexpr double kUnmatched = 1e6;

        if (!track_ids.empty() && !clusters.empty()) {
            const int nt = static_cast<int>(track_ids.size());
            const int nc = static_cast<int>(clusters.size());
            std::vector<double> cost(static_cast<size_t>(nt) * static_cast<size_t>(nc), kUnmatched);
            for (int ti = 0; ti < nt; ++ti) {
                const TrackRec &rec = tracks_.at(track_ids[ti]);
                const double norm_ext = std::max(0.5, std::sqrt(rec.extent[0] * rec.extent[0] +
                                                                rec.extent[1] * rec.extent[1] +
                                                                rec.extent[2] * rec.extent[2]));
                for (int ci = 0; ci < nc; ++ci) {
                    const auto &cl = *clusters[ci];
                    const double m_dist = rec.imm.mahalanobis_distance(cl.center);
                    if (m_dist > cfg_.max_mahalanobis)
                        continue;
                    const double dx = rec.extent[0] - cl.extent_xyz[0];
                    const double dy = rec.extent[1] - cl.extent_xyz[1];
                    const double dz = rec.extent[2] - cl.extent_xyz[2];
                    const double size_diff = std::sqrt(dx * dx + dy * dy + dz * dz) / norm_ext;
                    cost[static_cast<size_t>(ti) * static_cast<size_t>(nc) + static_cast<size_t>(ci)] =
                        m_dist + cfg_.size_weight * size_diff;
                }
            }
            const auto assign = detail::hungarian_assign(cost, nt, nc);
            for (int ti = 0; ti < nt; ++ti) {
                const int ci = assign[ti];
                if (ci < 0 || cost[static_cast<size_t>(ti) * static_cast<size_t>(nc) + static_cast<size_t>(ci)] >= kUnmatched * 0.5)
                    continue;
                TrackRec &rec = tracks_.at(track_ids[ti]);
                const auto &cl = *clusters[ci];
                const double dt_s = std::max(0.0, static_cast<double>(stamp_ns - rec.last_stamp_ns) * 1e-9);
                double prev_vel[3];
                rec.imm.velocity(prev_vel);
                double init_delta[3];
                if (rec.hits >= 2 && dt_s > 0.0) {
                    init_delta[0] = prev_vel[0] * dt_s;
                    init_delta[1] = prev_vel[1] * dt_s;
                    init_delta[2] = prev_vel[2] * dt_s;
                } else {
                    init_delta[0] = cl.center[0] - rec.last_center[0];
                    init_delta[1] = cl.center[1] - rec.last_center[1];
                    init_delta[2] = cl.center[2] - rec.last_center[2];
                }
                double v_icp[3]{};
                double rmse = std::numeric_limits<double>::infinity();
                const double *vel_obs_ptr = nullptr;
                if (dt_s > 1e-4 && rec.prev_pts.size() >= 9 && cl.icp_pts.size() >= 9) {
                    if (detail::estimate_velocity_icp(rec.prev_pts, cl.icp_pts, dt_s, init_delta,
                                                      cfg_.icp_max_iters, cfg_.icp_trim_ratio, v_icp, rmse)) {
                        const double spd = std::sqrt(v_icp[0] * v_icp[0] + v_icp[1] * v_icp[1] + v_icp[2] * v_icp[2]);
                        if (std::isfinite(rmse) && rmse < 0.8 && spd <= 35.0)
                            vel_obs_ptr = v_icp;
                    }
                }
                rec.imm.update(cl.center, dt_s, vel_obs_ptr, 0.25);
                rec.prev_pts = cl.icp_pts;
                rec.last_center[0] = cl.center[0];
                rec.last_center[1] = cl.center[1];
                rec.last_center[2] = cl.center[2];
                for (int d = 0; d < 3; ++d)
                    rec.extent[d] = 0.7 * rec.extent[d] + 0.3 * cl.extent_xyz[d];
                rec.last_stamp_ns = stamp_ns;
                rec.hits += 1;
                rec.coast_frames = 0;
                const double dx = cl.center[0] - rec.birth_center[0];
                const double dy = cl.center[1] - rec.birth_center[1];
                const double dz = cl.center[2] - rec.birth_center[2];
                rec.cumulative_disp_m = std::max(rec.cumulative_disp_m, std::sqrt(dx * dx + dy * dy + dz * dz));
                if (rec.hits >= cfg_.confirm_hits && rec.cumulative_disp_m >= cfg_.min_cumulative_disp_m)
                    rec.confirmed = true;

                double cur_vel[3];
                rec.imm.velocity(cur_vel);
                const double speed = std::sqrt(cur_vel[0] * cur_vel[0] + cur_vel[1] * cur_vel[1] + cur_vel[2] * cur_vel[2]);
                if (speed < cfg_.stationary_speed_thresh) {
                    if (!rec.has_stationary_since) {
                        rec.has_stationary_since = true;
                        rec.stationary_since_ns = stamp_ns;
                    } else if (static_cast<double>(stamp_ns - rec.stationary_since_ns) * 1e-9 >= cfg_.stationary_handoff_s) {
                        rec.handoff_to_backend_4d = true;
                    }
                } else {
                    rec.has_stationary_since = false;
                    rec.handoff_to_backend_4d = false;
                }
                matched_t[ti] = 1;
                matched_c[ci] = 1;
            }
        }

        // 未匹配旧轨迹滑行或淘汰。
        for (size_t ti = 0; ti < track_ids.size(); ++ti) {
            if (matched_t[ti]) continue;
            auto it = tracks_.find(track_ids[ti]);
            if (it == tracks_.end()) continue;
            it->second.coast_frames += 1;
            if (it->second.coast_frames > cfg_.max_coast_frames)
                tracks_.erase(it);
        }

        // 未匹配新簇创建候选轨迹。
        for (size_t ci = 0; ci < clusters.size(); ++ci) {
            if (matched_c[ci]) continue;
            const auto &cl = *clusters[ci];
            const int32_t tid = next_track_id_++;
            TrackRec rec(cl.center);
            rec.track_id = tid;
            for (int d = 0; d < 3; ++d) {
                rec.extent[d] = cl.extent_xyz[d];
                rec.birth_center[d] = cl.center[d];
                rec.last_center[d] = cl.center[d];
            }
            rec.prev_pts = cl.icp_pts;
            rec.last_stamp_ns = stamp_ns;
            rec.confirmed = (cfg_.confirm_hits <= 1 && cfg_.min_cumulative_disp_m <= 0.0);
            tracks_.emplace(tid, std::move(rec));
        }

        return export_snapshots(stamp_ns);
    }

    std::vector<DynamicTrackSnapshotC> export_snapshots(int64_t stamp_ns) const {
        std::vector<DynamicTrackSnapshotC> out;
        for (const auto &kv : tracks_) {
            const TrackRec &rec = kv.second;
            if (!rec.confirmed || rec.handoff_to_backend_4d)
                continue;
            DynamicTrackSnapshotC snap;
            snap.track_id = rec.track_id;
            snap.stamp_ns = stamp_ns;
            rec.imm.position(snap.center_odom);
            rec.imm.velocity(snap.velocity_odom);
            for (int d = 0; d < 3; ++d) snap.extent_xyz[d] = rec.extent[d];
            snap.confidence = std::max(0.05, std::min(0.99, 0.5 + 0.1 * rec.hits - 0.15 * rec.coast_frames));
            out.push_back(snap);
        }
        return out;
    }

  private:
    struct TrackRec {
        explicit TrackRec(const double init_pos[3]) : imm(init_pos) {}
        int32_t track_id = 0;
        IMMTrackFilterC imm;
        double extent[3] = {0.15, 0.15, 0.15};
        double birth_center[3] = {0.0, 0.0, 0.0};
        double last_center[3] = {0.0, 0.0, 0.0};
        std::vector<double> prev_pts;
        int64_t last_stamp_ns = 0;
        int hits = 1;
        int coast_frames = 0;
        double cumulative_disp_m = 0.0;
        bool confirmed = false;
        bool has_stationary_since = false;
        int64_t stationary_since_ns = 0;
        bool handoff_to_backend_4d = false;
    };

    TrackerConfig cfg_;
    std::map<int32_t, TrackRec> tracks_;
    int32_t next_track_id_ = 1;
};

} // namespace midterm_track
