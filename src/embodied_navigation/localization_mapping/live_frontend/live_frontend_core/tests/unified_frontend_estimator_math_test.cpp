// 统一前端估计器数值对拍测试：J_kappa、激光行/权重、Woodbury 与稠密 Schur、视觉行（含曝光/面扰动/金字塔）。
// 失败返回非零；成功输出含 "result":"PASS" 的 JSON 行，并打印各测试实际最大误差。
#include "unified_frontend_estimator_internal.hpp"

#include <Eigen/Eigenvalues>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace embodied_navigation::live_frontend;
using namespace embodied_navigation::live_frontend::estimator_internal;

namespace {

constexpr double kPi = 3.14159265358979323846;

StatesGroup make_state(const Eigen::Matrix3d &R, const Eigen::Vector3d &t, double a) {
    StatesGroup s;
    s.rot_end = R;
    s.pos_end = t;
    s.inv_expo_time = a;
    s.vel_end = Eigen::Vector3d(0.3, -0.2, 0.1);
    s.bias_g = Eigen::Vector3d(0.01, -0.02, 0.005);
    s.bias_a = Eigen::Vector3d(0.05, 0.02, -0.03);
    s.gravity = Eigen::Vector3d(0.1, -0.2, 9.78);
    s.cov = Eigen::Matrix<double, 19, 19>::Identity() * 0.01;
    return s;
}

SurfacePlane make_plane(const Eigen::Vector3d &n_raw, const Eigen::Vector3d &q,
                        const Eigen::Vector3d &anchor_shift) {
    SurfacePlane p;
    p.normal = n_raw.normalized();
    p.center = q;
    p.e1 = fallback_tangent_e1(p.normal);
    p.e2 = p.normal.cross(p.e1).normalized();
    p.anchor = q + anchor_shift;
    return p;
}

// 在面上生成一点：沿法向偏移 offset 控制残差大小（state 下残差恰为 offset）。
pointWithVar make_point_on_plane(const SurfacePlane &p, const StatesGroup &state, double u, double v,
                                 double offset, const Eigen::Matrix3d &cov_I) {
    const Eigen::Vector3d X = p.center + p.e1 * u + p.e2 * v + p.normal * offset;
    pointWithVar pt;
    pt.point_i = state.rot_end.transpose() * (X - state.pos_end);
    pt.point_b = pt.point_i;
    pt.cov_I = cov_I;
    return pt;
}

Eigen::Matrix3d hetero_cov(double s0, double s1, double s2, const Eigen::Vector3d &rotv) {
    const Eigen::Matrix3d A = exp_so3(rotv);
    return A * Eigen::Vector3d(s0 * s0, s1 * s1, s2 * s2).asDiagonal() * A.transpose();
}

struct DenseLidar {
    Eigen::MatrixXd H;   // (6+3S) x (6+3S)
    Eigen::VectorXd g;   // 6+3S
    double cost_raw = 0.0;
    double min_cost = 0.0; // 消去面参数后的常数项 a^T M_eff a
    Eigen::Matrix<double, 6, 6> H_eff = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> g_eff = Eigen::Matrix<double, 6, 1>::Zero();
    size_t huber_active = 0;
    size_t huber_inactive = 0;
};

// 显式稠密残差构造：满秩 Sigma_pi 用 C=H_ee+Sigma^{-1} 的 Schur 对拍。
DenseLidar dense_full_rank(const std::vector<SurfacePlane> &planes,
                           const std::vector<std::vector<pointWithVar>> &points,
                           const StatesGroup &state, double sigma_model, double huber_delta) {
    const size_t S = planes.size();
    const size_t dim = 6 + 3 * S;
    DenseLidar out;
    out.H = Eigen::MatrixXd::Zero(dim, dim);
    out.g = Eigen::VectorXd::Zero(dim);
    for (size_t j = 0; j < S; ++j) {
        const PlaneLinearization lin = make_plane_linearization(planes[j], state);
        for (const pointWithVar &pt : points[j]) {
            const LidarPointEval ev =
                eval_lidar_point(lin, pt, sigma_model, huber_delta, planes[j].extra_point_variance);
            const double w = ev.weight;
            const Eigen::Matrix<double, 1, 6> Jx = ev.J_i;
            const Eigen::RowVector3d Ap = ev.A_i;
            out.H.block<6, 6>(0, 0).noalias() += w * Jx.transpose() * Jx;
            out.H.block(0, static_cast<Eigen::Index>(6 + 3 * j), 6, 3).noalias() +=
                w * Jx.transpose() * Ap;
            out.H.block(static_cast<Eigen::Index>(6 + 3 * j), 0, 3, 6).noalias() +=
                w * Ap.transpose() * Jx;
            out.H.block(static_cast<Eigen::Index>(6 + 3 * j), static_cast<Eigen::Index>(6 + 3 * j),
                        3, 3).noalias() += w * Ap.transpose() * Ap;
            out.g.head<6>().noalias() += w * Jx.transpose() * ev.residual;
            out.g.segment<3>(static_cast<Eigen::Index>(6 + 3 * j)).noalias() +=
                w * Ap.transpose() * ev.residual;
            out.cost_raw += w * ev.residual * ev.residual;
            if (ev.huber_weight < 1.0 - 1e-12) {
                ++out.huber_active;
            } else {
                ++out.huber_inactive;
            }
        }
        out.H.block(static_cast<Eigen::Index>(6 + 3 * j), static_cast<Eigen::Index>(6 + 3 * j), 3, 3) +=
            planes[j].sigma_pi_eff.inverse();
    }
    Eigen::MatrixXd H = 0.5 * (out.H + out.H.transpose());
    const Eigen::Matrix<double, 6, 6> H_xx = H.topLeftCorner<6, 6>();
    const Eigen::MatrixXd H_xe = H.topRightCorner(6, 3 * S);
    Eigen::MatrixXd H_ee = H.bottomRightCorner(3 * S, 3 * S);
    H_ee = 0.5 * (H_ee + H_ee.transpose());
    const Eigen::Matrix<double, 6, 1> g_x = out.g.head<6>();
    const Eigen::VectorXd g_e = out.g.tail(3 * S);
    const Eigen::MatrixXd C_inv = H_ee.inverse();
    out.H_eff = H_xx - H_xe * C_inv * H_xe.transpose();
    out.H_eff = 0.5 * (out.H_eff + out.H_eff.transpose());
    out.g_eff = g_x - H_xe * C_inv * g_e;
    out.min_cost = out.cost_raw - g_e.dot(C_inv * g_e);
    return out;
}

// 秩亏/零方差 Sigma_pi：用显式 S 列参数化 eta=S*beta，beta 先验 I_r，做稠密 Schur。
DenseLidar dense_s_parameterized(const std::vector<SurfacePlane> &planes,
                                 const std::vector<std::vector<pointWithVar>> &points,
                                 const std::vector<Eigen::MatrixXd> &S_cols,
                                 const StatesGroup &state, double sigma_model, double huber_delta) {
    const size_t S = planes.size();
    std::vector<int> ranks(S, 0);
    std::vector<int> offset(S, 0);
    int total_eta = 0;
    for (size_t j = 0; j < S; ++j) {
        ranks[j] = static_cast<int>(S_cols[j].cols());
        offset[j] = total_eta;
        total_eta += ranks[j];
    }
    const size_t dim = 6 + static_cast<size_t>(total_eta);
    DenseLidar out;
    out.H = Eigen::MatrixXd::Zero(dim, dim);
    out.g = Eigen::VectorXd::Zero(dim);
    for (size_t j = 0; j < S; ++j) {
        const PlaneLinearization lin = make_plane_linearization(planes[j], state);
        const Eigen::MatrixXd &Sj = S_cols[j];
        for (const pointWithVar &pt : points[j]) {
            const LidarPointEval ev =
                eval_lidar_point(lin, pt, sigma_model, huber_delta, planes[j].extra_point_variance);
            const double w = ev.weight;
            const Eigen::Matrix<double, 1, 6> Jx = ev.J_i;
            const Eigen::RowVectorXd Jb = ev.A_i * Sj;
            out.H.block<6, 6>(0, 0).noalias() += w * Jx.transpose() * Jx;
            if (ranks[j] > 0) {
                const Eigen::Index col = 6 + offset[j];
                out.H.block(0, col, 6, ranks[j]).noalias() += w * Jx.transpose() * Jb;
                out.H.block(col, 0, ranks[j], 6).noalias() += w * Jb.transpose() * Jx;
                out.H.block(col, col, ranks[j], ranks[j]).noalias() += w * Jb.transpose() * Jb;
                out.g.segment(col, ranks[j]).noalias() += w * Jb.transpose() * ev.residual;
            }
            out.g.head<6>().noalias() += w * Jx.transpose() * ev.residual;
            out.cost_raw += w * ev.residual * ev.residual;
            if (ev.huber_weight < 1.0 - 1e-12) {
                ++out.huber_active;
            } else {
                ++out.huber_inactive;
            }
        }
        if (ranks[j] > 0) {
            const Eigen::Index col = 6 + offset[j];
            out.H.block(col, col, ranks[j], ranks[j]).diagonal().array() += 1.0;
        }
    }
    if (total_eta == 0) {
        out.H_eff = 0.5 * (out.H.topLeftCorner<6, 6>() + out.H.topLeftCorner<6, 6>().transpose());
        out.g_eff = out.g.head<6>();
        out.min_cost = out.cost_raw;
        return out;
    }
    Eigen::MatrixXd H = 0.5 * (out.H + out.H.transpose());
    const Eigen::Matrix<double, 6, 6> H_xx = H.topLeftCorner<6, 6>();
    const Eigen::MatrixXd H_xe = H.topRightCorner(6, total_eta);
    Eigen::MatrixXd H_ee = H.bottomRightCorner(total_eta, total_eta);
    H_ee = 0.5 * (H_ee + H_ee.transpose());
    const Eigen::Matrix<double, 6, 1> g_x = out.g.head<6>();
    const Eigen::VectorXd g_e = out.g.tail(total_eta);
    const Eigen::MatrixXd C_inv = H_ee.inverse();
    out.H_eff = H_xx - H_xe * C_inv * H_xe.transpose();
    out.H_eff = 0.5 * (out.H_eff + out.H_eff.transpose());
    out.g_eff = g_x - H_xe * C_inv * g_e;
    out.min_cost = out.cost_raw - g_e.dot(C_inv * g_e);
    return out;
}

struct TestContext {
    int failures = 0;
    void check(bool ok, const std::string &name, double err, double tol) {
        // 布尔语义断言与数值容差断言必须同时成立，避免 ok=false 时被静默放过。
        if (!ok || !(err <= tol) || !std::isfinite(err)) {
            ++failures;
            std::cout << "[FAIL] " << name << " err=" << std::setprecision(6) << std::scientific
                      << err << " tol=" << tol << "\n";
        }
    }
};

void test_jacobian(TestContext &tc, double &max_err) {
    const Eigen::Matrix3d R_prior = exp_so3(Eigen::Vector3d(0.4, -0.7, 0.25));
    const Eigen::Matrix3d R_k = R_prior * exp_so3(Eigen::Vector3d(0.38, -0.27, 0.51));
    StatesGroup prior = make_state(R_prior, Eigen::Vector3d(1.2, -0.4, 0.7), 0.9);
    StatesGroup xk = make_state(R_k, Eigen::Vector3d(1.3, -0.35, 0.62), 1.05);
    xk.vel_end = prior.vel_end + Eigen::Vector3d(0.02, -0.01, 0.03);
    xk.bias_g = prior.bias_g + Eigen::Vector3d(0.002, 0.001, -0.003);
    xk.bias_a = prior.bias_a + Eigen::Vector3d(-0.004, 0.006, 0.002);
    xk.gravity = prior.gravity + Eigen::Vector3d(0.03, -0.02, 0.05);
    const Mat19 J = prior_jacobian(prior, xk);
    const Vec19 r0 = state_boxminus(xk, prior);
    const double h = 1e-6;
    double err = 0.0;
    for (int j = 0; j < 19; ++j) {
        Vec19 e = Vec19::Zero();
        e(j) = h;
        const Vec19 fp = state_boxminus(apply_state_delta(xk, e), prior);
        const Vec19 fm = state_boxminus(apply_state_delta(xk, -e), prior);
        const Vec19 num = (fp - fm) / (2.0 * h);
        err = std::max(err, (num - J.col(j)).cwiseAbs().maxCoeff());
    }
    const Eigen::Vector3d theta_small(1e-7, -2e-7, 3e-7);
    StatesGroup xks = xk;
    xks.rot_end = R_prior * exp_so3(theta_small);
    const Mat19 Js = prior_jacobian(prior, xks);
    const Eigen::Matrix3d K = skew(theta_small);
    const Eigen::Matrix3d expected = Eigen::Matrix3d::Identity() + 0.5 * K +
                                    (1.0 / 12.0 + theta_small.squaredNorm() / 720.0) * K * K;
    const double small_err = (Js.topLeftCorner<3, 3>() - expected).cwiseAbs().maxCoeff();
    const double r0_err = (r0.head<3>() - log_so3(R_prior.transpose() * R_k)).cwiseAbs().maxCoeff();
    max_err = std::max(err, small_err);
    tc.check(err < 1e-6, "J_kappa_central_diff", err, 1e-6);
    tc.check(small_err < 1e-12, "J_kappa_small_angle", small_err, 1e-12);
    tc.check(r0_err < 1e-12, "state_boxminus_rotation", r0_err, 1e-12);
}

void test_lidar_row(TestContext &tc, double &max_row_err, double &max_plane_err, double &max_weight_err) {
    const Eigen::Vector3d n = Eigen::Vector3d(0.3, -0.5, 0.8).normalized();
    const SurfacePlane plane =
        make_plane(n, Eigen::Vector3d(1.1, -0.7, 2.3), Eigen::Vector3d(0.5, -0.2, 0.15));
    const StatesGroup state =
        make_state(exp_so3(Eigen::Vector3d(0.25, -0.4, 0.65)), Eigen::Vector3d(2.1, -1.3, 0.6), 1.0);
    pointWithVar pt;
    pt.point_i = Eigen::Vector3d(0.7, -0.4, 1.6);
    pt.point_b = pt.point_i;
    pt.cov_I = hetero_cov(0.02, 0.03, 0.04, Eigen::Vector3d(0.3, 0.2, -0.5));
    const double sigma_model = 0.01;
    const double huber_delta = 3.0;
    const PlaneLinearization lin = make_plane_linearization(plane, state);
    const LidarPointEval ev = eval_lidar_point(lin, pt, sigma_model, huber_delta);
    const Eigen::Vector3d p_W = state.rot_end * pt.point_i + state.pos_end;
    const double r_direct = plane.normal.dot(p_W - plane.center);
    const double r_err = std::abs(ev.residual - r_direct);
    tc.check(r_err < 1e-12, "lidar_residual_direct", r_err, 1e-12);
    const Eigen::Vector3d Rn = state.rot_end.transpose() * plane.normal;
    const double sp2_direct = Rn.dot(pt.cov_I * Rn);
    const double sp2_err = std::abs(ev.projected_var - sp2_direct);
    tc.check(sp2_err < 1e-14, "lidar_projected_var", sp2_err, 1e-14);
    const double R_ind_expected = sp2_direct + sigma_model * sigma_model;
    const double rind_err = std::abs(ev.R_ind - R_ind_expected);
    tc.check(rind_err < 1e-14, "lidar_R_ind", rind_err, 1e-14);
    const double h = 1e-6;
    double row_err = 0.0;
    for (int j = 0; j < 6; ++j) {
        Vec19 e = Vec19::Zero();
        e(j) = h;
        const double rp = eval_lidar_point(make_plane_linearization(plane, apply_state_delta(state, e)),
                                           pt, sigma_model, huber_delta).residual;
        const double rm = eval_lidar_point(make_plane_linearization(plane, apply_state_delta(state, -e)),
                                           pt, sigma_model, huber_delta).residual;
        const double num = (rp - rm) / (2.0 * h);
        row_err = std::max(row_err, std::abs(num - ev.J_i(j)));
    }
    auto residual_eta = [&](const Eigen::Vector3d &eta) {
        SurfacePlane p = plane;
        p.normal = (plane.normal + plane.e1 * eta(0) + plane.e2 * eta(1)).normalized();
        p.center = plane.center + plane.normal * eta(2);
        return eval_lidar_point(make_plane_linearization(p, state), pt, sigma_model, huber_delta).residual;
    };
    double plane_err = 0.0;
    for (int k = 0; k < 3; ++k) {
        Eigen::Vector3d eta = Eigen::Vector3d::Zero();
        eta(k) = h;
        const double num = (residual_eta(eta) - residual_eta(-eta)) / (2.0 * h);
        plane_err = std::max(plane_err, std::abs(num - ev.A_i(k)));
    }
    const double abs_r = std::abs(ev.residual);
    const double thresh3 = 3.0 * std::sqrt(R_ind_expected);
    const double expected_wrho = (abs_r <= thresh3) ? 1.0 : thresh3 / abs_r;
    double weight_err = std::abs(ev.huber_weight - expected_wrho) +
                        std::abs(ev.weight - expected_wrho / R_ind_expected);
    const LidarPointEval active = eval_lidar_point(lin, pt, sigma_model, 0.2);
    const double thresh_active = 0.2 * std::sqrt(R_ind_expected);
    const bool huber_active = std::abs(active.residual) > thresh_active;
    weight_err = std::max(weight_err,
                          std::abs(active.huber_weight - thresh_active / std::abs(active.residual)));
    const LidarPointEval inactive = eval_lidar_point(lin, pt, sigma_model, 1e3);
    weight_err = std::max(weight_err, std::abs(inactive.huber_weight - 1.0));
    tc.check(huber_active, "lidar_huber_active_branch", 0.0, 0.0);
    tc.check(row_err < 1e-6, "lidar_row_central_diff", row_err, 1e-6);
    tc.check(plane_err < 1e-6, "lidar_plane_central_diff", plane_err, 1e-6);
    tc.check(weight_err < 1e-12, "lidar_weight_formula", weight_err, 1e-12);
    max_row_err = std::max(max_row_err, row_err);
    max_plane_err = std::max(max_plane_err, plane_err);
    max_weight_err = std::max(max_weight_err, weight_err);
}

struct WoodburyCase {
    std::vector<SurfacePlane> planes;
    std::vector<std::vector<pointWithVar>> points;
    std::vector<Eigen::MatrixXd> S_cols;
};

WoodburyCase build_case(const StatesGroup &state, int mode) {
    WoodburyCase c;
    const Eigen::Vector3d normals[3] = {Eigen::Vector3d(0.3, -0.5, 0.8), Eigen::Vector3d(-0.2, 0.9, 0.35),
                                        Eigen::Vector3d(0.75, 0.2, -0.6)};
    const Eigen::Vector3d centers[3] = {Eigen::Vector3d(1.1, -0.7, 2.3), Eigen::Vector3d(-0.8, 0.9, 1.4),
                                        Eigen::Vector3d(0.6, 1.5, -0.9)};
    const double offsets[3][5] = {{0.004, -0.02, 0.03, 0.12, -0.11},
                                  {0.01, 0.15, -0.006, 0.025, -0.14},
                                  {0.003, -0.008, 0.16, -0.02, 0.04}};
    for (int j = 0; j < 3; ++j) {
        SurfacePlane p = make_plane(normals[j], centers[j], Eigen::Vector3d(0.4, -0.3, 0.2) * (j + 1));
        const Eigen::Matrix3d A = exp_so3(Eigen::Vector3d(0.4 + 0.2 * j, -0.3, 0.5 - 0.1 * j));
        Eigen::MatrixXd S;
        if (mode == 0) {
            p.sigma_pi_eff = A * Eigen::Vector3d(4e-4, 1.2e-3, 3e-4).asDiagonal() * A.transpose();
            S = sigma_pi_sqrt_columns(p.sigma_pi_eff, nullptr);
        } else if (mode == 1) {
            S.resize(3, 2);
            S.col(0) = A.col(0) * 0.02;
            S.col(1) = A.col(1) * 0.035;
            p.sigma_pi_eff = S * S.transpose();
        } else if (mode == 2) {
            S.resize(3, 1);
            S.col(0) = A.col(2) * 0.03;
            p.sigma_pi_eff = S * S.transpose();
        } else {
            S.resize(3, 0);
            p.sigma_pi_eff = Eigen::Matrix3d::Zero();
        }
        c.planes.push_back(p);
        c.S_cols.push_back(S);
        std::vector<pointWithVar> pts;
        for (int k = 0; k < 5; ++k) {
            const Eigen::Matrix3d cov = hetero_cov(0.02 + 0.003 * k, 0.025, 0.04 - 0.002 * k,
                                                   Eigen::Vector3d(0.2 * k, -0.1, 0.3));
            pts.push_back(make_point_on_plane(p, state, 0.4 * k - 0.6, 0.3 - 0.25 * k, offsets[j][k], cov));
        }
        c.points.push_back(pts);
    }
    return c;
}

void test_woodbury(TestContext &tc, double &max_woodbury_err, double &max_rank_err) {
    const StatesGroup state =
        make_state(exp_so3(Eigen::Vector3d(0.3, -0.5, 0.7)), Eigen::Vector3d(2.0, -1.0, 0.8), 1.0);
    const double sigma_model = 0.01;
    const double huber_delta = 3.0;
    {
        const WoodburyCase c = build_case(state, 0);
        const DenseLidar dense = dense_full_rank(c.planes, c.points, state, sigma_model, huber_delta);
        tc.check(dense.huber_active > 0 && dense.huber_inactive > 0, "woodbury_huber_mix", 0.0, 0.0);
        Eigen::Matrix<double, 6, 6> H_sum = Eigen::Matrix<double, 6, 6>::Zero();
        Eigen::Matrix<double, 6, 1> g_sum = Eigen::Matrix<double, 6, 1>::Zero();
        double E_sum = 0.0;
        for (size_t j = 0; j < c.planes.size(); ++j) {
            const PlaneLinearization lin = make_plane_linearization(c.planes[j], state);
            std::vector<size_t> idx;
            for (size_t k = 0; k < c.points[j].size(); ++k) {
                idx.push_back(k);
            }
            const LidarMomentResult mom = accumulate_lidar_moment(
                lin, idx, c.points[j], sigma_model, huber_delta, c.planes[j].extra_point_variance);
            const MomentCompression comp =
                compress_moment(mom.M, lin.a, lin.B, lin.F, c.planes[j].sigma_pi_eff);
            H_sum += comp.H_L;
            g_sum += comp.g_L;
            E_sum += comp.E_L;
            const std::vector<std::vector<pointWithVar>> single_pts = {c.points[j]};
            const std::vector<SurfacePlane> single_planes = {c.planes[j]};
            const DenseLidar single =
                dense_full_rank(single_planes, single_pts, state, sigma_model, huber_delta);
            const double e_h = (single.H_eff - comp.H_L).cwiseAbs().maxCoeff();
            const double e_g = (single.g_eff - comp.g_L).cwiseAbs().maxCoeff();
            const double e_c = std::abs(single.min_cost - comp.E_L);
            const double e_cost = std::abs(0.5 * single.cost_raw - mom.quadratic_cost);
            tc.check(e_h < 1e-10, "woodbury_single_H", e_h, 1e-10);
            tc.check(e_g < 1e-10, "woodbury_single_g", e_g, 1e-10);
            tc.check(e_c < 1e-10, "woodbury_single_E", e_c, 1e-10);
            tc.check(e_cost < 1e-10, "woodbury_moment_cost", e_cost, 1e-10);
            tc.check((comp.b_L + comp.g_L).cwiseAbs().maxCoeff() < 1e-14, "woodbury_b_neg_g",
                     (comp.b_L + comp.g_L).cwiseAbs().maxCoeff(), 1e-14);
            tc.check(comp.eliminated_rank == 3, "woodbury_full_rank", std::abs(comp.eliminated_rank - 3), 0.0);
            max_woodbury_err = std::max({max_woodbury_err, e_h, e_g, e_c});
        }
        const double e_multi_h = (dense.H_eff - H_sum).cwiseAbs().maxCoeff();
        const double e_multi_g = (dense.g_eff - g_sum).cwiseAbs().maxCoeff();
        const double e_multi_e = std::abs(dense.min_cost - E_sum);
        tc.check(e_multi_h < 1e-10, "woodbury_multi_H", e_multi_h, 1e-10);
        tc.check(e_multi_g < 1e-10, "woodbury_multi_g", e_multi_g, 1e-10);
        tc.check(e_multi_e < 1e-10, "woodbury_multi_E", e_multi_e, 1e-10);
        max_woodbury_err = std::max({max_woodbury_err, e_multi_h, e_multi_g, e_multi_e});
    }
    for (int mode = 1; mode <= 3; ++mode) {
        const WoodburyCase c = build_case(state, mode);
        const DenseLidar dense =
            dense_s_parameterized(c.planes, c.points, c.S_cols, state, sigma_model, huber_delta);
        Eigen::Matrix<double, 6, 6> H_sum = Eigen::Matrix<double, 6, 6>::Zero();
        Eigen::Matrix<double, 6, 1> g_sum = Eigen::Matrix<double, 6, 1>::Zero();
        double E_sum = 0.0;
        for (size_t j = 0; j < c.planes.size(); ++j) {
            const PlaneLinearization lin = make_plane_linearization(c.planes[j], state);
            std::vector<size_t> idx;
            for (size_t k = 0; k < c.points[j].size(); ++k) {
                idx.push_back(k);
            }
            const LidarMomentResult mom = accumulate_lidar_moment(
                lin, idx, c.points[j], sigma_model, huber_delta, c.planes[j].extra_point_variance);
            const MomentCompression comp =
                compress_moment(mom.M, lin.a, lin.B, lin.F, c.planes[j].sigma_pi_eff);
            H_sum += comp.H_L;
            g_sum += comp.g_L;
            E_sum += comp.E_L;
            tc.check(comp.eliminated_rank == static_cast<int>(c.S_cols[j].cols()), "woodbury_rank",
                     std::abs(comp.eliminated_rank - static_cast<int>(c.S_cols[j].cols())), 0.0);
        }
        const double e_h = (dense.H_eff - H_sum).cwiseAbs().maxCoeff();
        const double e_g = (dense.g_eff - g_sum).cwiseAbs().maxCoeff();
        const double e_e = std::abs(dense.min_cost - E_sum);
        tc.check(e_h < 1e-10, "woodbury_rankdef_H", e_h, 1e-10);
        tc.check(e_g < 1e-10, "woodbury_rankdef_g", e_g, 1e-10);
        tc.check(e_e < 1e-10, "woodbury_rankdef_E", e_e, 1e-10);
        max_rank_err = std::max({max_rank_err, e_h, e_g, e_e});
    }
}

cv::Mat make_nonlinear_image(int w, int h) {
    cv::Mat img(h, w, CV_32FC1);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const double u = static_cast<double>(x);
            const double v = static_cast<double>(y);
            const double val = 128.0 + 35.0 * std::sin(2.0 * kPi * u / 53.0 + 0.4) +
                               26.0 * std::cos(2.0 * kPi * v / 61.0 + 0.9) +
                               11.0 * std::sin(2.0 * kPi * (u + v) / 77.0 + 1.2);
            img.at<float>(y, x) = static_cast<float>(val);
        }
    }
    return img;
}

cv::Mat make_linear_image(int w, int h) {
    // 系数取二进制精确值（0.5/0.25），配合精确采样点使 0..2 层金字塔采样误差可到浮点舍入量级。
    cv::Mat img(h, w, CV_32FC1);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            img.at<float>(y, x) = static_cast<float>(100.0 + 0.5 * x + 0.25 * y);
        }
    }
    return img;
}

struct VisualTestStats {
    double max_state_err = 0.0;
    double max_plane_err = 0.0;
    double max_expo_err = 0.0;
    double state_err_by_level[3] = {0.0, 0.0, 0.0};
    double plane_err_by_level[3] = {0.0, 0.0, 0.0};
    double expo_err_by_level[3] = {0.0, 0.0, 0.0};
    int level_hits[3] = {0, 0, 0};
};

void test_visual(TestContext &tc, VisualTestStats &stats, double &max_pyr_err) {
    // 1) 金字塔：线性图在 0..2 层采样值与梯度（半像素中心缩放 u_l=(u0+0.5)/2^l-0.5）。
    {
        const int w = 240, h = 180;
        const cv::Mat linear = make_linear_image(w, h);
        const ImagePyramid pyr = build_image_pyramid(linear);
        tc.check(pyr.num_levels == 3, "pyramid_levels", std::abs(pyr.num_levels - 3), 0.0);
        // 137/82 使 0..2 层坐标 (u0+0.5)/2^l-0.5 均为二进制精确分数，避免插值舍入淹没采样校验。
        const double u0 = 137.0, v0 = 82.0;
        const double expected_I = 100.0 + 0.5 * u0 + 0.25 * v0;
        for (int l = 0; l < pyr.num_levels; ++l) {
            const double scale = std::ldexp(1.0, -l);
            const double u_l = (u0 + 0.5) * scale - 0.5;
            const double v_l = (v0 + 0.5) * scale - 0.5;
            double I = 0.0, gu = 0.0, gv = 0.0;
            const bool ok = pyr.levels[l].sample_bilinear(u_l, v_l, I, gu, gv);
            tc.check(ok, "pyramid_sample_ok", 0.0, 0.0);
            const double g0u = gu * scale;
            const double g0v = gv * scale;
            const double err = std::max({std::abs(I - expected_I), std::abs(g0u - 0.5), std::abs(g0v - 0.25)});
            tc.check(err < 1e-6, "pyramid_sampling", err, 1e-6);
            max_pyr_err = std::max(max_pyr_err, err);
        }
    }
    const int w = 240, h = 180;
    const cv::Mat img = make_nonlinear_image(w, h);
    const ImagePyramid pyr = build_image_pyramid(img);
    tc.check(pyr.valid(), "visual_pyramid_valid", 0.0, 0.0);
    // 2) 视觉行中心差分：非单位姿态、非零外参、q0!=q、曝光 a=1.37、0..2 金字塔层。
    Eigen::Matrix3d R_CI_base;
    R_CI_base << 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0;
    const Eigen::Matrix3d R_CI = exp_so3(Eigen::Vector3d(0.15, -0.2, 0.1)) * R_CI_base;
    Eigen::Isometry3d T_CI = Eigen::Isometry3d::Identity();
    T_CI.linear() = R_CI;
    T_CI.translation() = Eigen::Vector3d(0.08, -0.05, 0.12);
    const StatesGroup state =
        make_state(exp_so3(Eigen::Vector3d(0.2, -0.3, 0.5)), Eigen::Vector3d(0.4, -0.2, 0.1), 1.37);
    const Eigen::Vector3d view_dir = (state.rot_end * R_CI.transpose() * Eigen::Vector3d::UnitZ()).normalized();
    SurfacePlane plane;
    plane.normal = -view_dir;
    plane.e1 = fallback_tangent_e1(plane.normal);
    plane.e2 = plane.normal.cross(plane.e1).normalized();
    plane.center = state.pos_end + view_dir * 2.2 + plane.e1 * 0.15 - plane.e2 * 0.1;
    // q0!=q：锚点沿切向与法向均与质心不同。
    plane.anchor = plane.center + plane.e1 * 0.6 - plane.e2 * 0.4 + plane.normal * 0.13;
    const double fx = 420.0, fy = 410.0, cx = 120.0, cy = 90.0;
    const double hstep = 1e-6;
    for (int iu = -6; iu <= 6; ++iu) {
        for (int iv = -5; iv <= 5; ++iv) {
            const Eigen::Vector3d X =
                plane.center + plane.e1 * (0.14 * iu) + plane.e2 * (0.13 * iv);
            const Eigen::Vector3d p_I = state.rot_end.transpose() * (X - state.pos_end);
            const Eigen::Vector3d p_C = T_CI * p_I;
            if (!(p_C.z() > 0.25)) {
                continue;
            }
            const double u0 = fx * p_C.x() / p_C.z() + cx;
            const double v0 = fy * p_C.y() / p_C.z() + cy;
            if (u0 < 25.0 || u0 > w - 25.0 || v0 < 25.0 || v0 > h - 25.0) {
                continue;
            }
            for (int level = 0; level <= 2; ++level) {
                const double scale = std::ldexp(1.0, -level);
                const double u_l = (u0 + 0.5) * scale - 0.5;
                const double v_l = (v0 + 0.5) * scale - 0.5;
                const double fu = u_l - std::floor(u_l);
                const double fv = v_l - std::floor(v_l);
                if (fu < 0.25 || fu > 0.75 || fv < 0.25 || fv > 0.75) {
                    continue; // 避开双线性单元边界，确保中心差分处于同一插值单元
                }
                VisualRowContext ctx;
                ctx.plane = plane;
                ctx.point_W = X;
                ctx.T_C_I = T_CI;
                ctx.fx = fx;
                ctx.fy = fy;
                ctx.cx = cx;
                ctx.cy = cy;
                ctx.pyramid = &pyr;
                ctx.level = level;
                ctx.c_mean = 0.37;
                ctx.exposure_estimate_en = true;
                const VisualRowResult base = evaluate_visual_row(state, ctx, nullptr);
                if (!base.valid) {
                    continue;
                }
                tc.check(std::abs(base.J_state(0, 6) - base.intensity) < 1e-12,
                         "visual_exposure_column_formula",
                         std::abs(base.J_state(0, 6) - base.intensity), 1e-12);
                // 状态 7 列中心差分
                for (int k = 0; k < 7; ++k) {
                    Vec19 d = Vec19::Zero();
                    d(k) = hstep;
                    const VisualRowResult rp = evaluate_visual_row(apply_state_delta(state, d), ctx, nullptr);
                    const VisualRowResult rm = evaluate_visual_row(apply_state_delta(state, -d), ctx, nullptr);
                    tc.check(rp.valid && rm.valid, "visual_state_perturb_valid", 0.0, 0.0);
                    const double num = (rp.residual - rm.residual) / (2.0 * hstep);
                    const double err = std::abs(num - base.J_state(k));
                    tc.check(err < 1e-6, "visual_state_central_diff", err, 1e-6);
                    stats.max_state_err = std::max(stats.max_state_err, err);
                    stats.state_err_by_level[level] = std::max(stats.state_err_by_level[level], err);
                    if (k == 6) {
                        stats.max_expo_err = std::max(stats.max_expo_err, err);
                        stats.expo_err_by_level[level] = std::max(stats.expo_err_by_level[level], err);
                        tc.check(std::abs(num) > 1e-2, "visual_exposure_nonzero_deriv", 0.0, 0.0);
                    }
                }
                // 面扰动 3 列中心差分
                for (int k = 0; k < 3; ++k) {
                    Eigen::Vector3d eta = Eigen::Vector3d::Zero();
                    eta(k) = hstep;
                    const Eigen::Vector3d neg_eta = -eta;
                    const VisualRowResult rp = evaluate_visual_row(state, ctx, &eta);
                    const VisualRowResult rm = evaluate_visual_row(state, ctx, &neg_eta);
                    tc.check(rp.valid && rm.valid, "visual_plane_perturb_valid", 0.0, 0.0);
                    const double num = (rp.residual - rm.residual) / (2.0 * hstep);
                    const double err = std::abs(num - base.J_plane(k));
                    tc.check(err < 1e-6, "visual_plane_central_diff", err, 1e-6);
                    stats.max_plane_err = std::max(stats.max_plane_err, err);
                    stats.plane_err_by_level[level] = std::max(stats.plane_err_by_level[level], err);
                }
                // 关闭曝光估计：第 6 列置零，但实际残差对曝光仍敏感。
                VisualRowContext ctx_off = ctx;
                ctx_off.exposure_estimate_en = false;
                const VisualRowResult off = evaluate_visual_row(state, ctx_off, nullptr);
                tc.check(off.valid && off.J_state(0, 6) == 0.0, "visual_exposure_disabled_column",
                         std::abs(off.J_state(0, 6)), 0.0);
                ++stats.level_hits[level];
            }
        }
    }
    for (int l = 0; l < 3; ++l) {
        tc.check(stats.level_hits[l] > 0, "visual_level_coverage", 0.0, 0.0);
    }
    // 3) 纹素中心几何：q0!=q、iu/iv 与局部切向坐标。
    {
        SurfacePrimitiveView view;
        view.surface_id = 9;
        view.center_W = plane.center;
        view.normal_W = plane.normal;
        view.tangent_frame.anchor_W = plane.anchor;
        view.tangent_frame.e1_W = plane.e1;
        view.tangent_frame.e2_W = plane.e2;
        view.tangent_frame.normal_W = plane.normal;
        view.tangent_frame.has_valid_basis = true;
        SurfaceTexelPatch patch;
        patch.grid_u = 8;
        patch.grid_v = 6;
        patch.resolution_uv_m = Eigen::Vector2d(0.05, 0.04);
        patch.local_uv_center_m = Eigen::Vector2d(0.25, -0.15);
        patch.texels.resize(static_cast<size_t>(patch.grid_u) * patch.grid_v);
        const size_t idx = 3 * static_cast<size_t>(patch.grid_u) + 5;
        const TexelWorldGeometry geom = texel_world_geometry(view, patch, idx);
        const Eigen::Vector2d local((5.5 - 4.0) * 0.05, (3.5 - 3.0) * 0.04);
        const Eigen::Vector2d tangent = patch.local_uv_center_m + local;
        const Eigen::Vector3d expected = plane.anchor + plane.e1 * tangent.x() +
                                         plane.e2 * tangent.y() +
                                         plane.normal * plane.normal.dot(plane.center - plane.anchor);
        const double geom_err = (geom.point_W - expected).cwiseAbs().maxCoeff();
        const double local_err = (geom.local_uv_from_patch_center - local).cwiseAbs().maxCoeff();
        const double tang_err = (geom.tangent_uv_from_anchor - tangent).cwiseAbs().maxCoeff();
        tc.check(geom_err < 1e-12, "texel_world_geometry_q0_ne_q", geom_err, 1e-12);
        tc.check(local_err < 1e-14, "texel_local_uv", local_err, 1e-14);
        tc.check(tang_err < 1e-14, "texel_tangent_uv", tang_err, 1e-14);
        // 面扰动延拓公式与 X'(eta) 一致。
        const Eigen::Vector3d eta(0.01, -0.02, 0.03);
        const double d = eta(2) - (geom.point_W - plane.center).dot(plane.e1) * eta(0) -
                         (geom.point_W - plane.center).dot(plane.e2) * eta(1);
        const Eigen::Vector3d expected_pert = geom.point_W + plane.normal * d;
        const double pert_err = (perturb_world_point_by_plane(plane, geom.point_W, eta) - expected_pert)
                                    .cwiseAbs().maxCoeff();
        tc.check(pert_err < 1e-14, "plane_perturbation_extension", pert_err, 1e-14);
    }
    // 4) 潜变量有效权 K/(1+K)：K=0,1,3,9 => 0,0.5,0.75,0.9。
    {
        const double sigma = 2.0;
        const double sigma2 = sigma * sigma;
        const double Ks[4] = {0.0, 1.0, 3.0, 9.0};
        const double frac[4] = {0.0, 0.5, 0.75, 0.9};
        double max_w_err = 0.0;
        for (int i = 0; i < 4; ++i) {
            const VisualWeight vw = effective_visual_weight(Ks[i] / sigma2, 1.0, sigma);
            const double expected = frac[i] / sigma2;
            max_w_err = std::max(max_w_err, std::abs(vw.w_eff - expected));
            tc.check(std::abs(vw.w_eff - expected) < 1e-12, "visual_weight_K_over_1_plus_K",
                     std::abs(vw.w_eff - expected), 1e-12);
            if (Ks[i] == 0.0) {
                tc.check(vw.w_eff == 0.0, "visual_weight_K0_zero", std::abs(vw.w_eff), 0.0);
            } else {
                const double expected_var = (1.0 + Ks[i]) / Ks[i] * sigma2;
                tc.check(std::abs(vw.sigma_ind2 - expected_var) < 1e-10, "visual_weight_sigma_ind2",
                         std::abs(vw.sigma_ind2 - expected_var), 1e-10);
            }
        }
        const double a = 1.7;
        const VisualWeight vw = effective_visual_weight(3.0 / sigma2, a, sigma);
        const double wc = 1.0 / (a * a * sigma2);
        const double h = 3.0 / sigma2;
        const double expected = wc * h / (wc + h);
        tc.check(std::abs(vw.w_eff - expected) < 1e-12, "visual_weight_exposure_scaled",
                 std::abs(vw.w_eff - expected), 1e-12);
    }
}

} // namespace

int main() {
    TestContext tc;
    double max_jk = 0.0, max_row = 0.0, max_plane = 0.0, max_weight = 0.0, max_wood = 0.0, max_rank = 0.0;
    double max_pyr = 0.0;
    VisualTestStats vis;
    test_jacobian(tc, max_jk);
    test_lidar_row(tc, max_row, max_plane, max_weight);
    test_woodbury(tc, max_wood, max_rank);
    test_visual(tc, vis, max_pyr);
    std::cout << std::setprecision(6) << std::scientific;
    std::cout << "[math] max_err J_kappa=" << max_jk << " lidar_row=" << max_row
              << " lidar_plane=" << max_plane << " weight=" << max_weight
              << " woodbury_dense=" << max_wood << " woodbury_rankdef=" << max_rank
              << " visual_state=" << vis.max_state_err << " visual_plane=" << vis.max_plane_err
              << " visual_expo=" << vis.max_expo_err << " pyramid=" << max_pyr << "\n";
    std::cout << "[math] visual_level_hits=" << vis.level_hits[0] << "," << vis.level_hits[1]
              << "," << vis.level_hits[2] << "\n";
    std::cout << "[math] visual FD by level (state/plane/expo): L0=" << vis.state_err_by_level[0] << "/"
              << vis.plane_err_by_level[0] << "/" << vis.expo_err_by_level[0] << " L1="
              << vis.state_err_by_level[1] << "/" << vis.plane_err_by_level[1] << "/"
              << vis.expo_err_by_level[1] << " L2=" << vis.state_err_by_level[2] << "/"
              << vis.plane_err_by_level[2] << "/" << vis.expo_err_by_level[2] << "\n";
    std::ostringstream os;
    os << std::setprecision(6);
    if (tc.failures == 0) {
        os << "{\"test\":\"unified_frontend_estimator_math\",\"result\":\"PASS\","
           << "\"max_jk\":" << max_jk << ",\"max_lidar_row\":" << max_row
           << ",\"max_lidar_plane\":" << max_plane << ",\"max_weight\":" << max_weight
           << ",\"max_woodbury_dense\":" << max_wood << ",\"max_woodbury_rankdef\":" << max_rank
           << ",\"max_visual_state\":" << vis.max_state_err << ",\"max_visual_plane\":"
           << vis.max_plane_err << ",\"max_visual_expo\":" << vis.max_expo_err
           << ",\"max_visual_state_l0\":" << vis.state_err_by_level[0]
           << ",\"max_visual_state_l1\":" << vis.state_err_by_level[1]
           << ",\"max_visual_state_l2\":" << vis.state_err_by_level[2]
           << ",\"max_visual_plane_l0\":" << vis.plane_err_by_level[0]
           << ",\"max_visual_plane_l1\":" << vis.plane_err_by_level[1]
           << ",\"max_visual_plane_l2\":" << vis.plane_err_by_level[2]
           << ",\"max_pyramid_linear\":" << max_pyr << "}";
        std::cout << os.str() << "\n";
        return 0;
    }
    os << "{\"test\":\"unified_frontend_estimator_math\",\"result\":\"FAIL\",\"failures\":"
       << tc.failures << "}";
    std::cout << os.str() << "\n";
    return 1;
}
