// 统一前端联合求解与端到端帧估计测试：
// 1) assemble_joint_system 与显式 (19+3S) 稠密 Schur 对拍（纯 L、纯 V、共享 L+V>=2、LVFT 已知面、ZUPT）；
// 2) 共享面只消一次验证（分别消元会重复扣先验）；
// 3) 公开 estimate_frame 良态 L+V 帧（收敛、协方差 SPD、误差小、used_visual、commit_batch 完整、prior 未变）
//    及纯激光、Bootstrap、Reject 路径。
#include "unified_frontend_estimator_internal.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace embodied_navigation::live_frontend;
using namespace embodied_navigation::live_frontend::estimator_internal;
using namespace embodied_navigation::unified_map;

namespace {

constexpr double kPi = 3.14159265358979323846;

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

Eigen::Isometry3d iso_of(const StatesGroup &s) {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.linear() = s.rot_end;
    T.translation() = s.pos_end;
    return T;
}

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
                        const Eigen::Vector3d &anchor_shift, const Eigen::Matrix3d &sigma) {
    SurfacePlane p;
    p.normal = n_raw.normalized();
    p.center = q;
    p.e1 = fallback_tangent_e1(p.normal);
    p.e2 = p.normal.cross(p.e1).normalized();
    p.anchor = q + anchor_shift;
    p.sigma_pi_eff = sigma;
    return p;
}

Eigen::Matrix3d hetero_cov(double s0, double s1, double s2, const Eigen::Vector3d &rotv) {
    const Eigen::Matrix3d A = exp_so3(rotv);
    return A * Eigen::Vector3d(s0 * s0, s1 * s1, s2 * s2).asDiagonal() * A.transpose();
}

pointWithVar make_point_on_plane(const SurfacePlane &p, const StatesGroup &state, double u, double v,
                                 double offset, const Eigen::Matrix3d &cov_I) {
    const Eigen::Vector3d X = p.center + p.e1 * u + p.e2 * v + p.normal * offset;
    pointWithVar pt;
    pt.point_i = state.rot_end.transpose() * (X - state.pos_end);
    pt.point_b = pt.point_i;
    pt.cov_I = cov_I;
    return pt;
}

VisualRowBlock make_visual_row(uint64_t sid, int k) {
    VisualRowBlock r;
    r.surface_id = sid;
    const double t = static_cast<double>(k);
    r.J_state << 0.12 + 0.03 * t, -0.07 - 0.01 * t, 0.05 * t, 0.9 + 0.06 * t, -0.25 + 0.02 * t,
        0.35 - 0.01 * t, 0.08 * t;
    r.J_plane << 0.42 + 0.03 * t, -0.21 + 0.02 * t, 0.55 + 0.01 * t;
    r.residual = 0.015 * (static_cast<double>(k % 3) - 1.0);
    r.weight = 1.0 / (1.6 + 0.35 * t);
    return r;
}

// ---------------- 稠密 (19+3S) 联合系统参考 ----------------
struct DenseSurf {
    SurfacePlane plane;
    bool has_plane_cols = true;
    std::vector<pointWithVar> points;
    std::vector<VisualRowBlock> rows;
};

struct DenseJoint {
    Eigen::MatrixXd H;
    Eigen::VectorXd g;
    Eigen::Matrix<double, 19, 19> H_eff = Eigen::Matrix<double, 19, 19>::Zero();
    Eigen::Matrix<double, 19, 1> g_eff = Eigen::Matrix<double, 19, 1>::Zero();
    Eigen::Matrix<double, 19, 1> delta = Eigen::Matrix<double, 19, 1>::Zero();
    Eigen::Matrix<double, 19, 19> cov = Eigen::Matrix<double, 19, 19>::Zero();
};

struct DenseSurface {
    Eigen::Matrix<double, 19, 19> H = Eigen::Matrix<double, 19, 19>::Zero();
    Eigen::Matrix<double, 19, 1> g = Eigen::Matrix<double, 19, 1>::Zero();
    double min_cost = 0.0;
};

void accumulate_dense_rows(const DenseSurf &s, const StatesGroup &xk, Eigen::MatrixXd &H,
                           Eigen::VectorXd &g, Eigen::Index col_base, bool has_plane_cols,
                           double sigma_model, double huber_delta, double &raw_cost) {
    const PlaneLinearization lin = make_plane_linearization(s.plane, xk);
    for (const pointWithVar &pt : s.points) {
        const LidarPointEval ev =
            eval_lidar_point(lin, pt, sigma_model, huber_delta, s.plane.extra_point_variance);
        const double w = ev.weight;
        Eigen::Matrix<double, 19, 1> Jx = Eigen::Matrix<double, 19, 1>::Zero();
        Jx.head<6>() = ev.J_i.transpose();
        const Eigen::RowVector3d Ap = ev.A_i;
        H.block<19, 19>(0, 0).noalias() += w * Jx * Jx.transpose();
        g.head<19>().noalias() += w * Jx * ev.residual;
        if (has_plane_cols) {
            H.block(0, col_base, 19, 3).noalias() += w * Jx * Ap;
            H.block(col_base, 0, 3, 19).noalias() += w * Ap.transpose() * Jx.transpose();
            H.block(col_base, col_base, 3, 3).noalias() += w * Ap.transpose() * Ap;
            g.segment<3>(col_base).noalias() += w * Ap.transpose() * ev.residual;
        }
        raw_cost += w * ev.residual * ev.residual;
    }
    for (const VisualRowBlock &row : s.rows) {
        const double w = row.weight;
        Eigen::Matrix<double, 19, 1> Jx = Eigen::Matrix<double, 19, 1>::Zero();
        Jx.head<7>() = row.J_state.transpose();
        const Eigen::RowVector3d Ap = row.J_plane;
        H.block<19, 19>(0, 0).noalias() += w * Jx * Jx.transpose();
        g.head<19>().noalias() += w * Jx * row.residual;
        if (has_plane_cols) {
            H.block(0, col_base, 19, 3).noalias() += w * Jx * Ap;
            H.block(col_base, 0, 3, 19).noalias() += w * Ap.transpose() * Jx.transpose();
            H.block(col_base, col_base, 3, 3).noalias() += w * Ap.transpose() * Ap;
            g.segment<3>(col_base).noalias() += w * Ap.transpose() * row.residual;
        }
        raw_cost += w * row.residual * row.residual;
    }
}

DenseJoint build_dense_joint(const StatesGroup &prior, const StatesGroup &xk,
                             const std::vector<DenseSurf> &surfs, bool include_zupt,
                             double zupt_sigma_v, double sigma_model, double huber_delta) {
    std::vector<Eigen::Index> col_base(surfs.size(), -1);
    Eigen::Index ncols = 19;
    for (size_t i = 0; i < surfs.size(); ++i) {
        if (surfs[i].has_plane_cols) {
            col_base[i] = ncols;
            ncols += 3;
        }
    }
    DenseJoint out;
    out.H = Eigen::MatrixXd::Zero(ncols, ncols);
    out.g = Eigen::VectorXd::Zero(ncols);
    // 先验法方程（独立于 prior_normal_equations 的直接公式）
    const Mat19 J = prior_jacobian(prior, xk);
    const Mat19 P_inv = prior.cov.inverse();
    out.H.topLeftCorner<19, 19>() += J.transpose() * P_inv * J;
    out.g.head<19>() += J.transpose() * P_inv * state_boxminus(xk, prior);
    double raw_cost = 0.0;
    for (size_t i = 0; i < surfs.size(); ++i) {
        accumulate_dense_rows(surfs[i], xk, out.H, out.g, col_base[i], surfs[i].has_plane_cols,
                              sigma_model, huber_delta, raw_cost);
        if (surfs[i].has_plane_cols) {
            out.H.block(col_base[i], col_base[i], 3, 3) += surfs[i].plane.sigma_pi_eff.inverse();
        }
    }
    if (include_zupt) {
        const double w = 1.0 / (zupt_sigma_v * zupt_sigma_v);
        out.H.block<3, 3>(7, 7) += w * Eigen::Matrix3d::Identity();
        out.g.segment<3>(7) += w * xk.vel_end;
    }
    out.H = 0.5 * (out.H + out.H.transpose());
    // 全局 Schur：消去全部 3S 面参数列
    const Eigen::Index S = (ncols - 19) / 3;
    const Eigen::Matrix<double, 19, 19> H_xx = out.H.topLeftCorner<19, 19>();
    const Eigen::Matrix<double, 19, 1> g_x = out.g.head<19>();
    if (S == 0) {
        out.H_eff = H_xx;
        out.g_eff = g_x;
    } else {
        const Eigen::MatrixXd H_xe = out.H.topRightCorner(19, 3 * S);
        Eigen::MatrixXd H_ee = out.H.bottomRightCorner(3 * S, 3 * S);
        H_ee = 0.5 * (H_ee + H_ee.transpose());
        const Eigen::VectorXd g_e = out.g.tail(3 * S);
        const Eigen::MatrixXd C_inv = H_ee.inverse();
        out.H_eff = H_xx - H_xe * C_inv * H_xe.transpose();
        out.H_eff = 0.5 * (out.H_eff + out.H_eff.transpose());
        out.g_eff = g_x - H_xe * C_inv * g_e;
    }
    Eigen::LDLT<Eigen::Matrix<double, 19, 19>> ldlt(out.H_eff);
    out.delta = -ldlt.solve(out.g_eff);
    out.cov = ldlt.solve(Eigen::Matrix<double, 19, 19>::Identity());
    out.cov = 0.5 * (out.cov + out.cov.transpose());
    return out;
}

DenseSurface build_dense_surface(const DenseSurf &s, const StatesGroup &xk, double sigma_model,
                                 double huber_delta) {
    const Eigen::Index ncols = s.has_plane_cols ? 22 : 19;
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(ncols, ncols);
    Eigen::VectorXd g = Eigen::VectorXd::Zero(ncols);
    double raw_cost = 0.0;
    accumulate_dense_rows(s, xk, H, g, 19, s.has_plane_cols, sigma_model, huber_delta, raw_cost);
    DenseSurface out;
    if (s.has_plane_cols) {
        H.block<3, 3>(19, 19) += s.plane.sigma_pi_eff.inverse();
    }
    H = 0.5 * (H + H.transpose());
    const Eigen::Matrix<double, 19, 19> H_xx = H.topLeftCorner<19, 19>();
    if (!s.has_plane_cols) {
        out.H = H_xx;
        out.g = g.head<19>();
        out.min_cost = raw_cost;
        return out;
    }
    Eigen::Matrix3d C = H.bottomRightCorner<3, 3>();
    C = 0.5 * (C + C.transpose());
    const Eigen::Matrix<double, 19, 3> H_xe = H.topRightCorner(19, 3);
    const Eigen::Vector3d g_e = g.tail<3>();
    const Eigen::Matrix3d C_inv = C.inverse();
    out.H = H_xx - H_xe * C_inv * H_xe.transpose();
    out.H = 0.5 * (out.H + out.H.transpose());
    out.g = g.head<19>() - H_xe * C_inv * g_e;
    out.min_cost = raw_cost - g_e.dot(C_inv * g_e);
    return out;
}

// ---------------- 测试 1：联合系统与稠密对拍 ----------------
void test_joint_dense(TestContext &tc, double &max_err) {
    StatesGroup prior =
        make_state(exp_so3(Eigen::Vector3d(0.25, -0.4, 0.6)), Eigen::Vector3d(1.2, -0.8, 0.9), 0.95);
    StatesGroup xk = make_state(exp_so3(Eigen::Vector3d(0.31, -0.36, 0.66)), Eigen::Vector3d(1.27, -0.75, 0.86), 1.04);
    xk.vel_end = Eigen::Vector3d(0.035, -0.02, 0.015);
    xk.bias_g = prior.bias_g + Eigen::Vector3d(0.002, -0.001, 0.003);
    xk.bias_a = prior.bias_a + Eigen::Vector3d(0.004, 0.002, -0.003);
    xk.gravity = prior.gravity + Eigen::Vector3d(0.02, -0.03, 0.04);
    prior.cov.setZero();
    const double rot_std = 0.03, trans_std = 0.07, expo_std = 0.04;
    prior.cov.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity() * rot_std * rot_std;
    prior.cov.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * trans_std * trans_std;
    prior.cov(6, 6) = expo_std * expo_std;
    prior.cov.block<3, 3>(7, 7) = Eigen::Matrix3d::Identity() * 0.05 * 0.05;
    prior.cov.block<3, 3>(10, 10) = Eigen::Matrix3d::Identity() * 0.005 * 0.005;
    prior.cov.block<3, 3>(13, 13) = Eigen::Matrix3d::Identity() * 0.05 * 0.05;
    prior.cov.block<3, 3>(16, 16) = Eigen::Matrix3d::Identity() * 0.05 * 0.05;
    const double sigma_model = 0.01, huber_delta = 3.0;

    const Eigen::Matrix3d sigma_spd =
        exp_so3(Eigen::Vector3d(0.2, -0.3, 0.4)) * Eigen::Vector3d(4e-4, 1.1e-3, 3e-4).asDiagonal() *
        exp_so3(Eigen::Vector3d(0.2, -0.3, 0.4)).transpose();
    const Eigen::Matrix3d sigma_spd2 =
        exp_so3(Eigen::Vector3d(-0.5, 0.2, 0.1)) * Eigen::Vector3d(6e-4, 2e-4, 9e-4).asDiagonal() *
        exp_so3(Eigen::Vector3d(-0.5, 0.2, 0.1)).transpose();
    struct Spec { Eigen::Vector3d n, q; bool lidar, visual; int npts, nrows; bool lvft; };
    const Spec specs[5] = {
        {Eigen::Vector3d(0.3, -0.5, 0.8), Eigen::Vector3d(1.1, -0.7, 2.3), true, false, 5, 0, false},
        {Eigen::Vector3d(-0.2, 0.9, 0.35), Eigen::Vector3d(-0.8, 0.9, 1.4), false, true, 0, 4, false},
        {Eigen::Vector3d(0.75, 0.2, -0.6), Eigen::Vector3d(0.6, 1.5, -0.9), true, true, 5, 4, false},
        {Eigen::Vector3d(-0.4, -0.2, 0.9), Eigen::Vector3d(1.8, 0.4, 0.7), true, true, 6, 3, false},
        {Eigen::Vector3d(0.1, 0.95, 0.3), Eigen::Vector3d(-1.2, -0.4, 1.1), true, false, 2, 0, true},
    };
    std::vector<DenseSurf> dsurfs;
    std::vector<JointSurfaceInput> inputs;
    for (int j = 0; j < 5; ++j) {
        SurfacePlane plane = make_plane(specs[j].n, specs[j].q, Eigen::Vector3d(0.35, -0.25, 0.15) * (j + 1),
                                        specs[j].lvft ? Eigen::Matrix3d::Zero() : (j % 2 == 0 ? sigma_spd : sigma_spd2));
        plane.is_lvft = specs[j].lvft;
        plane.surface_id = 100 + static_cast<uint64_t>(j);
        plane.capture_count = specs[j].lvft ? 0 : 3;
        DenseSurf ds;
        ds.plane = plane;
        ds.has_plane_cols = !specs[j].lvft;
        for (int k = 0; k < specs[j].npts; ++k) {
            const double off = (k % 4 == 3) ? 0.13 : 0.03 * ((k % 3) - 1);
            const Eigen::Matrix3d cov = hetero_cov(0.006 + 0.002 * (k % 3), 0.008, 0.011,
                                                   Eigen::Vector3d(0.2 * k, -0.1, 0.25));
            ds.points.push_back(make_point_on_plane(plane, xk, 0.35 * k - 0.7, 0.22 * k - 0.4, off, cov));
        }
        for (int r = 0; r < specs[j].nrows; ++r) {
            ds.rows.push_back(make_visual_row(plane.surface_id, j * 10 + r));
        }
        dsurfs.push_back(ds);
        JointSurfaceInput in;
        in.plane = plane;
        in.has_lidar = !ds.points.empty();
        in.visual_rows = ds.rows;
        if (in.has_lidar) {
            const PlaneLinearization lin = make_plane_linearization(plane, xk);
            Eigen::Matrix4d M = Eigen::Matrix4d::Zero();
            for (const pointWithVar &pt : ds.points) {
                const LidarPointEval ev =
                    eval_lidar_point(lin, pt, sigma_model, huber_delta, plane.extra_point_variance);
                Eigen::Vector4d z;
                z.head<3>() = pt.point_i;
                z(3) = 1.0;
                M += ev.weight * (z * z.transpose());
            }
            in.M = 0.5 * (M + M.transpose());
        }
        inputs.push_back(in);
    }

    for (int zupt = 0; zupt <= 1; ++zupt) {
        const bool include_zupt = zupt != 0;
        const double zupt_sigma = 0.02;
        const JointSystem sys = assemble_joint_system(xk, prior, inputs, include_zupt, zupt_sigma);
        tc.check(sys.valid, "joint_system_valid", 0.0, 0.0);
        const DenseJoint dense =
            build_dense_joint(prior, xk, dsurfs, include_zupt, zupt_sigma, sigma_model, huber_delta);
        const double e_h = (sys.H - dense.H_eff).cwiseAbs().maxCoeff();
        const double e_g = (sys.g - dense.g_eff).cwiseAbs().maxCoeff();
        tc.check(e_h < 1e-10, "joint_H_vs_dense", e_h, 1e-10);
        tc.check(e_g < 1e-10, "joint_g_vs_dense", e_g, 1e-10);
        tc.check(sys.surfaces.size() == dsurfs.size(), "joint_surface_count",
                 std::abs(static_cast<int>(sys.surfaces.size()) - static_cast<int>(dsurfs.size())), 0.0);
        for (size_t i = 0; i < dsurfs.size() && i < sys.surfaces.size(); ++i) {
            const DenseSurface ds = build_dense_surface(dsurfs[i], xk, sigma_model, huber_delta);
            const double eh = (sys.surfaces[i].H - ds.H).cwiseAbs().maxCoeff();
            const double eg = (sys.surfaces[i].g - ds.g).cwiseAbs().maxCoeff();
            const double ec = std::abs(2.0 * sys.surfaces[i].cost - ds.min_cost);
            tc.check(eh < 1e-10, "joint_surface_H", eh, 1e-10);
            tc.check(eg < 1e-10, "joint_surface_g", eg, 1e-10);
            tc.check(ec < 1e-10, "joint_surface_cost", ec, 1e-10);
            max_err = std::max({max_err, eh, eg, ec});
        }
        const double e_delta = (sys.H.ldlt().solve(-sys.g) - dense.delta).cwiseAbs().maxCoeff();
        const Eigen::Matrix<double, 19, 19> cov_sys =
            sys.H.ldlt().solve(Eigen::Matrix<double, 19, 19>::Identity());
        const double e_cov = (cov_sys - dense.cov).cwiseAbs().maxCoeff();
        tc.check(e_delta < 1e-10, "joint_delta_vs_dense", e_delta, 1e-10);
        tc.check(e_cov < 1e-10, "joint_cov_vs_dense", e_cov, 1e-10);
        tc.check(include_zupt ? sys.zupt_g.norm() > 1e-6 : sys.zupt_g.norm() == 0.0,
                 "joint_zupt_toggle", include_zupt ? sys.zupt_g.norm() : 0.0, 1e9);
        max_err = std::max({max_err, e_h, e_g, e_delta, e_cov});
    }

    // 共享面只消一次：分别对 L 与 V 消元（重复扣先验）会与正确共享 Schur 显著不同。
    {
        const JointSystem sys = assemble_joint_system(xk, prior, inputs, false, 0.02);
        const DenseSurf &shared = dsurfs[2];
        const DenseSurface ds = build_dense_surface(shared, xk, sigma_model, huber_delta);
        const PlaneLinearization lin = make_plane_linearization(shared.plane, xk);
        Eigen::Matrix4d M = Eigen::Matrix4d::Zero();
        for (const pointWithVar &pt : shared.points) {
            const LidarPointEval ev =
                eval_lidar_point(lin, pt, sigma_model, huber_delta, shared.plane.extra_point_variance);
            Eigen::Vector4d z;
            z.head<3>() = pt.point_i;
            z(3) = 1.0;
            M += ev.weight * (z * z.transpose());
        }
        const MomentCompression comp =
            compress_moment(0.5 * (M + M.transpose()), lin.a, lin.B, lin.F, shared.plane.sigma_pi_eff);
        DenseSurf v_only;
        v_only.plane = shared.plane;
        v_only.has_plane_cols = true;
        v_only.rows = shared.rows;
        const DenseSurface vs = build_dense_surface(v_only, xk, sigma_model, huber_delta);
        Eigen::Matrix<double, 19, 19> H_l_embed = Eigen::Matrix<double, 19, 19>::Zero();
        H_l_embed.topLeftCorner<6, 6>() = comp.H_L;
        const double naive_gap = (H_l_embed + vs.H - sys.surfaces[2].H).cwiseAbs().maxCoeff();
        tc.check(naive_gap > 1e-3, "shared_single_elimination_not_naive", 0.0, 0.0);
        const double dense_gap = (ds.H - sys.surfaces[2].H).cwiseAbs().maxCoeff();
        tc.check(dense_gap < 1e-10, "shared_single_elimination_vs_dense", dense_gap, 1e-10);
        std::cout << "[joint] shared naive(L_woodbury+V_schur) gap=" << std::scientific << naive_gap
                  << " dense_gap=" << dense_gap << "\n";
    }
}

// ---------------- 测试 2：公开 estimate_frame 良态 L+V 帧 ----------------
constexpr int kImgW = 640;
constexpr int kImgH = 480;

double texture_intensity(double u, double v) {
    return 128.0 + 38.0 * std::sin(2.0 * kPi * u / 85.0 + 0.5) +
           28.0 * std::cos(2.0 * kPi * v / 100.0 + 0.8);
}

cv::Mat make_texture_image() {
    cv::Mat img(kImgH, kImgW, CV_8UC1);
    for (int y = 0; y < kImgH; ++y) {
        for (int x = 0; x < kImgW; ++x) {
            const double val = texture_intensity(static_cast<double>(x), static_cast<double>(y));
            img.at<uchar>(y, x) = static_cast<uchar>(std::clamp(val, 0.0, 255.0));
        }
    }
    return img;
}

struct RoomScene {
    FrozenFrontendMapView view;
    LidarFrameInput frame;
    CurrentImage image;
    StatesGroup truth;
    StatesGroup prior;
    uint64_t front_surface_id = 0;
    size_t total_points = 0;
};

RoomScene build_room_scene() {
    RoomScene sc;
    const UnifiedFrontendMapConfig mcfg{};
    const double voxel = mcfg.voxel_size_m;
    const Eigen::Matrix3d R_CI_base = [] {
        Eigen::Matrix3d R;
        R << 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0;
        return R;
    }();
    const Eigen::Matrix3d R_truth = exp_so3(Eigen::Vector3d(0.03, -0.02, 0.12));
    const Eigen::Vector3d t_truth(0.10, -0.06, 1.0);
    const Eigen::Matrix3d R_prior = R_truth * exp_so3(Eigen::Vector3d(0.003, -0.004, 0.005));
    const Eigen::Vector3d t_prior = t_truth + Eigen::Vector3d(0.018, -0.015, 0.012);
    sc.truth = make_state(R_truth, t_truth, 1.0);
    sc.truth.vel_end.setZero();
    sc.truth.bias_g.setZero();
    sc.truth.bias_a.setZero();
    sc.truth.gravity = Eigen::Vector3d(0.0, 0.0, 9.81);
    sc.prior = sc.truth;
    sc.prior.rot_end = R_prior;
    sc.prior.pos_end = t_prior;
    sc.prior.cov.setZero();
    sc.prior.cov.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity() * (0.03 * 0.03);
    sc.prior.cov.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * (0.08 * 0.08);
    sc.prior.cov(6, 6) = 0.05 * 0.05;
    sc.prior.cov.block<3, 3>(7, 7) = Eigen::Matrix3d::Identity() * (0.10 * 0.10);
    sc.prior.cov.block<3, 3>(10, 10) = Eigen::Matrix3d::Identity() * (0.005 * 0.005);
    sc.prior.cov.block<3, 3>(13, 13) = Eigen::Matrix3d::Identity() * (0.05 * 0.05);
    sc.prior.cov.block<3, 3>(16, 16) = Eigen::Matrix3d::Identity() * (0.05 * 0.05);

    struct WallSpec { Eigen::Vector3d n, c; Eigen::Vector2d half; };
    const WallSpec walls[6] = {
        {Eigen::Vector3d(0, 0, 1), Eigen::Vector3d(1.0, 0.0, 0.0), Eigen::Vector2d(2.2, 1.3)},
        {Eigen::Vector3d(0, 0, -1), Eigen::Vector3d(1.0, 0.0, 2.6), Eigen::Vector2d(2.2, 1.3)},
        {Eigen::Vector3d(1, 0, 0), Eigen::Vector3d(-1.5, 0.0, 1.3), Eigen::Vector2d(1.3, 1.4)},
        {Eigen::Vector3d(0, 1, 0), Eigen::Vector3d(1.0, -1.4, 1.3), Eigen::Vector2d(1.3, 2.2)},
        {Eigen::Vector3d(0, -1, 0), Eigen::Vector3d(1.0, 1.4, 1.3), Eigen::Vector2d(1.3, 2.2)},
        {Eigen::Vector3d(-1, 0, 0), Eigen::Vector3d(4.0, 0.0, 1.3), Eigen::Vector2d(1.3, 1.4)},
    };
    sc.view.meta = embodied_navigation::unified_map::SnapshotMetadata{};
    sc.view.config = mcfg;
    sc.view.bootstrap_allowed = false;
    for (int wi = 0; wi < 6; ++wi) {
        const Eigen::Vector3d n = walls[wi].n.normalized();
        const Eigen::Vector3d e1 = fallback_tangent_e1(n);
        const Eigen::Vector3d e2 = n.cross(e1).normalized();
        SurfacePrimitiveView s;
        s.surface_id = static_cast<uint64_t>(wi + 1);
        s.source_group_id = s.surface_id;
        s.anchor_keyframe_id = 1;
        s.version = 1;
        s.state = embodied_navigation::unified_map::LifecycleState::Verified;
        s.is_converged = true;
        s.static_prior = 0.99;
        s.occupancy_log_odds = 2.0;
        s.tracking_variance_scale = 1.0;
        s.point_count = 40;
        s.capture_count = 3;
        s.consistent_motion_frames = 3;
        s.center_W = walls[wi].c;
        s.normal_W = n;
        s.offset_W = -n.dot(s.center_W);
        s.eigenvalues_asc = Eigen::Vector3d(1e-6, 0.4, 1.2);
        s.spectral_gap = 0.4 - 1e-6;
        s.sigma_pi = Eigen::Vector3d(5e-4, 5e-4, 4e-4).asDiagonal();
        s.sigma_6d = Eigen::Matrix<double, 6, 6>::Zero();
        s.tangent_frame.has_valid_basis = true;
        s.tangent_frame.anchor_W = s.center_W;
        s.tangent_frame.e1_W = e1;
        s.tangent_frame.e2_W = e2;
        s.tangent_frame.normal_W = n;
        const double hx = walls[wi].half.x(), hy = walls[wi].half.y();
        s.tangent_frame.uv_min_m = Eigen::Vector2d(-hx, -hy);
        s.tangent_frame.uv_max_m = Eigen::Vector2d(hx, hy);
        const double cell = 0.25;
        const int cols = static_cast<int>(std::ceil((2.0 * hx) / cell)) + 1;
        const int rows = static_cast<int>(std::ceil((2.0 * hy) / cell)) + 1;
        s.tangent_frame.support_cell_m = cell;
        s.tangent_frame.support_cols = static_cast<size_t>(cols);
        s.tangent_frame.support_mask.assign(static_cast<size_t>(cols) * rows, 1);
        s.tangent_frame.span_radius_m = std::sqrt(hx * hx + hy * hy);
        // 覆盖支撑域外扩一格的体素索引
        Eigen::Vector3d lo = Eigen::Vector3d::Constant(1e9);
        Eigen::Vector3d hi = Eigen::Vector3d::Constant(-1e9);
        for (int su = -1; su <= 1; su += 2) {
            for (int sv = -1; sv <= 1; sv += 2) {
                for (int sn = -1; sn <= 1; sn += 2) {
                    const Eigen::Vector3d p = s.center_W + e1 * (hx * su) + e2 * (hy * sv) + n * (0.08 * sn);
                    lo = lo.cwiseMin(p);
                    hi = hi.cwiseMax(p);
                }
            }
        }
        const int x0 = static_cast<int>(std::floor((lo.x() - voxel) / voxel));
        const int y0 = static_cast<int>(std::floor((lo.y() - voxel) / voxel));
        const int z0 = static_cast<int>(std::floor((lo.z() - voxel) / voxel));
        const int x1 = static_cast<int>(std::floor((hi.x() + voxel) / voxel));
        const int y1 = static_cast<int>(std::floor((hi.y() + voxel) / voxel));
        const int z1 = static_cast<int>(std::floor((hi.z() + voxel) / voxel));
        for (int vx = x0; vx <= x1; ++vx) {
            for (int vy = y0; vy <= y1; ++vy) {
                for (int vz = z0; vz <= z1; ++vz) {
                    embodied_navigation::unified_map::VoxelKey key{vx, vy, vz};
                    s.occupied_voxels.push_back(key);
                }
            }
        }
        // 采样激光点（面上 5x5 网格）
        for (int iu = 0; iu < 5; ++iu) {
            for (int iv = 0; iv < 5; ++iv) {
                const double u = -hx + 0.3 + (2.0 * hx - 0.6) * static_cast<double>(iu) / 4.0;
                const double v = -hy + 0.3 + (2.0 * hy - 0.6) * static_cast<double>(iv) / 4.0;
                const Eigen::Vector3d X = s.center_W + e1 * u + e2 * v;
                pointWithVar pt;
                pt.point_i = sc.truth.rot_end.transpose() * (X - sc.truth.pos_end);
                pt.point_b = pt.point_i;
                pt.cov_I = hetero_cov(0.006 + 0.001 * (iu % 2), 0.008, 0.01,
                                      Eigen::Vector3d(0.2 * iu, -0.1 * iv, 0.15));
                pt.point_w = sc.prior.rot_end * pt.point_i + sc.prior.pos_end;
                sc.frame.points_body.push_back(pt);
                sc.total_points = sc.frame.points_body.size();
            }
        }
        sc.view.tracking_surfaces.push_back(s);
    }
    // 体素索引：key -> tracking 下标（去重）
    for (size_t si = 0; si < sc.view.tracking_surfaces.size(); ++si) {
        for (const auto &key : sc.view.tracking_surfaces[si].occupied_voxels) {
            auto &vec = sc.view.voxel_to_indices[key];
            if (vec.empty() || vec.back() != si) {
                vec.push_back(si);
            }
        }
        sc.view.id_to_index[sc.view.tracking_surfaces[si].surface_id] = si;
    }
    // 前墙面纹理 patch 与历史参考观测（truth 位姿投影得到均值）
    sc.front_surface_id = 6;
    SurfacePrimitiveView &front = sc.view.tracking_surfaces[5];
    const Eigen::Matrix3d R_CI = exp_so3(Eigen::Vector3d(0.10, -0.15, 0.08)) * R_CI_base;
    Eigen::Isometry3d T_CI = Eigen::Isometry3d::Identity();
    T_CI.linear() = R_CI;
    T_CI.translation() = Eigen::Vector3d(0.08, -0.05, 0.12);
    const double fx = 500.0, fy = 490.0, cx = 320.0, cy = 240.0;
    auto patch = std::make_shared<SurfaceTexelPatch>();
    patch->patch_id = 101;
    patch->surface_id = sc.front_surface_id;
    patch->grid_u = 16;
    patch->grid_v = 16;
    patch->resolution_uv_m = Eigen::Vector2d(0.08, 0.08);
    // 让 patch 中心位于 truth 视线与 x=4 墙面交点附近，保证投影覆盖像面多个网格单元。
    const Eigen::Vector3d cam_W = t_truth + R_truth * T_CI.translation();
    const Eigen::Vector3d view_dir = (R_truth * R_CI.transpose() * Eigen::Vector3d::UnitZ()).normalized();
    const double s_hit = (4.0 - cam_W.x()) / view_dir.x();
    const Eigen::Vector3d hit = cam_W + s_hit * view_dir;
    const Eigen::Vector3d patch_center(4.0, std::clamp(hit.y(), -0.8, 0.8), std::clamp(hit.z(), 0.65, 1.6));
    const Eigen::Vector3d e1 = front.tangent_frame.e1_W;
    const Eigen::Vector3d e2 = front.tangent_frame.e2_W;
    const Eigen::Vector3d rel_center = patch_center - front.tangent_frame.anchor_W;
    patch->local_uv_center_m = Eigen::Vector2d(e1.dot(rel_center), e2.dot(rel_center));
    patch->texels.resize(256);
    auto ref = std::make_shared<ReferenceImage>();
    ref->camera_id = 0;
    ref->source_stamp_ns = 900000;
    ref->calibration_revision = 1;
    ref->T_C_I = T_CI;
    ref->evidence.keyframe_id = 3;
    ref->evidence.stamp_ns = 1000000;
    ref->evidence.T_C_W = T_CI * iso_of(sc.truth).inverse();
    ref->evidence.pose_cov = sc.truth.cov.topLeftCorner<6, 6>();
    ref->evidence.fx = fx;
    ref->evidence.fy = fy;
    ref->evidence.cx = cx;
    ref->evidence.cy = cy;
    ref->evidence.exposure_a = 1.0;
    ref->evidence.exposure_b = 0.0;
    ref->evidence.intensity_sigma = 10.0;
    const cv::Mat img = make_texture_image();
    ref->evidence.image = build_image_pyramid(img).levels[0];
    for (size_t t = 0; t < 256; ++t) {
        const int iu = static_cast<int>(t % 16);
        const int iv = static_cast<int>(t / 16);
        const Eigen::Vector2d uv = patch->local_uv_center_m +
                                   Eigen::Vector2d((iu + 0.5 - 8.0) * 0.08, (iv + 0.5 - 8.0) * 0.08);
        const Eigen::Vector3d X = front.tangent_frame.anchor_W + e1 * uv.x() + e2 * uv.y() +
                                  front.normal_W * front.normal_W.dot(front.center_W - front.tangent_frame.anchor_W);
        const Eigen::Vector3d p_I = R_truth.transpose() * (X - t_truth);
        const Eigen::Vector3d p_C = T_CI * p_I;
        const double u0 = fx * p_C.x() / p_C.z() + cx;
        const double v0 = fy * p_C.y() / p_C.z() + cy;
        auto &tx = patch->texels[t];
        tx.mean = texture_intensity(u0, v0);
        tx.history_precision = 1.0 / 100.0; // h=1/sigma_I^2，K=1
        TexelObservation obs;
        obs.source = ref;
        obs.local_uv_m = uv;
        obs.pixel_level_zero = Eigen::Vector2d(u0, v0);
        obs.pyramid_level = 0;
        obs.intensity = tx.mean;
        obs.variance = 100.0;
        tx.views.push_back(obs);
    }
    front.texels.push_back(patch);
    // 当前帧图像与输入
    sc.image.camera_id = 0;
    sc.image.source_stamp_ns = 1000000;
    sc.image.stamp_ns = 1000000;
    sc.image.T_C_I = T_CI;
    sc.image.fx = fx;
    sc.image.fy = fy;
    sc.image.cx = cx;
    sc.image.cy = cy;
    sc.image.rectified_gray = img;
    sc.frame.keyframe_id = 7;
    sc.frame.stamp_ns = 1000000;
    sc.frame.calibration_revision = 1;
    sc.frame.reset_generation = 0;
    sc.frame.prior = sc.prior;
    return sc;
}

double pose_translation_error(const StatesGroup &a, const StatesGroup &b) {
    return (a.pos_end - b.pos_end).norm();
}
double pose_rotation_error(const StatesGroup &a, const StatesGroup &b) {
    return log_so3(a.rot_end.transpose() * b.rot_end).norm();
}

void test_estimate_frame(TestContext &tc, double &max_pos_err, double &max_rot_err) {
    const RoomScene sc = build_room_scene();
    const StatesGroup prior_before = sc.frame.prior;
    const UnifiedFrontendEstimatorConfig cfg{};
    UnifiedFrontendEstimator est(cfg);
    LiveSurfaceFrame live;
    live.prepare(nullptr, 0); // 无动态框与 LVFT 平面

    // 1) 良态 L+V 帧
    const FrameEstimationResult res = est.estimate_frame(sc.view, sc.frame, &sc.image, live);
    const double pos_err = pose_translation_error(res.final_state, sc.truth);
    const double rot_err = pose_rotation_error(res.final_state, sc.truth);
    max_pos_err = std::max(max_pos_err, pos_err);
    max_rot_err = std::max(max_rot_err, rot_err);
    tc.check(res.converged, "estimate_lv_converged", 0.0, 0.0);
    tc.check(res.state_valid, "estimate_lv_state_valid", 0.0, 0.0);
    tc.check(pos_err < 0.02, "estimate_lv_pos_err", pos_err, 0.02);
    tc.check(rot_err < 0.005, "estimate_lv_rot_err", rot_err, 0.005);
    tc.check(res.used_visual, "estimate_lv_used_visual", 0.0, 0.0);
    tc.check(res.selected_lidar_points > 0, "estimate_lv_selected_lidar", 0.0, 0.0);
    tc.check(res.selected_texels > 0, "estimate_lv_selected_texels", 0.0, 0.0);
    tc.check(res.verified_points > 0, "estimate_lv_verified_points", 0.0, 0.0);
    tc.check(res.candidate_points == sc.total_points, "estimate_lv_candidate_points",
             std::abs(static_cast<int>(res.candidate_points) - static_cast<int>(sc.total_points)), 0.0);
    tc.check(res.final_state.cov.allFinite(), "estimate_lv_cov_finite", 0.0, 0.0);
    Eigen::LLT<Eigen::Matrix<double, 19, 19>> cov_llt(res.final_state.cov);
    tc.check(cov_llt.info() == Eigen::Success, "estimate_lv_cov_spd", 0.0, 0.0);
    tc.check(!res.effect_ptpl_for_viz.empty(), "estimate_lv_effect_ptpl", 0.0, 0.0);
    tc.check(res.lidar_diag.selected_indices.size() == sc.view.tracking_surfaces.size(),
             "estimate_lv_all_surfaces_selected",
             std::abs(static_cast<double>(res.lidar_diag.selected_indices.size()) - 6.0), 0.0);
    const FrameMapCommitBatch &batch = res.commit_batch;
    tc.check(batch.mode == CommitMode::Tracking, "estimate_lv_commit_mode", 0.0, 0.0);
    tc.check(batch.pose_valid && batch.extrinsic_valid, "estimate_lv_pose_extrinsic_valid", 0.0, 0.0);
    tc.check(batch.lidar_admitted && batch.visual_admitted, "estimate_lv_admitted", 0.0, 0.0);
    tc.check(batch.base.snapshot_id == sc.view.meta.snapshot_id &&
                 batch.base.reset_generation == sc.view.meta.reset_generation &&
                 batch.base.calibration_revision == sc.view.meta.calibration_revision &&
                 batch.base.pose_revision == sc.view.meta.pose_revision &&
                 batch.base.observation_watermark == sc.view.meta.observation_watermark,
             "estimate_lv_batch_base_meta", 0.0, 0.0);
    tc.check(batch.keyframe_id == sc.frame.keyframe_id && batch.stamp_ns == sc.frame.stamp_ns,
             "estimate_lv_batch_identity", 0.0, 0.0);
    tc.check((batch.T_W_I.translation() - res.final_state.pos_end).norm() < 1e-14 &&
                 (batch.T_W_I.linear() - res.final_state.rot_end).cwiseAbs().maxCoeff() < 1e-14,
             "estimate_lv_batch_pose_matches_final", 0.0, 0.0);
    tc.check((batch.pose_cov - res.final_state.cov.topLeftCorner<6, 6>()).cwiseAbs().maxCoeff() < 1e-14,
             "estimate_lv_batch_cov_matches_final", 0.0, 0.0);
    tc.check(batch.measured_returns.size() == sc.frame.measured_returns.size(),
             "estimate_lv_measured_returns_copy", 0.0, 0.0);
    tc.check(batch.static_lidar_points.size() + batch.candidate_lidar_points.size() ==
                 sc.total_points,
             "estimate_lv_point_partition",
             std::abs(static_cast<int>(batch.static_lidar_points.size() + batch.candidate_lidar_points.size()) -
                      static_cast<int>(sc.total_points)), 0.0);
    tc.check(!batch.static_lidar_points.empty(), "estimate_lv_static_points", 0.0, 0.0);
    for (const auto &ps : batch.static_lidar_points) {
        tc.check(ps.surface_id >= 1 && ps.surface_id <= 6, "estimate_lv_static_surface_id",
                 ps.surface_id == 0 ? 1.0 : 0.0, 0.0);
    }
    tc.check(batch.reference_image != nullptr, "estimate_lv_reference_image", 0.0, 0.0);
    if (batch.reference_image) {
        const auto &ref = *batch.reference_image;
        tc.check(ref.evidence.keyframe_id == sc.frame.keyframe_id && ref.evidence.stamp_ns == sc.frame.stamp_ns,
                 "estimate_lv_ref_identity", 0.0, 0.0);
        tc.check(ref.evidence.fx == sc.image.fx && ref.evidence.fy == sc.image.fy &&
                     ref.evidence.cx == sc.image.cx && ref.evidence.cy == sc.image.cy,
                 "estimate_lv_ref_intrinsics", 0.0, 0.0);
        tc.check(std::abs(ref.evidence.exposure_a - res.final_state.inv_expo_time) < 1e-14 &&
                     ref.evidence.exposure_b == 0.0,
                 "estimate_lv_ref_exposure", 0.0, 0.0);
        tc.check(ref.evidence.intensity_sigma == 10.0, "estimate_lv_ref_sigma",
                 std::abs(ref.evidence.intensity_sigma - 10.0), 0.0);
        tc.check(ref.evidence.image.valid(), "estimate_lv_ref_image_valid", 0.0, 0.0);
        tc.check(!batch.observed_texels.empty(), "estimate_lv_observed_texels", 0.0, 0.0);
        for (const auto &ps : batch.observed_texels) {
            tc.check(ps.surface_id == sc.front_surface_id && ps.patch_id == 101 && ps.candidate_index == 0,
                     "estimate_lv_obs_ids", 0.0, 0.0);
            tc.check(ps.observation.source == batch.reference_image, "estimate_lv_obs_source", 0.0, 0.0);
            tc.check(ps.observation.variance > 0.0 && std::isfinite(ps.observation.variance),
                     "estimate_lv_obs_variance", 0.0, 0.0);
            tc.check(ps.observation.pyramid_level >= 0 && ps.observation.pyramid_level <= 2,
                     "estimate_lv_obs_level", 0.0, 0.0);
        }
    }
    tc.check(batch.rays.empty(), "estimate_lv_no_ray_without_returns", 0.0, 0.0);
    // prior 未被修改（只读唯一先验）
    const double prior_mut = (prior_before.rot_end - sc.frame.prior.rot_end).cwiseAbs().maxCoeff() +
                             (prior_before.pos_end - sc.frame.prior.pos_end).norm() +
                             (prior_before.cov - sc.frame.prior.cov).cwiseAbs().maxCoeff() +
                             std::abs(prior_before.inv_expo_time - sc.frame.prior.inv_expo_time);
    tc.check(prior_mut == 0.0, "estimate_lv_prior_unchanged", prior_mut, 0.0);

    // 2) 纯激光帧（同一 map_view/frame，无图像）：仍收敛，无视觉证据
    const FrameEstimationResult res_l = est.estimate_frame(sc.view, sc.frame, nullptr, live);
    tc.check(res_l.converged && res_l.state_valid, "estimate_l_only_valid", 0.0, 0.0);
    tc.check(!res_l.used_visual && res_l.selected_texels == 0, "estimate_l_only_no_visual", 0.0, 0.0);
    tc.check(res_l.commit_batch.mode == CommitMode::Tracking &&
                 res_l.commit_batch.reference_image == nullptr &&
                 res_l.commit_batch.observed_texels.empty(),
             "estimate_l_only_batch", 0.0, 0.0);
    tc.check(pose_translation_error(res_l.final_state, sc.truth) < 0.02, "estimate_l_only_pos_err",
             pose_translation_error(res_l.final_state, sc.truth), 0.02);
    const double prior_mut2 = (prior_before.rot_end - sc.frame.prior.rot_end).cwiseAbs().maxCoeff() +
                              (prior_before.pos_end - sc.frame.prior.pos_end).norm();
    tc.check(prior_mut2 == 0.0, "estimate_l_prior_unchanged", prior_mut2, 0.0);

    // 3) Reject：reset 代际不匹配 / 空点
    LidarFrameInput bad_reset = sc.frame;
    bad_reset.reset_generation = 99;
    const FrameEstimationResult r_reset = est.estimate_frame(sc.view, bad_reset, &sc.image, live);
    tc.check(!r_reset.state_valid && r_reset.commit_batch.mode == CommitMode::Reject,
             "estimate_reject_reset_mismatch", 0.0, 0.0);
    LidarFrameInput empty_pts = sc.frame;
    empty_pts.points_body.clear();
    const FrameEstimationResult r_empty = est.estimate_frame(sc.view, empty_pts, &sc.image, live);
    tc.check(!r_empty.state_valid && r_empty.commit_batch.mode == CommitMode::Reject,
             "estimate_reject_empty_points", 0.0, 0.0);

    // 4) Bootstrap：跟踪集为空且仅初始化期开放
    FrozenFrontendMapView boot_view = sc.view;
    boot_view.tracking_surfaces.clear();
    boot_view.id_to_index.clear();
    boot_view.voxel_to_indices.clear();
    boot_view.bootstrap_allowed = false;
    const FrameEstimationResult r_boot_closed = est.estimate_frame(boot_view, sc.frame, &sc.image, live);
    tc.check(!r_boot_closed.state_valid && r_boot_closed.commit_batch.mode == CommitMode::Reject,
             "estimate_bootstrap_closed", 0.0, 0.0);
    boot_view.bootstrap_allowed = true;
    const FrameEstimationResult r_boot = est.estimate_frame(boot_view, sc.frame, &sc.image, live);
    tc.check(r_boot.state_valid && !r_boot.converged && r_boot.commit_batch.mode == CommitMode::Bootstrap,
             "estimate_bootstrap_open", 0.0, 0.0);
    tc.check(r_boot.commit_batch.static_lidar_points.empty() &&
                 r_boot.commit_batch.candidate_lidar_points.size() == sc.total_points,
             "estimate_bootstrap_points",
             std::abs(static_cast<int>(r_boot.commit_batch.candidate_lidar_points.size()) -
                      static_cast<int>(sc.total_points)), 0.0);
    tc.check((r_boot.final_state.pos_end - sc.prior.pos_end).norm() == 0.0 &&
                 (r_boot.final_state.rot_end - sc.prior.rot_end).cwiseAbs().maxCoeff() == 0.0,
             "estimate_bootstrap_prior_state", 0.0, 0.0);
    tc.check(r_boot.commit_batch.reference_image != nullptr, "estimate_bootstrap_ref_image", 0.0, 0.0);
}

void test_external_plane(TestContext &tc) {
    LiveSurfaceFrame live;
    LiveSurfaceFrame::Snapshot snap;
    snap.generation = 1;
    snap.health_flags = embodied_navigation::live_map_shm::kHealthCovarianceValid;
    snap.T_world_odom = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    auto &plane = snap.surfaces.emplace_back();
    plane.physical_group_hash = 17;
    plane.normal_xyz[0] = plane.static_prior = 1;
    plane.center_xyz[0] = 2; plane.offset_W = -2;
    std::fill_n(plane.bounds_min, 3, -3.);
    std::fill_n(plane.bounds_max, 3, 3.);
    LidarFrameInput frame;
    frame.prior = make_state(Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), 1.);
    frame.prior.cov *= 0.01;
    auto &pt = frame.points_body.emplace_back();
    pt.point_i = pt.point_w = Eigen::Vector3d(2., 0., 0.);
    pt.cov_I = Eigen::Matrix3d::Identity() * 1e-4;
    UnifiedFrontendEstimatorConfig cfg; cfg.chi2_gate = 9.;
    const auto matched = [&](double x) {
        live.prepare(&snap, 1);
        auto state = frame.prior; state.pos_end.x() = x;
        FrameEstimationResult diag;
        const auto groups = UnifiedFrontendEstimator(cfg).verify_and_associate_geometry({}, frame, state, live, diag);
        tc.check(diag.mean_nis <= cfg.chi2_gate, "P1-1 外部面创新不得超门", diag.mean_nis, cfg.chi2_gate);
        return groups.size();
    };
    tc.check(matched(0.) == 1 && !live.hasBoxes() && live.hasPriors(), "P1-1 无框静态面", 0, 0);
    auto &box = snap.dynamic_boxes.emplace_back(); box.valid_until_ns = -1;
    box.bounds_min[0] = 9; box.bounds_max[0] = 10;
    tc.check(matched(0.) == 1 && matched(.25) == 0, "P1-1 无关框与终态越界", 0, 0);
    tc.check(matched(.04) == 1, "P1-1 创新方差包含外部面噪声", 0, 0);
    cfg.chi2_gate = .1;
    tc.check(matched(.04) == 0 && live.lastScanPriorCount() == 0, "P1-1 距离门内仍须复核创新", 0, 0);
}

void test_cached_saturation(TestContext &tc) {
    FrozenFrontendMapView map;
    auto &s = map.tracking_surfaces.emplace_back();
    s.surface_id = 1; s.state = LifecycleState::Verified; map.id_to_index[1] = 0;
    auto &tf = s.tangent_frame;
    s.center_W = tf.anchor_W = Eigen::Vector3d(0., 0., 2.);
    tf.has_valid_basis = true; tf.support_cols = 4; tf.support_cell_m = .1;
    tf.uv_min_m.setConstant(-.2); tf.uv_max_m.setConstant(.2); tf.support_mask.assign(16, 1);
    auto patch = std::make_shared<SurfaceTexelPatch>();
    patch->surface_id = 1; patch->grid_u = patch->grid_v = 1;
    auto &texel = patch->texels.emplace_back();
    texel.history_precision = 1. / 484.; texel.mean = 240.; s.texels.push_back(patch);
    CurrentImage im; im.fx = im.fy = 200.; im.cx = im.cy = 32.;
    im.rectified_gray = cv::Mat(64, 64, CV_8UC1);
    for (int u = 0; u < 64; ++u) im.rectified_gray.col(u).setTo(std::min(255, 144 + 3 * u));
    UnifiedFrontendEstimatorConfig cfg; cfg.visual_selection.min_grad_norm = 2.;
    const auto pyr = build_image_pyramid(im.rectified_gray);
    auto x = make_state(Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), 1.);
    const auto first = select_weak_subspace_texels_impl(cfg, map, {}, im, pyr, x, {}, {});
    tc.check(first.rows.size() == 1, "P1-5 初选历史行", 0, 0);
    x.pos_end.x() = -.06;
    const auto cached = evaluate_selected_texels_impl(cfg, map, {}, im, pyr, x, {}, first.selected, true);
    const auto fresh = select_weak_subspace_texels_impl(cfg, map, {}, im, pyr, x, {}, {});
    tc.check(cached.rows.empty() && cached.evaluated.empty() && fresh.selected.empty(),
             "P1-5 渐亮图饱和终态与重选一致", 0, 0);
    im.rectified_gray.setTo(240);
    const auto flat = build_image_pyramid(im.rectified_gray);
    tc.check(evaluate_selected_texels_impl(cfg, map, {}, im, flat, x, {}, first.selected, true).evaluated.empty(),
             "P1-5 非饱和零梯度同样拒绝", 0, 0);
}

} // namespace

int main() {
    TestContext tc;
    double max_joint_err = 0.0, max_pos_err = 0.0, max_rot_err = 0.0;
    test_external_plane(tc);
    test_cached_saturation(tc);
    test_joint_dense(tc, max_joint_err);
    test_estimate_frame(tc, max_pos_err, max_rot_err);
    std::cout << std::setprecision(6) << std::scientific;
    std::cout << "[joint] max_err dense=" << max_joint_err << " pos_err=" << max_pos_err
              << " rot_err=" << max_rot_err << "\n";
    std::ostringstream os;
    os << std::setprecision(6);
    if (tc.failures == 0) {
        os << "{\"test\":\"unified_frontend_estimator_joint\",\"result\":\"PASS\","
           << "\"max_dense_err\":" << max_joint_err << ",\"max_pos_err\":" << max_pos_err
           << ",\"max_rot_err\":" << max_rot_err << "}";
        std::cout << os.str() << "\n";
        return 0;
    }
    os << "{\"test\":\"unified_frontend_estimator_joint\",\"result\":\"FAIL\",\"failures\":"
       << tc.failures << "}";
    std::cout << os.str() << "\n";
    return 1;
}
