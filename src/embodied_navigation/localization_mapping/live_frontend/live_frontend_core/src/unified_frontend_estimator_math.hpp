#pragma once

// 统一前端估计器内部纯数学原语：状态流形、平面线性化、激光矩与 3x3 Woodbury 消元。
// 本头文件只依赖 Eigen 与公开状态结构，供各实现翻译单元与数值对拍测试直接复用。

#include "unified_frontend_estimator.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>

namespace embodied_navigation::live_frontend::estimator_internal {

using Mat19 = Eigen::Matrix<double, 19, 19>;
using Vec19 = Eigen::Matrix<double, 19, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Vec6 = Eigen::Matrix<double, 6, 1>;

constexpr double kPi = 3.14159265358979323846;

inline Eigen::Matrix<double, 6, 6> lidar_scale_matrix(double scale_l0) noexcept {
    Eigen::Matrix<double, 6, 6> D = Eigen::Matrix<double, 6, 6>::Identity();
    D.topLeftCorner<3, 3>() *= 1.0 / std::max(1e-3, scale_l0);
    return D;
}

// 反对称矩阵 [v]_x。
inline Eigen::Matrix3d skew(const Eigen::Vector3d &v) noexcept {
    Eigen::Matrix3d S;
    S << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
    return S;
}

// SO(3) 指数映射（Rodrigues），与 StatesGroup::operator+ 的右乘旋转约定一致。
inline Eigen::Matrix3d exp_so3(const Eigen::Vector3d &w) noexcept {
    const double angle = w.norm();
    if (angle < 1e-12) {
        return Eigen::Matrix3d::Identity() + skew(w);
    }
    const Eigen::Vector3d axis = w / angle;
    const Eigen::Matrix3d K = skew(axis);
    return Eigen::Matrix3d::Identity() + std::sin(angle) * K + (1.0 - std::cos(angle)) * K * K;
}

// SO(3) 对数映射，返回角轴向量（角度在 [0, pi]）。
inline Eigen::Vector3d log_so3(const Eigen::Matrix3d &R) noexcept {
    const double cos_angle = std::clamp(0.5 * (R.trace() - 1.0), -1.0, 1.0);
    const double angle = std::acos(cos_angle);
    const Eigen::Matrix3d anti = R - R.transpose();
    const Eigen::Vector3d vee(anti(2, 1), anti(0, 2), anti(1, 0));
    if (angle < 1e-8) {
        return 0.5 * vee;
    }
    if (angle < kPi - 1e-6) {
        return (angle / (2.0 * std::sin(angle))) * vee;
    }
    // 接近 180 度：由特征值为 +1 的轴构造，避免 sin(angle) 除零。
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(0.5 * (R + R.transpose()));
    if (es.info() != Eigen::Success) {
        return Eigen::Vector3d::Zero();
    }
    Eigen::Vector3d axis = es.eigenvectors().col(2).normalized();
    if (axis.dot(vee) < 0.0) {
        axis = -axis;
    }
    return angle * axis;
}

// 右雅可比逆 J_r^{-1}(theta)=I+0.5[theta]_x+(1-(alpha/2)cot(alpha/2))/alpha^2 [theta]_x^2。
inline Eigen::Matrix3d right_jacobian_inv(const Eigen::Vector3d &theta) noexcept {
    const double alpha = theta.norm();
    double coeff = 0.0;
    if (alpha < 1e-6) {
        coeff = 1.0 / 12.0 + alpha * alpha / 720.0;
    } else {
        coeff = (1.0 - 0.5 * alpha / std::tan(0.5 * alpha)) / (alpha * alpha);
    }
    const Eigen::Matrix3d K = skew(theta);
    return Eigen::Matrix3d::Identity() + 0.5 * K + coeff * K * K;
}

// 右雅可比 J_r(theta)=J_r^{-1}(theta)^{-1}；前 6 维搬运用它。
inline Eigen::Matrix3d right_jacobian(const Eigen::Vector3d &theta) noexcept {
    const Eigen::Matrix3d inv = right_jacobian_inv(theta);
    return inv.inverse();
}

// 状态右扰动：旋转右乘 Exp(delta_phi)，其余分量加性。
inline StatesGroup apply_state_delta(const StatesGroup &x, const Vec19 &delta) noexcept {
    StatesGroup out(x);
    out.rot_end = x.rot_end * exp_so3(delta.head<3>());
    out.pos_end = x.pos_end + delta.segment<3>(3);
    out.inv_expo_time = x.inv_expo_time + delta(6);
    out.vel_end = x.vel_end + delta.segment<3>(7);
    out.bias_g = x.bias_g + delta.segment<3>(10);
    out.bias_a = x.bias_a + delta.segment<3>(13);
    out.gravity = x.gravity + delta.segment<3>(16);
    return out;
}

// 相对先验的状态差 x ⊟ prior：旋转取 Log((R^-)^T R)，其余分量作差。
inline Vec19 state_boxminus(const StatesGroup &x, const StatesGroup &prior) noexcept {
    Vec19 r;
    r.head<3>() = log_so3(prior.rot_end.transpose() * x.rot_end);
    r.segment<3>(3) = x.pos_end - prior.pos_end;
    r(6) = x.inv_expo_time - prior.inv_expo_time;
    r.segment<3>(7) = x.vel_end - prior.vel_end;
    r.segment<3>(10) = x.bias_g - prior.bias_g;
    r.segment<3>(13) = x.bias_a - prior.bias_a;
    r.segment<3>(16) = x.gravity - prior.gravity;
    return r;
}

inline bool rotation_is_orthonormal(const Eigen::Matrix3d &R) noexcept {
    if (!R.allFinite()) {
        return false;
    }
    const Eigen::Matrix3d dev = R.transpose() * R - Eigen::Matrix3d::Identity();
    return dev.cwiseAbs().maxCoeff() < 1e-6 && R.determinant() > 0.0;
}

// 先验有限性校验：所有状态分量有限、旋转正交、协方差有限对称。
inline bool prior_is_finite(const StatesGroup &prior) noexcept {
    return prior.rot_end.allFinite() && rotation_is_orthonormal(prior.rot_end) &&
           prior.pos_end.allFinite() && prior.vel_end.allFinite() &&
           prior.bias_g.allFinite() && prior.bias_a.allFinite() && prior.gravity.allFinite() &&
           std::isfinite(prior.inv_expo_time) && prior.cov.allFinite() &&
           (prior.cov - prior.cov.transpose()).cwiseAbs().maxCoeff() < 1e-6;
}

// 先验协方差是否严格正定（LLT 成功）。
inline bool prior_cov_is_spd(const StatesGroup &prior) noexcept {
    const Mat19 P = 0.5 * (prior.cov + prior.cov.transpose());
    if (!P.allFinite()) {
        return false;
    }
    Eigen::LLT<Mat19> llt(P);
    return llt.info() == Eigen::Success;
}

// J_kappa=diag(J_r^{-1}(theta), I_16)，theta=Log((R^-)^T R_k)。
inline Mat19 prior_jacobian(const StatesGroup &prior, const StatesGroup &x_k) noexcept {
    const Eigen::Vector3d theta = log_so3(prior.rot_end.transpose() * x_k.rot_end);
    Mat19 J = Mat19::Identity();
    J.topLeftCorner<3, 3>() = right_jacobian_inv(theta);
    return J;
}

struct PriorNormalEquations {
    Mat19 Lambda0 = Mat19::Zero();
    Vec19 g0 = Vec19::Zero();
    bool valid = false;
};

// 先验法方程：Lambda0=J_kappa^T P^{-1} J_kappa，g0=J_kappa^T P^{-1} r0。
inline PriorNormalEquations prior_normal_equations(const StatesGroup &prior,
                                                   const StatesGroup &x_k) noexcept {
    PriorNormalEquations out;
    const Mat19 P = 0.5 * (prior.cov + prior.cov.transpose());
    if (!P.allFinite()) {
        return out;
    }
    Eigen::LDLT<Mat19> ldlt(P);
    if (ldlt.info() != Eigen::Success) {
        return out;
    }
    const Mat19 P_inv = ldlt.solve(Mat19::Identity());
    if (!P_inv.allFinite()) {
        return out;
    }
    const Mat19 J = prior_jacobian(prior, x_k);
    const Vec19 r0 = state_boxminus(x_k, prior);
    out.Lambda0 = J.transpose() * P_inv * J;
    out.Lambda0 = 0.5 * (out.Lambda0 + out.Lambda0.transpose());
    out.g0 = J.transpose() * P_inv * r0;
    out.valid = out.Lambda0.allFinite() && out.g0.allFinite();
    return out;
}

// 共享平面几何与协方差：eta=(delta_nu1, delta_nu2, delta_h) 定义在质心 q=center 与切基 E=[e1,e2]。
struct SurfacePlane {
    uint64_t surface_id = 0;
    uint64_t source_group_id = 0;
    Eigen::Vector3d center = Eigen::Vector3d::Zero();      // q：共享误差消元与面扰动定义点
    Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();     // n（单位法向）
    Eigen::Vector3d e1 = Eigen::Vector3d::UnitX();         // 稳定切基列 e1
    Eigen::Vector3d e2 = Eigen::Vector3d::UnitY();         // 稳定切基列 e2
    Eigen::Vector3d anchor = Eigen::Vector3d::Zero();      // q0：纹理切向坐标原点（允许 q0 != q）
    Eigen::Matrix3d sigma_pi_eff = Eigen::Matrix3d::Zero();// 已乘 tracking_variance_scale；已知面为零矩阵
    uint32_t capture_count = 0;
    double static_prior = 0.5;
    double extra_point_variance = 0.0; // LVFT 外部平面方差（并入 R_ind）
    bool is_lvft = false;
    // 生命周期与运动反证计数：单源关键组独立静态佐证豁免与运动反证诊断使用。
    unified_map::LifecycleState state = unified_map::LifecycleState::Candidate;
    uint32_t consistent_motion_frames = 0;
};

// 面线性化：a=[R^T n; n^T(t-q)]，B=[[ -[R^T n]_x, 0],[0, n]]，F=[[R^T E, 0],[(t-q)^T E, -1]]。
struct PlaneLinearization {
    Eigen::Vector3d n = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d R_T_n = Eigen::Vector3d::Zero();
    Eigen::Matrix<double, 3, 2> R_T_E = Eigen::Matrix<double, 3, 2>::Zero();
    Eigen::RowVector2d t_minus_q_T_E = Eigen::RowVector2d::Zero();
    Eigen::Matrix<double, 4, 1> a = Eigen::Matrix<double, 4, 1>::Zero();
    Eigen::Matrix<double, 6, 4> B = Eigen::Matrix<double, 6, 4>::Zero();
    Eigen::Matrix<double, 4, 3> F = Eigen::Matrix<double, 4, 3>::Zero();
};

inline PlaneLinearization make_plane_linearization(const SurfacePlane &plane,
                                                   const StatesGroup &state) noexcept {
    PlaneLinearization lin;
    Eigen::Matrix<double, 3, 2> E;
    E.col(0) = plane.e1;
    E.col(1) = plane.e2;
    lin.n = plane.normal;
    lin.R_T_n = state.rot_end.transpose() * plane.normal;
    lin.R_T_E = state.rot_end.transpose() * E;
    lin.t_minus_q_T_E = (state.pos_end - plane.center).transpose() * E;
    lin.a.head<3>() = lin.R_T_n;
    lin.a(3) = plane.normal.dot(state.pos_end - plane.center);
    lin.B.topLeftCorner<3, 3>() = -skew(lin.R_T_n);
    lin.B.block<3, 1>(3, 3) = plane.normal;
    lin.F.block<3, 2>(0, 0) = lin.R_T_E;
    lin.F.block<1, 2>(3, 0) = lin.t_minus_q_T_E;
    lin.F(3, 2) = -1.0;
    return lin;
}

// 单点激光行：残差 e_i、状态雅可比 J_i、面扰动行 A_i、独立方差 R_ind 与 Huber 权重 w_i。
struct LidarPointEval {
    double residual = 0.0;
    Eigen::Matrix<double, 1, 6> J_i = Eigen::Matrix<double, 1, 6>::Zero();
    Eigen::RowVector3d A_i = Eigen::RowVector3d::Zero();
    double projected_var = 0.0; // s_{p,i}^2 = n^T R cov_I R^T n
    double R_ind = 0.0;         // s_{p,i}^2 + sigma_model^2 + extra_variance
    double huber_weight = 1.0;  // w_rho,i
    double weight = 0.0;        // w_i = w_rho,i / R_ind
};

inline LidarPointEval eval_lidar_point(const PlaneLinearization &lin, const pointWithVar &point,
                                       double sigma_model, double huber_delta,
                                       double extra_variance = 0.0) noexcept {
    LidarPointEval out;
    const Eigen::Vector3d &p = point.point_i;
    out.residual = lin.R_T_n.dot(p) + lin.a(3);
    const Eigen::Vector3d rot_part = p.cross(lin.R_T_n);
    out.J_i.head<3>() = rot_part.transpose();
    out.J_i.tail<3>() = lin.n.transpose();
    out.A_i.head<2>() = p.transpose() * lin.R_T_E + lin.t_minus_q_T_E;
    out.A_i(2) = -1.0;
    out.projected_var = std::max(0.0, lin.R_T_n.dot(point.cov_I * lin.R_T_n));
    double r_ind = out.projected_var + sigma_model * sigma_model + extra_variance;
    if (!std::isfinite(r_ind) || r_ind <= 1e-18) {
        r_ind = 1e-12;
    }
    out.R_ind = r_ind;
    const double abs_e = std::abs(out.residual);
    if (huber_delta > 0.0) {
        const double delta_thresh = huber_delta * std::sqrt(r_ind);
        out.huber_weight = (abs_e <= delta_thresh) ? 1.0 : delta_thresh / abs_e;
    } else {
        out.huber_weight = 1.0;
    }
    out.weight = out.huber_weight / r_ind;
    return out;
}

// 由点集重算 10 标量矩 M=sum w_i z_i z_i^T（不得跨轮复用）。
struct LidarMomentResult {
    Eigen::Matrix4d M = Eigen::Matrix4d::Zero();
    double quadratic_cost = 0.0; // 0.5 * a^T M a（Huber 加权未消元平方代价）
    size_t used_points = 0;
};

inline LidarMomentResult accumulate_lidar_moment(const PlaneLinearization &lin,
                                                 const std::vector<size_t> &indices,
                                                 const std::vector<pointWithVar> &points,
                                                 double sigma_model, double huber_delta,
                                                 double extra_variance = 0.0) noexcept {
    LidarMomentResult out;
    for (const size_t idx : indices) {
        if (idx >= points.size()) {
            continue;
        }
        const LidarPointEval eval =
            eval_lidar_point(lin, points[idx], sigma_model, huber_delta, extra_variance);
        if (!(eval.weight > 0.0) || !std::isfinite(eval.weight)) {
            continue;
        }
        Eigen::Vector4d z;
        z.head<3>() = points[idx].point_i;
        z(3) = 1.0;
        out.M.noalias() += eval.weight * (z * z.transpose());
        ++out.used_points;
    }
    out.M = 0.5 * (out.M + out.M.transpose());
    out.quadratic_cost = 0.5 * lin.a.dot(out.M * lin.a);
    return out;
}

// 取 sigma_pi_eff 的正特征根列 S（3xr），使 S S^T 等于 sigma_pi_eff 在正谱子空间上的投影。
// 零方差/秩亏方向不消元：r=0 时 M_eff=M，与“已知平面不消元”一致。
inline Eigen::MatrixXd sigma_pi_sqrt_columns(const Eigen::Matrix3d &sigma_pi_eff, int *rank_out) {
    const Eigen::Matrix3d sym = 0.5 * (sigma_pi_eff + sigma_pi_eff.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(sym);
    if (es.info() != Eigen::Success) {
        if (rank_out) {
            *rank_out = 0;
        }
        return Eigen::MatrixXd(3, 0);
    }
    const Eigen::Vector3d evals = es.eigenvalues().cwiseMax(0.0);
    const double thresh = 1e-12 * std::max(1.0, evals(2));
    int rank = 0;
    for (int i = 0; i < 3; ++i) {
        if (evals(i) > thresh) {
            ++rank;
        }
    }
    Eigen::MatrixXd S(3, rank);
    int col = 0;
    for (int i = 0; i < 3; ++i) {
        if (evals(i) > thresh) {
            S.col(col++) = es.eigenvectors().col(i) * std::sqrt(evals(i));
        }
    }
    if (rank_out) {
        *rank_out = rank;
    }
    return S;
}

// 3x3 Woodbury 共享误差消元：M_eff=M-(M FS)(I+(FS)^T M (FS))^{-1}(FS)^T M。
struct MomentCompression {
    Eigen::Matrix4d M_eff = Eigen::Matrix4d::Zero();
    Mat6 H_L = Mat6::Zero();
    Vec6 g_L = Vec6::Zero();
    Vec6 b_L = Vec6::Zero();
    double E_L = 0.0;
    int eliminated_rank = 0;
};

inline MomentCompression compress_moment(const Eigen::Matrix4d &M_in, const Eigen::Vector4d &a,
                                         const Eigen::Matrix<double, 6, 4> &B,
                                         const Eigen::Matrix<double, 4, 3> &F,
                                         const Eigen::Matrix3d &sigma_pi_eff) {
    MomentCompression out;
    const Eigen::Matrix4d M = 0.5 * (M_in + M_in.transpose());
    int rank = 0;
    const Eigen::MatrixXd S = sigma_pi_sqrt_columns(sigma_pi_eff, &rank);
    out.eliminated_rank = rank;
    if (rank == 0) {
        out.M_eff = M;
    } else {
        const Eigen::MatrixXd FS = F * S;                       // 4 x r
        const Eigen::MatrixXd W = M * FS;                       // 4 x r
        Eigen::MatrixXd G = Eigen::MatrixXd::Identity(rank, rank) + FS.transpose() * M * FS;
        G = 0.5 * (G + G.transpose());
        Eigen::LDLT<Eigen::MatrixXd> ldlt(G);
        if (ldlt.info() != Eigen::Success) {
            out.M_eff = M;
            out.eliminated_rank = 0;
        } else {
            const Eigen::MatrixXd X = ldlt.solve(W.transpose()); // r x 4
            out.M_eff = M - W * X;
            out.M_eff = 0.5 * (out.M_eff + out.M_eff.transpose());
        }
    }
    out.H_L = B * out.M_eff * B.transpose();
    out.H_L = 0.5 * (out.H_L + out.H_L.transpose());
    out.g_L = B * out.M_eff * a;
    out.b_L = -out.g_L;
    out.E_L = a.dot(out.M_eff * a);
    return out;
}

// 视觉潜变量有效权：w_eff = w_c h / (w_c + h)，等价于 K/(1+K) 相对权。
struct VisualWeight {
    double w_c = 0.0;
    double w_eff = 0.0;
    double sigma_ind2 = 0.0;
};

inline VisualWeight effective_visual_weight(double h, double a, double sigma_I) noexcept {
    VisualWeight out;
    const double a2 = a * a;
    const double sig2 = sigma_I * sigma_I;
    if (!(a2 > 0.0) || !(sig2 > 0.0) || !std::isfinite(a2) || !std::isfinite(sig2)) {
        return out;
    }
    out.w_c = 1.0 / (a2 * sig2);
    const double hh = std::max(0.0, h);
    if (!(hh > 0.0)) {
        return out;
    }
    out.w_eff = out.w_c * hh / (out.w_c + hh);
    out.sigma_ind2 = (out.w_eff > 0.0) ? 1.0 / out.w_eff : 0.0;
    return out;
}

// 收敛判据：旋转步长（rad）与平移步长（m）同时小于阈值。
inline bool step_converged(const Vec19 &delta, double rot_converge_deg,
                           double trans_converge_cm) noexcept {
    const double rot = delta.head<3>().norm();
    const double trans = delta.segment<3>(3).norm();
    return rot <= rot_converge_deg * kPi / 180.0 && trans <= trans_converge_cm * 1e-2;
}

} // namespace embodied_navigation::live_frontend::estimator_internal
