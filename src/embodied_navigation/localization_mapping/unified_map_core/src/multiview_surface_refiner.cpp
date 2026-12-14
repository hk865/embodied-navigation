#include "multiview_linearization.hpp"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <set>

namespace embodied_navigation::unified_map {
namespace refinement_detail {
constexpr double kEps = 1e-12;
constexpr double kMinDepthM = 0.05;
constexpr double kMaxBetaStep = 40.0;

// se(3) 指数映射：xi=[omega(3), v(3)]，返回作用于世界点的左增量 T=Exp(xi)。
Eigen::Isometry3d exp_se3(const Vec6 &xi) noexcept {
    const Vec3 omega = xi.head<3>(); const Vec3 v = xi.tail<3>(); const double theta = omega.norm(); const Mat3 K = skew(omega);
    Mat3 R = Mat3::Identity(); Mat3 V = Mat3::Identity();
    if (theta < 1e-7) {
        R += K; V += 0.5 * K;
    } else {
        const double t2 = theta * theta; const double t3 = t2 * theta; R += (std::sin(theta) / theta) * K + ((1.0 - std::cos(theta)) / t2) * (K * K);
        V += ((1.0 - std::cos(theta)) / t2) * K + ((theta - std::sin(theta)) / t3) * (K * K);
    }
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity(); T.linear() = R; T.translation() = V * v;
    return T;
}
// 加法更新的导数满足 Exp(ξ + dξ) ≈ Exp(J_l(ξ) dξ) Exp(ξ)。
// 排列为 [ω, v]，用 ad 的级数同时计算转动与平移耦合项。
Mat6 se3_left_jacobian(const Vec6 &xi) noexcept {
    Mat6 ad = Mat6::Zero();
    ad.topLeftCorner<3, 3>() = ad.bottomRightCorner<3, 3>() = skew(xi.head<3>());
    ad.bottomLeftCorner<3, 3>() = skew(xi.tail<3>());
    Mat6 sum = Mat6::Identity(), term = sum;
    for (int k = 1; k <= 20; ++k) {
        term = (term * ad) / static_cast<double>(k + 1);
        sum += term;
        if (term.squaredNorm() < 1e-32) break;
    }
    return sum;
}

Vec2 patch_sample_uv(const RawVisualObservation &obs, int py, int px) noexcept {
    const double half = 0.5 * static_cast<double>(obs.patch_side - 1);
    return Vec2(obs.uv_px.x() + px - half, obs.uv_px.y() + py - half);
}
// 平均梯度能量；ROI 可用时用双线性梯度，否则退回上游 grad_uv。
double calculate_gradient_energy(const RawVisualObservation &obs) noexcept {
    const int side = static_cast<int>(obs.patch_side);
    if (side <= 0 || obs.reference_patch.size() != static_cast<size_t>(side) * side) { return obs.grad_uv.squaredNorm(); }
    double sum = 0.0; int count = 0;
    if (obs.roi.valid()) {
        for (int py = 0; py < side; ++py) {
            for (int px = 0; px < side; ++px) {
                const Vec2 uv = patch_sample_uv(obs, py, px); double I = 0.0, gu = 0.0, gv = 0.0;
                if (obs.roi.sample_bilinear(uv.x() - obs.roi_x0, uv.y() - obs.roi_y0, I, gu, gv)) {
                    sum += gu * gu + gv * gv; ++count;
                }
            }
        }
    }
    return count > 0 ? sum / count : obs.grad_uv.squaredNorm();
}
Vec3 camera_center_W(const Eigen::Isometry3d &T_C_W) noexcept {
    return -T_C_W.linear().transpose() * T_C_W.translation();
}
SurfaceGeometry geometry_from_moment(const Moment10d &m, const MultiviewRefinerConfig &cfg, bool require_thickness) noexcept {
    SurfaceGeometry out;
    if (!(m.N > 1e-9)) return out;
    const auto count = static_cast<uint32_t>(std::llround(m.N));
    const auto summary = Cluster10d{m.N, m.s, m.Q, count}.eigen_geometry(cfg.min_lidar_points);
    if (!summary.valid) return out;
    out.center_W = summary.centroid;
    out.normal_W = summary.normal;
    Eigen::Index max_axis = 0;
    out.normal_W.cwiseAbs().maxCoeff(&max_axis);
    if (out.normal_W(max_axis) < 0.0) out.normal_W = -out.normal_W;
    out.offset_W = -out.normal_W.dot(out.center_W);
    out.covariance = (m.Q / m.N) - out.center_W * out.center_W.transpose();
    out.eigenvalues = summary.eigenvalues_asc;
    out.thickness_m = std::sqrt(out.eigenvalues(0));
    out.spectral_gap = summary.spectral_gap;
    out.point_count = count;
    out.valid = out.spectral_gap >= cfg.min_spectral_gap &&
                (!require_thickness || out.thickness_m <= cfg.max_plane_thickness_m);
    return out;
}

// 把有效激光质心投影到拟合平面，保留点云离散度与谱，另存边缘信息。
SurfaceGeometry geometry_from_plane(const Plane &plane, SurfaceGeometry out) noexcept {
    out.normal_W = plane.n;
    out.center_W -= plane.n.dot(out.center_W - plane.c) * plane.n;
    out.offset_W = -plane.n.dot(out.center_W);
    return out;
}
Plane plane_from_geometry(const SurfaceGeometry &g) noexcept {
    return Plane{g.normal_W.normalized(), g.center_W};
}
Plane advance_plane(const Plane &plane, const Eigen::Vector3d &step) noexcept {
    const Mat32 B = tangent_basis(plane.n); Plane out; out.n = (plane.n + B * step.head<2>()).normalized(); out.c = plane.c + out.n * step(2);
    return out;
}
bool intersect_reference_ray(const Plane &plane, const Eigen::Isometry3d &T_W_C_ref, const Vec3 &ray_C, Vec3 &X_W, double &denom, Vec3 &ray_W) noexcept {
    ray_W = T_W_C_ref.linear() * ray_C; denom = plane.n.dot(ray_W);
    if (!(std::abs(denom) > 1e-9)) return false; const double lambda = plane.n.dot(plane.c - T_W_C_ref.translation()) / denom;
    if (!(lambda > kMinDepthM) || !std::isfinite(lambda)) return false; X_W = T_W_C_ref.translation() + lambda * ray_W;
    return X_W.allFinite();
}
bool project_world(const Eigen::Isometry3d &T_C_W, double fx, double fy, double cx, double cy, const Vec3 &X_W, Vec3 &X_c, Vec2 &uv) noexcept {
    X_c = T_C_W * X_W;
    if (!(X_c.z() > kMinDepthM) || !X_c.allFinite()) return false; uv = Vec2(fx * X_c.x() / X_c.z() + cx, fy * X_c.y() / X_c.z() + cy);
    return uv.allFinite();
}
double huber_rho(double r, double delta) noexcept {
    const double a = std::abs(r);
    return a <= delta ? 0.5 * r * r : delta * (a - 0.5 * delta);
}
double huber_weight(double r, double delta) noexcept {
    const double a = std::abs(r);
    return a <= delta ? 1.0 : delta / std::max(a, kEps);
}
// 每个关键帧只用齐次矩一次求和，线搜索和梯度使用同一块残差。
double lidar_rms(const Moment10d &m, const Plane &plane) noexcept {
    const double d = -plane.n.dot(plane.c);
    const double A = plane.n.dot(m.Q * plane.n) + 2.0 * d * plane.n.dot(m.s) + d * d * m.N;
    return std::sqrt(std::max(0.0, A) / m.N);
}

// 单块激光二阶矩的 Huber 点面能量与 GN 法方程；pose 非空时同步构造世界左位姿增量块。
void accumulate_lidar_block(const Moment10d &m, const Plane &plane, const MultiviewRefinerConfig &cfg, Mat3 &Htt, Vec3 &gt, Mat6 *Hxx, Mat63 *Hxt, Vec6 *gx, double &cost) noexcept {
    if (!(m.N > 1e-12) || !m.Q.allFinite() || !m.s.allFinite()) return; const Vec3 &n = plane.n; const Vec3 &c = plane.c; const double d = -n.dot(c);
    const double inv_var = 1.0 / (cfg.lidar_sigma_m * cfg.lidar_sigma_m);
    const double rms = lidar_rms(m, plane);
    const double w = huber_weight(rms, cfg.lidar_huber_delta_m); cost += m.N * huber_rho(rms, cfg.lidar_huber_delta_m) * inv_var;
    const Mat3 Ccov = m.Q - c * m.s.transpose() - m.s * c.transpose() + m.N * (c * c.transpose()); const Mat32 B = tangent_basis(n);
    const Vec3 h = Ccov * n; Vec3 g_theta; g_theta << B.transpose() * h, -m.s.dot(n) - d * m.N; gt += (w * inv_var) * g_theta;
    Mat3 Hblock; Hblock.topLeftCorner<2, 2>() = B.transpose() * Ccov * B;
    Hblock.topRightCorner<2, 1>() = B.transpose() * (m.N * c - m.s); Hblock.bottomLeftCorner<1, 2>() = Hblock.topRightCorner<2, 1>().transpose();
    Hblock(2, 2) = m.N; Htt += (w * inv_var) * Hblock;
    if (Hxx == nullptr) return; const Mat3 Sn = skew(n); const Vec3 sxn = m.s.cross(n); const Mat3 M = -Sn * (m.Q - m.s * c.transpose());
    Hxx->topLeftCorner<3, 3>() += (w * inv_var) * (Sn * m.Q * Sn.transpose()); Hxx->topRightCorner<3, 3>() += (w * inv_var) * (sxn * n.transpose());
    Hxx->bottomLeftCorner<3, 3>() += (w * inv_var) * (n * sxn.transpose());
    Hxx->bottomRightCorner<3, 3>() += (w * inv_var) * (m.N * (n * n.transpose())); Hxt->topLeftCorner<3, 2>() = (w * inv_var) * (M * B);
    Hxt->topRightCorner<3, 1>() = (w * inv_var) * (-sxn); Hxt->bottomLeftCorner<3, 2>() = (w * inv_var) * (n * ((m.s - m.N * c).transpose() * B));
    Hxt->bottomRightCorner<3, 1>() = (w * inv_var) * (-m.N * n); gx->head<3>() = (w * inv_var) * ((m.Q * n + d * m.s).cross(n));
    gx->tail<3>() = (w * inv_var) * (m.s.dot(n) + d * m.N) * n;
}
double lidar_block_cost(const Moment10d &m, const Plane &plane, const MultiviewRefinerConfig &cfg) noexcept {
    if (!(m.N > 1e-12)) return 0.0;
    return m.N * huber_rho(lidar_rms(m, plane), cfg.lidar_huber_delta_m) /
           (cfg.lidar_sigma_m * cfg.lidar_sigma_m);
}
Eigen::Isometry3d effective_aux_camera(const ActiveView &view, const std::map<uint64_t, Vec6> &xi) {
    if (!view.world_pose) return view.aux_T_C_W_orig; const auto it = xi.find(view.aux_keyframe_id);
    return it == xi.end() ? view.aux_T_C_W_orig : view.aux_T_C_W_orig * exp_se3(it->second).inverse();
}
// 单辅助视角 Huber 单应光度残差的 GN 法方程；world_pose 决定 x 为相机系还是世界左位姿增量。
bool accumulate_visual_view(const ActiveView &view, const Plane &plane, const std::map<uint64_t, Vec6> &xi, const MultiviewRefinerConfig &cfg, VisualNormal &out, std::vector<uint8_t> *initial_support) {
    out = VisualNormal{};
    if (view.ref == nullptr || view.aux == nullptr) return false; const RawVisualObservation &ref = *view.ref;
    const RawVisualObservation &aux = *view.aux; const int side = static_cast<int>(ref.patch_side);
    const size_t S = static_cast<size_t>(std::max(0, side)) * static_cast<size_t>(std::max(0, side));
    if (side <= 0 || aux.patch_side != ref.patch_side || !aux.roi.valid() || ref.reference_patch.size() != S || aux.reference_patch.size() != S) return false;
    if (initial_support) initial_support->assign(S, 0);
    const Eigen::Isometry3d T_W_C_ref = view.ref_T_C_W.inverse(); const Eigen::Isometry3d T_C_W_aux = effective_aux_camera(view, xi);
    const Mat3 R_cw_aux = T_C_W_aux.linear();
    const double gain = aux.exposure_a / std::max(1e-6, ref.exposure_a);
    const double offset = aux.exposure_b - gain * ref.exposure_b; const double inv_var = 1.0 / std::max(1e-6, view.sigma2);
    const double hd = cfg.visual_huber_delta_gray; const Mat32 B = tangent_basis(plane.n);
    double raw_cost = 0.0, hbb = 0.0, gb = 0.0; Mat3 Htt = Mat3::Zero(); Vec3 gt = Vec3::Zero(); Mat6 Hxx = Mat6::Zero();
    Mat63 Hxt = Mat63::Zero(); Vec6 gx = Vec6::Zero(), Hxb = Vec6::Zero(); Vec3 Htb = Vec3::Zero(); uint32_t samples = 0;
    for (int py = 0; py < side; ++py) {
        for (int px = 0; px < side; ++px) {
            const size_t idx = static_cast<size_t>(py) * side + px;
            if (!view.support.empty() && !view.support[idx]) continue;
            const Vec2 uv_ref = patch_sample_uv(ref, py, px); const Vec3 ray_C((uv_ref.x() - ref.cx) / ref.fx, (uv_ref.y() - ref.cy) / ref.fy, 1.0);
            Vec3 X_W, ray_W; double denom = 0.0;
            if (!intersect_reference_ray(plane, T_W_C_ref, ray_C, X_W, denom, ray_W)) continue; Vec3 X_c; Vec2 uv_aux;
            if (!project_world(T_C_W_aux, aux.fx, aux.fy, aux.cx, aux.cy, X_W, X_c, uv_aux)) continue; double I_aux = 0.0, gu = 0.0, gv = 0.0;
            if (!aux.roi.sample_bilinear(uv_aux.x() - aux.roi_x0, uv_aux.y() - aux.roi_y0, I_aux, gu, gv)) continue;
            if (initial_support) (*initial_support)[idx] = 1;
            const double I_ref = ref.reference_patch[idx];
            const double r = I_aux - (gain * I_ref + offset + view.beta); const double wh = huber_weight(r, hd);
            raw_cost += view.view_weight * inv_var * huber_rho(r, hd); const double scale = view.view_weight * inv_var * wh;
            const double iz = 1.0 / X_c.z(), iz2 = iz * iz; Eigen::Matrix<double, 2, 3> Jp;
            Jp << aux.fx * iz, 0.0, -aux.fx * X_c.x() * iz2, 0.0, aux.fy * iz, -aux.fy * X_c.y() * iz2; Mat3 JXt;
            JXt.topLeftCorner<3, 2>() = ray_W * (((plane.c - X_W).transpose() * B) / denom); JXt.col(2) = ray_W / denom;
            const Eigen::RowVector3d Jt = (Eigen::RowVector2d(gu, gv) * Jp * R_cw_aux * JXt).eval(); Row6 Jx;
            if (view.world_pose) {
                Eigen::Matrix<double, 3, 6> JX; JX.leftCols<3>() = R_cw_aux * skew(X_W);
                JX.rightCols<3>() = -R_cw_aux; Jx = (Eigen::RowVector2d(gu, gv) * Jp * JX).eval();
            } else {
                Eigen::Matrix<double, 3, 6> JXc; JXc.leftCols<3>() = -skew(X_c);
                JXc.rightCols<3>() = Mat3::Identity(); Jx = (Eigen::RowVector2d(gu, gv) * Jp * JXc).eval();
            }
            Htt += scale * Jt.transpose() * Jt; gt += scale * r * Jt.transpose();
            Hxt += scale * Jx.transpose() * Jt; Hxx += scale * Jx.transpose() * Jx;
            gx += scale * r * Jx.transpose(); Htb += scale * Jt.transpose() * (-1.0); Hxb += scale * Jx.transpose() * (-1.0); hbb += scale;
            gb += scale * r * (-1.0); ++samples;
        }
    }
    // 候选使原来有效的像素离开 ROI 时，不能靠删掉这些残差来降低目标。
    if (!view.support.empty() && samples != std::count(view.support.begin(), view.support.end(), 1)) return false;
    if (samples < cfg.min_visual_samples) return false;
    const double inv_s = 1.0 / samples;
    const double inv_bv = 1.0 / std::max(1e-9, cfg.photometric_bias_sigma * cfg.photometric_bias_sigma);
    out.cost = raw_cost * inv_s + 0.5 * view.beta * view.beta * inv_bv; out.Htt = Htt * inv_s; out.gt = gt * inv_s; out.Hxx = Hxx * inv_s;
    out.Hxt = Hxt * inv_s; out.gx = gx * inv_s; out.Htb = Htb * inv_s; out.Hxb = Hxb * inv_s;
    out.hbb = hbb * inv_s + inv_bv; out.gb = gb * inv_s + view.beta * inv_bv; out.samples = samples;
    return true;
}
void eliminate_beta(VisualNormal &vn) noexcept {
    if (!(vn.hbb > 1e-12)) return; const double ih = 1.0 / vn.hbb;
    vn.Htt -= (vn.Htb * vn.Htb.transpose()) * ih; vn.Hxt -= (vn.Hxb * vn.Htb.transpose()) * ih;
    vn.gt -= vn.Htb * (vn.gb * ih); vn.gx -= vn.Hxb * (vn.gb * ih); vn.Hxx -= (vn.Hxb * vn.Hxb.transpose()) * ih;
}
// 对同一法方程的海森与梯度做消元，包含已加入的位姿先验。
void schur_reduce(const PoseBlock &pb, Mat3 &Htt, Vec3 &gt) {
    const auto factor = pb.Hxx.ldlt();
    const Mat63 map = factor.solve(pb.Hxt);
    Htt -= pb.Hxt.transpose() * map;
    gt -= map.transpose() * pb.gx;
}

struct StateCost {
    double lidar = 0.0, visual = 0.0, prior = 0.0, total = 0.0;
};
double pose_prior_cost(const std::map<uint64_t, Vec6> &xi, const MultiviewRefinerConfig &cfg) noexcept {
    const double ir = 1.0 / std::max(1e-9, cfg.odom_prior_rotation_sigma_rad * cfg.odom_prior_rotation_sigma_rad);
    const double it = 1.0 / std::max(1e-9, cfg.odom_prior_translation_sigma_m * cfg.odom_prior_translation_sigma_m); double cost = 0.0;
    for (const auto &[key, x] : xi) {
        (void)key; cost += 0.5 * (x.head<3>().squaredNorm() * ir + x.tail<3>().squaredNorm() * it);
    }
    return cost;
}
Mat6 diagonal6(double rot_var, double trans_var) noexcept {
    Mat6 info = Mat6::Zero(); info.topLeftCorner<3, 3>() = (1.0 / std::max(1e-9, rot_var)) * Mat3::Identity();
    info.bottomRightCorner<3, 3>() = (1.0 / std::max(1e-9, trans_var)) * Mat3::Identity();
    return info;
}
Mat6 pose_prior_info(const MultiviewRefinerConfig &cfg) noexcept {
    return diagonal6(cfg.odom_prior_rotation_sigma_rad * cfg.odom_prior_rotation_sigma_rad, cfg.odom_prior_translation_sigma_m * cfg.odom_prior_translation_sigma_m);
}
Mat6 fixed_pose_info(const MultiviewRefinerConfig &cfg) noexcept {
    return diagonal6(2.0 * cfg.pose_prior_rotation_sigma_rad * cfg.pose_prior_rotation_sigma_rad, 2.0 * cfg.pose_prior_translation_sigma_m * cfg.pose_prior_translation_sigma_m);
}
// 每个关键帧单独施加 RMS 鲁棒权重，C/D 在零修正处对应相同目标。
// 仅对 D 窗口内的关联帧构造临时矩，不替换原始二阶矩。
double lidar_terms(const SurfaceEvidence &ev, const Plane &plane, const std::map<uint64_t, Vec6> &xi,
                   const MultiviewRefinerConfig &cfg, Mat3 *Htt = nullptr, Vec3 *gt = nullptr,
                   std::map<uint64_t, PoseBlock> *blocks = nullptr) {
    double cost = 0.0;
    for (const auto &[key, frame] : ev.lidar_by_keyframe) {
        const auto x = xi.find(key);
        const bool active = x != xi.end();
        const Moment10d m = active ? frame.moment_W.transformed(exp_se3(x->second)) : frame.moment_W;
        if (!blocks) {
            cost += lidar_block_cost(m, plane, cfg);
        } else {
            PoseBlock *b = active ? &blocks->at(key) : nullptr;
            accumulate_lidar_block(m, plane, cfg, *Htt, *gt, b ? &b->Hxx : nullptr,
                                   b ? &b->Hxt : nullptr, b ? &b->gx : nullptr, cost);
        }
    }
    return cost;
}
struct LinearizedSystem {
    MarginalPlaneSystem plane;
    std::map<uint64_t, PoseBlock> poses;
    std::map<uint64_t, Mat6> left;
    std::vector<VisualNormal> visual;
};

// 偏置按视角消元。固定相机仅在估计后验不确定性时引入相对位姿干扰量，
// 局部相机则在每次迭代和最终重线性化时都与同一关键帧的激光共用位姿块。
LinearizedSystem linearize(const SurfaceEvidence &ev, const std::vector<ActiveView> &views,
                           const Plane &plane, const std::map<uint64_t, Vec6> &xi,
                           const MultiviewRefinerConfig &cfg, bool marginalize_fixed_poses) {
    LinearizedSystem system;
    auto &[Htt, gt] = system.plane;
    for (const auto &[key, x] : xi) system.poses.try_emplace(key);
    lidar_terms(ev, plane, xi, cfg, &Htt, &gt, &system.poses);
    const double lambda = cfg.visual_weight;
    system.visual.resize(views.size());
    for (size_t i = 0; i < views.size(); ++i) {
        const auto &view = views[i];
        accumulate_visual_view(view, plane, xi, cfg, system.visual[i]);
        VisualNormal reduced = system.visual[i];
        eliminate_beta(reduced);
        Htt += lambda * reduced.Htt;
        gt += lambda * reduced.gt;
        if (!view.world_pose && !marginalize_fixed_poses) continue;
        PoseBlock relative;
        PoseBlock &pb = view.world_pose ? system.poses.at(view.aux_keyframe_id) : relative;
        pb.Hxx += lambda * reduced.Hxx;
        pb.Hxt += lambda * reduced.Hxt;
        pb.gx += lambda * reduced.gx;
        if (!view.world_pose) {
            pb.Hxx += view.pose_info;
            schur_reduce(pb, Htt, gt);
        }
    }
    for (auto &[key, pb] : system.poses) {
        const Vec6 &x = xi.at(key);
        const Mat6 &J = system.left.emplace(key, se3_left_jacobian(x)).first->second;
        const Mat6 info = pose_prior_info(cfg);
        pb.Hxx = J.transpose() * pb.Hxx * J + info;
        pb.Hxt = J.transpose() * pb.Hxt;
        pb.gx = J.transpose() * pb.gx + info * x;
        schur_reduce(pb, Htt, gt);
    }
    return system;
}

bool evaluate_state(const SurfaceEvidence &ev, std::vector<ActiveView> &views, const Plane &plane, const std::map<uint64_t, Vec6> &xi, bool local_pose, const MultiviewRefinerConfig &cfg, StateCost &out) {
    out = StateCost{};
    out.lidar = lidar_terms(ev, plane, xi, cfg);
    if (local_pose) out.prior = pose_prior_cost(xi, cfg);
    for (auto &view : views) {
        VisualNormal vn;
        std::vector<uint8_t> support;
        if (!accumulate_visual_view(view, plane, xi, cfg, vn, view.support.empty() ? &support : nullptr)) return false;
        if (view.support.empty()) view.support = std::move(support);
        out.visual += vn.cost;
    }
    out.total = out.lidar + cfg.visual_weight * out.visual + out.prior;
    return std::isfinite(out.total);
}
std::vector<const RawVisualObservation *> track_observations(const SurfaceEvidence &ev, uint64_t track) {
    std::vector<const RawVisualObservation *> out;
    for (const auto &o : ev.visual_observations) { if (o.visual_point_id == track) out.push_back(&o); }
    return out;
}
// 在参考网格上计算曝光归一化纹理加权平均；参考观测权重 1，其余按梯度与视差降权。
bool compute_normalized_appearance(const RawVisualObservation &ref, const std::vector<const RawVisualObservation *> &chosen, const Plane &plane, const MultiviewRefinerConfig &cfg, std::vector<float> &out) {
    const int side = static_cast<int>(ref.patch_side);
    if (side <= 0 || ref.reference_patch.size() != static_cast<size_t>(side) * side) return false; const size_t S = static_cast<size_t>(side) * side;
    out.assign(S, 0.0F); std::vector<double> avg(S, 0.0), wsum(S, 0.0);
    const Eigen::Isometry3d T_W_C_ref = ref.T_C_W.inverse(); const Vec3 C_ref = T_W_C_ref.translation();
    for (const RawVisualObservation *o : chosen) {
        if (o == nullptr) continue; const bool is_ref = (o == &ref); double w = 1.0;
        if (!is_ref) {
            const Vec3 co = camera_center_W(o->T_C_W); const double par = (co - C_ref).norm() / std::max(0.1, (plane.c - C_ref).norm());
            const double wg = o->gradient_energy / (o->gradient_energy + cfg.min_grad_energy);
            w = std::clamp(wg * (0.2 + 0.8 * std::min(1.0, par / cfg.min_parallax_ratio)), 0.05, 1.0);
        }
        for (int py = 0; py < side; ++py) {
            for (int px = 0; px < side; ++px) {
                const size_t idx = static_cast<size_t>(py) * side + px; double value = 0.0;
                if (is_ref) {
                    value = (ref.reference_patch[idx] - ref.exposure_b) / std::max(1e-6, ref.exposure_a);
                } else {
                    if (!o->roi.valid()) continue; const Vec2 uv = patch_sample_uv(ref, py, px);
                    const Vec3 ray_C((uv.x() - ref.cx) / ref.fx, (uv.y() - ref.cy) / ref.fy, 1.0); Vec3 X_W, ray_W; double denom = 0.0;
                    if (!intersect_reference_ray(plane, T_W_C_ref, ray_C, X_W, denom, ray_W)) continue; Vec3 X_c; Vec2 uv_o;
                    if (!project_world(o->T_C_W, o->fx, o->fy, o->cx, o->cy, X_W, X_c, uv_o)) continue; double I = 0.0, gu = 0.0, gv = 0.0;
                    if (!o->roi.sample_bilinear(uv_o.x() - o->roi_x0, uv_o.y() - o->roi_y0, I, gu, gv)) continue;
                    value = (I - o->exposure_b) / std::max(1e-6, o->exposure_a);
                }
                avg[idx] += w * value; wsum[idx] += w;
            }
        }
    }
    for (size_t i = 0; i < S; ++i) {
        if (!(wsum[i] > 1e-9)) return false; out[i] = static_cast<float>(avg[i] / wsum[i]);
    }
    return true;
}
struct SelectedViews {
    uint64_t primary_track_id = 0; const RawVisualObservation *reference = nullptr;
    std::vector<ActiveView> views; std::vector<const RawVisualObservation *> track_obs;
};
SelectedViews select_primary_views(const SurfaceEvidence &ev, const Plane &plane, const MultiviewRefinerConfig &cfg, bool local_pose, size_t max_views) {
    SelectedViews out; uint64_t best_track = 0; uint32_t best_count = 0; double best_grad = -1.0;
    for (const auto &[track, count] : ev.track_counts) {
        const double grad = ev.track_grad_sums.count(track) ? ev.track_grad_sums.at(track) : 0.0;
        if (count > best_count || (count == best_count && grad > best_grad)) {
            best_track = track; best_count = count; best_grad = grad;
        }
    }
    if (best_track == 0 || best_count < 2) return out; out.primary_track_id = best_track;
    for (const auto *o : track_observations(ev, best_track)) {
        const int side = static_cast<int>(o->patch_side);
        if (side > 0 && o->reference_patch.size() == static_cast<size_t>(side) * side) out.track_obs.push_back(o);
    }
    if (local_pose && cfg.max_local_keyframes > 0 && out.track_obs.size() > cfg.max_local_keyframes) { out.track_obs.erase(out.track_obs.begin(), out.track_obs.end() - static_cast<std::ptrdiff_t>(cfg.max_local_keyframes)); }
    if (out.track_obs.size() < 2) return out; out.reference = out.track_obs.front();
    const Vec3 ref_center = camera_center_W(out.reference->T_C_W); const double depth = std::max(0.1, (plane.c - ref_center).norm());
    struct Candidate { const RawVisualObservation *obs; double score; }; std::vector<Candidate> candidates;
    for (const RawVisualObservation *o : out.track_obs) {
        if (o == out.reference || o->patch_side != out.reference->patch_side || !o->roi.valid() || o->gradient_energy < cfg.min_grad_energy) continue;
        const double par = (camera_center_W(o->T_C_W) - ref_center).norm() / depth;
        if (par < cfg.min_parallax_ratio) continue;
        if (local_pose && o->keyframe_id == out.reference->keyframe_id) continue;
        candidates.push_back({o, o->gradient_energy * std::min(1.0, par / cfg.min_parallax_ratio)});
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate &a, const Candidate &b) { return a.score != b.score ? a.score > b.score : a.obs->scan_seq > b.obs->scan_seq; });
    const size_t limit = local_pose
                             ? std::min(max_views, cfg.max_local_keyframes > 0 ? cfg.max_local_keyframes - 1 : 0)
                             : max_views;
    std::set<uint64_t> used_keys;
    for (const Candidate &cand : candidates) {
        if (out.views.size() >= limit) break;
        if (local_pose && used_keys.count(cand.obs->keyframe_id)) continue; ActiveView view; view.ref = out.reference; view.aux = cand.obs;
        view.aux_keyframe_id = cand.obs->keyframe_id; view.ref_T_C_W = out.reference->T_C_W;
        view.aux_T_C_W_orig = cand.obs->T_C_W; view.world_pose = local_pose;
        view.view_weight = std::clamp(cand.obs->gradient_energy / (cand.obs->gradient_energy + cfg.min_grad_energy), cfg.min_view_weight, 1.0);
        view.sigma2 = cfg.visual_sigma_floor * cfg.visual_sigma_floor +
                      std::max(0.0, out.reference->intensity_sigma * out.reference->intensity_sigma);
        view.pose_info = local_pose ? Mat6::Zero() : fixed_pose_info(cfg); used_keys.insert(cand.obs->keyframe_id); out.views.push_back(view);
    }
    return out;
}
} // 命名空间 refinement_detail

using namespace refinement_detail;

const char *multiview_mode_label(MultiviewRefinementMode mode) noexcept {
    switch (mode) {
    case MultiviewRefinementMode::LidarGeometryOnly: return "A";
    case MultiviewRefinementMode::LidarPlusTextureAverage: return "B";
    case MultiviewRefinementMode::JointLidarVisualFixedPose: return "C";
    case MultiviewRefinementMode::JointLidarVisualLocalPose: return "D";
    }
    return "?";
}
const char *multiview_mode_name(MultiviewRefinementMode mode) noexcept {
    switch (mode) {
    case MultiviewRefinementMode::LidarGeometryOnly: return "lidar_geometry_only";
    case MultiviewRefinementMode::LidarPlusTextureAverage: return "lidar_plus_texture_average";
    case MultiviewRefinementMode::JointLidarVisualFixedPose: return "joint_lidar_visual_fixed_pose";
    case MultiviewRefinementMode::JointLidarVisualLocalPose: return "joint_lidar_visual_local_pose";
    }
    return "unknown";
}
Moment10d Moment10d::from_cluster(const Cluster10d &cluster) noexcept {
    Moment10d out; out.Q = cluster.second_moment; out.s = cluster.first_moment; out.N = cluster.weight_sum;
    return out;
}
Eigen::Matrix4d Moment10d::homogeneous() const noexcept {
    Eigen::Matrix4d M = Eigen::Matrix4d::Zero(); M.topLeftCorner<3, 3>() = Q;
    M.topRightCorner<3, 1>() = s; M.bottomLeftCorner<1, 3>() = s.transpose(); M(3, 3) = N;
    return M;
}
Moment10d Moment10d::transformed(const Eigen::Isometry3d &T) const noexcept {
    return from_cluster(Cluster10d{N, s, Q}.transformed(T));
}
Moment10d &Moment10d::operator+=(const Moment10d &other) noexcept {
    Q += other.Q; s += other.s; N += other.N;
    return *this;
}
Moment10d &Moment10d::operator-=(const Moment10d &other) noexcept {
    Q -= other.Q; s -= other.s; N -= other.N;
    return *this;
}
MultiviewSurfaceRefiner::MultiviewSurfaceRefiner(MultiviewRefinementMode mode, MultiviewRefinerConfig config)
    : mode_(mode), config_(std::move(config)) {}
std::vector<uint64_t> MultiviewSurfaceRefiner::ingest_frame( const ObservationFrameRecord &frame, const Eigen::Isometry3d &T_W_I_eval, const Eigen::Isometry3d &T_C_W_eval) {
    const uint64_t obs_key = observation_key_for_frame(frame);
    std::map<uint64_t, Cluster10d> clusters;
    // 复用归档的正几何准入位。其余静态点只能作留出探针。
    if (frame.map_lidar_admitted) {
        for (const auto &p : frame.lidar_points) {
            if (p.is_static && p.surface_id != 0) clusters[p.surface_id].add_point(p.point_I);
        }
    }
    std::set<uint64_t> touched;
    for (const auto &[surface_id, cluster] : clusters) {
        SurfaceEvidence &ev = evidence_[surface_id];
        ev.surface_id = surface_id;
        KeyframeLidarEvidence kf;
        kf.keyframe_id = obs_key;
        kf.scan_seq = frame.scan_seq;
        kf.raw_keyframe_id = frame.keyframe_id;
        kf.stamp_ns = frame.stamp_ns;
        kf.T_W_I = T_W_I_eval;
        kf.raw_cluster_I = cluster;
        kf.moment_W = Moment10d::from_cluster(cluster.transformed(T_W_I_eval));
        ev.raw_total_moment_W += kf.moment_W;
        if (ev.lidar_by_keyframe.find(obs_key) == ev.lidar_by_keyframe.end()) {
            ev.lidar_by_keyframe.emplace(obs_key, kf);
        } else {
            kf.keyframe_id = kFallbackObservationKeyBit | frame.scan_seq; ev.lidar_by_keyframe.emplace(kf.keyframe_id, kf);
        }
        ++ev.observation_count; touched.insert(surface_id);
    }
    if (config_.enable_visual && frame.has_camera) {
        std::set<uint64_t> visual_counted;
        for (const auto &patch : frame.visual_patches) {
            if (patch.surface_id == 0) continue; SurfaceEvidence &ev = evidence_[patch.surface_id];
            ev.surface_id = patch.surface_id; RawVisualObservation obs; obs.keyframe_id = obs_key; obs.scan_seq = frame.scan_seq;
            obs.visual_point_id = patch.visual_point_id; obs.stamp_ns = patch.stamp_ns != 0 ? patch.stamp_ns : frame.stamp_ns;
            obs.T_C_W = T_C_W_eval; obs.fx = patch.fx; obs.fy = patch.fy; obs.cx = patch.cx; obs.cy = patch.cy;
            obs.exposure_a = patch.exposure_a; obs.exposure_b = patch.exposure_b;
            obs.intensity_sigma = patch.intensity_sigma; obs.point_W = patch.point_W; obs.normal_W = patch.normal_W; obs.uv_px = patch.uv_px;
            obs.grad_uv = patch.grad_uv; obs.patch_side = patch.patch_side; obs.reference_patch = patch.ref_patch;
            obs.roi = detail::crop_visual_patch_roi(frame.heldout_gray_image, patch.uv_px, obs.roi_x0, obs.roi_y0,
                                                     static_cast<int>(std::max<size_t>(4, config_.visual_roi_extent_px)));
            obs.gradient_energy = calculate_gradient_energy(obs); const size_t cap = config_.max_visual_observations_per_surface;
            if (cap > 0 && ev.visual_observations.size() >= cap) {
                auto victim = ev.visual_observations.begin();
                for (auto it = ev.visual_observations.begin(); it != ev.visual_observations.end(); ++it) {
                    if (ev.track_counts[it->visual_point_id] > 1) {
                        victim = it;
                        break;
                    }
                }
                const uint64_t vid = victim->visual_point_id;
                if (--ev.track_counts[vid] == 0) {
                    ev.track_counts.erase(vid); ev.track_grad_sums.erase(vid);
                } else {
                    ev.track_grad_sums[vid] -= victim->gradient_energy;
                }
                ev.visual_observations.erase(victim);
            }
            ev.track_counts[obs.visual_point_id] += 1; ev.track_grad_sums[obs.visual_point_id] += obs.gradient_energy;
            ev.visual_observations.push_back(std::move(obs));
            if (!clusters.count(patch.surface_id) && visual_counted.insert(patch.surface_id).second) { ++ev.observation_count; }
            touched.insert(patch.surface_id);
        }
    }
    return std::vector<uint64_t>(touched.begin(), touched.end());
}
SurfaceGeometry MultiviewSurfaceRefiner::lidar_geometry_only(uint64_t surface_id) const {
    const auto it = evidence_.find(surface_id);
    return it == evidence_.end() ? SurfaceGeometry{}
                                 : geometry_from_moment(it->second.raw_total_moment_W, config_, true);
}
const SurfaceEvidence *MultiviewSurfaceRefiner::evidence(uint64_t surface_id) const {
    const auto it = evidence_.find(surface_id);
    return it == evidence_.end() ? nullptr : &it->second;
}
const KeyframeLidarEvidence *MultiviewSurfaceRefiner::raw_lidar_observation( uint64_t surface_id, uint64_t keyframe_id) const {
    const SurfaceEvidence *ev = evidence(surface_id);
    if (ev == nullptr) return nullptr; const auto it = ev->lidar_by_keyframe.find(keyframe_id);
    return it == ev->lidar_by_keyframe.end() ? nullptr : &it->second;
}
std::vector<uint64_t> MultiviewSurfaceRefiner::surface_ids() const {
    std::vector<uint64_t> ids; ids.reserve(evidence_.size());
    for (const auto &[surface_id, ev] : evidence_) {
        (void)ev; ids.push_back(surface_id);
    }
    return ids;
}
std::optional<RefinedSurface> MultiviewSurfaceRefiner::posterior(uint64_t surface_id) const {
    const auto it = posteriors_.find(surface_id);
    return it == posteriors_.end() ? std::nullopt : std::optional<RefinedSurface>(it->second);
}
RefinementResult MultiviewSurfaceRefiner::refine_surface(uint64_t surface_id) {
    RefinementResult result; const auto ev_it = evidence_.find(surface_id);
    if (ev_it == evidence_.end()) {
        result.status = "surface_not_found";
        return result;
    }
    const SurfaceEvidence &ev = ev_it->second; const SurfaceGeometry base_geom = geometry_from_moment(ev.raw_total_moment_W, config_, true);
    RefinedSurface post; post.surface_id = surface_id; post.mode = mode_; post.observation_count = ev.observation_count;
    post.visual_tracks = ev.track_counts.size(); post.visual_observation_count = ev.visual_observations.size();
    auto &stored = posteriors_[surface_id];
    const uint64_t next_version = stored.version + 1; const Plane base_plane = plane_from_geometry(base_geom);
    if (mode_ == MultiviewRefinementMode::LidarGeometryOnly || mode_ == MultiviewRefinementMode::LidarPlusTextureAverage) {
        post.geometry = base_geom;
        post.status = base_geom.valid
                          ? (mode_ == MultiviewRefinementMode::LidarGeometryOnly ? "lidar_geometry_only"
                                                                                 : "lidar_texture_average")
                          : "insufficient_lidar";
        post.lidar_cost = base_geom.valid ? lidar_block_cost(ev.raw_total_moment_W, base_plane, config_) : 0.0; post.joint_cost = post.lidar_cost;
        post.lidar_views_used = ev.lidar_by_keyframe.size();
        if (mode_ == MultiviewRefinementMode::LidarPlusTextureAverage && base_geom.valid && !ev.track_counts.empty()) {
            // 新激光会改变投影平面，视觉队列满时新旧观测数也相同，故每次按当前证据重算。
            const SelectedViews sel = select_primary_views(ev, base_plane, config_, false, config_.max_appearance_views);
            if (sel.reference != nullptr && !sel.track_obs.empty()) {
                std::vector<const RawVisualObservation *> chosen{sel.reference};
                for (const auto *o : sel.track_obs) { if (o != sel.reference && chosen.size() < config_.max_appearance_views) chosen.push_back(o); }
                if (compute_normalized_appearance(*sel.reference, chosen, base_plane, config_, post.appearance_patch)) {
                    post.primary_track_id = sel.primary_track_id; post.appearance_reference_keyframe = sel.reference->keyframe_id;
                    post.visual_views_used = chosen.size();
                }
            }
        }
        post.version = next_version; stored = post; result.updated = true; result.lidar_cost = post.lidar_cost;
        result.joint_cost = post.joint_cost; result.lidar_views = post.lidar_views_used;
        result.visual_views = post.visual_views_used; result.status = post.status;
        return result;
    }
    const bool local_pose = (mode_ == MultiviewRefinementMode::JointLidarVisualLocalPose);
    if (!base_geom.valid) {
        post.geometry = base_geom;
        post.status = "insufficient_lidar";
        post.version = next_version; stored = post; result.lidar_views = ev.lidar_by_keyframe.size(); result.status = post.status;
        return result;
    }
    const SelectedViews sel = select_primary_views(ev, base_plane, config_, local_pose, config_.max_visual_views);
    post.primary_track_id = sel.primary_track_id; post.lidar_views_used = ev.lidar_by_keyframe.size();
    if (sel.reference == nullptr || sel.views.empty()) {
        post.geometry = base_geom;
        post.status = "insufficient_visual_views";
        post.lidar_cost = lidar_block_cost(ev.raw_total_moment_W, base_plane, config_); post.joint_cost = post.lidar_cost;
        post.version = next_version; stored = post; result.lidar_views = post.lidar_views_used; result.lidar_cost = post.lidar_cost;
        result.joint_cost = post.joint_cost; result.status = post.status;
        return result;
    }
    std::vector<ActiveView> views = sel.views; std::map<uint64_t, Vec6> xi;
    for (const auto &v : views) { if (local_pose) xi[v.aux_keyframe_id] = Vec6::Zero(); }
    Plane cur_plane = base_plane; StateCost baseline;
    if (!evaluate_state(ev, views, cur_plane, xi, local_pose, config_, baseline)) {
        post.geometry = base_geom;
        post.status = "visual_evaluation_failed";
        post.version = next_version; stored = post; result.status = post.status;
        return result;
    }
    StateCost cur_cost = baseline;
    for (int iter = 0; iter < config_.max_iterations; ++iter) {
        // C 组的点估计和线搜索都以固定相机为条件；D 组同时消元并回代局部位姿。
        auto system = linearize(ev, views, cur_plane, xi, config_, false);
        auto &[Htt, gt] = system.plane;
        Htt.diagonal().array() += 1e-10;
        Vec3 dtheta = -Htt.ldlt().solve(gt);
        if (!dtheta.allFinite()) break;
        const double pn = dtheta.head<2>().norm();
        if (pn > config_.max_geometry_step_phi) dtheta.head<2>() *= config_.max_geometry_step_phi / pn;
        dtheta(2) = std::clamp(dtheta(2), -config_.max_geometry_step_d_m, config_.max_geometry_step_d_m);
        std::map<uint64_t, Vec6> dxi;
        for (const auto &[key, pb] : system.poses) {
            Vec6 &dx = dxi[key];
            dx = -pb.Hxx.ldlt().solve(pb.gx + pb.Hxt * dtheta);
            const double rn = dx.head<3>().norm();
            if (rn > config_.max_pose_step_rotation_rad) dx.head<3>() *= config_.max_pose_step_rotation_rad / rn;
            const double tn = dx.tail<3>().norm();
            if (tn > config_.max_pose_step_translation_m) dx.tail<3>() *= config_.max_pose_step_translation_m / tn;
        }
        std::vector<double> dbeta(views.size(), 0.0);
        for (size_t i = 0; i < views.size(); ++i) {
            const VisualNormal &vn = system.visual[i];
            if (!(vn.hbb > 1e-12)) continue;
            Vec6 dx = Vec6::Zero();
            if (local_pose) {
                const auto key = views[i].aux_keyframe_id;
                dx = system.left.at(key) * dxi.at(key);
            }
            dbeta[i] = std::clamp(-(vn.gb + vn.Htb.dot(dtheta) + vn.Hxb.dot(dx)) / vn.hbb, -kMaxBetaStep, kMaxBetaStep);
        }
        double step_norm = dtheta.norm();
        for (const auto &[key, dx] : dxi) step_norm = std::max(step_norm, dx.norm());
        for (double db : dbeta) step_norm = std::max(step_norm, std::abs(db));
        if (step_norm < 1e-9) break;
        bool stepped = false;
        const int tries = std::max(1, config_.line_search_steps);
        for (int t = 0; t < tries; ++t) {
            const double alpha = std::pow(0.5, t); const Plane cand_plane = advance_plane(cur_plane, alpha * dtheta);
            std::map<uint64_t, Vec6> cand_xi = xi;
            for (const auto &[key, dx] : dxi) cand_xi[key] += alpha * dx; std::vector<ActiveView> cand_views = views;
            for (size_t i = 0; i < cand_views.size(); ++i) cand_views[i].beta += alpha * dbeta[i]; StateCost cand_cost;
            if (!evaluate_state(ev, cand_views, cand_plane, cand_xi, local_pose, config_, cand_cost)) continue;
            if (!(cand_cost.total < cur_cost.total - 1e-12)) continue; cur_plane = cand_plane; xi = cand_xi; views = std::move(cand_views);
            cur_cost = cand_cost; stepped = true;
            break;
        }
        if (!stepped) break;
        if (step_norm < 1e-7) break;
    }
    const double improve = baseline.total - cur_cost.total;
    const double threshold = config_.min_relative_improvement * std::max(1.0, std::abs(baseline.total));
    if (improve > threshold) {
        post.status = local_pose ? "joint_local_pose" : "joint_fixed_pose";
        post.accepted = true;
        if (!local_pose) {
            post.geometry = geometry_from_plane(cur_plane, base_geom);
        } else {
            Moment10d effective_total = ev.raw_total_moment_W;
            for (const auto &[key, x] : xi) {
                const Eigen::Isometry3d T = exp_se3(x); post.local_pose_corrections[key] = T;
                const auto lit = ev.lidar_by_keyframe.find(key);
                if (lit == ev.lidar_by_keyframe.end()) continue;
                const Moment10d eff = lit->second.moment_W.transformed(T);
                post.corrected_moments[key] = eff; effective_total += eff; effective_total -= lit->second.moment_W;
            }
            post.corrected_lidar_geometry = geometry_from_moment(effective_total, config_, false);
            post.geometry = geometry_from_plane(cur_plane, post.corrected_lidar_geometry);
        }
        // 以发布的法向和中心重新建立切基，信息矩阵不包含求解阻尼。
        post.marginal_plane = linearize(ev, views, plane_from_geometry(post.geometry), xi, config_, true).plane;
        result.accepted = true;
    } else {
        post.geometry = base_geom;
        post.status = "rejected_fallback_lidar";
        cur_cost = baseline;
    }
    post.lidar_cost = cur_cost.lidar; post.visual_cost = cur_cost.visual; post.prior_cost = cur_cost.prior; post.joint_cost = cur_cost.total;
    post.visual_views_used = views.size(); post.version = next_version; stored = post; result.updated = true;
    result.accepted = post.accepted; result.lidar_cost = post.lidar_cost; result.visual_cost = post.visual_cost; result.prior_cost = post.prior_cost;
    result.joint_cost = post.joint_cost; result.lidar_views = post.lidar_views_used;
    result.visual_views = post.visual_views_used; result.status = post.status;
    return result;
}
size_t MultiviewSurfaceRefiner::refine_all_surfaces() {
    size_t calls = 0;
    for (const auto &[surface_id, ev] : evidence_) {
        (void)ev; (void)refine_surface(surface_id); ++calls;
    }
    return calls;
}
VisualPrediction MultiviewSurfaceRefiner::evaluate_heldout_visual( uint64_t surface_id, uint64_t visual_point_id, const GrayImageView &target_image, const Eigen::Isometry3d &target_T_C_W, double fx, double fy, double cx, double cy, double target_exposure_a, double target_exposure_b) const {
    VisualPrediction out; const auto ev_it = evidence_.find(surface_id); const auto post_it = posteriors_.find(surface_id);
    if (ev_it == evidence_.end() || post_it == posteriors_.end() || !post_it->second.geometry.valid || !target_image.valid() || !target_T_C_W.matrix().allFinite()) return out;
    const RefinedSurface &post = post_it->second;
    const auto hist = track_observations(ev_it->second, visual_point_id);
    if (hist.empty()) return out; const RawVisualObservation &ref = *hist.back(); const int side = static_cast<int>(ref.patch_side);
    if (side <= 0 || ref.reference_patch.size() != static_cast<size_t>(side) * side) return out; Eigen::Isometry3d ref_T_C_W = ref.T_C_W;
    const auto pose_it = post.local_pose_corrections.find(ref.keyframe_id);
    if (pose_it != post.local_pose_corrections.end()) ref_T_C_W = ref.T_C_W * pose_it->second.inverse();
    const Plane plane = plane_from_geometry(post.geometry); const Eigen::Isometry3d T_W_C_ref = ref_T_C_W.inverse();
    const size_t S = static_cast<size_t>(side) * side; const double gain = target_exposure_a / std::max(1e-6, ref.exposure_a);
    const double offset = target_exposure_b - gain * ref.exposure_b; std::vector<float> appearance;
    if (mode_ == MultiviewRefinementMode::LidarPlusTextureAverage) {
        std::vector<const RawVisualObservation *> chosen{&ref};
        for (auto it = hist.rbegin(); it != hist.rend() && chosen.size() < config_.max_appearance_views; ++it) { if (*it != &ref) chosen.push_back(*it); }
        if (!compute_normalized_appearance(ref, chosen, plane, config_, appearance)) return out; out.historical_views = chosen.size();
    } else {
        out.historical_views = 1;
    }
    std::vector<double> obs, pred; obs.reserve(S); pred.reserve(S);
    for (int py = 0; py < side; ++py) {
        for (int px = 0; px < side; ++px) {
            const size_t idx = static_cast<size_t>(py) * side + px; const Vec2 uv = patch_sample_uv(ref, py, px);
            const Vec3 ray_C((uv.x() - ref.cx) / ref.fx, (uv.y() - ref.cy) / ref.fy, 1.0); Vec3 X_W, ray_W; double denom = 0.0;
            if (!intersect_reference_ray(plane, T_W_C_ref, ray_C, X_W, denom, ray_W)) return out; Vec3 X_c; Vec2 uv_t;
            if (!project_world(target_T_C_W, fx, fy, cx, cy, X_W, X_c, uv_t)) return out; double I_t = 0.0, gu = 0.0, gv = 0.0;
            if (!target_image.sample_bilinear(uv_t.x(), uv_t.y(), I_t, gu, gv)) return out; obs.push_back(I_t);
            pred.push_back(mode_ == MultiviewRefinementMode::LidarPlusTextureAverage ? target_exposure_a * appearance[idx] + target_exposure_b : gain * ref.reference_patch[idx] + offset);
        }
    }
    if (obs.size() != S) return out; const double inv_n = 1.0 / static_cast<double>(S); double mo = 0.0, mp = 0.0;
    for (size_t i = 0; i < S; ++i) { mo += obs[i]; mp += pred[i]; }
    mo *= inv_n; mp *= inv_n; double sq = 0.0, vo = 0.0, vp = 0.0, cov = 0.0;
    for (size_t i = 0; i < S; ++i) {
        const double r = obs[i] - pred[i]; sq += r * r; const double a = obs[i] - mo, b = pred[i] - mp; vo += a * a; vp += b * b; cov += a * b;
    }
    out.matched = true; out.sample_count = S;
    out.photometric_rmse = std::sqrt(sq * inv_n); out.zncc = (vo > 1e-9 && vp > 1e-9) ? std::clamp(cov / std::sqrt(vo * vp), -1.0, 1.0) : 0.0;
    const double sigma2 = std::max(1e-6, config_.visual_sigma_floor * config_.visual_sigma_floor + std::max(0.0, ref.intensity_sigma * ref.intensity_sigma));
    out.nis = (out.photometric_rmse * out.photometric_rmse) / sigma2;
    return out;
}
} // 命名空间 embodied_navigation::unified_map
