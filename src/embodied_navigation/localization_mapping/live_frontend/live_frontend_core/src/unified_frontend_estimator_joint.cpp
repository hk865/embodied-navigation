#include "unified_frontend_estimator_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace embodied_navigation::live_frontend::estimator_internal {

Eigen::Vector3d fallback_tangent_e1(const Eigen::Vector3d &normal_in) {
    Eigen::Vector3d n = normal_in;
    if (!n.allFinite() || n.norm() < 1e-9) {
        n = Eigen::Vector3d::UnitZ();
    }
    n.normalize();
    const Eigen::Vector3d z = Eigen::Vector3d::UnitZ();
    if (std::abs(n.dot(z)) < 0.9) {
        const Eigen::Vector3d e1 = z - z.dot(n) * n;
        if (e1.norm() > 1e-9) {
            return e1.normalized();
        }
    }
    Eigen::Index axis = 0;
    n.cwiseAbs().minCoeff(&axis);
    Eigen::Vector3d a = Eigen::Vector3d::Zero();
    a(axis) = 1.0;
    Eigen::Vector3d e1 = a - a.dot(n) * n;
    if (e1.norm() < 1e-9) {
        a = Eigen::Vector3d::UnitX();
        e1 = a - a.dot(n) * n;
    }
    return e1.normalized();
}

SurfacePlane make_surface_plane(const SurfacePrimitiveView &view) {
    SurfacePlane plane;
    plane.surface_id = view.surface_id;
    plane.source_group_id = view.source_group_id != 0 ? view.source_group_id : view.surface_id;
    plane.center = view.center_W;
    Eigen::Vector3d n = view.normal_W;
    if (!n.allFinite() || n.norm() < 1e-9) {
        n = Eigen::Vector3d::UnitZ();
    }
    plane.normal = n.normalized();
    const auto &tf = view.tangent_frame;
    bool have_basis = false;
    if (tf.has_valid_basis && tf.e1_W.allFinite() && tf.e2_W.allFinite()) {
        Eigen::Vector3d e1 = tf.e1_W - tf.e1_W.dot(plane.normal) * plane.normal;
        if (e1.norm() > 1e-9) {
            e1.normalize();
            // 保留 map 存储的 e2 定向（Sigma_pi 在该切基下定义），只在切平面内重正交。
            Eigen::Vector3d e2 = tf.e2_W - tf.e2_W.dot(plane.normal) * plane.normal;
            e2 -= e2.dot(e1) * e1;
            if (e2.norm() > 1e-9) {
                e2.normalize();
            } else {
                e2 = plane.normal.cross(e1).normalized();
            }
            plane.e1 = e1;
            plane.e2 = e2;
            have_basis = true;
        }
    }
    if (!have_basis) {
        plane.e1 = fallback_tangent_e1(plane.normal);
        plane.e2 = plane.normal.cross(plane.e1).normalized();
    }
    plane.anchor = (tf.has_valid_basis && tf.anchor_W.allFinite()) ? tf.anchor_W : view.center_W;
    plane.sigma_pi_eff = view.sigma_pi * std::max(0.0, view.tracking_variance_scale);
    plane.sigma_pi_eff = 0.5 * (plane.sigma_pi_eff + plane.sigma_pi_eff.transpose());
    plane.capture_count = view.capture_count;
    plane.static_prior = view.static_prior;
    plane.extra_point_variance = 0.0;
    plane.is_lvft = false;
    plane.state = view.state;
    plane.consistent_motion_frames = view.consistent_motion_frames;
    return plane;
}

bool resolve_group_plane(const LvftPlaneCache *cache, const FrozenFrontendMapView &map_view,
                         const VerifiedSurfaceLidarGroup &group, SurfacePlane &plane) {
    if (group.surface_index != std::numeric_limits<size_t>::max()) {
        if (group.surface_index >= map_view.tracking_surfaces.size()) {
            return false;
        }
        const SurfacePrimitiveView &view = map_view.tracking_surfaces[group.surface_index];
        if (view.surface_id != group.surface_id) {
            return false;
        }
        plane = make_surface_plane(view);
        return true;
    }
    if (!cache) {
        return false;
    }
    const auto it = cache->planes.find(group.surface_id);
    if (it == cache->planes.end()) {
        return false;
    }
    plane = it->second;
    return true;
}

double frame_intensity_sigma(const UnifiedFrontendEstimatorConfig &config) {
    const double cov = config.visual.img_point_cov;
    if (std::isfinite(cov) && cov > 0.0) {
        return std::sqrt(cov);
    }
    return 2.0;
}

bool schur_eliminate_plane(const Mat19 &H_xx, const Eigen::Matrix<double, 19, 3> &H_xe,
                           const Eigen::Matrix3d &H_ee, const Vec19 &g_x,
                           const Eigen::Vector3d &g_e, const Eigen::Matrix3d &sigma_pi_eff,
                           Mat19 &H_out, Vec19 &g_out, double *cost_correction) {
    H_out = H_xx;
    g_out = g_x;
    if (cost_correction) {
        *cost_correction = 0.0;
    }
    int rank = 0;
    const Eigen::MatrixXd S = sigma_pi_sqrt_columns(sigma_pi_eff, &rank);
    if (rank == 0) {
        return true; // 已知面：eta 固定为零，不消元
    }
    // S 参数化：eta=S*beta，先验 beta~N(0,I)；满秩时与 C=H_ee+Sigma^{-1} 的 Schur 严格等价。
    const Eigen::Matrix<double, 19, Eigen::Dynamic> H_xb = H_xe * S;
    Eigen::MatrixXd H_bb = S.transpose() * H_ee * S;
    H_bb += Eigen::MatrixXd::Identity(rank, rank);
    H_bb = 0.5 * (H_bb + H_bb.transpose());
    const Eigen::VectorXd g_b = S.transpose() * g_e;
    if (!H_bb.allFinite() || !g_b.allFinite() || !H_xb.allFinite()) {
        return false;
    }
    Eigen::LDLT<Eigen::MatrixXd> ldlt(H_bb);
    if (ldlt.info() != Eigen::Success) {
        return false;
    }
    const Eigen::MatrixXd X = ldlt.solve(H_xb.transpose()); // r x 19
    if (!X.allFinite()) {
        return false;
    }
    H_out.noalias() -= H_xb * X;
    H_out = 0.5 * (H_out + H_out.transpose());
    const Eigen::VectorXd beta = ldlt.solve(g_b);
    if (!beta.allFinite()) {
        return false;
    }
    g_out.noalias() -= H_xb * beta;
    if (cost_correction) {
        *cost_correction = -0.5 * g_b.dot(beta);
    }
    return true;
}

JointSystem assemble_joint_system(const StatesGroup &linear_state, const StatesGroup &prior,
                                  const std::vector<JointSurfaceInput> &surfaces,
                                  bool include_zupt, double zupt_sigma_v) {
    JointSystem sys;
    const PriorNormalEquations prior_eq = prior_normal_equations(prior, linear_state);
    if (!prior_eq.valid) {
        return sys;
    }
    sys.prior_H = prior_eq.Lambda0;
    sys.prior_g = prior_eq.g0;
    sys.H = prior_eq.Lambda0;
    sys.g = prior_eq.g0;
    sys.surfaces.reserve(surfaces.size());

    for (const JointSurfaceInput &surf : surfaces) {
        if (!surf.valid) {
            return JointSystem{};
        }
        JointSurfaceContribution contrib;
        contrib.surface_id = surf.plane.surface_id;
        contrib.has_lidar = surf.has_lidar;
        bool has_valid_visual = false;
        for (const VisualRowBlock &row : surf.visual_rows) {
            if (row.weight > 0.0 && std::isfinite(row.weight) && row.J_state.allFinite() &&
                row.J_plane.allFinite() && std::isfinite(row.residual)) {
                has_valid_visual = true;
                break;
            }
        }
        if (!surf.has_lidar && !has_valid_visual) {
            continue;
        }
        if (surf.has_lidar && !has_valid_visual) {
            // 纯激光面：Woodbury 消元（已知面/零 Sigma 时 S 空，M_eff=M）。
            const PlaneLinearization lin = make_plane_linearization(surf.plane, linear_state);
            const MomentCompression comp =
                compress_moment(surf.M, lin.a, lin.B, lin.F, surf.plane.sigma_pi_eff);
            contrib.H.topLeftCorner<6, 6>() = comp.H_L;
            contrib.g.head<6>() = comp.g_L;
            contrib.cost = 0.5 * comp.E_L;
        } else {
            // 纯视觉或共享 L+V 面：先累加未消元块，再对共享面参数只消元一次。
            Mat19 H_xx = Mat19::Zero();
            Eigen::Matrix<double, 19, 3> H_xe = Eigen::Matrix<double, 19, 3>::Zero();
            Eigen::Matrix3d H_ee = Eigen::Matrix3d::Zero();
            Vec19 g_x = Vec19::Zero();
            Eigen::Vector3d g_e = Eigen::Vector3d::Zero();
            double raw_cost = 0.0;
            if (surf.has_lidar) {
                const PlaneLinearization lin = make_plane_linearization(surf.plane, linear_state);
                const Eigen::Matrix4d M = 0.5 * (surf.M + surf.M.transpose());
                const Mat6 L_xx = lin.B * M * lin.B.transpose();
                const Eigen::Matrix<double, 6, 3> L_xe = lin.B * M * lin.F;
                const Eigen::Matrix3d L_ee = lin.F.transpose() * M * lin.F;
                const Vec6 L_gx = lin.B * M * lin.a;
                const Eigen::Vector3d L_ge = lin.F.transpose() * M * lin.a;
                H_xx.topLeftCorner<6, 6>() += 0.5 * (L_xx + L_xx.transpose());
                H_xe.topRows<6>() += L_xe;
                H_ee += 0.5 * (L_ee + L_ee.transpose());
                g_x.head<6>() += L_gx;
                g_e += L_ge;
                raw_cost += lin.a.dot(M * lin.a);
            }
            for (const VisualRowBlock &row : surf.visual_rows) {
                if (!(row.weight > 0.0) || !std::isfinite(row.weight)) {
                    continue;
                }
                H_xx.topLeftCorner<7, 7>().noalias() +=
                    row.weight * row.J_state.transpose() * row.J_state;
                H_xe.topRows<7>().noalias() +=
                    row.weight * row.J_state.transpose() * row.J_plane;
                H_ee.noalias() += row.weight * row.J_plane.transpose() * row.J_plane;
                g_x.head<7>().noalias() += row.weight * row.J_state.transpose() * row.residual;
                g_e.noalias() += row.weight * row.J_plane.transpose() * row.residual;
                raw_cost += row.weight * row.residual * row.residual;
            }
            double correction = 0.0;
            if (!schur_eliminate_plane(H_xx, H_xe, H_ee, g_x, g_e, surf.plane.sigma_pi_eff,
                                       contrib.H, contrib.g, &correction)) {
                return JointSystem{};
            }
            contrib.cost = 0.5 * raw_cost + correction;
        }
        contrib.has_visual = has_valid_visual;
        sys.H += contrib.H;
        sys.g += contrib.g;
        sys.surfaces.push_back(contrib);
    }

    if (include_zupt) {
        const double sigma = std::max(1e-4, zupt_sigma_v);
        const double w = 1.0 / (sigma * sigma);
        sys.zupt_H.block<3, 3>(7, 7) = w * Eigen::Matrix3d::Identity();
        sys.zupt_g.segment<3>(7) = w * linear_state.vel_end;
        sys.H.block<3, 3>(7, 7) += sys.zupt_H.block<3, 3>(7, 7);
        sys.g.segment<3>(7) += sys.zupt_g.segment<3>(7);
    }
    sys.H = 0.5 * (sys.H + sys.H.transpose());
    sys.valid = sys.H.allFinite() && sys.g.allFinite();
    return sys;
}

namespace {
// 仅用切点构造白化行。将零空间补成零列，单位先验使对应的 beta 分量恒为零。
std::vector<PlaneHuberRow> freeze_plane_rows(
    const SurfacePlane &plane, const PlaneLinearization &lin, const std::vector<size_t> &indices,
    const std::vector<pointWithVar> &points, const std::vector<VisualRowBlock> &visual,
    const UnifiedFrontendEstimatorConfig &config) {
    const Eigen::MatrixXd root = sigma_pi_sqrt_columns(plane.sigma_pi_eff, nullptr);
    Eigen::Matrix3d S = Eigen::Matrix3d::Zero();
    S.leftCols(root.cols()) = root;
    std::vector<PlaneHuberRow> rows;
    rows.reserve(indices.size() + visual.size());
    const auto append = [&](double r, const Eigen::RowVector3d &A, double inv_sigma, double delta) {
        rows.push_back({inv_sigma * (S.transpose() * A.transpose()), inv_sigma * r, inv_sigma,
                        delta > 0.0 ? delta : std::numeric_limits<double>::infinity()});
    };
    for (const size_t idx : indices) {
        const auto ev = eval_lidar_point(lin, points[idx], config.default_model_sigma_m,
                                         0.0, plane.extra_point_variance);
        append(ev.residual, ev.A_i, 1.0 / std::sqrt(ev.R_ind), config.huber_delta_lidar_sigma);
    }
    for (const auto &row : visual) {
        // 无重投影上下文的行已提供固定二次权。
        append(row.residual, row.J_plane, std::sqrt(row.has_context ? row.w_eff : row.weight),
               row.has_context ? std::max(1e-3, config.huber_delta_visual_sigma) : 0.0);
    }
    return rows;
}

double plane_cost(const std::vector<PlaneHuberRow> &rows, const Eigen::Vector3d &beta) {
    double cost = 0.5 * beta.squaredNorm();
    for (const auto &row : rows) {
        const double a = std::abs(row.u + row.d.dot(beta));
        cost += a <= row.delta ? 0.5 * a * a : row.delta * (a - 0.5 * row.delta);
    }
    return cost;
}

// 强凸分段二次子问题。线性尾区对梯度贡献截断斜率、对曲率贡献零；
// 跨越分段时沿牛顿方向回溯。在同一分段内一步即得到精确解，不更新前端状态。
double solve_plane_nuisance_huber(const std::vector<PlaneHuberRow> &rows, Eigen::Vector3d &beta) {
    constexpr double eps = std::numeric_limits<double>::epsilon();
    beta.setZero();
    double cost = plane_cost(rows, beta);
    for (int iter = 0; iter < 48; ++iter) {
        Eigen::Matrix3d H = Eigen::Matrix3d::Identity();
        Eigen::Vector3d g = beta;
        for (const auto &row : rows) {
            const double t = row.u + row.d.dot(beta);
            g += std::clamp(t, -row.delta, row.delta) * row.d;
            if (std::abs(t) <= row.delta) {
                H.noalias() += row.d * row.d.transpose();
            }
        }
        const Eigen::Vector3d step = -H.ldlt().solve(g);
        if (!step.allFinite() || !std::isfinite(cost)) {
            break;
        }
        if (step.norm() <= 32.0 * eps * (1.0 + beta.norm())) {
            return cost;
        }
        const double slope = g.dot(step);
        double scale = 1.0;
        for (;;) {
            const Eigen::Vector3d next = beta + scale * step;
            const double trial = plane_cost(rows, next);
            if (trial <= cost + 1e-4 * scale * slope + 16.0 * eps * cost) {
                beta = next;
                cost = trial;
                break;
            }
            scale *= 0.5;
            if (scale < eps) {
                return std::numeric_limits<double>::infinity();
            }
        }
    }
    return std::numeric_limits<double>::infinity();
}

// 偏移只用于求权。法方程仍累加名义残差，由原有 Schur 消元恢复同一个 beta。
double shifted_precision(const PlaneHuberRow &row, const Eigen::Vector3d &beta) {
    const double a = std::abs(row.u + row.d.dot(beta));
    return row.inv_sigma * row.inv_sigma * (a <= row.delta ? 1.0 : row.delta / a);
}

Eigen::Matrix4d shifted_moment(const std::vector<size_t> &indices,
                               const std::vector<pointWithVar> &points,
                               const std::vector<PlaneHuberRow> &rows,
                               const Eigen::Vector3d &beta) {
    Eigen::Matrix4d M = Eigen::Matrix4d::Zero();
    for (size_t i = 0; i < indices.size(); ++i) {
        const Eigen::Vector4d z = points[indices[i]].point_i.homogeneous();
        M.noalias() += shifted_precision(rows[i], beta) * (z * z.transpose());
    }
    return M;
}
} // namespace

Eigen::Matrix4d robust_lidar_moment(
    const SurfacePlane &plane, const PlaneLinearization &lin, const std::vector<size_t> &indices,
    const std::vector<pointWithVar> &points, const UnifiedFrontendEstimatorConfig &config) {
    const auto rows = freeze_plane_rows(plane, lin, indices, points, {}, config);
    Eigen::Vector3d beta;
    if (!std::isfinite(solve_plane_nuisance_huber(rows, beta))) {
        return Eigen::Matrix4d::Constant(std::numeric_limits<double>::quiet_NaN());
    }
    return shifted_moment(indices, points, rows, beta);
}

std::vector<JointSurfaceInput> build_joint_surfaces(
    const LvftPlaneCache *cache, const FrozenFrontendMapView &map_view,
    const LidarFrameInput &frame, const std::vector<VerifiedSurfaceLidarGroup> &groups,
    const std::vector<VisualRowBlock> &visual_rows, const StatesGroup &linear_state,
    const UnifiedFrontendEstimatorConfig &config,
    const std::unordered_set<uint64_t> &rejected_sources) {
    std::vector<NonlinearCostSurface> out;
    std::unordered_map<uint64_t, size_t> index_by_surface;
    for (const auto &group : groups) {
        SurfacePlane plane;
        if (!resolve_group_plane(cache, map_view, group, plane)) {
            continue;
        }
        if (rejected_sources.count(plane.source_group_id)) continue;
        auto it = index_by_surface.find(plane.surface_id);
        if (it == index_by_surface.end()) {
            NonlinearCostSurface surf;
            surf.plane = plane;
            index_by_surface.emplace(plane.surface_id, out.size());
            out.push_back(surf);
            it = index_by_surface.find(plane.surface_id);
        }
        auto &indices = out[it->second].point_indices;
        indices.insert(indices.end(), group.point_indices.begin(), group.point_indices.end());
    }
    for (const VisualRowBlock &row : visual_rows) {
        if (!(row.weight > 0.0) || !std::isfinite(row.weight)) {
            continue;
        }
        auto it = index_by_surface.find(row.surface_id);
        if (it == index_by_surface.end()) {
            const auto sit = map_view.id_to_index.find(row.surface_id);
            if (sit == map_view.id_to_index.end() || sit->second >= map_view.tracking_surfaces.size()) {
                continue;
            }
            NonlinearCostSurface surf;
            surf.plane = make_surface_plane(map_view.tracking_surfaces[sit->second]);
            if (rejected_sources.count(surf.plane.source_group_id)) continue;
            index_by_surface.emplace(row.surface_id, out.size());
            out.push_back(surf);
            it = index_by_surface.find(row.surface_id);
        }
        out[it->second].visual_rows.push_back(row);
    }
    for (auto &surf : out) {
        const auto lin = make_plane_linearization(surf.plane, linear_state);
        surf.has_lidar = !surf.point_indices.empty();
        surf.linear_exposure = linear_state.inv_expo_time;
        surf.frozen_rows = freeze_plane_rows(surf.plane, lin, surf.point_indices, frame.points_body,
                                             surf.visual_rows, config);
        Eigen::Vector3d beta;
        surf.valid = std::isfinite(solve_plane_nuisance_huber(surf.frozen_rows, beta));
        if (!surf.valid) {
            continue;
        }
        surf.M = shifted_moment(surf.point_indices, frame.points_body, surf.frozen_rows, beta);
        for (size_t i = 0; i < surf.visual_rows.size(); ++i) {
            surf.visual_rows[i].weight =
                shifted_precision(surf.frozen_rows[surf.point_indices.size() + i], beta);
        }
    }
    return out;
}

bool compute_lm_step(const Mat19 &A_in, const Vec19 &g, double &lambda, Vec19 &delta, double &alpha) {
    const Mat19 A = 0.5 * (A_in + A_in.transpose());
    if (!A.allFinite() || !g.allFinite()) {
        return false;
    }
    lambda = std::clamp(lambda, 1e-9, 1e8);
    if (g.norm() <= 1e-14 * std::max(1.0, A.norm())) {
        delta.setZero();
        alpha = 0.0;
        lambda = std::max(lambda * 0.3, 1e-9);
        return true;
    }
    const Vec19 diag_scale = A.diagonal().cwiseAbs().cwiseMax(1e-9);
    for (int attempt = 0; attempt < 24; ++attempt) {
        Mat19 Ad = A;
        Ad.diagonal() += lambda * diag_scale;
        Eigen::LDLT<Mat19> ldlt(Ad);
        if (ldlt.info() != Eigen::Success) {
            lambda = std::min(lambda * 10.0, 1e8);
            continue;
        }
        const Vec19 raw = -ldlt.solve(g);
        if (!raw.allFinite()) {
            lambda = std::min(lambda * 10.0, 1e8);
            continue;
        }
        // 回溯线搜索：要求模型下降量 Q(alpha*raw)=0.5*a^2*raw^T A raw + a*g^T raw < 0。
        double a = 1.0;
        Vec19 cand = raw;
        bool accepted = false;
        for (int ls = 0; ls < 24; ++ls) {
            cand = a * raw;
            const double q = 0.5 * cand.dot(A * cand) + g.dot(cand);
            if (std::isfinite(q) && q < 0.0) {
                accepted = true;
                break;
            }
            a *= 0.5;
        }
        if (!accepted) {
            lambda = std::min(lambda * 10.0, 1e8);
            continue;
        }
        delta = cand;
        alpha = a;
        lambda = std::max(lambda * 0.3, 1e-9);
        return true;
    }
    return false;
}

bool compute_lm_step_with_cost(const Mat19 &A_in, const Vec19 &g, const StatesGroup &x,
                               const NonlinearCostFunctor &nonlinear_cost, double &lambda,
                               Vec19 &delta, double &alpha, double *accepted_lambda) {
    const Mat19 A = 0.5 * (A_in + A_in.transpose());
    if (!A.allFinite() || !g.allFinite() || !nonlinear_cost) {
        return false;
    }
    lambda = std::clamp(lambda, 1e-9, 1e8);
    if (accepted_lambda) {
        *accepted_lambda = lambda;
    }
    if (g.norm() <= 1e-14 * std::max(1.0, A.norm())) {
        delta.setZero();
        alpha = 0.0;
        lambda = std::max(lambda * 0.3, 1e-9);
        return true;
    }
    const double cost_x = nonlinear_cost(x);
    if (!std::isfinite(cost_x)) {
        return false;
    }
    const Vec19 diag_scale = A.diagonal().cwiseAbs().cwiseMax(1e-9);
    for (int attempt = 0; attempt < 24; ++attempt) {
        Mat19 Ad = A;
        Ad.diagonal() += lambda * diag_scale;
        Eigen::LDLT<Mat19> ldlt(Ad);
        if (ldlt.info() != Eigen::Success) {
            lambda = std::min(lambda * 10.0, 1e8);
            continue;
        }
        const Vec19 raw = -ldlt.solve(g);
        if (!raw.allFinite()) {
            lambda = std::min(lambda * 10.0, 1e8);
            continue;
        }
        // 回溯至 2^-12：每步同时要求模型下降 Q<0 与真实非线性代价不升。
        for (int ls = 0; ls <= 12; ++ls) {
            const double a = std::ldexp(1.0, -ls);
            const Vec19 cand = a * raw;
            const double q = 0.5 * cand.dot(A * cand) + g.dot(cand);
            if (!std::isfinite(q) || !(q < 0.0)) {
                continue;
            }
            const double cost_cand = nonlinear_cost(apply_state_delta(x, cand));
            if (std::isfinite(cost_cand) &&
                cost_cand <= cost_x + 1e-12 * std::abs(cost_x)) {
                delta = cand;
                alpha = a;
                if (accepted_lambda) {
                    *accepted_lambda = lambda;
                }
                lambda = std::max(lambda * 0.3, 1e-9);
                return true;
            }
        }
        // 2^-12 仍无法使真实代价不升：增大阻尼重解。
        lambda = std::min(lambda * 10.0, 1e8);
    }
    return false;
}

double evaluate_joint_nonlinear_cost(const StatesGroup &x_cand, const StatesGroup &prior,
                                     const std::vector<pointWithVar> &points_body,
                                     const std::vector<NonlinearCostSurface> &surfaces,
                                     const CurrentImage *image, const ImagePyramid *pyramid,
                                     const UnifiedFrontendEstimatorConfig &config,
                                     bool include_zupt, double zupt_sigma_v) {
    const double inf = std::numeric_limits<double>::infinity();
    if (!prior_is_finite(prior) || !x_cand.rot_end.allFinite() || !x_cand.pos_end.allFinite() ||
        !x_cand.vel_end.allFinite() || !x_cand.bias_g.allFinite() || !x_cand.bias_a.allFinite() ||
        !x_cand.gravity.allFinite() || !std::isfinite(x_cand.inv_expo_time) ||
        !rotation_is_orthonormal(x_cand.rot_end)) {
        return inf;
    }
    // 先验项 0.5 r0^T P^-1 r0（与 prior_normal_equations 同一状态差与先验协方差）。
    const Mat19 P = 0.5 * (prior.cov + prior.cov.transpose());
    Eigen::LDLT<Mat19> p_ldlt(P);
    if (p_ldlt.info() != Eigen::Success) {
        return inf;
    }
    const Vec19 r0 = state_boxminus(x_cand, prior);
    const Vec19 p_inv_r0 = p_ldlt.solve(r0);
    if (!p_inv_r0.allFinite()) {
        return inf;
    }
    double total = 0.5 * r0.dot(p_inv_r0);
    for (const NonlinearCostSurface &surf : surfaces) {
        if (!surf.valid) {
            return inf;
        }
        // 直接构造的原始观测以先验为切点；正常求解复用组装时冻结的同一批行。
        auto rows = surf.frozen_rows;
        if (rows.empty()) {
            if (std::any_of(surf.point_indices.begin(), surf.point_indices.end(),
                            [&](size_t i) { return i >= points_body.size(); })) {
                return inf;
            }
            rows = freeze_plane_rows(surf.plane, make_plane_linearization(surf.plane, prior),
                                     surf.point_indices, points_body, surf.visual_rows, config);
        }
        const Eigen::Vector3d Rn = x_cand.rot_end.transpose() * surf.plane.normal;
        const double offset = surf.plane.normal.dot(x_cand.pos_end - surf.plane.center);
        for (size_t i = 0; i < surf.point_indices.size(); ++i) {
            const auto &p = points_body[surf.point_indices[i]].point_i;
            rows[i].u = rows[i].inv_sigma * (Rn.dot(p) + offset);
        }
        for (size_t i = 0; i < surf.visual_rows.size(); ++i) {
            const VisualRowBlock &row = surf.visual_rows[i];
            if (!row.has_context) {
                continue;
            }
            if (!image || !pyramid) {
                return inf;
            }
            VisualRowContext ctx;
            ctx.plane = surf.plane;
            ctx.point_W = row.point_W;
            ctx.T_C_I = image->T_C_I;
            ctx.fx = image->fx;
            ctx.fy = image->fy;
            ctx.cx = image->cx;
            ctx.cy = image->cy;
            ctx.pyramid = pyramid;
            ctx.level = row.pyramid_level;
            ctx.c_mean = row.c_mean;
            ctx.exposure_estimate_en = row.exposure_estimate_en;
            const auto vr = evaluate_visual_row(x_cand, ctx, nullptr);
            if (!vr.valid || !std::isfinite(vr.residual)) {
                return inf;
            }
            auto &frozen = rows[surf.point_indices.size() + i];
            const double a = row.exposure_estimate_en ? x_cand.inv_expo_time : surf.linear_exposure;
            frozen.u = frozen.inv_sigma * (a * vr.intensity - row.c_mean);
        }
        Eigen::Vector3d beta;
        total += solve_plane_nuisance_huber(rows, beta);
    }
    if (include_zupt) {
        const double sigma = std::max(1e-4, zupt_sigma_v);
        total += 0.5 * x_cand.vel_end.squaredNorm() / (sigma * sigma);
    }
    return std::isfinite(total) ? total : inf;
}

} // namespace embodied_navigation::live_frontend::estimator_internal
