#include "embodied_navigation/unified_map_core/joint_surface_estimator.hpp"

#include "joint_surface_detail.hpp"
#include "embodied_navigation/unified_map_core/surface_observation.hpp"
#include <Eigen/LU>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace embodied_navigation::unified_map {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct SolveOutput {
    JointNavState state;
    JointCovariance covariance = JointCovariance::Identity();
    int iterations = 0;
    bool converged = false, line_search_stalled = false;
    double min_information_eigen = 0.0;
};

// 帧内联合迭代：从原始唯一先验出发，最小化先验 + 选中 L/V 因子（+ 可选 ZUPT）。
SolveOutput solve_joint_map(const JointPrior &prior,
                            const std::vector<LidarSurfaceObservation> &lidar_factors,
                            const std::vector<VisualPhotometricObservation> &visual_factors,
                            const JointFrameCamera &camera, const StaticTrustTable &trust,
                            const JointEstimatorConfig &config, bool use_zupt,
                            JointNavState state) {
    const detail::PriorWhitener whitener(prior.covariance);
    if (!whitener.valid) {
        throw std::runtime_error("先验协方差非正定，无法构造联合迭代");
    }
    std::vector<std::pair<const LidarSurfaceObservation *, double>> lidar_items;
    lidar_items.reserve(lidar_factors.size());
    for (const auto &obs : lidar_factors) {
        const double q = trust.probability(obs.surface_id);
        if (q > 1e-6) lidar_items.emplace_back(&obs, q);
    }
    std::vector<std::pair<const VisualPhotometricObservation *, double>> visual_items;
    visual_items.reserve(visual_factors.size());
    if (camera.valid && camera.image != nullptr) {
        for (const auto &obs : visual_factors) {
            const double q = trust.probability(obs.surface_id);
            if (q > 1e-6) visual_items.emplace_back(&obs, q);
        }
    }
    const double zupt_information =
        use_zupt ? 1.0 / std::max(1e-8, config.zupt_velocity_std_mps * config.zupt_velocity_std_mps)
                 : 0.0;

    // Huber 代价在像素门限处截平，与 IRLS 白化行的梯度一致。投影出界不能靠丢行降低代价。
    const auto visual_cost = [&](double whitened) {
        const double r = std::min(std::abs(whitened), config.visual_pixel_gate);
        const double d = std::min(r, config.huber_delta);
        return d * (2.0 * r - d);
    };
    const auto build_normal = [&](const JointNavState &state, JointCovariance &H,
                                  JointTangent &g) {
        H.setZero();
        g.setZero();
        const PriorLinearization prior_lin = linearize_prior_factor(state, prior);
        double cost = prior_lin.residual.dot(whitener.information * prior_lin.residual);
        H.noalias() += prior_lin.jacobian.transpose() * whitener.information * prior_lin.jacobian;
        g.noalias() += prior_lin.jacobian.transpose() * whitener.information * prior_lin.residual;
        for (const auto &[obs, q] : lidar_items) {
            detail::LidarWhitenedRow row;
            if (!detail::build_lidar_row(state, *obs, q, row)) continue;
            const double inv_sigma = 1.0 / std::sqrt(row.variance);
            JointTangent jacobian = JointTangent::Zero();
            jacobian.head<6>() = row.jacobian.transpose() * inv_sigma;
            const double whitened = row.residual * inv_sigma;
            H.noalias() += jacobian * jacobian.transpose();
            g.noalias() += jacobian * whitened;
            cost += whitened * whitened;
        }
        for (const auto &[obs, q] : visual_items) {
            const double sigma_eff = std::max(0.5, obs->intensity_sigma) / std::sqrt(q);
            const double inv_sigma = 1.0 / sigma_eff;
            for (size_t k = 0; k < kJointVisualPatchPixels; ++k) {
                double residual = 0.0;
                Eigen::Matrix<double, 1, 6> jacobian6;
                if (!evaluate_visual_pixel(state, obs->reference_points_W[k],
                                           obs->reference_intensity[k], camera, residual,
                                           jacobian6)) {
                    cost += visual_cost(config.visual_pixel_gate);
                    continue;
                }
                const double whitened = residual * inv_sigma;
                cost += visual_cost(whitened);
                const double weight = detail::huber_weight(whitened, config.huber_delta,
                                                           config.visual_pixel_gate);
                if (!(weight > 0.0)) continue;
                const double scale = inv_sigma * std::sqrt(weight);
                JointTangent jacobian = JointTangent::Zero();
                jacobian.head<6>() = jacobian6.transpose() * scale;
                H.noalias() += jacobian * jacobian.transpose();
                g.noalias() += jacobian * (whitened * std::sqrt(weight));
            }
        }
        if (zupt_information > 0.0) {
            H.block<3, 3>(6, 6).diagonal().array() += zupt_information;
            g.segment<3>(6) += state.v * zupt_information;
            cost += state.v.squaredNorm() * zupt_information;
        }
        H = (0.5 * (H + H.transpose())).eval();
        return cost;
    };

    SolveOutput out;
    JointCovariance H = JointCovariance::Zero();
    JointTangent g = JointTangent::Zero();
    const int max_iterations = std::max(1, config.max_iterations);
    double cost = build_normal(state, H, g);
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        ++out.iterations;
        const Eigen::LDLT<JointCovariance> solver(H);
        if (solver.info() != Eigen::Success) {
            throw std::runtime_error("联合信息矩阵分解失败");
        }
        JointTangent delta = solver.solve(-g);
        if (!delta.allFinite()) {
            throw std::runtime_error("联合迭代增量非有限");
        }
        // 光度项跨越双线性像素单元时，整步可能令真实目标上升。A、B 使用相同的下降检验。
        const bool small_full_step = delta.norm() < config.convergence_tol;
        JointNavState next = retract_joint_state(state, delta);
        double next_cost = build_normal(next, H, g);
        while (!visual_items.empty() && next_cost > cost && delta.norm() >= config.convergence_tol && !delta.isZero(0.0)) {
            delta *= 0.5;
            next = retract_joint_state(state, delta);
            next_cost = build_normal(next, H, g);
        }
        if (!visual_items.empty() && next_cost > cost) {
            // 插值折点可能让所有试步都上升。若原始步仍大，这是停滞，不能据此写图。
            build_normal(state, H, g);
            out.converged = small_full_step;
            out.line_search_stalled = !small_full_step;
            break;
        }
        state = next;
        if (delta.norm() < config.convergence_tol) {
            out.converged = true;
            break;
        }
        cost = next_cost;
    }
    Eigen::SelfAdjointEigenSolver<JointCovariance> eigen(H);
    out.min_information_eigen = eigen.info() == Eigen::Success
                                    ? eigen.eigenvalues()(0)
                                    : 0.0;
    const Eigen::LLT<JointCovariance> factor(H);
    if (factor.info() == Eigen::Success) {
        out.covariance = factor.solve(JointCovariance::Identity());
    } else {
        out.covariance = Eigen::LDLT<JointCovariance>(H).solve(JointCovariance::Identity());
    }
    out.covariance = (0.5 * (out.covariance + out.covariance.transpose())).eval();
    if (!out.covariance.allFinite()) {
        throw std::runtime_error("联合迭代后验协方差非有限");
    }
    out.state = state;
    return out;
}

// 复用底图的整批准入和锁。两种模态共享同一 IMU 位姿，视觉证据使用相应的当前相机位姿。
KeyframeObservationBatch write_observations(
                        const JointMapTarget &target, const JointFrameObservations &observations,
                        const JointFrameCamera &camera, const StaticTrustTable &trust,
                        const std::vector<LidarSurfaceObservation> &lidar,
                        const std::vector<VisualPhotometricObservation> &visual,
                        const JointNavState &state, JointMapWrite &receipt) {
    if ((!observations.map_lidar_admitted || lidar.empty()) && visual.empty()) return {};
    ObservationFrameRecord frame;
    frame.keyframe_id = target.keyframe_id;
    frame.stamp_ns = target.stamp_ns;
    frame.calibration_revision = observations.calibration_revision;
    frame.map_lidar_admitted = observations.map_lidar_admitted;
    frame.T_W_I = detail::isometry_from_state(state);
    for (const auto &obs : lidar) {
        frame.lidar_points.push_back({obs.surface_id, obs.point_I, frame.T_W_I * obs.point_I, true});
    }
    if (!visual.empty()) {
        frame.heldout_gray_image = *camera.image;
        frame.T_C_W = detail::isometry_from_camera(camera) * frame.T_W_I.inverse();
        for (const auto &obs : visual) {
            auto &patch = frame.visual_patches.emplace_back();
            patch.surface_id = obs.surface_id;
            patch.visual_point_id = obs.visual_point_id;
            patch.T_C_W = frame.T_C_W;
            patch.fx = camera.fx;
            patch.fy = camera.fy;
            patch.cx = camera.cx;
            patch.cy = camera.cy;
            patch.uv_px = obs.observed_uv;
            patch.intensity_sigma = obs.intensity_sigma;
            patch.ref_patch = obs.observed_patch;
        }
    }
    auto batch = build_keyframe_batch(frame);
    for (auto &cluster : batch.lidar_clusters) cluster.static_prior = trust.probability(cluster.surface_id);
    if (!target.map.ingest_keyframe(batch)) throw std::runtime_error("联合估计写图批次被拒绝");
    ++receipt.commits;
    return batch;
}

// 从实际提交批次的激光位姿和视觉外参分别还原同一个测量点，按共享表面统计分裂。
void measure_split(const std::vector<LidarSurfaceObservation> &lidar, const JointFrameCamera &camera,
                   const KeyframeObservationBatch &geometry, const KeyframeObservationBatch &texture,
                   JointMapWrite &receipt) {
    if (geometry.lidar_clusters.empty() || texture.visual_patches.empty()) return;
    std::unordered_map<uint64_t, Eigen::Isometry3d> visual_poses;
    for (const auto &[id, patch] : texture.visual_patches) visual_poses.emplace(id, patch.T_C_W.inverse());
    const Eigen::Isometry3d T_C_I = detail::isometry_from_camera(camera);
    const Eigen::Isometry3d lidar_pose = (T_C_I * geometry.T_W_I.inverse()).inverse();
    for (const auto &obs : lidar) {
        const auto it = visual_poses.find(obs.surface_id);
        if (it == visual_poses.end()) continue;
        const Eigen::Vector3d point_C = T_C_I * obs.point_I;
        const Eigen::Vector3d diff = it->second * point_C - lidar_pose * point_C;
        const double normal = obs.normal_W.dot(diff);
        receipt.split_normal_sq += normal * normal;
        receipt.split_3d_sq += diff.squaredNorm();
        ++receipt.shared_points;
    }
}

} // 匿名命名空间

// 严格 SO(3) 指数映射：phi 为旋转向量，零向量退化为单位阵。
[[nodiscard]] Eigen::Matrix3d so3_exp(const Eigen::Vector3d &phi) {
    const double angle = phi.norm();
    if (!(angle > 1e-12) || !std::isfinite(angle)) {
        return Eigen::Matrix3d::Identity();
    }
    return Eigen::AngleAxisd(angle, phi / angle).toRotationMatrix();
}

// 严格 SO(3) 对数映射：返回旋转向量，近零转角稳定归零。
[[nodiscard]] Eigen::Vector3d so3_log(const Eigen::Matrix3d &rotation) {
    const Eigen::AngleAxisd axis_angle(rotation);
    const double angle = axis_angle.angle();
    if (!(angle > 1e-12)) {
        return Eigen::Vector3d::Zero();
    }
    return angle * axis_angle.axis();
}

// 右逆雅可比 J_r^{-1}(phi)：Log(R Exp(delta)) 在 delta=0 处的导数。
[[nodiscard]] Eigen::Matrix3d right_inverse_jacobian(const Eigen::Vector3d &phi) {
    const double angle = phi.norm();
    const Eigen::Matrix3d cross = hat(phi);
    double coefficient = 1.0 / 12.0;
    if (angle > 1e-3) {
        const double half = 0.5 * angle;
        coefficient = (1.0 - half / std::tan(half)) / (angle * angle);
    } else if (angle > 1e-8) {
        coefficient = 1.0 / 12.0 + angle * angle / 720.0;
    }
    return Eigen::Matrix3d::Identity() + 0.5 * cross + coefficient * cross * cross;
}

// 在状态上施加右乘切空间增量：旋转右乘 Exp，其余分量直接相加。
[[nodiscard]] JointNavState retract_joint_state(const JointNavState &state,
                                                       const JointTangent &delta) {
    JointNavState next = state;
    next.R = state.R * so3_exp(delta.head<3>());
    next.p += delta.segment<3>(3);
    next.v += delta.segment<3>(6);
    next.bg += delta.segment<3>(9);
    next.ba += delta.segment<3>(12);
    return next;
}

[[nodiscard]] InertialState to_inertial_state(const JointNavState &state) {
    InertialState out;
    out.R = state.R;
    out.p = state.p;
    out.v = state.v;
    out.bg = state.bg;
    out.ba = state.ba;
    return out;
}

[[nodiscard]] JointNavState from_inertial_state(const InertialState &state) {
    JointNavState out;
    out.R = state.R;
    out.p = state.p;
    out.v = state.v;
    out.bg = state.bg;
    out.ba = state.ba;
    return out;
}

// LiDAR 点面残差 r = n_W^T (R p_I + p - c_W)。
[[nodiscard]] double evaluate_lidar_residual(const JointNavState &state,
                                                    const LidarSurfaceObservation &observation) {
    return observation.normal_W.dot(point_to_world(state, observation.point_I) -
                                    observation.center_W);
}

// 点面残差对右乘位姿增量 [delta_theta(3), delta_p(3)] 的解析雅可比。
[[nodiscard]] Eigen::Matrix<double, 1, 6> lidar_pose_jacobian(
    const JointNavState &state, const LidarSurfaceObservation &observation) {
    const Eigen::Vector3d normal_I = state.R.transpose() * observation.normal_W;
    Eigen::Matrix<double, 1, 6> jacobian;
    // -n_W^T R [p_I]_x = -(normal_I x p_I)^T，平移块为 n_W^T。
    jacobian.head<3>() = -(normal_I.cross(observation.point_I)).transpose();
    jacobian.tail<3>() = observation.normal_W.transpose();
    return jacobian;
}

// 单像素视觉光度残差与 6-DoF 雅可比：r = I_t(pi(T_CI T_WI^{-1} p_W)) - I_ref。
[[nodiscard]] bool evaluate_visual_pixel(const JointNavState &state,
                                                const Eigen::Vector3d &point_W,
                                                float reference_intensity,
                                                const JointFrameCamera &camera, double &residual,
                                                Eigen::Matrix<double, 1, 6> &jacobian) {
    if (!camera.valid || camera.image == nullptr || !camera.image->valid() ||
        !point_W.allFinite() || !std::isfinite(reference_intensity)) {
        return false;
    }
    const Eigen::Vector3d point_I = state.R.transpose() * (point_W - state.p);
    const Eigen::Vector3d point_C = camera.R_CI * point_I + camera.t_CI;
    if (!(point_C.z() > 0.1) || !point_C.allFinite()) {
        return false;
    }
    const double inv_z = 1.0 / point_C.z();
    const double u = camera.fx * point_C.x() * inv_z + camera.cx;
    const double v = camera.fy * point_C.y() * inv_z + camera.cy;
    double intensity = 0.0;
    double grad_u = 0.0;
    double grad_v = 0.0;
    if (!camera.image->sample_bilinear(u, v, intensity, grad_u, grad_v)) {
        return false;
    }
    residual = intensity - static_cast<double>(reference_intensity);
    Eigen::Matrix<double, 2, 3> projection;
    projection << camera.fx * inv_z, 0.0, -camera.fx * point_C.x() * inv_z * inv_z, 0.0,
        camera.fy * inv_z, -camera.fy * point_C.y() * inv_z * inv_z;
    const Eigen::RowVector2d image_gradient(grad_u, grad_v);
    const Eigen::Matrix<double, 1, 3> gradient_point_C = image_gradient * projection;
    // 相机点的右扰动导数 dp_C/d(delta_theta) = R_CI [p_I]_x，dp_C/d(delta_p) = -R_CI R_WI^T。
    jacobian.head<3>() = gradient_point_C * camera.R_CI * hat(point_I);
    jacobian.tail<3>() = -gradient_point_C * camera.R_CI * state.R.transpose();
    return jacobian.allFinite();
}

// 先验残差与解析雅可比：旋转使用 log((R^-)^T R) 与右逆雅可比 J_r^{-1}。
[[nodiscard]] PriorLinearization linearize_prior_factor(const JointNavState &state,
                                                               const JointPrior &prior) {
    PriorLinearization out;
    const Eigen::Vector3d rotation_error = so3_log(prior.state.R.transpose() * state.R);
    out.residual << rotation_error, state.p - prior.state.p, state.v - prior.state.v,
        state.bg - prior.state.bg, state.ba - prior.state.ba;
    out.jacobian.setZero();
    out.jacobian.block<3, 3>(0, 0) = right_inverse_jacobian(rotation_error);
    out.jacobian.block<12, 12>(3, 3).setIdentity();
    return out;
}

StaticTrustTable::StaticTrustTable(StaticTrustConfig config) : config_(config) {}

double StaticTrustTable::probability(uint64_t surface_id) const {
    if (!is_valid_surface_id(surface_id)) return 0.0;
    const auto found = probability_.find(surface_id);
    return found == probability_.end() ? config_.initial_probability : found->second;
}

bool StaticTrustTable::observe(uint64_t surface_id, bool is_static) {
    if (!is_valid_surface_id(surface_id)) return false;
    const auto found = probability_.find(surface_id);
    const double previous = found == probability_.end() ? config_.initial_probability : found->second;
    const double target = is_static ? config_.static_target : config_.dynamic_target;
    const double decay = std::clamp(config_.observation_decay, 0.0, 1.0);
    const double updated = std::clamp((1.0 - decay) * previous + decay * target, 0.0, 1.0);
    probability_[surface_id] = updated;
    if (config_.retract_threshold > 0.0 && previous >= config_.retract_threshold &&
        updated < config_.retract_threshold) {
        ++retract_events_;
        return true;
    }
    return false;
}

bool StaticTrustTable::should_retract(uint64_t surface_id) const {
    return is_valid_surface_id(surface_id) && probability(surface_id) < config_.retract_threshold;
}

size_t StaticTrustTable::tracked_surfaces() const noexcept { return probability_.size(); }
size_t StaticTrustTable::retract_events() const noexcept { return retract_events_; }

JointPlaneMap::JointPlaneMap() : JointPlaneMap(FitConfig{}) {}

JointPlaneMap::JointPlaneMap(FitConfig config) : config_(config) {}

void JointPlaneMap::add_point(uint64_t surface_id, const Eigen::Vector3d &point_W) {
    if (!is_valid_surface_id(surface_id) || !point_W.allFinite()) return;
    auto &accumulator = accumulators_[surface_id];
    ++accumulator.count;
    accumulator.sum += point_W;
    accumulator.sum_outer.noalias() += point_W * point_W.transpose();
}

void JointPlaneMap::finalize() {
    planes_.clear();
    for (const auto &[surface_id, accumulator] : accumulators_) {
        if (accumulator.count < std::max<size_t>(3, config_.min_points)) continue;
        const double inverse_count = 1.0 / static_cast<double>(accumulator.count);
        const Eigen::Vector3d mean = accumulator.sum * inverse_count;
        Eigen::Matrix3d covariance =
            accumulator.sum_outer * inverse_count - mean * mean.transpose();
        covariance = (0.5 * (covariance + covariance.transpose())).eval();
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(covariance);
        if (eigen.info() != Eigen::Success) continue;
        const Eigen::Vector3d eigenvalues = eigen.eigenvalues().cwiseMax(0.0);
        const double planarity = eigenvalues(0) / std::max(eigenvalues(1), 1e-12);
        if (!(planarity <= config_.max_planarity)) continue;
        JointSurfacePlane plane;
        plane.surface_id = surface_id;
        plane.normal_W = eigen.eigenvectors().col(0).normalized();
        plane.center_W = mean;
        plane.residual_rms_m = std::sqrt(eigenvalues(0));
        plane.surface_proj_var_m2 = std::max(config_.default_proj_var_m2, eigenvalues(0));
        plane.planarity = planarity;
        plane.support_points = accumulator.count;
        plane.valid = plane.normal_W.allFinite() && plane.center_W.allFinite();
        if (plane.valid) planes_.emplace(surface_id, plane);
    }
    accumulators_.clear();
}

const JointSurfacePlane *JointPlaneMap::find(uint64_t surface_id) const {
    const auto found = planes_.find(surface_id);
    return found == planes_.end() ? nullptr : &found->second;
}

size_t JointPlaneMap::size() const noexcept { return planes_.size(); }

const std::unordered_map<uint64_t, JointSurfacePlane> &JointPlaneMap::planes() const noexcept {
    return planes_;
}

JointPrior propagate_prior(const JointNavState &previous, const JointCovariance &previous_cov,
                           const InertialInterval &interval, const Eigen::Vector3d &gravity,
                           const JointEstimatorConfig &config) {
    const InertialState start = to_inertial_state(previous);
    const InertialState predicted = interval.predict(start, gravity);
    // 对 r(x, f(x)) = 0 求导。两端共用同一白化矩阵，在求解 J_end F = -J_start 时抵消。
    const InertialRows rows = interval.linearize(start, predicted, gravity);
    const JointCovariance transition =
        rows.J.rightCols<15>().partialPivLu().solve(-rows.J.leftCols<15>());
    Eigen::Matrix<double, 15, 1> process_diagonal;
    process_diagonal << Eigen::Vector3d::Constant(config.process_rot_std_rad * config.process_rot_std_rad),
        Eigen::Vector3d::Constant(config.process_pos_std_m * config.process_pos_std_m),
        Eigen::Vector3d::Constant(config.process_vel_std_mps * config.process_vel_std_mps),
        Eigen::Vector3d::Constant(config.process_bias_std * config.process_bias_std),
        Eigen::Vector3d::Constant(config.process_bias_std * config.process_bias_std);
    JointPrior prior;
    prior.state = from_inertial_state(predicted);
    prior.covariance = transition * previous_cov * transition.transpose();
    prior.covariance.diagonal() += process_diagonal;
    prior.covariance = (0.5 * (prior.covariance + prior.covariance.transpose())).eval();
    return prior;
}

PoseGram lidar_factor_pose_gram(const JointNavState &state,
                                const LidarSurfaceObservation &observation, double trust_weight) {
    detail::LidarWhitenedRow row;
    if (!detail::build_lidar_row(state, observation, trust_weight, row)) {
        return PoseGram::Zero();
    }
    const double inverse_sigma = 1.0 / std::sqrt(row.variance);
    PoseRow pose_row;
    pose_row.head<6>() = row.jacobian.transpose() * inverse_sigma;
    pose_row(6) = row.residual * inverse_sigma;
    return pose_row * pose_row.transpose();
}

PoseGram visual_factor_pose_gram(const JointNavState &state,
                                 const VisualPhotometricObservation &observation,
                                 const JointFrameCamera &camera, double trust_weight,
                                 const JointEstimatorConfig &config) {
    PoseGram gram = PoseGram::Zero();
    if (!(trust_weight > 1e-6) || !camera.valid || camera.image == nullptr ||
        !camera.image->valid()) {
        return gram;
    }
    const double sigma_eff = std::max(0.5, observation.intensity_sigma) / std::sqrt(trust_weight);
    const double inverse_sigma = 1.0 / sigma_eff;
    for (size_t k = 0; k < kJointVisualPatchPixels; ++k) {
        double residual = 0.0;
        Eigen::Matrix<double, 1, 6> jacobian;
        if (!evaluate_visual_pixel(state, observation.reference_points_W[k],
                                   observation.reference_intensity[k], camera, residual,
                                   jacobian)) {
            continue;
        }
        const double whitened = residual * inverse_sigma;
        const double weight =
            detail::huber_weight(whitened, config.huber_delta, config.visual_pixel_gate);
        if (!(weight > 0.0)) continue;
        const double scale = inverse_sigma * std::sqrt(weight);
        PoseRow pose_row;
        pose_row.head<6>() = jacobian.transpose() * scale;
        pose_row(6) = whitened * std::sqrt(weight);
        gram.noalias() += pose_row * pose_row.transpose();
    }
    return gram;
}

std::vector<size_t> select_visual_patch_indices(
    const std::vector<VisualPatchCandidate> &candidates, const Eigen::Isometry3d &T_W_B,
    const Eigen::Isometry3d &T_C_B, const LidarDiagnosisResult &lidar_diagnosis,
    const VisualSelectionConfig &config, VisualSelectionMode mode, uint64_t seed) {
    return detail::select_visual_patch_indices_impl(candidates, T_W_B, T_C_B, lidar_diagnosis,
                                                    config, mode, seed);
}

FrameMeasurementPlan plan_frame_measurements(const JointPrior &prior,
                                             const JointFrameObservations &observations,
                                             const JointFrameCamera &camera,
                                             const StaticTrustTable &trust,
                                             const JointEstimatorConfig &config) {
    FrameMeasurementPlan plan;
    const Eigen::Matrix<double, 6, 6> pose_covariance = prior.covariance.topLeftCorner<6, 6>();
    // 1) 在原始先验处试算一次 LiDAR-only IEKF 得到初始猜测 x_L。
    std::vector<size_t> trial_observation_indices;
    const auto trial_candidates = detail::build_lidar_candidates(prior.state, observations.lidar, trust,
                                                         trial_observation_indices);
    const LidarDiagnosisResult trial_diagnosis =
        select_lidar_and_diagnose(trial_candidates, pose_covariance, config.lidar_cfg);
    std::vector<LidarSurfaceObservation> trial_factors;
    for (size_t index : trial_diagnosis.selected_indices) {
        trial_factors.push_back(observations.lidar[trial_observation_indices[index]]);
    }
    const SolveOutput trial = solve_joint_map(prior, trial_factors, {}, camera, trust, config, false, prior.state);
    plan.lidar_trial_state = trial.state;
    // 2) 在 x_L 处重建候选并做双矩阵诊断；覆盖不足先扩充 LiDAR 预算再复检。
    std::vector<size_t> lidar_observation_indices;
    const auto candidates = detail::build_lidar_candidates(trial.state, observations.lidar, trust,
                                                   lidar_observation_indices);
    plan.diagnosis = select_lidar_and_diagnose(candidates, pose_covariance, config.lidar_cfg);
    if (plan.diagnosis.status == ObservabilityStatus::SelectionCoverageDeficit &&
        config.lidar_expanded_budget > config.lidar_cfg.max_selected) {
        LidarSelectionConfig expanded = config.lidar_cfg;
        expanded.max_selected = config.lidar_expanded_budget;
        const LidarDiagnosisResult expanded_diagnosis =
            select_lidar_and_diagnose(candidates, pose_covariance, expanded);
        if (expanded_diagnosis.selected_indices.size() > plan.diagnosis.selected_indices.size()) {
            plan.diagnosis = expanded_diagnosis;
            plan.lidar_budget_expanded = true;
        }
    }
    for (size_t index : plan.diagnosis.selected_indices) {
        plan.lidar_indices.push_back(lidar_observation_indices[index]);
    }
    // 3) 视觉选点：仅按光度噪声、Huber 核与 q_j 定权；退化时按 J_V D U_w 分配追加预算。
    const bool degenerate =
        plan.diagnosis.status == ObservabilityStatus::TrueGeometricDegeneracy ||
        plan.diagnosis.status == ObservabilityStatus::JointObservabilityDeficit;
    if (config.enable_visual && camera.valid && camera.image != nullptr &&
        !observations.visual.empty()) {
        std::vector<size_t> visual_observation_indices;
        const auto visual_candidates = detail::build_visual_candidates(trial.state, observations.visual,
                                                               camera, trust,
                                                               visual_observation_indices);
        if (!visual_candidates.empty()) {
            const Eigen::Isometry3d T_W_B = detail::isometry_from_state(trial.state);
            const Eigen::Isometry3d T_C_B = detail::isometry_from_camera(camera);
            if (config.visual_mode == VisualSelectionMode::WeakSubspace) {
                const auto picked = score_and_select_visual_patches(
                    visual_candidates, T_W_B, T_C_B, plan.diagnosis, config.visual_cfg);
                for (const auto &item : picked) {
                    plan.visual_indices.push_back(visual_observation_indices[item.candidate_index]);
                    plan.weak_visual_information += item.weak_subspace_score;
                }
            } else {
                const auto picked = select_visual_patch_indices(
                    visual_candidates, T_W_B, T_C_B, plan.diagnosis, config.visual_cfg,
                    config.visual_mode, config.random_seed);
                // 对照臂的得分只统计实际选中的块，避免全候选二次网格去重丢掉已选项。
                std::vector<VisualPatchCandidate> selected;
                for (size_t index : picked) {
                    plan.visual_indices.push_back(visual_observation_indices[index]);
                    selected.push_back(visual_candidates[index]);
                }
                VisualSelectionConfig scoring = config.visual_cfg;
                scoring.min_weak_score = 0.0;
                for (const auto &item : score_and_select_visual_patches(
                         selected, T_W_B, T_C_B, plan.diagnosis, scoring)) {
                    plan.weak_visual_information += item.weak_subspace_score;
                }
            }
        }
    }
    plan.visual_reinforced = degenerate && !plan.visual_indices.empty();
    return plan;
}

SerialIekfResult run_serial_iekf_frame(const JointPrior &prior,
                                       const JointFrameObservations &observations,
                                       const JointFrameCamera &camera,
                                       const StaticTrustTable &trust,
                                       const JointEstimatorConfig &config,
                                       const JointMapTarget *target) {
    const Clock::time_point start = Clock::now();
    SerialIekfResult out;
    const FrameMeasurementPlan plan =
        plan_frame_measurements(prior, observations, camera, trust, config);
    std::vector<LidarSurfaceObservation> lidar_factors;
    for (size_t index : plan.lidar_indices) lidar_factors.push_back(observations.lidar[index]);
    std::vector<VisualPhotometricObservation> visual_factors;
    for (size_t index : plan.visual_indices) visual_factors.push_back(observations.visual[index]);
    // LiDAR IEKF：得到半途写图位姿 x_L 与协方差 P_L。
    const SolveOutput lidar_solve =
        solve_joint_map(prior, lidar_factors, {}, camera, trust, config, false, prior.state);
    out.lidar_state = lidar_solve.state;
    out.lidar_covariance = lidar_solve.covariance;
    out.lidar_iterations = lidar_solve.iterations;
    KeyframeObservationBatch geometry;
    if (target) {
        geometry = write_observations(*target, observations, camera, trust, lidar_factors, {},
                                      out.lidar_state, out.map_write);
    }
    // 视觉 IEKF：把 (x_L, P_L) 当作 VIO 先验，只追加视觉光度因子。
    const JointPrior visual_prior{lidar_solve.state, lidar_solve.covariance};
    const SolveOutput visual_solve =
        solve_joint_map(visual_prior, {}, visual_factors, camera, trust, config, false, visual_prior.state);
    out.visual_state = visual_solve.state;
    out.visual_covariance = visual_solve.covariance;
    out.visual_iterations = visual_solve.iterations;
    if (target && !visual_factors.empty()) {
        // 视觉更新使用单独的关键帧编号，防止覆盖已提交的激光位姿。
        const JointMapTarget next{target->map, target->keyframe_id + 1, target->stamp_ns};
        const auto texture = write_observations(next, observations, camera, trust, {}, visual_factors,
                                                out.visual_state, out.map_write);
        measure_split(lidar_factors, camera, geometry, texture, out.map_write);
    }
    out.diagnosis = plan.diagnosis;
    out.lidar_budget_expanded = plan.lidar_budget_expanded;
    out.visual_reinforced = plan.visual_reinforced;
    out.lidar_selected = lidar_factors.size();
    out.visual_selected = visual_factors.size();
    out.weak_visual_information = plan.weak_visual_information;
    out.elapsed_ms = elapsed_ms(start);
    return out;
}

JointIteratedResult run_joint_iterated_frame(
    const JointPrior &prior, const JointFrameObservations &observations,
    const JointFrameCamera &camera, const StaticTrustTable &trust,
    const JointEstimatorConfig &config, StationaryHypothesisDetector *stationary_detector,
    const StationaryObservation *stationary_observation, const JointMapTarget *target) {
    const Clock::time_point start = Clock::now();
    JointIteratedResult out;
    bool use_zupt = false;
    if (stationary_detector != nullptr && stationary_observation != nullptr) {
        out.stationary = stationary_detector->update(*stationary_observation);
        use_zupt = config.enable_zupt && out.stationary.is_stationary;
    }
    out.zupt_applied = use_zupt;
    const FrameMeasurementPlan plan =
        plan_frame_measurements(prior, observations, camera, trust, config);
    std::vector<LidarSurfaceObservation> lidar_factors;
    for (size_t index : plan.lidar_indices) lidar_factors.push_back(observations.lidar[index]);
    std::vector<VisualPhotometricObservation> visual_factors;
    for (size_t index : plan.visual_indices) visual_factors.push_back(observations.visual[index]);
    // x_L 只初始化迭代点，残差和信息矩阵仍锚定唯一的原始先验。
    const SolveOutput solve =
        solve_joint_map(prior, lidar_factors, visual_factors, camera, trust, config, use_zupt,
                        plan.lidar_trial_state);
    out.state = solve.state;
    out.covariance = solve.covariance;
    out.iterations = solve.iterations;
    out.converged = solve.converged;
    out.line_search_stalled = solve.line_search_stalled;
    // 迭代耗尽时仍输出本帧轨迹供评分，但不把未收敛估计写入地图。
    if (target && solve.converged) {
        const auto batch = write_observations(*target, observations, camera, trust, lidar_factors,
                                              visual_factors, solve.state, out.map_write);
        measure_split(lidar_factors, camera, batch, batch, out.map_write);
    }
    out.final_information_min_eigen = solve.min_information_eigen;
    out.diagnosis = plan.diagnosis;
    out.lidar_budget_expanded = plan.lidar_budget_expanded;
    out.visual_reinforced = plan.visual_reinforced;
    out.lidar_selected = lidar_factors.size();
    out.visual_selected = visual_factors.size();
    out.weak_visual_information = plan.weak_visual_information;
    out.elapsed_ms = elapsed_ms(start);
    return out;
}

JacobianCheckResult run_jacobian_self_check() {
    return detail::run_jacobian_self_check_impl();
}

ZuptCheckResult run_zupt_check() { return detail::run_zupt_check_impl(); }

} // 命名空间 embodied_navigation::unified_map
