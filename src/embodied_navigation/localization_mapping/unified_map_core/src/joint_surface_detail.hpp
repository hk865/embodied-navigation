#pragma once

#include "embodied_navigation/unified_map_core/joint_surface_estimator.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <random>
#include <unordered_map>

// 联合表面估计的私有内联数学与因子求值辅助，供估计器和离线基准共用。
namespace embodied_navigation::unified_map {

// 反对称矩阵 [v]_x：使 [v]_x w = v x w。
[[nodiscard]] inline Eigen::Matrix3d hat(const Eigen::Vector3d &v) noexcept {
    Eigen::Matrix3d m;
    m << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
    return m;
}

// 将 IMU 系点变换到世界系。
[[nodiscard]] inline Eigen::Vector3d point_to_world(const JointNavState &state,
                                                    const Eigen::Vector3d &point_I) {
    return state.R * point_I + state.p;
}

namespace detail {

// Huber 鲁棒核的 IRLS 权重：|r| <= delta 时为 1，否则 delta/|r|；超出门限返回 0。
[[nodiscard]] inline double huber_weight(double residual, double delta, double gate) {
    const double magnitude = std::abs(residual);
    if (magnitude > gate) {
        return 0.0;
    }
    if (magnitude <= delta) {
        return 1.0;
    }
    return delta / magnitude;
}

// 先验协方差的逆与下三角分解缓存，用于重复迭代中的白化。
struct PriorWhitener {
    JointCovariance information = JointCovariance::Identity();
    bool valid = false;

    explicit PriorWhitener(const JointCovariance &covariance) {
        if (!covariance.allFinite()) {
            return;
        }
        const Eigen::LLT<JointCovariance> factor(covariance);
        if (factor.info() != Eigen::Success) {
            return;
        }
        information = factor.solve(JointCovariance::Identity());
        information = (0.5 * (information + information.transpose())).eval();
        valid = information.allFinite();
    }
};

// LiDAR 观测的白化行：返回残差与 1x6 雅可比及有效方差，无效或权重过低时返回 false。
struct LidarWhitenedRow {
    double residual = 0.0;
    Eigen::Matrix<double, 1, 6> jacobian = Eigen::Matrix<double, 1, 6>::Zero();
    double variance = 1.0;
};

[[nodiscard]] inline bool build_lidar_row(const JointNavState &state,
                                          const LidarSurfaceObservation &observation,
                                          double trust_weight, LidarWhitenedRow &out) {
    const double raw_variance = observation.point_var_m2 + observation.surface_proj_var_m2 +
                                observation.model_var_m2;
    if (!(trust_weight > 1e-6) || !(raw_variance > 0.0) || !std::isfinite(raw_variance)) {
        return false;
    }
    out.variance = raw_variance / trust_weight;
    out.residual = evaluate_lidar_residual(state, observation);
    out.jacobian = lidar_pose_jacobian(state, observation);
    return std::isfinite(out.residual) && out.variance > 0.0 && out.jacobian.allFinite();
}

// 视觉因子逐像素白化行：按光度噪声与 Huber 核加权，不把预算比例当统计权重。
struct VisualWhitenedRow {
    double residual = 0.0;
    Eigen::Matrix<double, 1, 6> jacobian = Eigen::Matrix<double, 1, 6>::Zero();
};

inline Eigen::Isometry3d isometry_from_state(const JointNavState &state) {
    Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
    transform.linear() = state.R;
    transform.translation() = state.p;
    return transform;
}

inline Eigen::Isometry3d isometry_from_camera(const JointFrameCamera &camera) {
    Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
    transform.linear() = camera.R_CI;
    transform.translation() = camera.t_CI;
    return transform;
}

// 将视觉候选统一组装为选点原语所需描述，统计噪声中已含静态信任 q_j。
inline std::vector<VisualPatchCandidate> build_visual_candidates(
    const JointNavState &state, const std::vector<VisualPhotometricObservation> &observations,
    const JointFrameCamera &camera, const StaticTrustTable &trust,
    std::vector<size_t> &observation_indices) {
    (void)state;
    std::vector<VisualPatchCandidate> candidates;
    observation_indices.clear();
    if (!camera.valid || !(camera.fx > 1.0) || !(camera.fy > 1.0)) {
        return candidates;
    }
    for (size_t i = 0; i < observations.size(); ++i) {
        const auto &obs = observations[i];
        const double q = trust.probability(obs.surface_id);
        if (!(q > 1e-6) || !obs.center_W.allFinite()) {
            continue;
        }
        VisualPatchCandidate candidate;
        candidate.patch_id = i;
        candidate.surface_id = obs.surface_id;
        candidate.point_world = obs.center_W;
        candidate.pixel_uv = obs.observed_uv;
        candidate.image_grad = obs.observed_grad_uv;
        candidate.fx = camera.fx;
        candidate.fy = camera.fy;
        candidate.intensity_sigma = std::max(0.5, obs.intensity_sigma) / std::sqrt(q);
        candidate.quality_ok = obs.observed_grad_uv.allFinite() &&
                               obs.reference_points_W[0].allFinite();
        candidates.push_back(candidate);
        observation_indices.push_back(i);
    }
    return candidates;
}

// 在给定位姿处组装 LiDAR 候选；方差按 q_j 缩放使信息量正比于静态概率。
inline std::vector<LidarCandidate> build_lidar_candidates(
    const JointNavState &state, const std::vector<LidarSurfaceObservation> &observations,
    const StaticTrustTable &trust, std::vector<size_t> &observation_indices) {
    std::vector<LidarCandidate> candidates;
    observation_indices.clear();
    candidates.reserve(observations.size());
    for (size_t i = 0; i < observations.size(); ++i) {
        const auto &obs = observations[i];
        const double q = trust.probability(obs.surface_id);
        if (!(q > 1e-6)) {
            continue;
        }
        LidarCandidate candidate;
        candidate.surface_id = obs.surface_id;
        candidate.jacobian = lidar_pose_jacobian(state, obs);
        candidate.residual_m = evaluate_lidar_residual(state, obs);
        candidate.point_var_m2 = obs.point_var_m2 / q;
        candidate.surface_proj_var_m2 = obs.surface_proj_var_m2 / q;
        candidate.model_var_m2 = obs.model_var_m2 / q;
        if (!candidate.jacobian.allFinite() || !std::isfinite(candidate.residual_m)) {
            continue;
        }
        candidates.push_back(candidate);
        observation_indices.push_back(i);
    }
    return candidates;
}

inline std::vector<size_t> select_visual_patch_indices_impl(
    const std::vector<VisualPatchCandidate> &candidates, const Eigen::Isometry3d &T_W_B,
    const Eigen::Isometry3d &T_C_B, const LidarDiagnosisResult &lidar_diagnosis,
    const VisualSelectionConfig &config, VisualSelectionMode mode, uint64_t seed) {
    std::vector<size_t> picked;
    const bool degenerate = lidar_diagnosis.status == ObservabilityStatus::TrueGeometricDegeneracy ||
                            lidar_diagnosis.status == ObservabilityStatus::JointObservabilityDeficit;
    const size_t total_budget = config.base_budget + (degenerate ? config.degeneracy_extra_budget : 0);
    if (total_budget == 0 || candidates.empty()) return picked;
    if (mode == VisualSelectionMode::WeakSubspace) {
        for (const auto &item : score_and_select_visual_patches(candidates, T_W_B, T_C_B,
                                                                lidar_diagnosis, config)) {
            picked.push_back(item.candidate_index);
        }
        return picked;
    }
    std::vector<size_t> eligible;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto &candidate = candidates[i];
        if (!candidate.quality_ok || candidate.image_grad.norm() < config.min_grad_norm) continue;
        const Eigen::Vector3d point_B =
            T_W_B.linear().transpose() * (candidate.point_world - T_W_B.translation());
        const Eigen::Vector3d point_C = T_C_B * point_B;
        if (!(point_C.z() > 0.1)) continue;
        eligible.push_back(i);
    }
    if (mode == VisualSelectionMode::GradientMagnitude) {
        std::stable_sort(eligible.begin(), eligible.end(), [&](size_t left, size_t right) {
            const double left_norm = candidates[left].image_grad.norm();
            const double right_norm = candidates[right].image_grad.norm();
            if (left_norm != right_norm) return left_norm > right_norm;
            return left < right;
        });
    } else {
        std::mt19937_64 engine(seed);
        std::shuffle(eligible.begin(), eligible.end(), engine);
    }
    std::unordered_map<int64_t, size_t> cell_counts;
    std::unordered_map<uint64_t, size_t> surface_counts;
    const int cell_px = std::max(8, config.grid_cell_px);
    for (size_t index : eligible) {
        if (picked.size() >= total_budget) break;
        const auto &candidate = candidates[index];
        const int gx = static_cast<int>(std::floor(candidate.pixel_uv.x() / cell_px));
        const int gy = static_cast<int>(std::floor(candidate.pixel_uv.y() / cell_px));
        const int64_t cell_key = (static_cast<int64_t>(gx) << 32) ^ static_cast<uint32_t>(gy);
        if (cell_counts[cell_key] >= 1 ||
            surface_counts[candidate.surface_id] >= config.max_per_surface) {
            continue;
        }
        ++cell_counts[cell_key];
        ++surface_counts[candidate.surface_id];
        picked.push_back(index);
    }
    return picked;
}

inline JacobianCheckResult run_jacobian_self_check_impl() {
    JacobianCheckResult out;
    out.tolerance = 1e-6;
    const double h = 1e-6;
    JointNavState state;
    state.R = so3_exp(Eigen::Vector3d(0.12, -0.08, 0.25));
    state.p = Eigen::Vector3d(0.3, -0.2, 1.1);
    state.v = Eigen::Vector3d(0.4, -0.1, 0.05);
    state.bg = Eigen::Vector3d(0.002, -0.001, 0.003);
    state.ba = Eigen::Vector3d(0.01, -0.02, 0.005);
    // 1) LiDAR 点面 6-DoF 雅可比中心差分。
    LidarSurfaceObservation lidar;
    lidar.point_I = Eigen::Vector3d(-2.1, 0.7, 3.4);
    lidar.normal_W = Eigen::Vector3d(0.3, -0.7, 0.6).normalized();
    lidar.center_W = Eigen::Vector3d(1.2, -0.5, 0.9);
    const Eigen::Matrix<double, 1, 6> lidar_jacobian = lidar_pose_jacobian(state, lidar);
    double lidar_error = 0.0;
    for (int d = 0; d < 6; ++d) {
        JointTangent plus = JointTangent::Zero();
        JointTangent minus = JointTangent::Zero();
        plus(d) = h;
        minus(d) = -h;
        const double positive = evaluate_lidar_residual(retract_joint_state(state, plus), lidar);
        const double negative = evaluate_lidar_residual(retract_joint_state(state, minus), lidar);
        lidar_error = std::max(lidar_error, std::abs((positive - negative) / (2.0 * h) - lidar_jacobian(0, d)));
    }
    out.lidar_max_abs_error = lidar_error;
    // 2) 视觉光度 6-DoF 雅可比中心差分：用平滑合成灰度图，采样点选在像素中心附近。
    GrayImageView image;
    image.width = 64;
    image.height = 48;
    image.intensities.resize(static_cast<size_t>(image.width) * image.height);
    for (int y = 0; y < image.height; ++y) {
        for (int x = 0; x < image.width; ++x) {
            image.intensities[static_cast<size_t>(y) * image.width + x] = static_cast<float>(
                60.0 + 1.4 * x + 0.9 * y + 0.015 * x * x - 0.01 * y * y +
                3.0 * std::sin(0.11 * x) * std::cos(0.09 * y));
        }
    }
    JointFrameCamera camera;
    camera.valid = true;
    camera.fx = 80.0;
    camera.fy = 80.0;
    camera.cx = 32.0;
    camera.cy = 24.0;
    camera.R_CI = so3_exp(Eigen::Vector3d(0.01, -0.02, 0.03));
    camera.t_CI = Eigen::Vector3d(0.03, -0.01, 0.02);
    camera.image = &image;
    double visual_error = 0.0;
    const double sample_u[] = {10.5, 20.5, 30.5, 40.5, 50.5};
    const double sample_v[] = {8.5, 16.5, 24.5, 32.5, 40.5};
    for (int p = 0; p < 5; ++p) {
        for (int q = 0; q < 5; ++q) {
            const double depth = 2.0 + 0.2 * static_cast<double>((p + 3 * q) % 7);
            const Eigen::Vector3d point_C((sample_u[p] - camera.cx) / camera.fx * depth,
                                          (sample_v[q] - camera.cy) / camera.fy * depth, depth);
            const Eigen::Vector3d point_I = camera.R_CI.transpose() * (point_C - camera.t_CI);
            const Eigen::Vector3d point_W = state.R * point_I + state.p;
            double reference = 0.0;
            double grad_u = 0.0;
            double grad_v = 0.0;
            if (!image.sample_bilinear(sample_u[p], sample_v[q], reference, grad_u, grad_v)) continue;
            double residual = 0.0;
            Eigen::Matrix<double, 1, 6> jacobian;
            if (!evaluate_visual_pixel(state, point_W, static_cast<float>(reference), camera,
                                       residual, jacobian)) {
                continue;
            }
            for (int d = 0; d < 6; ++d) {
                JointTangent plus = JointTangent::Zero();
                JointTangent minus = JointTangent::Zero();
                plus(d) = h;
                minus(d) = -h;
                double residual_plus = 0.0;
                double residual_minus = 0.0;
                Eigen::Matrix<double, 1, 6> unused_plus;
                Eigen::Matrix<double, 1, 6> unused_minus;
                if (!evaluate_visual_pixel(retract_joint_state(state, plus), point_W,
                                           static_cast<float>(reference), camera, residual_plus,
                                           unused_plus) ||
                    !evaluate_visual_pixel(retract_joint_state(state, minus), point_W,
                                           static_cast<float>(reference), camera, residual_minus,
                                           unused_minus)) {
                    continue;
                }
                visual_error = std::max(
                    visual_error,
                    std::abs((residual_plus - residual_minus) / (2.0 * h) - jacobian(0, d)));
            }
        }
    }
    out.visual_max_abs_error = visual_error;
    // 3) 先验残差（右乘旋转对数 + 其余分块）15 维中心差分。
    JointPrior prior;
    prior.state = state;
    prior.state.R = state.R * so3_exp(Eigen::Vector3d(0.05, -0.03, 0.02));
    prior.state.p += Eigen::Vector3d(0.02, -0.01, 0.03);
    prior.state.v += Eigen::Vector3d(-0.03, 0.02, 0.01);
    prior.state.bg += Eigen::Vector3d(0.0003, -0.0002, 0.0001);
    prior.state.ba += Eigen::Vector3d(0.001, 0.002, -0.001);
    const PriorLinearization prior_lin = linearize_prior_factor(state, prior);
    double prior_error = 0.0;
    for (int d = 0; d < 15; ++d) {
        JointTangent plus = JointTangent::Zero();
        JointTangent minus = JointTangent::Zero();
        plus(d) = h;
        minus(d) = -h;
        const JointTangent r_plus =
            linearize_prior_factor(retract_joint_state(state, plus), prior).residual;
        const JointTangent r_minus =
            linearize_prior_factor(retract_joint_state(state, minus), prior).residual;
        const JointTangent fd = (r_plus - r_minus) / (2.0 * h);
        prior_error = std::max(prior_error,
                               (fd - prior_lin.jacobian.col(d)).cwiseAbs().maxCoeff());
    }
    out.prior_max_abs_error = prior_error;
    out.passed = out.lidar_max_abs_error < out.tolerance &&
                 out.visual_max_abs_error < out.tolerance &&
                 out.prior_max_abs_error < out.tolerance;
    return out;
}

inline ZuptCheckResult run_zupt_check_impl() {
    ZuptCheckResult out;
    const double dt = 0.1;
    const Eigen::Vector3d gravity(0.0, 0.0, -9.81);
    StationaryConfig stationary_config;
    // 1) 0.5 m/s 匀速直行：两种可观测性场景均不得误触发。
    StationaryHypothesisDetector velocity_detector(stationary_config);
    for (int frame = 0; frame < 60; ++frame) {
        StationaryObservation obs;
        obs.gyro_debiased_rads = Eigen::Vector3d(0.001 * std::sin(0.3 * frame), 0.0, 0.0);
        obs.specific_force_debiased_mps2 = Eigen::Vector3d(0.0, 0.0, 9.81);
        obs.cmd_vel_mps = Eigen::Vector3d(0.5, 0.0, 0.0);
        obs.has_cmd_vel = true;
        obs.lv_observable = true;
        obs.lv_rel_shift_m = 0.5 * dt;
        obs.visual_parallax_px = 2.0;
        if (velocity_detector.update(obs).is_stationary) {
            ++out.constant_velocity_false_triggers;
        }
        ++out.constant_velocity_frames;
    }
    StationaryHypothesisDetector blind_detector(stationary_config);
    for (int frame = 0; frame < 60; ++frame) {
        StationaryObservation obs;
        obs.gyro_debiased_rads = Eigen::Vector3d::Zero();
        obs.specific_force_debiased_mps2 = Eigen::Vector3d(0.0, 0.0, 9.81);
        obs.lv_observable = false;
        if (blind_detector.update(obs).is_stationary) {
            ++out.constant_velocity_false_triggers;
        }
        ++out.constant_velocity_frames;
    }
    out.constant_velocity_false_trigger_rate =
        static_cast<double>(out.constant_velocity_false_triggers) /
        static_cast<double>(std::max<size_t>(1, out.constant_velocity_frames));
    // 2) 真静止：多模态确认静止并进入 ZUPT；对比有限协方差 ZUPT 的零漂抑制。
    const auto stationary_sequence = [&](const StationaryObservation &base) {
        StationaryObservation obs = base;
        obs.gyro_debiased_rads = Eigen::Vector3d::Zero();
        obs.specific_force_debiased_mps2 = Eigen::Vector3d(0.0, 0.0, 9.81);
        obs.cmd_vel_mps = Eigen::Vector3d::Zero();
        obs.has_cmd_vel = true;
        obs.lv_observable = true;
        obs.lv_rel_shift_m = 0.0005;
        obs.visual_parallax_px = 0.02;
        return obs;
    };
    StationaryHypothesisDetector stationary_detector(stationary_config);
    for (int frame = 0; frame < 60; ++frame) {
        const auto decision = stationary_detector.update(stationary_sequence({}));
        out.stationary_triggered = out.stationary_triggered || decision.is_stationary;
        ++out.stationary_frames;
    }
    // 恒定机体前向加速度偏差 0.05 m/s^2；ZUPT 应将累积速度漂移钳在有限协方差内。
    JointEstimatorConfig config;
    config.enable_zupt = true;
    config.max_iterations = 2;
    JointNavState initial;
    JointCovariance initial_covariance = JointCovariance::Zero();
    Eigen::Matrix<double, 15, 1> initial_std;
    initial_std << Eigen::Vector3d::Constant(0.02), Eigen::Vector3d::Constant(0.05),
        Eigen::Vector3d::Constant(0.1), Eigen::Vector3d::Constant(1e-3),
        Eigen::Vector3d::Constant(1e-3);
    initial_covariance = initial_std.array().square().matrix().asDiagonal();
    const auto drift_run = [&](bool enable_zupt, double *velocity_norm, double *covariance_trace) {
        JointNavState state = initial;
        JointCovariance covariance = initial_covariance;
        StationaryHypothesisDetector detector(stationary_config);
        StaticTrustTable trust;
        JointFrameObservations empty;
        JointFrameCamera invalid_camera;
        auto observation = stationary_sequence({});
        observation.specific_force_debiased_mps2.x() = 0.05;
        for (int frame = 0; frame < 50; ++frame) {
            std::vector<ImuReading> samples;
            for (int s = 0; s <= 4; ++s) {
                ImuReading reading;
                reading.stamp_ns = static_cast<int64_t>(frame) * 80000000LL +
                                   static_cast<int64_t>(s) * 20000000LL;
                reading.gyro = Eigen::Vector3d::Zero();
                reading.accel = Eigen::Vector3d(0.05, 0.0, 9.81);
                samples.push_back(reading);
            }
            const InertialInterval interval(samples, InertialState{});
            const JointPrior prior = propagate_prior(state, covariance, interval, gravity, config);
            JointEstimatorConfig frame_config = config;
            frame_config.enable_zupt = enable_zupt;
            const JointIteratedResult result = run_joint_iterated_frame(
                prior, empty, invalid_camera, trust, frame_config, &detector, &observation);
            state = result.state;
            covariance = result.covariance;
        }
        if (velocity_norm != nullptr) *velocity_norm = state.v.norm();
        if (covariance_trace != nullptr) {
            *covariance_trace = covariance.block<3, 3>(6, 6).trace();
        }
        return state.p.norm() * 1000.0;
    };
    out.drift_without_zupt_mm = drift_run(false, nullptr, nullptr);
    out.drift_with_zupt_mm =
        drift_run(true, &out.zupt_velocity_norm_mps, &out.velocity_covariance_trace);
    return out;
}

} // 命名空间 detail
} // 命名空间 embodied_navigation::unified_map
