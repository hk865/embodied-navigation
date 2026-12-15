#include "multimodal_motion_internal.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace embodied_navigation::unified_map::motion_detail {

ClusterGeometry summarize_cluster(const std::vector<Eigen::Vector3d> &points) {
    ClusterGeometry geometry;
    geometry.count = points.size();
    if (points.empty()) {
        return geometry;
    }
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    size_t finite_count = 0;
    for (const auto &point : points) {
        if (point.allFinite()) {
            mean += point;
            ++finite_count;
        }
    }
    if (finite_count == 0) {
        geometry.count = 0;
        return geometry;
    }
    mean /= static_cast<double>(finite_count);
    geometry.center = mean;
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    double max_radius = 0.0;
    for (const auto &point : points) {
        if (!point.allFinite()) {
            continue;
        }
        const Eigen::Vector3d delta = point - mean;
        covariance += delta * delta.transpose();
        max_radius = std::max(max_radius, delta.norm());
    }
    covariance /= static_cast<double>(finite_count);
    geometry.max_radius = max_radius;
    geometry.count = finite_count;
    if (finite_count < 3) {
        return geometry;
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
    if (solver.info() != Eigen::Success) {
        return geometry;
    }
    const Eigen::Vector3d eigenvalues = solver.eigenvalues();
    geometry.eigen_asc = Eigen::Vector3d(std::max(0.0, eigenvalues(0)),
                                         std::max(0.0, eigenvalues(1)),
                                         std::max(0.0, eigenvalues(2)));
    geometry.thickness = std::sqrt(geometry.eigen_asc(0));
    geometry.normal = solver.eigenvectors().col(0);
    const double norm = geometry.normal.norm();
    if (!(norm > 1e-9) || !geometry.normal.allFinite()) {
        geometry.normal = Eigen::Vector3d::UnitZ();
        return geometry;
    }
    geometry.normal /= norm;
    geometry.valid = true;
    return geometry;
}

GeometryMotionResult evaluate_geometry_motion(const SurfaceMotionConfig &config,
                                              const GeometryPrior &prior,
                                              const std::vector<Eigen::Vector3d> &points,
                                              const ClusterGeometry &current, double dt_s) {
    GeometryMotionResult result;
    result.drift_W = prior.drift_W;
    result.monotonic_normal_drift_m = prior.monotonic_normal_drift_m;
    result.last_normal_offset_m = prior.last_normal_offset_m;
    if (!prior.plane_valid || points.size() < config.min_motion_support_points ||
        current.count < config.min_motion_support_points || prior.normal_W.norm() < 1e-9) {
        return result;
    }
    const Eigen::Vector3d normal_prior = prior.normal_W.normalized();
    std::vector<double> residuals;
    residuals.reserve(points.size());
    for (const auto &point : points) {
        if (point.allFinite()) {
            residuals.push_back(normal_prior.dot(point - prior.center_W));
        }
    }
    if (residuals.empty()) {
        return result;
    }
    std::sort(residuals.begin(), residuals.end());
    const size_t mid = residuals.size() / 2;
    double offset = residuals.size() % 2 == 0 ? 0.5 * (residuals[mid - 1] + residuals[mid])
                                              : residuals[mid];
    if (std::abs(offset) < 1e-4) {
        offset = 0.0;
    }
    // 残差 MAD 过大说明先验平面与当前点簇不再一致（混合表面或平面碎裂），按几何不确定处理而非运动。
    std::vector<double> deviations;
    deviations.reserve(residuals.size());
    for (double residual : residuals) {
        deviations.push_back(std::abs(residual - offset));
    }
    std::sort(deviations.begin(), deviations.end());
    const size_t dev_mid = deviations.size() / 2;
    const double mad = deviations.size() % 2 == 0
                           ? 0.5 * (deviations[dev_mid - 1] + deviations[dev_mid])
                           : deviations[dev_mid];
    if (mad > config.max_offset_mad_m || std::abs(offset) > config.max_plane_jump_m) {
        // 残差散布过大或先验平面与当前点簇出现大幅跳变时按平面不连续处理，不计为亚体素慢漂移。
        result.monotonic_normal_drift_m = 0.5 * prior.monotonic_normal_drift_m;
        result.last_normal_offset_m = prior.last_normal_offset_m;
        result.drift_W = prior.drift_W;
        return result;
    }
    result.evaluated = true;
    // 用上一帧原始质心计算帧间质心位移，避免累积均值滞后把真实匀速运动放大、也避免把偶发偏移累积成漂移。
    const Eigen::Vector3d frame_center_delta = current.center - prior.last_center_W;
    const double center_shift_normal = normal_prior.dot(frame_center_delta);
    double monotonic = prior.monotonic_normal_drift_m;
    // 只累计实际帧间位移，反复累加相对历史均值的偏差会重复计算同一次位移。
    const bool drift_step_valid = std::abs(center_shift_normal) >= config.drift_step_min_m &&
                                  offset * center_shift_normal > 0.0;
    if (!drift_step_valid) {
        if (monotonic * offset < 0.0) {
            monotonic = 0.0;
        } else {
            monotonic *= 0.80;
        }
    } else if (monotonic == 0.0 || (monotonic > 0.0) == (offset > 0.0)) {
        monotonic += center_shift_normal;
    } else {
        monotonic = center_shift_normal;
    }
    monotonic = std::max(-0.6, std::min(0.6, monotonic));
    result.normal_offset_m = offset;
    result.monotonic_normal_drift_m = monotonic;
    result.last_normal_offset_m = offset;

    Eigen::Vector3d drift = config.drift_decay * prior.drift_W + frame_center_delta;
    if (drift.norm() > 1.0) {
        drift *= 1.0 / drift.norm();
    }
    result.drift_W = drift;

    const double dt = dt_s;
    // 在切平面内建立正交基，用跨帧最近邻对应点的中位位移估计子体素平移速度。
    // 该估计对支撑点集变化（视场裁剪、遮挡、LiDAR 固定角网格重采样）稳健，避免静态墙面质心漂移误报。
    Eigen::Vector3d basis_u = normal_prior.unitOrthogonal();
    if (!basis_u.allFinite() || !(basis_u.norm() > 1e-9)) {
        basis_u = Eigen::Vector3d::UnitX();
    }
    basis_u.normalize();
    Eigen::Vector3d basis_v = normal_prior.cross(basis_u).normalized();
    double velocity = 0.0;
    size_t matched_count = 0;
    if (prior.prev_points != nullptr && !prior.prev_points->empty()) {
        constexpr size_t kMaxCurrentSamples = 128;
        const size_t samples = std::min(points.size(), kMaxCurrentSamples);
        std::vector<Eigen::Vector2d> displacements;
        size_t sampled = 0;
        for (size_t index = 0; index < samples; ++index) {
            const Eigen::Vector3d &point = points[index * points.size() / samples];
            if (!point.allFinite()) {
                continue;
            }
            ++sampled;
            double best_distance = config.plane_match_radius_m;
            const Eigen::Vector3d *matched = nullptr;
            for (const auto &candidate : *prior.prev_points) {
                const double distance = (point - candidate).norm();
                if (distance <= best_distance) {
                    best_distance = distance;
                    matched = &candidate;
                }
            }
            if (matched == nullptr) {
                continue;
            }
            const Eigen::Vector3d delta = point - *matched;
            const Eigen::Vector3d in_plane = delta - normal_prior.dot(delta) * normal_prior;
            displacements.emplace_back(in_plane.dot(basis_u), in_plane.dot(basis_v));
        }
        matched_count = displacements.size();
        if (matched_count >= config.plane_min_matches &&
            static_cast<double>(matched_count) >=
                config.plane_inlier_ratio * static_cast<double>(std::max<size_t>(1, sampled))) {
            std::vector<double> xs;
            std::vector<double> ys;
            xs.reserve(matched_count);
            ys.reserve(matched_count);
            for (const auto &displacement : displacements) {
                xs.push_back(displacement.x());
                ys.push_back(displacement.y());
            }
            std::sort(xs.begin(), xs.end());
            std::sort(ys.begin(), ys.end());
            const size_t middle = matched_count / 2;
            const double median_x =
                matched_count % 2 == 0 ? 0.5 * (xs[middle - 1] + xs[middle]) : xs[middle];
            const double median_y =
                matched_count % 2 == 0 ? 0.5 * (ys[middle - 1] + ys[middle]) : ys[middle];
            const double magnitude = std::hypot(median_x, median_y);
            const double tolerance = std::max(0.015, 0.30 * magnitude + 0.01);
            size_t inliers = 0;
            for (const auto &displacement : displacements) {
                if (std::hypot(displacement.x() - median_x, displacement.y() - median_y) <=
                    tolerance) {
                    ++inliers;
                }
            }
            const double coherence =
                static_cast<double>(inliers) / static_cast<double>(matched_count);
            // 相干性平方抑制随机近邻匹配；并要求对应点中位位移与帧间质心位移在切平面内一致，
            // 防止仅由点集进出导致的同向伪位移被计为运动。
            const Eigen::Vector3d median_displacement = basis_u * median_x + basis_v * median_y;
            const Eigen::Vector3d center_shift_plane =
                frame_center_delta - normal_prior.dot(frame_center_delta) * normal_prior;
            const double agreement = (median_displacement - center_shift_plane).norm();
            const double agreement_limit =
                std::max(config.plane_translation_agreement_ratio * magnitude,
                         config.plane_translation_agreement_m);
            if (coherence >= config.plane_min_coherence && agreement <= agreement_limit) {
                result.plane_evaluated = true;
                velocity = (magnitude / dt) * coherence * coherence;
            }
        }
    }
    double angle_rate = 0.0;
    if (current.valid && current.thickness <= config.normal_max_thickness_m &&
        current.count >= config.min_normal_support) {
        Eigen::Vector3d normal_current = current.normal;
        if (normal_current.dot(normal_prior) < 0.0) {
            normal_current = -normal_current;
        }
        const double cosine = std::max(-1.0, std::min(1.0, normal_current.dot(normal_prior)));
        const double angle = std::acos(cosine);
        // 法向角仅作为辅助项：小支撑或大角度跳变多为单帧平面拟合噪声，不计入运动速度。
        if (std::isfinite(angle) && angle <= 0.06) {
            angle_rate = angle / dt;
        }
    }
    const size_t effective_support = matched_count > 0 ? matched_count : current.count;
    const double support_factor =
        std::max(0.25, std::min(config.support_norm_cap,
                                std::sqrt(static_cast<double>(effective_support) /
                                          std::max(1.0, config.support_norm_reference))));
    result.inplane_velocity_mps = velocity;
    result.normal_angle_rate_rad_s = angle_rate;
    const double e_depth = std::abs(offset) / std::max(1e-6, config.depth_scale_m) +
                           std::abs(monotonic) / std::max(1e-6, config.drift_scale_m);
    const double e_plane =
        (velocity / std::max(1e-6, config.plane_velocity_scale_mps) +
         angle_rate / std::max(1e-6, config.normal_angle_rate_scale_rad_s)) *
        support_factor;
    result.e_depth = std::max(0.0, std::min(50.0, e_depth));
    result.e_plane = std::max(0.0, std::min(50.0, e_plane));
    return result;
}

} // 命名空间 embodied_navigation::unified_map::motion_detail
