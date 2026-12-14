#pragma once

// 视觉块重投影与光度评估：供统一表面预测评测与距离自适应评测共用。

#include "embodied_navigation/unified_map_core/surface_observation.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace embodied_navigation::unified_map {

// 单个参考视觉块在目标帧上的重投影采样结果。
struct VisualPatchReprojection {
    bool valid = false;
    double patch_rmse = 0.0;      // 曝光校正后的块内光度残差均方根
    double zncc = 0.0;            // 预测块与实测块的零均值归一化互相关
    double residual_sq_sum = 0.0; // 全像素残差平方和，用于汇总像素级 RMSE
    size_t pixel_count = 0;
    bool center_intersected = false;
    Eigen::Vector3d center_point_W = Eigen::Vector3d::Zero(); // 块中心射线与表面平面的交点
};

// 参考视觉块是否可用于因果重投影：必须来自更早帧、尺寸合法且全部数值有限。
[[nodiscard]] inline bool patch_reference_is_usable(const VisualPatchObservation &ref,
                                                    const ObservationFrameRecord &frame) {
    const bool causal = ref.stamp_ns < frame.stamp_ns;
    if (!causal || ref.patch_side == 0 || ref.patch_side > 64 ||
        ref.ref_patch.size() != static_cast<size_t>(ref.patch_side) * ref.patch_side) {
        return false;
    }
    if (!ref.point_W.allFinite() || !ref.normal_W.allFinite() || !ref.T_C_W.matrix().allFinite() ||
        !ref.uv_px.allFinite() || !std::isfinite(ref.fx) || !std::isfinite(ref.fy) ||
        !std::isfinite(ref.cx) || !std::isfinite(ref.cy) || !(ref.fx > 0.0) || !(ref.fy > 0.0) ||
        !std::isfinite(ref.intensity_sigma) || !std::isfinite(ref.exposure_a) ||
        !std::isfinite(ref.exposure_b)) {
        return false;
    }
    for (float value : ref.ref_patch) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return true;
}

// 把参考块逐像素射线与给定平面求交后投到目标帧灰度图，返回曝光校正后的块 RMSE 与 ZNCC。
[[nodiscard]] inline VisualPatchReprojection reproject_visual_patch(
    const VisualPatchObservation &ref, const Eigen::Vector3d &surface_center_W,
    const Eigen::Vector3d &surface_normal_W, const ObservationFrameRecord &target,
    const Eigen::Isometry3d &T_C_W_target) noexcept {
    VisualPatchReprojection result;
    const double normal_norm = surface_normal_W.norm();
    if (!(normal_norm > 1e-9) || !surface_normal_W.allFinite() || !surface_center_W.allFinite() ||
        !T_C_W_target.matrix().allFinite()) {
        return result;
    }
    const Eigen::Vector3d normal_W = surface_normal_W / normal_norm;
    const Eigen::Isometry3d T_W_C_ref = ref.T_C_W.inverse();
    if (!T_W_C_ref.matrix().allFinite()) {
        return result;
    }
    const Eigen::Vector3d origin_W = T_W_C_ref.translation();
    const Eigen::Matrix3d R_W_C_ref = T_W_C_ref.linear();
    // 参考图像块中心射线与表面平面求交，输出交点供跨格重关联诊断使用。
    const Eigen::Vector3d center_ray_C((ref.uv_px.x() - ref.cx) / ref.fx,
                                       (ref.uv_px.y() - ref.cy) / ref.fy, 1.0);
    const Eigen::Vector3d center_ray_W = R_W_C_ref * center_ray_C;
    const double center_denom = normal_W.dot(center_ray_W);
    if (std::abs(center_denom) > 1e-9) {
        const double center_distance = normal_W.dot(surface_center_W - origin_W) / center_denom;
        if (center_distance > 1e-6 && std::isfinite(center_distance)) {
            result.center_point_W = origin_W + center_distance * center_ray_W;
            result.center_intersected = result.center_point_W.allFinite();
        }
    }
    const int side = ref.patch_side;
    const size_t pixel_count = static_cast<size_t>(side) * side;
    std::vector<double> target_patch;
    target_patch.reserve(pixel_count);
    bool sampling_valid = true;
    for (int py = 0; py < side && sampling_valid; ++py) {
        for (int px = 0; px < side; ++px) {
            const double offset_x = px - 0.5 * static_cast<double>(side - 1);
            const double offset_y = py - 0.5 * static_cast<double>(side - 1);
            const double u_ref = ref.uv_px.x() + offset_x;
            const double v_ref = ref.uv_px.y() + offset_y;
            const Eigen::Vector3d ray_C((u_ref - ref.cx) / ref.fx, (v_ref - ref.cy) / ref.fy, 1.0);
            const Eigen::Vector3d ray_W = R_W_C_ref * ray_C;
            const double denom = normal_W.dot(ray_W);
            if (!std::isfinite(denom) || std::abs(denom) < 1e-9) {
                sampling_valid = false;
                break;
            }
            const double distance = normal_W.dot(surface_center_W - origin_W) / denom;
            if (!(distance > 1e-6) || !std::isfinite(distance)) {
                sampling_valid = false;
                break;
            }
            const Eigen::Vector3d point_W = origin_W + distance * ray_W;
            const Eigen::Vector3d point_C = T_C_W_target * point_W;
            if (!(point_C.z() > 1e-6) || !point_C.allFinite()) {
                sampling_valid = false;
                break;
            }
            const double u_target = target.fx * point_C.x() / point_C.z() + target.cx;
            const double v_target = target.fy * point_C.y() / point_C.z() + target.cy;
            double intensity = 0.0;
            double grad_u = 0.0;
            double grad_v = 0.0;
            if (!target.heldout_gray_image.sample_bilinear(u_target, v_target, intensity, grad_u,
                                                           grad_v)) {
                sampling_valid = false;
                break;
            }
            target_patch.push_back(intensity);
        }
    }
    if (!sampling_valid || target_patch.size() != pixel_count) {
        return result;
    }
    const double ratio = target.exposure_a / std::max(1e-6, ref.exposure_a);
    if (!std::isfinite(ratio)) {
        return result;
    }
    double observed_mean = 0.0;
    double predicted_mean = 0.0;
    for (size_t k = 0; k < pixel_count; ++k) {
        const double predicted =
            ratio * (static_cast<double>(ref.ref_patch[k]) - ref.exposure_b) + target.exposure_b;
        observed_mean += target_patch[k];
        predicted_mean += predicted;
    }
    observed_mean /= static_cast<double>(pixel_count);
    predicted_mean /= static_cast<double>(pixel_count);
    double residual_sq_sum = 0.0;
    double observed_var = 0.0;
    double predicted_var = 0.0;
    double covariance = 0.0;
    for (size_t k = 0; k < pixel_count; ++k) {
        const double predicted =
            ratio * (static_cast<double>(ref.ref_patch[k]) - ref.exposure_b) + target.exposure_b;
        const double residual = target_patch[k] - predicted;
        const double observed_centered = target_patch[k] - observed_mean;
        const double predicted_centered = predicted - predicted_mean;
        residual_sq_sum += residual * residual;
        observed_var += observed_centered * observed_centered;
        predicted_var += predicted_centered * predicted_centered;
        covariance += observed_centered * predicted_centered;
    }
    const double patch_rmse = std::sqrt(residual_sq_sum / static_cast<double>(pixel_count));
    double zncc = 0.0;
    if (observed_var > 1e-9 && predicted_var > 1e-9) {
        zncc = covariance / std::sqrt(observed_var * predicted_var);
        zncc = std::max(-1.0, std::min(1.0, zncc));
    }
    if (!std::isfinite(zncc) || !std::isfinite(patch_rmse)) {
        return result;
    }
    result.valid = true;
    result.patch_rmse = patch_rmse;
    result.zncc = zncc;
    result.residual_sq_sum = residual_sq_sum;
    result.pixel_count = pixel_count;
    return result;
}

} // 命名空间 embodied_navigation::unified_map
