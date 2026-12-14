#pragma once

#include "embodied_navigation/unified_map_core/prediction_evaluator.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace embodied_navigation::unified_map::prediction_geometry {

using Vec3 = Eigen::Vector3d;

// 正命中射线记录固定发射中心。穿空射线可能来自过去的扫描，不能拿来反推当前外参。
inline std::optional<Vec3> lidar_origin_I(const ObservationFrameRecord &frame) {
    for (const auto &ray : frame.rays) {
        if (ray.is_hit && ray.extrinsic_valid && ray.origin_I.allFinite()) return ray.origin_I;
    }
    return std::nullopt;
}

inline bool surface_state_allowed(LifecycleState state, SurfaceFilterMode mode) noexcept {
    if (mode == SurfaceFilterMode::VerifiedOnly) {
        return state == LifecycleState::Verified;
    }
    return state == LifecycleState::Verified || state == LifecycleState::Active;
}

inline bool patch_reference_usable(const VisualPatchObservation &ref, const ObservationFrameRecord &frame) {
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

// 从原表面编号解码槽位（0..7）；编号为 0 或非法时回退槽位 0。
inline uint8_t surface_slot_or_default(uint64_t surface_id) {
    if (surface_id == 0) {
        return 0;
    }
    VoxelKey key{};
    uint8_t slot = 0;
    if (!decode_surface_id(surface_id, key, slot)) {
        return 0;
    }
    return slot;
}

// 按指定槽位把世界系点重编码为表面编号；坐标越界或输入非法时返回 0。
inline uint64_t encode_surface_id_or_zero(const Eigen::Vector3d &point_W, double voxel_size_m,
                                          uint8_t slot) {
    try {
        return encode_surface_id_from_point(point_W, voxel_size_m, slot);
    } catch (const std::out_of_range &) {
        return 0;
    } catch (const std::invalid_argument &) {
        return 0;
    }
}

// 允许表面缓存条目：在查询侧 Active 方差放大基础上附带单位法向、切向包络与传播方差系数。
struct AllowedSurface {
    FusedSurfaceEstimate estimate;
    Vec3 normal = Vec3::UnitZ();
    double support_radius_m = 0.0;
    double normal_variance = 0.0;
};

// 从入账前缀取允许平面，显式退役状态优先于底图生命周期。
inline std::vector<AllowedSurface> allowed_surfaces(const UnifiedSurfaceLedger &ledger,
                                                    SurfaceFilterMode filter_mode,
                                                    double support_sigma = 0.0) {
    std::vector<AllowedSurface> surfaces;
    const auto metadata = ledger.map().current_metadata();
    const auto tracked = ledger.map().query_tracking_surfaces(metadata);
    surfaces.reserve(tracked.size());
    for (const auto &tracked_surface : tracked) {
        FusedSurfaceEstimate surface;
        if (!ledger.lookup_surface(tracked_surface.surface_id, surface)) continue;
        if (!surface_state_allowed(surface.state, filter_mode)) continue;
        if (!surface.plane_valid || surface.needs_split || !surface.center_W.allFinite() ||
            !surface.normal_W.allFinite()) {
            continue;
        }
        const double normal_norm = surface.normal_W.norm();
        if (!(normal_norm > 1e-9)) continue;
        surface.normal_W /= normal_norm;
        // 平面的锚格由编号确定，融合质心可能随位姿修订移动。
        VoxelKey anchor;
        uint8_t slot = 0;
        if (decode_surface_id(surface.surface_id, anchor, slot)) surface.voxel_key = anchor;
        // 支撑包络由未放大的原始切向协方差给出；传播不确定度另用查询侧 Active 保守放大协方差。
        const double raw_normal_variance =
            std::max(0.0, surface.normal_W.dot(surface.cov_3x3 * surface.normal_W));
        const double raw_tangential_trace =
            std::max(0.0, surface.cov_3x3.trace() - raw_normal_variance);
        // 传播协方差采用跟踪查询结果：Active 面保留保守方差放大，供 σ_r² 与 NIS 使用。
        AllowedSurface allowed;
        allowed.estimate = surface;
        allowed.normal = surface.normal_W;
        allowed.normal_variance = std::max(0.0, allowed.normal.dot(tracked_surface.cov_3x3 * allowed.normal));
        allowed.support_radius_m =
            support_sigma * std::sqrt(0.5 * raw_tangential_trace);
        surfaces.push_back(allowed);
    }
    return surfaces;
}

// 当前帧是否具备可用视觉观测与目标相机位姿。
inline bool camera_usable_for_frame(const ObservationFrameRecord &frame, size_t max_probes,
                                    const Eigen::Isometry3d &T_C_W_eval) {
    return frame.has_camera && frame.heldout_gray_image.valid() &&
           max_probes > 0 && std::isfinite(frame.fx) &&
           std::isfinite(frame.fy) && std::isfinite(frame.cx) && std::isfinite(frame.cy) &&
           frame.fx > 0.0 && frame.fy > 0.0 && std::isfinite(frame.exposure_a) &&
           std::isfinite(frame.exposure_b) && T_C_W_eval.matrix().allFinite();
}

// 历史锚点和实际平面交点均须在目标相机前方且在视场内。
inline bool projects_into_frame(const ObservationFrameRecord &frame, const Vec3 &point_C) {
    if (!point_C.allFinite() || !(point_C.z() > 0.1)) return false;
    const double u = frame.fx * point_C.x() / point_C.z() + frame.cx;
    const double v = frame.fy * point_C.y() / point_C.z() + frame.cy;
    return u >= 0.0 && u <= frame.heldout_gray_image.width - 1.0 &&
           v >= 0.0 && v <= frame.heldout_gray_image.height - 1.0;
}

// 视觉探针候选：参考块证据与其绑定的允许表面索引。
struct VisualCandidate {
    size_t surface_index = 0;
    VisualPatchObservation reference;
};

// 按投影筛选历史视觉探针，并按表面编号与视觉点编号确定性截断。
inline std::vector<VisualCandidate> select_visual_candidates(
    const UnifiedSurfaceLedger &ledger, const ObservationFrameRecord &frame,
    const Eigen::Isometry3d &T_C_W_eval, const std::vector<AllowedSurface> &surfaces,
    size_t max_probes) {
    std::vector<VisualCandidate> candidates;
    for (size_t index = 0; index < surfaces.size(); ++index) {
        const auto &surface = surfaces[index];
        const auto references = ledger.visual_observations_for_surface(surface.estimate.surface_id);
        if (references.empty()) continue;
        std::unordered_map<uint64_t, const VisualPatchObservation *> latest_by_point;
        for (const auto &reference : references) {
            if (patch_reference_usable(reference, frame)) {
                latest_by_point[reference.visual_point_id] = &reference;
            }
        }
        for (const auto &entry : latest_by_point) {
            const VisualPatchObservation *reference = entry.second;
            if (!projects_into_frame(frame, T_C_W_eval * reference->point_W)) continue;
            candidates.push_back(VisualCandidate{index, *reference});
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const VisualCandidate &left, const VisualCandidate &right) {
                  if (left.reference.surface_id != right.reference.surface_id) {
                      return left.reference.surface_id < right.reference.surface_id;
                  }
                  return left.reference.visual_point_id < right.reference.visual_point_id;
              });
    if (candidates.size() > max_probes) {
        candidates.resize(max_probes);
    }
    return candidates;
}

// 参考块中心和各像素共用平面反投影，射线的第三分量为一，参数是参考相机光轴深度。
inline bool reference_pixel_on_plane(const VisualPatchObservation &reference,
                                     const AllowedSurface &surface, const Eigen::Isometry3d &T_W_C,
                                     double u, double v, Vec3 &out_point_W) {
    const Vec3 ray_C((u - reference.cx) / reference.fx, (v - reference.cy) / reference.fy, 1.0);
    const Vec3 ray_W = T_W_C.linear() * ray_C;
    const double denominator = surface.normal.dot(ray_W);
    if (std::abs(denominator) < 1e-9) return false;
    const double t = surface.normal.dot(surface.estimate.center_W - T_W_C.translation()) / denominator;
    if (!(t > 1e-6) || !std::isfinite(t)) return false;
    out_point_W = T_W_C.translation() + t * ray_W;
    return out_point_W.allFinite();
}

inline bool reference_surface_intersection(const VisualPatchObservation &reference,
                                           const AllowedSurface &surface, Vec3 &out_point_W) {
    return reference_pixel_on_plane(reference, surface, reference.T_C_W.inverse(),
                                    reference.uv_px.x(), reference.uv_px.y(), out_point_W);
}

// 视觉跨视角重投影采样结果。
struct PatchSampleResult {
    bool valid = false;
    double photometric_rmse = 0.0;
    double pixel_residual_sq_sum = 0.0;
    double zncc = 0.0;
    double nis = 0.0;
    size_t pixel_count = 0;
};

// 平面单应与曝光补偿跨视角重投影：逐参考像素沿射线打到参考表面，再投影到目标帧双线性采样。
inline PatchSampleResult sample_visual_patch(const ObservationFrameRecord &frame,
                                             const AllowedSurface &surface,
                                             const VisualPatchObservation &reference,
                                             const Eigen::Isometry3d &T_C_W_eval,
                                             double visual_sigma_floor) {
    PatchSampleResult result;
    const Eigen::Isometry3d T_W_C_ref = reference.T_C_W.inverse();
    if (!T_W_C_ref.matrix().allFinite()) return result;
    const int side = reference.patch_side;
    const size_t pixel_count = static_cast<size_t>(side) * side;
    std::vector<double> target_patch;
    target_patch.reserve(pixel_count);
    const double half = 0.5 * static_cast<double>(side - 1);
    for (int py = 0; py < side; ++py) {
        for (int px = 0; px < side; ++px) {
            const double u_ref = reference.uv_px.x() + (px - half);
            const double v_ref = reference.uv_px.y() + (py - half);
            Vec3 point_W;
            if (!reference_pixel_on_plane(reference, surface, T_W_C_ref, u_ref, v_ref, point_W)) {
                return result;
            }
            const Vec3 point_C = T_C_W_eval * point_W;
            if (!(point_C.z() > 1e-6) || !point_C.allFinite()) return result;
            const double u_target = frame.fx * point_C.x() / point_C.z() + frame.cx;
            const double v_target = frame.fy * point_C.y() / point_C.z() + frame.cy;
            double intensity = 0.0, grad_u = 0.0, grad_v = 0.0;
            if (!frame.heldout_gray_image.sample_bilinear(u_target, v_target, intensity, grad_u,
                                                          grad_v)) {
                return result;
            }
            target_patch.push_back(intensity);
        }
    }
    const double ratio = frame.exposure_a / std::max(1e-6, reference.exposure_a);
    if (!std::isfinite(ratio)) return result;
    double observed_mean = 0.0, predicted_mean = 0.0;
    for (size_t k = 0; k < pixel_count; ++k) {
        predicted_mean += ratio * (static_cast<double>(reference.ref_patch[k]) - reference.exposure_b) +
                          frame.exposure_b;
        observed_mean += target_patch[k];
    }
    observed_mean /= static_cast<double>(pixel_count);
    predicted_mean /= static_cast<double>(pixel_count);
    double residual_sq_sum = 0.0, observed_var = 0.0, predicted_var = 0.0, covariance = 0.0;
    for (size_t k = 0; k < pixel_count; ++k) {
        const double predicted = ratio * (static_cast<double>(reference.ref_patch[k]) -
                                          reference.exposure_b) +
                                 frame.exposure_b;
        const double residual = target_patch[k] - predicted;
        const double observed_centered = target_patch[k] - observed_mean;
        const double predicted_centered = predicted - predicted_mean;
        residual_sq_sum += residual * residual;
        observed_var += observed_centered * observed_centered;
        predicted_var += predicted_centered * predicted_centered;
        covariance += observed_centered * predicted_centered;
    }
    double zncc = 0.0;
    if (observed_var > 1e-9 && predicted_var > 1e-9) {
        zncc = std::max(-1.0, std::min(1.0, covariance / std::sqrt(observed_var * predicted_var)));
    }
    const double patch_rmse = std::sqrt(residual_sq_sum / static_cast<double>(pixel_count));
    const double sigma2 =
        std::max(1e-6, visual_sigma_floor * visual_sigma_floor) +
        std::max(0.0, reference.intensity_sigma * reference.intensity_sigma);
    const double nis = (patch_rmse * patch_rmse) / sigma2;
    if (!std::isfinite(zncc) || !std::isfinite(patch_rmse) || !std::isfinite(nis)) return result;
    result.valid = true;
    result.photometric_rmse = patch_rmse;
    result.pixel_residual_sq_sum = residual_sq_sum;
    result.zncc = zncc;
    result.nis = nis;
    result.pixel_count = pixel_count;
    return result;
}

} // 命名空间 embodied_navigation::unified_map::prediction_geometry
