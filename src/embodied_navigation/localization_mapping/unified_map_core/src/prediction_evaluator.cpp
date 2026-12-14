#include "embodied_navigation/unified_map_core/prediction_evaluator.hpp"
#include "embodied_navigation/unified_map_core/ray_traversal.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace embodied_navigation::unified_map {
namespace {

constexpr double kUnmatchedPenalty = 25.0;
constexpr char kFrameRejected[] = "观测帧被统一表面台账拒收（标定版本或准入不匹配）";

bool surface_state_allowed(LifecycleState state, SurfaceFilterMode mode) noexcept {
    if (mode == SurfaceFilterMode::VerifiedOnly) {
        return state == LifecycleState::Verified;
    }
    return state == LifecycleState::Verified || state == LifecycleState::Active;
}

bool patch_reference_usable(const VisualPatchObservation &ref, const ObservationFrameRecord &frame) {
    const bool causal = (ref.keyframe_id != frame.keyframe_id) || (ref.stamp_ns < frame.stamp_ns);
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
uint8_t surface_slot_or_default(uint64_t surface_id) {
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
uint64_t encode_surface_id_or_zero(const Eigen::Vector3d &point_W, double voxel_size_m,
                                   uint8_t slot) {
    try {
        return encode_surface_id_from_point(point_W, voxel_size_m, slot);
    } catch (const std::out_of_range &) {
        return 0;
    } catch (const std::invalid_argument &) {
        return 0;
    }
}

// 体素键对应的几何中心世界坐标。
Eigen::Vector3d voxel_center_W(const VoxelKey &key, double voxel_size_m) {
    return Eigen::Vector3d((static_cast<double>(key.x) + 0.5) * voxel_size_m,
                           (static_cast<double>(key.y) + 0.5) * voxel_size_m,
                           (static_cast<double>(key.z) + 0.5) * voxel_size_m);
}

// 在线参考系表面支撑质心累加器：保存在线观测点世界坐标之和与计数，供参考位姿重编码定位真实表面。
struct SupportCentroidAccumulator {
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    size_t count = 0;
};

// 把在线表面编号映射到参考世界系：优先使用 T_delta * 在线支撑质心，无支撑时回退旧体素中心映射；
// 两条路径均保留原表面编号槽位（0..7），避免槽位信息在参考位姿重编码时丢失。
uint64_t transform_surface_id_to_reference(
    uint64_t surface_id, const Eigen::Isometry3d &T_delta, double voxel_size_m,
    const std::unordered_map<uint64_t, SupportCentroidAccumulator> *support_centroids) {
    if (surface_id == 0) {
        return 0;
    }
    VoxelKey key{};
    uint8_t slot = 0;
    if (!decode_surface_id(surface_id, key, slot)) {
        return 0;
    }
    Eigen::Vector3d source_W = voxel_center_W(key, voxel_size_m);
    if (support_centroids != nullptr) {
        const auto found = support_centroids->find(surface_id);
        if (found != support_centroids->end() && found->second.count > 0 &&
            found->second.sum.allFinite()) {
            source_W = found->second.sum / static_cast<double>(found->second.count);
        }
    }
    const Eigen::Vector3d reference_W = T_delta * source_W;
    return encode_surface_id_or_zero(reference_W, voxel_size_m, slot);
}

struct VisualProbeCandidate {
    FusedSurfaceEstimate surface;
    VisualPatchObservation ref;
    uint64_t surface_id = 0;
    uint64_t visual_point_id = 0;
};

struct StreamEvaluationSession {
    explicit StreamEvaluationSession(const PredictionEvalConfig &config_in)
        : config(config_in), ledger(config_in.ledger_config) {}

    void validate_frame(const ObservationFrameRecord &frame) {
        // 参考臂重关联会丢弃未命中历史表面的自由射线，须在计分和重关联前检查原始帧。
        if (!ledger.map().current_metadata().matches_calibration(frame.calibration_revision,
                                                                  frame.rays)) {
            throw std::invalid_argument(kFrameRejected);
        }
        // 非零关键帧编号必须严格递增：允许未触发关键帧的 0 值帧，拒绝重复与倒序。
        if (frame.keyframe_id != 0) {
            if (!(frame.keyframe_id > prev_nonzero_keyframe_id)) {
                throw std::invalid_argument("观测流非零关键帧编号必须严格递增（禁止重复或倒序）");
            }
            prev_nonzero_keyframe_id = frame.keyframe_id;
        }
        // 时间戳必须严格递增：重复与倒退均拒绝。
        if (has_prev_stamp && !(frame.stamp_ns > prev_stamp_ns)) {
            throw std::invalid_argument("观测流时间戳必须严格递增（禁止重复或倒序）");
        }
        prev_stamp_ns = frame.stamp_ns;
        has_prev_stamp = true;
        // scan_seq 严格单调递增：仅首帧允许任意无符号值，后续帧必须严格大于前帧，禁止重复前导零与倒退。
        if (has_prev_scan_seq && !(frame.scan_seq > prev_scan_seq)) {
            throw std::invalid_argument("观测流 scan_seq 必须严格递增（禁止重复、倒退或归零）");
        }
        has_prev_scan_seq = true;
        prev_scan_seq = frame.scan_seq;
    }

    // 累计已通过标定检查的静态激光点与视觉块在在线参考系下的表面支撑质心。
    void accumulate_online_support(const ObservationFrameRecord &frame) {
        const auto record_support = [&](uint64_t surface_id, const Eigen::Vector3d &point_W) {
            auto &accumulator = online_support_centroids_W_[surface_id];
            if (accumulator.count == 0) {
                online_support_order_.push_back(surface_id);
            }
            accumulator.sum += point_W;
            ++accumulator.count;
        };
        for (const auto &point : frame.lidar_points) {
            if (!point.is_static || point.surface_id == 0 || !point.point_W.allFinite()) {
                continue;
            }
            record_support(point.surface_id, point.point_W);
        }
        for (const auto &patch : frame.visual_patches) {
            if (patch.surface_id == 0 || !patch.point_W.allFinite()) {
                continue;
            }
            record_support(patch.surface_id, patch.point_W);
        }
    }

    // 启用滑窗上界时裁剪在线支撑质心表：在线模式先按底图存活表面清理，随后在线/参考模式统一按 FIFO 淘汰至容量上限。
    void prune_support_centroids_if_needed(bool use_ref_pose) {
        const size_t max_surfaces = config.ledger_config.map_config.max_surfaces;
        if (max_surfaces == 0) {
            return;
        }
        if (!use_ref_pose) {
            // 在线模式下编号与底图键一致，先淘汰底层地图已驱逐的表面，避免陈旧支撑继续占用容量。
            for (auto it = online_support_order_.begin(); it != online_support_order_.end();) {
                if (ledger.map().get_surface(*it)) {
                    ++it;
                } else {
                    online_support_centroids_W_.erase(*it);
                    it = online_support_order_.erase(it);
                }
            }
        }
        // 参考位姿模式的参考表面键与在线支撑键不同，不能按底图清理，但同样须受 max_surfaces 约束。
        while (online_support_centroids_W_.size() > max_surfaces &&
               !online_support_order_.empty()) {
            const uint64_t oldest = online_support_order_.front();
            online_support_order_.pop_front();
            online_support_centroids_W_.erase(oldest);
        }
    }

    void evaluate_lidar(const ObservationFrameRecord &frame, const Eigen::Isometry3d &T_W_I_eval) {
        const double voxel_size_m = config.ledger_config.map_config.voxel_size_m;
        const size_t stride = std::max<size_t>(1, config.lidar_holdout_stride);
        for (size_t point_index = 0; point_index < frame.lidar_points.size(); ++point_index) {
            if (point_index % stride != 0) {
                continue;
            }
            const auto &observation = frame.lidar_points[point_index];
            if (!observation.is_static) {
                continue;
            }
            ++metrics.lidar_total_probes;
            if (!T_W_I_eval.matrix().allFinite() || !observation.point_I.allFinite()) {
                continue;
            }
            const Eigen::Vector3d point_W_eval = T_W_I_eval * observation.point_I;
            if (!point_W_eval.allFinite()) {
                continue;
            }
            const uint64_t surface_id = encode_surface_id_or_zero(
                point_W_eval, voxel_size_m, surface_slot_or_default(observation.surface_id));
            if (surface_id == 0) {
                continue;
            }
            FusedSurfaceEstimate surface;
            if (!ledger.lookup_surface(surface_id, surface) ||
                !surface_state_allowed(surface.state, config.filter_mode) ||
                !surface.plane_valid || surface.needs_split) {
                continue;
            }
            const double normal_norm = surface.normal_W.norm();
            if (!(normal_norm > 1e-9) || !surface.normal_W.allFinite() ||
                !surface.center_W.allFinite()) {
                continue;
            }
            const Eigen::Vector3d normal_W = surface.normal_W / normal_norm;
            const double residual = normal_W.dot(point_W_eval - surface.center_W);
            if (!std::isfinite(residual) || std::abs(residual) > config.max_point_to_plane_m) {
                continue;
            }
            const double plane_sigma2 =
                std::max(1e-6, normal_W.dot(surface.cov_3x3 * normal_W));
            const double sigma2 = config.lidar_sigma_floor_m * config.lidar_sigma_floor_m + plane_sigma2;
            if (!(sigma2 > 1e-12) || !std::isfinite(sigma2)) {
                continue;
            }
            ++metrics.lidar_matched_probes;
            const double nis = (residual * residual) / sigma2;
            lidar_abs_sum += std::abs(residual);
            lidar_sq_sum += residual * residual;
            lidar_nis_sum += nis;
            lidar_capped_nis_sum += std::min(nis, kUnmatchedPenalty);
        }
    }

    std::vector<VisualProbeCandidate> select_visual_probes(const ObservationFrameRecord &frame,
                                                          const Eigen::Isometry3d &T_C_W_eval) {
        std::vector<VisualProbeCandidate> candidates;
        const SnapshotMetadata meta = ledger.map().current_metadata();
        const auto listed_surfaces = ledger.map().query_tracking_surfaces(meta);
        for (const auto &listed : listed_surfaces) {
            FusedSurfaceEstimate surface;
            if (!ledger.lookup_surface(listed.surface_id, surface)) {
                continue;
            }
            if (!surface_state_allowed(surface.state, config.filter_mode) || !surface.plane_valid ||
                surface.needs_split || !surface.center_W.allFinite() || !surface.normal_W.allFinite() ||
                !(surface.normal_W.norm() > 1e-9)) {
                continue;
            }
            const auto references = ledger.visual_observations_for_surface(listed.surface_id);
            std::unordered_map<uint64_t, const VisualPatchObservation *> latest_by_point;
            for (const auto &reference : references) {
                if (patch_reference_usable(reference, frame)) {
                    latest_by_point[reference.visual_point_id] = &reference;
                }
            }
            for (const auto &[visual_point_id, reference] : latest_by_point) {
                const Eigen::Vector3d point_C = T_C_W_eval * reference->point_W;
                if (!point_C.allFinite() || !(point_C.z() > 0.1)) {
                    continue;
                }
                const double u = frame.fx * point_C.x() / point_C.z() + frame.cx;
                const double v = frame.fy * point_C.y() / point_C.z() + frame.cy;
                const double width = static_cast<double>(frame.heldout_gray_image.width);
                const double height = static_cast<double>(frame.heldout_gray_image.height);
                if (!(u >= 0.0 && u <= width - 1.0 && v >= 0.0 && v <= height - 1.0)) {
                    continue;
                }
                VisualProbeCandidate candidate;
                candidate.surface = surface;
                candidate.ref = *reference;
                candidate.surface_id = listed.surface_id;
                candidate.visual_point_id = visual_point_id;
                candidates.push_back(std::move(candidate));
            }
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const VisualProbeCandidate &left, const VisualProbeCandidate &right) {
                      if (left.surface_id != right.surface_id) {
                          return left.surface_id < right.surface_id;
                      }
                      return left.visual_point_id < right.visual_point_id;
                  });
        if (candidates.size() > config.max_visual_probes_per_frame) {
            candidates.resize(config.max_visual_probes_per_frame);
        }
        return candidates;
    }

    void evaluate_visual(const ObservationFrameRecord &frame, const Eigen::Isometry3d &T_C_W_eval) {
        const bool camera_usable = frame.has_camera && frame.heldout_gray_image.valid() &&
                                  config.max_visual_probes_per_frame > 0 &&
                                  std::isfinite(frame.fx) && std::isfinite(frame.fy) &&
                                  std::isfinite(frame.cx) && std::isfinite(frame.cy) &&
                                  frame.fx > 0.0 && frame.fy > 0.0 &&
                                  std::isfinite(frame.exposure_a) &&
                                  std::isfinite(frame.exposure_b) &&
                                  T_C_W_eval.matrix().allFinite();
        if (!camera_usable) {
            return;
        }
        const double voxel_size_m = config.ledger_config.map_config.voxel_size_m;
        const auto candidates = select_visual_probes(frame, T_C_W_eval);
        for (const auto &candidate : candidates) {
            const VisualPatchObservation &ref = candidate.ref;
            const FusedSurfaceEstimate &surface = candidate.surface;
            ++metrics.visual_total_probes;
            ++metrics.visual_tracks_evaluated;
            const Eigen::Vector3d normal_W = surface.normal_W / surface.normal_W.norm();
            const Eigen::Isometry3d T_W_C_ref = ref.T_C_W.inverse();
            if (!T_W_C_ref.matrix().allFinite()) {
                continue;
            }
            const Eigen::Vector3d origin_W = T_W_C_ref.translation();
            const Eigen::Matrix3d R_W_C_ref = T_W_C_ref.linear();
            // 参考图像块中心射线与表面平面求交，用于跨格重关联诊断统计。
            const Eigen::Vector3d center_ray_C((ref.uv_px.x() - ref.cx) / ref.fx,
                                               (ref.uv_px.y() - ref.cy) / ref.fy, 1.0);
            const Eigen::Vector3d center_ray_W = R_W_C_ref * center_ray_C;
            const double center_denom = normal_W.dot(center_ray_W);
            if (std::abs(center_denom) > 1e-9) {
                const double center_distance =
                    normal_W.dot(surface.center_W - origin_W) / center_denom;
                if (center_distance > 1e-6 && std::isfinite(center_distance)) {
                    const Eigen::Vector3d center_point_W = origin_W + center_distance * center_ray_W;
                    const uint64_t center_surface_id = encode_surface_id_or_zero(
                        center_point_W, voxel_size_m,
                        surface_slot_or_default(candidate.surface_id));
                    if (center_surface_id != 0 && center_surface_id != candidate.surface_id) {
                        ++metrics.visual_tracks_cross_voxel;
                    }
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
                    const Eigen::Vector3d ray_C((u_ref - ref.cx) / ref.fx,
                                                (v_ref - ref.cy) / ref.fy, 1.0);
                    const Eigen::Vector3d ray_W = R_W_C_ref * ray_C;
                    const double denom = normal_W.dot(ray_W);
                    if (!std::isfinite(denom) || std::abs(denom) < 1e-9) {
                        sampling_valid = false;
                        break;
                    }
                    const double distance = normal_W.dot(surface.center_W - origin_W) / denom;
                    if (!(distance > 1e-6) || !std::isfinite(distance)) {
                        sampling_valid = false;
                        break;
                    }
                    const Eigen::Vector3d point_W = origin_W + distance * ray_W;
                    const Eigen::Vector3d point_C = T_C_W_eval * point_W;
                    if (!(point_C.z() > 1e-6) || !point_C.allFinite()) {
                        sampling_valid = false;
                        break;
                    }
                    const double u_target = frame.fx * point_C.x() / point_C.z() + frame.cx;
                    const double v_target = frame.fy * point_C.y() / point_C.z() + frame.cy;
                    double intensity = 0.0;
                    double grad_u = 0.0;
                    double grad_v = 0.0;
                    if (!frame.heldout_gray_image.sample_bilinear(
                            u_target, v_target, intensity, grad_u, grad_v)) {
                        sampling_valid = false;
                        break;
                    }
                    target_patch.push_back(intensity);
                }
            }
            if (!sampling_valid || target_patch.size() != pixel_count) {
                continue;
            }
            const double ratio = frame.exposure_a / std::max(1e-6, ref.exposure_a);
            if (!std::isfinite(ratio)) {
                continue;
            }
            double observed_mean = 0.0;
            double predicted_mean = 0.0;
            for (size_t k = 0; k < pixel_count; ++k) {
                const double predicted =
                    ratio * (static_cast<double>(ref.ref_patch[k]) - ref.exposure_b) +
                    frame.exposure_b;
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
                    ratio * (static_cast<double>(ref.ref_patch[k]) - ref.exposure_b) +
                    frame.exposure_b;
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
            const double sigma2 =
                std::max(1e-6, config.visual_sigma_floor * config.visual_sigma_floor) +
                std::max(0.0, ref.intensity_sigma * ref.intensity_sigma);
            const double nis = (patch_rmse * patch_rmse) / sigma2;
            if (!std::isfinite(zncc) || !std::isfinite(patch_rmse) || !std::isfinite(nis)) {
                continue;
            }
            ++metrics.visual_matched_probes;
            visual_rmse_sum += patch_rmse;
            visual_zncc_sum += zncc;
            visual_nis_sum += nis;
            visual_capped_nis_sum += std::min(nis, kUnmatchedPenalty);
            visual_pixel_sq_sum += residual_sq_sum;
            visual_pixel_count += pixel_count;
        }
    }

    void ingest_frame(const ObservationFrameRecord &frame, bool use_ref_pose,
                      const Eigen::Isometry3d &T_W_I_eval, const Eigen::Isometry3d &T_C_W_eval,
                      const Eigen::Isometry3d &T_delta) {
        const double voxel_size_m = config.ledger_config.map_config.voxel_size_m;
        accumulate_online_support(frame);
        ObservationFrameRecord ingested = frame;
        if (use_ref_pose) {
            ingested.T_W_I = T_W_I_eval;
            ingested.T_C_W = T_C_W_eval;
            for (auto &point : ingested.lidar_points) {
                if (!point.point_I.allFinite() || !T_W_I_eval.matrix().allFinite()) {
                    continue;
                }
                const uint8_t slot = surface_slot_or_default(point.surface_id);
                point.point_W = T_W_I_eval * point.point_I;
                point.surface_id = encode_surface_id_or_zero(point.point_W, voxel_size_m, slot);
            }
            // 自由射线按精确 DDA 逐体素重求交：每个真实被穿空表面生成一条独立负射线，无命中则不生成负证据。
            std::vector<RawRayEvidence> resolved_rays;
            resolved_rays.reserve(ingested.rays.size());
            for (const auto &ray : ingested.rays) {
                if (ray.is_hit) {
                    if (!ray.hit_point_I.allFinite() || !T_W_I_eval.matrix().allFinite()) {
                        resolved_rays.push_back(ray);
                        continue;
                    }
                    RawRayEvidence transformed = ray;
                    transformed.surface_id = encode_surface_id_or_zero(
                        T_W_I_eval * ray.hit_point_I, voxel_size_m,
                        surface_slot_or_default(ray.surface_id));
                    resolved_rays.push_back(std::move(transformed));
                    continue;
                }
                if (!T_W_I_eval.matrix().allFinite() || !ray.origin_I.allFinite() ||
                    !ray.hit_point_I.allFinite()) {
                    continue;
                }
                const auto cleared = find_cleared_surfaces_dda(
                    ledger, T_W_I_eval * ray.origin_I, T_W_I_eval * ray.hit_point_I,
                    config.ledger_config.map_config);
                for (const auto &hit : cleared) {
                    RawRayEvidence generated = ray;
                    generated.surface_id = hit.surface_id;
                    resolved_rays.push_back(std::move(generated));
                }
            }
            ingested.rays = std::move(resolved_rays);
            for (auto &patch : ingested.visual_patches) {
                const uint8_t slot = surface_slot_or_default(patch.surface_id);
                patch.point_W = T_delta * patch.point_W;
                patch.normal_W = T_delta.linear() * patch.normal_W;
                patch.T_C_W = T_C_W_eval;
                patch.surface_id = encode_surface_id_or_zero(patch.point_W, voxel_size_m, slot);
            }
            for (auto &entry : ingested.semantic_updates) {
                entry.first = transform_surface_id_to_reference(
                    entry.first, T_delta, voxel_size_m, &online_support_centroids_W_);
            }
            for (auto &surface_id : ingested.retired_surface_ids) {
                surface_id = transform_surface_id_to_reference(
                    surface_id, T_delta, voxel_size_m, &online_support_centroids_W_);
            }
        }
        if (!ledger.ingest_observation_frame(ingested)) {
            throw std::invalid_argument(kFrameRejected);
        }
        ++metrics.frames_ingested;
        prune_support_centroids_if_needed(use_ref_pose);
    }

    void process_frame(const ObservationFrameRecord &frame, bool use_ref_pose,
                       const Eigen::Isometry3d *reference_pose, const Eigen::Isometry3d *T_C_I) {
        validate_frame(frame);
        const Eigen::Isometry3d T_W_I_eval =
            use_ref_pose ? *reference_pose : frame.T_W_I;
        Eigen::Isometry3d T_C_W_eval = frame.T_C_W;
        if (use_ref_pose) {
            if (T_C_I != nullptr) {
                T_C_W_eval = (*T_C_I) * T_W_I_eval.inverse();
            } else if (frame.has_camera && frame.T_C_W.matrix().allFinite() &&
                       frame.T_W_I.matrix().allFinite()) {
                // 从在线帧反推机体系到相机系外参，使固定参考位姿下的相机探针不再沿用在线的世界漂移。
                const Eigen::Isometry3d inferred_T_C_I = frame.T_C_W * frame.T_W_I;
                T_C_W_eval = inferred_T_C_I * T_W_I_eval.inverse();
            }
        } else if (T_C_I != nullptr) {
            T_C_W_eval = (*T_C_I) * T_W_I_eval.inverse();
        }
        const Eigen::Isometry3d T_delta =
            frame.T_W_I.matrix().allFinite()
                ? Eigen::Isometry3d(T_W_I_eval * frame.T_W_I.inverse())
                : Eigen::Isometry3d::Identity();

        if (frame_index >= config.warmup_frames) {
            ++metrics.frames_evaluated;
            evaluate_lidar(frame, T_W_I_eval);
            evaluate_visual(frame, T_C_W_eval);
        }
        ingest_frame(frame, use_ref_pose, T_W_I_eval, T_C_W_eval, T_delta);
        ++frame_index;
    }

    PredictionEvalMetrics finalize() {
        if (metrics.lidar_total_probes > 0) {
            metrics.lidar_coverage_pct =
                100.0 * static_cast<double>(metrics.lidar_matched_probes) /
                static_cast<double>(metrics.lidar_total_probes);
        }
        if (metrics.lidar_matched_probes > 0) {
            const double count = static_cast<double>(metrics.lidar_matched_probes);
            metrics.lidar_mae_m = lidar_abs_sum / count;
            metrics.lidar_rmse_m = std::sqrt(lidar_sq_sum / count);
            metrics.lidar_nis_mean = lidar_nis_sum / count;
        }
        if (metrics.visual_total_probes > 0) {
            metrics.visual_coverage_pct =
                100.0 * static_cast<double>(metrics.visual_matched_probes) /
                static_cast<double>(metrics.visual_total_probes);
        }
        if (metrics.visual_matched_probes > 0) {
            const double count = static_cast<double>(metrics.visual_matched_probes);
            metrics.visual_photometric_rmse = visual_rmse_sum / count;
            metrics.visual_mean_zncc = visual_zncc_sum / count;
            metrics.visual_nis_mean = visual_nis_sum / count;
        }
        if (visual_pixel_count > 0) {
            metrics.visual_pixel_rmse =
                std::sqrt(visual_pixel_sq_sum / static_cast<double>(visual_pixel_count));
        }
        if (metrics.visual_tracks_evaluated > 0) {
            metrics.visual_reassociation_cross_voxel_pct =
                100.0 * static_cast<double>(metrics.visual_tracks_cross_voxel) /
                static_cast<double>(metrics.visual_tracks_evaluated);
        }
        const size_t total_probes = metrics.lidar_total_probes + metrics.visual_total_probes;
        if (total_probes > 0) {
            const double unmatched =
                static_cast<double>((metrics.lidar_total_probes - metrics.lidar_matched_probes) +
                                    (metrics.visual_total_probes - metrics.visual_matched_probes));
            metrics.e_prediction_joint =
                (lidar_capped_nis_sum + visual_capped_nis_sum + unmatched * kUnmatchedPenalty) /
                static_cast<double>(total_probes);
            metrics.scorable = true;
        } else {
            metrics.e_prediction_joint = 0.0;
            metrics.scorable = false;
        }
        metrics.final_lifecycle = ledger.lifecycle_summary();
        return metrics;
    }

    [[nodiscard]] size_t support_centroid_count() const noexcept {
        return online_support_centroids_W_.size();
    }

    const PredictionEvalConfig &config;
    UnifiedSurfaceLedger ledger;
    PredictionEvalMetrics metrics;
    double lidar_abs_sum = 0.0;
    double lidar_sq_sum = 0.0;
    double lidar_nis_sum = 0.0;
    double lidar_capped_nis_sum = 0.0;
    double visual_rmse_sum = 0.0;
    double visual_zncc_sum = 0.0;
    double visual_nis_sum = 0.0;
    double visual_capped_nis_sum = 0.0;
    double visual_pixel_sq_sum = 0.0;
    size_t visual_pixel_count = 0;
    std::deque<uint64_t> online_support_order_;
    std::unordered_map<uint64_t, SupportCentroidAccumulator> online_support_centroids_W_;
    uint64_t prev_nonzero_keyframe_id = 0;
    bool has_prev_stamp = false;
    int64_t prev_stamp_ns = 0;
    bool has_prev_scan_seq = false;
    uint64_t prev_scan_seq = 0;
    size_t frame_index = 0;
};

} // 命名空间

HeldOutPredictionEvaluator::HeldOutPredictionEvaluator(PredictionEvalConfig config)
    : config_(std::move(config)) {}

size_t HeldOutPredictionEvaluator::debug_support_centroid_count() const noexcept {
    return debug_support_centroid_count_;
}

PredictionEvalMetrics HeldOutPredictionEvaluator::evaluate_stream(
    const std::vector<ObservationFrameRecord> &frames,
    const std::vector<Eigen::Isometry3d> *reference_T_W_I,
    const Eigen::Isometry3d *T_C_I) const {
    if (reference_T_W_I != nullptr && reference_T_W_I->size() != frames.size()) {
        throw std::invalid_argument("参考位姿数量与观测帧数量不一致");
    }
    StreamEvaluationSession session(config_);
    for (size_t i = 0; i < frames.size(); ++i) {
        const bool use_ref_pose = reference_T_W_I != nullptr;
        session.process_frame(frames[i], use_ref_pose,
                              use_ref_pose ? &(*reference_T_W_I)[i] : nullptr, T_C_I);
    }
    const PredictionEvalMetrics metrics = session.finalize();
    debug_support_centroid_count_ = session.support_centroid_count();
    return metrics;
}

PredictionEvalMetrics HeldOutPredictionEvaluator::evaluate_stream_file(
    const std::string &stream_path,
    const std::vector<Eigen::Isometry3d> *reference_T_W_I,
    const Eigen::Isometry3d *T_C_I, bool allow_legacy_v1) const {
    ObservationStreamReader reader(stream_path, allow_legacy_v1 || config_.allow_legacy_v1);
    StreamEvaluationSession session(config_);
    ObservationFrameRecord frame;
    size_t index = 0;
    while (reader.read_next(frame)) {
        const bool use_ref_pose = reference_T_W_I != nullptr;
        if (use_ref_pose && index >= reference_T_W_I->size()) {
            throw std::invalid_argument("参考位姿数量少于观测帧数量");
        }
        session.process_frame(frame, use_ref_pose,
                              use_ref_pose ? &(*reference_T_W_I)[index] : nullptr, T_C_I);
        ++index;
    }
    if (reference_T_W_I != nullptr && index != reference_T_W_I->size()) {
        throw std::invalid_argument("参考位姿数量与观测帧数量不一致");
    }
    const PredictionEvalMetrics metrics = session.finalize();
    debug_support_centroid_count_ = session.support_centroid_count();
    return metrics;
}

PredictionEvalMetrics HeldOutPredictionEvaluator::evaluate_stream_file(
    const std::string &stream_path,
    const ReferencePoseProvider &reference_pose_provider,
    const Eigen::Isometry3d *T_C_I, bool allow_legacy_v1) const {
    ObservationStreamReader reader(stream_path, allow_legacy_v1 || config_.allow_legacy_v1);
    StreamEvaluationSession session(config_);
    ObservationFrameRecord frame;
    while (reader.read_next(frame)) {
        Eigen::Isometry3d reference_pose = Eigen::Isometry3d::Identity();
        const bool use_ref_pose =
            static_cast<bool>(reference_pose_provider) && reference_pose_provider(frame, reference_pose);
        session.process_frame(frame, use_ref_pose, use_ref_pose ? &reference_pose : nullptr, T_C_I);
    }
    const PredictionEvalMetrics metrics = session.finalize();
    debug_support_centroid_count_ = session.support_centroid_count();
    return metrics;
}

} // 命名空间 embodied_navigation::unified_map
