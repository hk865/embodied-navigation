#include "embodied_navigation/unified_map_core/multimodal_surface_motion.hpp"

#include "embodied_navigation/unified_map_core/ray_traversal.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"
#include "multimodal_motion_internal.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace embodied_navigation::unified_map {

namespace {

using motion_detail::CameraView;
using motion_detail::ClusterGeometry;
using motion_detail::collect_ray_evidence;
using motion_detail::evaluate_visual_evidence;
using motion_detail::RayEvidence;
using motion_detail::recompute_surface_geometry;
using motion_detail::SampledPatch;
using motion_detail::SurfaceState;
using motion_detail::SurfaceVisualEvidence;
using motion_detail::summarize_cluster;
using motion_detail::TransformedPoint;
using motion_detail::TransformedRay;
using motion_detail::update_prior_surface_state;
using motion_detail::VisualProbeEval;

constexpr double kUnmatchedPenalty = 25.0;
constexpr size_t kMaxFreeVoxels = 500000;

// 按槽位重新编码评估位姿下的世界点；不可编码或非有限点时返回 0。
uint64_t encode_surface_or_zero(const Eigen::Vector3d &point_W, double voxel_size_m,
                                uint8_t slot) {
    if (!point_W.allFinite()) {
        return 0;
    }
    try {
        return encode_surface_id_from_point(point_W, voxel_size_m, slot);
    } catch (const std::out_of_range &) {
        return 0;
    }
}

uint8_t surface_slot_or_default(uint64_t surface_id) noexcept {
    VoxelKey voxel{};
    uint8_t slot = 0;
    if (decode_surface_id(surface_id, voxel, slot)) {
        return slot;
    }
    return 0;
}

} // 命名空间

const char *surface_motion_arm_name(SurfaceMotionArm arm) noexcept {
    switch (arm) {
    case SurfaceMotionArm::LidarVoxelVisibilityOnly:
        return "lidar_voxel_visibility_only";
    case SurfaceMotionArm::LidarSubvoxelGeometryAndVisibility:
        return "lidar_subvoxel_geometry_and_visibility";
    case SurfaceMotionArm::FullMultimodalSurfaceMotion:
        return "full_multimodal_surface_motion";
    }
    return "unknown";
}

const char *surface_motion_state_name(SurfaceMotionState state) noexcept {
    switch (state) {
    case SurfaceMotionState::StaticBackground:
        return "static_background";
    case SurfaceMotionState::NewlyAppearedForeground:
        return "newly_appeared_foreground";
    case SurfaceMotionState::MovingForeground:
        return "moving_foreground";
    case SurfaceMotionState::TemporaryOcclusion:
        return "temporary_occlusion";
    case SurfaceMotionState::DisappearedStructure:
        return "disappeared_structure";
    case SurfaceMotionState::RelocatedStoppedObject:
        return "relocated_stopped_object";
    }
    return "unknown";
}

std::array<double, 5> MotionInconsistencyVector::as_array() const noexcept {
    return {depth, plane, flow, texture, visibility};
}

double MotionInconsistencyVector::max_component() const noexcept {
    return std::max({depth, plane, flow, texture, visibility});
}

SurfaceMotionConfig make_surface_motion_config(SurfaceMotionArm arm) {
    SurfaceMotionConfig config;
    config.arm = arm;
    return config;
}

struct SurfaceMotionTracker::Impl {
    explicit Impl(SurfaceMotionConfig config_in) : config(std::move(config_in)) {}

    SurfaceMotionConfig config;
    std::unordered_map<uint64_t, SurfaceState> states;
    std::unordered_map<VoxelKey, std::vector<uint64_t>, VoxelKeyHash> voxel_index;
    std::unordered_map<VoxelKey, motion_detail::FreeVoxelEvidence, VoxelKeyHash> free_voxels;
    int64_t prev_stamp_ns = 0;
    bool has_prev_stamp = false;

    void reset() {
        states.clear();
        voxel_index.clear();
        free_voxels.clear();
        prev_stamp_ns = 0;
        has_prev_stamp = false;
    }

    SurfaceMotionFrameResult process(const ObservationFrameRecord &frame,
                                     const Eigen::Isometry3d *reference_T_W_I) {
        SurfaceMotionFrameResult result;
        result.stamp_ns = frame.stamp_ns;
        const double voxel = config.voxel_size_m;
        const Eigen::Isometry3d T_W_I_eval = reference_T_W_I ? *reference_T_W_I : frame.T_W_I;
        if (!T_W_I_eval.matrix().allFinite() || !frame.T_W_I.matrix().allFinite()) {
            throw std::invalid_argument("表面运动估计输入位姿非有限");
        }
        // 回放定位到旧时刻必须开启新序列，避免继续消费未来的几何和参考块。
        if (has_prev_stamp && frame.stamp_ns <= prev_stamp_ns) {
            reset();
        }
        Eigen::Isometry3d T_C_W_eval = frame.T_C_W;
        Eigen::Isometry3d T_delta = Eigen::Isometry3d::Identity();
        if (reference_T_W_I) {
            T_delta = T_W_I_eval * frame.T_W_I.inverse();
            // 同时变换相机、局部点和参考块，保持相机到机体的安装关系。
            T_C_W_eval = frame.T_C_W * T_delta.inverse();
        }

        // 先把当前帧全部观测变换到评估位姿，之后只用 M_{t-1} 与这些原始观测。
        std::vector<TransformedPoint> points;
        points.reserve(frame.lidar_points.size());
        std::unordered_map<uint64_t, std::vector<Eigen::Vector3d>> points_by_surface;
        std::unordered_map<uint64_t, RayEvidence> ray_evidence;
        for (const auto &observation : frame.lidar_points) {
            if (!observation.point_I.allFinite()) {
                continue;
            }
            TransformedPoint point;
            point.point_W = T_W_I_eval * observation.point_I;
            const uint8_t slot = surface_slot_or_default(observation.surface_id);
            point.surface_id = encode_surface_or_zero(point.point_W, voxel, slot);
            point.is_static = observation.is_static;
            // 近景可能和后墙落在同一格。保留该点用于深度栅格，但禁止拿它更新或匹配墙面。
            const auto prior = states.find(point.surface_id);
            if (prior != states.end() && prior->second.plane_valid &&
                prior->second.state != SurfaceMotionState::DisappearedStructure) {
                const SurfaceState &st = prior->second;
                const Eigen::Vector3d delta = point.point_W - T_W_I_eval.translation();
                const double range = delta.norm();
                const Eigen::Vector3d direction = delta.normalized();
                double enter = 0.0;
                double exit = 0.0;
                if (intersect_ray_voxel_aabb(T_W_I_eval.translation(), direction, st.voxel_key,
                                             voxel, enter, exit)) {
                    const auto hit = motion_detail::range_to_supported_plane(
                        config, st, T_W_I_eval.translation(), direction, enter, exit);
                    if (hit && *hit > range + config.occlusion_margin_m) {
                        point.foreground_occluder = true;
                        ++ray_evidence[point.surface_id].occluded;
                    }
                }
            }
            if (point.surface_id != 0 && !point.foreground_occluder) {
                points_by_surface[point.surface_id].push_back(point.point_W);
            }
            points.push_back(point);
        }
        std::vector<TransformedRay> rays;
        rays.reserve(frame.rays.size());
        for (const auto &ray : frame.rays) {
            if (ray.stamp_ns > frame.stamp_ns || !ray.pose_valid || !ray.extrinsic_valid ||
                !ray.in_fov || !ray.origin_I.allFinite() || !ray.hit_point_I.allFinite()) {
                continue;
            }
            TransformedRay transformed;
            transformed.origin_W = T_W_I_eval * ray.origin_I;
            transformed.hit_W = T_W_I_eval * ray.hit_point_I;
            transformed.is_hit = ray.is_hit;
            transformed.in_fov = ray.in_fov;
            rays.push_back(transformed);
        }
        std::vector<SampledPatch> current_patches;
        current_patches.reserve(frame.visual_patches.size());
        for (const auto &patch : frame.visual_patches) {
            if (patch.stamp_ns > frame.stamp_ns || patch.surface_id == 0 ||
                !patch.point_W.allFinite() || !patch.uv_px.allFinite() ||
                !patch.T_C_W.matrix().allFinite()) {
                continue;
            }
            SampledPatch transformed = patch;
            transformed.point_W = T_delta * patch.point_W;
            transformed.normal_W = T_delta.linear() * patch.normal_W;
            transformed.T_C_W = patch.T_C_W * T_delta.inverse();
            const uint8_t slot = surface_slot_or_default(patch.surface_id);
            transformed.surface_id = encode_surface_or_zero(transformed.point_W, voxel, slot);
            if (transformed.surface_id == 0) {
                continue;
            }
            transformed.stamp_ns = patch.stamp_ns != 0 ? patch.stamp_ns : frame.stamp_ns;
            current_patches.push_back(std::move(transformed));
        }

        CameraView camera;
        camera.valid = frame.has_camera && frame.heldout_gray_image.valid() && frame.fx > 0.0 &&
                       frame.fy > 0.0 && std::isfinite(frame.fx) && std::isfinite(frame.fy) &&
                       std::isfinite(frame.cx) && std::isfinite(frame.cy) &&
                       T_C_W_eval.matrix().allFinite();
        if (camera.valid) {
            camera.T_C_W = T_C_W_eval;
            camera.fx = frame.fx;
            camera.fy = frame.fy;
            camera.cx = frame.cx;
            camera.cy = frame.cy;
            camera.exposure_a = frame.exposure_a;
            camera.exposure_b = frame.exposure_b;
            camera.gray = &frame.heldout_gray_image;
            camera.cell_px = config.camera_depth_cell_px;
            camera.build_depth_grid(points, rays);
        }

        std::vector<uint64_t> prior_ids;
        prior_ids.reserve(states.size());
        for (const auto &entry : states) {
            prior_ids.push_back(entry.first);
        }
        std::sort(prior_ids.begin(), prior_ids.end());
        const std::unordered_set<uint64_t> prior_set(prior_ids.begin(), prior_ids.end());
        std::unordered_set<uint64_t> prior_trusted_ids;
        for (uint64_t surface_id : prior_ids) {
            const SurfaceState &st = states.at(surface_id);
            if (st.admit && motion_detail::is_trusted_static_state(
                                st.state, st.q, config.q_matching_threshold)) {
                prior_trusted_ids.insert(surface_id);
            }
        }
        result.prior_surfaces = prior_ids.size();
        result.prior_trusted_static_surfaces = prior_trusted_ids.size();

        std::unordered_map<uint64_t, ClusterGeometry> cluster_geometries;
        for (const auto &entry : points_by_surface) {
            cluster_geometries.emplace(entry.first, summarize_cluster(entry.second));
        }

        std::vector<VoxelKey> frame_free_voxels;
        collect_ray_evidence(config, rays, states, voxel_index, ray_evidence, frame_free_voxels);

        std::unordered_map<uint64_t, SurfaceVisualEvidence> visual_evidence;
        std::vector<VisualProbeEval> visual_probes;
        evaluate_visual_evidence(config, states, prior_ids, prior_set, camera, result,
                                 visual_evidence, visual_probes);

        std::unordered_set<uint64_t> observed_ids;
        for (uint64_t surface_id : prior_ids) {
            SurfaceState &st = states.at(surface_id);
            const auto points_it = points_by_surface.find(surface_id);
            const auto cluster_it = cluster_geometries.find(surface_id);
            const auto ray_it = ray_evidence.find(surface_id);
            const auto visual_it = visual_evidence.find(surface_id);
            if ((points_it != points_by_surface.end() && !points_it->second.empty()) ||
                (ray_it != ray_evidence.end() && ray_it->second.consistent > 0)) {
                observed_ids.insert(surface_id);
            }
            update_prior_surface_state(
                config, st, frame.stamp_ns,
                points_it != points_by_surface.end() ? &points_it->second : nullptr,
                cluster_it != cluster_geometries.end() ? &cluster_it->second : nullptr,
                ray_it != ray_evidence.end() ? &ray_it->second : nullptr,
                visual_it != visual_evidence.end() ? &visual_it->second : nullptr);
        }

        // 所有先验面的特征和后验均已就绪。统一在这里判定资格，遮挡不能绕过重定位策略。
        for (uint64_t id : prior_ids) {
            SurfaceState &st = states.at(id);
            st.admit = motion_detail::is_trusted_static_state(st.state, st.q,
                                                              config.q_matching_threshold) &&
                       (!st.relocated_object || config.admit_relocated_stopped) &&
                       !st.restart_geometry;
        }

        // 因果留出静态预测评测与匹配前拒绝计数（几何仍为 M_{t-1}，门控为当前后验）。
        const bool static_point_labels = config.lidar_points_have_static_labels;
        for (const auto &point : points) {
            const bool is_prior = prior_set.count(point.surface_id) != 0;
            const auto state_it = is_prior ? states.find(point.surface_id) : states.end();
            if (is_prior && (!state_it->second.admit || point.foreground_occluder)) {
                ++result.prematch_rejected_lidar_points;
                if (static_point_labels && !point.is_static) {
                    ++result.prematch_rejected_dynamic_flagged_points;
                }
            }
            if (!config.evaluate_heldout) {
                continue;
            }
            const bool flagged_dynamic = static_point_labels && !point.is_static;
            if (!flagged_dynamic) {
                ++result.lidar_total_probes;
                result.lidar_labeled_probes += static_point_labels;
            }
            if (!is_prior || point.foreground_occluder || !state_it->second.admit ||
                !state_it->second.plane_valid) {
                continue;
            }
            const SurfaceState &st = state_it->second;
            const double normal_norm = st.normal_W.norm();
            if (!(normal_norm > 1e-9) || !st.center_W.allFinite()) {
                continue;
            }
            const Eigen::Vector3d normal = st.normal_W / normal_norm;
            const double residual = normal.dot(point.point_W - st.center_W);
            if (!std::isfinite(residual) || std::abs(residual) > config.max_point_to_plane_m) {
                continue;
            }
            const double sigma2 = config.lidar_sigma_floor_m * config.lidar_sigma_floor_m +
                                  std::max(1e-6, st.plane_variance);
            if (!(sigma2 > 1e-12) || !std::isfinite(sigma2)) {
                continue;
            }
            // 命中先验平面并通过全部门槛后才计泄漏。标签只决定把结果记到哪一列。
            if (flagged_dynamic) {
                ++result.matched_dynamic_flagged_points;
                continue;
            }
            ++result.lidar_matched_probes;
            if (static_point_labels) {
                ++result.lidar_labeled_matched_probes;
            }
            const double nis = (residual * residual) / sigma2;
            result.lidar_abs_sum += std::abs(residual);
            result.lidar_sq_sum += residual * residual;
            result.lidar_nis_sum += nis;
            result.lidar_capped_nis_sum += std::min(nis, kUnmatchedPenalty);
            if (static_point_labels) {
                result.lidar_labeled_capped_nis_sum += std::min(nis, kUnmatchedPenalty);
            }
        }
        for (const auto &probe : visual_probes) {
            ++result.visual_total_probes;
            if (probe.occluded) {
                ++result.visual_occluded_probes;
            }
            const auto state_it = states.find(probe.surface_id);
            const bool matched =
                state_it != states.end() && state_it->second.admit && !probe.occluded && probe.sampled;
            if (!matched) {
                continue;
            }
            ++result.visual_matched_probes;
            result.visual_nis_sum += probe.nis;
            result.visual_capped_nis_sum += std::min(probe.nis, kUnmatchedPenalty);
            result.visual_rmse_sum += probe.rmse;
            result.visual_zncc_sum += probe.zncc;
            result.visual_pixel_sq_sum += probe.pixel_sq_sum;
            result.visual_pixel_count += probe.pixel_count;
        }
        for (const auto &patch : current_patches) {
            if (prior_set.count(patch.surface_id) != 0 &&
                (!states.at(patch.surface_id).admit || states.at(patch.surface_id).occlusion_protected)) {
                ++result.prematch_rejected_visual_patches;
            }
        }

        // 当前帧首次出现于未建档体素的表面按新现前景建档，不参与本帧匹配。
        size_t new_count = 0;
        for (const auto &entry : points_by_surface) {
            const uint64_t surface_id = entry.first;
            if (!frame.map_lidar_admitted || prior_set.count(surface_id) != 0) {
                continue;
            }
            VoxelKey voxel_key{};
            uint8_t slot = 0;
            if (!decode_surface_id(surface_id, voxel_key, slot)) {
                continue;
            }
            SurfaceState st;
            st.surface_id = surface_id;
            st.voxel_key = voxel_key;
            st.first_seen_ns = frame.stamp_ns;
            st.last_seen_ns = frame.stamp_ns;
            st.state_since_ns = frame.stamp_ns;
            st.existence_first_seen_ns = frame.stamp_ns;
            st.existence_last_seen_ns = frame.stamp_ns;
            st.observations = 1;
            st.stable_static_frames = 1;
            if (config.arm == SurfaceMotionArm::LidarVoxelVisibilityOnly) {
                st.state = SurfaceMotionState::StaticBackground;
                st.log_odds = motion_detail::logit_value(0.90);
                st.q = motion_detail::sigmoid_value(st.log_odds);
                st.admit = true;
            } else {
                // 仅在多帧射线验证且近期仍为自由的空间新现的表面进入前景隔离；未观测空间新露出的表面按静态背景冷启动。
                const auto free_it = free_voxels.find(voxel_key);
                const bool free_recent =
                    free_it != free_voxels.end() &&
                    free_it->second.observations >= config.min_free_observations &&
                    (frame.stamp_ns - free_it->second.last_stamp_ns) <=
                        config.free_recent_window_ns;
                const bool in_free_space = free_recent;
                st.appeared_in_verified_free_space = in_free_space;
                st.log_odds = config.initial_log_odds;
                st.q = motion_detail::sigmoid_value(st.log_odds);
                st.state = in_free_space ? SurfaceMotionState::NewlyAppearedForeground
                                         : SurfaceMotionState::StaticBackground;
                st.admit = false;
            }
            states.emplace(surface_id, std::move(st));
            voxel_index[voxel_key].push_back(surface_id);
            observed_ids.insert(surface_id);
            ++new_count;
        }
        result.newly_appeared_surfaces = new_count;

        // 统计状态分布、保持率与匹配前拒绝。
        for (uint64_t surface_id : prior_ids) {
            const SurfaceState &st = states.at(surface_id);
            if (st.admit) {
                ++result.admitted_surfaces;
            } else {
                ++result.rejected_surfaces;
                if (st.state == SurfaceMotionState::MovingForeground) {
                    ++result.moving_foreground_rejected;
                } else if (st.state == SurfaceMotionState::NewlyAppearedForeground) {
                    ++result.newly_appeared_isolated;
                } else if (st.state == SurfaceMotionState::DisappearedStructure) {
                    ++result.disappeared_rejected;
                }
            }
            if (st.occlusion_protected) {
                ++result.occlusion_protected_surfaces;
            }
            if (prior_trusted_ids.count(surface_id) != 0 &&
                motion_detail::is_trusted_static_state(st.state, st.q,
                                                       config.q_matching_threshold) &&
                st.admit) {
                ++result.prior_trusted_static_retained;
            }
        }
        result.observed_surfaces = observed_ids.size();
        for (const auto &entry : states) {
            switch (entry.second.state) {
            case SurfaceMotionState::StaticBackground:
                ++result.static_background;
                break;
            case SurfaceMotionState::NewlyAppearedForeground:
                ++result.newly_appeared_foreground;
                break;
            case SurfaceMotionState::MovingForeground:
                ++result.moving_foreground;
                break;
            case SurfaceMotionState::TemporaryOcclusion:
                ++result.temporary_occlusion;
                break;
            case SurfaceMotionState::DisappearedStructure:
                ++result.disappeared_structure;
                break;
            case SurfaceMotionState::RelocatedStoppedObject:
                ++result.relocated_stopped;
                break;
            }
        }
        if (config.emit_decisions) {
            result.decisions.reserve(states.size());
            for (const auto &entry : states) {
                const SurfaceState &st = entry.second;
                SurfaceMotionDecision decision;
                decision.surface_id = st.surface_id;
                decision.state = st.state;
                decision.log_odds = st.log_odds;
                decision.static_probability = st.q;
                decision.inconsistency = st.e;
                decision.admit_for_matching = st.admit;
                decision.occlusion_protected = st.occlusion_protected;
                decision.observed = observed_ids.count(st.surface_id) != 0;
                result.decisions.push_back(decision);
            }
            std::sort(result.decisions.begin(), result.decisions.end(),
                      [](const SurfaceMotionDecision &left, const SurfaceMotionDecision &right) {
                          return left.surface_id < right.surface_id;
                      });
        }

        // 评分结束后才写入本帧。隔离面仅保留候选跟踪几何，不对静态匹配开放。
        const Eigen::Vector3d sensor_origin = T_W_I_eval.translation();
        for (const auto &entry : points_by_surface) {
            const uint64_t surface_id = entry.first;
            const auto state_it = states.find(surface_id);
            if (state_it == states.end()) {
                continue;
            }
            SurfaceState &st = state_it->second;
            const auto cluster_it = cluster_geometries.find(surface_id);
            if (cluster_it == cluster_geometries.end() || cluster_it->second.count == 0) {
                continue;
            }
            if (st.occlusion_protected) {
                continue;
            }
            if (st.restart_geometry) {
                st.weight = 0.0;
                st.plane_valid = false;
                st.support_radius_m = 0.0;
                st.drift_W.setZero();
                st.monotonic_normal_drift_m = st.last_normal_offset_m = 0.0;
                st.patches.clear();
            }
            // 非建图帧只更新跟踪所需的前一帧对应点，不能积累平面正证据。
            if (frame.map_lidar_admitted) {
                const double count = static_cast<double>(cluster_it->second.count);
                const Eigen::Vector3d sum_points = cluster_it->second.center * count;
                Eigen::Matrix3d local_outer = Eigen::Matrix3d::Zero();
                for (const auto &point : entry.second) {
                    local_outer += point * point.transpose();
                }
                if (st.weight > 1e-9) {
                    const double decay = config.geometry_decay;
                    st.weight = decay * st.weight + count;
                    st.sum = decay * st.sum + sum_points;
                    st.outer = decay * st.outer + local_outer;
                } else {
                    st.weight = count;
                    st.sum = sum_points;
                    st.outer = local_outer;
                }
                recompute_surface_geometry(config, st, cluster_it->second, sensor_origin,
                                           frame.stamp_ns);
            }
            st.last_geometry_ns = frame.stamp_ns;
            st.last_center_W = cluster_it->second.center;
            free_voxels.erase(st.voxel_key);
            // 保留最多 128 个支撑点作为下一帧对应点位移估计的参考，控制内存上界。
            constexpr size_t kMaxStoredPoints = 128;
            const auto &cluster_points = entry.second;
            st.last_points.clear();
            if (cluster_points.size() <= kMaxStoredPoints) {
                st.last_points = cluster_points;
            } else {
                st.last_points.reserve(kMaxStoredPoints);
                for (size_t index = 0; index < kMaxStoredPoints; ++index) {
                    const size_t source = index * cluster_points.size() / kMaxStoredPoints;
                    st.last_points.push_back(cluster_points[source]);
                }
            }
        }
        for (auto &patch : current_patches) {
            const auto state_it = states.find(patch.surface_id);
            if (state_it == states.end()) {
                continue;
            }
            SurfaceState &st = state_it->second;
            if (st.occlusion_protected || st.state == SurfaceMotionState::DisappearedStructure ||
                (camera.valid && camera.near_occluded(
                    patch.uv_px, (patch.T_C_W * patch.point_W).z(),
                    config.camera_occlusion_margin_m, config.camera_occlusion_radius_px))) {
                continue;
            }
            bool replaced = false;
            for (auto &existing : st.patches) {
                if (existing.visual_point_id == patch.visual_point_id) {
                    existing = std::move(patch);
                    replaced = true;
                    break;
                }
            }
            if (!replaced) {
                st.patches.push_back(std::move(patch));
            }
            while (st.patches.size() > config.max_patches_per_surface) {
                // 容量有界：移除时间戳最早的参考块，保留最新观测。
                auto oldest = st.patches.begin();
                for (auto it = st.patches.begin(); it != st.patches.end(); ++it) {
                    if (it->stamp_ns < oldest->stamp_ns) {
                        oldest = it;
                    }
                }
                st.patches.erase(oldest);
            }
        }
        std::sort(frame_free_voxels.begin(), frame_free_voxels.end(),
                  [](const VoxelKey &left, const VoxelKey &right) {
                      if (left.x != right.x) return left.x < right.x;
                      if (left.y != right.y) return left.y < right.y;
                      return left.z < right.z;
                  });
        frame_free_voxels.erase(
            std::unique(frame_free_voxels.begin(), frame_free_voxels.end()),
            frame_free_voxels.end());
        for (const auto &key : frame_free_voxels) {
            if (free_voxels.size() >= kMaxFreeVoxels && free_voxels.count(key) == 0) {
                continue;
            }
            auto &evidence = free_voxels[key];
            ++evidence.observations;
            evidence.last_stamp_ns = frame.stamp_ns;
        }
        prev_stamp_ns = frame.stamp_ns;
        has_prev_stamp = true;
        return result;
    }
};

SurfaceMotionTracker::SurfaceMotionTracker(SurfaceMotionConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}
SurfaceMotionTracker::~SurfaceMotionTracker() = default;
SurfaceMotionTracker::SurfaceMotionTracker(SurfaceMotionTracker &&) noexcept = default;
SurfaceMotionTracker &SurfaceMotionTracker::operator=(SurfaceMotionTracker &&) noexcept = default;
void SurfaceMotionTracker::reset() {
    impl_->reset();
}
SurfaceMotionFrameResult SurfaceMotionTracker::process_frame(
    const ObservationFrameRecord &frame, const Eigen::Isometry3d *reference_T_W_I) {
    return impl_->process(frame, reference_T_W_I);
}
std::optional<SurfaceMotionRecord> SurfaceMotionTracker::lookup_surface(uint64_t surface_id) const {
    const auto found = impl_->states.find(surface_id);
    if (found == impl_->states.end()) {
        return std::nullopt;
    }
    const SurfaceState &st = found->second;
    SurfaceMotionRecord record;
    record.surface_id = st.surface_id;
    record.voxel_key = st.voxel_key;
    record.state = st.state;
    record.log_odds = st.log_odds;
    record.static_probability = st.q;
    record.inconsistency = st.e;
    record.admit_for_matching = st.admit;
    record.occlusion_protected = st.occlusion_protected;
    record.appeared_in_verified_free_space = st.appeared_in_verified_free_space;
    record.plane_valid = st.plane_valid;
    record.center_W = st.center_W;
    record.normal_W = st.normal_W;
    record.support_weight = st.weight;
    record.observations = st.observations;
    record.stable_static_frames = st.stable_static_frames;
    record.independent_free_passes = st.independent_free_passes;
    record.first_seen_ns = st.first_seen_ns;
    record.last_seen_ns = st.last_seen_ns;
    record.state_since_ns = st.state_since_ns;
    record.existence_first_seen_ns = st.existence_first_seen_ns;
    record.existence_last_seen_ns = st.existence_last_seen_ns;
    return record;
}
std::vector<SurfaceMotionRecord> SurfaceMotionTracker::records() const {
    std::vector<SurfaceMotionRecord> out;
    out.reserve(impl_->states.size());
    for (const auto &entry : impl_->states) {
        const auto record = lookup_surface(entry.first);
        if (record) {
            out.push_back(*record);
        }
    }
    std::sort(out.begin(), out.end(), [](const SurfaceMotionRecord &left,
                                         const SurfaceMotionRecord &right) {
        return left.surface_id < right.surface_id;
    });
    return out;
}
size_t SurfaceMotionTracker::surface_count() const noexcept {
    return impl_->states.size();
}
const SurfaceMotionConfig &SurfaceMotionTracker::config() const noexcept {
    return impl_->config;
}

} // 命名空间 embodied_navigation::unified_map
