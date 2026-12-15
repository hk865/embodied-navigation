#pragma once

#include "embodied_navigation/unified_map_core/multimodal_surface_motion.hpp"
#include "embodied_navigation/unified_map_core/surface_observation.hpp"
#include "multimodal_motion_data_io.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace embodied_navigation::unified_map::motion_eval {

constexpr double kUnmatchedPenalty = 25.0;

// 单臂在真实序列上的因果聚合指标与耗时统计。
struct RealArmAccumulator {
    explicit RealArmAccumulator(const SurfaceMotionConfig &config_in) : config(config_in) {}

    SurfaceMotionConfig config;
    size_t frames_processed = 0;
    size_t frames_evaluated = 0;
    size_t lidar_total_probes = 0;
    size_t lidar_matched_probes = 0;
    size_t lidar_labeled_probes = 0;
    size_t lidar_labeled_matched_probes = 0;
    double lidar_labeled_capped_nis_sum = 0.0;
    double lidar_abs_sum = 0.0;
    double lidar_sq_sum = 0.0;
    double lidar_nis_sum = 0.0;
    double lidar_capped_nis_sum = 0.0;
    size_t visual_total_probes = 0;
    size_t visual_matched_probes = 0;
    size_t visual_occluded_probes = 0;
    double visual_nis_sum = 0.0;
    double visual_capped_nis_sum = 0.0;
    double visual_rmse_sum = 0.0;
    double visual_zncc_sum = 0.0;
    double visual_pixel_sq_sum = 0.0;
    size_t visual_pixel_count = 0;
    size_t static_frame_total = 0;
    size_t static_frame_retained = 0;
    size_t prematch_rejected_surface_frames = 0;
    size_t moving_foreground_rejected_frames = 0;
    size_t newly_appeared_isolated_frames = 0;
    size_t disappeared_rejected_frames = 0;
    size_t prematch_rejected_lidar_points = 0;
    size_t prematch_rejected_visual_patches = 0;
    size_t prematch_rejected_dynamic_flagged_points = 0;
    size_t matched_dynamic_flagged_points = 0;
    size_t temporary_occlusion_surface_frames = 0;
    size_t flow_patches_evaluated = 0;
    size_t flow_patches_reliable = 0;
    double flow_abs_sum_px = 0.0;
    std::unordered_set<uint64_t> confirmed_static_ids;
    std::unordered_set<uint64_t> protected_occlusion_ids;
    size_t final_static_background = 0;
    size_t final_newly_appeared_foreground = 0;
    size_t final_moving_foreground = 0;
    size_t final_temporary_occlusion = 0;
    size_t final_disappeared_structure = 0;
    size_t final_relocated_stopped = 0;
    std::vector<double> frame_ms;

    void accumulate(const SurfaceMotionFrameResult &frame_result, bool evaluate,
                    double elapsed_ms) {
        ++frames_processed;
        for (const auto &decision : frame_result.decisions) {
            if ((decision.state == SurfaceMotionState::StaticBackground ||
                 decision.state == SurfaceMotionState::RelocatedStoppedObject) &&
                decision.admit_for_matching &&
                decision.static_probability >= config.q_matching_threshold) {
                confirmed_static_ids.insert(decision.surface_id);
            }
            if (decision.occlusion_protected) {
                protected_occlusion_ids.insert(decision.surface_id);
            }
        }
        if (!evaluate) {
            return;
        }
        ++frames_evaluated;
        frame_ms.push_back(elapsed_ms);
        lidar_total_probes += frame_result.lidar_total_probes;
        lidar_matched_probes += frame_result.lidar_matched_probes;
        lidar_labeled_probes += frame_result.lidar_labeled_probes;
        lidar_labeled_matched_probes += frame_result.lidar_labeled_matched_probes;
        lidar_labeled_capped_nis_sum += frame_result.lidar_labeled_capped_nis_sum;
        lidar_abs_sum += frame_result.lidar_abs_sum;
        lidar_sq_sum += frame_result.lidar_sq_sum;
        lidar_nis_sum += frame_result.lidar_nis_sum;
        lidar_capped_nis_sum += frame_result.lidar_capped_nis_sum;
        visual_total_probes += frame_result.visual_total_probes;
        visual_matched_probes += frame_result.visual_matched_probes;
        visual_occluded_probes += frame_result.visual_occluded_probes;
        visual_nis_sum += frame_result.visual_nis_sum;
        visual_capped_nis_sum += frame_result.visual_capped_nis_sum;
        visual_rmse_sum += frame_result.visual_rmse_sum;
        visual_zncc_sum += frame_result.visual_zncc_sum;
        visual_pixel_sq_sum += frame_result.visual_pixel_sq_sum;
        visual_pixel_count += frame_result.visual_pixel_count;
        static_frame_total += frame_result.prior_trusted_static_surfaces;
        static_frame_retained += frame_result.prior_trusted_static_retained;
        prematch_rejected_surface_frames += frame_result.rejected_surfaces;
        moving_foreground_rejected_frames += frame_result.moving_foreground_rejected;
        newly_appeared_isolated_frames += frame_result.newly_appeared_isolated;
        disappeared_rejected_frames += frame_result.disappeared_rejected;
        prematch_rejected_lidar_points += frame_result.prematch_rejected_lidar_points;
        prematch_rejected_visual_patches += frame_result.prematch_rejected_visual_patches;
        prematch_rejected_dynamic_flagged_points +=
            frame_result.prematch_rejected_dynamic_flagged_points;
        matched_dynamic_flagged_points += frame_result.matched_dynamic_flagged_points;
        temporary_occlusion_surface_frames += frame_result.occlusion_protected_surfaces;
        flow_patches_evaluated += frame_result.flow_patches_evaluated;
        flow_patches_reliable += frame_result.flow_patches_reliable;
        flow_abs_sum_px += frame_result.flow_abs_sum_px;
        final_static_background = frame_result.static_background;
        final_newly_appeared_foreground = frame_result.newly_appeared_foreground;
        final_moving_foreground = frame_result.moving_foreground;
        final_temporary_occlusion = frame_result.temporary_occlusion;
        final_disappeared_structure = frame_result.disappeared_structure;
        final_relocated_stopped = frame_result.relocated_stopped;
    }

    [[nodiscard]] std::string metrics_json(const SurfaceMotionTracker &tracker) const {
        size_t retained_final = 0;
        for (uint64_t surface_id : confirmed_static_ids) {
            const auto record = tracker.lookup_surface(surface_id);
            if (!record) {
                continue;
            }
            const bool trusted = record->state == SurfaceMotionState::StaticBackground ||
                                 record->state == SurfaceMotionState::RelocatedStoppedObject ||
                                 record->state == SurfaceMotionState::TemporaryOcclusion;
            if (trusted && record->admit_for_matching &&
                record->static_probability >= config.q_matching_threshold) {
                ++retained_final;
            }
        }
        // 留出 E 只统计带静态标签的探针（Dynamic01 的 is_static 点与视觉探针）；
        // Dynamic03 无逐点静态标签，E 记 null，避免把动态观测当成静态真值惩罚。
        const size_t labeled_unmatched =
            (lidar_labeled_probes - lidar_labeled_matched_probes) +
            (visual_total_probes - visual_matched_probes);
        const size_t labeled_total_probes = lidar_labeled_probes + visual_total_probes;
        const double e_prediction =
            labeled_total_probes > 0
                ? (lidar_labeled_capped_nis_sum + visual_capped_nis_sum +
                   kUnmatchedPenalty * static_cast<double>(labeled_unmatched)) /
                      static_cast<double>(labeled_total_probes)
                : 0.0;
        double mean_ms = 0.0;
        for (double value : frame_ms) {
            mean_ms += value;
        }
        mean_ms = frame_ms.empty() ? 0.0 : mean_ms / static_cast<double>(frame_ms.size());
        const double p95_ms = percentile(frame_ms, 0.95);
        const double lidar_matched = static_cast<double>(lidar_matched_probes);
        const double visual_matched = static_cast<double>(visual_matched_probes);
        const double flow_mean_abs =
            flow_patches_reliable > 0
                ? flow_abs_sum_px / static_cast<double>(flow_patches_reliable)
                : 0.0;
        std::ostringstream out;
        out << "{";
        out << "\"frames_processed\":" << frames_processed;
        out << ",\"frames_evaluated\":" << frames_evaluated;
        out << ",\"e_prediction_joint\":"
            << (labeled_total_probes > 0 ? json_number(e_prediction) : "null");
        out << ",\"e_labeled_probes\":" << labeled_total_probes;
        out << ",\"e_capped_nis_sum\":" << json_number(lidar_labeled_capped_nis_sum + visual_capped_nis_sum);
        out << ",\"e_unmatched_probes\":" << labeled_unmatched;
        out << ",\"lidar_total_probes\":" << lidar_total_probes;
        out << ",\"lidar_static_labeled_probes\":" << lidar_labeled_probes;
        out << ",\"lidar_matched_probes\":" << lidar_matched_probes;
        out << ",\"lidar_coverage_pct\":"
            << json_percent(lidar_matched, static_cast<double>(lidar_total_probes));
        out << ",\"lidar_mae_m\":"
            << (lidar_matched_probes > 0 ? json_number(lidar_abs_sum / lidar_matched) : "null");
        out << ",\"lidar_rmse_m\":"
            << (lidar_matched_probes > 0
                    ? json_number(std::sqrt(lidar_sq_sum / lidar_matched))
                    : "null");
        out << ",\"lidar_nis_mean\":"
            << (lidar_matched_probes > 0 ? json_number(lidar_nis_sum / lidar_matched) : "null");
        out << ",\"visual_total_probes\":" << visual_total_probes;
        out << ",\"visual_matched_probes\":" << visual_matched_probes;
        out << ",\"visual_occluded_probes\":" << visual_occluded_probes;
        out << ",\"visual_coverage_pct\":"
            << json_percent(visual_matched, static_cast<double>(visual_total_probes));
        out << ",\"visual_photometric_rmse\":"
            << (visual_matched_probes > 0 ? json_number(visual_rmse_sum / visual_matched) : "null");
        out << ",\"visual_mean_zncc\":"
            << (visual_matched_probes > 0 ? json_number(visual_zncc_sum / visual_matched) : "null");
        out << ",\"visual_nis_mean\":"
            << (visual_matched_probes > 0 ? json_number(visual_nis_sum / visual_matched) : "null");
        out << ",\"visual_pixel_rmse\":"
            << (visual_pixel_count > 0
                    ? json_number(std::sqrt(visual_pixel_sq_sum /
                                            static_cast<double>(visual_pixel_count)))
                    : "null");
        out << ",\"static_surfaces_confirmed\":" << confirmed_static_ids.size();
        out << ",\"static_surfaces_retained_final\":" << retained_final;
        out << ",\"static_surface_final_retention_pct\":"
            << json_percent(static_cast<double>(retained_final),
                            static_cast<double>(confirmed_static_ids.size()));
        out << ",\"static_surface_frame_total\":" << static_frame_total;
        out << ",\"static_surface_frame_retained\":" << static_frame_retained;
        out << ",\"static_surface_frame_retention_pct\":"
            << json_percent(static_cast<double>(static_frame_retained),
                            static_cast<double>(static_frame_total));
        out << ",\"prematch_rejected_surface_frames\":" << prematch_rejected_surface_frames;
        out << ",\"moving_foreground_rejected_surface_frames\":"
            << moving_foreground_rejected_frames;
        out << ",\"newly_appeared_isolated_surface_frames\":" << newly_appeared_isolated_frames;
        out << ",\"disappeared_rejected_surface_frames\":" << disappeared_rejected_frames;
        out << ",\"prematch_rejected_lidar_points\":" << prematch_rejected_lidar_points;
        out << ",\"prematch_rejected_visual_patches\":" << prematch_rejected_visual_patches;
        out << ",\"prematch_rejected_dynamic_flagged_lidar_points\":"
            << prematch_rejected_dynamic_flagged_points;
        out << ",\"matched_dynamic_flagged_lidar_points\":" << matched_dynamic_flagged_points;
        out << ",\"temporary_occlusion_surface_frames\":" << temporary_occlusion_surface_frames;
        out << ",\"temporary_occlusion_protected_surfaces\":"
            << protected_occlusion_ids.size();
        out << ",\"disappeared_surfaces_final\":" << final_disappeared_structure;
        out << ",\"relocated_stopped_surfaces_final\":" << final_relocated_stopped;
        out << ",\"flow_patches_evaluated\":" << flow_patches_evaluated;
        out << ",\"flow_patches_reliable\":" << flow_patches_reliable;
        out << ",\"flow_mean_abs_px\":"
            << (flow_patches_reliable > 0 ? json_number(flow_mean_abs) : "null");
        out << ",\"final_state_counts\":{";
        out << "\"static_background\":" << final_static_background;
        out << ",\"newly_appeared_foreground\":" << final_newly_appeared_foreground;
        out << ",\"moving_foreground\":" << final_moving_foreground;
        out << ",\"temporary_occlusion\":" << final_temporary_occlusion;
        out << ",\"disappeared_structure\":" << final_disappeared_structure;
        out << ",\"relocated_stopped_object\":" << final_relocated_stopped;
        out << "}";
        out << ",\"mean_frame_ms\":" << json_number(mean_ms);
        out << ",\"p95_frame_ms\":" << json_number(p95_ms);
        out << "}";
        return out.str();
    }
};

// 单臂运行器：两种位姿输入使用相同的参数，只替换位姿。
struct ArmRunner {
    ArmRunner(SurfaceMotionArm arm, size_t warmup_frames,
              size_t visual_probe_cap, bool static_point_labels = true)
        : config(build_config(arm, visual_probe_cap, static_point_labels)),
          tracker(config),
          accumulator(config),
          warmup(warmup_frames) {}

    SurfaceMotionConfig config;
    SurfaceMotionTracker tracker;
    RealArmAccumulator accumulator;
    size_t warmup = 5;
    size_t frame_index = 0;

    static SurfaceMotionConfig build_config(SurfaceMotionArm arm,
                                            size_t visual_probe_cap, bool static_point_labels) {
        SurfaceMotionConfig config = make_surface_motion_config(arm);
        config.emit_decisions = true;
        config.evaluate_heldout = true;
        config.lidar_points_have_static_labels = static_point_labels;
        config.max_visual_probes_per_frame = visual_probe_cap;
        return config;
    }

    void process(const ObservationFrameRecord &frame, const Eigen::Isometry3d *reference_T_W_I) {
        const auto start = std::chrono::steady_clock::now();
        const SurfaceMotionFrameResult frame_result = tracker.process_frame(frame, reference_T_W_I);
        const auto finish = std::chrono::steady_clock::now();
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(finish - start).count();
        accumulator.accumulate(frame_result, frame_index >= warmup, elapsed_ms);
        ++frame_index;
    }

    [[nodiscard]] std::string metrics_json() const {
        return accumulator.metrics_json(tracker);
    }
};

// 全量 Dynamic01 因果评测：一次流式读取，同时评估三臂在在线位姿与参考位姿下的表现。
inline std::string run_dynamic01_eval(const std::string &stream_path,
                                      const std::string &reference_tum_path, size_t warmup_frames,
                                      size_t visual_probe_cap) {
    std::vector<TumPose> reference_poses;
    const bool use_reference = !reference_tum_path.empty();
    if (use_reference) {
        reference_poses = load_reference_tum(reference_tum_path);
    }
    ObservationStreamReader reader(stream_path);
    const SurfaceMotionArm arms[3] = {
        SurfaceMotionArm::LidarVoxelVisibilityOnly,
        SurfaceMotionArm::LidarSubvoxelGeometryAndVisibility,
        SurfaceMotionArm::FullMultimodalSurfaceMotion,
    };
    std::vector<ArmRunner> online_runners;
    std::vector<ArmRunner> reference_runners;
    online_runners.reserve(3);
    for (SurfaceMotionArm arm : arms) {
        online_runners.emplace_back(arm, warmup_frames, visual_probe_cap);
    }
    if (use_reference) {
        reference_runners.reserve(3);
        for (SurfaceMotionArm arm : arms) {
            reference_runners.emplace_back(arm, warmup_frames, visual_probe_cap);
        }
    }
    ObservationFrameRecord frame;
    size_t frame_count = 0;
    size_t mapping_frames = 0;
    int64_t last_stamp_ns = 0;
    long double max_ref_age_s = 0.0L;
    while (reader.read_next(frame)) {
        if (frame_count > 0 && frame.stamp_ns <= last_stamp_ns) {
            throw std::runtime_error("观测流时间戳必须严格递增");
        }
        last_stamp_ns = frame.stamp_ns;
        mapping_frames += frame.map_lidar_admitted;
        for (auto &runner : online_runners) {
            runner.process(frame, nullptr);
        }
        if (use_reference) {
            const auto &ref = reference_pose_as_of(reference_poses, frame.stamp_ns, 0.5);
            max_ref_age_s = std::max(max_ref_age_s,
                                    frame.stamp_ns / 1'000'000'000.0L - ref.time_s);
            for (auto &runner : reference_runners) {
                runner.process(frame, &ref.pose);
            }
        }
        ++frame_count;
    }
    if (frame_count <= warmup_frames) {
        throw std::runtime_error("观测流帧数不足以完成预热后的因果评测");
    }
    std::ostringstream out;
    out << "{\"frames\":" << frame_count;
    out << ",\"warmup_frames\":" << warmup_frames;
    out << ",\"frames_evaluated\":" << (frame_count - warmup_frames);
    out << ",\"map_lidar_admitted_frames\":" << mapping_frames;
    if (use_reference) {
        out << ",\"reference_sampling\":\"latest_at_or_before_frame\"";
        out << ",\"max_reference_age_s\":" << json_number(static_cast<double>(max_ref_age_s));
    }
    out << ",\"online_pose\":{";
    for (size_t arm_index = 0; arm_index < online_runners.size(); ++arm_index) {
        if (arm_index > 0) {
            out << ",";
        }
        out << "\"" << surface_motion_arm_name(arms[arm_index]) << "\":"
            << online_runners[arm_index].metrics_json();
    }
    out << "}";
    if (use_reference) {
        out << ",\"ref_pose\":{";
        for (size_t arm_index = 0; arm_index < reference_runners.size(); ++arm_index) {
            if (arm_index > 0) {
                out << ",";
            }
            out << "\"" << surface_motion_arm_name(arms[arm_index]) << "\":"
                << reference_runners[arm_index].metrics_json();
        }
        out << "}";
    } else {
        out << ",\"ref_pose\":null";
    }
    out << "}";
    return out.str();
}

// Dynamic03 激光长序列评测：无图像通道，仅比较 Arm 1 与 Arm 2。
inline std::string run_dynamic03_eval(const std::string &scan_dir, size_t warmup_frames,
                                      size_t visual_probe_cap) {
    const std::string scan_path = scan_dir + "/M3DGR_Dynamic03.umcscan";
    std::vector<ObservationFrameRecord> frames = load_umcscan(scan_path);
    if (frames.size() <= warmup_frames) {
        throw std::runtime_error("Dynamic03 扫描帧数不足以完成预热后的因果评测");
    }
    // 外部 NPZ 扫描流无逐点静态标签：仅统计全体点的匹配覆盖，不计算留出 E。
    ArmRunner arm1(SurfaceMotionArm::LidarVoxelVisibilityOnly, warmup_frames,
                   visual_probe_cap, false);
    ArmRunner arm2(SurfaceMotionArm::LidarSubvoxelGeometryAndVisibility, warmup_frames,
                   visual_probe_cap, false);
    for (const auto &frame : frames) {
        arm1.process(frame, nullptr);
        arm2.process(frame, nullptr);
    }
    std::ostringstream out;
    out << "{\"available\":true";
    out << ",\"frames\":" << frames.size();
    out << ",\"warmup_frames\":" << warmup_frames;
    out << ",\"frames_evaluated\":" << (frames.size() - warmup_frames);
    out << ",\"image_channel_available\":false";
    out << ",\"arms\":{";
    out << "\"lidar_voxel_visibility_only\":" << arm1.metrics_json();
    out << ",\"lidar_subvoxel_geometry_and_visibility\":" << arm2.metrics_json();
    out << "}}";
    return out.str();
}

} // 命名空间 embodied_navigation::unified_map::motion_eval
