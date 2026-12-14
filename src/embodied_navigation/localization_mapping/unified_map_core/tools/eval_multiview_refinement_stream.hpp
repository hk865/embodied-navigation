#pragma once

// 多视角表面优化真实观测流评测：严格因果前缀、留出探针、优化触发与模式 JSON 写出。

#include "eval_multiview_refinement_common.hpp"

#include <chrono>
#include <map>
#include <set>
#include <unordered_map>

namespace embodied_navigation::unified_map::eval_tool {

struct ModeRunner {
    MultiviewRefinementMode mode;
    MultiviewSurfaceRefiner refiner;
    std::array<ProbeStats, 5> buckets{};
    uint64_t frames_evaluated = 0, frames_ingested = 0, optimization_calls = 0;
    uint64_t joint_updates = 0;
    double total_opt_ms = 0.0;
    explicit ModeRunner(MultiviewRefinementMode m) : mode(m), refiner(m, MultiviewRefinerConfig{}) {}
};

struct Prescan {
    size_t frames = 0;
    std::map<uint64_t, Eigen::Vector3d> normals;
};

// 预扫全流原始 LiDAR 二阶矩，用 A 组几何取得全序列参考法向（仅离线评测指标使用）。
inline Prescan prescan_reference_normals(const std::string &stream_path, bool use_ref, const std::vector<TumPose> &tum) {
    MultiviewRefinerConfig config;
    config.enable_visual = false;
    MultiviewSurfaceRefiner scanner(MultiviewRefinementMode::LidarGeometryOnly, config);
    ObservationStreamReader reader(stream_path);
    ObservationFrameOrder frame_order;
    ObservationFrameRecord frame;
    Prescan out;
    while (reader.read_next(frame)) {
        frame_order.validate_and_advance(frame);
        const EvalPose pose = eval_pose_for(frame, use_ref, tum);
        (void)scanner.ingest_frame(frame, pose.T_W_I, pose.T_C_W);
        ++out.frames;
    }
    for (uint64_t surface_id : scanner.surface_ids()) {
        const SurfaceGeometry geometry = scanner.lidar_geometry_only(surface_id);
        if (geometry.valid && geometry.normal_W.allFinite() && geometry.normal_W.norm() > 1e-9) {
            out.normals[surface_id] = geometry.normal_W.normalized();
        }
    }
    return out;
}

// 因果前缀评测当前帧：使用入账本帧前的后验评估留出探针、表面完整性与法向收敛。
inline void evaluate_frame(ModeRunner &runner, const ObservationFrameRecord &frame, const EvalPose &pose,
                           const std::set<uint64_t> &frame_surfaces, size_t stride,
                           const std::map<uint64_t, Eigen::Vector3d> &ref_normals) {
    std::unordered_map<uint64_t, int> bucket_of;
    std::map<uint64_t, RefinedSurface> post_store;
    std::unordered_map<uint64_t, const RefinedSurface *> posts;
    for (uint64_t surface_id : frame_surfaces) {
        const SurfaceEvidence *evidence = runner.refiner.evidence(surface_id);
        bucket_of[surface_id] = bucket_index(evidence != nullptr ? evidence->observation_count : 0);
        if (auto post = runner.refiner.posterior(surface_id)) {
            auto inserted = post_store.emplace(surface_id, std::move(*post));
            posts[surface_id] = &inserted.first->second;
        }
    }
    const auto post_of = [&posts](uint64_t surface_id) -> const RefinedSurface * {
        const auto it = posts.find(surface_id);
        return it == posts.end() ? nullptr : it->second;
    };
    const auto bucket_for = [&](uint64_t surface_id) {
        const auto it = bucket_of.find(surface_id);
        if (it != bucket_of.end()) return it->second;
        const SurfaceEvidence *evidence = runner.refiner.evidence(surface_id);
        return bucket_index(evidence != nullptr ? evidence->observation_count : 0);
    };
    // 表面-帧去重事件：observation_events、有效完整率与法向收敛都按此口径统计。
    for (const auto &[surface_id, bucket] : bucket_of) {
        ProbeStats &stats = runner.buckets[static_cast<size_t>(bucket)];
        ++stats.events;
        const RefinedSurface *post = post_of(surface_id);
        if (post == nullptr || !post->geometry.valid) continue;
        ++stats.valid_events;
        const auto ref = ref_normals.find(surface_id);
        if (ref != ref_normals.end()) {
            const double dot = std::clamp(std::abs(post->geometry.normal_W.normalized().dot(ref->second)), 0.0, 1.0);
            stats.normal_deg += std::acos(dot) * 180.0 / kPi;
            ++stats.normal_samples;
        }
    }
    // 留出 LiDAR 探针：按 stride 抽样全部静态点，表面后验缺失或点面残差超 0.5m 记未匹配。
    for (size_t index = 0; index < frame.lidar_points.size(); ++index) {
        if (index % stride != 0) continue;
        const auto &point = frame.lidar_points[index];
        if (!point.is_static) continue;
        ProbeStats &stats = runner.buckets[static_cast<size_t>(bucket_for(point.surface_id))];
        ++stats.lidar_total;
        if (!pose.T_W_I.matrix().allFinite() || !point.point_I.allFinite()) continue;
        const Eigen::Vector3d point_W = pose.T_W_I * point.point_I;
        if (!point_W.allFinite()) continue;
        const RefinedSurface *post = post_of(point.surface_id);
        if (post == nullptr || !post->geometry.valid) continue;
        const Eigen::Vector3d &normal = post->geometry.normal_W;
        const double norm = normal.norm();
        if (!(norm > 1e-9) || !normal.allFinite() || !post->geometry.center_W.allFinite()) continue;
        const Eigen::Vector3d unit_normal = normal / norm;
        const double residual = unit_normal.dot(point_W - post->geometry.center_W);
        if (!std::isfinite(residual) || std::abs(residual) > kLidarMatchGateM) continue;
        const double sigma2 = kLidarSigmaM * kLidarSigmaM +
                              std::max(0.0, unit_normal.dot(post->geometry.covariance * unit_normal));
        if (!(sigma2 > 1e-12) || !std::isfinite(sigma2)) continue;
        const double nis = residual * residual / sigma2;
        if (!std::isfinite(nis)) continue;
        ++stats.lidar_matched;
        stats.lidar_abs += std::abs(residual);
        stats.lidar_sq += residual * residual;
        stats.lidar_nis += nis;
        stats.lidar_capped += std::min(nis, kUnmatchedPenalty);
    }
    // 留出视觉探针：对本帧全部带 surface_id 的块调用跨视角单应预测，未匹配计 25 惩罚。
    for (const auto &patch : frame.visual_patches) {
        if (patch.surface_id == 0) continue;
        ProbeStats &stats = runner.buckets[static_cast<size_t>(bucket_for(patch.surface_id))];
        ++stats.visual_total;
        const VisualPrediction prediction = runner.refiner.evaluate_heldout_visual(
            patch.surface_id, patch.visual_point_id, frame.heldout_gray_image, pose.T_C_W,
            frame.fx, frame.fy, frame.cx, frame.cy, frame.exposure_a, frame.exposure_b);
        if (!prediction.matched || !std::isfinite(prediction.photometric_rmse) ||
            !std::isfinite(prediction.zncc) || !std::isfinite(prediction.nis)) continue;
        ++stats.visual_matched;
        stats.visual_rmse += prediction.photometric_rmse;
        stats.visual_zncc += std::clamp(prediction.zncc, -1.0, 1.0);
        stats.visual_nis += prediction.nis;
        stats.visual_capped += std::min(prediction.nis, kUnmatchedPenalty);
        const double samples = static_cast<double>(std::max<size_t>(1, prediction.sample_count));
        stats.pixel_sq += prediction.photometric_rmse * prediction.photometric_rmse * samples;
        stats.pixel_count += static_cast<uint64_t>(samples);
    }
}

// 四组采用相同刷新时机，避免因激光后验新旧不同而误判视觉优化的收益。
inline void ingest_and_refine(ModeRunner &runner, const ObservationFrameRecord &frame, const EvalPose &pose,
                              const std::set<uint64_t> &visual_surfaces, size_t refresh_stride) {
    const std::vector<uint64_t> touched = runner.refiner.ingest_frame(frame, pose.T_W_I, pose.T_C_W);
    for (uint64_t surface_id : touched) {
        // 默认逐次刷新。显式降频时仅可跳过有视觉历史且本次无新视觉、未跨桶的中间观测。
        if (refresh_stride > 1 && !visual_surfaces.count(surface_id)) {
            const SurfaceEvidence &evidence = *runner.refiner.evidence(surface_id);
            if (!evidence.track_counts.empty()) {
                const auto post = runner.refiner.posterior(surface_id);
                if (post && bucket_index(post->observation_count) == bucket_index(evidence.observation_count) &&
                    evidence.observation_count - post->observation_count < refresh_stride) continue;
            }
        }
        const auto start = std::chrono::steady_clock::now();
        const auto result = runner.refiner.refine_surface(surface_id);
        const auto end = std::chrono::steady_clock::now();
        runner.total_opt_ms += std::chrono::duration<double, std::milli>(end - start).count();
        ++runner.optimization_calls;
        if (result.accepted) ++runner.joint_updates;
    }
}

// 写出单个模式对象：聚合指标、追踪规模与五个重访桶均按契约字段输出。
inline void write_mode(std::ostream &out, const ModeRunner &runner, const char *pose_source) {
    ProbeStats total;
    for (const ProbeStats &bucket : runner.buckets) total += bucket;
    const Derived d = derive(total);
    const size_t surfaces_tracked = runner.refiner.surface_ids().size();
    size_t visual_tracks = 0;
    for (uint64_t surface_id : runner.refiner.surface_ids()) {
        const SurfaceEvidence *evidence = runner.refiner.evidence(surface_id);
        if (evidence != nullptr) visual_tracks += evidence->track_counts.size();
    }
    const double avg_ms = runner.optimization_calls > 0
                              ? runner.total_opt_ms / static_cast<double>(runner.optimization_calls)
                              : 0.0;
    out << "{\"mode\":\"" << multiview_mode_label(runner.mode) << "\""
        << ",\"mode_name\":\"" << multiview_mode_name(runner.mode) << "\""
        << ",\"pose_source\":\"" << pose_source << "\""
        << ",\"frames_evaluated\":" << runner.frames_evaluated
        << ",\"frames_ingested\":" << runner.frames_ingested
        << ",\"optimization_calls\":" << runner.optimization_calls
        << ",\"joint_updates\":" << runner.joint_updates;
    out << ",\"total_optimization_ms\":"; write_number(out, runner.total_opt_ms);
    out << ",\"avg_optimization_ms\":"; write_number(out, avg_ms);
    out << ",\"lidar_total_probes\":" << total.lidar_total
        << ",\"lidar_matched_probes\":" << total.lidar_matched;
    out << ",\"lidar_coverage_pct\":"; write_number(out, d.lidar_coverage_pct);
    out << ",\"lidar_mae_mm\":"; write_number(out, d.lidar_mae_mm);
    out << ",\"lidar_rmse_mm\":"; write_number(out, d.lidar_rmse_mm);
    out << ",\"lidar_nis_mean\":"; write_number(out, d.lidar_nis_mean);
    out << ",\"visual_total_probes\":" << total.visual_total
        << ",\"visual_matched_probes\":" << total.visual_matched;
    out << ",\"visual_coverage_pct\":"; write_number(out, d.visual_coverage_pct);
    out << ",\"visual_photometric_rmse\":"; write_number(out, d.visual_photometric_rmse);
    out << ",\"visual_pixel_rmse\":"; write_number(out, d.visual_pixel_rmse);
    out << ",\"visual_mean_zncc\":"; write_number(out, d.visual_mean_zncc);
    out << ",\"visual_nis_mean\":"; write_number(out, d.visual_nis_mean);
    out << ",\"valid_completeness_pct\":"; write_number(out, d.valid_completeness_pct);
    out << ",\"e_prediction_joint\":"; write_number(out, d.e_prediction_joint);
    out << ",\"normal_convergence_deg\":"; write_number(out, d.normal_convergence_deg);
    out << ",\"normal_samples\":" << total.normal_samples
        << ",\"surfaces_tracked\":" << surfaces_tracked
        << ",\"visual_tracks\":" << visual_tracks
        << ",\"buckets\":{";
    for (size_t i = 0; i < kBucketLabels.size(); ++i) {
        if (i > 0) out << ",";
        out << "\"" << kBucketLabels[i] << "\":";
        write_bucket(out, runner.buckets[i]);
    }
    out << "}}";
}

// 执行单个位姿源下所有模式的因果评测，返回 {"A":{...},...} JSON 片段。
inline std::string run_pose_source(const Options &options, bool use_ref, const std::vector<TumPose> &tum,
                                   const std::vector<MultiviewRefinementMode> &modes,
                                   size_t expected_frames,
                                   const std::map<uint64_t, Eigen::Vector3d> &ref_normals) {
    std::vector<ModeRunner> runners;
    for (MultiviewRefinementMode mode : modes) runners.emplace_back(mode);
    ObservationStreamReader reader(options.stream_path);
    ObservationFrameOrder frame_order;
    ObservationFrameRecord frame;
    size_t frame_index = 0;
    while (reader.read_next(frame)) {
        frame_order.validate_and_advance(frame);
        const EvalPose pose = eval_pose_for(frame, use_ref, tum);
        std::set<uint64_t> frame_surfaces;
        std::set<uint64_t> visual_surfaces;
        for (const auto &point : frame.lidar_points) {
            if (point.is_static && point.surface_id != 0) frame_surfaces.insert(point.surface_id);
        }
        if (frame.has_camera) {
            for (const auto &patch : frame.visual_patches) {
                if (patch.surface_id == 0) continue;
                frame_surfaces.insert(patch.surface_id);
                visual_surfaces.insert(patch.surface_id);
            }
        }
        for (ModeRunner &runner : runners) {
            if (frame_index >= options.warmup) {
                evaluate_frame(runner, frame, pose, frame_surfaces, options.stride, ref_normals);
                ++runner.frames_evaluated;
            }
            ingest_and_refine(runner, frame, pose, visual_surfaces, options.refresh_stride);
            ++runner.frames_ingested;
        }
        ++frame_index;
    }
    if (frame_index != expected_frames) throw std::runtime_error("观测流帧数与预扫不一致");
    std::ostringstream out;
    out << std::setprecision(10);
    out << "{";
    for (size_t i = 0; i < runners.size(); ++i) {
        if (i > 0) out << ",";
        out << "\"" << multiview_mode_label(runners[i].mode) << "\":";
        write_mode(out, runners[i], use_ref ? "ref_pose" : "online_pose");
    }
    out << "}";
    return out.str();
}

} // 命名空间 embodied_navigation::unified_map::eval_tool
