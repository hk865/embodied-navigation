#include "embodied_navigation/unified_map_core/range_adaptive_map.hpp"
#include "embodied_navigation/unified_map_core/prediction_evaluator.hpp"
#include "surface_eval_options.hpp"
#include "embodied_navigation/unified_map_core/tum_trajectory.hpp"
#include "embodied_navigation/unified_map_core/visual_patch_projection.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace embodied_navigation::unified_map;

struct Options {
    std::string stream_path;
    std::string ref_tum_path;
    bool online_pose = false;
    bool has_ref_tum = false;
    size_t warmup = 5;
    size_t stride = 1;
    bool allow_constant_ref = false;
    double max_ref_gap_s = 0.5;
    bool allow_legacy_v1 = false;
};

[[nodiscard]] Options parse_options(int argc, char **argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(flag + " 缺少参数值");
            return argv[++i];
        };
        if (flag == "--stream") options.stream_path = value();
        else if (flag == "--online-pose") options.online_pose = true;
        else if (flag == "--ref-tum") { options.ref_tum_path = value(); options.has_ref_tum = true; }
        else if (flag == "--warmup") options.warmup = parse_size(value(), flag);
        else if (flag == "--stride") {
            options.stride = parse_size(value(), flag);
            if (options.stride == 0) throw std::runtime_error("--stride 必须为正整数");
        } else if (flag == "--allow-constant-ref") options.allow_constant_ref = true;
        else if (flag == "--max-ref-gap-s") {
            options.max_ref_gap_s = parse_finite_double(value(), flag);
            if (!(options.max_ref_gap_s > 0.0)) throw std::runtime_error("--max-ref-gap-s 必须为正有限数");
        } else if (flag == "--allow-legacy-v1") options.allow_legacy_v1 = true;
        else throw std::runtime_error("未知命令行参数: " + flag);
    }
    if (options.stream_path.empty()) throw std::runtime_error("缺少必填参数 --stream");
    if (options.online_pose == options.has_ref_tum) {
        throw std::runtime_error("必须且只能指定 --online-pose 或 --ref-tum 之一");
    }
    return options;
}

struct Bucket {
    uint64_t common_matched = 0;
    double common_abs_sum_m = 0.0, common_sq_sum_m2 = 0.0;
    uint64_t lidar_probes = 0, lidar_matched = 0, far_joint_matches = 0;
    double abs_sum_m = 0.0, sq_sum_m2 = 0.0;
    uint64_t visual_probes = 0, visual_matched = 0;
    double visual_patch_rmse_sum = 0.0, visual_zncc_sum = 0.0, visual_pixel_sq_sum = 0.0;
    uint64_t visual_pixel_count = 0;
};

struct Arm {
    explicit Arm(AdaptiveMapMode mode) : map(mode) {}
    std::vector<double> residuals;
    RangeAdaptiveSurfaceMap map;
    std::array<Bucket, 3> buckets{};
    uint64_t frames_evaluated = 0, frames_ingested = 0;
    uint64_t far_joint_calls = 0, far_joint_successes = 0;
    double query_ms = 0.0, update_ms = 0.0;
};

// 输出单个距离桶 JSON；全距离桶由调用方聚合后同样经此输出。
void write_bucket(std::ostream &out, const Bucket &bucket, uint64_t multi_slot_surfaces,
                  uint64_t disputes, uint64_t archives, uint64_t verified) {
    const auto ratio = [](double numerator, double denominator) {
        return denominator > 0.0 ? 100.0 * numerator / denominator : 0.0;
    };
    const double mae = bucket.lidar_matched > 0
                           ? 1000.0 * bucket.abs_sum_m / bucket.lidar_matched : 0.0;
    const double rmse = bucket.lidar_matched > 0
                            ? 1000.0 * std::sqrt(bucket.sq_sum_m2 / bucket.lidar_matched) : 0.0;
    const double patch_rmse = bucket.visual_matched > 0
                                  ? bucket.visual_patch_rmse_sum / bucket.visual_matched : 0.0;
    const double pixel_rmse = bucket.visual_pixel_count > 0
                                  ? std::sqrt(bucket.visual_pixel_sq_sum /
                                              static_cast<double>(bucket.visual_pixel_count)) : 0.0;
    const double zncc =
        bucket.visual_matched > 0 ? bucket.visual_zncc_sum / bucket.visual_matched : 0.0;
    out << std::setprecision(9) << "{\"lidar_probes\":" << bucket.lidar_probes
        << ",\"lidar_matched\":" << bucket.lidar_matched
        << ",\"lidar_coverage_pct\":"
        << ratio(static_cast<double>(bucket.lidar_matched), static_cast<double>(bucket.lidar_probes))
        << ",\"lidar_mae_mm\":" << mae << ",\"lidar_rmse_mm\":" << rmse
        << ",\"common_lidar_matched\":" << bucket.common_matched
        << ",\"common_lidar_mae_mm\":"
        << (bucket.common_matched ? 1000.0 * bucket.common_abs_sum_m / bucket.common_matched : 0.0)
        << ",\"common_lidar_rmse_mm\":"
        << (bucket.common_matched ? 1000.0 * std::sqrt(bucket.common_sq_sum_m2 / bucket.common_matched) : 0.0)
        << ",\"far_joint_matches\":" << bucket.far_joint_matches
        << ",\"visual_probes\":" << bucket.visual_probes
        << ",\"visual_matched\":" << bucket.visual_matched
        << ",\"visual_coverage_pct\":"
        << ratio(static_cast<double>(bucket.visual_matched),
                 static_cast<double>(bucket.visual_probes))
        << ",\"visual_patch_rmse\":" << patch_rmse
        << ",\"visual_pixel_count\":" << bucket.visual_pixel_count
        << ",\"visual_pixel_rmse\":" << pixel_rmse
        << ",\"visual_mean_zncc\":" << zncc
        << ",\"multi_slot_surfaces\":" << multi_slot_surfaces
        << ",\"dispute_events\":" << disputes << ",\"archive_events\":" << archives
        << ",\"jitter_events\":" << (disputes + archives)
        << ",\"surfaces_ever_verified\":" << verified
        << ",\"jitter_rate_pct\":"
        << ratio(static_cast<double>(disputes + archives), static_cast<double>(verified)) << "}";
}

void write_arm(std::ostream &out, const Arm &arm, const std::string &pose_source, uint64_t baseline_needs_split) {
    const RangeAdaptiveMapStats stats = arm.map.stats();
    const double elimination = baseline_needs_split > 0
        ? 100.0 * (static_cast<double>(baseline_needs_split) - stats.needs_split_voxels) / baseline_needs_split : 0.0;
    auto add = [](Bucket &target, const Bucket &source) {
        target.common_matched += source.common_matched;
        target.common_abs_sum_m += source.common_abs_sum_m;
        target.common_sq_sum_m2 += source.common_sq_sum_m2;
        target.lidar_probes += source.lidar_probes;
        target.lidar_matched += source.lidar_matched;
        target.far_joint_matches += source.far_joint_matches;
        target.abs_sum_m += source.abs_sum_m;
        target.sq_sum_m2 += source.sq_sum_m2;
        target.visual_probes += source.visual_probes;
        target.visual_matched += source.visual_matched;
        target.visual_patch_rmse_sum += source.visual_patch_rmse_sum;
        target.visual_zncc_sum += source.visual_zncc_sum;
        target.visual_pixel_sq_sum += source.visual_pixel_sq_sum;
        target.visual_pixel_count += source.visual_pixel_count;
    };
    Bucket all;
    for (const auto &bucket : arm.buckets) add(all, bucket);
    out << "{\"mode\":\"" << adaptive_map_mode_name(arm.map.mode())
        << "\",\"pose_source\":\"" << pose_source << "\""
        << ",\"frames_evaluated\":" << arm.frames_evaluated
        << ",\"frames_ingested\":" << arm.frames_ingested << ",\"buckets\":{\"near\":";
    write_bucket(out, arm.buckets[0], stats.multi_slot_surfaces_by_bucket[0],
                 stats.dispute_events_by_bucket[0], stats.archive_events_by_bucket[0],
                 stats.surfaces_ever_verified_by_bucket[0]);
    out << ",\"mid\":";
    write_bucket(out, arm.buckets[1], stats.multi_slot_surfaces_by_bucket[1],
                 stats.dispute_events_by_bucket[1], stats.archive_events_by_bucket[1],
                 stats.surfaces_ever_verified_by_bucket[1]);
    out << ",\"far\":";
    write_bucket(out, arm.buckets[2], stats.multi_slot_surfaces_by_bucket[2],
                 stats.dispute_events_by_bucket[2], stats.archive_events_by_bucket[2],
                 stats.surfaces_ever_verified_by_bucket[2]);
    out << ",\"all\":";
    write_bucket(out, all, stats.multi_slot_surfaces, stats.dispute_events,
                 stats.archive_events, stats.surfaces_ever_verified);
    out << "},\"structural\":{\"split_events\":" << stats.split_events
        << ",\"merge_events\":" << stats.merge_events
        << ",\"weak_split_rollbacks\":" << stats.weak_split_rollbacks
        << ",\"texture_assisted_splits\":" << stats.texture_assisted_splits
        << ",\"far_joint_calls\":" << arm.far_joint_calls
        << ",\"far_joint_successes\":" << arm.far_joint_successes
        << ",\"far_joint_voxels\":" << stats.far_joint_voxels
        << ",\"needs_split_voxels\":" << stats.needs_split_voxels
        << ",\"needs_split_surfaces\":" << stats.needs_split_surfaces
        << ",\"needs_split_elimination_pct\":" << elimination
        << ",\"multi_slot_voxels\":" << stats.multi_slot_voxels
        << ",\"multi_slot_surfaces\":" << stats.multi_slot_surfaces
        << ",\"multi_slot_active_surfaces\":" << stats.multi_slot_active_surfaces
        << ",\"max_slots_used\":" << stats.max_slots_used
        << ",\"candidate\":" << stats.candidate << ",\"active\":" << stats.active
        << ",\"verified\":" << stats.verified << ",\"disputed\":" << stats.disputed
        << ",\"archived\":" << stats.archived
        << ",\"dispute_events\":" << stats.dispute_events
        << ",\"archive_events\":" << stats.archive_events
        << ",\"surfaces_ever_verified\":" << stats.surfaces_ever_verified
        << ",\"free_rays_tested\":" << stats.free_rays_tested
        << ",\"free_ray_passes\":" << stats.free_ray_passes << "},"
        << "\"timing_ms_per_frame\":{";
    const double query = arm.query_ms / static_cast<double>(std::max<uint64_t>(1, arm.frames_evaluated));
    const double update = arm.update_ms / static_cast<double>(std::max<uint64_t>(1, arm.frames_ingested));
    out << "\"query\":" << query << ",\"update\":" << update
        << ",\"total\":" << (query + update) << "}}";
}

} // 命名空间

int main(int argc, char **argv) {
    try {
        const Options options = parse_options(argc, argv);
        std::vector<TumPose> tum_poses;
        if (options.has_ref_tum) {
            tum_poses = load_tum_poses(options.ref_tum_path);
            if (options.allow_constant_ref && !reference_pose_is_almost_constant(tum_poses)) {
                throw std::runtime_error(
                    "--allow-constant-ref 仅允许几乎恒定的参考轨迹（位置差 <=1e-6 m 且旋转差 <=1e-6 rad）");
            }
        }
        Eigen::Vector3d lidar_origin_I = Eigen::Vector3d::Zero();
        const std::array<AdaptiveMapMode, 3> modes{AdaptiveMapMode::FixedGridBaseline,
                                                   AdaptiveMapMode::IntraVoxelMultiSlot,
                                                   AdaptiveMapMode::FullRangeAdaptive};
        std::vector<Arm> arms;
        arms.reserve(modes.size());
        for (AdaptiveMapMode mode : modes) arms.emplace_back(mode);
        ObservationFrameOrder validator;
        ObservationStreamReader reader(options.stream_path, options.allow_legacy_v1);
        ObservationFrameRecord frame;
        size_t frame_index = 0;
        while (reader.read_next(frame)) {
            validator.check(frame, SnapshotMetadata{});
            Eigen::Isometry3d T_W_I_eval = frame.T_W_I;
            if (options.has_ref_tum) {
                const double time_s = static_cast<double>(frame.stamp_ns) * 1e-9;
                validate_reference_pose_time(tum_poses, time_s, options.allow_constant_ref,
                                             options.max_ref_gap_s);
                T_W_I_eval = interpolate_tum_pose(tum_poses, time_s);
            }
            Eigen::Isometry3d T_C_W_eval = frame.T_C_W;
            if (options.has_ref_tum && frame.has_camera && frame.T_C_W.matrix().allFinite() &&
                frame.T_W_I.matrix().allFinite()) {
                const Eigen::Isometry3d T_C_I = frame.T_C_W * frame.T_W_I;
                T_C_W_eval = T_C_I * T_W_I_eval.inverse();
            }
            lidar_origin_I = lidar_origin_in_imu(frame, lidar_origin_I);
            const bool evaluate = frame_index >= options.warmup;
            for (Arm &arm : arms) {
                arm.residuals.assign(frame.lidar_points.size(), std::numeric_limits<double>::quiet_NaN());
                const auto query_start = std::chrono::steady_clock::now();
                if (evaluate) {
                    const size_t stride = options.stride;
                    for (size_t index = 0; index < frame.lidar_points.size(); index += stride) {
                        const auto &point = frame.lidar_points[index];
                        if (!point.is_static || !point.point_I.allFinite()) continue;
                        const Eigen::Vector3d point_W = T_W_I_eval * point.point_I;
                        if (!point_W.allFinite()) continue;
                        const double range_m = (point.point_I - lidar_origin_I).norm();
                        Bucket &bucket = arm.buckets[bucket_of_range(range_m, arm.map.config())];
                        const RangeAdaptiveLidarQuery query =
                            arm.map.predict_point(point_W, range_m);
                        ++bucket.lidar_probes;
                        if (query.far_joint_attempted) ++arm.far_joint_calls;
                        if (!query.matched) continue;
                        arm.residuals[index] = query.residual_m;
                        ++bucket.lidar_matched;
                        bucket.abs_sum_m += std::abs(query.residual_m);
                        bucket.sq_sum_m2 += query.residual_m * query.residual_m;
                        if (query.far_joint) {
                            ++bucket.far_joint_matches;
                            ++arm.far_joint_successes;
                        }
                    }
                    const auto probes =
                        arm.map.collect_visual_probes(frame, T_C_W_eval, T_W_I_eval);
                    for (const auto &probe : probes) {
                        Bucket &bucket = arm.buckets[bucket_of_range(probe.range_m, arm.map.config())];
                        ++bucket.visual_probes;
                        const VisualPatchReprojection result = reproject_visual_patch(
                            probe.reference, probe.center_W, probe.normal_W, frame, T_C_W_eval);
                        if (!result.valid) continue;
                        ++bucket.visual_matched;
                        bucket.visual_patch_rmse_sum += result.patch_rmse;
                        bucket.visual_zncc_sum += result.zncc;
                        bucket.visual_pixel_sq_sum += result.residual_sq_sum;
                        bucket.visual_pixel_count += result.pixel_count;
                    }
                    ++arm.frames_evaluated;
                }
                const auto query_end = std::chrono::steady_clock::now();
                if (!arm.map.ingest_frame(frame, T_W_I_eval, T_C_W_eval, options.has_ref_tum)) {
                    throw std::invalid_argument(kFrameRejected);
                }
                const auto update_end = std::chrono::steady_clock::now();
                if (evaluate) arm.query_ms +=
                    std::chrono::duration<double, std::milli>(query_end - query_start).count();
                arm.update_ms +=
                    std::chrono::duration<double, std::milli>(update_end - query_end).count();
                ++arm.frames_ingested;
            }
            // 同一原始下标在三臂均命中才计入交集。只读已冻结的查询结果，不回写地图或匹配决策。
            if (evaluate) {
                for (size_t i = 0; i < frame.lidar_points.size(); i += options.stride) {
                    if (!std::all_of(arms.begin(), arms.end(), [i](const Arm &arm) {
                            return std::isfinite(arm.residuals[i]);
                        })) continue;
                    const double range = (frame.lidar_points[i].point_I - lidar_origin_I).norm();
                    const size_t bin = bucket_of_range(range, arms.front().map.config());
                    for (auto &arm : arms) {
                        const double residual = arm.residuals[i];
                        auto &bucket = arm.buckets[bin];
                        ++bucket.common_matched;
                        bucket.common_abs_sum_m += std::abs(residual);
                        bucket.common_sq_sum_m2 += residual * residual;
                    }
                }
            }
            ++frame_index;
        }
        const std::string pose_source = options.has_ref_tum ? "ref_pose" : "online_pose";
        std::ostringstream out;
        out << "{\"schema\":\"range-adaptive-surfaces-eval/v1\""
            << ",\"pose_source\":\"" << pose_source << "\""
            << ",\"stream\":" << std::quoted(options.stream_path)
            << ",\"warmup\":" << options.warmup << ",\"stride\":" << options.stride
            << ",\"allow_legacy_v1\":" << (options.allow_legacy_v1 ? "true" : "false")
            << ",\"modes\":{";
        for (size_t i = 0; i < arms.size(); ++i) {
            if (i > 0) out << ",";
            out << "\"" << adaptive_map_mode_name(arms[i].map.mode()) << "\":";
            write_arm(out, arms[i], pose_source, arms[0].map.stats().needs_split_voxels);
        }
        out << "}}";
        std::cout << out.str() << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "评测失败：" << error.what() << '\n';
        return 1;
    }
}
