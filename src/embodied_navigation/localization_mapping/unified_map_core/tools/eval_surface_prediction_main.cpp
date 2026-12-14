#include "embodied_navigation/unified_map_core/prediction_evaluator.hpp"
#include "prediction_cli.hpp"

#include <Eigen/Geometry>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using embodied_navigation::unified_map::PredictionEvalConfig;
using embodied_navigation::unified_map::PredictionEvalMetrics;
using embodied_navigation::unified_map::HeldOutPredictionEvaluator;
using embodied_navigation::unified_map::SurfaceFilterMode;
using namespace embodied_navigation::unified_map::prediction_cli;

struct Options : CommonOptions {
    SurfaceFilterMode filter_mode = SurfaceFilterMode::VerifiedOrActive;

    void parse_specific(const std::string &flag, const OptionValue &require_value) {
        if (flag != "--filter") throw std::runtime_error("未知命令行参数: " + flag);
        const std::string value = require_value();
        if (value == "verified_only") {
            filter_mode = SurfaceFilterMode::VerifiedOnly;
        } else if (value == "verified_or_active") {
            filter_mode = SurfaceFilterMode::VerifiedOrActive;
        } else {
            throw std::runtime_error("未知的过滤模式: " + value);
        }
    }
};

std::string metrics_to_json(const PredictionEvalMetrics &metrics) {
    const auto &lifecycle = metrics.final_lifecycle;
    std::ostringstream out;
    out << std::setprecision(9);
    out << "{"
        << "\"frames_evaluated\":" << metrics.frames_evaluated
        << ",\"frames_ingested\":" << metrics.frames_ingested
        << ",\"lidar_total_probes\":" << metrics.lidar_total_probes
        << ",\"lidar_matched_probes\":" << metrics.lidar_matched_probes
        << ",\"lidar_coverage_pct\":" << metrics.lidar_coverage_pct
        << ",\"lidar_mae_m\":" << metrics.lidar_mae_m
        << ",\"lidar_rmse_m\":" << metrics.lidar_rmse_m
        << ",\"lidar_nis_mean\":" << metrics.lidar_nis_mean
        << ",\"visual_total_probes\":" << metrics.visual_total_probes
        << ",\"visual_matched_probes\":" << metrics.visual_matched_probes
        << ",\"visual_coverage_pct\":" << metrics.visual_coverage_pct
        << ",\"visual_photometric_rmse\":" << metrics.visual_photometric_rmse
        << ",\"visual_pixel_rmse\":" << metrics.visual_pixel_rmse
        << ",\"visual_mean_zncc\":" << metrics.visual_mean_zncc
        << ",\"visual_nis_mean\":" << metrics.visual_nis_mean
        << ",\"visual_tracks_evaluated\":" << metrics.visual_tracks_evaluated
        << ",\"visual_tracks_cross_voxel\":" << metrics.visual_tracks_cross_voxel
        << ",\"visual_reassociation_cross_voxel_pct\":"
        << metrics.visual_reassociation_cross_voxel_pct
        << ",\"scorable\":" << (metrics.scorable ? "true" : "false")
        << ",\"e_prediction_joint\":";
    if (metrics.scorable) {
        out << metrics.e_prediction_joint;
    } else {
        out << "null";
    }
    out << ",\"final_lifecycle\":{"
        << "\"keyframes\":" << lifecycle.keyframes
        << ",\"candidate\":" << lifecycle.candidate
        << ",\"active\":" << lifecycle.active
        << ",\"verified\":" << lifecycle.verified
        << ",\"disputed\":" << lifecycle.disputed
        << ",\"archived\":" << lifecycle.archived
        << "}}";
    return out.str();
}

} // 命名空间

int main(int argc, char **argv) {
    try {
        const Options options = parse_options<Options>(argc, argv);
        PredictionEvalConfig config;
        // 离线因果预测不调用 apply_pose_deltas，关闭原始点存储以显著降低评测内存占用。
        config.ledger_config.map_config.store_raw_points = false;
        config.ledger_config.map_config.max_surfaces = options.max_surfaces;
        config.ledger_config.map_config.retain_radius_m = options.retain_radius_m;
        config.filter_mode = options.filter_mode;
        config.warmup_frames = options.warmup;
        config.lidar_holdout_stride = options.stride;
        config.allow_legacy_v1 = options.allow_legacy_v1;
        const HeldOutPredictionEvaluator evaluator(config);
        PredictionEvalMetrics metrics;
        if (options.has_ref_tum) {
            const auto provider = make_reference_pose_provider(options);
            metrics = evaluator.evaluate_stream_file(options.stream_path, provider, nullptr,
                                                     options.allow_legacy_v1);
        } else {
            metrics = evaluator.evaluate_stream_file(
                options.stream_path,
                static_cast<const std::vector<Eigen::Isometry3d> *>(nullptr), nullptr,
                options.allow_legacy_v1);
        }
        std::cout << metrics_to_json(metrics) << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "评测失败：" << error.what() << '\n';
        return 1;
    }
}
