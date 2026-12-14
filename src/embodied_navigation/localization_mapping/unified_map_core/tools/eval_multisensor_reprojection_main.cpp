#include "embodied_navigation/unified_map_core/multisensor_reprojector.hpp"
#include "prediction_cli.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace embodied_navigation::unified_map;
using namespace embodied_navigation::unified_map::prediction_cli;

struct CombinationResult {
    std::string pose_key, filter_key, mode_key;
    MultisensorReprojectionMetrics metrics;
    double wall_ms = 0.0;
};

std::vector<std::string> split_list(const std::string &text, const std::string &name) {
    std::vector<std::string> items;
    size_t start = 0;
    while (true) {
        const size_t comma = text.find(',', start);
        const std::string token = text.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        const size_t first = token.find_first_not_of(" \t"), last = token.find_last_not_of(" \t");
        if (first == std::string::npos) throw std::runtime_error(name + " 列表包含空项");
        items.push_back(token.substr(first, last - first + 1));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return items;
}

// 解析逗号分隔枚举列表：all 表示全选，未知取值抛出中文错误。
void parse_enum_list(const std::string &text, const std::string &flag,
                     const std::vector<std::pair<std::string, std::string>> &names, bool &first,
                     bool &second) {
    first = second = false;
    for (const auto &item : split_list(text, flag)) {
        if (item == "all") { first = second = true; continue; }
        bool matched = false;
        for (size_t k = 0; k < names.size(); ++k) {
            if (item == names[k].first || (!names[k].second.empty() && item == names[k].second)) {
                (k == 0 ? first : second) = true; matched = true; break;
            }
        }
        if (!matched) throw std::runtime_error("非法的 " + flag + " 取值: " + item);
    }
}

struct Options : CommonOptions {
    // 两种位姿、两种过滤方式和两种预测模式共八种组合，未提供参考轨迹时只评测在线位姿。
    bool mode_same_voxel = true, mode_predictive = true;
    bool filter_verified_or_active = true, filter_verified_only = true;
    bool pose_online = true, pose_ref = true;

    void parse_specific(const std::string &flag, const OptionValue &value) {
        if (flag == "--modes") {
            parse_enum_list(value(), flag, {{"same_voxel_nearest", "same_voxel"},
                                           {"predictive_occlusion_dda", "predictive"}},
                            mode_same_voxel, mode_predictive);
        } else if (flag == "--filters") {
            parse_enum_list(value(), flag, {{"verified_or_active", ""}, {"verified_only", ""}},
                            filter_verified_or_active, filter_verified_only);
        } else if (flag == "--poses") {
            parse_enum_list(value(), flag, {{"online_pose", ""}, {"ref_pose", ""}},
                            pose_online, pose_ref);
        } else {
            throw std::runtime_error("未知命令行参数: " + flag);
        }
    }
};

std::string json_string(const std::string &text) {
    std::ostringstream out;
    out << '"';
    for (const unsigned char c : text) {
        if (c == '"' || c == '\\') out << '\\' << static_cast<char>(c);
        else if (c == '\n') out << "\\n";
        else if (c == '\r') out << "\\r";
        else if (c == '\t') out << "\\t";
        else if (c < 0x20) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c) << std::dec << std::setfill(' ');
        else out << static_cast<char>(c);
    }
    out << '"';
    return out.str();
}

std::string config_to_json(const MultisensorReprojectionConfig &c) {
    const auto n = [](double v) { return std::isfinite(v) ? v : 0.0; };
    const auto b = [](bool v) { return v ? "true" : "false"; };
    std::ostringstream out;
    out << std::setprecision(9) << "{\"warmup_frames\":" << c.warmup_frames << ",\"lidar_holdout_stride\":" << c.lidar_holdout_stride
        << ",\"max_visual_probes_per_frame\":" << c.max_visual_probes_per_frame
        << ",\"min_hit_range_m\":" << n(c.min_hit_range_m) << ",\"max_predict_range_m\":" << n(c.max_predict_range_m)
        << ",\"min_cos_inc\":" << n(c.min_cos_inc) << ",\"occlusion_margin_m\":" << n(c.occlusion_margin_m)
        << ",\"support_envelope_sigma\":" << n(c.support_envelope_sigma) << ",\"lidar_sigma_floor_m\":" << n(c.lidar_sigma_floor_m)
        << ",\"visual_sigma_floor\":" << n(c.visual_sigma_floor) << ",\"normal_neighborhood_radius_m\":" << n(c.normal_config.neighborhood_radius_m)
        << ",\"normal_min_neighbors\":" << c.normal_config.min_neighbors << ",\"normal_max_planarity_ratio\":" << n(c.normal_config.max_planarity_ratio)
        << ",\"unmatched_probe_penalty\":" << n(c.unmatched_probe_penalty) << ",\"occluded_probe_penalty\":" << n(c.occluded_probe_penalty)
        << ",\"lidar_occlusion_loss\":\"capped_range_nis\",\"visual_occlusion_loss\":\"truth_checked\""
        << ",\"include_occluded_probes_in_joint_loss\":" << b(c.include_occluded_probes_in_joint_loss)
        << ",\"max_surfaces\":" << c.ledger_config.map_config.max_surfaces << ",\"retain_radius_m\":" << n(c.ledger_config.map_config.retain_radius_m)
        << ",\"allow_legacy_v1\":" << b(c.allow_legacy_v1) << "}";
    return out.str();
}

std::string metrics_to_json(const CombinationResult &r, const MultisensorReprojectionConfig &c) {
    const auto &m = r.metrics;
    const auto &lc = m.final_lifecycle;
    const auto n = [](double v) { return std::isfinite(v) ? v : 0.0; };
    const auto b = [](bool v) { return v ? "true" : "false"; };
    std::ostringstream out;
    out << std::setprecision(17) << "{\"match_mode\":" << json_string(r.mode_key) << ",\"filter_mode\":" << json_string(r.filter_key) << ",\"pose_source\":" << json_string(r.pose_key);
    const auto u = [&](const char *k, size_t v) { out << ",\"" << k << "\":" << v; };
    const auto f = [&](const char *k, double v) { out << ",\"" << k << "\":" << n(v); };
    u("frames_evaluated", m.frames_evaluated); u("frames_ingested", m.frames_ingested); f("mean_predict_ms_per_frame", m.mean_predict_ms_per_frame); f("predict_wall_ms", r.wall_ms);
    out << ",\"lidar\":{\"total_probes\":" << m.lidar_total_probes;
    u("visible_hits", m.lidar_visible_hits); u("occluded", m.lidar_occluded); u("unmapped", m.lidar_unmapped);
    f("coverage_pct", m.lidar_coverage_pct); f("explained_pct", m.lidar_explained_pct); f("mae_m", m.lidar_mae_m); f("bias_m", m.lidar_bias_m); f("rmse_m", m.lidar_rmse_m); f("nis_mean", m.lidar_nis_mean);
    u("same_surface_hits", m.lidar_same_surface_hits); f("same_surface_mae_m", m.lidar_same_surface_mae_m); f("same_surface_rmse_m", m.lidar_same_surface_rmse_m); f("same_surface_nis_mean", m.lidar_same_surface_nis_mean);
    u("cross_surface_hits", m.lidar_cross_surface_hits); f("cross_surface_mae_m", m.lidar_cross_surface_mae_m); f("cross_surface_rmse_m", m.lidar_cross_surface_rmse_m); f("cross_surface_nis_mean", m.lidar_cross_surface_nis_mean);
    u("normal_residual_count", m.normal_residual_count); f("normal_residual_mean", m.normal_residual_mean); f("normal_residual_p95", m.normal_residual_p95);
    out << "},\"visual\":{\"total_probes\":" << m.visual_total_probes;
    u("visible_matched", m.visual_visible_matched); u("occluded", m.visual_occluded); u("unmatched", m.visual_unmatched);
    f("coverage_pct", m.visual_coverage_pct); f("photometric_rmse", m.visual_photometric_rmse); f("pixel_rmse", m.visual_pixel_rmse); f("mean_zncc", m.visual_mean_zncc); f("nis_mean", m.visual_nis_mean); f("predicted_depth_mean_m", m.visual_predicted_depth_mean_m);
    u("occlusion_intercepted", m.occlusion_intercepted); f("occlusion_intercept_pct", m.occlusion_intercept_pct); u("occlusion_truth_total", m.occlusion_truth_total); u("occlusion_truth_occluded", m.occlusion_truth_occluded);
    u("occlusion_true_positive", m.occlusion_true_positive); u("occlusion_false_positive", m.occlusion_false_positive); u("occlusion_false_negative", m.occlusion_false_negative);
    f("occlusion_accuracy_pct", m.occlusion_accuracy_pct); f("occlusion_recall_pct", m.occlusion_recall_pct); f("occlusion_precision_pct", m.occlusion_precision_pct);
    out << "},\"joint\":{\"scorable\":" << b(m.scorable); f("e_prediction_joint", m.e_prediction_joint);
    u("probe_count", m.joint_probe_count);
    f("lidar_loss_sum", m.lidar_loss_sum);
    f("lidar_occluded_loss_sum", m.lidar_occluded_loss_sum);
    f("visual_loss_sum", m.visual_loss_sum);
    f("diagnostic_zero_cost_joint", m.diagnostic_zero_cost_joint);
    f("unmatched_penalty", c.unmatched_probe_penalty); f("occluded_penalty", c.occluded_probe_penalty);
    out << ",\"include_occluded_probes_in_joint_loss\":" << b(c.include_occluded_probes_in_joint_loss) << "},\"final_lifecycle\":{\"keyframes\":" << lc.keyframes;
    u("candidate", lc.candidate); u("active", lc.active); u("verified", lc.verified); u("disputed", lc.disputed); u("archived", lc.archived);
    out << "}}"; return out.str();
}

// 按固定顺序（online_pose 先于 ref_pose、verified_or_active 先于 verified_only、same_voxel_nearest 先于
// predictive_occlusion_dda）逐个独立构造评测器并运行，返回已选组合的结果列表。
std::vector<CombinationResult> run_combinations(const Options &o, const MultisensorReprojectionConfig &base,
                                                const ReferencePoseProvider *ref_provider) {
    std::vector<CombinationResult> results;
    const bool pose_enabled[2] = {o.pose_online, o.pose_ref && o.has_ref_tum};
    const char *pose_keys[2] = {"online_pose", "ref_pose"};
    const bool filter_enabled[2] = {o.filter_verified_or_active, o.filter_verified_only};
    const char *filter_keys[2] = {"verified_or_active", "verified_only"};
    const bool mode_enabled[2] = {o.mode_same_voxel, o.mode_predictive};
    const char *mode_keys[2] = {"same_voxel_nearest", "predictive_occlusion_dda"};
    for (int pi = 0; pi < 2; ++pi) {
        if (!pose_enabled[pi]) continue;
        for (int fi = 0; fi < 2; ++fi) {
            if (!filter_enabled[fi]) continue;
            for (int mi = 0; mi < 2; ++mi) {
                if (!mode_enabled[mi]) continue;
                MultisensorReprojectionConfig cfg = base;
                cfg.filter_mode = fi == 0 ? SurfaceFilterMode::VerifiedOrActive : SurfaceFilterMode::VerifiedOnly;
                cfg.match_mode = mi == 0 ? ReprojectionMatchMode::SameVoxelNearest : ReprojectionMatchMode::PredictiveOcclusionDDA;
                const MultisensorReprojectionEvaluator evaluator(cfg);
                const auto start = std::chrono::steady_clock::now();
                MultisensorReprojectionMetrics metrics;
                if (pi == 1) {
                    metrics = evaluator.evaluate_stream_file(o.stream_path, *ref_provider, nullptr, o.allow_legacy_v1);
                } else {
                    metrics = evaluator.evaluate_stream_file(o.stream_path, static_cast<const std::vector<Eigen::Isometry3d> *>(nullptr), nullptr, o.allow_legacy_v1);
                }
                const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                results.push_back(CombinationResult{pose_keys[pi], filter_keys[fi], mode_keys[mi], metrics, wall_ms});
            }
        }
    }
    return results;
}

} // 匿名命名空间

int main(int argc, char **argv) {
    try {
        const Options options = parse_options<Options>(argc, argv);
        // 参考轨迹加载与常量参考校验先于所有组合评测，耗时不计入 predict_wall_ms。
        const auto ref_provider = make_reference_pose_provider(options);
        MultisensorReprojectionConfig base_config;
        // 离线因果预测不调用 apply_pose_deltas，关闭原始点存储以显著降低评测内存占用。
        base_config.ledger_config.map_config.store_raw_points = false;
        base_config.ledger_config.map_config.max_surfaces = options.max_surfaces;
        base_config.ledger_config.map_config.retain_radius_m = options.retain_radius_m;
        base_config.warmup_frames = options.warmup; base_config.lidar_holdout_stride = options.stride;
        base_config.allow_legacy_v1 = options.allow_legacy_v1;
        const std::vector<CombinationResult> results = run_combinations(options, base_config, &ref_provider);
        std::ostringstream out;
        out << "{\"schema\":\"multisensor_reprojection.v1\",\"stream_path\":" << json_string(options.stream_path)
            << ",\"has_ref_tum\":" << (options.has_ref_tum ? "true" : "false")
            << ",\"reference_pose_source\":" << (options.has_ref_tum ? json_string(options.ref_tum_path) : std::string("null"))
            << ",\"config\":" << config_to_json(base_config) << ",\"results\":{";
        bool first_pose = true;
        for (size_t i = 0; i < results.size();) {
            const std::string &pose_key = results[i].pose_key;
            out << (first_pose ? "" : ",") << json_string(pose_key) << ":{";
            first_pose = false;
            bool first_filter = true;
            while (i < results.size() && results[i].pose_key == pose_key) {
                const std::string &filter_key = results[i].filter_key;
                out << (first_filter ? "" : ",") << json_string(filter_key) << ":{";
                first_filter = false;
                bool first_mode = true;
                while (i < results.size() && results[i].pose_key == pose_key && results[i].filter_key == filter_key) {
                    out << (first_mode ? "" : ",") << json_string(results[i].mode_key) << ":" << metrics_to_json(results[i], base_config);
                    first_mode = false;
                    ++i;
                }
                out << "}";
            }
            out << "}";
        }
        out << "}}";
        std::cout << out.str() << '\n'; return 0;
    } catch (const std::exception &error) {
        std::cerr << "评测失败：" << error.what() << '\n';
        return 1;
    }
}
