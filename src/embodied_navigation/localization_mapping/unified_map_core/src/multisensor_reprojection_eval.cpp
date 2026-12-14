#include "embodied_navigation/unified_map_core/multisensor_reprojector.hpp"

#include "prediction_geometry.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <utility>

namespace embodied_navigation::unified_map {
namespace {

// 流级指标累加器：逐帧汇总探针预测明细并生成最终指标。
struct MetricsAccumulator {
    explicit MetricsAccumulator(const MultisensorReprojectionConfig &config_in)
        : config(config_in) {}

    const MultisensorReprojectionConfig &config;
    std::array<size_t, 201> normal_histogram{};
    double predict_ms_sum = 0.0;
    size_t lidar_total = 0, lidar_visible = 0, lidar_occluded = 0, lidar_unmapped = 0;
    double lidar_abs_sum = 0.0, lidar_sq_sum = 0.0, lidar_bias_sum = 0.0, lidar_nis_sum = 0.0;
    size_t same_surface_hits = 0, cross_surface_hits = 0;
    double same_surface_abs_sum = 0.0, same_surface_sq_sum = 0.0, same_surface_nis_sum = 0.0;
    double cross_surface_abs_sum = 0.0, cross_surface_sq_sum = 0.0, cross_surface_nis_sum = 0.0;
    size_t normal_count = 0;
    double normal_sum = 0.0;
    size_t visual_total = 0, visual_matched = 0, visual_occluded = 0, visual_unmatched = 0;
    double visual_rmse_sum = 0.0, visual_zncc_sum = 0.0, visual_nis_sum = 0.0;
    double visual_pixel_sq_sum = 0.0, visual_depth_sum = 0.0;
    size_t visual_pixel_count = 0;
    size_t truth_total = 0, truth_occluded = 0, true_positive = 0, false_positive = 0, false_negative = 0;
    double lidar_loss_sum = 0.0, lidar_occluded_loss_sum = 0.0, visual_loss_sum = 0.0;
    double zero_cost_sum = 0.0;
    size_t scored_frames = 0;

    // 累加单帧预测；耗时为该帧预测、法向估计及合成真值的合计墙钟（毫秒）。
    void add_frame(const MultisensorFramePrediction &prediction, double predict_ms) {
        ++scored_frames;
        predict_ms_sum += predict_ms;
        const double unmatched_penalty = std::max(0.0, config.unmatched_probe_penalty);
        const double occluded_penalty = std::max(0.0, config.occluded_probe_penalty);
        for (const auto &probe : prediction.lidar_probes) {
            ++lidar_total;
            // 首命中与实测回波的冲突仍是测距误差，不能靠改成遮挡标签免罚。
            const double loss = probe.status == LidarPredictionStatus::Unmapped
                                    ? unmatched_penalty : std::min(probe.nis, unmatched_penalty);
            lidar_loss_sum += loss;
            if (probe.status == LidarPredictionStatus::Occluded) {
                ++lidar_occluded;
                lidar_occluded_loss_sum += loss;
                continue;
            }
            zero_cost_sum += loss;
            if (probe.status == LidarPredictionStatus::VisibleHit) {
                ++lidar_visible;
                lidar_abs_sum += std::abs(probe.residual_m);
                lidar_sq_sum += probe.residual_m * probe.residual_m;
                lidar_bias_sum += probe.residual_m;
                lidar_nis_sum += probe.nis;
                if (probe.predicted_surface_id == probe.observed_surface_id) {
                    ++same_surface_hits;
                    same_surface_abs_sum += std::abs(probe.residual_m);
                    same_surface_sq_sum += probe.residual_m * probe.residual_m;
                    same_surface_nis_sum += probe.nis;
                } else {
                    ++cross_surface_hits;
                    cross_surface_abs_sum += std::abs(probe.residual_m);
                    cross_surface_sq_sum += probe.residual_m * probe.residual_m;
                    cross_surface_nis_sum += probe.nis;
                }
                if (probe.has_normal_residual) {
                    const double residual = std::clamp(probe.normal_residual, 0.0, 1.0);
                    ++normal_count;
                    normal_sum += residual;
                    const size_t bin =
                        std::min(normal_histogram.size() - 1,
                                 static_cast<size_t>(residual * normal_histogram.size()));
                    ++normal_histogram[bin];
                }
            } else {
                ++lidar_unmapped;
            }
        }
        for (const auto &probe : prediction.visual_probes) {
            ++visual_total;
            const bool predicted_occluded = probe.status == VisualPredictionStatus::Occluded;
            // 仅真值实际完成计算的探针进入遮挡混淆矩阵，避免把未知真值默认当成可见。
            if (probe.truth_available) {
                ++truth_total;
                if (probe.truth_occluded) {
                    ++truth_occluded;
                    if (predicted_occluded) {
                        ++true_positive;
                    } else {
                        ++false_negative;
                    }
                } else if (predicted_occluded) {
                    ++false_positive;
                }
            }
            // 真值只参与事后评分。误拦、漏拦或无真值均不允许用零代价替代采样。
            const bool matched = probe.status == VisualPredictionStatus::VisibleMatched;
            const double sample_loss = matched ? std::min(probe.nis, unmatched_penalty)
                                               : unmatched_penalty;
            if (predicted_occluded) {
                ++visual_occluded;
                visual_loss_sum += probe.truth_available && probe.truth_occluded
                                       ? occluded_penalty : unmatched_penalty;
                continue;
            }
            zero_cost_sum += sample_loss;
            visual_loss_sum += probe.truth_available && !probe.truth_occluded
                                   ? sample_loss : unmatched_penalty;
            if (matched) {
                ++visual_matched;
                visual_rmse_sum += probe.photometric_rmse;
                visual_zncc_sum += probe.zncc;
                visual_nis_sum += probe.nis;
                visual_pixel_sq_sum += probe.pixel_residual_sq_sum;
                visual_pixel_count += probe.pixel_count;
                visual_depth_sum += probe.reference_distance_m;
            } else {
                ++visual_unmatched;
            }
        }
    }

    // 由累计量生成最终指标；无样本项保持 0，不产生 NaN/Inf。
    MultisensorReprojectionMetrics finalize(const PredictionEvalMetrics &base,
                                            bool ref_pose) const {
        MultisensorReprojectionMetrics metrics;
        metrics.match_mode = config.match_mode;
        metrics.filter_mode = config.filter_mode;
        metrics.ref_pose = ref_pose;
        metrics.frames_evaluated = scored_frames;
        metrics.frames_ingested = base.frames_ingested;
        metrics.final_lifecycle = base.final_lifecycle;
        metrics.mean_predict_ms_per_frame =
            scored_frames > 0
                ? predict_ms_sum / static_cast<double>(scored_frames)
                : 0.0;
        metrics.lidar_total_probes = lidar_total;
        metrics.lidar_visible_hits = lidar_visible;
        metrics.lidar_occluded = lidar_occluded;
        metrics.lidar_unmapped = lidar_unmapped;
        if (lidar_total > 0) {
            metrics.lidar_coverage_pct =
                100.0 * static_cast<double>(lidar_visible) / static_cast<double>(lidar_total);
            metrics.lidar_explained_pct = 100.0 * static_cast<double>(lidar_visible + lidar_occluded) /
                                          static_cast<double>(lidar_total);
        }
        if (lidar_visible > 0) {
            const double count = static_cast<double>(lidar_visible);
            metrics.lidar_mae_m = lidar_abs_sum / count;
            metrics.lidar_bias_m = lidar_bias_sum / count;
            metrics.lidar_rmse_m = std::sqrt(lidar_sq_sum / count);
            metrics.lidar_nis_mean = lidar_nis_sum / count;
        }
        metrics.lidar_same_surface_hits = same_surface_hits;
        if (same_surface_hits > 0) {
            const double count = static_cast<double>(same_surface_hits);
            metrics.lidar_same_surface_mae_m = same_surface_abs_sum / count;
            metrics.lidar_same_surface_rmse_m = std::sqrt(same_surface_sq_sum / count);
            metrics.lidar_same_surface_nis_mean = same_surface_nis_sum / count;
        }
        metrics.lidar_cross_surface_hits = cross_surface_hits;
        if (cross_surface_hits > 0) {
            const double count = static_cast<double>(cross_surface_hits);
            metrics.lidar_cross_surface_mae_m = cross_surface_abs_sum / count;
            metrics.lidar_cross_surface_rmse_m = std::sqrt(cross_surface_sq_sum / count);
            metrics.lidar_cross_surface_nis_mean = cross_surface_nis_sum / count;
        }
        if (normal_count > 0) {
            metrics.normal_residual_count = normal_count;
            metrics.normal_residual_mean = normal_sum / static_cast<double>(normal_count);
            const double target = 0.95 * static_cast<double>(normal_count);
            size_t cumulative = 0;
            for (size_t bin = 0; bin < normal_histogram.size(); ++bin) {
                cumulative += normal_histogram[bin];
                if (static_cast<double>(cumulative) >= target) {
                    metrics.normal_residual_p95 =
                        static_cast<double>(bin + 1) / static_cast<double>(normal_histogram.size());
                    break;
                }
            }
        }
        metrics.visual_total_probes = visual_total;
        metrics.visual_visible_matched = visual_matched;
        metrics.visual_occluded = visual_occluded;
        metrics.visual_unmatched = visual_unmatched;
        if (visual_total > 0) {
            metrics.visual_coverage_pct =
                100.0 * static_cast<double>(visual_matched) / static_cast<double>(visual_total);
            metrics.occlusion_intercept_pct =
                100.0 * static_cast<double>(visual_occluded) / static_cast<double>(visual_total);
            metrics.occlusion_recall_pct =
                truth_occluded > 0 ? 100.0 * static_cast<double>(true_positive) /
                                         static_cast<double>(truth_occluded)
                                   : 0.0;
            metrics.occlusion_precision_pct =
                (true_positive + false_positive) > 0
                    ? 100.0 * static_cast<double>(true_positive) /
                          static_cast<double>(true_positive + false_positive)
                    : 0.0;
        }
        metrics.occlusion_truth_total = truth_total;
        metrics.occlusion_truth_occluded = truth_occluded;
        metrics.occlusion_true_positive = true_positive;
        metrics.occlusion_false_positive = false_positive;
        metrics.occlusion_false_negative = false_negative;
        if (truth_total > 0) {
            const size_t true_negative = truth_total - truth_occluded - false_positive;
            metrics.occlusion_accuracy_pct = 100.0 * static_cast<double>(true_positive + true_negative) /
                                             static_cast<double>(truth_total);
        }
        metrics.occlusion_intercepted = visual_occluded;
        if (visual_matched > 0) {
            const double count = static_cast<double>(visual_matched);
            metrics.visual_photometric_rmse = visual_rmse_sum / count;
            metrics.visual_mean_zncc = visual_zncc_sum / count;
            metrics.visual_nis_mean = visual_nis_sum / count;
            metrics.visual_predicted_depth_mean_m = visual_depth_sum / count;
        }
        if (visual_pixel_count > 0) {
            metrics.visual_pixel_rmse =
                std::sqrt(visual_pixel_sq_sum / static_cast<double>(visual_pixel_count));
        }
        metrics.joint_probe_count = lidar_total + visual_total;
        metrics.lidar_loss_sum = lidar_loss_sum;
        metrics.lidar_occluded_loss_sum = lidar_occluded_loss_sum;
        metrics.visual_loss_sum = visual_loss_sum;
        metrics.scorable = metrics.joint_probe_count > 0;
        if (metrics.scorable) {
            const double count = static_cast<double>(metrics.joint_probe_count);
            metrics.e_prediction_joint = (lidar_loss_sum + visual_loss_sum) / count;
            metrics.diagnostic_zero_cost_joint = zero_cost_sum / count;
        }
        return metrics;
    }
};

// 组装并运行严格因果评测：Stage1 评测器负责入账、参考位姿与校验，回调在入账前做预测。
template <typename EvaluateFunction>
MultisensorReprojectionMetrics run_causal_evaluation(
    const MultisensorReprojectionConfig &config, bool ref_pose, EvaluateFunction &&evaluate) {
    PredictionEvalConfig base_config;
    base_config.ledger_config = config.ledger_config;
    base_config.filter_mode = config.filter_mode;
    // 预热帧也可能携带唯一的正射线外参。回调从首帧开始，计分仍在预热结束后开始。
    base_config.warmup_frames = 0;
    size_t frame_index = 0;
    std::optional<Eigen::Vector3d> origin_I;
    base_config.lidar_holdout_stride = config.lidar_holdout_stride;
    base_config.allow_legacy_v1 = config.allow_legacy_v1;
    base_config.run_builtin_probes = false;
    MultisensorFramePredictor predictor(config);
    MetricsAccumulator accumulator(config);
    base_config.frame_probe_callback =
        [&](const UnifiedSurfaceLedger &ledger, const ObservationFrameRecord &frame,
            const Eigen::Isometry3d &T_W_I_eval, const Eigen::Isometry3d &T_C_W_eval) {
            if (!origin_I) origin_I = prediction_geometry::lidar_origin_I(frame);
            if (frame_index++ < config.warmup_frames) return;
            const auto start = std::chrono::steady_clock::now();
            const MultisensorFramePrediction prediction =
                predictor.predict(ledger, frame, T_W_I_eval, T_C_W_eval, origin_I);
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - start)
                                          .count();
            accumulator.add_frame(prediction, elapsed_ms);
        };
    HeldOutPredictionEvaluator evaluator(base_config);
    const auto wall_start = std::chrono::steady_clock::now();
    const PredictionEvalMetrics base = evaluate(evaluator);
    const double wall_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - wall_start)
                               .count();
    MultisensorReprojectionMetrics metrics = accumulator.finalize(base, ref_pose);
    metrics.predict_wall_ms = wall_ms;
    return metrics;
}

} // 命名空间

MultisensorReprojectionEvaluator::MultisensorReprojectionEvaluator(
    MultisensorReprojectionConfig config)
    : config_(std::move(config)) {}

MultisensorReprojectionMetrics MultisensorReprojectionEvaluator::evaluate_stream(
    const std::vector<ObservationFrameRecord> &frames,
    const std::vector<Eigen::Isometry3d> *reference_T_W_I, const Eigen::Isometry3d *T_C_I) const {
    return run_causal_evaluation(config_, reference_T_W_I != nullptr,
                                 [&](const HeldOutPredictionEvaluator &evaluator) {
                                     return evaluator.evaluate_stream(frames, reference_T_W_I, T_C_I);
                                 });
}

MultisensorReprojectionMetrics MultisensorReprojectionEvaluator::evaluate_stream_file(
    const std::string &stream_path, const std::vector<Eigen::Isometry3d> *reference_T_W_I,
    const Eigen::Isometry3d *T_C_I, bool allow_legacy_v1) const {
    return run_causal_evaluation(
        config_, reference_T_W_I != nullptr,
        [&](const HeldOutPredictionEvaluator &evaluator) {
            return evaluator.evaluate_stream_file(stream_path, reference_T_W_I, T_C_I,
                                                  allow_legacy_v1 || config_.allow_legacy_v1);
        });
}

MultisensorReprojectionMetrics MultisensorReprojectionEvaluator::evaluate_stream_file(
    const std::string &stream_path, const ReferencePoseProvider &reference_pose_provider,
    const Eigen::Isometry3d *T_C_I, bool allow_legacy_v1) const {
    return run_causal_evaluation(
        config_, static_cast<bool>(reference_pose_provider),
        [&](const HeldOutPredictionEvaluator &evaluator) {
            return evaluator.evaluate_stream_file(stream_path, reference_pose_provider, T_C_I,
                                                  allow_legacy_v1 || config_.allow_legacy_v1);
        });
}

} // 命名空间 embodied_navigation::unified_map
