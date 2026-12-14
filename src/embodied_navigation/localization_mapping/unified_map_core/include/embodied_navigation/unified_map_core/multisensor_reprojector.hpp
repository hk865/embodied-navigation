#pragma once

#include "embodied_navigation/unified_map_core/prediction_evaluator.hpp"
#include "embodied_navigation/unified_map_core/surface_observation.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace embodied_navigation::unified_map {

// 同台账对比的两种前向观测预测模式。
enum class ReprojectionMatchMode : uint8_t {
    SameVoxelNearest = 0,       // Stage1 同体素同槽位查表基线，不判跨格或跨视角遮挡
    PredictiveOcclusionDDA = 1, // 完整前向物理预测器：DDA 首命中、传播协方差与遮挡判定
};

// 激光探针的预测状态。
enum class LidarPredictionStatus : uint8_t {
    VisibleHit = 0, // 最近合法命中且无前置异面遮挡
    Occluded = 1,   // 异面预测首命中比实测回波近，距离差严格大于 δ_occ
    Unmapped = 2,   // 未找到合法预测表面
};

// 视觉探针的预测状态。
enum class VisualPredictionStatus : uint8_t {
    VisibleMatched = 0, // 可见且完成跨视角重投影采样
    Occluded = 1,       // 预测前景遮挡而拦截，另用独立枚举核验
    Unmatched = 2,      // 可见但目标像素无法完整采样（含出界或退化）
};

// 本帧点云邻域切平面 PCA 法向估计配置。
struct NormalFieldConfig {
    double neighborhood_radius_m = 0.30;
    size_t min_neighbors = 6;
    size_t max_neighbors = 24;
    double max_planarity_ratio = 0.20; // λ_min / λ_mid 上限
    double min_tangent_variance_m2 = 1e-4;
};

// 多传感器前向观测预测器配置。
struct MultisensorReprojectionConfig {
    SurfaceLedgerConfig ledger_config{};
    SurfaceFilterMode filter_mode = SurfaceFilterMode::VerifiedOrActive;
    ReprojectionMatchMode match_mode = ReprojectionMatchMode::PredictiveOcclusionDDA;
    size_t warmup_frames = 5;
    size_t lidar_holdout_stride = 1;
    size_t max_visual_probes_per_frame = 256;
    double min_hit_range_m = 0.30;
    double max_predict_range_m = 20.0;
    double min_cos_inc = 0.20;
    double occlusion_margin_m = 0.25;    // δ_occ，适用于激光遮挡比较与视觉可见性判定
    double support_envelope_sigma = 3.0; // 切向协方差包络倍数
    double lidar_sigma_floor_m = 0.03;
    double visual_sigma_floor = 6.0;
    NormalFieldConfig normal_config{};
    double unmatched_probe_penalty = 25.0; // 未映射或无法采样探针的截断 NIS 惩罚
    double occluded_probe_penalty = 0.0;   // 只对合成真值确认的视觉正确拦截生效
    static constexpr bool include_occluded_probes_in_joint_loss = true; // 主分始终计入所有探针
    bool allow_legacy_v1 = false;
};

// 单条激光探针的预测明细。
struct LidarProbePrediction {
    LidarPredictionStatus status = LidarPredictionStatus::Unmapped;
    uint64_t observed_surface_id = 0;
    uint64_t predicted_surface_id = 0;
    double observed_range_m = 0.0;
    double predicted_range_m = 0.0;
    double residual_m = 0.0;         // 测距残差 r_L = r_obs - r_pred
    double range_variance_m2 = 0.0;  // 传播测距方差 σ_lidar² + nᵀΣn / (dᵀn)²
    double cos_incidence = 0.0;      // 入射余弦绝对值 |dᵀn_pred|
    double nis = 0.0;
    bool has_normal_residual = false;
    double normal_residual = 0.0;    // 法向残差 r_N = 1 - |n_obsᵀn_pred|
};

// 单条视觉探针的预测明细。
struct VisualProbePrediction {
    VisualPredictionStatus status = VisualPredictionStatus::Unmatched;
    uint64_t surface_id = 0;
    uint64_t visual_point_id = 0;
    double reference_distance_m = 0.0; // 目标相机到参考表面交点的距离 t_ref
    double occluder_distance_m = 0.0;  // DDA 首命中异面遮挡距离 t_occ（无遮挡为 0）
    uint64_t occluder_surface_id = 0;
    bool truth_available = false; // 合成遮挡真值是否完成计算（参考交点或距离不合法时不参与真值混淆矩阵）
    bool truth_occluded = false; // 合成遮挡真值：独立粗格枚举判定被异面遮挡
    bool sampled = false;
    double photometric_rmse = 0.0;
    double pixel_residual_sq_sum = 0.0;
    size_t pixel_count = 0;
    double zncc = 0.0;
    double nis = 0.0;
};

// 单帧前向预测结果（严格基于入账前缀 M_{t-1} 与给定评测位姿）。
struct MultisensorFramePrediction {
    std::vector<LidarProbePrediction> lidar_probes;
    std::vector<VisualProbePrediction> visual_probes;
};

// 单帧观测点云邻域法向场：仅对邻域点数足够且特征比有效的静态点给出单位法向。
class ObservedNormalField {
  public:
    ObservedNormalField() = default;
    // 从当前帧静态激光点与评测位姿构造邻域 PCA 法向场；条目与 frame.lidar_points 一一对应。
    ObservedNormalField(const ObservationFrameRecord &frame, const Eigen::Isometry3d &T_W_I_eval,
                        NormalFieldConfig config = {});
    [[nodiscard]] bool estimate(size_t point_index, Eigen::Vector3d &out_normal) const noexcept;
    [[nodiscard]] size_t valid_count() const noexcept { return valid_count_; }
    [[nodiscard]] size_t size() const noexcept { return normals_.size(); }

  private:
    std::vector<uint8_t> valid_;
    std::vector<Eigen::Vector3d> normals_;
    size_t valid_count_ = 0;
};

// 单帧前向观测预测器：给定台账与评测位姿输出激光/视觉探针预测明细，绝不修改台账。
class MultisensorFramePredictor {
  public:
    explicit MultisensorFramePredictor(MultisensorReprojectionConfig config = {});
    // 流式调用传入已知的固定激光外参。独立帧从自身正射线取外参，无记录时按共心处理。
    [[nodiscard]] MultisensorFramePrediction predict(
        const UnifiedSurfaceLedger &ledger, const ObservationFrameRecord &frame,
        const Eigen::Isometry3d &T_W_I_eval, const Eigen::Isometry3d &T_C_W_eval,
        const std::optional<Eigen::Vector3d> &origin_I = std::nullopt) const;
    [[nodiscard]] const MultisensorReprojectionConfig &config() const noexcept { return config_; }

  private:
    MultisensorReprojectionConfig config_;
};

// 多传感器预测误差汇总指标（流级聚合）。
struct MultisensorReprojectionMetrics {
    ReprojectionMatchMode match_mode = ReprojectionMatchMode::PredictiveOcclusionDDA;
    SurfaceFilterMode filter_mode = SurfaceFilterMode::VerifiedOrActive;
    bool ref_pose = false;
    size_t frames_evaluated = 0;
    size_t frames_ingested = 0;
    double predict_wall_ms = 0.0;
    double mean_predict_ms_per_frame = 0.0;
    // 激光预测统计
    size_t lidar_total_probes = 0;
    size_t lidar_visible_hits = 0;
    size_t lidar_occluded = 0;
    size_t lidar_unmapped = 0;
    double lidar_coverage_pct = 0.0;
    double lidar_explained_pct = 0.0;
    double lidar_mae_m = 0.0;
    double lidar_bias_m = 0.0;
    double lidar_rmse_m = 0.0;
    double lidar_nis_mean = 0.0;
    // 可见命中按预测表面是否等于观测表面拆分，便于区分同面命中精度与跨面预测误差。
    size_t lidar_same_surface_hits = 0;
    double lidar_same_surface_mae_m = 0.0;
    double lidar_same_surface_rmse_m = 0.0;
    double lidar_same_surface_nis_mean = 0.0;
    size_t lidar_cross_surface_hits = 0;
    double lidar_cross_surface_mae_m = 0.0;
    double lidar_cross_surface_rmse_m = 0.0;
    double lidar_cross_surface_nis_mean = 0.0;
    size_t normal_residual_count = 0;
    double normal_residual_mean = 0.0;
    double normal_residual_p95 = 0.0;
    // 视觉预测统计
    size_t visual_total_probes = 0;
    size_t visual_visible_matched = 0;
    size_t visual_occluded = 0;
    size_t visual_unmatched = 0;
    double visual_coverage_pct = 0.0;
    double visual_photometric_rmse = 0.0;
    double visual_pixel_rmse = 0.0;
    double visual_mean_zncc = 0.0;
    double visual_nis_mean = 0.0;
    double visual_predicted_depth_mean_m = 0.0;
    size_t occlusion_intercepted = 0;
    double occlusion_intercept_pct = 0.0;
    size_t occlusion_truth_total = 0;
    size_t occlusion_truth_occluded = 0;
    size_t occlusion_true_positive = 0;
    size_t occlusion_false_positive = 0;
    size_t occlusion_false_negative = 0;
    double occlusion_accuracy_pct = 0.0;
    double occlusion_recall_pct = 0.0;
    double occlusion_precision_pct = 0.0;
    // 联合损失
    bool scorable = false;
    double e_prediction_joint = 0.0;
    size_t joint_probe_count = 0;
    double lidar_loss_sum = 0.0;
    double lidar_occluded_loss_sum = 0.0;
    double visual_loss_sum = 0.0;
    double diagnostic_zero_cost_joint = 0.0; // 同一几何下遮挡全免罚的对照，仅作诊断
    UnifiedReversibleMap::LifecycleSummary final_lifecycle{};
};

// 流式严格因果多传感器预测评测器：复用 Stage1 入账与参考位姿重编码，逐帧先预测后入账。
class MultisensorReprojectionEvaluator {
  public:
    explicit MultisensorReprojectionEvaluator(MultisensorReprojectionConfig config = {});
    [[nodiscard]] MultisensorReprojectionMetrics evaluate_stream(
        const std::vector<ObservationFrameRecord> &frames,
        const std::vector<Eigen::Isometry3d> *reference_T_W_I = nullptr,
        const Eigen::Isometry3d *T_C_I = nullptr) const;
    [[nodiscard]] MultisensorReprojectionMetrics evaluate_stream_file(
        const std::string &stream_path,
        const std::vector<Eigen::Isometry3d> *reference_T_W_I = nullptr,
        const Eigen::Isometry3d *T_C_I = nullptr, bool allow_legacy_v1 = false) const;
    [[nodiscard]] MultisensorReprojectionMetrics evaluate_stream_file(
        const std::string &stream_path, const ReferencePoseProvider &reference_pose_provider,
        const Eigen::Isometry3d *T_C_I = nullptr, bool allow_legacy_v1 = false) const;
    [[nodiscard]] const MultisensorReprojectionConfig &config() const noexcept { return config_; }

  private:
    MultisensorReprojectionConfig config_;
};

} // 命名空间 embodied_navigation::unified_map
