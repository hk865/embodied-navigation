#pragma once

#include "embodied_navigation/unified_map_core/surface_observation.hpp"

#include <Eigen/Geometry>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace embodied_navigation::unified_map {

inline constexpr char kFrameRejected[] = "观测帧被统一表面台账拒收（标定版本或准入不匹配）";

// 两套留出评测共用同一份标定与帧序约束。
class ObservationFrameOrder {
  public:
    void check(const ObservationFrameRecord &frame, const SnapshotMetadata &metadata) {
        // 参考臂重关联会丢弃未命中历史表面的自由射线，须在计分和重关联前检查原始帧。
        if (!metadata.matches_calibration(frame.calibration_revision, frame.rays)) {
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

  private:
    uint64_t prev_nonzero_keyframe_id = 0;
    bool has_prev_stamp = false;
    int64_t prev_stamp_ns = 0;
    bool has_prev_scan_seq = false;
    uint64_t prev_scan_seq = 0;
};

// 评测查询允许的生命周期状态过滤模式。
enum class SurfaceFilterMode : uint8_t {
    VerifiedOnly = 0,
    VerifiedOrActive = 1,
};

// 因果 held-out 预测评测配置。
struct PredictionEvalConfig {
    SurfaceLedgerConfig ledger_config{};
    SurfaceFilterMode filter_mode = SurfaceFilterMode::VerifiedOrActive;
    size_t warmup_frames = 5;
    size_t lidar_holdout_stride = 1; // 1: 用全帧静态点作为 t+1 因果观测; >1: 按步长抽样
    double max_point_to_plane_m = 0.5;
    double lidar_sigma_floor_m = 0.03;
    double visual_sigma_floor = 6.0;
    double min_patch_zncc = 0.3; // 预留配置，当前仅统计相关性，低相关块也计入光度误差
    size_t max_visual_probes_per_frame = 256;
    bool allow_legacy_v1 = false; // 默认拒绝无几何准入/标定字段的 v1 观测流，显式开启后才兼容读取
};

// 多传感器预测误差汇总指标。
struct PredictionEvalMetrics {
    size_t frames_evaluated = 0;
    size_t frames_ingested = 0;
    size_t lidar_total_probes = 0;
    size_t lidar_matched_probes = 0;
    double lidar_coverage_pct = 0.0;
    double lidar_mae_m = 0.0;
    double lidar_rmse_m = 0.0;
    double lidar_nis_mean = 0.0;
    size_t visual_total_probes = 0;
    size_t visual_matched_probes = 0;
    double visual_coverage_pct = 0.0;
    double visual_photometric_rmse = 0.0;
    double visual_pixel_rmse = 0.0;
    double visual_mean_zncc = 0.0;
    double visual_nis_mean = 0.0;
    size_t visual_tracks_evaluated = 0;
    size_t visual_tracks_cross_voxel = 0;
    double visual_reassociation_cross_voxel_pct = 0.0;
    bool scorable = false;
    double e_prediction_joint = 0.0;
    UnifiedReversibleMap::LifecycleSummary final_lifecycle{};
};

using ReferencePoseProvider = std::function<bool(const ObservationFrameRecord &, Eigen::Isometry3d &)>;

// 严格因果评测：对帧 t+1，在入库 M_{t+1} 之前先以 M_t 预测 (lidar, camera) 并计入残差。
class HeldOutPredictionEvaluator {
  public:
    explicit HeldOutPredictionEvaluator(PredictionEvalConfig config = {});
    [[nodiscard]] PredictionEvalMetrics evaluate_stream(
        const std::vector<ObservationFrameRecord> &frames,
        const std::vector<Eigen::Isometry3d> *reference_T_W_I = nullptr,
        const Eigen::Isometry3d *T_C_I = nullptr) const;
    // 流式逐帧评测入口：用 ObservationStreamReader::read_next 边读边评，避免整段流常驻内存。
    [[nodiscard]] PredictionEvalMetrics evaluate_stream_file(
        const std::string &stream_path,
        const std::vector<Eigen::Isometry3d> *reference_T_W_I = nullptr,
        const Eigen::Isometry3d *T_C_I = nullptr, bool allow_legacy_v1 = false) const;
    [[nodiscard]] PredictionEvalMetrics evaluate_stream_file(
        const std::string &stream_path,
        const ReferencePoseProvider &reference_pose_provider,
        const Eigen::Isometry3d *T_C_I = nullptr, bool allow_legacy_v1 = false) const;

    // 只读诊断接口：返回最近一次评测结束时在线支撑质心表条目数，用于核对有界裁剪。
    [[nodiscard]] size_t debug_support_centroid_count() const noexcept;

  private:
    PredictionEvalConfig config_;
    mutable size_t debug_support_centroid_count_ = 0;
};

} // 命名空间 embodied_navigation::unified_map
