#pragma once

#include "embodied_navigation/unified_map_core/joint_surface_estimator.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace embodied_navigation::unified_map {

// 真实序列评测的输入路径与输出轨迹目录。所有路径由调用方传入，不写死本机目录。
struct BenchmarkPaths {
    std::string corridor_npz;   // M3DGR_Corridor02 的无损 STORED 格式 npz 副本
    std::string stream_path;    // 多模态观测流 observations.umcobs
    std::string ref_tum_path;   // 评分参考 reference_imu_in_slam_world.tum
    std::string trajectory_dir; // 各组轨迹 TUM 输出目录，须预先存在
};

struct BenchmarkConfig {
    size_t max_stream_frames = 0;                    // 0 表示处理完整流，非零时用于快速冒烟
    double mask_threshold = 0.7;                     // 走廊消融：|n^T v_fwd| > 阈值即屏蔽
    double ablation_forward_bias_mps2 = 0.05;        // 走廊消融：注入的前向加速度偏差
    double corridor_forward_velocity_offset_mps = 0.005; // 走廊序列：初始前向速度偏差
    double corridor_compressed_budget_ratio = 0.125; // 预算压缩对照的预算比例
    int dynamic_max_iterations = 32;                // 动态流与消融使用相同迭代上限
    bool skip_ablation = false;                     // 显式跳过走廊基准时也跳过退化消融
    size_t corridor_candidate_budget = 160;          // 走廊序列满预算 LiDAR 选点数
    size_t dynamic_candidate_budget = 160;           // 多模态流满预算 LiDAR 选点数
    size_t ablation_frames = 0;                      // 消融使用的帧数，0 表示全部可用帧
    bool write_trajectories = true;
};

struct EigenPercentiles {
    double p0 = 0.0;
    double p5 = 0.0;
    double p25 = 0.0;
    double p50 = 0.0;
    double p75 = 0.0;
    double p95 = 0.0;
    double p100 = 0.0;
};

struct ObservabilitySummary {
    size_t frames = 0;
    EigenPercentiles candidate_min_eigen;
    EigenPercentiles selected_min_eigen;
    size_t well_conditioned = 0;
    size_t selection_coverage_deficit = 0;
    size_t true_geometric_degeneracy = 0;
    size_t joint_observability_deficit = 0;
    double selection_coverage_deficit_rate = 0.0;
    double true_geometric_degeneracy_rate = 0.0;
};

struct BudgetRecoverySummary {
    size_t compressed_budget = 0;
    size_t expanded_budget = 0;
    size_t compressed_coverage_deficit = 0;
    size_t recovered_frames = 0;
    size_t compressed_true_degeneracy = 0;
    double median_candidate_min_eigen = 0.0;
    double median_selected_min_eigen_compressed = 0.0;
    double median_selected_min_eigen_expanded = 0.0;
};

struct GroupTrajectorySummary {
    size_t frames_processed = 0;
    size_t matched_reference = 0;
    size_t lag_frames_processed = 0;
    size_t map_commits = 0, map_shared_points = 0;
    size_t line_search_stalled_frames = 0;
    size_t iteration_limit_frames = 0; // 联合解未达收敛阈值，不写图。
    size_t selected_lidar_total = 0;
    size_t selected_visual_total = 0;
    size_t lidar_budget_expanded_frames = 0;
    size_t visual_reinforced_frames = 0;
    size_t zupt_frames = 0;
    double elapsed_ms = 0.0;
    double per_frame_ms = 0.0;
    double raw_ate_3d_rmse_mm = 0.0;              // 同世界系未对齐位置 RMSE（C++ 内部诊断）
    double map_split_mm = 0.0;                    // 半途写图法向分裂 RMS（A 组）
    double map_split_3d_mm = 0.0;                 // 半途写图三维分裂 RMS（A 组）
    double map_distortion_vs_reference_mm = 0.0;  // 写图点相对参考位置 RMS
    double weak_visual_information = 0.0;         // 消融：选中视觉块弱向信息累计
    size_t retracted_lidar_factors = 0;
    size_t retracted_visual_factors = 0;
    size_t retraction_events = 0;
    size_t invalid_surface_id_rejections = 0;
    std::string trajectory_file;                  // 相对 trajectory_dir 的轨迹文件名
    std::string lag_trajectory_file;              // C 组延迟轨迹文件名，A/B 为空
};

struct CorridorBenchmarkResult {
    std::string sequence = "M3DGR_Corridor02";
    size_t frames = 0;
    size_t map_planes = 0;
    size_t max_points_per_frame = 0;
    double frame_interval_s = 0.0;
    double initial_forward_velocity_offset_mps = 0.0;
    ObservabilitySummary observability;
    BudgetRecoverySummary budget_recovery;
    GroupTrajectorySummary serial;
    GroupTrajectorySummary joint;
    GroupTrajectorySummary lag;
};

struct DynamicStreamBenchmarkResult {
    std::string sequence = "M3DGR_Dynamic01";
    size_t frames = 0;
    size_t map_planes = 0;
    size_t visual_landmarks = 0;
    GroupTrajectorySummary serial;
    GroupTrajectorySummary joint;
    GroupTrajectorySummary lag;
};

struct VisualSelectionArmSummary {
    std::string name;
    size_t selected_visual_total = 0;
    double weak_visual_information = 0.0;
    double raw_ate_3d_rmse_mm = 0.0;
    std::string trajectory_file;
};

struct CorridorAblationResult {
    double mask_threshold = 0.7;
    double forward_accel_bias_mps2 = 0.0;
    size_t frames = 0;
    size_t masked_lidar_total = 0;
    size_t unmasked_lidar_total = 0;
    double masked_lidar_fraction = 0.0;
    GroupTrajectorySummary serial;
    GroupTrajectorySummary joint;
    GroupTrajectorySummary lag;
    std::vector<VisualSelectionArmSummary> visual_arms; // 选点对照 weak_subspace / gradient_magnitude / random
};

struct BenchmarkReport {
    BenchmarkConfig config;
    JacobianCheckResult jacobian;
    CorridorBenchmarkResult corridor;
    DynamicStreamBenchmarkResult dynamic_stream;
    CorridorAblationResult ablation;
    ZuptCheckResult zupt;
};

// 运行全部真实序列与消融基准；轨迹文件按约定文件名写入 trajectory_dir。
[[nodiscard]] BenchmarkReport run_joint_surface_benchmarks(const BenchmarkPaths &paths,
                                                           const BenchmarkConfig &config);

} // 命名空间 embodied_navigation::unified_map
