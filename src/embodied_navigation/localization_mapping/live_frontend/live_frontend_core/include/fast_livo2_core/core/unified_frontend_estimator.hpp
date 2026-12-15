#pragma once

#include "common_lib.h"
#include "vio.h"
#include "live_control.h"
#include "live_surface_frame.hpp"
#include "unified_frontend_map.hpp"
#include "embodied_navigation/unified_map_core/selection_and_zupt.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstdint>
#include <memory>
#include <opencv2/core/mat.hpp>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace embodied_navigation::live_frontend {

// 统一前端单帧联合估计配置参数。
struct UnifiedFrontendEstimatorConfig {
    int max_iterations = 8;
    double rot_converge_deg = 0.01;
    double trans_converge_cm = 0.015;
    double scale_l0_m = 2.0;
    double chi2_gate = 9.0;
    double info_threshold = 20.0;
    double min_marginal_gain = 1e-4;
    size_t max_selected_surfaces = 64;
    size_t max_selected_lidar_pts = 320;
    double huber_delta_lidar_sigma = 3.0;
    double huber_delta_visual_sigma = 3.0;
    bool exposure_estimate_en = true;
    bool zupt_enabled = false;
    bool selection_enabled = true;
    bool dynamic_split_enabled = true;
    UnifiedVisualFrontConfig visual{};
    unified_map::VisualSelectionConfig visual_selection{};
    double default_model_sigma_m = 0.01;
};

// 一次传播的完整交接包。prior 同时携带 x^- 和 P^-，不得覆盖为激光试算结果。
// 关键帧编号在当前重置代内唯一。点、回波和静止窗口均来自这一传播区间。
struct LidarFrameInput {
    uint64_t keyframe_id = 0;
    int64_t stamp_ns = 0;
    uint64_t calibration_revision = 1;
    uint64_t reset_generation = 0;
    StatesGroup prior{};
    std::vector<pointWithVar> points_body;
    std::vector<DeskewedReturn> measured_returns;
    live_control::StationaryWindow imu_window;
    std::optional<live_control::Command> command;
    bool control_allows_stationary = false;
};

// 仅在配对成功时提供。校准目标时间与激光完全一致，原始消息纳秒另存。
struct CurrentImage {
    uint32_t camera_id = 0;
    uint64_t source_stamp_ns = 0;
    int64_t stamp_ns = 0;
    Eigen::Isometry3d T_C_I = Eigen::Isometry3d::Identity();
    double fx = 0., fy = 0., cx = 0., cy = 0.;
    cv::Mat rectified_gray;
};

// 阶段 1 输出：通过有限支撑域、谱间隔、动态/遮挡及创新门控后的干净激光残差组（按物理表面聚合）。
struct VerifiedSurfaceLidarGroup {
    uint64_t surface_id = 0;
    size_t surface_index = 0; // 冻结视图中的跟踪面索引
    // M = sum_i w_i z_i z_i^T（10 标量二阶齐次充分统计量，z_i = [p_I^T, 1]^T），
    // D_r^-1 仅含单点测距/模型噪声权重，绝不重复计入共享平面参数协方差 Sigma_pi。
    Eigen::Matrix4d moment_M = Eigen::Matrix4d::Zero();
    std::vector<size_t> point_indices; // 指向 LidarFrameInput::points_body，外层重算权重时回读
    double estimated_cost_us = 0.;
    double mean_mahalanobis_sq = 0.0;
    bool single_source_critical = false; // 剔除该组后弱特征值塌缩 -> 缺少独立佐证时不准入
};

// 阶段 2 输出：经 3x3 Woodbury 共享误差消元、双信息矩阵诊断及 P_S 方差下降选点后的激光载荷。
struct CompressedLidarSelection {
    unified_map::LidarDiagnosisResult diag{};
    std::vector<size_t> selected_group_indices;
    std::vector<unsigned char> rejection_mask;
    std::unordered_set<uint64_t> rejected_sources;
    // 纯激光试算的当前切点结果，b 为负梯度。联合共面时回读原始组，不能再叠加此块。
    Eigen::Matrix<double, 6, 6> H_lidar_eff = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> b_lidar_eff = Eigen::Matrix<double, 6, 1>::Zero();
    double lidar_cost = 0.0;
};

// 阶段 3 返回选中纹素的身份和预算评分。每轮从原图重采样，不能冻结中心梯度代替整块。
struct SelectedVisualTexel {
    std::shared_ptr<const SurfaceTexelPatch> patch;
    size_t texel_index = 0;
    int pyramid_level = 0;
    double weak_subspace_score = 0.;
};

// 同一线性化点下的单纹素光度行，含共享面扰动列。独立噪声不含共享几何误差。
struct VisualTexelRow {
    Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
    Eigen::Vector2d image_grad = Eigen::Vector2d::Zero();
    Eigen::Matrix<double, 1, 7> J_state = Eigen::Matrix<double, 1, 7>::Zero();
    Eigen::RowVector3d J_plane = Eigen::RowVector3d::Zero();
    double residual = 0.;
    double independent_variance = 0.;
};

// 单帧统一估计输出摘要与可直接用于终态原子入库的观测批次。
struct FrameEstimationResult {
    bool converged = false;
    bool state_valid = false;
    bool used_visual = false;
    bool used_zupt = false;
    bool velocity_uncertain = false;
    size_t selected_lidar_points = 0;
    std::vector<Eigen::Vector3d> dynamic_points_W; // 终态里程计系，仅供发布
    StatesGroup final_state{};
    unified_map::LidarDiagnosisResult lidar_diag{};
    size_t candidate_points = 0;
    size_t verified_points = 0;
    size_t rejected_extrapolation = 0;
    size_t rejected_spectral_gap = 0;
    size_t rejected_dynamic_box = 0;
    size_t rejected_mahalanobis = 0;
    size_t rejected_ambiguous = 0;
    size_t rejected_single_source = 0;
    size_t rejected_occluded = 0;
    size_t selected_texels = 0;
    double solve_time_ms = 0.0;
    double mean_nis = 0.0;
    std::vector<PointToPlane> effect_ptpl_for_viz;
    FrameMapCommitBatch commit_batch{};
};

// 统一前端状态估计器（同时取代旧版 LIO 状态更新与 VIO 状态更新）：
// 严格遵循 5 步因果流水线：
//   1. 先验检验：关联唯一性 + 有限支撑域 + 谱间隔 + 动态框/穿空过滤 + 创新门控 + 单一来源诊断；
//   2. 矩压缩与低秩消元：每面 10 标量 M 与 3x3 Woodbury 消除共享平面误差 Sigma_pi -> M_eff；
//      在隔离工作协方差 P_S 上按单位时间目标方差下降挑选激光约束并输出双矩阵诊断；
//   3. 解耦纹理选块：Z-buffer 遮挡检查 + 完整 6-DoF 弱方向评分 + K/(1+K) 潜变量信息折算；
//   4. 唯一先验联合/一致流形求解：以激光试算 x_L 为初值、锚定唯一原始 IMU 先验 (x^-, P^-)，
//      加权求解 L+V(+滞回静止约束) 法方程，退化方向保留不确定度，步长阻尼不计入后验信息；
//   5. 终态收敛后打包单一原子写图批次，冷启动另走只积累候选证据的提交模式。
class UnifiedFrontendEstimator {
  public:
    explicit UnifiedFrontendEstimator(UnifiedFrontendEstimatorConfig config = {});

    // 阶段 1 先检验可靠性，单一来源未核实的组不得进入预算池。
    [[nodiscard]] std::vector<VerifiedSurfaceLidarGroup> verify_and_associate_geometry(
        const FrozenFrontendMapView &map_view, const LidarFrameInput &frame,
        const StatesGroup &linear_state, const LiveSurfaceFrame &live_frame,
        FrameEstimationResult &diagnostics) const;

    // F 的上块为 [R^T E, 0]，下行为 [(t-q)^T E, -1]。q 为面质心，E 为稳定切基。
    // 阶段 2 在当前切点重算 a、B、F 和有效矩。模拟选点只用原始先验的位姿边际副本。
    [[nodiscard]] CompressedLidarSelection compress_moments_and_select_lidar(
        const FrozenFrontendMapView &map_view, const LidarFrameInput &frame,
        const std::vector<VerifiedSurfaceLidarGroup> &groups,
        const StatesGroup &linear_state) const;

    // 阶段 3 同时检查历史面和本帧近景遮挡，弱方向评分只分配预算。
    [[nodiscard]] std::vector<SelectedVisualTexel> select_weak_subspace_texels(
        const FrozenFrontendMapView &map_view, const LidarFrameInput &frame,
        const CurrentImage &image, const StatesGroup &trial_state,
        const LiveSurfaceFrame &live_frame, const unified_map::LidarDiagnosisResult &lidar_diag) const;

    // 阶段 4、5 始终以 frame.prior 为先验中心，当前切点为 x_k。
    // r0 = x_k - frame.prior，旋转导数为 Jr^{-1}(r0.head<3>())，其余 16 列单位阵。
    [[nodiscard]] FrameEstimationResult estimate_frame(
        const FrozenFrontendMapView &map_view, const LidarFrameInput &frame,
        const CurrentImage *image, const LiveSurfaceFrame &live_frame);

    [[nodiscard]] const UnifiedFrontendEstimatorConfig &config() const noexcept { return config_; }

  private:
    UnifiedFrontendEstimatorConfig config_;
    unified_map::StationaryHypothesisDetector stationary_detector_;
    // LVFT 外部弱先验虚拟面的平面参数缓存（内部类型，定义在 src/internal.hpp）；
    // 每次 verify_and_associate_geometry 开头清空并重填，供阶段 2 与联合组装只读消费。
    mutable std::shared_ptr<void> lvft_plane_cache_;
};

} // 命名空间 embodied_navigation::live_frontend
