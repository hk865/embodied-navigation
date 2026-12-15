#pragma once

#include "embodied_navigation/unified_map_core/inertial_interval.hpp"
#include "embodied_navigation/unified_map_core/retractable_lag.hpp"
#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"
#include "embodied_navigation/unified_map_core/selection_and_zupt.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace embodied_navigation::unified_map {

// 严格 SO(3) 右乘切空间：R <- R Exp(phi)、逆映射与右逆雅可比 J_r^{-1}。
[[nodiscard]] Eigen::Matrix3d so3_exp(const Eigen::Vector3d &phi);
[[nodiscard]] Eigen::Vector3d so3_log(const Eigen::Matrix3d &rotation);
[[nodiscard]] Eigen::Matrix3d right_inverse_jacobian(const Eigen::Vector3d &phi);

// 15 维状态与切空间增量：[旋转, 位置, 速度, 陀螺零偏, 加速度零偏]。
struct JointNavState {
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p = Eigen::Vector3d::Zero(), v = Eigen::Vector3d::Zero();
    Eigen::Vector3d bg = Eigen::Vector3d::Zero(), ba = Eigen::Vector3d::Zero();
};
using JointTangent = Eigen::Matrix<double, 15, 1>;
using JointCovariance = Eigen::Matrix<double, 15, 15>;
[[nodiscard]] JointNavState retract_joint_state(const JointNavState &state, const JointTangent &delta);
[[nodiscard]] InertialState to_inertial_state(const JointNavState &state);
[[nodiscard]] JointNavState from_inertial_state(const InertialState &state);

// 表面静态概率 q_j = P(S_j = Static) 在线表；动静证据按固定衰减更新。
struct StaticTrustConfig {
    double initial_probability = 0.9, observation_decay = 0.5;
    double static_target = 1.0, dynamic_target = 0.0, retract_threshold = 0.5;
};
class StaticTrustTable {
  public:
    explicit StaticTrustTable(StaticTrustConfig config = {});
    // 观察一次动静证据；返回该表面是否首次由 >= 阈值跌落到 < 阈值。
    bool observe(uint64_t surface_id, bool is_static);
    [[nodiscard]] double probability(uint64_t surface_id) const;
    [[nodiscard]] bool should_retract(uint64_t surface_id) const;
    [[nodiscard]] size_t tracked_surfaces() const noexcept;
    [[nodiscard]] size_t retract_events() const noexcept;
  private:
    StaticTrustConfig config_;
    std::unordered_map<uint64_t, double> probability_;
    size_t retract_events_ = 0;
};

// 以全局 64-bit SurfaceId 为键的 PCA 平面地图。
struct JointSurfacePlane {
    uint64_t surface_id = 0;
    Eigen::Vector3d normal_W = Eigen::Vector3d::UnitZ(), center_W = Eigen::Vector3d::Zero();
    double residual_rms_m = 0.0, surface_proj_var_m2 = 0.0, planarity = 0.0;
    size_t support_points = 0;
    bool valid = false;
};
class JointPlaneMap {
  public:
    struct FitConfig { size_t min_points = 12; double max_planarity = 0.05; double default_proj_var_m2 = 4e-4; };
    JointPlaneMap();
    explicit JointPlaneMap(FitConfig config);
    void add_point(uint64_t surface_id, const Eigen::Vector3d &point_W);
    void finalize();
    [[nodiscard]] const JointSurfacePlane *find(uint64_t surface_id) const;
    [[nodiscard]] size_t size() const noexcept;
    [[nodiscard]] const std::unordered_map<uint64_t, JointSurfacePlane> &planes() const noexcept;
  private:
    struct Accumulator { size_t count = 0; Eigen::Vector3d sum = Eigen::Vector3d::Zero(); Eigen::Matrix3d sum_outer = Eigen::Matrix3d::Zero(); };
    FitConfig config_;
    std::unordered_map<uint64_t, Accumulator> accumulators_;
    std::unordered_map<uint64_t, JointSurfacePlane> planes_;
};

// 单帧 LiDAR 点面观测：传感器系点 + 已关联世界系平面。
struct LidarSurfaceObservation {
    uint64_t surface_id = 0;
    Eigen::Vector3d point_I = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal_W = Eigen::Vector3d::UnitZ(), center_W = Eigen::Vector3d::Zero();
    double point_var_m2 = 9e-4, surface_proj_var_m2 = 4e-4, model_var_m2 = 1e-4;
};

// 单块视觉光度观测：8x8 参考像素锚定世界点与参考灰度 + 当前观测像点与梯度。
inline constexpr size_t kJointVisualPatchSide = 8;
inline constexpr size_t kJointVisualPatchPixels = kJointVisualPatchSide * kJointVisualPatchSide;
struct VisualPhotometricObservation {
    uint64_t surface_id = 0, visual_point_id = 0;
    std::array<Eigen::Vector3d, kJointVisualPatchPixels> reference_points_W{};
    std::array<float, kJointVisualPatchPixels> reference_intensity{};
    Eigen::Vector3d center_W = Eigen::Vector3d::Zero();
    Eigen::Vector2d observed_uv = Eigen::Vector2d::Zero(), observed_grad_uv = Eigen::Vector2d::Zero();
    double intensity_sigma = 4.0;
    std::vector<float> observed_patch; // 当前帧实测灰度，写图时不能误用首现帧的灰度。
};

// 当前帧相机模型：内参、IMU 到相机外参 T_C_I 与去畸变灰度图（调用期间有效）。
struct JointFrameCamera {
    bool valid = false;
    double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
    Eigen::Matrix3d R_CI = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_CI = Eigen::Vector3d::Zero();
    const GrayImageView *image = nullptr;
};
struct JointFrameObservations {
    std::vector<LidarSurfaceObservation> lidar;
    std::vector<VisualPhotometricObservation> visual;
    uint64_t calibration_revision = 1;
    bool map_lidar_admitted = true; // 未获正几何准入的观测仍可用于定位。
};

// 原始唯一先验 (x^-, P^-)：所有估计组都从该先验出发。
struct JointPrior {
    JointNavState state;
    JointCovariance covariance = JointCovariance::Identity();
};
enum class VisualSelectionMode : uint8_t { WeakSubspace = 0, GradientMagnitude = 1, Random = 2 };
struct JointEstimatorConfig {
    LidarSelectionConfig lidar_cfg{};
    size_t lidar_expanded_budget = 480;
    VisualSelectionConfig visual_cfg{};
    VisualSelectionMode visual_mode = VisualSelectionMode::WeakSubspace;
    uint64_t random_seed = 7;
    double huber_delta = 2.5, visual_pixel_gate = 8.0, convergence_tol = 1e-7;
    int max_iterations = 8;
    double process_rot_std_rad = 5e-3, process_pos_std_m = 1e-2;
    double process_vel_std_mps = 5e-2, process_bias_std = 1e-4;
    double zupt_velocity_std_mps = 0.01;
    bool enable_zupt = true, enable_visual = true;
};

// 沿惯性区间传播先验：解析状态转移矩阵 + 过程噪声得到 (x^-, P^-)。
[[nodiscard]] JointPrior propagate_prior(const JointNavState &previous, const JointCovariance &previous_cov,
                                         const InertialInterval &interval, const Eigen::Vector3d &gravity,
                                         const JointEstimatorConfig &config);

// 低层因子求值：供有限差分雅可比校验与上层线性化复用。
[[nodiscard]] double evaluate_lidar_residual(const JointNavState &state, const LidarSurfaceObservation &observation);
[[nodiscard]] Eigen::Matrix<double, 1, 6> lidar_pose_jacobian(const JointNavState &state,
                                                              const LidarSurfaceObservation &observation);
[[nodiscard]] bool evaluate_visual_pixel(const JointNavState &state, const Eigen::Vector3d &point_W,
                                         float reference_intensity, const JointFrameCamera &camera,
                                         double &residual, Eigen::Matrix<double, 1, 6> &jacobian);
struct PriorLinearization {
    JointTangent residual = JointTangent::Zero();
    JointCovariance jacobian = JointCovariance::Identity();
};
[[nodiscard]] PriorLinearization linearize_prior_factor(const JointNavState &state, const JointPrior &prior);

// 单因子 PoseGram：行 = [白化位姿雅可比(6), 白化残差]，用于 C 组滑窗信息装配。
[[nodiscard]] PoseGram lidar_factor_pose_gram(const JointNavState &state,
                                              const LidarSurfaceObservation &observation, double trust_weight);
[[nodiscard]] PoseGram visual_factor_pose_gram(const JointNavState &state,
                                               const VisualPhotometricObservation &observation,
                                               const JointFrameCamera &camera, double trust_weight,
                                               const JointEstimatorConfig &config);

// 按模式选择视觉块下标；WeakSubspace 直接复用 score_and_select_visual_patches。
[[nodiscard]] std::vector<size_t> select_visual_patch_indices(
    const std::vector<VisualPatchCandidate> &candidates, const Eigen::Isometry3d &T_W_B,
    const Eigen::Isometry3d &T_C_B, const LidarDiagnosisResult &lidar_diagnosis,
    const VisualSelectionConfig &config, VisualSelectionMode mode, uint64_t seed);

// 单帧测量规划：LiDAR 试算 x_L -> 双矩阵诊断 -> 覆盖不足扩预算 -> 退化时按弱向选视觉。
struct FrameMeasurementPlan {
    JointNavState lidar_trial_state; // 仅供初始化；不把试算协方差带入最终法方程。
    LidarDiagnosisResult diagnosis;
    bool lidar_budget_expanded = false, visual_reinforced = false;
    std::vector<size_t> lidar_indices, visual_indices;
    double weak_visual_information = 0.0;
};
[[nodiscard]] FrameMeasurementPlan plan_frame_measurements(const JointPrior &prior,
                                                           const JointFrameObservations &observations,
                                                           const JointFrameCamera &camera,
                                                           const StaticTrustTable &trust,
                                                           const JointEstimatorConfig &config);

// 每个实验臂使用独立的输出地图，求解器读取的离线平面图始终保持冻结。
struct JointMapTarget {
    UnifiedReversibleMap &map;
    uint64_t keyframe_id;
    int64_t stamp_ns;
};
struct JointMapWrite {
    size_t commits = 0, shared_points = 0;
    double split_normal_sq = 0.0, split_3d_sq = 0.0;
};

struct SerialIekfResult {
    JointMapWrite map_write;
    JointNavState lidar_state, visual_state;
    JointCovariance lidar_covariance = JointCovariance::Identity(), visual_covariance = JointCovariance::Identity();
    LidarDiagnosisResult diagnosis;
    bool lidar_budget_expanded = false, visual_reinforced = false;
    size_t lidar_selected = 0, visual_selected = 0;
    double weak_visual_information = 0.0, elapsed_ms = 0.0;
    int lidar_iterations = 0, visual_iterations = 0;
};
// A 组：先验 -> LiDAR IEKF 得 x_L,P_L（半途写图）-> 以 (x_L,P_L) 为先验做视觉 IEKF 得 x_V,P_V。
[[nodiscard]] SerialIekfResult run_serial_iekf_frame(const JointPrior &prior,
                                                     const JointFrameObservations &observations,
                                                     const JointFrameCamera &camera,
                                                     const StaticTrustTable &trust,
                                                     const JointEstimatorConfig &config,
                                                     const JointMapTarget *target = nullptr);

struct JointIteratedResult {
    JointMapWrite map_write;
    bool converged = false, line_search_stalled = false;
    JointNavState state;
    JointCovariance covariance = JointCovariance::Identity();
    LidarDiagnosisResult diagnosis;
    bool lidar_budget_expanded = false, visual_reinforced = false, zupt_applied = false;
    size_t lidar_selected = 0, visual_selected = 0;
    double weak_visual_information = 0.0, final_information_min_eigen = 0.0, elapsed_ms = 0.0;
    int iterations = 0;
    StationaryHypothesisDetector::Decision stationary;
};
// B 组：从原始唯一先验联合迭代全部选中 L/V 因子；绝不把先验平移后重复计入。
[[nodiscard]] JointIteratedResult run_joint_iterated_frame(
    const JointPrior &prior, const JointFrameObservations &observations,
    const JointFrameCamera &camera, const StaticTrustTable &trust,
    const JointEstimatorConfig &config,
    StationaryHypothesisDetector *stationary_detector = nullptr,
    const StationaryObservation *stationary_observation = nullptr,
    const JointMapTarget *target = nullptr);

// C 组：七帧可撤销滑窗；因子按精确 64-bit SurfaceId 与 visual_point_id 留存。
class RetractableJointWindow {
  public:
    struct Config {
        size_t window = 7, center_index = 3;
        Eigen::Vector3d gravity = Eigen::Vector3d(0.0, 0.0, -9.81);
    };
    struct FactorRecord {
        uint64_t surface_id = 0, visual_point_id = 0;
        bool visual = false;
        PoseGram gram = PoseGram::Zero();
    };
    struct Node {
        int64_t stamp_ns = 0;
        InertialState anchor;
        std::vector<FactorRecord> factors;
        PoseGram coarse_gram = PoseGram::Zero();
    };
    struct RetractionResult { size_t removed_lidar = 0, removed_visual = 0, removed_nodes = 0; };
    RetractableJointWindow();
    explicit RetractableJointWindow(const Config &config);
    // 首帧先验协方差与锚点重置窗口，首帧观测因子作为节点 0 因子。
    void reset(int64_t stamp_ns, const JointNavState &anchor, const JointCovariance &prior_covariance,
               std::vector<FactorRecord> factors = {});
    // 追加一帧：edge 为上一节点到当前节点锚点的惯性线性化，观测因子在节点锚点线性化。
    void append(int64_t stamp_ns, const InertialRows &edge, const JointNavState &anchor,
                std::vector<FactorRecord> factors);
    std::vector<LagVector> solve();
    // 精确按 SurfaceId 撤销窗口内历史因子并调用 RetractableLag::replace 增量重算。
    RetractionResult retract_surface(uint64_t surface_id);
    [[nodiscard]] const std::vector<Node> &nodes() const noexcept;
    [[nodiscard]] size_t size() const noexcept;
    [[nodiscard]] size_t lag_size() const noexcept;
    [[nodiscard]] size_t last_eliminations() const noexcept;
    [[nodiscard]] JointNavState estimate(size_t node_index, const LagVector &delta) const;
    [[nodiscard]] size_t retracted_lidar() const noexcept;
    [[nodiscard]] size_t retracted_visual() const noexcept;
    [[nodiscard]] size_t retraction_events() const noexcept;
    [[nodiscard]] size_t invalid_surface_rejections() const noexcept;
  private:
    Config config_;
    std::unique_ptr<RetractableLag> lag_;
    std::vector<Node> nodes_;
    size_t retracted_lidar_ = 0, retracted_visual_ = 0, retraction_events_ = 0, invalid_surface_rejections_ = 0;
};

// 有限差分雅可比自检结果与 ZUPT 开关检验结果。
struct JacobianCheckResult {
    double lidar_max_abs_error = 0.0, visual_max_abs_error = 0.0, prior_max_abs_error = 0.0;
    double tolerance = 1e-6;
    bool passed = false;
};
[[nodiscard]] JacobianCheckResult run_jacobian_self_check();
struct ZuptCheckResult {
    size_t constant_velocity_frames = 0, constant_velocity_false_triggers = 0, stationary_frames = 0;
    double constant_velocity_false_trigger_rate = 0.0;
    bool stationary_triggered = false;
    double drift_without_zupt_mm = 0.0, drift_with_zupt_mm = 0.0;
    double zupt_velocity_norm_mps = 0.0, velocity_covariance_trace = 0.0;
};
[[nodiscard]] ZuptCheckResult run_zupt_check();

} // 命名空间 embodied_navigation::unified_map
