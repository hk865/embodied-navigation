#pragma once

#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"
#include "embodied_navigation/unified_map_core/surface_observation.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace embodied_navigation::unified_map {

// 三臂严格消融模式：体素可见性基线、无视觉亚体素几何、完整多模态。
enum class SurfaceMotionArm : uint8_t {
    LidarVoxelVisibilityOnly = 0,           // 仅 0.5 m 体素占位/穿空判据
    LidarSubvoxelGeometryAndVisibility = 1, // 亚体素 e_depth+e_plane+可见性，无视觉分支
    FullMultimodalSurfaceMotion = 2,        // 完整 5 维不一致向量与匹配前 q 门控
};

// 六态物理状态机：静态背景、新现前景、运动前景、暂时遮挡、消失结构、重定位静止物体。
enum class SurfaceMotionState : uint8_t {
    StaticBackground = 0,
    NewlyAppearedForeground = 1,
    MovingForeground = 2,
    TemporaryOcclusion = 3,
    DisappearedStructure = 4,
    RelocatedStoppedObject = 5,
};

[[nodiscard]] const char *surface_motion_arm_name(SurfaceMotionArm arm) noexcept;
[[nodiscard]] const char *surface_motion_state_name(SurfaceMotionState state) noexcept;

// 单表面 5 维不一致向量 e_j；各分量按检测门限归一化，约为 1 时达到门限。
struct MotionInconsistencyVector {
    double depth = 0.0;      // 法向符号偏移与单调亚体素漂移累积
    double plane = 0.0;      // 切平面内质心速度与法向角变化率（按支撑点数归一化）
    double flow = 0.0;       // 扣除位姿协方差与纹理孔径后的残余像素流
    double texture = 0.0;    // 曝光补偿 Huber 光度残差与 1 - ZNCC 联合归一化量
    double visibility = 0.0; // 未遮挡穿空占几何射线证据的比例（遮挡保护时恒为 0）

    [[nodiscard]] std::array<double, 5> as_array() const noexcept;
    [[nodiscard]] double max_component() const noexcept;
};

// 统一表面动态分割配置；三臂共享同一套传感器参数，差异只由 arm 选择决定。
struct SurfaceMotionConfig {
    SurfaceMotionArm arm = SurfaceMotionArm::FullMultimodalSurfaceMotion;
    double voxel_size_m = 0.5;
    double occlusion_margin_m = 0.25;
    double min_pass_cos = 0.20;
    double min_clear_range_m = 0.30;
    double max_visibility_range_m = 25.0;
    double ray_support_margin_m = 0.08;

    // 几何平面估计与亚体素特征
    uint32_t min_plane_support = 4;
    uint32_t min_subvoxel_support = 3;
    uint32_t min_motion_support_points = 6;
    uint32_t min_normal_support = 40;
    double max_plane_thickness_m = 0.10;
    double geometry_decay = 0.85;
    double drift_decay = 0.90;
    double depth_scale_m = 0.05;
    double drift_scale_m = 0.10;
    double plane_velocity_scale_mps = 0.12;
    double normal_angle_rate_scale_rad_s = 1.00;
    double normal_max_thickness_m = 0.04;
    double support_norm_reference = 8.0;
    double support_norm_cap = 3.0;
    double plane_match_radius_m = 0.12;
    uint32_t plane_min_matches = 6;
    double plane_inlier_ratio = 0.80;
    double plane_min_coherence = 0.80;
    double plane_translation_agreement_ratio = 0.50;
    double plane_translation_agreement_m = 0.03;
    double drift_step_min_m = 0.008;
    double max_plane_jump_m = 0.035;
    double max_offset_mad_m = 0.030;
    double motion_max_plane_thickness_m = 0.06;
    double min_motion_plane_weight = 16.0;
    double min_motion_support_ratio = 1.35;

    // 视觉流与光度特征
    double flow_scale_px = 1.0;
    double pose_rotation_sigma_rad = 0.0020;
    double pose_translation_sigma_m = 0.0040;
    double flow_sigma_k = 1.5;
    double lk_pixel_sigma = 2.0;
    double flow_min_grad_energy = 6.0;
    double flow_min_zncc = 0.50;
    double texture_huber_sigma = 3.0;
    double texture_zncc_scale = 0.35;
    double texture_min_grad_energy = 4.0;
    double texture_min_zncc = 0.20;
    int lk_max_iterations = 5;
    double lk_max_step_px = 2.0;
    double lk_convergence_px = 0.02;
    double aperture_ratio = 0.05;
    double flow_max_residual_px = 28.0;
    double flow_coarse_step_px = 4.0;
    double flow_coarse_search_radius_px = 24.0;
    int flow_coarse_subsample = 2;
    double camera_occlusion_margin_m = 0.25;
    int camera_occlusion_radius_px = 6;
    int camera_depth_cell_px = 4;

    // 五维运动证据权重与贝叶斯后验
    double weight_depth = 1.0;
    double weight_plane = 1.0;
    double weight_flow = 1.2;
    double weight_texture = 0.35;
    double initial_log_odds = 0.0;
    double log_odds_min = -4.0;
    double log_odds_max = 4.0;
    double q_static_threshold = 0.75;
    double q_matching_threshold = 0.60;
    double static_support_gain = 0.40;
    double static_motion_ceiling = 0.25;
    double motion_penalty_gain = 1.80;
    double visibility_pass_penalty = 1.00;
    uint32_t static_confirm_frames = 4;
    uint32_t moving_confirm_frames = 2;
    uint32_t relocation_stable_frames = 5;
    double relocation_support_gain = 0.50;
    double relocation_component_ceiling = 0.50;
    uint32_t disappear_confirm_passes = 2;
    bool admit_relocated_stopped = true;
    double independent_view_distance_m = 0.15;
    double independent_view_angle_rad = 0.20;
    uint32_t min_free_observations = 2;
    int64_t free_recent_window_ns = 1'000'000'000;

    // 视觉历史块与评测探针上限
    size_t max_patches_per_surface = 8;
    size_t max_motion_patches_per_frame = 256; // 独立的运动判定预算，不受留出评分开关影响
    size_t max_visual_probes_per_frame = 256;

    // 因果留出静态预测评测参数（与 Stage 1 同口径）
    double lidar_sigma_floor_m = 0.03;
    double visual_sigma_floor = 6.0;
    double max_point_to_plane_m = 0.5;
    bool evaluate_heldout = true;
    bool emit_decisions = false;
    bool lidar_points_have_static_labels = true; // 观测流是否带逐点静态标签；无标签外部扫描仅作匹配覆盖诊断，不计入留出 E
};

// 单表面本帧决策记录。新表面可获得静态候选资格，但本帧须另有先验平面才能匹配。
struct SurfaceMotionDecision {
    uint64_t surface_id = 0;
    SurfaceMotionState state = SurfaceMotionState::NewlyAppearedForeground;
    double log_odds = 0.0;
    double static_probability = 0.5;
    MotionInconsistencyVector inconsistency;
    bool admit_for_matching = false;
    bool occlusion_protected = false;
    bool observed = false;
};

// 单表面完整状态查询记录。
struct SurfaceMotionRecord {
    uint64_t surface_id = 0;
    VoxelKey voxel_key{};
    SurfaceMotionState state = SurfaceMotionState::NewlyAppearedForeground;
    double log_odds = 0.0;
    double static_probability = 0.5;
    MotionInconsistencyVector inconsistency;
    bool admit_for_matching = false;
    bool occlusion_protected = false;
    bool appeared_in_verified_free_space = false;
    bool plane_valid = false;
    Eigen::Vector3d center_W = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal_W = Eigen::Vector3d::UnitZ();
    double support_weight = 0.0;
    uint32_t observations = 0;
    uint32_t stable_static_frames = 0;
    uint32_t independent_free_passes = 0;
    int64_t first_seen_ns = 0;
    int64_t last_seen_ns = 0;
    int64_t state_since_ns = 0;
    int64_t existence_first_seen_ns = 0;
    int64_t existence_last_seen_ns = 0;
};

// 单帧因果处理输出：先产出匹配前决策与留出预测指标，再把观测并入 M_t。
struct SurfaceMotionFrameResult {
    int64_t stamp_ns = 0;
    size_t prior_surfaces = 0;
    size_t observed_surfaces = 0;
    size_t newly_appeared_surfaces = 0;
    size_t static_background = 0;
    size_t newly_appeared_foreground = 0;
    size_t moving_foreground = 0;
    size_t temporary_occlusion = 0;
    size_t disappeared_structure = 0;
    size_t relocated_stopped = 0;
    size_t admitted_surfaces = 0;
    size_t rejected_surfaces = 0;
    size_t moving_foreground_rejected = 0;
    size_t newly_appeared_isolated = 0;
    size_t disappeared_rejected = 0;
    size_t occlusion_protected_surfaces = 0;
    size_t prior_trusted_static_surfaces = 0;
    size_t prior_trusted_static_retained = 0;
    size_t prematch_rejected_lidar_points = 0;
    size_t prematch_rejected_visual_patches = 0;
    size_t prematch_rejected_dynamic_flagged_points = 0;
    size_t matched_dynamic_flagged_points = 0; // 只作事后泄漏计数，不进入静态预测误差

    size_t lidar_total_probes = 0;
    size_t lidar_matched_probes = 0;
    size_t lidar_labeled_probes = 0;
    size_t lidar_labeled_matched_probes = 0;
    double lidar_labeled_capped_nis_sum = 0.0;
    double lidar_nis_sum = 0.0;
    double lidar_capped_nis_sum = 0.0;
    double lidar_abs_sum = 0.0;
    double lidar_sq_sum = 0.0;

    size_t visual_total_probes = 0;
    size_t visual_matched_probes = 0;
    size_t visual_occluded_probes = 0;
    double visual_nis_sum = 0.0;
    double visual_capped_nis_sum = 0.0;
    double visual_rmse_sum = 0.0;
    double visual_zncc_sum = 0.0;
    double visual_pixel_sq_sum = 0.0;
    size_t visual_pixel_count = 0;

    size_t flow_patches_evaluated = 0;
    size_t flow_patches_reliable = 0;
    double flow_abs_sum_px = 0.0;

    std::vector<SurfaceMotionDecision> decisions;
};

// 严格因果多模态表面运动估计器：process_frame 内部先以 M_{t-1} 计算特征与后验，
// 再做匹配前门控与留出评测，最后才把当前帧并入 M_t。
class SurfaceMotionTracker {
  public:
    explicit SurfaceMotionTracker(SurfaceMotionConfig config = {});
    ~SurfaceMotionTracker();
    SurfaceMotionTracker(SurfaceMotionTracker &&) noexcept;
    SurfaceMotionTracker &operator=(SurfaceMotionTracker &&) noexcept;
    SurfaceMotionTracker(const SurfaceMotionTracker &) = delete;
    SurfaceMotionTracker &operator=(const SurfaceMotionTracker &) = delete;

    void reset();

    // 输入时钟回退或重复视为新序列，丢弃原序列的全部历史；正式评测入口拒绝乱序。
    // reference_T_W_I 非空时使用参考世界位姿替换在线位姿，相机外参从在线帧反推。
    [[nodiscard]] SurfaceMotionFrameResult
    process_frame(const ObservationFrameRecord &frame,
                  const Eigen::Isometry3d *reference_T_W_I = nullptr);

    [[nodiscard]] std::optional<SurfaceMotionRecord> lookup_surface(uint64_t surface_id) const;
    [[nodiscard]] std::vector<SurfaceMotionRecord> records() const;
    [[nodiscard]] size_t surface_count() const noexcept;
    [[nodiscard]] const SurfaceMotionConfig &config() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// 按消融臂构造配置（共享默认参数，仅切换 arm）。
[[nodiscard]] SurfaceMotionConfig make_surface_motion_config(SurfaceMotionArm arm);

} // 命名空间 embodied_navigation::unified_map
