#pragma once

#include "embodied_navigation/unified_map_core/multimodal_surface_motion.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace embodied_navigation::unified_map::motion_detail {

// 视觉参考块的历史快照，独立于当前帧观测。
using SampledPatch = VisualPatchObservation;

// 已在评估位姿下完成坐标变换的当前帧点、射线与视觉块。
struct TransformedPoint {
    Eigen::Vector3d point_W = Eigen::Vector3d::Zero();
    uint64_t surface_id = 0;
    bool is_static = true;
    bool foreground_occluder = false;
};

struct TransformedRay {
    Eigen::Vector3d origin_W = Eigen::Vector3d::Zero();
    Eigen::Vector3d hit_W = Eigen::Vector3d::Zero();
    bool is_hit = true;
    bool in_fov = true;
};

// 当前帧相机视图与近景深度栅格，用于视觉预测和前景遮挡保护。
struct CameraView {
    bool valid = false;
    Eigen::Isometry3d T_C_W = Eigen::Isometry3d::Identity();
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double exposure_a = 1.0;
    double exposure_b = 0.0;
    const GrayImageView *gray = nullptr;
    int cell_px = 4;
    int grid_width = 0;
    int grid_height = 0;
    std::vector<float> min_depth;

    // 将当前帧激光点与命中射线端点投影到相机深度栅格，保存每格最近深度。
    void build_depth_grid(const std::vector<TransformedPoint> &points,
                          const std::vector<TransformedRay> &rays);
    // 查询预测像素邻域内是否存在近于期望深度 margin 的实测前景点。
    [[nodiscard]] bool near_occluded(const Eigen::Vector2d &uv, double predicted_depth,
                                     double margin_m, int radius_px) const;
};

// 单帧点簇几何摘要。
struct ClusterGeometry {
    bool valid = false;
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d eigen_asc = Eigen::Vector3d::Zero();
    double thickness = 0.0;
    double max_radius = 0.0;
    size_t count = 0;
};

[[nodiscard]] ClusterGeometry summarize_cluster(const std::vector<Eigen::Vector3d> &points);

// 用于亚体素几何特征计算的历史平面与漂移状态。
struct GeometryPrior {
    bool plane_valid = false;
    Eigen::Vector3d center_W = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal_W = Eigen::Vector3d::UnitZ();
    double plane_variance = 1e-5;
    double support_radius_m = 0.0;
    double support_weight = 0.0;
    Eigen::Vector3d drift_W = Eigen::Vector3d::Zero();
    double monotonic_normal_drift_m = 0.0;
    double last_normal_offset_m = 0.0;
    Eigen::Vector3d last_center_W = Eigen::Vector3d::Zero();
    const std::vector<Eigen::Vector3d> *prev_points = nullptr;
};

struct GeometryMotionResult {
    bool evaluated = false;
    bool plane_evaluated = false;
    double e_depth = 0.0;
    double e_plane = 0.0;
    double normal_offset_m = 0.0;
    double inplane_velocity_mps = 0.0;
    double normal_angle_rate_rad_s = 0.0;
    double monotonic_normal_drift_m = 0.0;
    double last_normal_offset_m = 0.0;
    Eigen::Vector3d drift_W = Eigen::Vector3d::Zero();
};

// 严格基于 M_{t-1} 平面与当前帧点簇计算 e_depth、e_plane，并更新单调漂移累积。
[[nodiscard]] GeometryMotionResult evaluate_geometry_motion(
    const SurfaceMotionConfig &config, const GeometryPrior &prior,
    const std::vector<Eigen::Vector3d> &points, const ClusterGeometry &current,
    double dt_s);

// 单历史视觉块的预测采样、近景遮挡、LK 残余流与光度特征结果。
struct PatchMotionResult {
    bool predicted = false;
    bool predicted_sampled = false;
    bool occluded = false;
    double predicted_rmse = 0.0;
    double predicted_zncc = 0.0;
    double predicted_pixel_sq_sum = 0.0;
    size_t predicted_pixel_count = 0;

    bool flow_reliable = false;
    double e_flow = 0.0;
    double e_texture = 0.0;
    double flow_raw_px = 0.0;
    double flow_obs_px = 0.0;
    double flow_noise_px = 0.0;
    Eigen::Vector2d shift_px = Eigen::Vector2d::Zero();
    double aligned_zncc = 0.0;
    double aligned_rmse = 0.0;
    double aligned_huber_mean = 0.0;
    double grad_energy = 0.0;
    double aperture_ratio = 0.0;
    double predicted_depth_m = 0.0;
    Eigen::Vector2d predicted_uv = Eigen::Vector2d::Zero();
};

// 以先验平面单应投影历史参考块到当前相机，并执行近景遮挡判断、亚像素 LK 对齐与光度/流特征计算。
// run_lk 为 false 时仍做预测采样与遮挡判断（用于 Arm 1/2 的留出评测和遮挡保护）。
[[nodiscard]] PatchMotionResult evaluate_patch_motion(
    const SurfaceMotionConfig &config, const SampledPatch &ref,
    const Eigen::Vector3d &plane_center_W, const Eigen::Vector3d &plane_normal_W,
    const CameraView &camera, bool run_lk);

// 单表面跨帧状态与 M_{t-1} 几何；由核心编排层持有，状态转移独立实现在 multimodal_motion_state.cpp。
struct SurfaceState {
    uint64_t surface_id = 0;
    VoxelKey voxel_key{};
    SurfaceMotionState state = SurfaceMotionState::NewlyAppearedForeground;
    double log_odds = 0.0;
    double q = 0.5;
    bool admit = false;
    bool occlusion_protected = false;
    bool restart_geometry = false; // 旧结构消失后再占据，提交时废弃旧几何和纹理
    bool appeared_in_verified_free_space = false;
    bool relocated_object = false;
    MotionInconsistencyVector e{};
    uint32_t observations = 0;
    uint32_t stable_static_frames = 0;
    uint32_t motion_confirmations = 0;
    uint32_t independent_free_passes = 0;
    int64_t first_seen_ns = 0;
    int64_t last_seen_ns = 0;
    int64_t state_since_ns = 0;
    int64_t existence_first_seen_ns = 0;
    int64_t existence_last_seen_ns = 0;
    Eigen::Vector3d last_pass_origin_W = Eigen::Vector3d::Zero();
    bool has_pass_origin = false;

    // 累积二阶矩与由它派生的 M_{t-1} 平面几何。
    double weight = 0.0;
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    Eigen::Matrix3d outer = Eigen::Matrix3d::Zero();
    bool plane_valid = false;
    Eigen::Vector3d center_W = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal_W = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d eigen_asc = Eigen::Vector3d::Zero();
    double plane_variance = 1e-5;
    double support_radius_m = 0.0;
    int64_t last_geometry_ns = 0;

    // 亚体素单调漂移累积与最近一帧支撑点（供跨帧对应点位移稳健估计）。
    Eigen::Vector3d drift_W = Eigen::Vector3d::Zero();
    double monotonic_normal_drift_m = 0.0;
    double last_normal_offset_m = 0.0;
    Eigen::Vector3d last_center_W = Eigen::Vector3d::Zero();
    std::vector<Eigen::Vector3d> last_points;

    std::deque<SampledPatch> patches;
};

// 只接受体素段与先验支撑盘内的射线交点，防止把平面延长线错误地当成被遮挡的墙。
[[nodiscard]] std::optional<double> range_to_supported_plane(
    const SurfaceMotionConfig &config, const SurfaceState &st, const Eigen::Vector3d &origin,
    const Eigen::Vector3d &direction, double seg_enter, double seg_exit);

// 单帧射线几何状态计数。
struct RayEvidence {
    uint32_t consistent = 0;
    uint32_t pass = 0;
    uint32_t occluded = 0;
    bool has_pass = false;
    Eigen::Vector3d pass_origin = Eigen::Vector3d::Zero();
};

// 已验证自由体素证据：多帧射线穿越计数与最近验证时刻。
struct FreeVoxelEvidence {
    uint32_t observations = 0;
    int64_t last_stamp_ns = 0;
};

// 单帧单表面视觉证据汇总。
struct SurfaceVisualEvidence {
    uint32_t occluded_count = 0;
    double e_flow = 0.0;
    double e_texture = 0.0;
};

// 单条历史视觉块的留出评测结果。
struct VisualProbeEval {
    uint64_t surface_id = 0;
    bool sampled = false;
    bool occluded = false;
    double nis = 0.0;
    double rmse = 0.0;
    double zncc = 0.0;
    double pixel_sq_sum = 0.0;
    size_t pixel_count = 0;
};

inline double sigmoid_value(double value) {
    if (value >= 0.0) {
        return 1.0 / (1.0 + std::exp(-value));
    }
    const double e = std::exp(value);
    return e / (1.0 + e);
}

inline double logit_value(double probability) {
    const double p = std::max(1e-6, std::min(1.0 - 1e-6, probability));
    return std::log(p / (1.0 - p));
}

inline double clamp_value(double value, double low, double high) {
    return std::max(low, std::min(high, value));
}

inline bool is_trusted_static_state(SurfaceMotionState state, double probability,
                                    double threshold) {
    const bool state_ok = state == SurfaceMotionState::StaticBackground ||
                          state == SurfaceMotionState::RelocatedStoppedObject ||
                          state == SurfaceMotionState::TemporaryOcclusion;
    return state_ok && probability >= threshold;
}

// 使用三维 DDA 收集每个先验表面的未遮挡穿空、前景遮挡与一致命中射线证据，并记录自由体素。
void collect_ray_evidence(
    const SurfaceMotionConfig &config, const std::vector<TransformedRay> &rays,
    const std::unordered_map<uint64_t, SurfaceState> &states,
    const std::unordered_map<VoxelKey, std::vector<uint64_t>, VoxelKeyHash> &voxel_index,
    std::unordered_map<uint64_t, RayEvidence> &evidence, std::vector<VoxelKey> &frame_free_voxels);

// 按三臂消融规则对单个先验表面执行特征融合、贝叶斯后验与六态状态转移。
void update_prior_surface_state(const SurfaceMotionConfig &config, SurfaceState &st,
                                int64_t stamp_ns, const std::vector<Eigen::Vector3d> *points,
                                const ClusterGeometry *cluster, const RayEvidence *ray_ev,
                                const SurfaceVisualEvidence *vis_ev);

// 将当前帧点簇并入累积二阶矩并重算 M_t 平面几何与支撑范围。
void recompute_surface_geometry(const SurfaceMotionConfig &config, SurfaceState &st,
                                const ClusterGeometry &current,
                                const Eigen::Vector3d &sensor_origin, int64_t stamp_ns);

// 选取近期历史视觉参考块，执行留出预测采样、近景遮挡判断与（Arm 3）亚像素流/光度特征。
void evaluate_visual_evidence(
    const SurfaceMotionConfig &config, const std::unordered_map<uint64_t, SurfaceState> &states,
    const std::vector<uint64_t> &prior_ids, const std::unordered_set<uint64_t> &prior_set,
    const CameraView &camera, SurfaceMotionFrameResult &result,
    std::unordered_map<uint64_t, SurfaceVisualEvidence> &visual_evidence,
    std::vector<VisualProbeEval> &probes);

} // 命名空间 embodied_navigation::unified_map::motion_detail
