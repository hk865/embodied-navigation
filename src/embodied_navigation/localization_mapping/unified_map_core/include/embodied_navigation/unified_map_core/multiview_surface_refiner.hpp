#pragma once

#include "embodied_navigation/unified_map_core/surface_observation.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace embodied_navigation::unified_map {

// 重访与多视角表面优化四组对照：A 仅激光几何、B 激光几何加纹理平均、
// C 固定位姿联合激光与光度、D 局部位姿与表面联合优化。
enum class MultiviewRefinementMode : uint8_t {
    LidarGeometryOnly = 0,
    LidarPlusTextureAverage = 1,
    JointLidarVisualFixedPose = 2,
    JointLidarVisualLocalPose = 3,
};

[[nodiscard]] const char *multiview_mode_label(MultiviewRefinementMode mode) noexcept;
[[nodiscard]] const char *multiview_mode_name(MultiviewRefinementMode mode) noexcept;

// 无 keyframe 编号帧的高位兜底键，避免与真实 keyframe_id 冲突。
inline constexpr uint64_t kFallbackObservationKeyBit = 1ULL << 63;

// 以 keyframe_id 索引观测；帧未生成关键帧号时使用带高位标记的 scan_seq。
[[nodiscard]] inline uint64_t observation_key_for_frame(
    const ObservationFrameRecord &frame) noexcept {
    return frame.keyframe_id != 0 ? frame.keyframe_id
                                  : (kFallbackObservationKeyBit | frame.scan_seq);
}

// 10 标量齐次二阶矩 C = [[Q, s], [s^T, N]]，Q=Σwpp^T、s=Σwp、N=Σw。
struct Moment10d {
    Eigen::Matrix3d Q = Eigen::Matrix3d::Zero();
    Eigen::Vector3d s = Eigen::Vector3d::Zero();
    double N = 0.0;

    [[nodiscard]] static Moment10d from_cluster(const Cluster10d &cluster) noexcept;
    [[nodiscard]] Eigen::Matrix4d homogeneous() const noexcept;
    [[nodiscard]] Moment10d transformed(const Eigen::Isometry3d &T_target_source) const noexcept;
    [[nodiscard]] double point_count_weight() const noexcept { return N; }
    Moment10d &operator+=(const Moment10d &other) noexcept;
    Moment10d &operator-=(const Moment10d &other) noexcept;
};

// 单个关键帧的原始激光证据：raw_cluster_I 为不可变局部量测，moment_W 为派生世界二阶矩 C_jk。
struct KeyframeLidarEvidence {
    uint64_t keyframe_id = 0;
    uint64_t scan_seq = 0;
    uint64_t raw_keyframe_id = 0;
    int64_t stamp_ns = 0;
    Eigen::Isometry3d T_W_I = Eigen::Isometry3d::Identity();
    Cluster10d raw_cluster_I;
    Moment10d moment_W;
};

// 原始视觉参考观测：保留参考灰度块、曝光与裁剪 ROI，任何几何后验更新不得回写。
struct RawVisualObservation {
    uint64_t keyframe_id = 0;
    uint64_t scan_seq = 0;
    uint64_t visual_point_id = 0;
    int64_t stamp_ns = 0;
    Eigen::Isometry3d T_C_W = Eigen::Isometry3d::Identity();
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double exposure_a = 1.0;
    double exposure_b = 0.0;
    double intensity_sigma = 6.0;
    double gradient_energy = 0.0;
    Eigen::Vector3d point_W = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal_W = Eigen::Vector3d::UnitZ();
    Eigen::Vector2d uv_px = Eigen::Vector2d::Zero();
    Eigen::Vector2d grad_uv = Eigen::Vector2d::Zero();
    uint8_t patch_side = 0;
    std::vector<float> reference_patch;
    GrayImageView roi;
    int roi_x0 = 0;
    int roi_y0 = 0;
};

// 单个表面的原始证据仓：激光按 keyframe_id 索引，视觉按时间顺序保留并有界裁剪。
struct SurfaceEvidence {
    uint64_t surface_id = 0;
    std::map<uint64_t, KeyframeLidarEvidence> lidar_by_keyframe;
    std::vector<RawVisualObservation> visual_observations;
    std::map<uint64_t, uint32_t> track_counts;
    std::map<uint64_t, double> track_grad_sums;
    uint64_t observation_count = 0;
    Moment10d raw_total_moment_W;
};

// 共享表面后验几何：n 为单位法向，plane 方程 n^T(x - center)=0，offset=-n^T center。
struct SurfaceGeometry {
    bool valid = false;
    Eigen::Vector3d center_W = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal_W = Eigen::Vector3d::UnitZ();
    double offset_W = 0.0;
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    Eigen::Vector3d eigenvalues = Eigen::Vector3d::Zero();
    double thickness_m = 0.0;
    double spectral_gap = 0.0;
    uint64_t point_count = 0;
};

// 在发布平面的切空间内消去亮度偏置与相机位姿不确定性，保留未阻尼的法方程。
struct MarginalPlaneSystem {
    Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
    Eigen::Vector3d gradient = Eigen::Vector3d::Zero();
};

// 单表面优化后验；原始证据始终保存在 SurfaceEvidence 中不被覆盖。
struct RefinedSurface {
    uint64_t surface_id = 0;
    MultiviewRefinementMode mode = MultiviewRefinementMode::LidarGeometryOnly;
    SurfaceGeometry geometry;
    uint64_t version = 0;
    uint64_t observation_count = 0;
    bool accepted = false;
    std::string status;
    double lidar_cost = 0.0;
    double visual_cost = 0.0;
    double prior_cost = 0.0;
    double joint_cost = 0.0;
    size_t lidar_views_used = 0;
    size_t visual_views_used = 0;
    size_t visual_tracks = 0;
    size_t visual_observation_count = 0;
    uint64_t primary_track_id = 0;
    std::vector<float> appearance_patch;
    uint64_t appearance_reference_keyframe = 0;
    std::map<uint64_t, Eigen::Isometry3d> local_pose_corrections;
    std::map<uint64_t, Moment10d> corrected_moments;
    SurfaceGeometry corrected_lidar_geometry;
    std::optional<MarginalPlaneSystem> marginal_plane;
};

// 一次 refine_surface 调用的结果摘要。
struct RefinementResult {
    bool updated = false;
    bool accepted = false;
    double lidar_cost = 0.0;
    double visual_cost = 0.0;
    double prior_cost = 0.0;
    double joint_cost = 0.0;
    size_t lidar_views = 0;
    size_t visual_views = 0;
    std::string status;
};

// 留出下一帧视觉探针的单块重投影预测指标。
struct VisualPrediction {
    bool matched = false;
    size_t sample_count = 0;
    double photometric_rmse = 0.0;
    double zncc = 0.0;
    double nis = 0.0;
    size_t historical_views = 0;
};

// 多视角重访优化配置：鲁棒核、视差/梯度门限、位姿先验与优化步长约束。
struct MultiviewRefinerConfig {
    uint32_t min_lidar_points = 5;
    double min_spectral_gap = 1e-4;
    double max_plane_thickness_m = 0.12;
    double lidar_sigma_m = 0.03;
    double lidar_huber_delta_m = 0.03;
    size_t visual_roi_extent_px = 24;
    size_t max_visual_views = 8;
    size_t max_appearance_views = 8;
    size_t max_visual_observations_per_surface = 256;
    double min_parallax_ratio = 0.04;
    double min_grad_energy = 20.0;
    double visual_sigma_floor = 6.0;
    double visual_huber_delta_gray = 10.0;
    double visual_weight = 0.2;
    double min_view_weight = 0.05;
    double photometric_bias_sigma = 10.0;
    double pose_prior_rotation_sigma_rad = 0.02;
    double pose_prior_translation_sigma_m = 0.02;
    double odom_prior_rotation_sigma_rad = 0.08;
    double odom_prior_translation_sigma_m = 0.10;
    size_t max_local_keyframes = 6;
    int max_iterations = 6;
    double max_geometry_step_phi = 0.20;
    double max_geometry_step_d_m = 0.15;
    double max_pose_step_rotation_rad = 0.05;
    double max_pose_step_translation_m = 0.05;
    double min_relative_improvement = 1e-10;
    int line_search_steps = 3;
    uint32_t min_visual_samples = 8;
    bool enable_visual = true; // 预扫参考法向时关闭视觉写入以节省内存
};

// 多视角重访表面优化器：严格分离原始逐关键帧证据与共享后验估计。
class MultiviewSurfaceRefiner {
  public:
    explicit MultiviewSurfaceRefiner(MultiviewRefinementMode mode,
                                     MultiviewRefinerConfig config = {});

    // 摄入一帧因果观测（位姿使用评测位姿）；返回本帧触及的表面编号升序列表。
    [[nodiscard]] std::vector<uint64_t> ingest_frame(
        const ObservationFrameRecord &frame, const Eigen::Isometry3d &T_W_I_eval,
        const Eigen::Isometry3d &T_C_W_eval);

    // 对单表面按当前组执行一次优化；接受严格降低联合目标的后验更新。
    [[nodiscard]] RefinementResult refine_surface(uint64_t surface_id);

    // 对全部表面执行优化，返回调用次数。
    size_t refine_all_surfaces();

    // 仅由当前表面原始激光矩合成 A 组几何（A/B 与参考法向使用）。
    [[nodiscard]] SurfaceGeometry lidar_geometry_only(uint64_t surface_id) const;

    [[nodiscard]] std::optional<RefinedSurface> posterior(uint64_t surface_id) const;
    [[nodiscard]] const SurfaceEvidence *evidence(uint64_t surface_id) const;
    [[nodiscard]] const KeyframeLidarEvidence *raw_lidar_observation(
        uint64_t surface_id, uint64_t keyframe_id) const;
    [[nodiscard]] std::vector<uint64_t> surface_ids() const;
    [[nodiscard]] const MultiviewRefinerConfig &config() const noexcept { return config_; }
    [[nodiscard]] MultiviewRefinementMode mode() const noexcept { return mode_; }

    // 留出下一帧视觉块预测：历史同轨观测经后验平面单应投影到目标相机。
    [[nodiscard]] VisualPrediction evaluate_heldout_visual(
        uint64_t surface_id, uint64_t visual_point_id, const GrayImageView &target_image,
        const Eigen::Isometry3d &target_T_C_W, double fx, double fy, double cx, double cy,
        double target_exposure_a, double target_exposure_b) const;

  private:
    MultiviewRefinementMode mode_;
    MultiviewRefinerConfig config_;
    std::map<uint64_t, SurfaceEvidence> evidence_;
    std::map<uint64_t, RefinedSurface> posteriors_;
};

} // 命名空间 embodied_navigation::unified_map
