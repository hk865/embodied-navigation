#pragma once

// 距离与入射角自适应的多表面物理地图：固定网格基线、同体素多槽位与完整距离自适应三种模式。

#include "embodied_navigation/unified_map_core/surface_observation.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace embodied_navigation::unified_map {

// 消融模式：逐级增加同体素多槽位、视觉辅助分面、远距联合与光束足迹空闲证据。
enum class AdaptiveMapMode : uint8_t {
    FixedGridBaseline = 0,   // 固定 0.5 m 单槽位，厚度超限即标 needs_split 失效
    IntraVoxelMultiSlot = 1, // 同体素 slot 0..7 分裂与不确定性合并，支持视觉辅助校验分面
    FullRangeAdaptive = 2,   // 额外启用距离/入射角不确定性、近距分解、远距联合与足迹空闲证据
};

// 模式英文标识：与 Python 评测和 JSON 字段共用。
[[nodiscard]] const char *adaptive_map_mode_name(AdaptiveMapMode mode) noexcept;

// 距离自适应地图配置：固定 0.5 m 网格，测距与角噪声为可调假设。
struct RangeAdaptiveConfig {
    // 网格与平面有效性
    double voxel_size_m = 0.5;
    double max_plane_thickness_m = 0.08;
    double min_spectral_gap = 1e-4;
    uint32_t min_plane_points = 5;
    uint32_t min_slot_points = 4;
    size_t max_slots = 8;
    // 生命周期（与统一可逆地图保持同一门槛）
    uint32_t active_min_hits = 2;
    uint32_t verify_min_hits = 3;
    int64_t verify_span_ns = 500'000'000;
    uint32_t dispute_passes = 1;
    uint32_t archive_passes = 2;
    // 传感器不确定性模型与距离分界
    double near_range_m = 4.0;
    double far_range_m = 10.0;
    double range_sigma_floor_m = 0.012;
    double range_sigma_relative = 0.002;
    double angular_sigma_rad = 0.0058;
    double incidence_min_cos = 0.2;
    double adaptive_split_min_m = 0.020;
    double adaptive_split_max_m = 0.045;
    double intra_split_trigger_m = 0.035;
    // 分裂与马氏合并
    double split_min_angle_rad = 0.2094395; // 12 度：几何显著分面的最小法向夹角
    double split_min_offset_m = 0.05;
    double split_max_improvement_ratio = 0.85;
    double merge_chi2_threshold = 9.21;
    double merge_max_angle_rad = 0.18;
    double merge_max_offset_m = 0.05;
    double merge_offset_floor_m = 0.012;
    double merge_normal_floor_rad = 0.05;
    // 远距 26 邻域大支撑联合
    double far_joint_cos_min = 0.99;
    double far_joint_offset_m = 0.04;
    double far_joint_part_thickness_m = 0.05;
    double far_joint_max_thickness_m = 0.05;
    uint32_t far_joint_min_points = 10;
    // 视觉分面辅助与重投影探针
    double visual_min_normal_cos = 0.6;
    double visual_scale_ratio = 0.5;
    double visual_min_contrast = 0.2;
    size_t max_patches_per_cell = 32;
    size_t max_patches_per_slot = 16;
    size_t max_visual_probes_per_frame = 256;
    // 光束足迹自适应空闲穿空
    double min_clear_range_m = 0.30;
    double min_pass_cos = 0.20;
    double base_occlusion_margin_m = 0.25;
    double beam_angular_divergence_rad = 0.0058;
    double footprint_margin_gain = 2.0;
    // 三模式共用留出匹配距离上限
    double max_point_to_plane_m = 0.5;
    bool enable_merge = true;
};

// 以已到达的有效命中射线更新激光相对 IMU 的原点，未触发建图的帧沿用历史外参。
[[nodiscard]] inline Eigen::Vector3d lidar_origin_in_imu(
    const ObservationFrameRecord &frame, const Eigen::Vector3d &previous) {
    for (const auto &ray : frame.rays) {
        if (ray.is_hit && ray.extrinsic_valid && ray.origin_I.allFinite()) return ray.origin_I;
    }
    return previous;
}

// 激光、视觉与结构统计统一距离桶，两个边界均归中距。
[[nodiscard]] inline size_t bucket_of_range(double range_m, const RangeAdaptiveConfig &config) {
    if (range_m < config.near_range_m) return 0;
    return range_m <= config.far_range_m ? 1 : 2;
}

// 对外只读表面槽位视图，供单测与结构统计检查。
struct RangeAdaptiveSurfaceView {
    uint64_t surface_id = 0;
    VoxelKey voxel_key{};
    uint8_t slot = 0;
    LifecycleState state = LifecycleState::Candidate;
    bool plane_valid = false;
    bool needs_split = false;
    Eigen::Vector3d center_W = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal_W = Eigen::Vector3d::UnitZ();
    double thickness_m = 0.0;
    double sigma_normal_m = 0.0;
    double mean_range_m = 0.0;
    double mean_cos_inc = 0.0;
    uint32_t point_count = 0;
    uint32_t hit_count = 0;
    uint32_t free_passes = 0;
};

// 单点留出预测结果：matched 表示存在可用平面，residual_m 为带符号点面距。
struct RangeAdaptiveLidarQuery {
    bool matched = false;
    bool far_joint = false;
    bool far_joint_attempted = false;
    double residual_m = 0.0;
    uint64_t surface_id = 0;
};

// 单条视觉重投影探针：携带参考块及其所属槽位平面。
struct RangeAdaptiveVisualProbe {
    uint64_t surface_id = 0;
    uint8_t slot = 0;
    Eigen::Vector3d center_W = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal_W = Eigen::Vector3d::UnitZ();
    VisualPatchObservation reference;
    double range_m = 0.0;
};

// 地图结构统计：分裂/合并/多槽位/远距联合与生命周期抖动计数。
struct RangeAdaptiveMapStats {
    size_t split_events = 0;
    size_t merge_events = 0;
    size_t weak_split_rollbacks = 0;
    size_t texture_assisted_splits = 0;
    size_t far_joint_voxels = 0;
    size_t needs_split_voxels = 0;
    size_t needs_split_surfaces = 0;
    size_t multi_slot_voxels = 0;
    size_t multi_slot_surfaces = 0;
    size_t multi_slot_active_surfaces = 0;
    size_t max_slots_used = 0;
    size_t candidate = 0;
    size_t active = 0;
    size_t verified = 0;
    size_t disputed = 0;
    size_t archived = 0;
    size_t dispute_events = 0;
    size_t archive_events = 0;
    size_t surfaces_ever_verified = 0;
    size_t free_rays_tested = 0;
    size_t free_ray_passes = 0;
    std::array<size_t, 3> multi_slot_surfaces_by_bucket{};
    std::array<size_t, 3> dispute_events_by_bucket{};
    std::array<size_t, 3> archive_events_by_bucket{};
    std::array<size_t, 3> surfaces_ever_verified_by_bucket{};
};

// 距离自适应表面地图：按因果顺序吸收观测帧，支持同体素多槽位查询与远距大支撑联合。
class RangeAdaptiveSurfaceMap {
  public:
    explicit RangeAdaptiveSurfaceMap(AdaptiveMapMode mode, RangeAdaptiveConfig config = {});
    ~RangeAdaptiveSurfaceMap();
    RangeAdaptiveSurfaceMap(RangeAdaptiveSurfaceMap &&) noexcept;
    RangeAdaptiveSurfaceMap &operator=(RangeAdaptiveSurfaceMap &&) noexcept;
    RangeAdaptiveSurfaceMap(const RangeAdaptiveSurfaceMap &) = delete;
    RangeAdaptiveSurfaceMap &operator=(const RangeAdaptiveSurfaceMap &) = delete;

    [[nodiscard]] AdaptiveMapMode mode() const noexcept;
    [[nodiscard]] const RangeAdaptiveConfig &config() const noexcept;

    // 以当前地图预测世界系点；本格可用则取最近槽位，远距低密度格回退 26 邻域联合大支撑。
    [[nodiscard]] RangeAdaptiveLidarQuery predict_point(const Eigen::Vector3d &point_W,
                                                        double range_m);
    // 收集当前帧可见、因果合法的视觉重投影探针（按表面编号与视觉点编号排序并限流）。
    [[nodiscard]] std::vector<RangeAdaptiveVisualProbe>
    collect_visual_probes(const ObservationFrameRecord &frame,
                          const Eigen::Isometry3d &T_C_W_eval,
                          const Eigen::Isometry3d &T_W_I_eval) const;
    // 因果入库单帧：仅准入关键帧写入激光正证据，视觉块全程累积，负射线按实际穿空重放。
    [[nodiscard]] bool ingest_frame(const ObservationFrameRecord &frame,
                                    const Eigen::Isometry3d &T_W_I_eval,
                                    const Eigen::Isometry3d &T_C_W_eval, bool use_ref_pose);
    [[nodiscard]] std::vector<RangeAdaptiveSurfaceView>
    surfaces_in_voxel(const VoxelKey &voxel_key) const;
    [[nodiscard]] RangeAdaptiveMapStats stats() const;
    [[nodiscard]] size_t voxel_count() const noexcept;
    [[nodiscard]] size_t surface_count() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // 命名空间 embodied_navigation::unified_map
