#pragma once
// 统一自由射线几何预检：供前端主图入账前过滤与观测挂钩复核共用同一套有限体素 + 精确平面求交判据。
#include <cmath>
#include <cstdint>

#include <Eigen/Core>

#include "embodied_navigation/unified_map_core/ray_traversal.hpp"
#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"

namespace embodied_navigation::live_frontend {

// 用世界系自由射线端点 (origin_W, hit_W) 与目标 surface_id 复核是否真实穿空在线地图表面：
// 目标表面必须已存在于在线地图、有效且未分裂，射线须在有效量程内精确穿过表面编码体素，
// 且平面交点落格并满足掠射角与遮挡安全余量。config 默认值与前端在线可逆地图配置一致。
[[nodiscard]] inline bool validate_online_free_ray(
    uint64_t surface_id, const Eigen::Vector3d &origin_W, const Eigen::Vector3d &hit_W,
    const embodied_navigation::unified_map::UnifiedReversibleMap &online_map,
    const embodied_navigation::unified_map::UnifiedMapConfig &config = {}) {
    using namespace embodied_navigation::unified_map;
    VoxelKey voxel_key{};
    uint8_t slot = 0;
    if (surface_id == 0 || !decode_surface_id(surface_id, voxel_key, slot)) return false;
    if (!origin_W.allFinite() || !hit_W.allFinite()) return false;
    const Eigen::Vector3d ray_vector = hit_W - origin_W;
    const double measured_range = ray_vector.norm();
    const double max_clear_range = measured_range - config.occlusion_margin_m;
    if (!std::isfinite(measured_range) || !(measured_range > config.min_clear_range_m) ||
        !std::isfinite(max_clear_range) || !(max_clear_range > config.min_clear_range_m)) {
        return false;
    }
    const Eigen::Vector3d ray_dir = ray_vector / measured_range;
    // 用与在线消费一致的 DDA 遍历确认射线确实经过目标体素并取得有限体素段 [seg_enter, seg_exit]。
    bool segment_found = false;
    double seg_enter = 0.0;
    double seg_exit = 0.0;
    traverse_ray_voxels_dda(
        origin_W, ray_dir, config.min_clear_range_m, max_clear_range, config.voxel_size_m,
        [&](const VoxelKey &key, double enter, double exit) {
            if (!(key == voxel_key)) return true;
            seg_enter = enter;
            seg_exit = exit;
            segment_found = true;
            return false;
        });
    if (!segment_found) return false;
    // 每条自由射线至多查询一次在线表面，避免在体素遍历中重复加锁查询。
    const auto surface = online_map.get_surface(surface_id);
    return surface &&
           test_ray_voxel_surface_clearance(
               *surface, voxel_key, origin_W, ray_dir, seg_enter, seg_exit,
               config.voxel_size_m, config.min_clear_range_m, max_clear_range, measured_range,
               config.occlusion_margin_m, config.min_pass_cos);
}

} // 命名空间 embodied_navigation::live_frontend
