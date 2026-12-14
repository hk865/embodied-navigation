#pragma once

#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"
#include "embodied_navigation/unified_map_core/surface_observation.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace embodied_navigation::unified_map {

// 射线与体素边界/表面交点核验的几何容差（米）；仅用于吸收浮点边界舍入，不放宽真实穿透判据。
inline constexpr double kRayVoxelBoundaryTolerance = 1e-6;

// 标准 Amanatides & Woo 3D DDA：遍历 [t_min, t_max] 内射线经过的每个体素，回调签名 bool(const VoxelKey &, double seg_enter, double seg_exit)。
// 访问者返回 false 可提前终止；遍历保证每次回调严格满足 seg_enter < seg_exit，且区间精确对齐体素边界 key*vs..(key+1)*vs。
// 射线参数按 origin_W + t * ray_dir 解释：t_min/t_max 与 ray_dir 使用同一尺度，调用方通常传入单位方向使 t 表示米。
template <typename Visitor>
void traverse_ray_voxels_dda(const Eigen::Vector3d &origin_W, const Eigen::Vector3d &ray_dir,
                             double t_min, double t_max, double voxel_size_m,
                             Visitor &&visitor) {
    if (!origin_W.allFinite() || !ray_dir.allFinite() || !std::isfinite(t_min) ||
        !std::isfinite(t_max) || !(t_max > t_min) || !(voxel_size_m > 0.0) ||
        !std::isfinite(voxel_size_m)) {
        return;
    }
    const double dir_norm = ray_dir.norm();
    if (!(dir_norm > 1e-12) || !std::isfinite(dir_norm)) {
        return;
    }
    const double inv_vs = 1.0 / voxel_size_m;
    const Eigen::Vector3d start_W = origin_W + t_min * ray_dir;
    if (!start_W.allFinite()) {
        return;
    }
    // 先把网格坐标限制在 int64 可表示范围内，避免极端有限坐标在浮点转整数时产生未定义行为。
    const double cell_x = std::floor(start_W.x() * inv_vs);
    const double cell_y = std::floor(start_W.y() * inv_vs);
    const double cell_z = std::floor(start_W.z() * inv_vs);
    constexpr double kMaxGridCoordinate = 4.0e18;
    if (!std::isfinite(cell_x) || !std::isfinite(cell_y) || !std::isfinite(cell_z) ||
        std::abs(cell_x) >= kMaxGridCoordinate || std::abs(cell_y) >= kMaxGridCoordinate ||
        std::abs(cell_z) >= kMaxGridCoordinate) {
        return;
    }
    int64_t cell[3] = {static_cast<int64_t>(cell_x), static_cast<int64_t>(cell_y),
                       static_cast<int64_t>(cell_z)};
    const double origin_axis[3] = {origin_W.x(), origin_W.y(), origin_W.z()};
    const double dir_axis[3] = {ray_dir.x(), ray_dir.y(), ray_dir.z()};
    int step[3] = {0, 0, 0};
    double t_next[3] = {std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::infinity()};
    double t_delta[3] = {std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::infinity()};
    for (int axis = 0; axis < 3; ++axis) {
        if (dir_axis[axis] > 0.0) {
            step[axis] = 1;
            t_next[axis] =
                (static_cast<double>(cell[axis] + 1) * voxel_size_m - origin_axis[axis]) /
                dir_axis[axis];
            t_delta[axis] = voxel_size_m / dir_axis[axis];
        } else if (dir_axis[axis] < 0.0) {
            step[axis] = -1;
            t_next[axis] =
                (static_cast<double>(cell[axis]) * voxel_size_m - origin_axis[axis]) /
                dir_axis[axis];
            t_delta[axis] = voxel_size_m / (-dir_axis[axis]);
        }
    }
    double t_cur = t_min;
    // 迭代上限防御浮点舍入导致的异常步进；正常场景每个体素仅推进一次。
    for (size_t guard = 0; guard < 2000000 && t_cur < t_max; ++guard) {
        int min_axis = 0;
        double t_exit = t_next[0];
        if (t_next[1] < t_exit) {
            min_axis = 1;
            t_exit = t_next[1];
        }
        if (t_next[2] < t_exit) {
            min_axis = 2;
            t_exit = t_next[2];
        }
        if (t_exit > t_max) {
            t_exit = t_max;
        }
        if (t_exit > t_cur) {
            const VoxelKey key{cell[0], cell[1], cell[2]};
            if (!visitor(key, t_cur, t_exit)) {
                return;
            }
        }
        if (!(t_exit < t_max)) {
            break;
        }
        t_cur = std::max(t_min, t_next[min_axis]);
        cell[min_axis] += step[min_axis];
        t_next[min_axis] += t_delta[min_axis];
    }
}

// 精确计算射线 origin_W + t * ray_dir 与指定体素轴对齐包围盒的相交区间 [t_enter, t_exit]；
// ray_dir 须为单位方向使 t 以米计，返回 false 表示射线不经过该体素或区间退化。
[[nodiscard]] inline bool intersect_ray_voxel_aabb(const Eigen::Vector3d &origin_W,
                                                   const Eigen::Vector3d &ray_dir,
                                                   const VoxelKey &voxel_key,
                                                   double voxel_size_m, double &out_t_enter,
                                                   double &out_t_exit) {
    if (!origin_W.allFinite() || !ray_dir.allFinite() || !(voxel_size_m > 0.0) ||
        !std::isfinite(voxel_size_m) || !(ray_dir.norm() > 1e-12)) {
        return false;
    }
    const double origin_axis[3] = {origin_W.x(), origin_W.y(), origin_W.z()};
    const double dir_axis[3] = {ray_dir.x(), ray_dir.y(), ray_dir.z()};
    const int64_t key_axis[3] = {voxel_key.x, voxel_key.y, voxel_key.z};
    double t_enter = 0.0;
    double t_exit = std::numeric_limits<double>::infinity();
    for (int axis = 0; axis < 3; ++axis) {
        const double low = static_cast<double>(key_axis[axis]) * voxel_size_m;
        const double high = static_cast<double>(key_axis[axis] + 1) * voxel_size_m;
        const double o = origin_axis[axis];
        const double d = dir_axis[axis];
        if (std::abs(d) < 1e-12) {
            if (o < low || o > high) {
                return false;
            }
            continue;
        }
        double t0 = (low - o) / d;
        double t1 = (high - o) / d;
        if (t0 > t1) {
            std::swap(t0, t1);
        }
        t_enter = std::max(t_enter, t0);
        t_exit = std::min(t_exit, t1);
        if (!(t_exit > t_enter)) {
            return false;
        }
    }
    if (!std::isfinite(t_exit) || !(t_exit > t_enter)) {
        return false;
    }
    out_t_enter = t_enter;
    out_t_exit = t_exit;
    return true;
}

// 单个体素内经精确平面求交确认被真实穿空的表面命中结果。
struct ClearedSurfaceHit {
    uint64_t surface_id = 0;
    VoxelKey voxel_key{};
    double t_plane = 0.0;
};

// 锚定体素采用同一浮点边界容差，几何校验与净空决策分开。
[[nodiscard]] inline bool point_in_voxel(const Eigen::Vector3d &p_hit, const VoxelKey &voxel_key,
                                         double voxel_size_m) {
    const auto axis_inside = [&](int64_t key, double coordinate) {
        const double low = static_cast<double>(key) * voxel_size_m - kRayVoxelBoundaryTolerance;
        const double high =
            static_cast<double>(key + 1) * voxel_size_m + kRayVoxelBoundaryTolerance;
        return coordinate >= low && coordinate <= high;
    };
    return axis_inside(voxel_key.x, p_hit.x()) && axis_inside(voxel_key.y, p_hit.y()) &&
           axis_inside(voxel_key.z, p_hit.z());
}

// 法向已单位化。仅判断有限体素内的平面交点，不对遮挡或穿空作决定。
[[nodiscard]] inline bool intersect_ray_voxel_surface(
    const FusedSurfaceEstimate &surface, const Eigen::Vector3d &normal_W,
    const VoxelKey &voxel_key, const Eigen::Vector3d &origin_W, const Eigen::Vector3d &ray_dir,
    double seg_enter, double seg_exit, double voxel_size_m, double min_cos, double &t_plane) {
    const double denominator = ray_dir.dot(normal_W);
    if (!std::isfinite(denominator) || std::abs(denominator) < min_cos) return false;
    t_plane = (surface.center_W - origin_W).dot(normal_W) / denominator;
    if (!std::isfinite(t_plane) || t_plane < seg_enter - kRayVoxelBoundaryTolerance ||
        t_plane > seg_exit + kRayVoxelBoundaryTolerance) return false;
    return point_in_voxel(origin_W + t_plane * ray_dir, voxel_key, voxel_size_m);
}

// 校验候选平面是否在射线穿过指定体素段时被真实穿空：平面交距须落在体素段与有效量程内，交点须实际落格，并满足掠射角与遮挡安全余量。
[[nodiscard]] inline bool test_ray_voxel_surface_clearance(
    const FusedSurfaceEstimate &surface, const VoxelKey &voxel_key,
    const Eigen::Vector3d &origin_W, const Eigen::Vector3d &ray_dir, double seg_enter,
    double seg_exit, double voxel_size_m, double min_clear_range_m, double max_clear_range_m,
    double measured_range, double occlusion_margin_m, double min_pass_cos,
    double *out_t_plane = nullptr) {
    if (!surface.plane_valid || surface.needs_split) {
        return false;
    }
    if (!std::isfinite(seg_enter) || !std::isfinite(seg_exit) || !(seg_exit > seg_enter)) {
        return false;
    }
    if (!(voxel_size_m > 0.0) || !std::isfinite(voxel_size_m)) {
        return false;
    }
    if (!origin_W.allFinite() || !ray_dir.allFinite() || !surface.center_W.allFinite() ||
        !surface.normal_W.allFinite() || !std::isfinite(min_clear_range_m) ||
        !std::isfinite(max_clear_range_m) || !std::isfinite(measured_range) ||
        !std::isfinite(occlusion_margin_m) || !std::isfinite(min_pass_cos) ||
        !(max_clear_range_m >= min_clear_range_m)) {
        return false;
    }
    const double normal_norm = surface.normal_W.norm();
    if (!(normal_norm > 1e-9)) {
        return false;
    }
    const Eigen::Vector3d normal_W = surface.normal_W / normal_norm;
    double t_plane = 0.0;
    if (!intersect_ray_voxel_surface(surface, normal_W, voxel_key, origin_W, ray_dir,
                                     std::max(min_clear_range_m, seg_enter),
                                     std::min(max_clear_range_m, seg_exit), voxel_size_m,
                                     min_pass_cos, t_plane)) return false;
    if (!(t_plane > min_clear_range_m) ||
        !(measured_range > t_plane + occlusion_margin_m)) {
        return false;
    }
    if (out_t_plane != nullptr) {
        *out_t_plane = t_plane;
    }
    return true;
}

// 射线-体素净空核验结果：cleared 为真时 t_plane 为以米为尺度的平面交距。
struct RayVoxelClearanceResult {
    bool cleared = false;
    double t_plane = 0.0;
};

// 以原始自由射线端点与有限体素段执行精确平面求交净空核验；平面无效时一律判定未穿空。
[[nodiscard]] inline RayVoxelClearanceResult test_ray_voxel_surface_clearance(
    const Eigen::Vector3d &origin_W, const Eigen::Vector3d &hit_W, const VoxelKey &voxel_key,
    const Eigen::Vector3d &surface_center_W, const Eigen::Vector3d &surface_normal_W,
    bool plane_valid, double voxel_size_m, double min_clear_range_m, double min_pass_cos,
    double occlusion_margin_m, double seg_enter, double seg_exit) {
    RayVoxelClearanceResult result;
    const Eigen::Vector3d vec = hit_W - origin_W;
    const double measured_range = vec.norm();
    if (!std::isfinite(measured_range) || !(measured_range > min_clear_range_m)) {
        return result;
    }
    const double max_clear_range = measured_range - occlusion_margin_m;
    if (!std::isfinite(max_clear_range) || !(max_clear_range > min_clear_range_m)) {
        return result;
    }
    FusedSurfaceEstimate surface;
    surface.plane_valid = plane_valid;
    surface.needs_split = false;
    surface.center_W = surface_center_W;
    surface.normal_W = surface_normal_W;
    double t_plane = 0.0;
    if (!test_ray_voxel_surface_clearance(
            surface, voxel_key, origin_W, vec / measured_range, seg_enter, seg_exit,
            voxel_size_m, min_clear_range_m, max_clear_range, measured_range, occlusion_margin_m,
            min_pass_cos, &t_plane)) {
        return result;
    }
    result.cleared = true;
    result.t_plane = t_plane;
    return result;
}

// 在无底层入库路径（例如静态帧）下校验单条自由射线是否在表面编码体素内真实穿空。
[[nodiscard]] inline bool free_ray_clears_surface_in_encoded_voxel(
    const FusedSurfaceEstimate &surface, const Eigen::Vector3d &origin_W,
    const Eigen::Vector3d &hit_W, const UnifiedMapConfig &map_config) {
    if (!surface.plane_valid || surface.needs_split) {
        return false;
    }
    VoxelKey voxel_key{};
    uint8_t slot = 0;
    if (!decode_surface_id(surface.surface_id, voxel_key, slot)) {
        return false;
    }
    const Eigen::Vector3d vec = hit_W - origin_W;
    const double measured_range = vec.norm();
    if (!origin_W.allFinite() || !hit_W.allFinite() || !std::isfinite(measured_range) ||
        !(measured_range > map_config.min_clear_range_m)) {
        return false;
    }
    double seg_enter = 0.0;
    double seg_exit = 0.0;
    if (!intersect_ray_voxel_aabb(origin_W, vec / measured_range, voxel_key,
                                  map_config.voxel_size_m, seg_enter, seg_exit)) {
        return false;
    }
    return test_ray_voxel_surface_clearance(
               origin_W, hit_W, voxel_key, surface.center_W, surface.normal_W, true,
               map_config.voxel_size_m, map_config.min_clear_range_m, map_config.min_pass_cos,
               map_config.occlusion_margin_m, seg_enter, seg_exit)
        .cleared;
}

// 沿自由射线精确遍历 [min_clear_range_m, measured_range - occlusion_margin_m]，返回全部真实被穿空的已建档有效表面。
// 若射线未真实穿过任何有效表面则返回空集合，绝不为虚假格外交点生成负证据。
[[nodiscard]] inline std::vector<ClearedSurfaceHit> find_cleared_surfaces_dda(
    const UnifiedSurfaceLedger &ledger, const Eigen::Vector3d &origin_W,
    const Eigen::Vector3d &hit_W, const UnifiedMapConfig &map_config) {
    std::vector<ClearedSurfaceHit> hits;
    if (!origin_W.allFinite() || !hit_W.allFinite()) {
        return hits;
    }
    const Eigen::Vector3d vec = hit_W - origin_W;
    const double measured_range = vec.norm();
    if (!std::isfinite(measured_range) || !(measured_range > map_config.min_clear_range_m)) {
        return hits;
    }
    const double max_clear_range = measured_range - map_config.occlusion_margin_m;
    if (!std::isfinite(max_clear_range) || !(max_clear_range > map_config.min_clear_range_m)) {
        return hits;
    }
    if (!(map_config.voxel_size_m > 0.0) || !std::isfinite(map_config.voxel_size_m)) {
        return hits;
    }
    const Eigen::Vector3d ray_dir = vec / measured_range;
    traverse_ray_voxels_dda(
        origin_W, ray_dir, map_config.min_clear_range_m, max_clear_range, map_config.voxel_size_m,
        [&](const VoxelKey &key, double seg_enter, double seg_exit) {
            for (uint64_t surface_id : ledger.surfaces_in_voxel(key)) {
                FusedSurfaceEstimate surface;
                if (!ledger.lookup_surface(surface_id, surface)) {
                    continue;
                }
                double t_plane = 0.0;
                if (!test_ray_voxel_surface_clearance(
                        surface, key, origin_W, ray_dir, seg_enter, seg_exit,
                        map_config.voxel_size_m, map_config.min_clear_range_m, max_clear_range,
                        measured_range, map_config.occlusion_margin_m, map_config.min_pass_cos,
                        &t_plane)) {
                    continue;
                }
                bool duplicate = false;
                for (const auto &existing : hits) {
                    if (existing.surface_id == surface_id) {
                        duplicate = true;
                        break;
                    }
                }
                if (!duplicate) {
                    hits.push_back(ClearedSurfaceHit{surface_id, key, t_plane});
                }
            }
            return true;
        });
    std::sort(hits.begin(), hits.end(),
              [](const ClearedSurfaceHit &left, const ClearedSurfaceHit &right) {
                  if (left.t_plane != right.t_plane) {
                      return left.t_plane < right.t_plane;
                  }
                  return left.surface_id < right.surface_id;
              });
    return hits;
}

} // 命名空间 embodied_navigation::unified_map
