#pragma once

#include "embodied_navigation/unified_map_core/surface_id.hpp"

#include <Eigen/Geometry>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>

namespace embodied_navigation::unified_map::detail {

// 从原表面编号解码槽位（0..7）；编号为 0 或非法时回退槽位 0。
inline uint8_t surface_slot_or_default(uint64_t surface_id) {
    if (surface_id == 0) {
        return 0;
    }
    VoxelKey key{};
    uint8_t slot = 0;
    if (!decode_surface_id(surface_id, key, slot)) {
        return 0;
    }
    return slot;
}

// 按指定槽位把世界系点重编码为表面编号；坐标越界或输入非法时返回 0。
inline uint64_t encode_surface_id_or_zero(const Eigen::Vector3d &point_W, double voxel_size_m,
                                          uint8_t slot) {
    try {
        return encode_surface_id_from_point(point_W, voxel_size_m, slot);
    } catch (const std::out_of_range &) {
        return 0;
    } catch (const std::invalid_argument &) {
        return 0;
    }
}

// 体素键对应的几何中心世界坐标。
inline Eigen::Vector3d voxel_center_W(const VoxelKey &key, double voxel_size_m) {
    return Eigen::Vector3d((static_cast<double>(key.x) + 0.5) * voxel_size_m,
                           (static_cast<double>(key.y) + 0.5) * voxel_size_m,
                           (static_cast<double>(key.z) + 0.5) * voxel_size_m);
}

// 在线参考系表面支撑质心累加器：保存在线观测点世界坐标之和与计数，供参考位姿重编码定位真实表面。
struct SupportCentroidAccumulator {
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    size_t count = 0;
};

// 把在线表面编号映射到参考世界系：优先使用 T_delta * 在线支撑质心，无支撑时回退旧体素中心映射；
// 两条路径均保留原表面编号槽位（0..7），避免槽位信息在参考位姿重编码时丢失。
inline uint64_t transform_surface_id_to_reference(
    uint64_t surface_id, const Eigen::Isometry3d &T_delta, double voxel_size_m,
    const std::unordered_map<uint64_t, SupportCentroidAccumulator> *support_centroids) {
    if (surface_id == 0) {
        return 0;
    }
    VoxelKey key{};
    uint8_t slot = 0;
    if (!decode_surface_id(surface_id, key, slot)) {
        return 0;
    }
    Eigen::Vector3d source_W = voxel_center_W(key, voxel_size_m);
    if (support_centroids != nullptr) {
        const auto found = support_centroids->find(surface_id);
        if (found != support_centroids->end() && found->second.count > 0 &&
            found->second.sum.allFinite()) {
            source_W = found->second.sum / static_cast<double>(found->second.count);
        }
    }
    const Eigen::Vector3d reference_W = T_delta * source_W;
    return encode_surface_id_or_zero(reference_W, voxel_size_m, slot);
}

} // 命名空间 embodied_navigation::unified_map::detail
