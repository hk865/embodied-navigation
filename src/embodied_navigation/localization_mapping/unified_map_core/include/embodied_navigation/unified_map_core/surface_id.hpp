#pragma once

#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace embodied_navigation::unified_map {

// 表面编号是否非零有效：槽位 0 使用 bit63，槽位 1..7 使用 bits60..62。
[[nodiscard]] inline bool is_valid_surface_id(uint64_t id) noexcept {
    return (id >> 60) != 0;
}

// 将三维体素键编码为全局唯一表面编号；坐标越界或槽位非法时抛出 out_of_range。
[[nodiscard]] inline uint64_t encode_surface_id(const VoxelKey &voxel, uint8_t slot = 0) {
    if (slot == 0) {
        constexpr int64_t kMin = -kSlot0Bias;
        constexpr int64_t kMax = kSlot0Bias - 1;
        if (voxel.x < kMin || voxel.x > kMax || voxel.y < kMin || voxel.y > kMax ||
            voxel.z < kMin || voxel.z > kMax) {
            throw std::out_of_range("表面编号槽位 0 的体素坐标越界");
        }
        return pack_slot0_bits(static_cast<uint64_t>(voxel.x + kSlot0Bias),
                               static_cast<uint64_t>(voxel.y + kSlot0Bias),
                               static_cast<uint64_t>(voxel.z + kSlot0Bias));
    }
    if (slot > 7) {
        throw std::out_of_range("表面编号槽位超出 0..7 范围");
    }
    constexpr int64_t kMin = -(1LL << 19);
    constexpr int64_t kMax = (1LL << 19) - 1;
    if (voxel.x < kMin || voxel.x > kMax || voxel.y < kMin || voxel.y > kMax ||
        voxel.z < kMin || voxel.z > kMax) {
        throw std::out_of_range("表面编号扩展槽位的体素坐标越界");
    }
    constexpr int64_t kBias = (1LL << 19);
    return (static_cast<uint64_t>(slot) << 60) |
           (static_cast<uint64_t>(voxel.x + kBias) << 40) |
           (static_cast<uint64_t>(voxel.y + kBias) << 20) |
           static_cast<uint64_t>(voxel.z + kBias);
}

// 世界系点到体素键的统一量化，查图与编码须使用相同的边界归属。
[[nodiscard]] inline VoxelKey voxel_key_from_point(const Eigen::Vector3d &p_W, double voxel_size_m) {
    if (!p_W.allFinite() || !(voxel_size_m > 0.0) || !std::isfinite(voxel_size_m)) {
        throw std::invalid_argument("编码表面编号的输入点或体素步长非法");
    }
    const double inv_vs = 1.0 / std::max(1e-3, voxel_size_m);
    const auto safe_floor = [](double value) noexcept -> int64_t {
        // 极端有限值在转整数前先夹回可表示范围，越界值交由 encode_surface_id 明确报错。
        const double bounded = std::max(-9.0e18, std::min(9.0e18, std::floor(value)));
        return static_cast<int64_t>(bounded);
    };
    return VoxelKey{safe_floor(p_W.x() * inv_vs), safe_floor(p_W.y() * inv_vs),
                    safe_floor(p_W.z() * inv_vs)};
}

// 将世界系点按体素步长量化后编码；非有限点或非法体素步长抛出 invalid_argument。
[[nodiscard]] inline uint64_t encode_surface_id_from_point(const Eigen::Vector3d &p_W,
                                                           double voxel_size_m = 0.5,
                                                           uint8_t slot = 0) {
    return encode_surface_id(voxel_key_from_point(p_W, voxel_size_m), slot);
}

// 解码表面编号；非法编号返回 false，否则输出去偏置体素键与槽位。
[[nodiscard]] inline bool decode_surface_id(uint64_t id, VoxelKey &out_voxel,
                                            uint8_t &out_slot) noexcept {
    if (!is_valid_surface_id(id)) {
        return false;
    }
    const uint64_t high = id >> 60;
    if ((high & 0x8U) != 0) {
        out_slot = 0;
        out_voxel.x = static_cast<int64_t>((id >> 42) & kSlot0Mask) - kSlot0Bias;
        out_voxel.y = static_cast<int64_t>((id >> 21) & kSlot0Mask) - kSlot0Bias;
        out_voxel.z = static_cast<int64_t>(id & kSlot0Mask) - kSlot0Bias;
        return true;
    }
    constexpr uint64_t kMask = (1ULL << 20) - 1ULL;
    constexpr int64_t kBias = (1LL << 19);
    out_slot = static_cast<uint8_t>(high & 0x7U);
    out_voxel.x = static_cast<int64_t>((id >> 40) & kMask) - kBias;
    out_voxel.y = static_cast<int64_t>((id >> 20) & kMask) - kBias;
    out_voxel.z = static_cast<int64_t>(id & kMask) - kBias;
    return true;
}

} // 命名空间 embodied_navigation::unified_map
