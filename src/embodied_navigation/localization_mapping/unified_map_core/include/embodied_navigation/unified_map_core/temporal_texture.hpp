#pragma once

#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"

#include <array>
#include <cstdint>
#include <optional>

namespace embodied_navigation::unified_map {

// 各视图使用去畸变的针孔灰图。只在前后均有共视纹理支持时返回中心帧的小图及其局部采样坐标。
std::optional<VisualPatchEvidence> verify_texture(
    const std::array<const VisualPatchEvidence *, 7> &views, uint8_t hit_mask,
    const Eigen::Vector3d &point_W, const Eigen::Vector3d &normal_W);

}
