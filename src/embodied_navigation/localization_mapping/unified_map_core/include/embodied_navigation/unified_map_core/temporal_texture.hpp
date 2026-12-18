#pragma once

#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"

#include <array>
#include <cstdint>
#include <optional>

namespace embodied_navigation::unified_map {

// 已通过几何可见性验证的共视面，按静态假设把当前点投到历史灰图。
// 低对比、越界、时间非因果均返回无证据。相关系数偏低本身不是动态标签。
std::optional<double> past_texture_correlation(
    const VisualPatchEvidence &now, const VisualPatchEvidence &past,
    const Eigen::Vector3d &point_W, const Eigen::Vector3d &normal_W);

// 各视图使用去畸变的针孔灰图。只在前后均有共视纹理支持时返回中心帧的小图及其局部采样坐标。
std::optional<VisualPatchEvidence> verify_texture(
    const std::array<const VisualPatchEvidence *, 7> &views, uint8_t hit_mask,
    const Eigen::Vector3d &point_W, const Eigen::Vector3d &normal_W);

}
