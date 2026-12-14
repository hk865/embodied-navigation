#pragma once

#include "temporal_texture.hpp"

namespace embodied_navigation::unified_map {

using SurfaceViews = std::array<const VisualPatchEvidence *, 7>;

// 下标始终指向原中心帧。只有几何支持的子面可以携带独立纹理。
struct SurfacePart {
    std::vector<size_t> indices;
    Cluster10d::GeometrySummary geometry;
    std::optional<VisualPatchEvidence> patch;
};

struct PartitionCounts {
    size_t trials = 0;
    size_t geometry_splits = 0;
    size_t texture_splits = 0;
    size_t deferred = 0;
};

// 在单个空间格内比较一面和两面模型。图像缺失时仍可用激光独立分面。
std::vector<SurfacePart> partition_surfaces(
    const std::vector<Eigen::Vector3d> &points, const std::vector<size_t> &indices,
    const SurfaceViews &views, const std::vector<uint8_t> &hit_masks,
    PartitionCounts *counts = nullptr);

} // namespace embodied_navigation::unified_map
