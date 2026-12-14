#pragma once

#include "embodied_navigation/unified_map_core/temporal_texture.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <vector>

namespace embodied_navigation::unified_map {

using SurfaceViews = std::array<const VisualPatchEvidence *, 7>;

// 自适应表面选项。默认只允许几何证据触发分裂，纹理仅作为单面附带的证据。
struct AdaptiveSurfaceOptions {
    bool allow_texture_split = false;
};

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
// 未通过分裂验收时保留包含全部输入索引的单面回退，不静默丢弃任何点。
// hit_masks 为空或主点索引超出其长度时安全跳过纹理验证，保留有效几何。
// 所有输入索引必须小于 points 的长度，否则抛出 std::invalid_argument。
std::vector<SurfacePart> partition_surfaces(
    const std::vector<Eigen::Vector3d> &points, const std::vector<size_t> &indices,
    const SurfaceViews &views, const std::vector<uint8_t> &hit_masks,
    PartitionCounts *counts = nullptr,
    const AdaptiveSurfaceOptions &options = AdaptiveSurfaceOptions{});

} // 命名空间 embodied_navigation::unified_map
