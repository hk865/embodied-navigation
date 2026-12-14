#pragma once

#include "reversible_voxel_map.hpp"
#include <algorithm>
#include <cmath>

namespace embodied_navigation::unified_map {

// 每次地图提交后冻结已验证薄面，仅供此后扫描查验原有匹配。当前帧绝不与自身建立约束。
class StaticFeedback {
  public:
    void publish(const SnapshotMetadata &meta, int64_t available_ns,
                 const std::vector<FusedSurfaceEstimate> &surfaces) {
        if (meta.reset_generation != version_.reset_generation) latest_ns_ = 0;
        latest_ns_ = std::max(latest_ns_, available_ns);
        version_ = meta;
        enabled_ = false;
        planes_.clear();
        planes_.reserve(surfaces.size());
        for (const auto &s : surfaces) {
            // 在线地图的第三维表示平面厚度方差，点数不足的初始化值为 0.01。
            if (s.state != LifecycleState::Verified || s.needs_split || s.occupancy_log_odds <= 0. ||
                s.cov_3x3(2, 2) > 0.04 * 0.04) continue;
            planes_.emplace(s.surface_id, Plane{s.normal_W, s.center_W, s.texture_views > 0});
        }
    }

    void begin_scan(const SnapshotMetadata &meta, int64_t scan_ns) {
        enabled_ = scan_ns > latest_ns_ && meta.snapshot_id == version_.snapshot_id &&
                   meta.reset_generation == version_.reset_generation &&
                   meta.pose_revision == version_.pose_revision &&
                   meta.calibration_revision == version_.calibration_revision;
    }

    // 仅降低同体素、近似平行、显著错开的局部细面匹配权重。未知区域不罚，避免伤害冷启动。
    double lidar_weight(const Eigen::Vector3d &point, const Eigen::Vector3d &normal) const {
        const auto *plane = match(point, normal);
        if (!plane) return 1.;
        const double distance = std::abs(plane->normal.dot(point - plane->center));
        return distance > 0.12 ? 0.25 : 1.;
    }

    // 同面且留有时间验证纹理的视觉候选共享配额。未确认者保留单独编号，最高位与体素编号区分。
    uint64_t visual_group(const Eigen::Vector3d &point, const Eigen::Vector3d &normal,
                          uint64_t fallback) const {
        const auto *plane = match(point, normal);
        if (!plane || !plane->textured ||
            std::abs(plane->normal.dot(point - plane->center)) > 0.04) return fallback;
        return UnifiedReversibleMap::pack_grid_surface_id(point);
    }

  private:
    struct Plane {
        Eigen::Vector3d normal, center;
        bool textured;
    };
    const Plane *match(const Eigen::Vector3d &point, const Eigen::Vector3d &normal) const {
        if (!enabled_ || planes_.empty()) return nullptr;
        const auto it = planes_.find(UnifiedReversibleMap::pack_grid_surface_id(point));
        if (it == planes_.end() || std::abs(it->second.normal.dot(normal)) < 0.94) return nullptr;
        return &it->second;
    }
    SnapshotMetadata version_;
    int64_t latest_ns_ = 0;
    bool enabled_ = false;
    std::unordered_map<uint64_t, Plane> planes_;
};

}
