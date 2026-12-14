#pragma once

#include "voxel_map.h"

namespace embodied_navigation::live_frontend::plane_retirement {

using unified_map::ClearedRayEvidence;
using unified_map::RetiredSurfaceEvidence;

// 与 UpdateVoxelMap 写入时的浮点截断及负坐标边界规则保持一致。
inline VOXEL_LOCATION root_of(const V3D &p, float side) {
    const auto axis = [side](double x) {
        const float index = x / side;
        return static_cast<int64_t>(index < 0 ? index - 1.f : index);
    };
    return {axis(p.x()), axis(p.y()), axis(p.z())};
}

inline bool inside_cell(const V3D &p, const V3D &center, double half) {
    const auto delta = (p - center).eval();
    return delta.minCoeff() >= -half && delta.maxCoeff() < half;
}

// 要求真实交点同时落在清退格、叶节点及该面的切向椭圆内。
// 测距终点须沿法向越过面的噪声带，从而排除贴面掠过和近处遮挡。
inline bool crosses(const VoxelOctoTree &node, const ClearedRayEvidence &ray,
                    double half, double margin) {
    const auto &plane = *node.plane_ptr_;
    const V3D direction = ray.ray_hit_W - ray.origin_W;
    const double projection = plane.normal_.dot(direction);
    if (std::abs(projection) <= margin) return false;
    const double fraction = plane.normal_.dot(plane.center_ - ray.origin_W) / projection;
    if (fraction <= 0 || (1 - fraction) * std::abs(projection) <= margin) return false;
    const V3D hit = ray.origin_W + fraction * direction;
    if (!inside_cell(hit, ray.voxel_center_W, half) ||
        (hit - Eigen::Map<const V3D>(node.voxel_center_)).lpNorm<Eigen::Infinity>() >
            2. * node.quater_length_) return false;
    const V3D delta = hit - plane.center_;
    const double u = plane.x_normal_.dot(delta);
    const double v = plane.y_normal_.dot(delta);
    return u * u / plane.max_eigen_value_ + v * v / plane.mid_eigen_value_ <= 9.;
}

inline double normal_margin(const VoxelPlane &p, const VoxelMapConfig &cfg) {
    return cfg.sigma_num_ * std::sqrt(cfg.dept_err_ * cfg.dept_err_ +
                                     std::max(0.f, p.min_eigen_value_));
}

// 一个动态格可能跨越多个小叶，不能按格中心直接选择其中之一。
inline void collect(VoxelOctoTree &node, const RetiredSurfaceEvidence &event,
                    const VoxelMapConfig &cfg, VoxelOctoTree *&candidate, unsigned &count) {
    const V3D &center = event.last.voxel_center_W;
    const double half = 0.5 * event.voxel_size_m;
    if ((center - Eigen::Map<const V3D>(node.voxel_center_)).lpNorm<Eigen::Infinity>() >
        2. * node.quater_length_ + half) return;
    const auto &p = *node.plane_ptr_;
    if (!p.is_plane_) {
        for (auto *child : node.leaves_)
            if (child) collect(*child, event, cfg, candidate, count);
        return;
    }
    if (!(p.mid_eigen_value_ > p.min_eigen_value_ && p.mid_eigen_value_ > 0) ||
        !inside_cell(p.center_, center, half)) return;
    const double margin = normal_margin(p, cfg);
    if (!crosses(node, event.first, half, margin) ||
        !crosses(node, event.last, half, margin)) return;
    candidate = &node;
    ++count;
}

inline size_t retire(VoxelMapManager &map, const std::vector<RetiredSurfaceEvidence> &events,
                     const std::vector<V3D> &current) {
    const auto &cfg = map.config_setting_;
    std::unordered_multimap<VOXEL_LOCATION, VoxelOctoTree *> pending;
    for (const auto &event : events) {
        const auto &a = event.first;
        const auto &b = event.last;
        if (!a.pose_valid || !a.extrinsic_valid || !b.pose_valid || !b.extrinsic_valid ||
            a.scan_id >= b.scan_id || a.calibration_revision != b.calibration_revision) continue;
        const auto key = root_of(b.voxel_center_W, cfg.max_voxel_size_);
        const auto it = map.voxel_map_.find(key);
        if (it == map.voxel_map_.end()) continue;
        VoxelOctoTree *candidate = nullptr;
        unsigned count = 0;
        collect(*it->second, event, cfg, candidate, count);
        if (count == 1) pending.emplace(key, candidate);
    }

    // 每个实测点仅核对同根候选面。复用点面匹配的三倍半径保护仍被观测的局部墙面。
    for (const auto &point : current) {
        if (pending.empty()) return 0;
        if (!point.allFinite()) continue;
        auto [it, end] = pending.equal_range(root_of(point, cfg.max_voxel_size_));
        while (it != end) {
            const auto &p = *it->second->plane_ptr_;
            const V3D delta = point - p.center_;
            const double normal = p.normal_.dot(delta);
            if (std::abs(normal) <= normal_margin(p, cfg) &&
                delta.squaredNorm() - normal * normal <= 9. * p.max_eigen_value_)
                it = pending.erase(it);
            else
                ++it;
        }
    }

    // 冻结叶也必须允许新观测重新建面。保留节点地址、空间划分和初始化参数，
    // 清除旧拟合、待拟合样本与被冻结的更新状态，避免旧点立即重建残影。
    for (const auto &entry : pending) {
        auto &node = *entry.second;
        VoxelPlane reset;
        reset.x_normal_.setZero();
        reset.y_normal_.setZero();
        *node.plane_ptr_ = reset;
        node.temp_points_.clear();
        node.new_points_ = 0;
        node.octo_state_ = 0;
        node.init_octo_ = false;
        node.update_enable_ = true;
    }
    return pending.size();
}

} // namespace embodied_navigation::live_frontend::plane_retirement
