#pragma once

// 平面退役（opt-in）：LIO 每帧动静分流完成后，把“先被可信射线穿空、随后再次被观测确认”
// 的双时刻证据做交叉校验，只退役同时满足下面三条的叶节点平面：
//   1) 两次证据同属一个标定修订号，扫描序号递增且时间戳严格递增，位姿与外参都有效；
//   2) 交点落在平面切向椭圆与清退格内，测距终点沿法向越过面的噪声带；
//   3) 本帧实测点未在该面三倍半径保护范围内再次命中这个面。
// Stage 0 默认不挂载本文件（没有调用方），运行路径与 5e841c5 完全等价；
// 它只依赖 voxel_map.h 与 unified_map_core 现有结构体，不修改后者的字段与默认值。

#include "voxel_map.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace embodied_navigation::live_frontend::plane_retirement {

using unified_map::ClearedRayEvidence;

// 一次“穿空归档 → 再次确认”的双时刻观测。
// 5e841c5 的 unified_map_core 还没有 RetiredSurfaceEvidence，这里内置等价结构，
// 只复用其中已有的 ClearedRayEvidence 字段，避免引用不存在的类型。
struct RetiredSurfaceEvidence {
    ClearedRayEvidence first;
    ClearedRayEvidence last;
    double voxel_size_m = 0.0;
};

// 与 UpdateVoxelMap 写入时的浮点截断及负坐标边界规则保持一致。
inline VOXEL_LOCATION root_of(const V3D &p, float side) {
    const auto axis = [side](double x) {
        const float index = x / side;
        return static_cast<int64_t>(index < 0 ? index - 1.f : index);
    };
    return {axis(p.x()), axis(p.y()), axis(p.z())};
}

// 交点必须同时落在清退格的三个轴向半宽内（与体素索引的边界规则同源）。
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
            2. * node.quater_length_)
        return false;
    const V3D delta = hit - plane.center_;
    const double u = plane.x_normal_.dot(delta);
    const double v = plane.y_normal_.dot(delta);
    return u * u / plane.max_eigen_value_ + v * v / plane.mid_eigen_value_ <= 9.;
}

// 面法向噪声带：测距误差与平面最小特征值共同决定可容忍的贴面距离。
inline double normal_margin(const VoxelPlane &p, const VoxelMapConfig &cfg) {
    return cfg.sigma_num_ * std::sqrt(cfg.dept_err_ * cfg.dept_err_ +
                                     std::max(0.f, p.min_eigen_value_));
}

// 命中面的切向保护半径：点面匹配用 3 倍平面半径，再叠加法向噪声带。
inline double protect_radius(const VoxelPlane &p, const VoxelMapConfig &cfg) {
    return 3. * std::sqrt(std::max(0.f, p.max_eigen_value_)) + normal_margin(p, cfg);
}

// 一个动态格可能跨越多个小叶，不能按格中心直接选择其中之一。
// 候选节点用集合去重：同一叶节点被多个事件指向时只算一个候选，
// 既不会重复计数，也不会被重复改写。
inline void collect(VoxelOctoTree &node, const RetiredSurfaceEvidence &event,
                    const VoxelMapConfig &cfg, std::unordered_set<VoxelOctoTree *> &candidates) {
    const V3D &center = event.last.voxel_center_W;
    const double half = 0.5 * event.voxel_size_m;
    if ((center - Eigen::Map<const V3D>(node.voxel_center_)).lpNorm<Eigen::Infinity>() >
        2. * node.quater_length_ + half)
        return;
    const auto &p = *node.plane_ptr_;
    if (!p.is_plane_) {
        for (auto *child : node.leaves_)
            if (child) collect(*child, event, cfg, candidates);
        return;
    }
    if (!(p.mid_eigen_value_ > p.min_eigen_value_ && p.mid_eigen_value_ > 0) ||
        !inside_cell(p.center_, center, half))
        return;
    const double margin = normal_margin(p, cfg);
    if (!crosses(node, event.first, half, margin) ||
        !crosses(node, event.last, half, margin))
        return;
    candidates.insert(&node);
}

inline size_t retire(VoxelMapManager &map, const std::vector<RetiredSurfaceEvidence> &events,
                     const std::vector<V3D> &current) {
    const auto &cfg = map.config_setting_;
    const double side = cfg.max_voxel_size_;
    std::unordered_multimap<VOXEL_LOCATION, VoxelOctoTree *> pending;
    std::unordered_set<VoxelOctoTree *> queued;
    for (const auto &event : events) {
        const auto &a = event.first;
        const auto &b = event.last;
        // 双时刻证据必须同标定修订号、扫描序号递增且时间戳严格递增。
        // 只比 scan_id 会放过“同一时刻、不同扫描号”的伪证据对。
        if (!a.pose_valid || !a.extrinsic_valid || !b.pose_valid || !b.extrinsic_valid ||
            a.scan_id >= b.scan_id || b.stamp_ns <= a.stamp_ns ||
            a.calibration_revision != b.calibration_revision)
            continue;
        const auto key = root_of(b.voxel_center_W, side);
        const auto it = map.voxel_map_.find(key);
        if (it == map.voxel_map_.end()) continue;
        std::unordered_set<VoxelOctoTree *> candidates;
        collect(*it->second, event, cfg, candidates);
        if (candidates.size() != 1) continue;
        VoxelOctoTree *node = *candidates.begin();
        // 同一节点只入队一次：重复事件不得把同一平面算成两次退役。
        if (queued.insert(node).second) pending.emplace(key, node);
    }

    // 保护半径由候选面自身的切向三倍半径与法向噪声带决定，可能跨出候选面所在的
    // 根体素；因此每个实测点都要遍历 (2k+1)^3 个相邻根键，而不是只看自己所在的
    // 那一个根键，否则相邻根里的候选面会被漏判成“已消失”而被误退役。
    double radius = 0.;
    for (const auto &entry : pending)
        radius = std::max(radius, protect_radius(*entry.second->plane_ptr_, cfg));
    int64_t span = 0;
    if (side > 0.) span = static_cast<int64_t>(std::ceil(radius / side));

    // 每个实测点核对同根与相邻根候选面。复用点面匹配的三倍半径保护仍被观测的局部墙面。
    for (const auto &point : current) {
        if (pending.empty()) break;
        if (!point.allFinite()) continue;
        const auto base = root_of(point, side);
        for (int64_t dx = -span; dx <= span; ++dx) {
            for (int64_t dy = -span; dy <= span; ++dy) {
                for (int64_t dz = -span; dz <= span; ++dz) {
                    auto [it, end] = pending.equal_range(
                        VOXEL_LOCATION(base.x + dx, base.y + dy, base.z + dz));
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
            }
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

} // 命名空间 embodied_navigation::live_frontend::plane_retirement
