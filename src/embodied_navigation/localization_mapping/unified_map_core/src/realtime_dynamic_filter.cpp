#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>

namespace embodied_navigation::unified_map {

#include <unordered_map>
#include <unordered_set>

RealtimeDynamicFilter::RealtimeDynamicFilter(RealtimeDynamicFilterConfig config) : config_(config) {
    if (config_.max_voxels > 0) {
        voxels_.reserve(std::min<size_t>(config_.max_voxels, 150000));
    }
}

VoxelKey RealtimeDynamicFilter::voxel_of(const Eigen::Vector3d &p_W) const noexcept {
    const double inv = 1.0 / std::max(0.05, config_.voxel_size_m);
    return VoxelKey{
        static_cast<int64_t>(std::floor(p_W.x() * inv)),
        static_cast<int64_t>(std::floor(p_W.y() * inv)),
        static_cast<int64_t>(std::floor(p_W.z() * inv)),
    };
}

Eigen::Vector3d RealtimeDynamicFilter::voxel_center(const VoxelKey &key) const noexcept {
    const double vs = std::max(0.05, config_.voxel_size_m);
    return Eigen::Vector3d((static_cast<double>(key.x) + 0.5) * vs,
                           (static_cast<double>(key.y) + 0.5) * vs,
                           (static_cast<double>(key.z) + 0.5) * vs);
}

bool RealtimeDynamicFilter::voxel_is_verified(const VoxelKey &key) const noexcept {
    auto it = voxels_.find(key);
    return it != voxels_.end() && it->second.state == LifecycleState::Verified;
}

bool RealtimeDynamicFilter::has_verified_neighbor(const VoxelKey &key) const noexcept {
    // 1-ring 26 邻域静态保护：防止光束掠射或位姿轻微抖动误把墙/地面边沿打成动态。
    for (int64_t dx = -1; dx <= 1; ++dx) {
        for (int64_t dy = -1; dy <= 1; ++dy) {
            for (int64_t dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) {
                    continue;
                }
                const VoxelKey nb{key.x + dx, key.y + dy, key.z + dz};
                if (voxel_is_verified(nb)) {
                    return true;
                }
            }
        }
    }
    return false;
}

bool RealtimeDynamicFilter::is_known_dynamic_voxel(const Eigen::Vector3d &p_W) const noexcept {
    if (scan_count_ < config_.warmup_scans || !p_W.allFinite()) {
        return false;
    }
    const VoxelKey key = voxel_of(p_W);
    auto it = voxels_.find(key);
    if (it == voxels_.end()) {
        return false;
    }
    const auto &cell = it->second;
    const bool free_space_seed =
        (cell.free_passes >= config_.min_free_passes && cell.static_hits == 0);
    const bool cleared_state =
        (cell.state == LifecycleState::Disputed || cell.state == LifecycleState::Archived);
    if (!free_space_seed && !cleared_state) {
        return false;
    }
    if (has_verified_neighbor(key)) {
        return false;
    }
    return true;
}

void RealtimeDynamicFilter::prune_far_voxels(const Eigen::Vector3d &origin_W) {
    if (voxels_.size() <= config_.max_voxels || scan_count_ < next_prune_scan_) {
        return;
    }
    const double r = std::max(10.0, config_.prune_radius_m);
    const double max_dist2 = r * r;
    for (auto it = voxels_.begin(); it != voxels_.end();) {
        if ((it->second.center_W - origin_W).squaredNorm() > max_dist2) {
            it = voxels_.erase(it);
        } else {
            ++it;
        }
    }
    // 将清理目标压回 70% 容量，且若仍超限则设置 20 帧冷却，防止邻近点连续逐帧扫描整表。
    const size_t target_voxels = (config_.max_voxels * 7) / 10;
    if (voxels_.size() > target_voxels) {
        const size_t cut = std::max<size_t>(10, config_.stale_scans / 2);
        for (auto it = voxels_.begin(); it != voxels_.end();) {
            const size_t age = scan_count_ - it->second.last_seen_scan;
            if (it->second.state != LifecycleState::Verified && age > cut) {
                it = voxels_.erase(it);
            } else {
                ++it;
            }
        }
    }
    if (voxels_.size() > config_.max_voxels) {
        next_prune_scan_ = scan_count_ + 20;
    }
}

ScanSplitResult RealtimeDynamicFilter::classify_and_update(
    const Eigen::Vector3d &origin_W, const std::vector<Eigen::Vector3d> &points_W,
    const std::vector<uint8_t> &box_excluded, const std::vector<uint8_t> &nis_outlier,
    int64_t stamp_ns, bool pose_valid, bool extrinsic_valid, uint64_t calibration_revision) {
    ScanSplitResult out;
    const size_t n = points_W.size();
    out.is_dynamic.assign(n, 0);
    if (n == 0 || !origin_W.allFinite()) {
        return out;
    }

    // 记录当前帧占据体素，用于射线步进时跳过近邻实测命中，避免掠射自清与遮挡误清后墙。
    std::unordered_set<VoxelKey, VoxelKeyHash> cur_occ;
    cur_occ.reserve(n);
    for (const auto &p : points_W) {
        if (p.allFinite()) {
            cur_occ.insert(voxel_of(p));
        }
    }

    auto coarse_key = [](const Eigen::Vector3d &p) noexcept {
        constexpr double inv_c = 2.0; // 0.50 m 粗聚类网格
        return VoxelKey{
            static_cast<int64_t>(std::floor(p.x() * inv_c)),
            static_cast<int64_t>(std::floor(p.y() * inv_c)),
            static_cast<int64_t>(std::floor(p.z() * inv_c)),
        };
    };

    std::vector<size_t> seed_indices;
    seed_indices.reserve(n / 8 + 16);
    std::unordered_map<VoxelKey, size_t, VoxelKeyHash> coarse_seed_counts;

    // 1. 因果分类：仅依据历史累计状态、后端包围盒与收敛后马氏外点分离动静点。
    for (size_t i = 0; i < n; ++i) {
        const auto &p = points_W[i];
        if (!p.allFinite()) {
            continue;
        }
        if (i < box_excluded.size() && box_excluded[i] != 0) {
            out.is_dynamic[i] = 1;
            ++out.box_excluded_count;
            continue;
        }
        const VoxelKey vk = voxel_of(p);
        if (i < nis_outlier.size() && nis_outlier[i] != 0 && !voxel_is_verified(vk)) {
            out.is_dynamic[i] = 1;
            ++out.nis_outlier_count;
            continue;
        }
        if (is_known_dynamic_voxel(p)) {
            seed_indices.push_back(i);
            ++coarse_seed_counts[coarse_key(p)];
        }
    }

    // 仅当 0.50 m 邻域内聚合种子达到最低点数门槛时才确认自由空域动态簇，过滤零星噪点。
    for (size_t idx : seed_indices) {
        const VoxelKey ck = coarse_key(points_W[idx]);
        size_t nb_count = 0;
        for (int64_t dx = -1; dx <= 1; ++dx) {
            for (int64_t dy = -1; dy <= 1; ++dy) {
                for (int64_t dz = -1; dz <= 1; ++dz) {
                    auto it = coarse_seed_counts.find(VoxelKey{ck.x + dx, ck.y + dy, ck.z + dz});
                    if (it != coarse_seed_counts.end()) {
                        nb_count += it->second;
                    }
                }
            }
        }
        if (nb_count >= config_.min_cluster_points) {
            out.is_dynamic[idx] = 1;
            ++out.free_space_dynamic_count;
        }
    }

    // 2. 仅使用静态保留点更新静态命中计数与生命周期（动态点严禁写入）。
    std::unordered_set<VoxelKey, VoxelKeyHash> static_unique;
    static_unique.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (out.is_dynamic[i] != 0 || !points_W[i].allFinite()) {
            continue;
        }
        ++out.static_kept_count;
        static_unique.insert(voxel_of(points_W[i]));
    }
    for (const auto &vk : static_unique) {
        auto &cell = voxels_[vk];
        if (cell.static_hits == 0 && cell.free_passes == 0) {
            cell.center_W = voxel_center(vk);
        }
        cell.last_seen_scan = scan_count_;
        if (cell.state == LifecycleState::Archived) {
            cell.state = LifecycleState::Candidate;
            cell.static_hits = 1;
            cell.free_passes = 0;
            cell.consecutive_free = 0;
            cell.recovery_static_hits = 0;
            cell.reoccupy_static_scans = 0;
            continue;
        }
        ++cell.static_hits;
        cell.consecutive_free = 0;
        cell.reoccupy_static_scans = 0;
        if (cell.state == LifecycleState::Disputed) {
            ++cell.recovery_static_hits;
            if (cell.recovery_static_hits >= 2) {
                cell.state = LifecycleState::Active;
                cell.recovery_static_hits = 0;
            }
        } else if (cell.state == LifecycleState::Candidate && cell.static_hits >= 2) {
            cell.state = LifecycleState::Active;
        } else if (cell.state == LifecycleState::Active &&
                   cell.static_hits >= config_.verify_static_hits) {
            cell.state = LifecycleState::Verified;
        }
    }

    // 3. 有限条实测射线穿空：精确抽样不超过 max_sampled_rays 条，且仅曾存在静态几何的体素可触发退役与负射线证据。
    const double step_m = std::max(0.05, config_.voxel_size_m);
    const size_t ray_cap = std::min(n, std::max<size_t>(1, config_.max_sampled_rays));
    std::unordered_set<VoxelKey, VoxelKeyHash> free_visited_this_scan;
    free_visited_this_scan.reserve(ray_cap * 8);

    for (size_t r_idx = 0; r_idx < ray_cap; ++r_idx) {
        const size_t i = (r_idx * n) / ray_cap;
        if (!points_W[i].allFinite()) {
            continue;
        }
        const Eigen::Vector3d vec = points_W[i] - origin_W;
        const double range_m = vec.norm();
        if (range_m < config_.ray_min_range_m || range_m > config_.ray_max_range_m) {
            continue;
        }
        const Eigen::Vector3d dir = vec / range_m;
        const double end_dist = range_m - config_.ray_surface_margin_m;
        for (double t = 0.50; t <= end_dist; t += step_m) {
            const VoxelKey vk = voxel_of(origin_W + t * dir);
            if (!free_visited_this_scan.insert(vk).second) {
                continue;
            }
            bool near_cur_occ = false;
            for (int64_t dx = -1; dx <= 1 && !near_cur_occ; ++dx) {
                for (int64_t dy = -1; dy <= 1 && !near_cur_occ; ++dy) {
                    for (int64_t dz = -1; dz <= 1; ++dz) {
                        if (cur_occ.count(VoxelKey{vk.x + dx, vk.y + dy, vk.z + dz}) > 0) {
                            near_cur_occ = true;
                            break;
                        }
                    }
                }
            }
            if (near_cur_occ) {
                continue;
            }
            auto &cell = voxels_[vk];
            if (cell.static_hits == 0 && cell.free_passes == 0) {
                cell.center_W = voxel_center(vk);
            }
            cell.last_seen_scan = scan_count_;
            ++cell.free_passes;
            ++cell.consecutive_free;
            cell.recovery_static_hits = 0;
            cell.reoccupy_static_scans = 0;

            // 纯空域（static_hits == 0）只累计 free_passes 供空闲种子使用，绝不误判归档或抢占负射线预算。
            if (cell.static_hits == 0) {
                continue;
            }

            if ((cell.state == LifecycleState::Candidate || cell.state == LifecycleState::Active) &&
                cell.consecutive_free >= 2) {
                cell.state = LifecycleState::Archived;
                out.newly_evicted_centers_W.push_back(cell.center_W);
                if (out.newly_evicted_rays.size() < 128) {
                    out.newly_evicted_rays.push_back(ClearedRayEvidence{
                        static_cast<uint64_t>(scan_count_), stamp_ns, pose_valid, extrinsic_valid,
                        calibration_revision, origin_W, cell.center_W, points_W[i]});
                }
            } else if (cell.state == LifecycleState::Verified) {
                if (cell.consecutive_free >= 3) {
                    cell.state = LifecycleState::Archived;
                    out.newly_evicted_centers_W.push_back(cell.center_W);
                    if (out.newly_evicted_rays.size() < 128) {
                        out.newly_evicted_rays.push_back(ClearedRayEvidence{
                            static_cast<uint64_t>(scan_count_), stamp_ns, pose_valid,
                            extrinsic_valid, calibration_revision, origin_W, cell.center_W,
                            points_W[i]});
                    }
                } else if (cell.consecutive_free >= 2) {
                    cell.state = LifecycleState::Disputed;
                    if (out.newly_evicted_rays.size() < 128) {
                        out.newly_evicted_rays.push_back(ClearedRayEvidence{
                            static_cast<uint64_t>(scan_count_), stamp_ns, pose_valid,
                            extrinsic_valid, calibration_revision, origin_W, cell.center_W,
                            points_W[i]});
                    }
                }
            } else if (cell.state == LifecycleState::Disputed && cell.consecutive_free >= 3) {
                cell.state = LifecycleState::Archived;
                out.newly_evicted_centers_W.push_back(cell.center_W);
                if (out.newly_evicted_rays.size() < 128) {
                    out.newly_evicted_rays.push_back(ClearedRayEvidence{
                        static_cast<uint64_t>(scan_count_), stamp_ns, pose_valid, extrinsic_valid,
                        calibration_revision, origin_W, cell.center_W, points_W[i]});
                }
            }
        }
    }

    // 打破重现自锁：先前已清空或自由空域体素若连续 15 帧被静止物体占据且未被穿透，重置为 Candidate 恢复建图。
    for (const auto &vk : cur_occ) {
        if (free_visited_this_scan.count(vk) > 0) {
            continue;
        }
        auto it = voxels_.find(vk);
        if (it == voxels_.end()) {
            continue;
        }
        auto &cell = it->second;
        const bool locked_empty =
            (cell.state == LifecycleState::Archived || cell.state == LifecycleState::Disputed ||
             (cell.free_passes >= config_.min_free_passes && cell.static_hits == 0));
        if (locked_empty) {
            ++cell.reoccupy_static_scans;
            if (cell.reoccupy_static_scans >= 15) {
                cell.state = LifecycleState::Candidate;
                cell.static_hits = 1;
                cell.free_passes = 0;
                cell.consecutive_free = 0;
                cell.recovery_static_hits = 0;
                cell.reoccupy_static_scans = 0;
            }
        }
    }

    ++scan_count_;
    prune_far_voxels(origin_W);
    return out;
}

} // 命名空间 embodied_navigation::unified_map
