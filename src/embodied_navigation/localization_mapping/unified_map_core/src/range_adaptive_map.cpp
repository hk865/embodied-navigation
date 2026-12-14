#include "embodied_navigation/unified_map_core/range_adaptive_map.hpp"

#include "embodied_navigation/unified_map_core/ray_traversal.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"
#include "embodied_navigation/unified_map_core/visual_patch_projection.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "embodied_navigation/unified_map_core/range_adaptive_geometry.hpp"

namespace embodied_navigation::unified_map {

using namespace range_adaptive_detail;

// 距离自适应地图实现。
struct RangeAdaptiveSurfaceMap::Impl {
    AdaptiveMapMode mode = AdaptiveMapMode::FixedGridBaseline;
    RangeAdaptiveConfig config;
    std::unordered_map<VoxelKey, CellData, VoxelKeyHash> cells;
    std::unordered_set<VoxelKey, VoxelKeyHash> far_joint_voxels;
    Eigen::Vector3d lidar_origin_I = Eigen::Vector3d::Zero();
    size_t split_events = 0;
    size_t merge_events = 0;
    size_t weak_split_rollbacks = 0;
    size_t texture_assisted_splits = 0;
    size_t dispute_events = 0;
    size_t archive_events = 0;
    size_t surfaces_ever_verified = 0;
    std::array<size_t, 3> dispute_by_bucket{};
    std::array<size_t, 3> archive_by_bucket{};
    std::array<size_t, 3> verified_by_bucket{};
    size_t free_rays_tested = 0;
    size_t free_ray_passes = 0;

    Impl(AdaptiveMapMode mode_in, RangeAdaptiveConfig config_in)
        : mode(mode_in), config(std::move(config_in)) {}

    [[nodiscard]] static bool predictable(const SlotData &slot) {
        return slot.plane_valid && !slot.needs_split &&
               (slot.state == LifecycleState::Active || slot.state == LifecycleState::Verified);
    }

    [[nodiscard]] int nearest_slot(const CellData &cell, const VisualPatchObservation &patch) const {
        int best = -1;
        double residual = config.max_point_to_plane_m;
        for (size_t i = 0; i < cell.slots.size(); ++i) {
            const PlaneFit &fit = cell.slots[i].fit;
            if (!fit.valid) continue;
            const double value = std::abs(fit.normal.dot(patch.point_W - fit.center));
            if (value < residual) { residual = value; best = static_cast<int>(i); }
        }
        return best;
    }

    static void append_patch(std::vector<VisualPatchObservation> &pool,
                             const VisualPatchObservation &patch, size_t limit) {
        pool.push_back(patch);
        if (pool.size() > limit) {
            pool.erase(pool.begin(),
                       pool.begin() + static_cast<std::ptrdiff_t>(pool.size() - limit));
        }
    }

    // 把视觉块分配给距离最近的槽位；无法归入槽位的块留在格内等待后续分裂。
    void assign_patches(CellData &cell) const {
        for (auto &slot : cell.slots) slot.patches.clear();
        if (cell.slots.empty()) return;
        for (const auto &patch : cell.patches) {
            const int index = nearest_slot(cell, patch);
            if (index >= 0) {
                append_patch(cell.slots[static_cast<size_t>(index)].patches, patch,
                             config.max_patches_per_slot);
            }
        }
    }

    void add_patch(CellData &cell, const VisualPatchObservation &patch) const {
        append_patch(cell.patches, patch, config.max_patches_per_cell);
        if (cell.slots.empty()) return;
        const int index = nearest_slot(cell, patch);
        if (index >= 0) {
            append_patch(cell.slots[static_cast<size_t>(index)].patches, patch,
                         config.max_patches_per_slot);
        }
    }

    // 重建单个体素格的槽位：分裂、马氏合并、视觉辅助保留与生命周期继承。
    void rebuild_cell(CellData &cell, uint64_t current_kf) {
        std::vector<size_t> all_indices(cell.points.size());
        std::iota(all_indices.begin(), all_indices.end(), 0);
        std::vector<std::vector<size_t>> groups;
        groups.push_back(std::move(all_indices));
        std::vector<PlaneFit> fits{fit_points(cell.points, groups.front(), config.min_plane_points,
                                              config, true)};
        const bool adaptive = mode != AdaptiveMapMode::FixedGridBaseline;
        const bool full = mode == AdaptiveMapMode::FullRangeAdaptive;
        // 各子簇按自己的入射角和量程决定阈值。某一簇无法细分时仍尝试其余簇。
        std::array<bool, 8> exhausted{};
        while (adaptive && groups.size() < std::min(config.max_slots, exhausted.size())) {
            size_t pick = groups.size();
            double largest = 0.0;
            for (size_t g = 0; g < groups.size(); ++g) {
                if (exhausted[g] || groups[g].size() < 2 * config.min_slot_points) continue;
                const auto &fit = fits[g];
                const double trigger = full ? std::clamp(fit.sigma_normal_m,
                                                           config.adaptive_split_min_m,
                                                           config.adaptive_split_max_m)
                                            : config.intra_split_trigger_m;
                if (fit.valid && fit.thickness > trigger && fit.thickness > largest) {
                    largest = fit.thickness;
                    pick = g;
                }
            }
            if (pick == groups.size()) break;
            SplitCandidate candidate = best_split(cell.points, groups[pick], fits[pick], config);
            if (!candidate.valid) {
                exhausted[pick] = true;
                continue;
            }
            groups[pick] = std::move(candidate.a);
            fits[pick] = candidate.fa;
            groups.push_back(std::move(candidate.b));
            fits.push_back(candidate.fb);
            ++split_events;
        }
        // 马氏一致性合并 + 弱分面显著性/视觉回退：统计一致的子面合并，显著或视觉支持的子面保留。
        if (adaptive && config.enable_merge && groups.size() > 1) {
            bool merged_any = true;
            while (merged_any) {
                merged_any = false;
                for (size_t i = 0; i < groups.size() && !merged_any; ++i) {
                    for (size_t j = i + 1; j < groups.size(); ++j) {
                        const PairConsistency consistency = pair_consistency(
                            fits[i], fits[j], groups[i].size(), groups[j].size(), config, full);
                        const bool strong = consistency.angle_rad >= config.split_min_angle_rad ||
                                            consistency.offset_m >= config.split_min_offset_m;
                        const bool visual =
                            !strong && visual_split_support(cell.patches, fits[i], fits[j], config);
                        if (!consistency.mergeable && (strong || visual)) {
                            if (visual) ++texture_assisted_splits;
                            continue;
                        }
                        std::vector<size_t> combined = groups[i];
                        combined.insert(combined.end(), groups[j].begin(), groups[j].end());
                        const PlaneFit merged_fit = fit_points(
                            cell.points, combined, config.min_slot_points, config, true);
                        if (!plane_resolved(merged_fit, config) ||
                            merged_fit.thickness > config.max_plane_thickness_m) {
                            continue;
                        }
                        groups[i] = std::move(combined);
                        fits[i] = merged_fit;
                        groups.erase(groups.begin() + static_cast<std::ptrdiff_t>(j));
                        fits.erase(fits.begin() + static_cast<std::ptrdiff_t>(j));
                        ++merge_events;
                        if (!consistency.mergeable) ++weak_split_rollbacks;
                        merged_any = true;
                        break;
                    }
                }
            }
        }
        std::vector<size_t> order(groups.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t left, size_t right) {
            if (groups[left].size() != groups[right].size()) {
                return groups[left].size() > groups[right].size();
            }
            const auto &a = fits[left].normal;
            const auto &b = fits[right].normal;
            if (a.x() != b.x()) return a.x() < b.x();
            if (a.y() != b.y()) return a.y() < b.y();
            if (a.z() != b.z()) return a.z() < b.z();
            return groups[left] < groups[right];
        });
        std::vector<SlotData> new_slots;
        new_slots.reserve(order.size());
        std::array<bool, 8> old_used{};
        for (size_t slot_index = 0; slot_index < order.size(); ++slot_index) {
            const auto &indices = groups[order[slot_index]];
            const PlaneFit &fit = fits[order[slot_index]];
            SlotData slot;
            slot.slot = static_cast<uint8_t>(slot_index);
            slot.surface_id = encode_surface_id(cell.key, slot.slot);
            slot.fit = fit;
            const size_t min_points =
                order.size() > 1 ? config.min_slot_points : config.min_plane_points;
            slot.plane_valid = plane_resolved(fit, config) && indices.size() >= min_points;
            slot.needs_split = slot.plane_valid && fit.thickness > config.max_plane_thickness_m;
            // 槽号会随点数排序而改变。按历史支持点重叠继承状态，平行面也能区分。
            std::array<size_t, 8> overlap{};
            bool has_new = false;
            for (size_t index : indices) {
                auto &point = cell.points[index];
                slot.cluster.add_point(point.p_W);
                if (point.previous_slot < cell.slots.size()) ++overlap[point.previous_slot];
                point.previous_slot = slot.slot;
                if (point.keyframe_id == current_kf) has_new = true;
            }
            const SlotData *previous = nullptr;
            for (const auto &old : cell.slots) {
                if (overlap[old.slot] == 0) continue;
                if (!previous || overlap[old.slot] > overlap[previous->slot]) previous = &old;
            }
            if (previous) {
                // 分裂出的子面均继承穿空与回合边界，首次验证记录只沿一条分支延续。
                slot.state = previous->state;
                slot.free_passes = previous->free_passes;
                slot.last_free_pass_ns = previous->last_free_pass_ns;
                slot.ever_verified = previous->ever_verified && !old_used[previous->slot];
                old_used[previous->slot] = true;
                slot.episode_start_ns = previous->episode_start_ns;
            }
            // 归档后保留几何支持，只用重新出现以来的不同关键帧和时间跨度验证。
            if (has_new) {
                if (slot.state == LifecycleState::Archived) {
                    slot.state = LifecycleState::Candidate;
                    slot.episode_start_ns = cell.points.back().stamp_ns;
                }
                slot.free_passes = 0;
            }
            std::vector<uint64_t> keyframes;
            int64_t first_stamp = std::numeric_limits<int64_t>::max();
            int64_t last_stamp = std::numeric_limits<int64_t>::min();
            for (size_t index : indices) {
                const auto &point = cell.points[index];
                if (point.stamp_ns < slot.episode_start_ns) continue;
                keyframes.push_back(point.keyframe_id);
                first_stamp = std::min(first_stamp, point.stamp_ns);
                last_stamp = std::max(last_stamp, point.stamp_ns);
            }
            std::sort(keyframes.begin(), keyframes.end());
            const auto end = std::unique(keyframes.begin(), keyframes.end());
            const uint32_t hits = static_cast<uint32_t>(end - keyframes.begin());
            slot.hits = hits;
            const int64_t span_ns = hits > 0 ? last_stamp - first_stamp : 0;
            // 重分配可能减少子面的独立观测数，旧槽位的等级不能替代当前支撑。
            if (slot.state == LifecycleState::Verified &&
                (hits < config.verify_min_hits || span_ns < config.verify_span_ns)) {
                slot.state = LifecycleState::Active;
            }
            if (slot.state == LifecycleState::Active && hits < config.active_min_hits) {
                slot.state = LifecycleState::Candidate;
            }
            if (slot.plane_valid && !slot.needs_split) {
                if (slot.state == LifecycleState::Candidate &&
                    hits >= config.active_min_hits) {
                    slot.state = LifecycleState::Active;
                }
                if (slot.state == LifecycleState::Disputed && has_new &&
                    hits >= config.active_min_hits) {
                    slot.state = LifecycleState::Active;
                }
                if (slot.state == LifecycleState::Active &&
                    hits >= config.verify_min_hits && span_ns >= config.verify_span_ns &&
                    slot.free_passes == 0) {
                    slot.state = LifecycleState::Verified;
                }
            }
            if (slot.state == LifecycleState::Verified && !slot.ever_verified) {
                slot.ever_verified = true;
                ++surfaces_ever_verified;
                ++verified_by_bucket[bucket_of_range(fit.mean_range_m, config)];
            }
            new_slots.push_back(std::move(slot));
        }
        cell.slots = std::move(new_slots);
        assign_patches(cell);
    }

    // 远距低密度体素只借用可预测邻面。种子与拟合均只依赖历史支撑，查询点仅用于最后计分。
    [[nodiscard]] bool far_joint_predict(const VoxelKey &key, const CellData *self,
                                         const Eigen::Vector3d &point_W,
                                         RangeAdaptiveLidarQuery &query) {
        std::vector<std::pair<const CellData *, const SlotData *>> neighbors;
        const SlotData *seed = nullptr;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    if (dx == 0 && dy == 0 && dz == 0) continue;
                    const auto it = cells.find(VoxelKey{key.x + dx, key.y + dy, key.z + dz});
                    if (it == cells.end()) continue;
                    for (const auto &slot : it->second.slots) {
                        if (!predictable(slot) ||
                            slot.fit.thickness > config.far_joint_part_thickness_m) continue;
                        neighbors.emplace_back(&it->second, &slot);
                        if (!seed || slot.cluster.point_count > seed->cluster.point_count) {
                            seed = &slot;
                        }
                    }
                }
            }
        }
        if (!seed) return false;
        const PlaneFit &plane = seed->fit;
        Cluster10d merged;
        if (self) {
            for (const auto &point : self->points) {
                if (std::abs(plane.normal.dot(point.p_W - plane.center)) >
                    config.far_joint_offset_m) return false;
                merged.add_point(point.p_W);
            }
        }
        // 不能把一个邻格的单面外推当作联合。空格至少需要两个不同邻格。
        size_t support_cells = merged.point_count > 0 ? 1 : 0;
        const CellData *last = nullptr;
        for (const auto &[cell, slot] : neighbors) {
            const PlaneFit &fit = slot->fit;
            if (std::abs(fit.normal.dot(plane.normal)) < config.far_joint_cos_min) continue;
            const Eigen::Vector3d delta = fit.center - plane.center;
            if (std::max(std::abs(plane.normal.dot(delta)), std::abs(fit.normal.dot(delta))) >
                config.far_joint_offset_m) continue;
            if (cell != last) ++support_cells;
            last = cell;
            merged.merge(slot->cluster);
        }
        if (support_cells < 2 || merged.point_count < config.far_joint_min_points) return false;
        const PlaneFit joint = fit_cluster(merged, config.min_plane_points);
        if (!plane_resolved(joint, config) || joint.thickness > config.far_joint_max_thickness_m) {
            return false;
        }
        // 联合平面须与目标体素相交，不能把邻格平行墙直接投进空格。
        const Eigen::Vector3d center = config.voxel_size_m *
            Eigen::Vector3d(key.x + 0.5, key.y + 0.5, key.z + 0.5);
        if (std::abs(joint.normal.dot(center - joint.center)) >
            0.5 * config.voxel_size_m * joint.normal.cwiseAbs().sum() + kRayVoxelBoundaryTolerance) {
            return false;
        }
        const double residual = joint.normal.dot(point_W - joint.center);
        if (std::abs(residual) > config.max_point_to_plane_m) return false;
        query.residual_m = residual;
        query.surface_id = seed->surface_id;
        far_joint_voxels.insert(key);
        return true;
    }

    // 负射线沿实际穿空路径触发 Disputed/Archived；完整模式使用光束足迹自适应余量抑制远距掠射误触发。
    void process_free_ray(const RawRayEvidence &ray, const Eigen::Isometry3d &T_W_I_eval) {
        if (!ray.pose_valid || !ray.extrinsic_valid || !ray.in_fov) return;
        if (!ray.origin_I.allFinite() || !ray.hit_point_I.allFinite()) return;
        const Eigen::Vector3d origin_W = T_W_I_eval * ray.origin_I;
        const Eigen::Vector3d hit_W = T_W_I_eval * ray.hit_point_I;
        const Eigen::Vector3d vec = hit_W - origin_W;
        const double measured_range = vec.norm();
        if (!std::isfinite(measured_range) || !(measured_range > config.min_clear_range_m)) return;
        const double t_max = measured_range - config.base_occlusion_margin_m;
        if (!(t_max > config.min_clear_range_m)) return;
        const Eigen::Vector3d ray_dir = vec / measured_range;
        ++free_rays_tested;
        traverse_ray_voxels_dda(
            origin_W, ray_dir, config.min_clear_range_m, t_max, config.voxel_size_m,
            [&](const VoxelKey &key, double seg_enter, double seg_exit) {
                const auto cell_it = cells.find(key);
                if (cell_it == cells.end()) return true;
                for (auto &slot : cell_it->second.slots) {
                    if (!slot.plane_valid || slot.needs_split) continue;
                    if (slot.state != LifecycleState::Active &&
                        slot.state != LifecycleState::Verified &&
                        slot.state != LifecycleState::Disputed) {
                        continue;
                    }
                    const Eigen::Vector3d &normal = slot.fit.normal;
                    const double denom = ray_dir.dot(normal);
                    if (!std::isfinite(denom) || std::abs(denom) < config.min_pass_cos) continue;
                    const double cos_inc = std::abs(denom);
                    const double t_plane_est = normal.dot(slot.fit.center - origin_W) / denom;
                    if (!(t_plane_est > config.min_clear_range_m)) continue;
                    double margin = config.base_occlusion_margin_m;
                    if (mode == AdaptiveMapMode::FullRangeAdaptive) {
                        const double footprint_radius =
                            t_plane_est * std::tan(0.5 * config.beam_angular_divergence_rad);
                        margin += config.footprint_margin_gain * footprint_radius /
                                  std::max(cos_inc, config.incidence_min_cos);
                    }
                    FusedSurfaceEstimate estimate;
                    estimate.surface_id = slot.surface_id;
                    estimate.plane_valid = true;
                    estimate.needs_split = false;
                    estimate.center_W = slot.fit.center;
                    estimate.normal_W = slot.fit.normal;
                    if (!test_ray_voxel_surface_clearance(
                            estimate, key, origin_W, ray_dir, seg_enter, seg_exit,
                            config.voxel_size_m, config.min_clear_range_m, measured_range - margin,
                            measured_range, margin, config.min_pass_cos)) {
                        continue;
                    }
                    if (ray.stamp_ns <= slot.last_free_pass_ns) continue;
                    slot.last_free_pass_ns = ray.stamp_ns;
                    ++slot.free_passes;
                    ++free_ray_passes;
                    const size_t bucket = bucket_of_range(slot.fit.mean_range_m, config);
                    if (slot.state == LifecycleState::Verified &&
                        slot.free_passes >= config.dispute_passes) {
                        slot.state = LifecycleState::Disputed;
                        ++dispute_events;
                        ++dispute_by_bucket[bucket];
                    }
                    if ((slot.state == LifecycleState::Disputed ||
                         slot.state == LifecycleState::Active) &&
                        slot.free_passes >= config.archive_passes) {
                        slot.state = LifecycleState::Archived;
                        ++archive_events;
                        ++archive_by_bucket[bucket];
                    }
                }
                return true;
            });
    }

    [[nodiscard]] std::vector<RangeAdaptiveSurfaceView> views_of(const CellData &cell) const {
        std::vector<RangeAdaptiveSurfaceView> views;
        views.reserve(cell.slots.size());
        for (const auto &slot : cell.slots) {
            RangeAdaptiveSurfaceView view;
            view.surface_id = slot.surface_id;
            view.voxel_key = cell.key;
            view.slot = slot.slot;
            view.state = slot.state;
            view.plane_valid = slot.plane_valid;
            view.needs_split = slot.needs_split;
            view.center_W = slot.fit.center;
            view.normal_W = slot.fit.normal;
            view.thickness_m = slot.fit.thickness;
            view.sigma_normal_m = slot.fit.sigma_normal_m;
            view.mean_range_m = slot.fit.mean_range_m;
            view.mean_cos_inc = slot.fit.mean_cos_inc;
            view.point_count = slot.cluster.point_count;
            view.hit_count = slot.hits;
            view.free_passes = slot.free_passes;
            views.push_back(view);
        }
        return views;
    }
};

RangeAdaptiveSurfaceMap::RangeAdaptiveSurfaceMap(AdaptiveMapMode mode, RangeAdaptiveConfig config)
    : impl_(std::make_unique<Impl>(mode, std::move(config))) {}
RangeAdaptiveSurfaceMap::~RangeAdaptiveSurfaceMap() = default;
RangeAdaptiveSurfaceMap::RangeAdaptiveSurfaceMap(RangeAdaptiveSurfaceMap &&) noexcept = default;
RangeAdaptiveSurfaceMap &RangeAdaptiveSurfaceMap::operator=(RangeAdaptiveSurfaceMap &&) noexcept =
    default;

const char *adaptive_map_mode_name(AdaptiveMapMode mode) noexcept {
    switch (mode) {
        case AdaptiveMapMode::FixedGridBaseline: return "fixed_grid_baseline";
        case AdaptiveMapMode::IntraVoxelMultiSlot: return "intra_voxel_multi_slot";
        case AdaptiveMapMode::FullRangeAdaptive: return "full_range_adaptive";
    }
    return "unknown";
}

AdaptiveMapMode RangeAdaptiveSurfaceMap::mode() const noexcept { return impl_->mode; }
const RangeAdaptiveConfig &RangeAdaptiveSurfaceMap::config() const noexcept {
    return impl_->config;
}

RangeAdaptiveLidarQuery RangeAdaptiveSurfaceMap::predict_point(const Eigen::Vector3d &point_W,
                                                              double range_m) {
    RangeAdaptiveLidarQuery query;
    const VoxelKey key = voxel_key_from_point(point_W, impl_->config.voxel_size_m);
    bool has_usable = false;
    const auto cell_it = impl_->cells.find(key);
    if (cell_it != impl_->cells.end()) {
        const CellData &cell = cell_it->second;
        int best_slot = -1;
        double best_abs = impl_->config.max_point_to_plane_m + 1e-12;
        double best_residual = 0.0;
        for (size_t i = 0; i < cell.slots.size(); ++i) {
            const SlotData &slot = cell.slots[i];
            if (!Impl::predictable(slot)) continue;
            has_usable = true;
            const double residual = slot.fit.normal.dot(point_W - slot.fit.center);
            if (std::abs(residual) <= impl_->config.max_point_to_plane_m &&
                std::abs(residual) < best_abs) {
                best_abs = std::abs(residual);
                best_residual = residual;
                best_slot = static_cast<int>(i);
            }
        }
        if (best_slot >= 0) {
            const SlotData &slot = cell.slots[static_cast<size_t>(best_slot)];
            query.matched = true;
            query.residual_m = best_residual;
            query.surface_id = slot.surface_id;
            return query;
        }
    }
    if (impl_->mode != AdaptiveMapMode::FullRangeAdaptive ||
        range_m <= impl_->config.far_range_m || has_usable) {
        return query;
    }
    const CellData *self = cell_it == impl_->cells.end() ? nullptr : &cell_it->second;
    if (self && self->points.size() >= impl_->config.min_plane_points) return query;
    query.far_joint_attempted = true;
    query.far_joint = impl_->far_joint_predict(key, self, point_W, query);
    query.matched = query.far_joint;
    return query;
}

std::vector<RangeAdaptiveVisualProbe> RangeAdaptiveSurfaceMap::collect_visual_probes(
    const ObservationFrameRecord &frame, const Eigen::Isometry3d &T_C_W_eval,
    const Eigen::Isometry3d &T_W_I_eval) const {
    std::vector<RangeAdaptiveVisualProbe> probes;
    const bool camera_usable = frame.has_camera && frame.heldout_gray_image.valid() &&
                              impl_->config.max_visual_probes_per_frame > 0 &&
                              std::isfinite(frame.fx) && std::isfinite(frame.fy) &&
                              std::isfinite(frame.cx) && std::isfinite(frame.cy) &&
                              frame.fx > 0.0 && frame.fy > 0.0 &&
                              std::isfinite(frame.exposure_a) &&
                              std::isfinite(frame.exposure_b) &&
                              T_C_W_eval.matrix().allFinite() && T_W_I_eval.matrix().allFinite();
    if (!camera_usable) return probes;
    const double width = static_cast<double>(frame.heldout_gray_image.width);
    const double height = static_cast<double>(frame.heldout_gray_image.height);
    std::map<std::pair<uint64_t, uint64_t>, RangeAdaptiveVisualProbe> latest;
    for (const auto &cell_entry : impl_->cells) {
        const CellData &cell = cell_entry.second;
        for (const auto &slot : cell.slots) {
            if (!Impl::predictable(slot)) continue;
            for (const auto &patch : slot.patches) {
                if (!patch_reference_is_usable(patch, frame)) continue;
                const Eigen::Vector3d point_C = T_C_W_eval * patch.point_W;
                if (!point_C.allFinite() || !(point_C.z() > 0.1)) continue;
                const double u = frame.fx * point_C.x() / point_C.z() + frame.cx;
                const double v = frame.fy * point_C.y() / point_C.z() + frame.cy;
                if (!(u >= 0.0 && u <= width - 1.0 && v >= 0.0 && v <= height - 1.0)) continue;
                RangeAdaptiveVisualProbe probe;
                probe.surface_id = slot.surface_id;
                probe.slot = slot.slot;
                probe.center_W = slot.fit.center;
                probe.normal_W = slot.fit.normal;
                probe.range_m = point_C.norm();
                probe.reference = patch;
                const auto key = std::make_pair(slot.surface_id, patch.visual_point_id);
                const auto found = latest.find(key);
                if (found == latest.end() ||
                    patch.stamp_ns > found->second.reference.stamp_ns ||
                    (patch.stamp_ns == found->second.reference.stamp_ns &&
                     patch.keyframe_id > found->second.reference.keyframe_id)) {
                    latest[key] = std::move(probe);
                }
            }
        }
    }
    probes.reserve(std::min(latest.size(), impl_->config.max_visual_probes_per_frame));
    for (auto &entry : latest) {
        if (probes.size() >= impl_->config.max_visual_probes_per_frame) break;
        probes.push_back(std::move(entry.second));
    }
    return probes;
}

bool RangeAdaptiveSurfaceMap::ingest_frame(const ObservationFrameRecord &frame,
                                           const Eigen::Isometry3d &T_W_I_eval,
                                           const Eigen::Isometry3d &T_C_W_eval,
                                           bool use_ref_pose) {
    if (!SnapshotMetadata{}.matches_calibration(frame.calibration_revision, frame.rays) ||
        !T_W_I_eval.matrix().allFinite() ||
        !T_C_W_eval.matrix().allFinite()) {
        return false;
    }
    const double voxel_size = impl_->config.voxel_size_m;
    Eigen::Isometry3d T_delta = Eigen::Isometry3d::Identity();
    if (use_ref_pose) {
        if (!frame.T_W_I.matrix().allFinite()) return false;
        T_delta = T_W_I_eval * frame.T_W_I.inverse();
    }
    impl_->lidar_origin_I = lidar_origin_in_imu(frame, impl_->lidar_origin_I);
    if (frame.keyframe_id > 0 && frame.map_lidar_admitted) {
        std::unordered_map<VoxelKey, std::vector<SupportPoint>, VoxelKeyHash> batch;
        for (const auto &point : frame.lidar_points) {
            if (!point.is_static || !point.point_I.allFinite()) continue;
            const Eigen::Vector3d point_W = T_W_I_eval * point.point_I;
            if (!point_W.allFinite()) continue;
            SupportPoint support;
            support.p_W = point_W;
            support.keyframe_id = frame.keyframe_id;
            support.stamp_ns = frame.stamp_ns;
            const Eigen::Vector3d delta = point.point_I - impl_->lidar_origin_I;
            const double range = delta.norm();
            support.range_m = static_cast<float>(range);
            if (range > 1e-9) support.dir = (T_W_I_eval.linear() * (delta / range)).cast<float>();
            batch[voxel_key_from_point(point_W, voxel_size)].push_back(support);
        }
        for (auto &entry : batch) {
            CellData &cell = impl_->cells[entry.first];
            cell.key = entry.first;
            cell.points.insert(cell.points.end(), entry.second.begin(), entry.second.end());
            impl_->rebuild_cell(cell, frame.keyframe_id);
        }
    }
    for (const auto &source_patch : frame.visual_patches) {
        if (source_patch.stamp_ns > frame.stamp_ns) continue;
        VisualPatchObservation patch = source_patch;
        if (use_ref_pose) {
            if (!patch.point_W.allFinite() || !patch.normal_W.allFinite()) continue;
            patch.point_W = T_delta * patch.point_W;
            patch.normal_W = T_delta.linear() * patch.normal_W;
            patch.T_C_W = T_C_W_eval;
        }
        if (!patch.point_W.allFinite()) continue;
        const VoxelKey key = voxel_key_from_point(patch.point_W, voxel_size);
        CellData &cell = impl_->cells[key];
        cell.key = key;
        impl_->add_patch(cell, patch);
    }
    if (frame.keyframe_id > 0) {
        for (const auto &ray : frame.rays) {
            if (!ray.is_hit && ray.stamp_ns <= frame.stamp_ns) {
                impl_->process_free_ray(ray, T_W_I_eval);
            }
        }
    }
    return true;
}

std::vector<RangeAdaptiveSurfaceView> RangeAdaptiveSurfaceMap::surfaces_in_voxel(
    const VoxelKey &voxel_key) const {
    const auto it = impl_->cells.find(voxel_key);
    if (it == impl_->cells.end()) return {};
    return impl_->views_of(it->second);
}

RangeAdaptiveMapStats RangeAdaptiveSurfaceMap::stats() const {
    RangeAdaptiveMapStats stats;
    stats.split_events = impl_->split_events;
    stats.merge_events = impl_->merge_events;
    stats.weak_split_rollbacks = impl_->weak_split_rollbacks;
    stats.texture_assisted_splits = impl_->texture_assisted_splits;
    stats.far_joint_voxels = impl_->far_joint_voxels.size();
    stats.dispute_events = impl_->dispute_events;
    stats.archive_events = impl_->archive_events;
    stats.surfaces_ever_verified = impl_->surfaces_ever_verified;
    stats.dispute_events_by_bucket = impl_->dispute_by_bucket;
    stats.archive_events_by_bucket = impl_->archive_by_bucket;
    stats.surfaces_ever_verified_by_bucket = impl_->verified_by_bucket;
    stats.free_rays_tested = impl_->free_rays_tested;
    stats.free_ray_passes = impl_->free_ray_passes;
    for (const auto &entry : impl_->cells) {
        const CellData &cell = entry.second;
        if (cell.slots.empty()) continue;
        bool has_needs_split = false;
        for (const auto &slot : cell.slots) {
            if (slot.needs_split) {
                has_needs_split = true;
                ++stats.needs_split_surfaces;
            }
            switch (slot.state) {
                case LifecycleState::Candidate: ++stats.candidate; break;
                case LifecycleState::Active: ++stats.active; break;
                case LifecycleState::Verified: ++stats.verified; break;
                case LifecycleState::Disputed: ++stats.disputed; break;
                case LifecycleState::Archived: ++stats.archived; break;
            }
            if (slot.slot > 0) {
                ++stats.multi_slot_surfaces;
                ++stats.multi_slot_surfaces_by_bucket[bucket_of_range(
                    slot.fit.mean_range_m, impl_->config)];
                if (Impl::predictable(slot)) {
                    ++stats.multi_slot_active_surfaces;
                }
            }
        }
        if (has_needs_split) ++stats.needs_split_voxels;
        if (cell.slots.size() > 1) ++stats.multi_slot_voxels;
        stats.max_slots_used = std::max(stats.max_slots_used, cell.slots.size());
    }
    return stats;
}

size_t RangeAdaptiveSurfaceMap::voxel_count() const noexcept {
    size_t count = 0;
    for (const auto &entry : impl_->cells) {
        if (!entry.second.points.empty()) ++count;
    }
    return count;
}

size_t RangeAdaptiveSurfaceMap::surface_count() const noexcept {
    size_t count = 0;
    for (const auto &entry : impl_->cells) count += entry.second.slots.size();
    return count;
}

} // 命名空间 embodied_navigation::unified_map
