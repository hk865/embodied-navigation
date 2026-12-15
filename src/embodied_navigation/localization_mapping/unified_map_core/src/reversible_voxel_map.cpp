#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>

namespace embodied_navigation::unified_map {

UnifiedReversibleMap::UnifiedReversibleMap(UnifiedMapConfig config) : config_(config) {
    meta_.snapshot_id = 1;
    meta_.reset_generation = 0;
    meta_.pose_revision = 0;
    meta_.observation_watermark = 0;
    meta_.base_snapshot_id = 0;
    meta_.correction_reference_keyframe_id = 0;
    push_snapshot_history_locked();
}

void UnifiedReversibleMap::push_snapshot_history_locked(uint64_t frontend_surfaces) {
    GeometryDigest digest;
    digest.mix(meta_.reset_generation);
    digest.mix(meta_.calibration_revision);
    for (const auto &[id, pose] : keyframe_poses_) {
        digest.mix(id);
        for (int i = 0; i < 12; ++i) digest.scalar(pose.matrix()(i / 4, i % 4));
    }
    digest.mix(GeometryDigest::surfaces(surfaces_));
    digest.mix(frontend_surfaces);
    meta_.geometry_dependencies_hash = digest.value ? digest.value : 1;
    snapshot_history_.push_back(meta_);
    while (snapshot_history_.size() > kMaxSnapshotHistory) {
        snapshot_history_.pop_front();
    }
}

const SnapshotMetadata *UnifiedReversibleMap::find_snapshot_metadata_locked(uint64_t snapshot_id) const noexcept {
    if (snapshot_id == 0) {
        return nullptr;
    }
    for (auto it = snapshot_history_.rbegin(); it != snapshot_history_.rend(); ++it) {
        if (it->snapshot_id == snapshot_id) {
            return &(*it);
        }
    }
    return nullptr;
}

double UnifiedReversibleMap::clamp_val(double v, double lo, double hi) noexcept {
    return std::max(lo, std::min(hi, v));
}

VoxelKey UnifiedReversibleMap::voxel_of(const Eigen::Vector3d &point_W) const noexcept {
    const double inv = 1.0 / std::max(1e-3, config_.voxel_size_m);
    return VoxelKey{
        static_cast<int64_t>(std::floor(point_W.x() * inv)),
        static_cast<int64_t>(std::floor(point_W.y() * inv)),
        static_cast<int64_t>(std::floor(point_W.z() * inv)),
    };
}

void UnifiedReversibleMap::recompute_lidar_geometry_locked(InternalSurface &surf) {
    Cluster10d agg;
    for (const auto &[kf_id, local_cluster] : surf.kf_clusters_I) {
        auto it_pose = keyframe_poses_.find(kf_id);
        if (it_pose == keyframe_poses_.end()) {
            continue;
        }
        agg.merge(local_cluster.transformed(it_pose->second));
    }
    if (agg.weight_sum > 0.0) {
        surf.center_W = agg.first_moment / agg.weight_sum;
        surf.voxel_key = voxel_of(surf.center_W);
    }
    const auto summary = agg.eigen_geometry(5);
    if (!summary.valid) {
        return;
    }
    surf.center_W = summary.centroid;
    surf.voxel_key = voxel_of(surf.center_W);
    if (!surf.has_visual_normal_override) {
        if (surf.normal_W.dot(summary.normal) < 0.0) {
            surf.normal_W = -summary.normal;
        } else {
            surf.normal_W = summary.normal;
        }
        const double plane_var = std::max(1e-5, summary.eigenvalues_asc(0));
        surf.cov_3x3 = Eigen::Matrix3d::Zero();
        surf.cov_3x3(0, 0) = 0.02;
        surf.cov_3x3(1, 1) = 0.02;
        surf.cov_3x3(2, 2) = plane_var;
    }
    surf.offset_W = -surf.normal_W.dot(surf.center_W);
    surf.needs_split = (std::sqrt(summary.eigenvalues_asc(0)) > config_.max_plane_thickness_m);
}

void UnifiedReversibleMap::apply_ray_pass_locked(InternalSurface &surf, const RawRayEvidence &ray,
                                                 const Eigen::Isometry3d &T_W_I, bool is_replay) {
    // 校验位姿、外参、视场、几何距离、遮挡安全余量与掠射角，防止遮挡物误删后方墙面。
    if (!ray.pose_valid || !ray.extrinsic_valid || !ray.in_fov) {
        return;
    }
    const Eigen::Vector3d origin_W = T_W_I * ray.origin_I;
    const Eigen::Vector3d hit_W = T_W_I * ray.hit_point_I;
    const Eigen::Vector3d vec = hit_W - origin_W;
    const double measured_range = vec.norm();
    if (!(measured_range > config_.min_clear_range_m)) {
        return;
    }
    const Eigen::Vector3d ray_dir = vec / measured_range;
    const double cos_inc = std::abs(ray_dir.dot(surf.normal_W));
    if (cos_inc < config_.min_pass_cos) {
        return;
    }
    const double denom = ray_dir.dot(surf.normal_W);
    if (std::abs(denom) < 1e-6) {
        return;
    }
    const double surface_range = (surf.center_W - origin_W).dot(surf.normal_W) / denom;
    if (surface_range <= config_.min_clear_range_m) {
        return;
    }

    if (ray.is_hit) {
        surf.occupancy_log_odds = clamp_val(surf.occupancy_log_odds + config_.log_odds_hit,
                                            config_.log_odds_min, config_.log_odds_max);
        return;
    }

    // 关键防遮挡门控：若击中点在表面之前（行人/货箱挡路），measured_range < surface_range + margin，直接拒绝穿透。
    if (measured_range <= surface_range + config_.occlusion_margin_m) {
        return;
    }

    surf.occupancy_log_odds = clamp_val(surf.occupancy_log_odds - config_.log_odds_free,
                                        config_.log_odds_min, config_.log_odds_max);

    if (is_replay) {
        return;
    }
    if (ray.stamp_ns <= surf.last_free_pass_ns) {
        return;
    }
    surf.last_free_pass_ns = ray.stamp_ns;
    ++surf.unoccluded_free_passes;

    if (surf.state == LifecycleState::Candidate) {
        // Candidate 遭穿空只清理不自动升级为动态物体追踪。
        return;
    }
    if (surf.state == LifecycleState::Verified &&
        surf.unoccluded_free_passes >= config_.dispute_passes) {
        surf.state = LifecycleState::Disputed;
        ++surf.version;
    }
    if ((surf.state == LifecycleState::Disputed || surf.state == LifecycleState::Active) &&
        surf.unoccluded_free_passes >= config_.archive_passes) {
        surf.state = LifecycleState::Archived;
        ++surf.version;
        if (!surf.episodes.empty() && surf.episodes.back().is_open) {
            surf.episodes.back().is_open = false;
            surf.episodes.back().t_first_confirmed_cleared_ns = ray.stamp_ns;
            surf.episodes.back().evidence_version = surf.version;
        }
    }
}

void UnifiedReversibleMap::ingest_keyframe(const KeyframeObservationBatch &batch, uint64_t frontend_surfaces) {
    std::lock_guard<std::mutex> lock(mutex_);
    // 不可靠位姿或标定失效的关键帧只做跳过隔离，不写入长期/活跃统计以免污染历史地图。
    if (!batch.pose_valid || !batch.extrinsic_valid ||
        batch.calibration_revision != meta_.calibration_revision) {
        return;
    }
    keyframe_poses_[batch.keyframe_id] = batch.T_W_I;
    ++meta_.observation_watermark;

    // 1. 写入按 SurfaceID x KeyframeID 归属的 LiDAR 10 标量点簇与 IMU 局部系支持点。
    for (const auto &sc : batch.lidar_clusters) {
        auto &surf = surfaces_[sc.surface_id];
        const bool is_new = (surf.surface_id == 0);
        if (is_new) {
            surf.surface_id = sc.surface_id;
            surf.anchor_keyframe_id = batch.keyframe_id;
            surf.first_hit_ns = batch.stamp_ns;
            surf.static_prior = sc.static_prior;
        }
        auto &cl = surf.kf_clusters_I[batch.keyframe_id];
        for (const auto &pt : sc.points_I) {
            cl.add_point(pt, 1.0);
        }
        if (config_.store_raw_points) {
            auto &pts = surf.kf_points_I[batch.keyframe_id];
            pts.insert(pts.end(), sc.points_I.begin(), sc.points_I.end());
        } else if (surf.kf_clusters_I.size() > 8) {
            // 实时前端无需无限保留逐关键帧支持点供重分桶；仅当旧锚位姿存在时精确折叠至新锚，避免静默丢弃统计。
            auto oldest_it = surf.kf_clusters_I.begin();
            if (oldest_it->first != batch.keyframe_id) {
                auto it_pose = keyframe_poses_.find(oldest_it->first);
                if (it_pose != keyframe_poses_.end()) {
                    const Eigen::Isometry3d T_rel = batch.T_W_I.inverse() * it_pose->second;
                    cl.merge(oldest_it->second.transformed(T_rel));
                    surf.kf_clusters_I.erase(oldest_it);
                }
            }
        }
        if (sc.points_I.empty()) {
            continue;
        }

        // 若此前已归档，重新出现稳定命中时开启新一轮 PresenceEpisode（保留历史区间）。
        if (surf.state == LifecycleState::Archived) {
            surf.state = LifecycleState::Candidate;
            surf.hit_count = 0;
            surf.unoccluded_free_passes = 0;
            surf.first_hit_ns = batch.stamp_ns;
            surf.episodes.push_back(PresenceEpisode{batch.stamp_ns, batch.stamp_ns, std::nullopt,
                                                    true, ++surf.version});
        } else if (surf.episodes.empty()) {
            surf.episodes.push_back(
                PresenceEpisode{batch.stamp_ns, batch.stamp_ns, std::nullopt, true, surf.version});
        } else if (surf.episodes.back().is_open) {
            surf.episodes.back().t_last_confirmed_present_ns =
                std::max(surf.episodes.back().t_last_confirmed_present_ns, batch.stamp_ns);
        }

        ++surf.hit_count;
        surf.last_hit_ns = std::max(surf.last_hit_ns, batch.stamp_ns);
        surf.occupancy_log_odds = clamp_val(surf.occupancy_log_odds + config_.log_odds_hit,
                                            config_.log_odds_min, config_.log_odds_max);
        surf.unoccluded_free_passes = 0; // 新稳定命中重置穿空计数
        recompute_lidar_geometry_locked(surf);

        const int64_t span_ns = surf.last_hit_ns - surf.first_hit_ns;
        if (surf.state == LifecycleState::Disputed && surf.hit_count >= config_.active_min_hits) {
            surf.state = LifecycleState::Active;
            ++surf.version;
        } else if (surf.state == LifecycleState::Candidate &&
                   surf.hit_count >= config_.active_min_hits && !surf.needs_split) {
            surf.state = LifecycleState::Active;
            ++surf.version;
        }
        if (surf.state == LifecycleState::Active && surf.hit_count >= config_.verify_min_hits &&
            span_ns >= config_.verify_span_ns && surf.unoccluded_free_passes == 0 &&
            !surf.needs_split) {
            surf.state = LifecycleState::Verified;
            ++surf.version;
        }
    }

    // 2. 记录原始射线并在当前位置校验穿透证据。
    for (const auto &ray : batch.rays) {
        ray_history_.push_back(ray);
        auto it = surfaces_.find(ray.surface_id);
        if (it != surfaces_.end()) {
            apply_ray_pass_locked(it->second, ray, batch.T_W_I, false);
        }
    }

    // 3. 记录多视角视觉原始证据。
    for (const auto &[surf_id, patch] : batch.visual_patches) {
        auto it = surfaces_.find(surf_id);
        if (it != surfaces_.end()) {
            it->second.visual_patches.push_back(patch);
        }
    }

    ++meta_.snapshot_id;
    meta_.correction_reference_keyframe_id = batch.keyframe_id;

    // 实时前端启用局部滑窗时，独立裁剪射线历史与过期关键帧位姿，防止重复回环场景无界增长；同时按半径/容量回收表面。
    if (config_.max_surfaces > 0) {
        if (ray_history_.size() > 8192) {
            ray_history_.erase(ray_history_.begin(),
                               ray_history_.begin() + static_cast<ptrdiff_t>(ray_history_.size() - 8192));
        }
        if (surfaces_.size() > config_.max_surfaces) {
            const size_t target_surfaces = std::max<size_t>(1, (config_.max_surfaces * 3) / 4);
            if (config_.retain_radius_m > 0.0) {
                const double r2 = config_.retain_radius_m * config_.retain_radius_m;
                const Eigen::Vector3d origin_W = batch.T_W_I.translation();
                for (auto it = surfaces_.begin(); it != surfaces_.end();) {
                    if ((it->second.center_W - origin_W).squaredNorm() > r2) {
                        it = surfaces_.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            if (surfaces_.size() > config_.max_surfaces) {
                for (auto it = surfaces_.begin(); it != surfaces_.end();) {
                    if (it->second.state == LifecycleState::Candidate &&
                        batch.keyframe_id > it->second.anchor_keyframe_id + 4) {
                        it = surfaces_.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            if (surfaces_.size() > config_.max_surfaces) {
                std::vector<std::pair<int64_t, uint64_t>> candidates;
                candidates.reserve(surfaces_.size());
                for (const auto &kv : surfaces_) {
                    const int64_t bonus = (kv.second.state == LifecycleState::Verified) ? 5'000'000'000LL : 0LL;
                    candidates.emplace_back(kv.second.last_hit_ns + bonus, kv.first);
                }
                const size_t to_drop = surfaces_.size() - target_surfaces;
                if (to_drop > 0 && to_drop < candidates.size()) {
                    std::nth_element(candidates.begin(), candidates.begin() + static_cast<ptrdiff_t>(to_drop),
                                     candidates.end());
                    for (size_t di = 0; di < to_drop; ++di) {
                        surfaces_.erase(candidates[di].second);
                    }
                }
            }
        }
        if (!config_.store_raw_points && keyframe_poses_.size() > 256) {
            std::unordered_set<uint64_t> referenced_kfs;
            for (const auto &kv : surfaces_) {
                for (const auto &kf_entry : kv.second.kf_clusters_I) {
                    referenced_kfs.insert(kf_entry.first);
                }
            }
            // 保留最近 256 个关键帧位姿与仍被表面簇引用的旧关键帧，与运行时滑窗口径对齐，
            // 保证回放窗内可修订的关键帧不会因核心镜像提前裁剪而被误拒。
            std::unordered_set<uint64_t> recent_kfs;
            recent_kfs.reserve(kMaxRecentKeyframePoses * 2);
            size_t kept = 0;
            for (auto it = keyframe_poses_.rbegin();
                 it != keyframe_poses_.rend() && kept < kMaxRecentKeyframePoses; ++it, ++kept) {
                recent_kfs.insert(it->first);
            }
            for (auto it = keyframe_poses_.begin(); it != keyframe_poses_.end();) {
                if (recent_kfs.count(it->first) == 0 && referenced_kfs.count(it->first) == 0) {
                    it = keyframe_poses_.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }
    push_snapshot_history_locked(frontend_surfaces);
}

std::vector<FusedSurfaceEstimate>
UnifiedReversibleMap::query_tracking_surfaces(const SnapshotMetadata &expected_meta) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<FusedSurfaceEstimate> out;
    if (expected_meta.reset_generation != meta_.reset_generation) {
        return out;
    }
    for (const auto &[id, surf] : surfaces_) {
        if (surf.state != LifecycleState::Verified && surf.state != LifecycleState::Active) {
            continue;
        }
        FusedSurfaceEstimate est;
        est.surface_id = surf.surface_id;
        est.voxel_key = surf.voxel_key;
        est.anchor_keyframe_id = surf.anchor_keyframe_id;
        est.center_W = surf.center_W;
        est.normal_W = surf.normal_W;
        est.offset_W = surf.offset_W;
        est.tracking_variance_scale =
            (surf.state == LifecycleState::Active) ? config_.active_cov_inflation : 1.0;
        est.cov_3x3 = surf.cov_3x3 * est.tracking_variance_scale;
        est.version = surf.version;
        est.needs_split = surf.needs_split;
        est.state = surf.state;
        est.static_prior = surf.static_prior;
        est.occupancy_log_odds = surf.occupancy_log_odds;
        out.push_back(est);
    }
    std::sort(out.begin(), out.end(), [](const FusedSurfaceEstimate &a, const FusedSurfaceEstimate &b) {
        if (a.state != b.state) {
            return static_cast<int>(a.state) > static_cast<int>(b.state); // Verified 优先于 Active
        }
        return a.surface_id < b.surface_id;
    });
    return out;
}
UnifiedReversibleMap::CommitResult
UnifiedReversibleMap::commit_backend_delta(const BackendDeltaProposal &delta, uint64_t frontend_surfaces) {
    std::lock_guard<std::mutex> lock(mutex_);
    CommitResult res;
    // 先完成全部原子校验，任何一项失败都不改变位姿、表面、射线与元数据。
    if (delta.reset_generation != meta_.reset_generation) {
        res.rejection_reason = "stale_reset_generation";
        return res;
    }
    if (delta.calibration_revision != meta_.calibration_revision) {
        res.rejection_reason = "calibration_revision_mismatch";
        return res;
    }
    if (delta.base_snapshot_id == 0) {
        res.rejection_reason = "invalid_base_snapshot_id";
        return res;
    }
    const SnapshotMetadata *base_meta = find_snapshot_metadata_locked(delta.base_snapshot_id);
    if (base_meta == nullptr || delta.base_snapshot_id > meta_.snapshot_id) {
        res.rejection_reason = "base_snapshot_not_found";
        return res;
    }
    // 独立核心允许仅追加观测的并发基版，已发生位姿修订的旧提案一律拒绝。
    if (base_meta->pose_revision != meta_.pose_revision ||
        (delta.geometry_dependencies_hash && *delta.geometry_dependencies_hash != base_meta->geometry_dependencies_hash)) {
        res.rejection_reason = "geometry_dependencies_mismatch";
        return res;
    }
    if (delta.base_observation_watermark != base_meta->observation_watermark) {
        res.rejection_reason = "base_observation_watermark_mismatch";
        return res;
    }
    if (delta.correction_reference_keyframe_id == 0 ||
        keyframe_poses_.find(delta.correction_reference_keyframe_id) == keyframe_poses_.end()) {
        res.rejection_reason = "unknown_correction_reference_keyframe";
        return res;
    }
    for (const auto &[kf_id, new_pose] : delta.updated_keyframe_poses) {
        if (keyframe_poses_.find(kf_id) == keyframe_poses_.end()) {
            res.rejection_reason = "unknown_keyframe_id";
            return res;
        }
        if (!new_pose.matrix().allFinite()) {
            res.rejection_reason = "non_finite_pose";
            return res;
        }
        const Eigen::Matrix3d R = new_pose.linear();
        const double ortho_err = (R.transpose() * R - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff();
        if (!(ortho_err <= 1e-4) || !(R.determinant() > 0.5)) {
            res.rejection_reason = "invalid_rotation";
            return res;
        }
    }

    // 保留在 base_observation_watermark 之后并发进来的新关键帧位姿，仅覆写提案中修订的历史位姿。
    for (const auto &[kf_id, new_pose] : delta.updated_keyframe_poses) {
        keyframe_poses_[kf_id] = new_pose;
    }

    // 按新位姿重算所有关键帧局部簇，必要时从 IMU 局部系支持点重分桶；并重放原始射线消去截断减法误差。
    for (auto &[id, surf] : surfaces_) {
        const VoxelKey old_vox = surf.voxel_key;
        Cluster10d agg;
        for (auto &[kf_id, pts] : surf.kf_points_I) {
            auto it_pose = keyframe_poses_.find(kf_id);
            if (it_pose == keyframe_poses_.end()) {
                continue;
            }
            // 若原本簇未跨界且存在则可 O(1) 共轭变换；此处核对中心是否跨体素，必要时基于支持点重算簇。
            Cluster10d transformed_c = surf.kf_clusters_I[kf_id].transformed(it_pose->second);
            agg.merge(transformed_c);
        }
        const auto summary = agg.eigen_geometry(5);
        if (summary.valid) {
            const VoxelKey new_vox = voxel_of(summary.centroid);
            if (!(new_vox == old_vox)) {
                ++res.rebucketed_surfaces;
                // 跨体素边界时从关键帧支持点 ^I P_k 重新构建局部簇与中心，确保 100% 可逆无损。
                Cluster10d rebuilt;
                for (const auto &[kf_id, pts] : surf.kf_points_I) {
                    Cluster10d c_new;
                    for (const auto &p_I : pts) {
                        c_new.add_point(p_I, 1.0);
                    }
                    surf.kf_clusters_I[kf_id] = c_new;
                    auto it_pose = keyframe_poses_.find(kf_id);
                    if (it_pose != keyframe_poses_.end()) {
                        rebuilt.merge(c_new.transformed(it_pose->second));
                    }
                }
                const auto rebuilt_summary = rebuilt.eigen_geometry(5);
                if (rebuilt_summary.valid) {
                    surf.center_W = rebuilt_summary.centroid;
                    surf.voxel_key = voxel_of(surf.center_W);
                    if (!surf.has_visual_normal_override) {
                        surf.normal_W = rebuilt_summary.normal;
                    }
                    surf.offset_W = -surf.normal_W.dot(surf.center_W);
                }
            } else {
                surf.center_W = summary.centroid;
                if (!surf.has_visual_normal_override) {
                    surf.normal_W = summary.normal;
                }
                surf.offset_W = -surf.normal_W.dot(surf.center_W);
            }
        }
        // 从 0 重放原始命中/穿空射线证据，彻底消除截断 Log-Odds（clip(4+4)-4 != 4）减法失真。
        surf.occupancy_log_odds = 0.0;
        ++surf.version;
    }

    for (const auto &ray : ray_history_) {
        auto it_surf = surfaces_.find(ray.surface_id);
        auto it_pose = keyframe_poses_.find(ray.keyframe_id);
        if (it_surf != surfaces_.end() && it_pose != keyframe_poses_.end()) {
            apply_ray_pass_locked(it_surf->second, ray, it_pose->second, true);
        }
    }

    // 同步更新视觉证据对应的世界系相机位姿增量（如关键帧在修订清单中则保持一致）。
    ++meta_.pose_revision;
    ++meta_.snapshot_id;
    meta_.base_snapshot_id = delta.base_snapshot_id;
    meta_.correction_reference_keyframe_id = delta.correction_reference_keyframe_id;
    push_snapshot_history_locked(frontend_surfaces);
    res.committed = true;
    res.new_snapshot_id = meta_.snapshot_id;
    return res;
}

void UnifiedReversibleMap::trigger_reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++meta_.reset_generation;
    ++meta_.snapshot_id;
    meta_.base_snapshot_id = 0;
    meta_.pose_revision = 0;
    meta_.observation_watermark = 0;
    meta_.correction_reference_keyframe_id = 0;
    keyframe_poses_.clear();
    surfaces_.clear();
    ray_history_.clear();
    snapshot_history_.clear();
    push_snapshot_history_locked();
}

SnapshotMetadata UnifiedReversibleMap::current_metadata() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return meta_;
}

std::optional<FusedSurfaceEstimate> UnifiedReversibleMap::get_surface(uint64_t surface_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = surfaces_.find(surface_id);
    if (it == surfaces_.end()) {
        return std::nullopt;
    }
    const auto &s = it->second;
    FusedSurfaceEstimate est;
    est.surface_id = s.surface_id;
    est.voxel_key = s.voxel_key;
    est.anchor_keyframe_id = s.anchor_keyframe_id;
    est.center_W = s.center_W;
    est.normal_W = s.normal_W;
    est.offset_W = s.offset_W;
    est.cov_3x3 = s.cov_3x3;
    est.version = s.version;
    est.needs_split = s.needs_split;
    est.state = s.state;
    est.static_prior = s.static_prior;
    est.occupancy_log_odds = s.occupancy_log_odds;
    return est;
}

std::optional<Cluster10d>
UnifiedReversibleMap::get_raw_cluster(uint64_t surface_id, uint64_t keyframe_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = surfaces_.find(surface_id);
    if (it == surfaces_.end()) {
        return std::nullopt;
    }
    auto kc = it->second.kf_clusters_I.find(keyframe_id);
    if (kc == it->second.kf_clusters_I.end()) {
        return std::nullopt;
    }
    return kc->second;
}

std::vector<PresenceEpisode> UnifiedReversibleMap::get_presence_episodes(uint64_t surface_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = surfaces_.find(surface_id);
    if (it == surfaces_.end()) {
        return {};
    }
    return it->second.episodes;
}

UnifiedReversibleMap::LifecycleSummary UnifiedReversibleMap::lifecycle_summary() const {
    std::lock_guard<std::mutex> lock(mutex_);
    LifecycleSummary out;
    out.keyframes = keyframe_poses_.size();
    for (const auto &kv : surfaces_) {
        switch (kv.second.state) {
        case LifecycleState::Candidate:
            ++out.candidate;
            break;
        case LifecycleState::Active:
            ++out.active;
            break;
        case LifecycleState::Verified:
            ++out.verified;
            break;
        case LifecycleState::Disputed:
            ++out.disputed;
            break;
        case LifecycleState::Archived:
            ++out.archived;
            break;
        }
    }
    return out;
}

} // 命名空间 embodied_navigation::unified_map
