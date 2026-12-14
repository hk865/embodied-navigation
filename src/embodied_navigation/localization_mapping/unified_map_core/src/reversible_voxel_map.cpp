#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>

namespace embodied_navigation::unified_map {

namespace {

// 构造确定性右手法向正交切基 [t_u, t_v]，供 2-DoF 法向扰动使用。
Eigen::Matrix<double, 3, 2> tangent_basis(const Eigen::Vector3d &unit_normal) noexcept {
    Eigen::Index min_axis = 0;
    unit_normal.cwiseAbs().minCoeff(&min_axis);
    const Eigen::Vector3d t_u = unit_normal.cross(Eigen::Vector3d::Unit(min_axis)).normalized();
    const Eigen::Vector3d t_v = unit_normal.cross(t_u).normalized();
    Eigen::Matrix<double, 3, 2> basis;
    basis.col(0) = t_u;
    basis.col(1) = t_v;
    return basis;
}

} // namespace

void Cluster10d::add_point(const Eigen::Vector3d &point, double weight) noexcept {
    if (!(weight > 0.0) || !std::isfinite(weight) || !point.allFinite()) {
        return;
    }
    weight_sum += weight;
    first_moment += weight * point;
    second_moment.noalias() += weight * (point * point.transpose());
    ++point_count;
}

void Cluster10d::merge(const Cluster10d &other) noexcept {
    if (other.weight_sum <= 0.0) {
        return;
    }
    weight_sum += other.weight_sum;
    first_moment += other.first_moment;
    second_moment += other.second_moment;
    point_count += other.point_count;
}

Cluster10d Cluster10d::transformed(const Eigen::Isometry3d &T_target_source) const noexcept {
    if (weight_sum <= 0.0) {
        return {};
    }
    Eigen::Matrix4d M = Eigen::Matrix4d::Zero();
    M.topLeftCorner<3, 3>() = second_moment;
    M.topRightCorner<3, 1>() = first_moment;
    M.bottomLeftCorner<1, 3>() = first_moment.transpose();
    M(3, 3) = weight_sum;

    const Eigen::Matrix4d T = T_target_source.matrix();
    Eigen::Matrix4d M_out = T * M * T.transpose();
    M_out = 0.5 * (M_out + M_out.transpose());

    Cluster10d res;
    res.weight_sum = M_out(3, 3);
    res.first_moment = M_out.topRightCorner<3, 1>();
    res.second_moment = M_out.topLeftCorner<3, 3>();
    res.point_count = point_count;
    return res;
}

Cluster10d::GeometrySummary Cluster10d::eigen_geometry(uint32_t min_points) const noexcept {
    GeometrySummary out;
    if (point_count < min_points || weight_sum <= 1e-12) {
        return out;
    }
    const Eigen::Vector3d mu = first_moment / weight_sum;
    Eigen::Matrix3d cov = (second_moment / weight_sum) - (mu * mu.transpose());
    cov = 0.5 * (cov + cov.transpose());
    if (!cov.allFinite()) {
        return out;
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov);
    if (solver.info() != Eigen::Success) {
        return out;
    }
    Eigen::Vector3d evals = solver.eigenvalues().cwiseMax(0.0);
    out.valid = true;
    out.centroid = mu;
    out.normal = solver.eigenvectors().col(0).normalized();
    out.eigenvalues_asc = evals;
    out.spectral_gap = std::max(0.0, evals(1) - evals(0));
    return out;
}

bool GrayImageView::sample_bilinear(double u, double v, double &intensity, double &grad_u,
                                    double &grad_v, double border) const noexcept {
    if (!valid()) {
        return false;
    }
    if (u < border || v < border || u > static_cast<double>(width - 1) - border ||
        v > static_cast<double>(height - 1) - border) {
        return false;
    }
    const int x0 = static_cast<int>(std::floor(u));
    const int y0 = static_cast<int>(std::floor(v));
    if (x0 < 0 || y0 < 0 || x0 + 1 >= width || y0 + 1 >= height) {
        return false;
    }
    const double dx = u - static_cast<double>(x0);
    const double dy = v - static_cast<double>(y0);

    const double i00 = intensities[static_cast<size_t>(y0) * width + x0];
    const double i10 = intensities[static_cast<size_t>(y0) * width + x0 + 1];
    const double i01 = intensities[static_cast<size_t>(y0 + 1) * width + x0];
    const double i11 = intensities[static_cast<size_t>(y0 + 1) * width + x0 + 1];

    intensity = (1.0 - dx) * (1.0 - dy) * i00 + dx * (1.0 - dy) * i10 +
                (1.0 - dx) * dy * i01 + dx * dy * i11;
    grad_u = (1.0 - dy) * (i10 - i00) + dy * (i11 - i01);
    grad_v = (1.0 - dx) * (i01 - i00) + dx * (i11 - i10);
    return std::isfinite(intensity) && std::isfinite(grad_u) && std::isfinite(grad_v);
}

UnifiedReversibleMap::UnifiedReversibleMap(UnifiedMapConfig config) : config_(config) {
    meta_.snapshot_id = 1;
    meta_.reset_generation = 0;
    meta_.pose_revision = 0;
    meta_.observation_watermark = 0;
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
    surf.plane_supported = summary.valid && summary.spectral_gap >= config_.min_spectral_gap;
    // 用面内二阶矩估计可见支撑半径，避免无限延长平面吸收邻面穿空射线。
    surf.support_radius = 2.5 * std::sqrt(summary.eigenvalues_asc.tail<2>().sum());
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

std::vector<UnifiedReversibleMap::AssociationPlane> UnifiedReversibleMap::association_planes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<AssociationPlane> out;
    out.reserve(surfaces_.size());
    for (const auto &[id,s] : surfaces_) {
        out.push_back({id,s.center_W,s.normal_W,s.support_radius,s.plane_supported && !s.needs_split});
    }
    return out;
}

void UnifiedReversibleMap::ingest_keyframe(const KeyframeObservationBatch &batch) {
    std::lock_guard<std::mutex> lock(mutex_);
    // 不可靠位姿或标定失效的关键帧只做跳过隔离，不写入长期/活跃统计以免污染历史地图。
    if (batch.association_snapshot && *batch.association_snapshot != meta_.snapshot_id) return;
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
            // 重占据后的物体可能已经换过，旧纹理不作为新一段的观测。
            if (!config_.store_raw_points) surf.visual_patches.clear();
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
            // 本帧的同面簇已经投过一次命中票，保留其射线仅用于后端修订重放。
            if (ray.is_hit && it->second.kf_clusters_I.count(batch.keyframe_id)) continue;
            apply_ray_pass_locked(it->second, ray, batch.T_W_I, false);
        }
    }

    // 3. 记录多视角视觉原始证据。
    for (const auto &[surf_id, patch] : batch.visual_patches) {
        auto it = surfaces_.find(surf_id);
        if (it != surfaces_.end()) {
            auto &views = it->second.visual_patches;
            // 在线模式只保留同面最近四幅裁剪，离线全量模式保留所有证据。
            if (!config_.store_raw_points && views.size() >= 4) views.erase(views.begin());
            views.push_back(patch);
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
            // 空间格号可被后续新表面使用，旧射线不可跨越容量清退重放。
            ray_history_.erase(std::remove_if(ray_history_.begin(),ray_history_.end(),
                [&](const RawRayEvidence &ray) { return !surfaces_.count(ray.surface_id); }),
                ray_history_.end());
        }
        if (!config_.store_raw_points && keyframe_poses_.size() > 256) {
            std::unordered_set<uint64_t> referenced_kfs;
            for (const auto &kv : surfaces_) {
                for (const auto &kf_entry : kv.second.kf_clusters_I) {
                    referenced_kfs.insert(kf_entry.first);
                }
            }
            for (auto it = keyframe_poses_.begin();
                 it != keyframe_poses_.end() && keyframe_poses_.size() > 256;) {
                if (it->first + 128 < batch.keyframe_id && referenced_kfs.count(it->first) == 0) {
                    it = keyframe_poses_.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }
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
        est.texture_views = surf.visual_patches.size();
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

UnifiedReversibleMap::NormalRefineResult
UnifiedReversibleMap::refine_surface_normal_multiview(uint64_t surface_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    NormalRefineResult res;
    auto it = surfaces_.find(surface_id);
    if (it == surfaces_.end()) {
        res.reason = "surface_not_found";
        return res;
    }
    auto &surf = it->second;
    if (surf.visual_patches.size() < 2) {
        res.reason = "insufficient_views";
        return res;
    }

    const auto &ref = surf.visual_patches.front();
    if (ref.sample_uv.size() != ref.sample_intensities.size() || ref.sample_uv.empty()) {
        res.reason = "empty_reference_samples";
        return res;
    }

    const Eigen::Matrix3d R_rw = ref.T_C_W.linear();
    const Eigen::Vector3d C_r = -R_rw.transpose() * ref.T_C_W.translation();
    const double depth_to_surface = std::max(0.1, (surf.center_W - C_r).norm());

    // 检查是否存在有效相机平移视差（纯旋转 t_cr == 0 对 n, d 无几何信息，必须拒绝）。
    std::vector<size_t> valid_comp_indices;
    for (size_t idx = 1; idx < surf.visual_patches.size(); ++idx) {
        const auto &comp = surf.visual_patches[idx];
        if (!comp.image.valid()) {
            continue;
        }
        const Eigen::Vector3d C_c = -comp.T_C_W.linear().transpose() * comp.T_C_W.translation();
        const double parallax_ratio = (C_c - C_r).norm() / depth_to_surface;
        if (parallax_ratio >= config_.min_parallax_ratio) {
            valid_comp_indices.push_back(idx);
        }
    }
    if (valid_comp_indices.empty()) {
        res.reason = "insufficient_parallax";
        return res;
    }

    // 在保留 LiDAR 锚点 center_W 下，对法向切空间 2 个自由度做联合光度-相机不确定度边缘化高斯-牛顿精化。
    Eigen::Vector3d n_cur = surf.normal_W.normalized();
    double prev_cost = std::numeric_limits<double>::infinity();
    Eigen::Matrix2d last_H_marg = Eigen::Matrix2d::Identity();

    auto eval_cost = [&](const Eigen::Vector3d &n_cand, size_t &used_obs) {
        double cost = 0.0;
        used_obs = 0;
        for (size_t idx : valid_comp_indices) {
            const auto &comp = surf.visual_patches[idx];
            const Eigen::Matrix3d R_cw = comp.T_C_W.linear();
            const Eigen::Vector3d t_cw = comp.T_C_W.translation();
            const double inv_var = 1.0 / std::max(1e-4, comp.intensity_sigma * comp.intensity_sigma);
            for (size_t s = 0; s < ref.sample_uv.size(); ++s) {
                const Eigen::Vector3d v_ref((ref.sample_uv[s].x() - ref.cx) / ref.fx,
                                            (ref.sample_uv[s].y() - ref.cy) / ref.fy, 1.0);
                const Eigen::Vector3d r_W = R_rw.transpose() * v_ref;
                const double denom = n_cand.dot(r_W);
                if (std::abs(denom) < 1e-5) {
                    continue;
                }
                const double lambda = n_cand.dot(surf.center_W - C_r) / denom;
                if (!(lambda > 0.1)) {
                    continue;
                }
                const Eigen::Vector3d X_W = C_r + lambda * r_W;
                const Eigen::Vector3d X_c = R_cw * X_W + t_cw;
                if (!(X_c.z() > 0.1)) {
                    continue;
                }
                const double u_c = comp.fx * (X_c.x() / X_c.z()) + comp.cx;
                const double v_c = comp.fy * (X_c.y() / X_c.z()) + comp.cy;
                double ic = 0.0, gu = 0.0, gv = 0.0;
                if (!comp.image.sample_bilinear(u_c, v_c, ic, gu, gv)) {
                    continue;
                }
                const double r = ic - (comp.exposure_a * ref.sample_intensities[s] + comp.exposure_b);
                cost += 0.5 * inv_var * r * r;
                ++used_obs;
            }
        }
        return cost;
    };

    size_t init_obs = 0;
    prev_cost = eval_cost(n_cur, init_obs);
    if (init_obs < 4) {
        res.reason = "insufficient_visible_samples";
        return res;
    }
    res.residual_before = prev_cost;
    res.residual_after = prev_cost;

    double total_grad_energy = 0.0;
    for (int iter = 0; iter < config_.refine_max_iterations; ++iter) {
        const Eigen::Matrix<double, 3, 2> basis = tangent_basis(n_cur);
        Eigen::Matrix2d H_theta = Eigen::Matrix2d::Zero();
        Eigen::Vector2d g_theta = Eigen::Vector2d::Zero();
        double iter_grad_energy = 0.0;

        for (size_t idx : valid_comp_indices) {
            const auto &comp = surf.visual_patches[idx];
            const Eigen::Matrix3d R_cw = comp.T_C_W.linear();
            const Eigen::Vector3d t_cw = comp.T_C_W.translation();
            const double inv_var = 1.0 / std::max(1e-4, comp.intensity_sigma * comp.intensity_sigma);

            Eigen::Matrix2d H_tt_pair = Eigen::Matrix2d::Zero();
            Eigen::Vector2d g_t_pair = Eigen::Vector2d::Zero();
            Eigen::Matrix<double, 2, 6> H_tx_pair = Eigen::Matrix<double, 2, 6>::Zero();
            Eigen::Matrix<double, 6, 6> H_xx_pair = Eigen::Matrix<double, 6, 6>::Zero();

            for (size_t s = 0; s < ref.sample_uv.size(); ++s) {
                const Eigen::Vector3d v_ref((ref.sample_uv[s].x() - ref.cx) / ref.fx,
                                            (ref.sample_uv[s].y() - ref.cy) / ref.fy, 1.0);
                const Eigen::Vector3d r_W = R_rw.transpose() * v_ref;
                const double denom = n_cur.dot(r_W);
                if (std::abs(denom) < 1e-5) {
                    continue;
                }
                const double lambda = n_cur.dot(surf.center_W - C_r) / denom;
                if (!(lambda > 0.1)) {
                    continue;
                }
                const Eigen::Vector3d X_W = C_r + lambda * r_W;
                const Eigen::Vector3d X_c = R_cw * X_W + t_cw;
                if (!(X_c.z() > 0.1)) {
                    continue;
                }
                const double u_c = comp.fx * (X_c.x() / X_c.z()) + comp.cx;
                const double v_c = comp.fy * (X_c.y() / X_c.z()) + comp.cy;
                double ic = 0.0, gu = 0.0, gv = 0.0;
                if (!comp.image.sample_bilinear(u_c, v_c, ic, gu, gv)) {
                    continue;
                }
                const double r = ic - (comp.exposure_a * ref.sample_intensities[s] + comp.exposure_b);
                iter_grad_energy += gu * gu + gv * gv;

                Eigen::Matrix<double, 2, 3> J_proj;
                const double inv_z = 1.0 / X_c.z();
                const double inv_z2 = inv_z * inv_z;
                J_proj << comp.fx * inv_z, 0.0, -comp.fx * X_c.x() * inv_z2, 0.0,
                    comp.fy * inv_z, -comp.fy * X_c.y() * inv_z2;

                const Eigen::RowVector3d g_X_W = Eigen::RowVector2d(gu, gv) * J_proj * R_cw;
                // dX_W / dtheta = r_W * (center_W - X_W)^T * basis / (n^T r_W)
                const Eigen::RowVector2d J_theta =
                    (g_X_W * r_W) * (((surf.center_W - X_W).transpose() * basis) / denom);

                // 相机相对位姿不确定度块 J_x = dI/du * du/dX_c * [-skew(X_c), I_3]
                Eigen::Matrix<double, 3, 6> dXc_dxi;
                dXc_dxi << 0.0, X_c.z(), -X_c.y(), 1.0, 0.0, 0.0, -X_c.z(), 0.0, X_c.x(), 0.0, 1.0,
                    0.0, X_c.y(), -X_c.x(), 0.0, 0.0, 0.0, 1.0;
                const Eigen::Matrix<double, 1, 6> J_x =
                    Eigen::RowVector2d(gu, gv) * J_proj * dXc_dxi;

                H_tt_pair.noalias() += inv_var * (J_theta.transpose() * J_theta);
                g_t_pair.noalias() += inv_var * (J_theta.transpose() * r);
                H_tx_pair.noalias() += inv_var * (J_theta.transpose() * J_x);
                H_xx_pair.noalias() += inv_var * (J_x.transpose() * J_x);
            }

            // 边缘化相机位姿不确定度（IMU+里程计协方差越小，P_rel^-1 越大，H_marg 退化越少）。
            Eigen::Matrix<double, 6, 6> P_rel = ref.pose_cov + comp.pose_cov;
            P_rel += Eigen::Matrix<double, 6, 6>::Identity() * 1e-8;
            const Eigen::Matrix<double, 6, 6> info_xx = H_xx_pair + P_rel.inverse();
            const Eigen::Matrix<double, 2, 6> K_marg =
                H_tx_pair * info_xx.ldlt().solve(Eigen::Matrix<double, 6, 6>::Identity());
            H_theta += H_tt_pair - K_marg * H_tx_pair.transpose();
            g_theta += g_t_pair;
        }

        total_grad_energy = iter_grad_energy;
        if (iter == 0 && total_grad_energy < config_.min_grad_energy) {
            res.reason = "insufficient_texture_gradient";
            return res;
        }
        Eigen::Matrix2d H_damped = H_theta + Eigen::Matrix2d::Identity() * 1e-4;
        const Eigen::Vector2d step = -H_damped.ldlt().solve(g_theta);
        if (!step.allFinite()) {
            break;
        }
        last_H_marg = H_theta;
        const Eigen::Vector3d n_next = (n_cur + basis * step).normalized();
        size_t obs_next = 0;
        const double next_cost = eval_cost(n_next, obs_next);
        if (next_cost < prev_cost && obs_next >= 4) {
            n_cur = n_next;
            prev_cost = next_cost;
            res.residual_after = next_cost;
            if (step.norm() < 1e-5) {
                break;
            }
        } else {
            break;
        }
    }

    // 校验精化后法向是否仍然符合 LiDAR 10 标量原始面厚度（绝不篡改 Cluster10d 本身）。
    Cluster10d agg;
    for (const auto &[kf_id, local_cluster] : surf.kf_clusters_I) {
        auto it_pose = keyframe_poses_.find(kf_id);
        if (it_pose != keyframe_poses_.end()) {
            agg.merge(local_cluster.transformed(it_pose->second));
        }
    }
    const auto summary = agg.eigen_geometry(5);
    if (summary.valid) {
        const Eigen::Vector3d mu = agg.first_moment / agg.weight_sum;
        const Eigen::Matrix3d cov = (agg.second_moment / agg.weight_sum) - (mu * mu.transpose());
        const double projected_rms = std::sqrt(std::max(0.0, n_cur.dot(cov * n_cur)));
        if (projected_rms > config_.refine_max_lidar_rms_m) {
            surf.needs_split = true;
            res.needs_split = true;
            res.reason = "lidar_consistency_rejected_needs_split";
            return res;
        }
    }

    surf.normal_W = n_cur;
    surf.offset_W = -surf.normal_W.dot(surf.center_W);
    surf.has_visual_normal_override = true;
    const Eigen::Matrix2d cov_tan =
        (last_H_marg + Eigen::Matrix2d::Identity() * 1e-2).ldlt().solve(Eigen::Matrix2d::Identity());
    surf.cov_3x3.topLeftCorner<2, 2>() = cov_tan;
    ++surf.version;

    res.updated = true;
    res.refined_normal_W = n_cur;
    res.reason = "ok";
    return res;
}

UnifiedReversibleMap::CommitResult
UnifiedReversibleMap::commit_backend_delta(const BackendDeltaProposal &delta) {
    std::lock_guard<std::mutex> lock(mutex_);
    CommitResult res;
    if (delta.reset_generation != meta_.reset_generation) {
        res.rejection_reason = "stale_reset_generation";
        return res;
    }
    if (delta.calibration_revision != meta_.calibration_revision) {
        res.rejection_reason = "calibration_revision_mismatch";
        return res;
    }
    if (delta.base_snapshot_id == 0 || delta.base_snapshot_id > meta_.snapshot_id) {
        res.rejection_reason = "invalid_base_snapshot_id";
        return res;
    }

    // 同一关键帧内相机与 IMU 的相对关系不随位姿图修订改变。
    for (auto &[id, surf] : surfaces_) {
        for (auto &view : surf.visual_patches) {
            auto before = keyframe_poses_.find(view.keyframe_id);
            auto after = delta.updated_keyframe_poses.find(view.keyframe_id);
            if (before != keyframe_poses_.end() && after != delta.updated_keyframe_poses.end()) {
                view.T_C_W = view.T_C_W * before->second * after->second.inverse();
            }
        }
    }
    // 保留在 base_observation_watermark 之后并发进来的新关键帧位姿，仅覆写提案中修订的历史位姿。
    for (const auto &[kf_id, new_pose] : delta.updated_keyframe_poses) {
        keyframe_poses_[kf_id] = new_pose;
    }

    // 按新位姿重算所有关键帧局部簇，必要时从 IMU 局部系支持点重分桶；并重放原始射线消去截断减法误差。
    for (auto &[id, surf] : surfaces_) {
        // 在线模式只有压缩点簇，仍可用二阶矩更新同锚几何。
        if (!config_.store_raw_points) recompute_lidar_geometry_locked(surf);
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

    ++meta_.pose_revision;
    ++meta_.snapshot_id;
    meta_.base_snapshot_id = delta.base_snapshot_id;
    meta_.correction_reference_keyframe_id = delta.correction_reference_keyframe_id;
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
    keyframe_poses_.clear();
    surfaces_.clear();
    ray_history_.clear();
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
    est.texture_views = s.visual_patches.size();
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

} // namespace embodied_navigation::unified_map
