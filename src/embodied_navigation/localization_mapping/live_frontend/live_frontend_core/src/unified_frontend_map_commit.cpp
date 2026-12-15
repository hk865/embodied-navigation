// UnifiedFrontendMap 原子提交实现：点云附着、候选分簇、状态机、自由穿空、纹理池、来源分组与核心镜像。
#include "unified_frontend_map_internal.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace embodied_navigation::live_frontend {
namespace detail {
namespace {

// 逐点/逐射线扫描头解析：优先使用样本/回波自带非零 scan_stamp_ns；缺失时按回波分布解析。
struct ScanStampResolver {
    const std::vector<DeskewedReturn> *returns = nullptr;
    int64_t fallback_stamp = 0;
    int64_t unique_scan = 0; // 非零表示全部有效回波仅共享一个非零扫描头
    bool has_multiple = false;
    static constexpr double kCellM = 0.25;
    static constexpr double kMaxDistM = 0.5;
    std::unordered_map<unified_map::VoxelKey, std::vector<size_t>, unified_map::VoxelKeyHash> hit_hash;

    void init(const std::vector<DeskewedReturn> &rets, int64_t fallback) {
        returns = &rets;
        fallback_stamp = fallback;
        std::set<int64_t> distinct;
        for (const DeskewedReturn &r : rets) {
            if (!r.valid || !r.hit_I.allFinite() || r.scan_stamp_ns == 0) continue;
            distinct.insert(static_cast<int64_t>(r.scan_stamp_ns));
        }
        if (distinct.size() == 1) unique_scan = *distinct.begin();
        has_multiple = distinct.size() > 1;
        if (!has_multiple) return;
        for (size_t i = 0; i < rets.size(); ++i) {
            const DeskewedReturn &r = rets[i];
            if (!r.valid || !r.hit_I.allFinite() || r.scan_stamp_ns == 0) continue;
            hit_hash[voxel_key_of(r.hit_I, kCellM)].push_back(i);
        }
    }

    // 最近回波归属：0.25m 体素哈希 + 27 邻格，最近 hit_I 匹配（<=0.5m）；平局取较小扫描头。
    int64_t nearest_return_scan(const Eigen::Vector3d &p_I) const {
        if (!returns || !p_I.allFinite() || hit_hash.empty()) return fallback_stamp;
        const unified_map::VoxelKey center = voxel_key_of(p_I, kCellM);
        bool found = false;
        double best_dist2 = kMaxDistM * kMaxDistM;
        int64_t best_scan = fallback_stamp;
        const auto visit = [&](const unified_map::VoxelKey &key) {
            const auto it = hit_hash.find(key);
            if (it == hit_hash.end()) return;
            for (size_t idx : it->second) {
                const DeskewedReturn &r = (*returns)[idx];
                const double d2 = (r.hit_I - p_I).squaredNorm();
                if (!(d2 <= kMaxDistM * kMaxDistM)) continue;
                const int64_t scan = r.scan_stamp_ns != 0 ? static_cast<int64_t>(r.scan_stamp_ns) : fallback_stamp;
                if (!found || d2 < best_dist2 - 1e-12 ||
                    (std::abs(d2 - best_dist2) <= 1e-12 && scan < best_scan)) {
                    found = true;
                    best_dist2 = d2;
                    best_scan = scan;
                }
            }
        };
        for_each_neighbor_voxel(center, visit);
        return found ? best_scan : fallback_stamp;
    }

    int64_t resolve_point(const FrameMapCommitBatch::PointSampleI &sample) const {
        if (sample.scan_stamp_ns != 0) return sample.scan_stamp_ns;
        if (unique_scan != 0) return unique_scan;
        if (!has_multiple) return fallback_stamp;
        return nearest_return_scan(sample.point_I);
    }

    int64_t resolve_return(const DeskewedReturn &ret) const {
        if (ret.scan_stamp_ns != 0) return static_cast<int64_t>(ret.scan_stamp_ns);
        if (unique_scan != 0) return unique_scan;
        if (!has_multiple) return fallback_stamp;
        return nearest_return_scan(ret.hit_I);
    }
};

} // namespace

void recompute_source_groups(RuntimeMapState &st) {
    using State = unified_map::LifecycleState;
    // 仅非 Verified 面参与连通分量：按 occupied_voxels（空则 center_voxel）1-ring 接触用 DSU 合组，
    // 但限制合并后分量包围盒轴向跨度 <= 1.5 m 且对角线 <= 1.8 m，防止大场景冷启动链式合并成单一组号；
    // Verified 面独立成组（source_group_id = surface_id）。
    constexpr double kMaxGroupAxisSpanM = 1.5;
    constexpr double kMaxGroupDiagM = 1.8;
    std::vector<uint64_t> non_verified_ids;
    non_verified_ids.reserve(st.surfaces.size());
    for (auto &[sid, s] : st.surfaces) {
        if (s.state == State::Verified) {
            s.source_group_id = s.surface_id;
            continue;
        }
        non_verified_ids.push_back(sid);
    }
    std::sort(non_verified_ids.begin(), non_verified_ids.end());
    std::unordered_map<unified_map::VoxelKey, std::vector<size_t>, unified_map::VoxelKeyHash> voxel_owner;
    voxel_owner.reserve(non_verified_ids.size() * 4 + 16);
    std::vector<Eigen::Vector3d> bbox_min(non_verified_ids.size(), Eigen::Vector3d::Zero());
    std::vector<Eigen::Vector3d> bbox_max(non_verified_ids.size(), Eigen::Vector3d::Zero());
    for (size_t pos = 0; pos < non_verified_ids.size(); ++pos) {
        const RuntimeSurface &s = st.surfaces.at(non_verified_ids[pos]);
        bbox_min[pos] = s.center_W;
        bbox_max[pos] = s.center_W;
        if (s.occupied_voxels.empty()) {
            voxel_owner[s.center_voxel].push_back(pos);
            continue;
        }
        for (const unified_map::VoxelKey &key : s.occupied_voxels) voxel_owner[key].push_back(pos);
    }
    DisjointSet dsu(non_verified_ids.size());
    for (size_t pos = 0; pos < non_verified_ids.size(); ++pos) {
        const RuntimeSurface &s = st.surfaces.at(non_verified_ids[pos]);
        const auto visit_key = [&](const unified_map::VoxelKey &key) {
            const auto it = voxel_owner.find(key);
            if (it == voxel_owner.end()) return;
            for (size_t other : it->second) {
                const size_t r1 = dsu.find(pos);
                const size_t r2 = dsu.find(other);
                if (r1 == r2) continue;
                const Eigen::Vector3d merged_min = bbox_min[r1].cwiseMin(bbox_min[r2]);
                const Eigen::Vector3d merged_max = bbox_max[r1].cwiseMax(bbox_max[r2]);
                const Eigen::Vector3d span = merged_max - merged_min;
                if ((span.array() <= kMaxGroupAxisSpanM).all() && span.norm() <= kMaxGroupDiagM) {
                    dsu.unite(r1, r2);
                    const size_t r_new = dsu.find(r1);
                    bbox_min[r_new] = merged_min;
                    bbox_max[r_new] = merged_max;
                }
            }
        };
        if (s.occupied_voxels.empty()) {
            for_each_neighbor_voxel(s.center_voxel, visit_key);
            continue;
        }
        for (const unified_map::VoxelKey &key : s.occupied_voxels) for_each_neighbor_voxel(key, visit_key);
    }
    std::vector<uint64_t> component_min(non_verified_ids.size(), 0);
    for (size_t pos = 0; pos < non_verified_ids.size(); ++pos) {
        const size_t root = dsu.find(pos);
        if (component_min[root] == 0 || non_verified_ids[pos] < component_min[root]) {
            component_min[root] = non_verified_ids[pos];
        }
    }
    for (size_t pos = 0; pos < non_verified_ids.size(); ++pos) {
        RuntimeSurface &s = st.surfaces.at(non_verified_ids[pos]);
        const uint64_t gid = component_min[dsu.find(pos)];
        s.source_group_id = gid != 0 ? gid : s.surface_id;
    }
}

void apply_commit_batch_to_state(RuntimeMapState &st, const UnifiedFrontendMapConfig &cfg,
                                 const FrameMapCommitBatch &batch,
                                 const Eigen::Isometry3d &T_W_I_eff) {
    using State = unified_map::LifecycleState;
    const Eigen::Isometry3d &T_W_I = T_W_I_eff;
    ScanStampResolver scan_resolver;
    scan_resolver.init(batch.measured_returns, batch.stamp_ns);
    const Eigen::Vector3d sensor_W = T_W_I.translation();
    st.keyframe_poses[batch.keyframe_id] = T_W_I;

    struct TouchedPoints {
        std::vector<Eigen::Vector3d> points_I;
        std::vector<Eigen::Vector3d> points_W;
    };
    std::unordered_map<uint64_t, TouchedPoints> touched; // 仅已存在面
    // 每个命中面的逐点解析扫描头集合：新面与旧面统一由此计票（点命中 +0.85 且 capture+1）。
    std::unordered_map<uint64_t, std::set<int64_t>> point_hit_scans;
    std::unordered_set<uint64_t> hit_surfaces;
    std::vector<ClusterInputPoint> unmatched;

    const auto update_prior = [](RuntimeSurface &s) {
        // 静态先验：logistic(log_odds) 单调且命中时 >=0.5；再乘 0.7^cmf 反映视觉运动反证。
        const double logistic = 1.0 / (1.0 + std::exp(-clamp_value(s.occupancy_log_odds, -3.5, 3.5)));
        const double base = std::isfinite(logistic) ? logistic : 0.5;
        const double decay = std::pow(0.7, static_cast<double>(s.consistent_motion_frames));
        s.static_prior = clamp_value(base * decay, 0.05, 0.99);
    };
    // 逐个登记所有扫描头，包括本帧未获得第二张票的扫描，防止其余切片跨帧补票。
    // 同一面先处理点再处理射线。射线只补占据证据，不能替代建面所需的点命中。
    const auto record_scan_hit = [&](RuntimeSurface &s, int64_t scan, uint64_t keyframe_id,
                                     bool point_hit) -> bool {
        if (!insert_bounded_ledger(s.hit_scan_ids, scan) || s.last_occupied_kf == keyframe_id) return false;
        s.last_occupied_kf = keyframe_id;
        if (point_hit) {
            insert_bounded_ledger(s.hit_keyframe_ids, keyframe_id);
            ++s.capture_count;
            if (s.first_hit_ns == 0 || scan < s.first_hit_ns) s.first_hit_ns = scan;
            if (scan > s.last_hit_ns) s.last_hit_ns = scan;
        }
        s.occupancy_log_odds = clamp_value(s.occupancy_log_odds + kLogOddsHit, -3.5, 3.5);
        s.last_hit_stamp_ns = std::max(s.last_hit_stamp_ns, scan);
        return true;
    };

    // 隐式匹配：先 pending 状态面（Candidate/Disputed/Archived），再 tracking 面；中心体素 + 完整 27 格邻域。
    const auto state_rank = [](State s) -> int {
        switch (s) {
        case State::Candidate: return 0;
        case State::Disputed: return 1;
        case State::Archived: return 2;
        case State::Active: return 0;
        case State::Verified: return 1;
        }
        return 3;
    };
    struct MatchScore {
        uint64_t sid = 0;
        double plane_dist = 0.0;
        double center_dist = 0.0;
        int rank = 0;
    };
    const auto better_match = [](const MatchScore &a, const MatchScore &b) {
        if (a.plane_dist != b.plane_dist) return a.plane_dist < b.plane_dist;
        if (a.center_dist != b.center_dist) return a.center_dist < b.center_dist;
        if (a.rank != b.rank) return a.rank < b.rank;
        return a.sid < b.sid;
    };
    const double voxel_size = std::max(1e-3, cfg.voxel_size_m);
    const auto implicit_match = [&](const Eigen::Vector3d &p_W, bool allow_tracking, uint64_t &out_sid) -> bool {
        const unified_map::VoxelKey center = voxel_key_of(p_W, voxel_size);
        std::array<uint64_t, 64> seen_stack{};
        size_t seen_count = 0;
        std::vector<uint64_t> seen_overflow;
        const auto already_seen = [&](uint64_t sid) -> bool {
            for (size_t k = 0; k < seen_count; ++k) if (seen_stack[k] == sid) return true;
            for (const uint64_t k : seen_overflow) if (k == sid) return true;
            if (seen_count < seen_stack.size()) seen_stack[seen_count++] = sid;
            else seen_overflow.push_back(sid);
            return false;
        };
        MatchScore best_pending, best_tracking;
        bool have_pending = false, have_tracking = false;
        const auto visit_center = [&](const unified_map::VoxelKey &key) {
            const auto it = st.center_index.find(key);
            if (it == st.center_index.end()) return;
            for (uint64_t sid : it->second) {
                if (already_seen(sid)) continue;
                const auto sit = st.surfaces.find(sid);
                if (sit == st.surfaces.end()) continue;
                const RuntimeSurface &s = sit->second;
                const bool is_pending = s.state == State::Candidate || s.state == State::Disputed ||
                                        s.state == State::Archived;
                const bool is_tracking = s.state == State::Active || s.state == State::Verified;
                // 候选点禁止隐式附着 Active/Verified，防止关联不明点绕过静态准入污染跟踪面。
                if (!is_pending && !(is_tracking && allow_tracking)) continue;
                double plane_dist = 0.0, center_dist = 0.0;
                if (!implicit_match_ok(s, p_W, cfg, plane_dist, center_dist)) continue;
                MatchScore score{sid, plane_dist, center_dist, state_rank(s.state)};
                if (is_pending) {
                    if (!have_pending || better_match(score, best_pending)) {
                        best_pending = score;
                        have_pending = true;
                    }
                } else if (!have_tracking || better_match(score, best_tracking)) {
                    best_tracking = score;
                    have_tracking = true;
                }
            }
        };
        // 始终遍历完整 27 格（3x3x3）邻域，避免支撑裕量落在八分格边界时漏匹配。
        for_each_neighbor_voxel(center, visit_center);
        if (have_pending) {
            out_sid = best_pending.sid;
            return true;
        }
        if (have_tracking) {
            out_sid = best_tracking.sid;
            return true;
        }
        return false;
    };

    // ---------- 2. 遍历 static 再 candidate：显式附着 -> 隐式匹配 -> 未匹配待分簇 ----------
    const auto process_points = [&](const std::vector<FrameMapCommitBatch::PointSampleI> &samples,
                                    bool from_candidate) {
        const bool allow_tracking = !from_candidate;
        // 先并行只读匹配，再按原序附着与计票，避免共享写入改变分簇和扫描头归属。
        std::vector<uint64_t> owners(samples.size(), 0);
        #pragma omp parallel for num_threads(4) if(samples.size() >= 1024)
        for (size_t i = 0; i < samples.size(); ++i) {
            const auto &sample = samples[i];
            if (!sample.point_I.allFinite()) continue;
            const Eigen::Vector3d p_W = T_W_I * sample.point_I;
            if (!p_W.allFinite()) continue;
            uint64_t chosen = 0;
            bool attached = false;
            if (sample.surface_id != 0) {
                const auto it = st.surfaces.find(sample.surface_id);
                if (it != st.surfaces.end() && explicit_attach_valid(it->second, p_W, cfg)) {
                    const bool is_tracking = it->second.state == State::Active || it->second.state == State::Verified;
                    if (allow_tracking || !is_tracking) {
                        chosen = sample.surface_id;
                        attached = true;
                    }
                }
            }
            if (!attached) {
                uint64_t matched = 0;
                if (implicit_match(p_W, allow_tracking, matched)) {
                    chosen = matched;
                    attached = true;
                }
            }
            if (attached) owners[i] = chosen;
        }
        for (size_t i = 0; i < samples.size(); ++i) {
            const auto &sample = samples[i];
            if (!sample.point_I.allFinite()) continue;
            const Eigen::Vector3d p_W = T_W_I * sample.point_I;
            if (!p_W.allFinite()) continue;
            const int64_t scan = scan_resolver.resolve_point(sample);
            const uint64_t chosen = owners[i];
            if (chosen != 0) {
                auto &tp = touched[chosen];
                tp.points_I.push_back(sample.point_I);
                tp.points_W.push_back(p_W);
                point_hit_scans[chosen].insert(scan);
                hit_surfaces.insert(chosen);
            } else {
                unmatched.push_back(ClusterInputPoint{
                    sample.point_I, p_W, from_candidate ? static_cast<int>(i) : -1, scan});
            }
        }
    };
    process_points(batch.static_lidar_points, false);
    process_points(batch.candidate_lidar_points, true);

    // ---------- 3. 未匹配点 per-voxel 分簇并创建 Candidate（按体素确定序处理） ----------
    std::unordered_map<unified_map::VoxelKey, std::vector<ClusterInputPoint>, unified_map::VoxelKeyHash> grouped;
    grouped.reserve(std::min<size_t>(unmatched.size(), 1024) + 16);
    for (const ClusterInputPoint &pt : unmatched) {
        grouped[voxel_key_of(pt.point_W, cfg.voxel_size_m)].push_back(pt);
    }
    std::vector<unified_map::VoxelKey> sorted_voxels;
    sorted_voxels.reserve(grouped.size());
    for (const auto &[voxel, _] : grouped) sorted_voxels.push_back(voxel);
    std::sort(sorted_voxels.begin(), sorted_voxels.end(), VoxelKeyLess{});
    std::unordered_map<size_t, uint64_t> candidate_index_to_surface;
    if (cfg.max_slots_per_voxel > 0) {
        for (const unified_map::VoxelKey &voxel : sorted_voxels) {
            const auto occ_pre = st.occupied_index.find(voxel);
            if (occ_pre != st.occupied_index.end() && occ_pre->second.size() >= cfg.max_slots_per_voxel) continue;
            std::vector<ClusterInputPoint> &pts = grouped.at(voxel);
            std::vector<Eigen::Vector3d> world_points;
            world_points.reserve(pts.size());
            for (const auto &pt : pts) world_points.push_back(pt.point_W);
            const auto clusters = cluster_voxel_points(world_points, cfg);
            for (const auto &cluster : clusters) {
                const auto occ_it = st.occupied_index.find(voxel);
                const size_t occupied_now = occ_it == st.occupied_index.end() ? 0 : occ_it->second.size();
                if (occupied_now >= cfg.max_slots_per_voxel) break;
                RuntimeSurface s;
                s.surface_id = st.next_surface_id++;
                s.source_group_id = s.surface_id;
                s.anchor_keyframe_id = batch.keyframe_id;
                s.version = 1;
                s.state = State::Candidate;
                s.tracking_variance_scale = cfg.active_cov_inflation;
                s.occupancy_log_odds = 0.0;
                s.static_prior = 0.5;
                auto &cluster_I = s.kf_clusters_I[batch.keyframe_id];
                auto &raw_I = s.kf_points_I[batch.keyframe_id];
                std::vector<Eigen::Vector3d> support_W;
                support_W.reserve(cluster.size());
                std::set<int64_t> cluster_scans;
                for (size_t idx : cluster) {
                    cluster_I.add_point(pts[idx].point_I, 1.0);
                    raw_I.push_back(pts[idx].point_I);
                    support_W.push_back(pts[idx].point_W);
                    cluster_scans.insert(pts[idx].scan_stamp_ns);
                    if (pts[idx].candidate_index >= 0) {
                        candidate_index_to_surface[static_cast<size_t>(pts[idx].candidate_index)] = s.surface_id;
                    }
                }
                build_initial_geometry(s, sensor_W, support_W, cfg);
                const uint64_t sid = s.surface_id;
                point_hit_scans[sid] = std::move(cluster_scans);
                hit_surfaces.insert(sid);
                auto [it, inserted] = st.surfaces.emplace(sid, std::move(s));
                (void)inserted;
                index_add_surface(st, it->second);
            }
        }
    }

    // ---------- 4. 旧面追加本帧点、重算触碰面几何（冻结面只存证据不重拟合） ----------
    // 每个触碰面只出现一次。索引更新仍由单写者按原顺序完成，重拟合仅读取共享位姿表。
    std::vector<std::pair<RuntimeSurface *, const TouchedPoints *>> updates;
    updates.reserve(touched.size());
    for (auto &[sid, tp] : touched) {
        const auto it = st.surfaces.find(sid);
        if (it == st.surfaces.end()) continue;
        auto &s = it->second;
        if (!s.is_converged) index_remove_surface(st, s);
        updates.emplace_back(&s, &tp);
    }
    #pragma omp parallel for num_threads(4) if(updates.size() >= 256)
    for (size_t i = 0; i < updates.size(); ++i) {
        auto &s = *updates[i].first;
        const auto &points = updates[i].second->points_I;
        append_keyframe_points(s, batch.keyframe_id, T_W_I, points, st);
        if (s.is_converged) {
            s.point_count += static_cast<uint32_t>(points.size());
        } else {
            rebuild_geometry_from_kf(s, st, cfg, true);
        }
    }
    for (const auto &update : updates) {
        if (!update.first->is_converged) index_add_surface(st, *update.first);
    }

    // ---------- 5. 命中更新、状态迁移与冻结判定（新面与旧面统一按解析扫描头计票） ----------
    std::vector<uint64_t> hit_ids(hit_surfaces.begin(), hit_surfaces.end());
    std::sort(hit_ids.begin(), hit_ids.end());
    const auto ensure_default_patch = [&](RuntimeSurface &s) {
        if (s.patches.empty()) create_default_patch(s, st, cfg, 0);
    };
    const auto cross_view_ok = [&](const RuntimeSurface &s) {
        if (s.hit_keyframe_ids.size() < 2) return false;
        std::vector<Eigen::Isometry3d> poses;
        poses.reserve(s.hit_keyframe_ids.size());
        for (uint64_t kf : s.hit_keyframe_ids) {
            const auto pose_it = st.keyframe_poses.find(kf);
            if (pose_it != st.keyframe_poses.end()) poses.push_back(pose_it->second);
        }
        if (poses.size() < 2) return false;
        for (size_t i = 0; i < poses.size(); ++i) {
            for (size_t j = i + 1; j < poses.size(); ++j) {
                const double dt = (poses[i].translation() - poses[j].translation()).norm();
                if (dt > 1e-3 || rotation_angle_rad(poses[i].linear(), poses[j].linear()) > 1e-3) return true;
            }
        }
        return false;
    };
    for (uint64_t sid : hit_ids) {
        const auto it = st.surfaces.find(sid);
        if (it == st.surfaces.end()) continue;
        RuntimeSurface &s = it->second;
        if (s.state == State::Archived) {
            // 归档面被新命中唤醒：保留扫描去重水位，清空确认帧与穿空视角，重置计数并从 Candidate 重新证实。
            s.state = State::Candidate;
            s.version++;
            s.is_converged = false;
            s.tracking_variance_scale = cfg.active_cov_inflation;
            s.hit_keyframe_ids.clear();
            s.free_scan_ids.clear();
            s.free_views.clear();
            s.candidate_free_seen.clear();
            s.capture_count = 0;
            s.independent_passes = 0;
            s.first_hit_ns = 0;
            s.last_hit_ns = 0;
            s.consistent_motion_frames = 0;
            update_prior(s);
        }
        const auto scans_it = point_hit_scans.find(sid);
        if (scans_it != point_hit_scans.end()) {
            for (int64_t scan : scans_it->second) record_scan_hit(s, scan, batch.keyframe_id, true);
        }
        update_prior(s);
        const bool geo_ok = geometry_qualified(s, cfg);
        if (s.state == State::Candidate) {
            if (s.capture_count >= cfg.active_min_hits && geo_ok) {
                s.state = State::Active;
                s.version++;
                s.tracking_variance_scale = cfg.active_cov_inflation;
                st.bootstrap_allowed = false;
                ensure_default_patch(s);
            }
        } else if (s.state == State::Disputed) {
            if (s.capture_count >= cfg.active_min_hits && geo_ok) {
                s.state = State::Active;
                s.version++;
                s.tracking_variance_scale = cfg.active_cov_inflation;
                s.free_scan_ids.clear();
                s.free_views.clear();
                s.candidate_free_seen.clear();
                s.independent_passes = 0;
                s.is_converged = false;
                s.consistent_motion_frames = 0;
                update_prior(s);
                ensure_default_patch(s);
            }
        } else if (s.state == State::Active) {
            if (s.capture_count >= cfg.verify_min_hits &&
                (s.last_hit_ns - s.first_hit_ns) >= cfg.verify_span_ns &&
                s.independent_passes == 0 && cross_view_ok(s) && geo_ok) {
                s.state = State::Verified;
                s.version++;
                s.tracking_variance_scale = 1.0;
                ensure_default_patch(s);
            }
        } else if (s.state == State::Verified) {
            if (!spectral_geometry_ok(s, cfg)) {
                s.state = State::Active;
                s.version++;
                s.tracking_variance_scale = cfg.active_cov_inflation;
                s.is_converged = false;
            }
        }
    }

    // ---------- 5b. 视觉运动反证：每面每批至多计一次，只衰减静态先验，不写静态纹素 ----------
    std::set<std::tuple<uint64_t, uint64_t, size_t>> motion_texels;
    std::unordered_map<uint64_t, int> motion_signs;
    for (const auto &mm : batch.motion_matches) {
        motion_texels.emplace(mm.surface_id, mm.patch_id, mm.texel_index);
        auto [it, inserted] = motion_signs.emplace(mm.surface_id, mm.residual_sign);
        if (!inserted && it->second != mm.residual_sign) it->second = 0;
    }
    // 缺帧、同帧异号或正常观测均打断连续性，反号从一帧重新起算。
    for (auto &[id, s] : st.surfaces) {
        const auto sign = motion_signs.find(id);
        if (sign == motion_signs.end() || !sign->second) {
            if (!s.consistent_motion_frames) continue;
            s.consistent_motion_frames = 0;
            s.motion_sign = 0;
            update_prior(s);
            continue;
        }
        s.consistent_motion_frames = s.motion_sign == sign->second ? s.consistent_motion_frames + 1 : 1;
        s.motion_sign = sign->second;
        update_prior(s);
        if (s.consistent_motion_frames >= 2 && (s.state == State::Active || s.state == State::Verified)) {
            // 连续两帧运动反证：撤销静态定位资格并清空命中账本，等待穿空复核与重新证实。
            s.state = State::Disputed;
            s.version++;
            s.is_converged = false;
            s.tracking_variance_scale = cfg.active_cov_inflation;
            s.hit_keyframe_ids.clear();
            s.capture_count = 0;
            s.first_hit_ns = 0;
            s.last_hit_ns = 0;
            s.free_scan_ids.clear();
            s.free_views.clear();
            s.candidate_free_seen.clear();
            s.independent_passes = 0;
            update_prior(s);
        }
    }

    // ---------- 6. 原始射线：命中仅加占据证据；自由穿空严格防遮挡并经支撑/足迹验证 ----------
    const bool free_enabled = cfg.ray_max_range_m > 0.0 && cfg.ray_angular_resolution_rad > 0.0;
    // 同 batch 内任何有效命中（点命中或 is_hit 射线）都保护该面不被本批自由射线穿空。
    std::unordered_set<uint64_t> batch_hit_surfaces = hit_surfaces;
    if (free_enabled) {
        for (const FrameMapCommitBatch::RayAssociation &ray : batch.rays) {
            if (!ray.is_hit || ray.return_index >= batch.measured_returns.size()) continue;
            const DeskewedReturn &ret = batch.measured_returns[ray.return_index];
            if (!ret.valid || !ret.hit_I.allFinite()) continue;
            if (st.surfaces.count(ray.surface_id) != 0) batch_hit_surfaces.insert(ray.surface_id);
        }
    }
    // 独立穿空视角：仅当与所有既有记录平移 >=0.10m 或方向夹角 >=5° 时记录为新视角（上限 8）。
    const auto record_free_view = [&](RuntimeSurface &s, const Eigen::Vector3d &origin_W,
                                      const Eigen::Vector3d &dir_W) {
        if (!origin_W.allFinite() || !dir_W.allFinite() || !(dir_W.norm() > 1e-9)) return;
        const Eigen::Vector3d unit_dir = dir_W.normalized();
        for (const FreeViewRecord &prev : s.free_views) {
            if ((origin_W - prev.origin_W).norm() >= kFreeViewMinShiftM) continue;
            const double cos_angle = clamp_value(unit_dir.dot(prev.dir_W), -1.0, 1.0);
            if (std::acos(cos_angle) >= kFreeViewMinAngleRad) continue;
            return; // 与既有视角过于接近，不计独立视角
        }
        if (s.free_views.size() < kMaxFreeViews) s.free_views.push_back(FreeViewRecord{origin_W, unit_dir});
    };
    for (const FrameMapCommitBatch::RayAssociation &ray : batch.rays) {
        if (ray.return_index >= batch.measured_returns.size()) continue;
        const DeskewedReturn &ret = batch.measured_returns[ray.return_index];
        if (!ret.valid || !ret.origin_I.allFinite() || !ret.hit_I.allFinite()) continue;
        const auto it = st.surfaces.find(ray.surface_id);
        if (it == st.surfaces.end()) continue;
        RuntimeSurface &s = it->second;
        const Eigen::Vector3d origin_W = T_W_I * ret.origin_I;
        const Eigen::Vector3d hit_W = T_W_I * ret.hit_I;
        const Eigen::Vector3d vec = hit_W - origin_W;
        const double r_hit = vec.norm();
        if (!std::isfinite(r_hit) || !(r_hit > 1e-6)) continue;
        const Eigen::Vector3d u_r = vec / r_hit;
        const int64_t scan = scan_resolver.resolve_return(ret);
        const Eigen::Vector3d &n = s.normal_W;
        const double plane_var = s.sigma_pi(2, 2) * s.tracking_variance_scale;
        const double denom = u_r.dot(n);
        const double abs_denom = std::abs(denom);
        if (abs_denom < 1e-9 || abs_denom < cfg.min_pass_cos) continue;
        const double r_s = n.dot(s.center_W - origin_W) / denom;
        if (!(r_s > 1e-6) || !std::isfinite(r_s)) continue;
        const double delta = ray_margin(cfg, ret, T_W_I, batch.pose_cov, n, plane_var, r_s, abs_denom);
        if (!ray.is_hit) {
            if (!free_enabled) continue;
            if (s.state != State::Active && s.state != State::Verified && s.state != State::Disputed &&
                s.state != State::Candidate) {
                continue;
            }
            if (!(r_hit > cfg.min_clear_range_m) || r_hit > cfg.ray_max_range_m) continue;
            if (!(r_s > cfg.min_clear_range_m) || r_s > cfg.ray_max_range_m) continue;
            const double angle_scale = cfg.ray_angular_resolution_rad / std::max(cfg.min_pass_cos, abs_denom);
            if (!(r_hit > r_s + delta)) continue;
            const Eigen::Vector3d x_s = origin_W + r_s * u_r;
            const Eigen::Vector2d uv = point_tangent_uv(s.tangent_frame, x_s);
            if (!support_contains_uv(s.tangent_frame, uv.x(), uv.y(), 0.0, false)) continue;
            const double fp = r_s * angle_scale + cfg.support_margin_m;
            const double px = uv.x();
            const double py = uv.y();
            const double samples[5][2] = {{px, py}, {px + fp, py}, {px - fp, py}, {px, py + fp}, {px, py - fp}};
            bool footprint_ok = true;
            for (const auto &sp : samples) {
                if (!support_contains_uv(s.tangent_frame, sp[0], sp[1], 0.0, false)) {
                    footprint_ok = false;
                    break;
                }
            }
            if (!footprint_ok) continue;
            if (batch_hit_surfaces.count(ray.surface_id) != 0) continue;
            if (s.state == State::Candidate) {
                // 候选面穿空只降占据证据，不进入争议/归档。
                if (insert_bounded_ledger(s.candidate_free_seen, scan)) {
                    s.occupancy_log_odds = clamp_value(s.occupancy_log_odds - kLogOddsFree, -3.5, 3.5);
                    update_prior(s);
                }
                continue;
            }
            if (!insert_bounded_ledger(s.free_scan_ids, scan)) continue;
            ++s.independent_passes;
            record_free_view(s, origin_W, s.center_W - origin_W);
            s.occupancy_log_odds = clamp_value(s.occupancy_log_odds - kLogOddsFree, -3.5, 3.5);
            update_prior(s);
            if ((s.state == State::Active || s.state == State::Verified) &&
                s.independent_passes >= cfg.dispute_passes) {
                s.state = State::Disputed;
                s.version++;
                s.is_converged = false;
                s.tracking_variance_scale = cfg.active_cov_inflation;
                s.hit_keyframe_ids.clear();
                s.capture_count = 0;
                s.first_hit_ns = 0;
                s.last_hit_ns = 0;
                s.consistent_motion_frames = 0;
                update_prior(s);
            }
            if (s.state == State::Disputed && s.independent_passes >= cfg.archive_passes &&
                s.free_views.size() >= cfg.archive_passes) {
                s.state = State::Archived;
                s.version++;
                s.is_converged = false;
                s.tracking_variance_scale = 1.0;
                s.hit_keyframe_ids.clear();
                s.capture_count = 0;
                s.first_hit_ns = 0;
                s.last_hit_ns = 0;
                s.consistent_motion_frames = 0;
                update_prior(s);
            }
            continue;
        }
        // is_hit=true：仅校验距离接近后加命中占据证据，与点命中共享 (surface, scan) 去重，不替代点命中。
        if (!(std::abs(r_hit - r_s) < delta)) continue;
        if (record_scan_hit(s, scan, batch.keyframe_id, false)) update_prior(s);
    }

    // 所有命中面复核冻结：仅 Verified 且累计点数达阈值、谱几何稳定时冻结。
    for (uint64_t sid : hit_ids) {
        const auto it = st.surfaces.find(sid);
        if (it == st.surfaces.end()) continue;
        RuntimeSurface &s = it->second;
        if (s.state == State::Verified) {
            if (s.point_count >= cfg.freeze_min_points && spectral_geometry_ok(s, cfg)) s.is_converged = true;
        } else {
            s.is_converged = false;
        }
    }

    // ---------- 7. 纹理：参考图像池 + 默认/已有 patch 的写时复制更新（运动反证纹素不写均值/精度） ----------
    PatchWorkSet work;
    if (batch.reference_image) add_reference_to_pool(st, batch.reference_image, cfg, work);
    for (const auto &sample : batch.observed_texels) {
        const auto src = sample.observation.source ? sample.observation.source : batch.reference_image;
        if (src) add_reference_to_pool(st, src, cfg, work);
    }
    for (const auto &sample : batch.observed_texels) {
        const auto src = sample.observation.source ? sample.observation.source : batch.reference_image;
        if (!src) continue;
        uint64_t sid = sample.surface_id;
        if (sid == 0) {
            const auto map_it = candidate_index_to_surface.find(sample.candidate_index);
            if (map_it == candidate_index_to_surface.end()) continue;
            sid = map_it->second;
        }
        const auto s_it = st.surfaces.find(sid);
        if (s_it == st.surfaces.end()) continue;
        RuntimeSurface &s = s_it->second;
        st.image_surface_refs[src.get()].insert(sid);
        size_t patch_index = std::numeric_limits<size_t>::max();
        if (sample.patch_id != 0) {
            for (size_t i = 0; i < s.patches.size(); ++i) {
                if (s.patches[i] && s.patches[i]->patch_id == sample.patch_id) {
                    patch_index = i;
                    break;
                }
            }
        } else if (!s.patches.empty()) {
            patch_index = 0;
        }
        if (patch_index == std::numeric_limits<size_t>::max()) {
            create_default_patch(s, st, cfg, sample.patch_id);
            patch_index = s.patches.size() - 1;
        }
        SurfaceTexelPatch *patch = mutable_patch(s, patch_index, work);
        if (!patch || patch->grid_u <= 0 || patch->grid_v <= 0) continue;
        const TexelObservation &obs = sample.observation;
        const double u = obs.local_uv_m.x();
        const double v = obs.local_uv_m.y();
        if (!std::isfinite(u) || !std::isfinite(v)) continue;
        const double res_u = patch->resolution_uv_m.x();
        const double res_v = patch->resolution_uv_m.y();
        if (!(res_u > 1e-9) || !(res_v > 1e-9)) continue;
        const double origin_u = patch->local_uv_center_m.x() - 0.5 * patch->grid_u * res_u;
        const double origin_v = patch->local_uv_center_m.y() - 0.5 * patch->grid_v * res_v;
        const int iu = std::clamp(static_cast<int>(std::floor((u - origin_u) / res_u)), 0, patch->grid_u - 1);
        const int iv = std::clamp(static_cast<int>(std::floor((v - origin_v) / res_v)), 0, patch->grid_v - 1);
        const size_t idx = static_cast<size_t>(iv) * static_cast<size_t>(patch->grid_u) + static_cast<size_t>(iu);
        if (idx >= patch->texels.size()) continue;
        if (motion_texels.count(std::make_tuple(sid, patch->patch_id, idx)) != 0) continue;
        patch->last_observed_keyframe_id = batch.keyframe_id;
        insert_texel_view(patch->texels[idx], obs, reference_image_key(src));
    }

    // ---------- 8. 裁剪、来源分组、最近跟踪指纹与提交身份推进 ----------
    prune_surfaces_if_needed(st, cfg, sensor_W, batch.stamp_ns);
    prune_keyframe_poses(st);
    recompute_source_groups(st);
    if (batch.mode == CommitMode::Tracking) {
        st.last_tracking_id = batch.keyframe_id;
        st.last_tracking_stamp_ns = batch.stamp_ns;
        st.last_tracking_T_W_I = T_W_I;
    }
    st.last_committed_keyframe_id = batch.keyframe_id;
    st.last_committed_stamp_ns = batch.stamp_ns;
}

} // namespace detail

bool UnifiedFrontendMap::commit_frame_observations(const FrameMapCommitBatch &batch) {
    using namespace detail;
    std::lock_guard<std::mutex> lock(runtime_->mutex);
    RuntimeState &st = *runtime_;

    // ---------- 1. 基版与帧身份校验：任何失败均不得变更状态 ----------
    if (batch.mode != CommitMode::Bootstrap && batch.mode != CommitMode::Tracking) return false;
    if (!batch.pose_valid || !batch.extrinsic_valid) return false;
    if (!finite_isometry(batch.T_W_I)) return false;
    if (batch.keyframe_id == 0) return false;
    const unified_map::SnapshotMetadata meta = reversible_core_->current_metadata();
    if (batch.base.reset_generation != meta.reset_generation) return false;
    if (batch.base.calibration_revision != meta.calibration_revision) return false;
    if (batch.base.snapshot_id != meta.snapshot_id ||
        batch.base.pose_revision != meta.pose_revision ||
        batch.base.observation_watermark != meta.observation_watermark ||
        batch.base.geometry_dependencies_hash != meta.geometry_dependencies_hash) return false;
    if (batch.keyframe_id <= st.last_committed_keyframe_id) return false;
    if (batch.stamp_ns < st.last_committed_stamp_ns) return false;
    if (batch.mode == CommitMode::Bootstrap && !st.bootstrap_allowed) return false;
    if (batch.mode == CommitMode::Tracking) {
        bool has_tracking = false;
        for (const auto &[sid, s] : st.surfaces) {
            (void)sid;
            if (s.state == unified_map::LifecycleState::Active ||
                s.state == unified_map::LifecycleState::Verified) {
                has_tracking = true;
                break;
            }
        }
        if (!has_tracking) return false;
    }

    // ---------- 2. 提交主体（与后端修订 shadow 重放共用同一实现） ----------
    apply_commit_batch_to_state(st, config_, batch, batch.T_W_I);

    // ---------- 3. 核心元数据镜像：逐关键帧同步身份/位姿/标定版并推进水位 ----------
    unified_map::KeyframeObservationBatch core_batch;
    core_batch.keyframe_id = batch.keyframe_id;
    core_batch.stamp_ns = batch.stamp_ns;
    core_batch.T_W_I = batch.T_W_I;
    core_batch.pose_valid = true;
    core_batch.extrinsic_valid = true;
    core_batch.calibration_revision = meta.calibration_revision;
    reversible_core_->ingest_keyframe(core_batch, unified_map::GeometryDigest::surfaces(st.surfaces));
    const unified_map::SnapshotMetadata meta_after = reversible_core_->current_metadata();

    // ---------- 4. 记录可重放帧证据；超出窗口时把最旧记录折叠进滚动 checkpoint ----------
    CommittedFrameRecord record;
    record.keyframe_id = batch.keyframe_id;
    record.T_W_I = batch.T_W_I;
    record.batch = batch;
    st.replay_ledger.push_back(std::move(record));
    while (st.replay_ledger.size() > kMaxReplayFrames) {
        CommittedFrameRecord popped = std::move(st.replay_ledger.front());
        st.replay_ledger.pop_front();
        st.earliest_replayable_kf_id = popped.keyframe_id + 1;
        st.checkpoint.earliest_replayable_kf_id = st.earliest_replayable_kf_id;
        apply_commit_batch_to_state(st.checkpoint, config_, popped.batch, popped.batch.T_W_I);
    }
    st.snapshot_history.push_back(meta_after);
    while (st.snapshot_history.size() > kMaxSnapshotHistory) st.snapshot_history.pop_front();

    // ---------- 5. 发布与核心 meta 完全一致的新视图（旧视图对象保持不可变） ----------
    rebuild_published_view(st, config_, meta_after);
    return true;
}

} // namespace embodied_navigation::live_frontend
