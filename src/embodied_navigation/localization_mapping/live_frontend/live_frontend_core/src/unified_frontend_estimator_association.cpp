// 估计器物理来源单源剔除与终态射线关联实现：由 lidar.cpp 拆出以控制单文件体量。
#include "unified_frontend_estimator_internal.hpp"
#include "unified_frontend_map_internal.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace embodied_navigation::live_frontend::estimator_internal {

std::vector<unsigned char> single_source_rejection_mask(
    const LvftPlaneCache *cache, const FrozenFrontendMapView &map_view,
    const std::vector<VerifiedSurfaceLidarGroup> &groups,
    const UnifiedFrontendEstimatorConfig &config) {
    const size_t n = groups.size();
    std::vector<unsigned char> rejected(n, 0);
    if (n == 0 || !config.dynamic_split_enabled) {
        return rejected; // 动态拆分关闭：不做单源关键组剔除
    }
    std::vector<SurfacePlane> planes(n);
    std::vector<unsigned char> resolved(n, 0);
    std::unordered_map<uint64_t, std::vector<size_t>> members;
    members.reserve(n * 2);
    for (size_t gi = 0; gi < n; ++gi) {
        if (!resolve_group_plane(cache, map_view, groups[gi], planes[gi])) {
            continue;
        }
        resolved[gi] = 1;
        const uint64_t gid = planes[gi].source_group_id != 0 ? planes[gi].source_group_id : planes[gi].surface_id;
        members[gid].push_back(gi);
    }
    const uint32_t verify_min_hits = map_view.config.verify_min_hits;
    for (const auto &entry : members) {
        const std::vector<size_t> &idxs = entry.second;
        bool any_critical = false;
        bool all_corroborated = true;
        for (const size_t gi : idxs) {
            if (groups[gi].single_source_critical) {
                any_critical = true;
            }
            const SurfacePlane &pl = planes[gi];
            // 独立静态佐证：整组全部成员均为地图面（非 LVFT），且 Verified、static_prior>=0.70、
            // capture_count>=verify_min_hits。运动反证会令 static_prior*=0.7 立刻跌破 0.70。
            if (pl.is_lvft || pl.state != unified_map::LifecycleState::Verified ||
                !(pl.static_prior >= 0.70) || pl.capture_count < verify_min_hits) {
                all_corroborated = false;
            }
        }
        const bool reject_group = any_critical && !all_corroborated;
        for (const size_t gi : idxs) {
            rejected[gi] = reject_group ? 1 : 0;
        }
    }
    return rejected;
}

namespace {
// 支撑域逐格判定：row=floor((v-uv_min.y)/cell)，col=floor((u-uv_min.x)/cell)，与 map 约定一致。
bool support_mask_hit(const SurfaceTangentFrame &tf, double u, double v) {
    if (!(tf.support_cell_m > 0.0) || tf.support_cols == 0 || tf.support_mask.empty()) {
        return false;
    }
    if (!std::isfinite(u) || !std::isfinite(v)) {
        return false;
    }
    if (u < tf.uv_min_m.x() || u > tf.uv_max_m.x() || v < tf.uv_min_m.y() || v > tf.uv_max_m.y()) {
        return false;
    }
    const int col = static_cast<int>(std::floor((u - tf.uv_min_m.x()) / tf.support_cell_m));
    const int row = static_cast<int>(std::floor((v - tf.uv_min_m.y()) / tf.support_cell_m));
    const size_t cols = tf.support_cols;
    const size_t rows = tf.support_mask.size() / cols;
    if (col < 0 || row < 0 || static_cast<size_t>(col) >= cols || static_cast<size_t>(row) >= rows) {
        return false;
    }
    return tf.support_mask[static_cast<size_t>(row) * cols + static_cast<size_t>(col)] != 0;
}

// 射线支撑与足迹圆盘核验：中心 + 四正方向全在 mask 内。
bool ray_footprint_in_support(const SurfaceTangentFrame &tf, const Eigen::Vector3d &x_W,
                              double footprint_m) {
    if (!tf.has_valid_basis || !tf.anchor_W.allFinite() || !tf.e1_W.allFinite() ||
        !tf.e2_W.allFinite()) {
        return false;
    }
    const Eigen::Vector3d rel = x_W - tf.anchor_W;
    const double u = tf.e1_W.dot(rel);
    const double v = tf.e2_W.dot(rel);
    const double fp = std::max(0.0, footprint_m);
    return support_mask_hit(tf, u, v) && support_mask_hit(tf, u + fp, v) &&
           support_mask_hit(tf, u - fp, v) && support_mask_hit(tf, u, v + fp) &&
           support_mask_hit(tf, u, v - fp);
}
} // namespace

std::vector<FrameMapCommitBatch::RayAssociation> build_rays(
    const FrozenFrontendMapView &map_view, const std::vector<DeskewedReturn> &returns,
    const Eigen::Isometry3d &T_W_I, const Mat6 &pose_cov) {
    std::vector<FrameMapCommitBatch::RayAssociation> out;
    const UnifiedFrontendMapConfig &cfg = map_view.config;
    if (!(cfg.ray_max_range_m > 0.0) || !(cfg.ray_angular_resolution_rad > 0.0)) {
        return out;
    }
    const auto &tracking = map_view.tracking_surfaces;
    const auto &pending = map_view.pending_surfaces;
    bool have_pending_disputed = false;
    for (const SurfacePrimitiveView &s : pending) {
        if (s.state == unified_map::LifecycleState::Disputed) {
            have_pending_disputed = true;
            break;
        }
    }
    if (tracking.empty() && !have_pending_disputed) {
        return out;
    }
    std::vector<size_t> valid_returns;
    valid_returns.reserve(returns.size());
    for (size_t i = 0; i < returns.size(); ++i) {
        const DeskewedReturn &ret = returns[i];
        if (!ret.valid || !ret.origin_I.allFinite() || !ret.hit_I.allFinite()) {
            continue;
        }
        valid_returns.push_back(i);
    }
    if (valid_returns.empty()) {
        return out;
    }
    const size_t stride = std::max<size_t>(1, (valid_returns.size() + 511) / 512);
    const Eigen::Matrix3d R = T_W_I.linear();
    const Eigen::Vector3d t = T_W_I.translation();
    const Eigen::Matrix3d pose_cov_tt = pose_cov.bottomRightCorner<3, 3>();
    const double voxel_size = std::max(1e-3, cfg.voxel_size_m);
    const double inv_voxel = 1.0 / voxel_size;
    // 大集合才启用体素索引步进；小集合（含测试手构视图未填索引）全遍历 tracking 与 Disputed 面。
    const bool use_tracking_lookup = tracking.size() > 64 && !map_view.voxel_to_indices.empty();
    const bool use_pending_lookup =
        have_pending_disputed && pending.size() > 64 && !map_view.pending_voxel_to_indices.empty();
    const bool use_voxel_walk = use_tracking_lookup || use_pending_lookup;
    std::vector<uint32_t> visited_tracking(use_tracking_lookup ? tracking.size() : 0, 0);
    std::vector<uint32_t> visited_pending(use_pending_lookup ? pending.size() : 0, 0);
    uint32_t current_stamp = 0;

    for (size_t k = 0; k < valid_returns.size(); k += stride) {
        const size_t ret_idx = valid_returns[k];
        const DeskewedReturn &ret = returns[ret_idx];
        const Eigen::Vector3d o_W = R * ret.origin_I + t;
        const Eigen::Vector3d h_W = R * ret.hit_I + t;
        const Eigen::Vector3d delta = h_W - o_W;
        const double r_hit = delta.norm();
        if (!(r_hit > cfg.min_clear_range_m) || !(r_hit <= cfg.ray_max_range_m)) {
            continue;
        }
        const Eigen::Vector3d u_r = delta / r_hit;
        double best_r_s = std::numeric_limits<double>::infinity();
        uint64_t best_surface_id = 0;
        bool have_best = false;
        double delta_m = 0.0;

        // 统一候选判交：tracking 面与 pending 中 Disputed 面共用同一几何/足迹/不确定度判据，
        // 始终保留沿射线最近表面（用于全局近景遮挡与 Disputed 复核）。
        const auto test_surface = [&](const SurfacePrimitiveView &surface) {
            Eigen::Vector3d n = surface.normal_W;
            if (!n.allFinite() || n.norm() < 1e-9) {
                return;
            }
            n.normalize();
            const double denom = u_r.dot(n);
            if (std::abs(denom) < 1e-9 || std::abs(denom) < cfg.min_pass_cos) {
                return;
            }
            const double r_s = n.dot(surface.center_W - o_W) / denom;
            if (!(r_s > cfg.min_clear_range_m) || !(r_s <= cfg.ray_max_range_m)) {
                return;
            }
            if (!(r_s < best_r_s)) {
                return;
            }
            const Eigen::Vector3d x_s = o_W + r_s * u_r;
            const double fp = r_s * cfg.ray_angular_resolution_rad /
                                  std::max(cfg.min_pass_cos, std::abs(denom)) +
                              cfg.support_margin_m;
            if (!ray_footprint_in_support(surface.tangent_frame, x_s, fp)) {
                return;
            }
            best_r_s = r_s;
            best_surface_id = surface.surface_id;
            have_best = true;
            delta_m = detail::ray_margin(cfg, ret, T_W_I, pose_cov, n,
                surface.sigma_pi(2, 2) * surface.tracking_variance_scale, r_s, std::abs(denom));
        };

        if (!use_voxel_walk) {
            for (const SurfacePrimitiveView &s : tracking) {
                test_surface(s);
            }
            for (const SurfacePrimitiveView &s : pending) {
                if (s.state == unified_map::LifecycleState::Disputed) {
                    test_surface(s);
                }
            }
        } else {
            if (++current_stamp == 0) {
                std::fill(visited_tracking.begin(), visited_tracking.end(), 0);
                std::fill(visited_pending.begin(), visited_pending.end(), 0);
                current_stamp = 1;
            }
            if (!use_tracking_lookup) {
                for (const SurfacePrimitiveView &s : tracking) {
                    test_surface(s);
                }
            }
            if (!use_pending_lookup) {
                for (const SurfacePrimitiveView &s : pending) {
                    if (s.state == unified_map::LifecycleState::Disputed) {
                        test_surface(s);
                    }
                }
            }
            // 沿射线按单倍体素步进并附带 6 面邻域查询，兼顾斜穿薄面与亚毫秒开销。
            static constexpr int kFaceOffsets[7][3] = {
                {0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
            const double pose_cov_bound = 3.0 * std::sqrt(std::max(0.0, pose_cov_tt.trace()));
            const double r_limit = std::min(
                cfg.ray_max_range_m, r_hit + cfg.occlusion_margin_m + pose_cov_bound + 0.3 + voxel_size);
            for (double r = std::max(0.0, cfg.min_clear_range_m - 0.5 * voxel_size); r <= r_limit;
                 r += voxel_size) {
                if (have_best && r > best_r_s + voxel_size) {
                    break;
                }
                const Eigen::Vector3d p = o_W + r * u_r;
                const int64_t bx = static_cast<int64_t>(std::floor(p.x() * inv_voxel));
                const int64_t by = static_cast<int64_t>(std::floor(p.y() * inv_voxel));
                const int64_t bz = static_cast<int64_t>(std::floor(p.z() * inv_voxel));
                for (const auto &off : kFaceOffsets) {
                    const unified_map::VoxelKey key{bx + off[0], by + off[1], bz + off[2]};
                    if (use_tracking_lookup) {
                        const auto it = map_view.voxel_to_indices.find(key);
                        if (it != map_view.voxel_to_indices.end()) {
                            for (const size_t si : it->second) {
                                if (si >= tracking.size() || visited_tracking[si] == current_stamp) continue;
                                visited_tracking[si] = current_stamp;
                                test_surface(tracking[si]);
                            }
                        }
                    }
                    if (use_pending_lookup) {
                        const auto it = map_view.pending_voxel_to_indices.find(key);
                        if (it != map_view.pending_voxel_to_indices.end()) {
                            for (const size_t pi : it->second) {
                                if (pi >= pending.size() || visited_pending[pi] == current_stamp) continue;
                                visited_pending[pi] = current_stamp;
                                if (pending[pi].state != unified_map::LifecycleState::Disputed) continue;
                                test_surface(pending[pi]);
                            }
                        }
                    }
                }
            }
        }
        if (!have_best) {
            continue;
        }
        // 穿空裕量纳入角分辨率足迹与 3σ 视线不确定度；近景遮挡不输出，只有 r_hit>r_s+delta_m 才记穿空。
        const bool hit = std::abs(r_hit - best_r_s) < delta_m;
        if (hit || r_hit > best_r_s + delta_m) {
            out.push_back({ret_idx, best_surface_id, hit});
        }
    }
    return out;
}

// ---------- 逐点扫描头归属解析（P1-2） ----------
PointScanStampResolver::PointScanStampResolver(const LidarFrameInput &frame)
    : fallback_stamp_ns_(frame.stamp_ns) {
    // 仅统计有效回波的 distinct 非零扫描头；点与回波同在 IMU 系，可直接按 hit_I 最近邻匹配。
    bool have_single = false;
    bool multiple = false;
    int64_t single_stamp = 0;
    std::vector<const DeskewedReturn *> valid;
    valid.reserve(frame.measured_returns.size());
    for (const DeskewedReturn &ret : frame.measured_returns) {
        if (!ret.valid || !ret.hit_I.allFinite()) {
            continue;
        }
        valid.push_back(&ret);
        if (ret.scan_stamp_ns == 0) {
            continue;
        }
        const int64_t stamp = static_cast<int64_t>(ret.scan_stamp_ns);
        if (!have_single) {
            have_single = true;
            single_stamp = stamp;
        } else if (stamp != single_stamp) {
            multiple = true;
        }
    }
    if (have_single && !multiple) {
        // 仅有 1 个 distinct 非零扫描头：O(1) 广播给本轮所有点。
        mode_ = Mode::kSingle;
        single_stamp_ns_ = single_stamp;
        return;
    }
    if (!multiple) {
        // 无有效非零扫描头：全部回退 frame.stamp_ns。
        mode_ = Mode::kFallback;
        return;
    }
    // 多个扫描头：0.25m 体素哈希 + 27 邻域最近 ret.hit_I（0.5m 内）匹配。
    mode_ = Mode::kSpatial;
    constexpr double kCellM = 0.25;
    const double inv_cell = 1.0 / kCellM;
    returns_.reserve(valid.size());
    for (const DeskewedReturn *ret : valid) {
        IndexedReturn item;
        item.hit_I = ret->hit_I;
        item.scan_stamp_ns = static_cast<int64_t>(ret->scan_stamp_ns);
        const size_t idx = returns_.size();
        returns_.push_back(item);
        const CellKey key{static_cast<int64_t>(std::floor(ret->hit_I.x() * inv_cell)),
                          static_cast<int64_t>(std::floor(ret->hit_I.y() * inv_cell)),
                          static_cast<int64_t>(std::floor(ret->hit_I.z() * inv_cell))};
        cells_[key].push_back(idx);
    }
}

int64_t PointScanStampResolver::resolve(const Eigen::Vector3d &point_I) const {
    if (mode_ == Mode::kSingle) {
        return single_stamp_ns_;
    }
    if (mode_ != Mode::kSpatial || !point_I.allFinite()) {
        return fallback_stamp_ns_;
    }
    constexpr double kCellM = 0.25;
    const double inv_cell = 1.0 / kCellM;
    const CellKey center{static_cast<int64_t>(std::floor(point_I.x() * inv_cell)),
                         static_cast<int64_t>(std::floor(point_I.y() * inv_cell)),
                         static_cast<int64_t>(std::floor(point_I.z() * inv_cell))};
    double best_d2 = 0.25; // 0.5m 以内最近邻
    int64_t best_stamp = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                const auto it = cells_.find(CellKey{center.x + dx, center.y + dy, center.z + dz});
                if (it == cells_.end()) {
                    continue;
                }
                for (const size_t idx : it->second) {
                    const IndexedReturn &ret = returns_[idx];
                    const double d2 = (ret.hit_I - point_I).squaredNorm();
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_stamp = ret.scan_stamp_ns;
                    }
                }
            }
        }
    }
    return best_stamp != 0 ? best_stamp : fallback_stamp_ns_;
}

} // namespace embodied_navigation::live_frontend::estimator_internal
