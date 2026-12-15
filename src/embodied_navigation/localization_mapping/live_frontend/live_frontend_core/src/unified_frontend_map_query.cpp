// UnifiedFrontendMap 只读查询实现：有限支撑域匹配与 Z-buffer 遮挡纹素筛选。
#include "unified_frontend_map_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace embodied_navigation::live_frontend {
namespace detail {

Eigen::Vector2d point_tangent_uv(const SurfaceTangentFrame &frame, const Eigen::Vector3d &p_W) noexcept {
    const Eigen::Vector3d rel = p_W - frame.anchor_W;
    return Eigen::Vector2d(frame.e1_W.dot(rel), frame.e2_W.dot(rel));
}

bool mask_cell_direct(const SurfaceTangentFrame &frame, double u, double v) noexcept {
    if (frame.support_cell_m <= 1e-9 || frame.support_cols == 0 || frame.support_mask.empty()) {
        return false;
    }
    const size_t rows = frame.support_mask.size() / frame.support_cols;
    if (rows == 0) return false;
    // 加微小 epsilon 修正恰好落在格边界上的浮点向下舍入，避免把支持点分到相邻格。
    const double fx = (u - frame.uv_min_m.x()) / frame.support_cell_m + 1e-9;
    const double fy = (v - frame.uv_min_m.y()) / frame.support_cell_m + 1e-9;
    if (!std::isfinite(fx) || !std::isfinite(fy) || fx < 0.0 || fy < 0.0) return false;
    const int64_t col = static_cast<int64_t>(std::floor(fx));
    const int64_t row = static_cast<int64_t>(std::floor(fy));
    if (col < 0 || row < 0 || col >= static_cast<int64_t>(frame.support_cols) ||
        row >= static_cast<int64_t>(rows)) {
        return false;
    }
    return frame.support_mask[static_cast<size_t>(row) * frame.support_cols +
                              static_cast<size_t>(col)] != 0;
}

bool mask_cell_with_neighbors(const SurfaceTangentFrame &frame, double u, double v) noexcept {
    if (frame.support_cell_m <= 1e-9 || frame.support_cols == 0 || frame.support_mask.empty()) {
        return false;
    }
    const size_t rows = frame.support_mask.size() / frame.support_cols;
    if (rows == 0) return false;
    const double fx = (u - frame.uv_min_m.x()) / frame.support_cell_m + 1e-9;
    const double fy = (v - frame.uv_min_m.y()) / frame.support_cell_m + 1e-9;
    if (!std::isfinite(fx) || !std::isfinite(fy)) return false;
    const int64_t col = static_cast<int64_t>(std::floor(fx));
    const int64_t row = static_cast<int64_t>(std::floor(fy));
    for (int64_t dr = -1; dr <= 1; ++dr) {
        for (int64_t dc = -1; dc <= 1; ++dc) {
            const int64_t r = row + dr;
            const int64_t c = col + dc;
            if (r < 0 || c < 0 || r >= static_cast<int64_t>(rows) ||
                c >= static_cast<int64_t>(frame.support_cols)) {
                continue;
            }
            if (frame.support_mask[static_cast<size_t>(r) * frame.support_cols +
                                   static_cast<size_t>(c)] != 0) {
                return true;
            }
        }
    }
    return false;
}

bool support_contains_uv(const SurfaceTangentFrame &frame, double u, double v, double margin_m,
                         bool allow_neighbor) noexcept {
    if (!frame.has_valid_basis) return false;
    if (u < frame.uv_min_m.x() - margin_m || u > frame.uv_max_m.x() + margin_m ||
        v < frame.uv_min_m.y() - margin_m || v > frame.uv_max_m.y() + margin_m) {
        return false;
    }
    return allow_neighbor ? mask_cell_with_neighbors(frame, u, v) : mask_cell_direct(frame, u, v);
}

bool point_in_support(const RuntimeSurface &s, const Eigen::Vector3d &p_W, double margin_m,
                      bool require_mask, bool allow_neighbor) noexcept {
    const SurfaceTangentFrame &frame = s.tangent_frame;
    if (!frame.has_valid_basis) return false;
    const Eigen::Vector2d uv = point_tangent_uv(frame, p_W);
    if (!std::isfinite(uv.x()) || !std::isfinite(uv.y())) return false;
    if (uv.x() < frame.uv_min_m.x() - margin_m || uv.x() > frame.uv_max_m.x() + margin_m ||
        uv.y() < frame.uv_min_m.y() - margin_m || uv.y() > frame.uv_max_m.y() + margin_m) {
        return false;
    }
    if (!require_mask) return true;
    return allow_neighbor ? mask_cell_with_neighbors(frame, uv.x(), uv.y())
                          : mask_cell_direct(frame, uv.x(), uv.y());
}

bool explicit_attach_valid(const RuntimeSurface &s, const Eigen::Vector3d &p_W,
                           const UnifiedFrontendMapConfig &cfg) noexcept {
    if (!p_W.allFinite() || s.normal_W.norm() < 1e-9) return false;
    const double max_plane_dist = std::max(0.20, 3.0 * cfg.max_plane_thickness_m);
    if (std::abs(s.normal_W.dot(p_W - s.center_W)) > max_plane_dist) return false;
    return point_in_support(s, p_W, cfg.support_margin_m, true, true);
}

bool implicit_match_ok(const RuntimeSurface &s, const Eigen::Vector3d &p_W,
                       const UnifiedFrontendMapConfig &cfg, double &plane_dist,
                       double &center_dist) noexcept {
    const SurfaceTangentFrame &frame = s.tangent_frame;
    if (!frame.has_valid_basis || !p_W.allFinite()) return false;
    plane_dist = std::abs(s.normal_W.dot(p_W - s.center_W));
    if (!std::isfinite(plane_dist)) return false;
    if (plane_dist > std::max(0.12, 2.0 * cfg.max_plane_thickness_m)) return false;
    const Eigen::Vector2d uv = point_tangent_uv(frame, p_W);
    if (!std::isfinite(uv.x()) || !std::isfinite(uv.y())) return false;
    constexpr double kUvSlackM = 0.10;
    if (uv.x() < frame.uv_min_m.x() - kUvSlackM || uv.x() > frame.uv_max_m.x() + kUvSlackM ||
        uv.y() < frame.uv_min_m.y() - kUvSlackM || uv.y() > frame.uv_max_m.y() + kUvSlackM) {
        return false;
    }
    center_dist = (p_W - s.center_W).norm();
    return std::isfinite(center_dist);
}

void choose_tangent_basis(const Eigen::Vector3d &n, Eigen::Vector3d &e1, Eigen::Vector3d &e2) {
    const Eigen::Vector3d z = Eigen::Vector3d::UnitZ();
    if (std::abs(n.dot(z)) < 0.9) {
        e1 = z - z.dot(n) * n;
    } else {
        int axis = 0;
        double min_abs = std::abs(n.x());
        if (std::abs(n.y()) < min_abs) {
            min_abs = std::abs(n.y());
            axis = 1;
        }
        if (std::abs(n.z()) < min_abs) {
            axis = 2;
        }
        Eigen::Vector3d a = Eigen::Vector3d::Zero();
        a(axis) = 1.0;
        e1 = a - a.dot(n) * n;
    }
    const double norm = e1.norm();
    if (!(norm > 1e-9)) {
        e1 = n.unitOrthogonal();
    } else {
        e1 /= norm;
    }
    e2 = n.cross(e1).normalized();
}

void rebuild_tangent_mask(RuntimeSurface &s, const std::vector<Eigen::Vector3d> &support_points_W) {
    SurfaceTangentFrame &tf = s.tangent_frame;
    if (!tf.has_valid_basis) return;
    std::vector<Eigen::Vector2d> uvs;
    uvs.reserve(support_points_W.size());
    for (const Eigen::Vector3d &p : support_points_W) {
        if (!p.allFinite()) continue;
        uvs.push_back(point_tangent_uv(tf, p));
    }
    if (uvs.empty()) {
        tf.uv_min_m.setZero();
        tf.uv_max_m.setZero();
        tf.support_cell_m = kDefaultSupportCellM;
        tf.support_cols = 1;
        tf.support_mask.assign(1, 1);
        tf.span_radius_m = 0.0;
        return;
    }
    Eigen::Vector2d lo = uvs.front();
    Eigen::Vector2d hi = uvs.front();
    for (const Eigen::Vector2d &uv : uvs) {
        lo = lo.cwiseMin(uv);
        hi = hi.cwiseMax(uv);
    }
    if (!lo.allFinite() || !hi.allFinite()) {
        lo.setZero();
        hi.setZero();
    }
    const double span = std::max(hi.x() - lo.x(), hi.y() - lo.y());
    double cell = kDefaultSupportCellM;
    if (span > kFixedCellMaxSpanM) cell = span / 16.0;
    cell = std::max(cell, 1e-3);
    // 用 floor(span/cell + eps)+1 代替 ceil(span/cell)+1，防止 8.000000000000002 多出一整行/列。
    const int cols = std::max(1, static_cast<int>(std::floor((hi.x() - lo.x()) / cell + 1e-9)) + 1);
    const int rows = std::max(1, static_cast<int>(std::floor((hi.y() - lo.y()) / cell + 1e-9)) + 1);
    std::vector<uint8_t> mask(static_cast<size_t>(cols) * static_cast<size_t>(rows), 0);
    for (const Eigen::Vector2d &uv : uvs) {
        const int c = std::clamp(static_cast<int>(std::floor((uv.x() - lo.x()) / cell + 1e-9)), 0, cols - 1);
        const int r = std::clamp(static_cast<int>(std::floor((uv.y() - lo.y()) / cell + 1e-9)), 0, rows - 1);
        mask[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)] = 1;
    }
    // 3x3 膨胀 1：补偿稀疏采样间隙，使足迹与邻格查询不因单点空洞误拒。
    std::vector<uint8_t> dilated(mask.size(), 0);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (mask[static_cast<size_t>(r) * cols + c] == 0) continue;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    const int rr = r + dr;
                    const int cc = c + dc;
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        dilated[static_cast<size_t>(rr) * cols + cc] = 1;
                    }
                }
            }
        }
    }
    tf.uv_min_m = lo;
    tf.uv_max_m = hi;
    tf.support_cell_m = cell;
    tf.support_cols = static_cast<size_t>(cols);
    tf.support_mask = std::move(dilated);
    const Eigen::Vector2d center_uv = point_tangent_uv(tf, s.center_W);
    double radius = 0.0;
    for (const Eigen::Vector2d &uv : uvs) {
        radius = std::max(radius, (uv - center_uv).norm());
    }
    tf.span_radius_m = std::isfinite(radius) ? radius : 0.0;
}

void sync_static_prior(RuntimeSurface &s) {
    // logistic 先验对占据对数几率单调且命中时 >=0.5；负证据面落入低先验但保持单调。
    const double lo = clamp_value(s.occupancy_log_odds, -3.5, 3.5);
    const double logistic = 1.0 / (1.0 + std::exp(-lo));
    s.static_prior = std::isfinite(logistic) ? logistic : 0.5;
}

void build_tangent_frame_first(RuntimeSurface &s, const std::vector<Eigen::Vector3d> &support_points_W,
                               const UnifiedFrontendMapConfig &cfg) {
    (void)cfg;
    Eigen::Vector3d n = s.normal_W;
    if (!n.allFinite() || n.norm() < 1e-9) n = Eigen::Vector3d::UnitZ();
    n.normalize();
    Eigen::Vector3d e1;
    Eigen::Vector3d e2;
    choose_tangent_basis(n, e1, e2);
    SurfaceTangentFrame tf;
    tf.has_valid_basis = true;
    tf.anchor_W = s.center_W;
    tf.e1_W = e1;
    tf.e2_W = e2;
    tf.normal_W = n;
    s.tangent_frame = tf;
    rebuild_tangent_mask(s, support_points_W);
}

void update_tangent_frame_parallel_transport(RuntimeSurface &s, const Eigen::Vector3d &old_normal,
                                             const std::vector<Eigen::Vector3d> &support_points_W,
                                             const UnifiedFrontendMapConfig &cfg) {
    if (!s.tangent_frame.has_valid_basis || !old_normal.allFinite() || old_normal.norm() < 1e-6) {
        build_tangent_frame_first(s, support_points_W, cfg);
        return;
    }
    const Eigen::Vector3d n_old = old_normal.normalized();
    Eigen::Vector3d n_new = s.normal_W;
    if (!n_new.allFinite() || n_new.norm() < 1e-9) n_new = n_old;
    n_new.normalize();
    if (n_new.dot(n_old) < 0.0) n_new = -n_new;
    s.normal_W = n_new;
    const double cos_angle = clamp_value(n_old.dot(n_new), -1.0, 1.0);
    const double angle = std::acos(cos_angle);
    if (angle > kPi / 4.0) {
        build_tangent_frame_first(s, support_points_W, cfg);
        return;
    }
    SurfaceTangentFrame &tf = s.tangent_frame;
    Eigen::Vector3d e1 = tf.e1_W;
    Eigen::Vector3d e2 = tf.e2_W;
    const Eigen::Vector3d axis_raw = n_old.cross(n_new);
    const double sin_angle = axis_raw.norm();
    if (angle > 1e-12 && sin_angle > 1e-12) {
        const Eigen::AngleAxisd rot(angle, axis_raw / sin_angle);
        const Eigen::Matrix3d R = rot.toRotationMatrix();
        e1 = R * e1;
        e2 = R * e2;
    }
    e1 = e1 - e1.dot(n_new) * n_new;
    if (!(e1.norm() > 1e-9)) {
        build_tangent_frame_first(s, support_points_W, cfg);
        return;
    }
    e1.normalize();
    e2 = n_new.cross(e1).normalized();
    Eigen::Vector3d anchor = tf.anchor_W;
    anchor += n_new * n_new.dot(s.center_W - anchor);
    tf.anchor_W = anchor;
    tf.e1_W = e1;
    tf.e2_W = e2;
    tf.normal_W = n_new;
    tf.has_valid_basis = true;
    rebuild_tangent_mask(s, support_points_W);
}

std::vector<std::vector<size_t>> cluster_voxel_points(const std::vector<Eigen::Vector3d> &points_W,
                                                      const UnifiedFrontendMapConfig &cfg) {
    const size_t n = points_W.size();
    std::vector<std::vector<size_t>> clusters;
    if (n == 0) return clusters;
    // 点数不足时保留为单一候选簇，等待后续关键帧累积成面。
    if (n < 3) {
        std::vector<size_t> all(n);
        for (size_t i = 0; i < n; ++i) all[i] = i;
        clusters.push_back(std::move(all));
        return clusters;
    }
    std::vector<size_t> all_idx(n);
    for (size_t i = 0; i < n; ++i) all_idx[i] = i;

    constexpr double kCos15Deg = 0.9659258262890683;
    constexpr double kCos20Deg = 0.9396926207859084;
    constexpr double kCos30Deg = 0.8660254037844387;
    constexpr size_t kClusterSampleCap = 48;

    // 局部法向：稠密体素对确定步长样本做 kNN PCA，其余点随后在平面归属阶段按法向距附着。
    const size_t k = std::min<size_t>(8, n - 1);
    std::vector<Eigen::Vector3d> normals(n, Eigen::Vector3d::UnitZ());
    std::vector<uint8_t> normal_ok(n, 0);
    std::vector<size_t> knn_targets;
    if (n <= kClusterSampleCap) {
        knn_targets = all_idx;
    } else {
        knn_targets.reserve(kClusterSampleCap);
        for (size_t s = 0; s < kClusterSampleCap; ++s) {
            knn_targets.push_back((s * n) / kClusterSampleCap);
        }
    }
    std::vector<std::pair<double, size_t>> dists;
    std::vector<size_t> idx;
    dists.reserve(n);
    idx.reserve(k + 1);
    for (const size_t i : knn_targets) {
        dists.clear();
        for (size_t j = 0; j < n; ++j) {
            if (j == i) continue;
            dists.emplace_back((points_W[j] - points_W[i]).squaredNorm(), j);
        }
        const size_t take = std::min(k, dists.size());
        if (take > 0 && take < dists.size()) {
            std::nth_element(dists.begin(), dists.begin() + static_cast<ptrdiff_t>(take), dists.end());
        }
        idx.clear();
        idx.push_back(i);
        for (size_t t = 0; t < take; ++t) idx.push_back(dists[t].second);
        const PcaPlane local = fit_plane_pca(points_W, idx);
        if (local.valid && local.eigenvalues_asc.z() > 1e-12) {
            normals[i] = local.normal;
            normal_ok[i] = 1;
        }
    }

    // 整组单平面早退：厚度合格且局部法向与整组法向一致（>=80% 可靠局部法向夹角<=30°），
    // 防止两面正交小墙在 0.5m 体素内因联合散布偏薄被斜平面吞并。
    if (n >= cfg.min_plane_points) {
        const PcaPlane whole = fit_plane_pca(points_W, all_idx);
        if (whole.valid && std::sqrt(whole.eigenvalues_asc.x()) <= cfg.max_plane_thickness_m) {
            size_t valid = 0;
            size_t aligned = 0;
            for (const size_t i : knn_targets) {
                if (!normal_ok[i]) continue;
                ++valid;
                if (std::abs(normals[i].dot(whole.normal)) >= kCos30Deg) ++aligned;
            }
            if (valid == 0 || aligned * 5 >= valid * 4) {
                clusters.push_back(std::move(all_idx));
                return clusters;
            }
        }
    }

    constexpr double kMaxNeighborDist = 0.30;
    // 法向定向分组：以“法向共识最大”的种子吸收 20° 内同向点，避免跨正交面的法向链式桥接。
    std::vector<uint8_t> used_normal(n, 0);
    std::vector<std::vector<size_t>> groups;
    int seed_guard = 0;
    while (seed_guard++ < 16) {
        size_t best_seed = n;
        size_t best_count = 0;
        for (const size_t i : knn_targets) {
            if (!normal_ok[i] || used_normal[i]) continue;
            size_t count = 0;
            for (const size_t j : knn_targets) {
                if (!normal_ok[j] || used_normal[j]) continue;
                if (std::abs(normals[i].dot(normals[j])) >= kCos20Deg) ++count;
            }
            if (count > best_count || (count == best_count && i < best_seed)) {
                best_count = count;
                best_seed = i;
            }
        }
        if (best_seed == n || best_count == 0) break;
        std::vector<size_t> normal_group;
        for (const size_t j : knn_targets) {
            if (!normal_ok[j] || used_normal[j]) continue;
            if (std::abs(normals[best_seed].dot(normals[j])) >= kCos20Deg) {
                normal_group.push_back(j);
            }
        }
        for (size_t j : normal_group) used_normal[j] = 1;
        // 同向点再按空间近邻<=0.30m 连通切分，避免平行分离面粘在一起。
        DisjointSet spatial(normal_group.size());
        for (size_t a = 0; a < normal_group.size(); ++a) {
            for (size_t b = a + 1; b < normal_group.size(); ++b) {
                if ((points_W[normal_group[a]] - points_W[normal_group[b]]).squaredNorm() <=
                    kMaxNeighborDist * kMaxNeighborDist) {
                    spatial.unite(a, b);
                }
            }
        }
        std::map<size_t, std::vector<size_t>> comps;
        for (size_t a = 0; a < normal_group.size(); ++a) {
            comps[spatial.find(a)].push_back(normal_group[a]);
        }
        for (auto &[root, comp] : comps) {
            (void)root;
            std::sort(comp.begin(), comp.end());
            groups.push_back(std::move(comp));
        }
    }
    // 法向不可靠点直接进入未分配池，后续按平面距离回挂或经 RANSAC 成面。
    for (size_t i = 0; i < n; ++i) {
        if (!normal_ok[i]) groups.push_back(std::vector<size_t>{i});
    }
    std::sort(groups.begin(), groups.end(), [](const auto &a, const auto &b) {
        if (a.size() != b.size()) return a.size() > b.size();
        return a.front() < b.front();
    });

    struct AcceptedPlane {
        Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
        Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    };
    std::vector<AcceptedPlane> accepted;
    std::vector<size_t> unassigned;
    const auto nearest_accepted = [&](size_t idx, size_t &which) -> double {
        double best = std::numeric_limits<double>::infinity();
        which = std::numeric_limits<size_t>::max();
        for (size_t a = 0; a < accepted.size(); ++a) {
            const double d = std::abs(accepted[a].normal.dot(points_W[idx] - accepted[a].centroid));
            if (d < best) {
                best = d;
                which = a;
            }
        }
        return best;
    };
    const auto accept_cluster = [&](std::vector<size_t> group, const PcaPlane &plane) {
        accepted.push_back(AcceptedPlane{plane.normal, plane.centroid});
        clusters.push_back(std::move(group));
    };
    // 按分量大小贪心接收：
    // 1) 若分量自身是合法平面且法向与所有已接收平面夹角>30°（独立新平面，如正交墙），直接接收，
    //    绝不因交界少数点落在已接收平面厚度内而被误回挂（否则第三正交面会消失）；
    // 2) 仅非法/碎片小面或与已接收平面近似共面（<=30°）的分量，才在多数点已被解释时回挂到最近平面，
    //    避免交界斜碎片另起新面。
    for (auto &group : groups) {
        const PcaPlane plane = fit_plane_pca(points_W, group);
        const bool plane_valid = group.size() >= cfg.min_plane_points && plane.valid &&
                                 std::sqrt(plane.eigenvalues_asc.x()) <= cfg.max_plane_thickness_m;
        if (!accepted.empty()) {
            bool independent_plane = plane_valid;
            if (independent_plane) {
                for (const AcceptedPlane &ap : accepted) {
                    if (std::abs(plane.normal.dot(ap.normal)) >= kCos30Deg) {
                        independent_plane = false;
                        break;
                    }
                }
            }
            if (!independent_plane) {
                size_t explained = 0;
                for (size_t idx : group) {
                    size_t which = 0;
                    if (nearest_accepted(idx, which) <= cfg.max_plane_thickness_m) ++explained;
                }
                if (explained * 2 >= group.size()) {
                    for (size_t idx : group) {
                        size_t which = 0;
                        if (nearest_accepted(idx, which) <= cfg.max_plane_thickness_m) {
                            clusters[which].push_back(idx);
                        } else {
                            unassigned.push_back(idx);
                        }
                    }
                    continue;
                }
            }
        }
        if (plane_valid) {
            accept_cluster(group, plane);
        } else {
            unassigned.insert(unassigned.end(), group.begin(), group.end());
        }
    }
    // 先尝试把未分配点回挂到已接收平面；只有确实落在所有已接收平面厚度之外的点才进入 RANSAC 新面。
    const auto fold_assigned = [&]() {
        std::vector<size_t> remain;
        for (size_t idx : unassigned) {
            size_t which = 0;
            if (!accepted.empty() && nearest_accepted(idx, which) <= cfg.max_plane_thickness_m) {
                clusters[which].push_back(idx);
            } else {
                remain.push_back(idx);
            }
        }
        unassigned = std::move(remain);
    };
    fold_assigned();
    // 贪心平面 RANSAC：种子取局部法向共识最大者，平面距<=thickness 收内点，>=3 点成簇。
    int guard = 0;
    while (unassigned.size() >= 3 && guard++ < 16) {
        size_t best_seed_pos = 0;
        size_t best_consensus = 0;
        const size_t seed_stride = std::max<size_t>(1, (unassigned.size() + kClusterSampleCap - 1) / kClusterSampleCap);
        for (size_t a = 0; a < unassigned.size(); a += seed_stride) {
            const size_t ia = unassigned[a];
            size_t consensus = 0;
            for (size_t b = 0; b < unassigned.size(); b += seed_stride) {
                if (a == b) continue;
                const size_t ib = unassigned[b];
                if ((points_W[ia] - points_W[ib]).squaredNorm() > kMaxNeighborDist * kMaxNeighborDist) continue;
                if (normal_ok[ia] && normal_ok[ib] &&
                    std::abs(normals[ia].dot(normals[ib])) < kCos30Deg) {
                    continue;
                }
                ++consensus;
            }
            if (consensus > best_consensus || (consensus == best_consensus && a < best_seed_pos)) {
                best_consensus = consensus;
                best_seed_pos = a;
            }
        }
        const size_t seed = unassigned[best_seed_pos];
        std::vector<size_t> fit_idx;
        for (size_t ib : unassigned) {
            if ((points_W[seed] - points_W[ib]).squaredNorm() > kMaxNeighborDist * kMaxNeighborDist) continue;
            if (normal_ok[seed] && normal_ok[ib] &&
                std::abs(normals[seed].dot(normals[ib])) < kCos30Deg) {
                continue;
            }
            fit_idx.push_back(ib);
        }
        if (fit_idx.size() < 3) {
            fit_idx.clear();
            for (size_t ib : unassigned) {
                if ((points_W[seed] - points_W[ib]).squaredNorm() <= kMaxNeighborDist * kMaxNeighborDist) {
                    fit_idx.push_back(ib);
                }
            }
        }
        if (fit_idx.size() < 3) fit_idx = unassigned;
        const PcaPlane plane = fit_plane_pca(points_W, fit_idx);
        Eigen::Vector3d plane_normal = normals[seed];
        Eigen::Vector3d plane_point = points_W[seed];
        if (plane.valid && plane.eigenvalues_asc.z() > 1e-12) {
            plane_normal = plane.normal;
            if (normal_ok[seed] && plane_normal.dot(normals[seed]) < 0.0) plane_normal = -plane_normal;
            plane_point = plane.centroid;
        }
        plane_normal.normalize();
        std::vector<size_t> inliers;
        for (size_t ib : unassigned) {
            if (std::abs(plane_normal.dot(points_W[ib] - plane_point)) <= cfg.max_plane_thickness_m) {
                inliers.push_back(ib);
            }
        }
        if (inliers.size() >= 3) {
            std::vector<size_t> remain;
            for (size_t ib : unassigned) {
                if (std::find(inliers.begin(), inliers.end(), ib) == inliers.end()) remain.push_back(ib);
            }
            unassigned = std::move(remain);
            PcaPlane fitted = fit_plane_pca(points_W, inliers);
            if (!fitted.valid || fitted.eigenvalues_asc.z() <= 1e-12) {
                fitted.valid = true;
                fitted.normal = plane_normal;
                fitted.centroid = plane_point;
            }
            accept_cluster(std::move(inliers), fitted);
            fold_assigned();
        } else {
            unassigned.erase(unassigned.begin() + static_cast<ptrdiff_t>(best_seed_pos));
        }
    }
    if (clusters.empty()) clusters.push_back(std::move(all_idx));
    // 平面归属精化：按最近拟合平面重新归属点，消除交界厚度重叠导致的错挂，再做共面合并。
    for (int refine = 0; refine < 3 && clusters.size() > 1; ++refine) {
        std::vector<PcaPlane> planes(clusters.size());
        for (size_t c = 0; c < clusters.size(); ++c) planes[c] = fit_plane_pca(points_W, clusters[c]);
        std::vector<size_t> owner(n, 0);
        for (size_t c = 0; c < clusters.size(); ++c) {
            for (size_t idx : clusters[c]) owner[idx] = c;
        }
        std::vector<std::vector<size_t>> next(clusters.size());
        bool changed = false;
        for (size_t idx = 0; idx < n; ++idx) {
            size_t best = owner[idx];
            double best_d = std::numeric_limits<double>::infinity();
            if (planes[owner[idx]].valid) {
                best_d = std::abs(planes[owner[idx]].normal.dot(points_W[idx] - planes[owner[idx]].centroid));
            }
            for (size_t c = 0; c < clusters.size(); ++c) {
                if (!planes[c].valid) continue;
                const double d = std::abs(planes[c].normal.dot(points_W[idx] - planes[c].centroid));
                if (d + 1e-9 < best_d) {
                    best_d = d;
                    best = c;
                }
            }
            if (best_d > cfg.max_plane_thickness_m) best = owner[idx];
            if (best != owner[idx]) changed = true;
            next[best].push_back(idx);
        }
        if (!changed) break;
        clusters.clear();
        for (auto &g : next) {
            if (!g.empty()) clusters.push_back(std::move(g));
        }
    }
    // 共面碎片合并：局部法向在体素交界处可能把同一平面拆成多段，按法向与平面距合并回同一物理面。
    if (clusters.size() > 1) {
        std::vector<PcaPlane> planes(clusters.size());
        for (size_t i = 0; i < clusters.size(); ++i) planes[i] = fit_plane_pca(points_W, clusters[i]);
        DisjointSet merge_dsu(clusters.size());
        for (size_t i = 0; i < clusters.size(); ++i) {
            if (!planes[i].valid) continue;
            for (size_t j = i + 1; j < clusters.size(); ++j) {
                if (!planes[j].valid) continue;
                if (std::abs(planes[i].normal.dot(planes[j].normal)) < kCos15Deg) continue;
                Eigen::Vector3d n = planes[i].normal;
                if (n.dot(planes[j].normal) < 0.0) n = -n;
                if (std::abs(n.dot(planes[i].centroid) - n.dot(planes[j].centroid)) >
                    cfg.max_plane_thickness_m) {
                    continue;
                }
                merge_dsu.unite(i, j);
            }
        }
        std::map<size_t, std::vector<size_t>> merged_groups;
        for (size_t i = 0; i < clusters.size(); ++i) {
            auto &group = merged_groups[merge_dsu.find(i)];
            group.insert(group.end(), clusters[i].begin(), clusters[i].end());
        }
        clusters.clear();
        for (auto &[root, group] : merged_groups) {
            (void)root;
            std::sort(group.begin(), group.end());
            clusters.push_back(std::move(group));
        }
    }
    std::sort(clusters.begin(), clusters.end(), [](const std::vector<size_t> &a, const std::vector<size_t> &b) {
        if (a.size() != b.size()) return a.size() > b.size();
        return a.front() < b.front();
    });
    return clusters;
}

} // namespace detail

SurfaceGeometryQueryHit UnifiedFrontendMap::query_surface_correspondence(
    const FrozenFrontendMapView &view, const Eigen::Vector3d &point_W,
    const Eigen::Matrix3d &point_cov_W) {
    using namespace detail;
    SurfaceGeometryQueryHit hit;
    if (!point_W.allFinite() || !point_cov_W.allFinite() || view.voxel_to_indices.empty()) {
        return hit;
    }
    const double voxel_size = std::max(1e-3, view.config.voxel_size_m);
    const unified_map::VoxelKey center = voxel_key_of(point_W, voxel_size);

    struct Eligible {
        bool valid = false;
        size_t index = 0;
        uint64_t surface_id = 0;
        int rank = 1;
        double maha2 = 0.0, signed_distance = 0.0, variance = 0.0;
        Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
    };
    const auto better_eligible = [](const Eligible &a, const Eligible &b) {
        if (!b.valid) return true;
        if (a.rank != b.rank) return a.rank < b.rank;
        return a.maha2 != b.maha2 ? a.maha2 < b.maha2 : a.surface_id < b.surface_id;
    };

    // 栈上固定容量去重与最优/次优追踪，避免高频点关联触发堆分配与全排序。
    std::array<size_t, 64> seen_stack{};
    size_t seen_count = 0;
    std::vector<size_t> seen_overflow;
    Eligible best, second;
    bool any_support_reject = false, any_spectral_reject = false;
    const auto already_seen = [&](size_t index) -> bool {
        for (size_t k = 0; k < seen_count; ++k) if (seen_stack[k] == index) return true;
        for (const size_t k : seen_overflow) if (k == index) return true;
        if (seen_count < seen_stack.size()) seen_stack[seen_count++] = index;
        else seen_overflow.push_back(index);
        return false;
    };

    const auto visit_voxel = [&](const unified_map::VoxelKey &key) {
        const auto it = view.voxel_to_indices.find(key);
        if (it == view.voxel_to_indices.end()) return;
        for (const size_t index : it->second) {
            if (index >= view.tracking_surfaces.size() || already_seen(index)) continue;
            const SurfacePrimitiveView &s = view.tracking_surfaces[index];
            if (s.state != unified_map::LifecycleState::Active &&
                s.state != unified_map::LifecycleState::Verified) continue;
            const SurfaceTangentFrame &frame = s.tangent_frame;
            const Eigen::Vector2d uv = point_tangent_uv(frame, point_W);
            if (!frame.has_valid_basis ||
                !support_contains_uv(frame, uv.x(), uv.y(), view.config.support_margin_m, true)) {
                any_support_reject = true;
                continue;
            }
            const double lambda0 = std::max(0.0, s.eigenvalues_asc.x());
            const double lambda1 = std::max(0.0, s.eigenvalues_asc.y());
            if (!(s.spectral_gap >= view.config.min_spectral_gap &&
                  std::sqrt(lambda0) <= view.config.max_plane_thickness_m &&
                  std::sqrt(lambda1) >= view.config.min_second_span_m)) {
                any_spectral_reject = true;
                continue;
            }
            const Eigen::Vector3d normal = s.normal_W, delta = point_W - s.center_W;
            const double e = normal.dot(delta);
            const Eigen::Vector3d A(delta.dot(frame.e1_W), delta.dot(frame.e2_W), -1.0);
            const double variance = normal.dot(point_cov_W * normal) +
                                    A.dot((s.sigma_pi * s.tracking_variance_scale) * A) + 1e-8;
            if (!std::isfinite(variance) || variance <= 0.0) continue;
            const double maha2 = e * e / variance;
            if (!std::isfinite(maha2) || maha2 > 25.0) continue;
            const int rank = (s.state == unified_map::LifecycleState::Verified) ? 0 : 1;
            const Eligible cand{true, index, s.surface_id, rank, maha2, e, variance, normal};
            if (better_eligible(cand, best)) { second = best; best = cand; }
            else if (better_eligible(cand, second)) { second = cand; }
        }
    };

    // 始终遍历完整 27 格（3x3x3）邻域；不再用八分邻域捷径，避免支撑裕量落在八分格边界时漏匹配。
    for_each_neighbor_voxel(center, visit_voxel);

    if (!best.valid) {
        hit.found = false;
        hit.rejected_infinite_extrapolation = any_support_reject;
        hit.rejected_spectral_gap = any_spectral_reject;
        return hit;
    }
    hit.found = true;
    hit.surface_id = best.surface_id;
    hit.surface_index = best.index;
    hit.point_world = point_W;
    hit.signed_distance_m = best.signed_distance;
    hit.total_meas_var_m2 = best.variance;
    if (second.valid) {
        const double diff = std::abs(second.maha2 - best.maha2);
        const double cos_angle = clamp_value(best.normal.dot(second.normal), -1.0, 1.0);
        const double angle_deg = std::acos(cos_angle) * 180.0 / kPi;
        // 契约 §2.5 括号口径（任务书 §2.9 明确）：diff<2，或在法向夹角<30° 时 diff<4 才判歧义；
        // 近正交相邻面即使 maha2 差约 3 也不应误判歧义。
        if (diff < 2.0 || (diff < 4.0 && angle_deg < 30.0)) hit.ambiguous = true;
    }
    return hit;
}

} // namespace embodied_navigation::live_frontend
