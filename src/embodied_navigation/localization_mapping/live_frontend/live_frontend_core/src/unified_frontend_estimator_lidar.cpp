#include "unified_frontend_estimator_internal.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>

namespace embodied_navigation::live_frontend::estimator_internal {

namespace {
uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
} // namespace

} // namespace embodied_navigation::live_frontend::estimator_internal

namespace embodied_navigation::live_frontend {

using namespace estimator_internal;

namespace {
constexpr size_t kNoSurfaceIndex = std::numeric_limits<size_t>::max();

struct LidarSpectrum {
    Eigen::Matrix<double, 6, 6> H_all = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> evals = Eigen::Matrix<double, 6, 1>::Zero();
    Eigen::Matrix<double, 6, 6> evecs = Eigen::Matrix<double, 6, 6>::Identity();
    size_t weak_count = 0;
};

LidarSpectrum diagnose_lidar_spectrum(const Eigen::Matrix<double, 6, 6> &H, double scale_l0,
                                      double info_threshold) {
    LidarSpectrum out;
    const Eigen::Matrix<double, 6, 6> D = lidar_scale_matrix(scale_l0);
    Eigen::Matrix<double, 6, 6> norm = D.transpose() * H * D;
    norm = 0.5 * (norm + norm.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es(norm);
    if (es.info() != Eigen::Success) {
        out.weak_count = 6;
        return out;
    }
    out.H_all = H;
    out.evals = es.eigenvalues().cwiseMax(0.0);
    out.evecs = es.eigenvectors();
    for (int i = 0; i < 6; ++i) {
        if (out.evals(i) < info_threshold) {
            ++out.weak_count;
        }
    }
    return out;
}

// 单源关键组：按 plane.source_group_id 聚合整组 6x6 信息块后共同剔除，判断剩余弱特征值是否塌缩
//（物理上同一物体的多个面不能互相充当独立支撑）。同一来源的成员共享相同关键性判定。
std::vector<unsigned char> compute_single_source_critical(
    const std::vector<MomentCompression> &comps, const std::vector<uint64_t> &source_group_ids,
    double scale_l0, double info_threshold) {
    const size_t n = comps.size();
    std::vector<unsigned char> critical(n, 0);
    if (n == 0) {
        return critical;
    }
    // 聚合：group_H[gid] = 属于该来源的全部面的 H_L 之和。
    std::unordered_map<uint64_t, size_t> group_pos;
    std::vector<uint64_t> group_ids;
    std::vector<Eigen::Matrix<double, 6, 6>> group_H;
    group_pos.reserve(n * 2);
    for (size_t g = 0; g < n; ++g) {
        const uint64_t gid = (g < source_group_ids.size()) ? source_group_ids[g] : 0;
        // 空来源号回退为逐组独立（高位标记避免与真实组号冲突）。
        const uint64_t key = gid != 0 ? gid : (0x8000000000000000ULL | static_cast<uint64_t>(g));
        const auto it = group_pos.find(key);
        if (it == group_pos.end()) {
            group_pos.emplace(key, group_ids.size());
            group_ids.push_back(key);
            group_H.push_back(comps[g].H_L);
        } else {
            group_H[it->second] += comps[g].H_L;
        }
    }
    Eigen::Matrix<double, 6, 6> H_all = Eigen::Matrix<double, 6, 6>::Zero();
    for (const auto &Hg : group_H) {
        H_all += Hg;
    }
    H_all = 0.5 * (H_all + H_all.transpose());
    const LidarSpectrum all = diagnose_lidar_spectrum(H_all, scale_l0, info_threshold);
    const Eigen::Matrix<double, 6, 6> D = lidar_scale_matrix(scale_l0);
    std::vector<unsigned char> group_critical(group_H.size(), 0);
    for (size_t gi = 0; gi < group_H.size(); ++gi) {
        // Weyl 不等式精确剪枝：全集无弱向时，若 λ_min(D^T H_all D) - tr(D^T H_G D) >= info_threshold，
        // 则剔除该来源后的最小特征值必不低于阈值，可无损跳过 6x6 特征分解。
        if (all.weak_count == 0) {
            const Eigen::Matrix<double, 6, 6> Hg_norm = D.transpose() * group_H[gi] * D;
            if (all.evals(0) - Hg_norm.trace() >= info_threshold) {
                continue;
            }
        }
        Eigen::Matrix<double, 6, 6> H_wo = H_all - group_H[gi];
        H_wo = 0.5 * (H_wo + H_wo.transpose());
        const LidarSpectrum wo = diagnose_lidar_spectrum(H_wo, scale_l0, info_threshold);
        bool is_critical = wo.weak_count > all.weak_count;
        if (!is_critical && all.weak_count > 0) {
            for (size_t k = 0; k < all.weak_count; ++k) {
                const Eigen::Matrix<double, 6, 1> Dv = D * all.evecs.col(static_cast<Eigen::Index>(k));
                const double q_all = Dv.dot(H_all * Dv);
                const double q_wo = Dv.dot(H_wo * Dv);
                if (q_all > 1e-12 && q_wo < 0.5 * q_all && q_wo < info_threshold) {
                    is_critical = true;
                    break;
                }
            }
        }
        group_critical[gi] = is_critical ? 1 : 0;
    }
    for (size_t g = 0; g < n; ++g) {
        const uint64_t gid = (g < source_group_ids.size()) ? source_group_ids[g] : 0;
        const uint64_t key = gid != 0 ? gid : (0x8000000000000000ULL | static_cast<uint64_t>(g));
        const auto it = group_pos.find(key);
        if (it != group_pos.end() && group_critical[it->second] != 0) {
            critical[g] = 1;
        }
    }
    return critical;
}

Mat6 pose_marginal(const LidarFrameInput &frame, const Eigen::Matrix3d &R) {
    // P6_cur=J_{kappa,6}^{-1} P6_prior J_{kappa,6}^{-T}：先验在当前切空间的 6x6 边际协方差。
    Eigen::Matrix<double, 6, 6> J6inv = Eigen::Matrix<double, 6, 6>::Identity();
    J6inv.topLeftCorner<3, 3>() = right_jacobian(log_so3(frame.prior.rot_end.transpose() * R));
    const Eigen::Matrix<double, 6, 6> P6_prior = frame.prior.cov.topLeftCorner<6, 6>();
    Eigen::Matrix<double, 6, 6> P6_cur = J6inv * P6_prior * J6inv.transpose();
    return 0.5 * (P6_cur + P6_cur.transpose());
}

double innovation_nis(const SurfacePrimitiveView &view, const SurfaceGeometryQueryHit &hit,
                      const pointWithVar &pt, const Eigen::Matrix3d &R, const Mat6 &P6_cur,
                      const UnifiedFrontendEstimatorConfig &config) {
    Eigen::Vector3d n = view.normal_W;
    if (!n.allFinite() || n.norm() < 1e-9) {
        return std::numeric_limits<double>::infinity();
    }
    n.normalize();
    const Eigen::Vector3d Rn = R.transpose() * n;
    Eigen::Matrix<double, 1, 6> J_i;
    J_i.head<3>() = pt.point_i.cross(Rn).transpose();
    J_i.tail<3>() = n.transpose();
    const double sigma_model = config.default_model_sigma_m;
    const double S = hit.total_meas_var_m2 + sigma_model * sigma_model +
                     J_i * P6_cur * J_i.transpose();
    const double r = hit.signed_distance_m;
    return (S > 0.0 && std::isfinite(S)) ? (r * r / S) : std::numeric_limits<double>::infinity();
}

} // namespace

void estimator_internal::recheck_active_points(
    const FrozenFrontendMapView &map_view, const LidarFrameInput &frame, const StatesGroup &state,
    const LiveSurfaceFrame &live_frame, const UnifiedFrontendEstimatorConfig &config,
    std::vector<VerifiedSurfaceLidarGroup> &active) {
    const auto &R = state.rot_end;
    const Mat6 P6_cur = pose_marginal(frame, R);
    for (auto &g : active) {
        if (g.surface_index == kNoSurfaceIndex) continue;
        const auto lost = [&](size_t i) {
            const auto &pt = frame.points_body[i];
            const Eigen::Vector3d p_W = R * pt.point_i + state.pos_end;
            if (live_frame.excluded(p_W)) return true;
            const auto hit = UnifiedFrontendMap::query_surface_correspondence(
                map_view, p_W, R * pt.cov_I * R.transpose());
            if (!hit.found || hit.ambiguous || hit.surface_index != g.surface_index) return true;
            const double nis = innovation_nis(map_view.tracking_surfaces[g.surface_index], hit,
                                              pt, R, P6_cur, config);
            return !std::isfinite(nis) || nis > config.chi2_gate;
        };
        auto &points = g.point_indices;
        points.erase(std::remove_if(points.begin(), points.end(), lost), points.end());
    }
    active.erase(std::remove_if(active.begin(), active.end(),
                                [](const auto &g) { return g.point_indices.empty(); }), active.end());
}

std::vector<VerifiedSurfaceLidarGroup> UnifiedFrontendEstimator::verify_and_associate_geometry(
    const FrozenFrontendMapView &map_view, const LidarFrameInput &frame,
    const StatesGroup &linear_state, const LiveSurfaceFrame &live_frame,
    FrameEstimationResult &diagnostics) const {
    diagnostics.candidate_points = frame.points_body.size();
    diagnostics.verified_points = 0;
    diagnostics.rejected_extrapolation = 0;
    diagnostics.rejected_spectral_gap = 0;
    diagnostics.rejected_dynamic_box = 0;
    diagnostics.rejected_mahalanobis = 0;
    diagnostics.rejected_ambiguous = 0;
    diagnostics.rejected_single_source = 0;
    diagnostics.mean_nis = 0.0;
    diagnostics.dynamic_points_W.clear();
    diagnostics.effect_ptpl_for_viz.clear();

    if (!lvft_plane_cache_) {
        lvft_plane_cache_ = std::make_shared<LvftPlaneCache>();
    }
    LvftPlaneCache &cache = *static_cast<LvftPlaneCache *>(lvft_plane_cache_.get());
    cache.planes.clear();

    const Eigen::Matrix3d &R = linear_state.rot_end;
    const Eigen::Vector3d &t = linear_state.pos_end;
    const Mat6 P6_cur = pose_marginal(frame, R);

    std::vector<unsigned char> matched(frame.points_body.size(), 0);
    std::vector<VerifiedSurfaceLidarGroup> groups;
    std::vector<SurfacePlane> group_planes;
    groups.reserve(256);
    group_planes.reserve(256);
    std::unordered_map<size_t, size_t> group_by_surface;
    std::unordered_map<size_t, PlaneLinearization> lin_cache;
    group_by_surface.reserve(512);
    lin_cache.reserve(512);
    double nis_sum = 0.0;
    size_t nis_count = 0;

    // 只读查询可按点并行，后续按原点序聚合，保证破平局顺序与浮点累加顺序不变。
    std::vector<SurfaceGeometryQueryHit> hits(frame.points_body.size());
    std::vector<unsigned char> dynamic(frame.points_body.size(), 0);
    #pragma omp parallel for num_threads(4) if(frame.points_body.size() >= 1024)
    for (size_t i = 0; i < frame.points_body.size(); ++i) {
        const pointWithVar &pt = frame.points_body[i];
        if (!pt.point_i.allFinite() || !pt.cov_I.allFinite()) continue;
        const Eigen::Vector3d p_W = R * pt.point_i + t;
        if (live_frame.excluded(p_W)) {
            dynamic[i] = 1;
            continue;
        }
        hits[i] = UnifiedFrontendMap::query_surface_correspondence(map_view, p_W, R * pt.cov_I * R.transpose());
    }
    for (size_t i = 0; i < frame.points_body.size(); ++i) {
        const pointWithVar &pt = frame.points_body[i];
        if (dynamic[i]) {
            ++diagnostics.rejected_dynamic_box;
            diagnostics.dynamic_points_W.push_back(R * pt.point_i + t);
            continue;
        }
        const auto &hit = hits[i];
        if (hit.rejected_infinite_extrapolation) {
            ++diagnostics.rejected_extrapolation;
            continue;
        }
        if (hit.rejected_spectral_gap) {
            ++diagnostics.rejected_spectral_gap;
            continue;
        }
        if (hit.ambiguous) {
            ++diagnostics.rejected_ambiguous;
            continue;
        }
        if (!hit.found || hit.surface_index >= map_view.tracking_surfaces.size()) {
            continue; // 未关联：留待 LVFT 弱先验或候选点
        }
        const SurfacePrimitiveView &view = map_view.tracking_surfaces[hit.surface_index];
        if (view.surface_id != hit.surface_id) {
            continue;
        }
        const double sigma_model = config_.default_model_sigma_m;
        const double maha = innovation_nis(view, hit, pt, R, P6_cur, config_);
        if (!std::isfinite(maha) || maha > config_.chi2_gate) {
            ++diagnostics.rejected_mahalanobis;
            continue;
        }

        matched[i] = 1;
        auto git = group_by_surface.find(hit.surface_index);
        size_t gidx = 0;
        if (git == group_by_surface.end()) {
            const SurfacePlane plane = make_surface_plane(view);
            gidx = groups.size();
            group_by_surface.emplace(hit.surface_index, gidx);
            VerifiedSurfaceLidarGroup g;
            g.surface_id = hit.surface_id;
            g.surface_index = hit.surface_index;
            groups.push_back(g);
            group_planes.push_back(plane);
        } else {
            gidx = git->second;
        }
        const SurfacePlane &plane = group_planes[gidx];
        auto lit = lin_cache.find(hit.surface_index);
        if (lit == lin_cache.end()) {
            lit = lin_cache.emplace(hit.surface_index, make_plane_linearization(plane, linear_state)).first;
        }
        const LidarPointEval eval =
            eval_lidar_point(lit->second, pt, sigma_model, config_.huber_delta_lidar_sigma);
        groups[gidx].point_indices.push_back(i);
        groups[gidx].mean_mahalanobis_sq += maha;
        nis_sum += maha;
        ++nis_count;
        PointToPlane viz;
        viz.point_b_ = pt.point_b;
        viz.point_w_ = hit.point_world;
        viz.normal_ = plane.normal;
        viz.center_ = plane.center;
        viz.body_cov_ = pt.cov_I;
        viz.d_ = eval.residual;
        viz.dis_to_plane_ = static_cast<float>(eval.residual);
        viz.eigen_value_ = view.eigenvalues_asc(0);
        viz.is_valid_ = true;
        diagnostics.effect_ptpl_for_viz.push_back(viz);
    }

    // 静态面与动态框各自独立生效。每次重关联都按当前切点变换原始点。
    if (live_frame.hasPriors()) {
        std::unordered_set<uint64_t> used_ids;
        used_ids.reserve(map_view.tracking_surfaces.size() + map_view.pending_surfaces.size() + 16);
        for (const auto &s : map_view.tracking_surfaces) {
            used_ids.insert(s.surface_id);
        }
        for (const auto &s : map_view.pending_surfaces) {
            used_ids.insert(s.surface_id);
        }
        live_frame.addPriors(
            frame.points_body, matched,
            [&](const pointWithVar &pt) -> Eigen::Vector3d { return R * pt.point_i + t; },
            [&](size_t point_index, const LiveSurfaceFrame::Factor &factor) {
                Eigen::Vector3d n = factor.normal;
                n.normalize();
                SurfacePlane plane;
                // 协方差以面中心为参照，求解的零残差面须与外部平面方程一致。
                plane.center = factor.center - n * (n.dot(factor.center) + factor.offset);
                plane.normal = n;
                plane.e1 = fallback_tangent_e1(n);
                plane.e2 = n.cross(plane.e1).normalized();
                plane.anchor = factor.center;
                plane.sigma_pi_eff = Eigen::Matrix3d::Zero(); // 已知外部平面：S 空，M_eff=M
                plane.capture_count = 0;
                plane.static_prior = 0.5;
                plane.extra_point_variance = std::max(0.0, factor.variance);
                plane.is_lvft = true;
                // 虚拟 surface_id 由 physical_group_hash 派生，并避让当前地图与已分配 id。
                uint64_t vid = splitmix64(factor.physical_group_hash ^ 0x9e3779b97f4a7c15ULL);
                if (vid == 0) {
                    vid = 1;
                }
                uint64_t salt = 1;
                while (used_ids.count(vid) != 0) {
                    vid = splitmix64(vid ^ (0x9e3779b97f4a7c15ULL * salt));
                    if (vid == 0) {
                        vid = salt;
                    }
                    ++salt;
                }
                plane.surface_id = vid;
                plane.source_group_id = factor.physical_group_hash != 0 ? factor.physical_group_hash : vid;
                const PlaneLinearization lin = make_plane_linearization(plane, linear_state);
                const pointWithVar &pt = frame.points_body[point_index];
                const double sigma_model = config_.default_model_sigma_m;
                const LidarPointEval eval =
                    eval_lidar_point(lin, pt, sigma_model, config_.huber_delta_lidar_sigma,
                                     plane.extra_point_variance);
                Eigen::Vector4d z;
                z.head<3>() = pt.point_i;
                z(3) = 1.0;
                VerifiedSurfaceLidarGroup g;
                g.surface_id = vid;
                g.surface_index = kNoSurfaceIndex;
                g.moment_M = eval.weight * (z * z.transpose());
                g.point_indices = {point_index};
                g.estimated_cost_us = 0.5 * lin.a.dot(g.moment_M * lin.a);
                const double S = eval.R_ind + (eval.J_i * P6_cur * eval.J_i.transpose())(0, 0);
                if (!(S > 0.0) || !std::isfinite(S)) return false;
                g.mean_mahalanobis_sq = eval.residual * eval.residual / S;
                if (!(g.mean_mahalanobis_sq <= config_.chi2_gate)) {
                    ++diagnostics.rejected_mahalanobis;
                    return false;
                }
                used_ids.insert(vid);
                cache.planes[vid] = plane;
                groups.push_back(g);
                group_planes.push_back(plane);
                nis_sum += g.mean_mahalanobis_sq;
                ++nis_count;
                PointToPlane viz;
                viz.point_b_ = pt.point_b;
                viz.point_w_ = R * pt.point_i + t;
                viz.normal_ = plane.normal;
                viz.center_ = plane.center;
                viz.body_cov_ = pt.cov_I;
                viz.d_ = eval.residual;
                viz.dis_to_plane_ = static_cast<float>(eval.residual);
                viz.is_valid_ = true;
                diagnostics.effect_ptpl_for_viz.push_back(viz);
                return true;
            });
    }

    // 补齐每组统计并计算单源关键性。
    std::vector<MomentCompression> comps;
    comps.resize(groups.size());
    std::vector<uint64_t> group_source_ids;
    group_source_ids.resize(groups.size());
    #pragma omp parallel for num_threads(4) if(groups.size() >= 256)
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        auto &g = groups[gi];
        const PlaneLinearization lin = make_plane_linearization(group_planes[gi], linear_state);
        if (!group_planes[gi].is_lvft) {
            g.moment_M = robust_lidar_moment(group_planes[gi], lin, g.point_indices,
                                             frame.points_body, config_);
        }
        const size_t npts = g.point_indices.size();
        g.estimated_cost_us = 0.5 * lin.a.dot(g.moment_M * lin.a);
        if (npts > 0) {
            g.mean_mahalanobis_sq /= static_cast<double>(npts);
        }
        if (g.moment_M.allFinite()) {
            comps[gi] = compress_moment(g.moment_M, lin.a, lin.B, lin.F, group_planes[gi].sigma_pi_eff);
        }
        group_source_ids[gi] = group_planes[gi].source_group_id != 0 ? group_planes[gi].source_group_id
                                                                    : group_planes[gi].surface_id;
    }
    diagnostics.verified_points = nis_count;
    const std::vector<unsigned char> critical =
        config_.dynamic_split_enabled
            ? compute_single_source_critical(comps, group_source_ids, config_.scale_l0_m,
                                             config_.info_threshold)
            : std::vector<unsigned char>(comps.size(), 0);
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        groups[gi].single_source_critical = critical[gi] != 0;
    }
    diagnostics.mean_nis = nis_count > 0 ? nis_sum / static_cast<double>(nis_count) : 0.0;
    return groups;
}

CompressedLidarSelection UnifiedFrontendEstimator::compress_moments_and_select_lidar(
    const FrozenFrontendMapView &map_view, const LidarFrameInput &frame,
    const std::vector<VerifiedSurfaceLidarGroup> &groups, const StatesGroup &linear_state) const {
    // 独立调用时 groups 可能来自其他切点，必须回读点集重算。
    const auto *cache = static_cast<const LvftPlaneCache *>(lvft_plane_cache_.get());
    auto current = groups;
    for (auto &g : current) {
        auto &indices = g.point_indices;
        indices.erase(std::remove_if(indices.begin(), indices.end(), [&](size_t idx) {
            return idx >= frame.points_body.size();
        }), indices.end());
        SurfacePlane plane;
        if (resolve_group_plane(cache, map_view, g, plane)) {
            g.moment_M = robust_lidar_moment(plane, make_plane_linearization(plane, linear_state),
                                             g.point_indices, frame.points_body, config_);
        }
    }
    std::vector<VerifiedSurfaceLidarGroup> active;
    return select_associated_lidar(cache, map_view, frame, current, linear_state, config_, active, false);
}

CompressedLidarSelection estimator_internal::select_associated_lidar(
    const LvftPlaneCache *cache, const FrozenFrontendMapView &map_view,
    const LidarFrameInput &frame, const std::vector<VerifiedSurfaceLidarGroup> &groups,
    const StatesGroup &linear_state, const UnifiedFrontendEstimatorConfig &config,
    std::vector<VerifiedSurfaceLidarGroup> &active, bool keep_subset) {
    CompressedLidarSelection out;
    struct GroupComputed {
        size_t group_index = 0;
        MomentCompression comp;
        bool rejected_single_source = false;
    };
    std::vector<GroupComputed> computed;
    computed.reserve(groups.size());
    // 单源关键组掩码：按 source_group_id 整组判定，与终态统计/点归属共用同一函数保证严格一致。
    out.rejection_mask = single_source_rejection_mask(cache, map_view, groups, config);
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        const VerifiedSurfaceLidarGroup &g = groups[gi];
        SurfacePlane plane;
        if (!resolve_group_plane(cache, map_view, g, plane)) {
            continue;
        }
        if (out.rejection_mask[gi]) out.rejected_sources.insert(plane.source_group_id);
        const PlaneLinearization lin = make_plane_linearization(plane, linear_state);
        // 与本切点的物理来源判定共用刚重算的矩。
        if (!g.moment_M.allFinite()) {
            continue;
        }
        GroupComputed gc;
        gc.group_index = gi;
        gc.comp = compress_moment(g.moment_M, lin.a, lin.B, lin.F, plane.sigma_pi_eff);
        gc.rejected_single_source = out.rejection_mask[gi] != 0;
        computed.push_back(gc);
    }

    // 候选池：剔除单源关键组后的压缩 6x6 激光块累加。
    std::vector<size_t> candidate_positions;
    Eigen::Matrix<double, 6, 6> H_candidate = Eigen::Matrix<double, 6, 6>::Zero();
    size_t gated_points = 0;
    for (size_t k = 0; k < computed.size(); ++k) {
        if (computed[k].rejected_single_source) {
            continue;
        }
        candidate_positions.push_back(k);
        H_candidate += computed[k].comp.H_L;
        gated_points += groups[computed[k].group_index].point_indices.size();
    }
    H_candidate = 0.5 * (H_candidate + H_candidate.transpose());
    out.diag.H_candidate = H_candidate;
    out.diag.gated_in_count = gated_points;

    // 隔离工作协方差 P_S 从当前切空间先验边际 P6_cur 起步；P_S 不回写 prior。
    Mat6 P_work = pose_marginal(frame, linear_state.rot_end);
    Eigen::Matrix<double, 6, 6> P_work_inv = P_work.ldlt().solve(Eigen::Matrix<double, 6, 6>::Identity());
    P_work_inv = 0.5 * (P_work_inv + P_work_inv.transpose());

    // 外提 LLT(P_work) 并使用 6x6 Cholesky 对角对数求和计算 exact 0.5*logdet(I + L^T H L)，
    // 与逐特征值求和在数学上完全等价但避免在内层候选循环中重复 LLT 与 6x6 特征分解。
    Eigen::Matrix<double, 6, 6> P_work_L = Eigen::Matrix<double, 6, 6>::Zero();
    bool P_work_L_valid = false;
    const auto refresh_P_work_L = [&]() {
        Eigen::LLT<Eigen::Matrix<double, 6, 6>> llt(P_work);
        P_work_L_valid = (llt.info() == Eigen::Success);
        if (P_work_L_valid) {
            P_work_L = llt.matrixL();
        }
    };
    refresh_P_work_L();
    auto marginal_gain = [&](size_t k) -> double {
        if (!P_work_L_valid) {
            return 0.0;
        }
        Eigen::Matrix<double, 6, 6> M =
            P_work_L.transpose() * computed[k].comp.H_L * P_work_L + Eigen::Matrix<double, 6, 6>::Identity();
        M = 0.5 * (M + M.transpose());
        Eigen::LLT<Eigen::Matrix<double, 6, 6>> llt_m(M);
        if (llt_m.info() != Eigen::Success) {
            return 0.0;
        }
        const Eigen::Matrix<double, 6, 6> &L_raw = llt_m.matrixLLT();
        double sum = 0.0;
        for (int i = 0; i < 6; ++i) {
            if (L_raw(i, i) > 0.0) {
                sum += std::log(L_raw(i, i));
            }
        }
        return sum; // logdet(L_M L_M^T) = 2 * sum(log(diag(L_M))), 乘以 1/2 得 sum(log(diag(L_M)))
    };

    std::vector<size_t> selected_positions;
    std::vector<VerifiedSurfaceLidarGroup> retained;
    std::vector<unsigned char> picked(computed.size(), 0);
    size_t selected_points = 0;
    const size_t max_surfaces = config.max_selected_surfaces;
    const size_t max_points = config.max_selected_lidar_pts;
    size_t round = 0;
    const auto accept = [&](size_t k, size_t npts) {
        picked[k] = 1;
        selected_positions.push_back(k);
        selected_points += npts;
        // 接受后 P_S^{-1} += H_G，再以对称求逆回 P_S 供下一步增益评估。
        P_work_inv += computed[k].comp.H_L;
        P_work_inv = 0.5 * (P_work_inv + P_work_inv.transpose());
        P_work = P_work_inv.ldlt().solve(Eigen::Matrix<double, 6, 6>::Identity());
        P_work = 0.5 * (P_work + P_work.transpose());
        refresh_P_work_L();
        ++round;
    };
    if (!config.selection_enabled) {
        // 关闭选点时全部候选组进入选中集。
        selected_positions = candidate_positions;
    } else if (keep_subset) {
        // 抛光只保留通过本轮门控的同面同点。新入围点参与候选谱和写图，
        // 不在已收敛的定位子集上临时补位。面内点数变化后按实际子集重新消元。
        std::unordered_map<uint64_t, size_t> by_id;
        by_id.reserve(candidate_positions.size());
        for (const size_t k : candidate_positions) {
            by_id.emplace(groups[computed[k].group_index].surface_id, k);
        }
        for (const auto &prev : active) {
            const auto it = by_id.find(prev.surface_id);
            if (it == by_id.end()) continue;
            const size_t k = it->second;
            auto &gc = computed[k];
            const auto &g = groups[gc.group_index];
            std::vector<size_t> kept;
            std::set_intersection(g.point_indices.begin(), g.point_indices.end(),
                                  prev.point_indices.begin(), prev.point_indices.end(),
                                  std::back_inserter(kept));
            if (kept.empty()) continue;
            Eigen::Matrix4d M = g.moment_M;
            if (kept.size() != g.point_indices.size()) {
                SurfacePlane plane;
                resolve_group_plane(cache, map_view, g, plane);
                const auto lin = make_plane_linearization(plane, linear_state);
                M = robust_lidar_moment(plane, lin, kept, frame.points_body, config);
                if (!M.allFinite()) continue;
                gc.comp = compress_moment(M, lin.a, lin.B, lin.F, plane.sigma_pi_eff);
            }
            if (marginal_gain(k) < config.min_marginal_gain) continue;
            accept(k, kept.size());
            retained.push_back(g);
            retained.back().point_indices = std::move(kept);
            retained.back().moment_M = M;
        }
        for (const size_t k : candidate_positions) {
            if (!picked[k]) {
                out.diag.max_marginal_gain_left =
                    std::max(out.diag.max_marginal_gain_left, marginal_gain(k));
            }
        }
    } else {
        // 利用 0.5*logdet(P^{-1} + sum H_k) 的单调次模性质实施 Minoux 懒贪心：
        // 与全扫描得到严格相同的选点顺序和边际增益，在大候选池下显著降低 Cholesky 次数。
        struct HeapEntry {
            double gain = 0.0;
            size_t k = 0;
            size_t round = 0;
            bool operator<(const HeapEntry &o) const noexcept {
                if (gain != o.gain) return gain < o.gain;
                return k > o.k; // 增益相等时优先较小索引以保持确定性
            }
        };
        std::priority_queue<HeapEntry> heap;
        for (const size_t k : candidate_positions) {
            const size_t npts = groups[computed[k].group_index].point_indices.size();
            if (!picked[k] && npts <= max_points) {
                heap.push(HeapEntry{marginal_gain(k), k, round});
            }
        }
        while (selected_positions.size() < max_surfaces && !heap.empty()) {
            HeapEntry top = heap.top();
            heap.pop();
            if (picked[top.k] != 0) continue;
            const size_t npts = groups[computed[top.k].group_index].point_indices.size();
            if (selected_points + npts > max_points) continue;
            if (top.round != round) {
                top.gain = marginal_gain(top.k);
                top.round = round;
                if (!heap.empty() &&
                    (top.gain < heap.top().gain ||
                     (top.gain == heap.top().gain && top.k > heap.top().k))) {
                    heap.push(top);
                    continue;
                }
            }
            if (top.gain < config.min_marginal_gain) {
                out.diag.stopped_by_gain_floor = true;
                heap.push(top);
                break;
            }
            accept(top.k, npts);
        }
        // 剩余可增边际增益（无视预算上限，精确利用次模上界惰性出堆求解）。
        double max_left = 0.0;
        if (!heap.empty()) {
            std::priority_queue<HeapEntry> rem_heap;
            while (!heap.empty()) {
                const HeapEntry e = heap.top();
                heap.pop();
                if (picked[e.k] == 0) rem_heap.push(e);
            }
            for (const size_t k : candidate_positions) {
                const size_t npts = groups[computed[k].group_index].point_indices.size();
                if (picked[k] == 0 && npts > max_points) {
                    rem_heap.push(HeapEntry{marginal_gain(k), k, round});
                }
            }
            while (!rem_heap.empty()) {
                HeapEntry top = rem_heap.top();
                rem_heap.pop();
                if (picked[top.k] != 0) continue;
                if (top.round == round) {
                    max_left = std::max(0.0, top.gain);
                    break;
                }
                top.gain = marginal_gain(top.k);
                top.round = round;
                if (rem_heap.empty() || top.gain >= rem_heap.top().gain) {
                    max_left = std::max(0.0, top.gain);
                    break;
                }
                rem_heap.push(top);
            }
        }
        out.diag.max_marginal_gain_left = max_left;
    }

    Eigen::Matrix<double, 6, 6> H_selected = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> b_selected = Eigen::Matrix<double, 6, 1>::Zero();
    double lidar_cost = 0.0;
    active = std::move(retained);
    for (const size_t k : selected_positions) {
        const GroupComputed &gc = computed[k];
        const size_t gi = gc.group_index;
        if (!config.selection_enabled || !keep_subset) active.push_back(groups[gi]);
        out.selected_group_indices.push_back(gi);
        out.diag.selected_indices.push_back(gi);
        H_selected += gc.comp.H_L;
        b_selected += gc.comp.b_L; // b=-g，负梯度
        lidar_cost += 0.5 * gc.comp.E_L;
    }
    H_selected = 0.5 * (H_selected + H_selected.transpose());
    out.H_lidar_eff = H_selected;
    out.b_lidar_eff = b_selected;
    out.lidar_cost = lidar_cost;
    out.diag.H_selected = H_selected;

    // 双谱诊断：D^T H D 升序特征，弱列阈值 info_threshold；U_w 为 D-缩放空间特征向量。
    const Eigen::Matrix<double, 6, 6> D = lidar_scale_matrix(config.scale_l0_m);
    auto normalized = [&](const Eigen::Matrix<double, 6, 6> &H) {
        Eigen::Matrix<double, 6, 6> M = D.transpose() * H * D;
        return Eigen::Matrix<double, 6, 6>(0.5 * (M + M.transpose()));
    };
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es_c(normalized(H_candidate));
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es_s(normalized(H_selected));
    if (es_c.info() == Eigen::Success) {
        out.diag.evals_candidate = es_c.eigenvalues().cwiseMax(0.0);
    }
    if (es_s.info() == Eigen::Success) {
        out.diag.evals_selected = es_s.eigenvalues().cwiseMax(0.0);
    }
    std::vector<int> weak_cols;
    for (int col = 0; col < 6; ++col) {
        if (out.diag.evals_selected(col) < config.info_threshold) {
            weak_cols.push_back(col);
        }
    }
    if (weak_cols.empty() || es_s.info() != Eigen::Success) {
        out.diag.weak_basis_U_w.resize(6, 0);
        out.diag.status = unified_map::ObservabilityStatus::WellConditioned;
    } else {
        out.diag.weak_basis_U_w.resize(6, static_cast<Eigen::Index>(weak_cols.size()));
        for (size_t k = 0; k < weak_cols.size(); ++k) {
            out.diag.weak_basis_U_w.col(static_cast<Eigen::Index>(k)) =
                es_s.eigenvectors().col(weak_cols[k]);
        }
        const bool cand_strong = out.diag.evals_candidate(0) >= config.info_threshold;
        out.diag.status = cand_strong ? unified_map::ObservabilityStatus::SelectionCoverageDeficit
                                      : unified_map::ObservabilityStatus::TrueGeometricDegeneracy;
    }
    return out;
}

} // namespace embodied_navigation::live_frontend
