#include "embodied_navigation/unified_map_core/gaussian_surface_map.hpp"
#include "gaussian_surface_helpers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace embodied_navigation::unified_map {

using gaussian_detail::clampd;
using gaussian_detail::project_gaussians;
using gaussian_detail::sample_texture;
using gaussian_detail::kGeometryStepLimit;

namespace {

struct OptProbe {
    double u = 0.0;
    double v = 0.0;
    Eigen::Vector3d o = Eigen::Vector3d::Zero();
    Eigen::Vector3d d = Eigen::Vector3d(0.0, 0.0, 1.0);
    double gt_i = 0.0;
    double gt_d = 0.0;
    Eigen::Vector3d gt_n = Eigen::Vector3d::Zero();
};

struct OptView {
    std::vector<OptProbe> probes;
    std::vector<std::vector<uint32_t>> candidates;
    double exposure_a = 1.0;
    double exposure_b = 0.0;
};

// 为每个训练视角构建确定性探针集合（网格光度 + 稀疏 LiDAR 深度/法向）与候选高斯列表。
std::vector<OptView> build_opt_views(const std::vector<ObservationFrameRecord> &frames,
                                     const std::vector<GaussianSurface> &gs,
                                     const std::unordered_map<uint64_t, size_t> &index_by_sid,
                                     const GaussianOptimizeConfig &oc, const GaussianMapConfig &mc, size_t steps) {
    std::vector<size_t> usable;
    for (size_t i = 0; i < frames.size(); ++i) {
        const auto &f = frames[i];
        if (f.has_camera && f.heldout_gray_image.valid() && f.fx > 0.0 && f.fy > 0.0 &&
            f.T_C_W.matrix().allFinite()) {
            usable.push_back(i);
        }
    }
    if (usable.empty()) return {};
    const size_t max_views = std::max<size_t>(1, oc.max_training_views);
    std::vector<size_t> chosen;
    if (usable.size() <= max_views) {
        chosen = usable;
    } else if (max_views == 1) {
        chosen.push_back(usable.front());
    } else {
        for (size_t j = 0; j < max_views; ++j) {
            chosen.push_back(usable[(j * (usable.size() - 1)) / (max_views - 1)]);
        }
    }
    std::sort(chosen.begin(), chosen.end());
    chosen.erase(std::unique(chosen.begin(), chosen.end()), chosen.end());
    std::vector<OptView> views;
    for (size_t fi : chosen) {
        const auto &f = frames[fi];
        const auto &img = f.heldout_gray_image;
        const int W = img.width;
        const int H = img.height;
        const size_t pix = static_cast<size_t>(W) * H;
        const Eigen::Matrix3d R_wc = f.T_C_W.linear().transpose();
        const Eigen::Vector3d origin = -R_wc * f.T_C_W.translation();
        std::vector<float> depth(pix, 0.0f);
        std::vector<uint64_t> surface_ids(pix, 0);
        if (f.map_lidar_admitted) gaussian_detail::project_lidar_depth(f, depth, &surface_ids);
        OptView view;
        view.exposure_a = f.exposure_a;
        view.exposure_b = f.exposure_b;
        std::vector<uint8_t> used(pix, 0);
        const auto add_probe = [&](double u, double v) {
            if (!(u >= 0.0 && u <= W - 1.0 && v >= 0.0 && v <= H - 1.0)) return;
            const int ix = std::min(W - 1, std::max(0, static_cast<int>(std::llround(u))));
            const int iy = std::min(H - 1, std::max(0, static_cast<int>(std::llround(v))));
            const size_t pidx = static_cast<size_t>(iy) * W + ix;
            if (used[pidx] != 0) return;
            used[pidx] = 1;
            double gi = 0.0, gu = 0.0, gv = 0.0;
            if (!img.sample_bilinear(u, v, gi, gu, gv, 0.0)) gi = img.intensities[pidx];
            OptProbe pr;
            pr.u = u;
            pr.v = v;
            pr.o = origin;
            pr.d = R_wc * Eigen::Vector3d((u - f.cx) / f.fx, (v - f.cy) / f.fy, 1.0);
            pr.gt_i = gi;
            pr.gt_d = depth[pidx];
            if (pr.gt_d > 0.0) {
                const auto it = index_by_sid.find(surface_ids[pidx]);
                if (it != index_by_sid.end()) pr.gt_n = gs[it->second].normal_W;
            }
            view.probes.push_back(pr);
        };
        const size_t quota = std::max<size_t>(16, oc.probes_per_view);
        const int nx = std::max(1, static_cast<int>(std::llround(std::sqrt(static_cast<double>(quota) * W / H))));
        const int ny = std::max(1, static_cast<int>(quota) / nx);
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                add_probe((i + 0.5) * W / nx - 0.5, (j + 0.5) * H / ny - 0.5);
            }
        }
        std::vector<size_t> depth_pixels;
        for (size_t k = 0; k < pix; ++k) if (depth[k] > 0.0f) depth_pixels.push_back(k);
        const size_t depth_quota = std::max<size_t>(1, quota / 2);
        if (!depth_pixels.empty()) {
            const size_t stride = std::max<size_t>(1, depth_pixels.size() / depth_quota);
            size_t added = 0;
            for (size_t k = 0; k < depth_pixels.size() && added < depth_quota; k += stride) {
                add_probe(static_cast<double>(depth_pixels[k] % W), static_cast<double>(depth_pixels[k] / W));
                ++added;
            }
        }
        if (view.probes.empty()) continue;
        const double support = gaussian_detail::support_radius(mc.kernel_cutoff);
        const auto projected = project_gaussians(gs, f.T_C_W, f.fx, f.fy, f.cx, f.cy, W, H, support,
                                                 mc.max_depth_m, steps);
        view.candidates.resize(view.probes.size());
        for (size_t pi = 0; pi < view.probes.size(); ++pi) {
            const double u = view.probes[pi].u;
            const double v = view.probes[pi].v;
            for (const auto &pg : projected) {
                const double dx = u - pg.uc;
                const double dy = v - pg.vc;
                if (dx * dx + dy * dy <= pg.r2) view.candidates[pi].push_back(static_cast<uint32_t>(pg.gi));
            }
        }
        views.push_back(std::move(view));
    }
    return views;
}

// 纹理由光度驱动，几何由深度和法向一致性驱动，α 接收两类梯度。
// 避免纹理与平面偏移退化耦合；局部模式仅更新 revisit_coverage>0 的高斯，全局模式额外做 2-DoF 法向更新。
size_t optimize_impl(GaussianSurfaceMap &map,
                     const std::unordered_map<uint64_t, size_t> &index_by_sid,
                     const std::vector<ObservationFrameRecord> &frames, size_t steps,
                     const GaussianOptimizeConfig &oc, bool global,
                     const GaussianSurfaceMap::Checkpoint &checkpoint) {
    auto &gs = map.mutable_gaussians();
    const auto &mc = map.config();
    if (steps == 0 || gs.empty() || frames.empty()) return 0;
    const auto views = build_opt_views(frames, gs, index_by_sid, oc, mc, steps);
    if (views.empty()) return 0;
    const size_t N = gs.size();
    std::vector<uint8_t> mask(N, 0);
    size_t updated = 0;
    for (size_t i = 0; i < N; ++i) {
        mask[i] = (global || gs[i].revisit_coverage > 0) ? 1 : 0;
        updated += mask[i];
    }
    if (updated == 0) return 0;
    std::vector<uint32_t> hits(N, 0);
    std::vector<double> galpha(N, 0.0), gs1(N, 0.0), gs2(N, 0.0), goff(N, 0.0);
    std::vector<std::array<double, 2>> gtheta(N, std::array<double, 2>{0.0, 0.0});
    std::vector<std::array<double, kGaussianTexturePixels>> gtex(N);
    std::vector<std::array<double, 2>> s0(N);
    std::vector<double> a0(N);
    for (size_t i = 0; i < N; ++i) { s0[i] = {gs[i].s1, gs[i].s2}; a0[i] = gs[i].alpha; }
    std::vector<std::pair<uint32_t, uint32_t>> neighbors;
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            if ((gs[i].center_W - gs[j].center_W).norm() < 1.0 && gs[i].normal_W.dot(gs[j].normal_W) > 0.7) {
                neighbors.emplace_back(static_cast<uint32_t>(i), static_cast<uint32_t>(j));
            }
        }
    }
    std::vector<gaussian_detail::RayHit> hits_buf;
    hits_buf.reserve(48);
    constexpr int S = kGaussianTextureSide;
    for (size_t step = 0; step < steps; ++step) {
        std::fill(hits.begin(), hits.end(), 0);
        std::fill(galpha.begin(), galpha.end(), 0.0);
        std::fill(gs1.begin(), gs1.end(), 0.0);
        std::fill(gs2.begin(), gs2.end(), 0.0);
        std::fill(goff.begin(), goff.end(), 0.0);
        std::fill(gtheta.begin(), gtheta.end(), std::array<double, 2>{0.0, 0.0});
        for (auto &gt : gtex) gt.fill(0.0);
        for (const auto &view : views) {
            const double exp_a = view.exposure_a;
            const double exp_b = view.exposure_b;
            for (size_t pi = 0; pi < view.probes.size(); ++pi) {
                const auto &probe = view.probes[pi];
                const Eigen::Vector3d d_W = probe.d;
                const double d_norm = d_W.norm();
                hits_buf.clear();
                for (uint32_t gi : view.candidates[pi]) {
                    gaussian_detail::intersect(hits_buf, gs[gi], gi, probe.o, d_W, d_norm, mc, false);
                }
                if (hits_buf.empty()) continue;
                std::sort(hits_buf.begin(), hits_buf.end());
                const size_t hn = hits_buf.size();
                std::vector<double> T_before(hn), a_arr(hn), w_arr(hn), tex_arr(hn);
                gaussian_detail::Composite ray;
                Eigen::Vector3d Nsum = Eigen::Vector3d::Zero();
                for (size_t k = 0; k < hn; ++k) {
                    const auto &h = hits_buf[k];
                    const auto &g = gs[h.gi];
                    T_before[k] = ray.transmittance;
                    a_arr[k] = clampd(g.alpha * h.g, 0.0, 1.0);
                    tex_arr[k] = sample_texture(g, h.u, h.v, mc.texture_extent_sigma).value(g);
                    w_arr[k] = ray.add(a_arr[k], tex_arr[k], h.t);
                    Nsum += w_arr[k] * g.normal_W;
                }
                const double W = ray.coverage;
                if (W < kGaussianMinHitCoverage) continue;
                const double Cmean = ray.color / W;
                const double D = ray.depth / W;
                const Eigen::Vector3d Nmean = Nsum / W;
                const double gC = oc.photo_weight * (exp_a * Cmean + exp_b - probe.gt_i) * exp_a;
                const double gD = probe.gt_d > 0.0 ? oc.depth_weight * (D - probe.gt_d) : 0.0;
                Eigen::Vector3d gN = Eigen::Vector3d::Zero();
                if (global && probe.gt_n.norm() > 0.5) {
                    const double dot = Nmean.dot(probe.gt_n);
                    const double sign = dot >= 0.0 ? 1.0 : -1.0;
                    gN = -oc.normal_weight * sign * probe.gt_n;
                }
                const bool has_geom = gD != 0.0 || gN.squaredNorm() > 0.0;
                double gTp = 0.0, gTg = 0.0;
                for (size_t k = hn; k-- > 0;) {
                    const auto &h = hits_buf[k];
                    const auto &g = gs[h.gi];
                    const double w_j = w_arr[k];
                    const double T_j = T_before[k];
                    const double a_j = a_arr[k];
                    const double ag = g.alpha * h.g;
                    const double dL_dw_p = gC * (tex_arr[k] - Cmean) / W;
                    const double dL_da_p = (dL_dw_p - gTp) * T_j;
                    gTp = dL_dw_p * a_j + gTp * (1.0 - a_j);
                    double dL_da_g = 0.0;
                    if (has_geom) {
                        const double dL_dw_g = (gD * (h.t - D) + gN.dot(g.normal_W - Nmean)) / W;
                        dL_da_g = (dL_dw_g - gTg) * T_j;
                        gTg = dL_dw_g * a_j + gTg * (1.0 - a_j);
                    }
                    if (mask[h.gi] == 0) continue;
                    const bool unsat = ag > 0.0 && ag < 1.0;
                    if (w_j > 0.0) {
                        ++hits[h.gi];
                        const auto sample = sample_texture(g, h.u, h.v, mc.texture_extent_sigma);
                        const double gc = gC * w_j / W;
                        for (size_t i = 0; i < sample.indices.size(); ++i) {
                            gtex[h.gi][sample.indices[i]] += gc * sample.weights[i];
                        }
                    }
                    if (unsat) galpha[h.gi] += (dL_da_p + dL_da_g) * h.g;
                    if (!has_geom || w_j <= 0.0) continue;
                    const double s1 = g.s1, s2 = g.s2;
                    const double dL_dg_g = unsat ? dL_da_g * g.alpha : 0.0;
                    const double gU = dL_dg_g * (h.g * (-h.u / (s1 * s1)));
                    const double gV = dL_dg_g * (h.g * (-h.v / (s2 * s2)));
                    goff[h.gi] += gU * (d_W.dot(g.axis_u_W) / h.denom) + gV * (d_W.dot(g.axis_v_W) / h.denom) +
                                   (gD * w_j / W) / h.denom;
                    gs1[h.gi] += dL_dg_g * (h.g * (h.u * h.u / (s1 * s1 * s1)));
                    gs2[h.gi] += dL_dg_g * (h.g * (h.v * h.v / (s2 * s2 * s2)));
                    if (global && oc.optimize_normals) {
                        const Eigen::Vector3d Q = g.plane_center() - probe.o;
                        const double nQ = g.normal_W.dot(Q);
                        const Eigen::Vector3d basis[2] = {g.axis_u_W, g.axis_v_W};
                        for (int kk = 0; kk < 2; ++kk) {
                            const double dt = (basis[kk].dot(Q) * h.denom - nQ * basis[kk].dot(d_W)) /
                                              (h.denom * h.denom);
                            const double du = dt * d_W.dot(g.axis_u_W) - (kk == 0 ? g.offset_m : 0.0);
                            const double dv = dt * d_W.dot(g.axis_v_W) - (kk == 1 ? g.offset_m : 0.0);
                            gtheta[h.gi][kk] += gU * du + gV * dv + (gD * w_j / W) * dt +
                                                (w_j / W) * gN.dot(basis[kk]);
                        }
                    }
                }
            }
        }
        std::vector<std::array<double, 2>> dtheta(N, std::array<double, 2>{0.0, 0.0});
        for (size_t i = 0; i < N; ++i) {
            if (mask[i] == 0) continue;
            const double inv = 1.0 / static_cast<double>(std::max<uint32_t>(1, hits[i]));
            for (size_t k = 0; k < kGaussianTexturePixels; ++k) gtex[i][k] *= inv;
            galpha[i] *= inv;
            gs1[i] *= inv;
            gs2[i] *= inv;
            goff[i] *= inv;
            for (int kk = 0; kk < 2; ++kk) gtheta[i][kk] *= inv;
            galpha[i] += oc.alpha_prior * (gs[i].alpha - a0[i]);
            goff[i] += oc.offset_prior * gs[i].offset_m;
            gs1[i] += oc.scale_prior * (gs[i].s1 - s0[i][0]);
            gs2[i] += oc.scale_prior * (gs[i].s2 - s0[i][1]);
            for (int ty = 0; ty < S; ++ty) {
                for (int tx_i = 0; tx_i < S; ++tx_i) {
                    const size_t k = static_cast<size_t>(ty) * S + tx_i;
                    const double cur = gs[i].texture[k];
                    double lap = 0.0;
                    if (tx_i > 0) lap += cur - gs[i].texture[k - 1];
                    if (tx_i + 1 < S) lap += cur - gs[i].texture[k + 1];
                    if (ty > 0) lap += cur - gs[i].texture[k - S];
                    if (ty + 1 < S) lap += cur - gs[i].texture[k + S];
                    gtex[i][k] += oc.texture_tv * lap;
                }
            }
        }
        for (const auto &[a, b] : neighbors) {
            const double diff = gs[a].offset_m - gs[b].offset_m;
            if (mask[a] != 0) goff[a] += 2.0 * oc.normal_smoothness * diff;
            if (mask[b] != 0) goff[b] -= 2.0 * oc.normal_smoothness * diff;
            if (global && oc.optimize_normals) {
                const Eigen::Vector3d na = gs[a].normal_W;
                const Eigen::Vector3d nb = gs[b].normal_W;
                if (mask[a] != 0) {
                    dtheta[a][0] += oc.normal_smoothness * (-nb.dot(gs[a].axis_u_W));
                    dtheta[a][1] += oc.normal_smoothness * (-nb.dot(gs[a].axis_v_W));
                }
                if (mask[b] != 0) {
                    dtheta[b][0] += oc.normal_smoothness * (-na.dot(gs[b].axis_u_W));
                    dtheta[b][1] += oc.normal_smoothness * (-na.dot(gs[b].axis_v_W));
                }
            }
        }
        const double lr_mult = global ? std::pow(oc.global_lr_decay, static_cast<double>(step)) : 1.0;
        for (size_t i = 0; i < N; ++i) {
            if (mask[i] == 0) continue;
            auto &g = gs[i];
            if (global && oc.optimize_normals) {
                const double th0 = clampd(-oc.normal_lr * lr_mult * (gtheta[i][0] + dtheta[i][0]), -0.0001, 0.0001);
                const double th1 = clampd(-oc.normal_lr * lr_mult * (gtheta[i][1] + dtheta[i][1]), -0.0001, 0.0001);
                if (std::abs(th0) + std::abs(th1) > 1e-12) {
                    Eigen::Vector3d n_new = (g.normal_W + th0 * g.axis_u_W + th1 * g.axis_v_W).normalized();
                    Eigen::Vector3d u1_new = g.axis_u_W - th0 * g.normal_W;
                    u1_new -= n_new * u1_new.dot(n_new);
                    u1_new.normalize();
                    Eigen::Vector3d u2_new = n_new.cross(u1_new).normalized();
                    g.normal_W = n_new;
                    g.axis_u_W = u1_new;
                    g.axis_v_W = u2_new;
                }
            }
            g.offset_m = clampd(g.offset_m + clampd(-oc.offset_lr * lr_mult * goff[i], -kGeometryStepLimit, kGeometryStepLimit), -0.05, 0.05);
            g.s1 = clampd(g.s1 + clampd(-oc.scale_lr * lr_mult * gs1[i], -kGeometryStepLimit, kGeometryStepLimit), mc.s_min_m, mc.s_max_m);
            g.s2 = clampd(g.s2 + clampd(-oc.scale_lr * lr_mult * gs2[i], -kGeometryStepLimit, kGeometryStepLimit), mc.s_min_m, mc.s_max_m);
            const double alpha_lo = std::max(mc.alpha_min, a0[i] - oc.alpha_delta_limit);
            const double alpha_hi = std::min(mc.alpha_max, a0[i] + oc.alpha_delta_limit);
            g.alpha = clampd(g.alpha + clampd(-oc.alpha_lr * lr_mult * galpha[i], -0.005, 0.005), alpha_lo, alpha_hi);
            for (size_t k = 0; k < kGaussianTexturePixels; ++k) {
                g.texture[k] = static_cast<float>(clampd(g.texture[k] + clampd(-oc.texture_lr * lr_mult * gtex[i][k], -4.0, 4.0), 0.0, 255.0));
            }
            gaussian_detail::update_covariance(g, mc);
        }
        if (checkpoint) checkpoint(step + 1, map);
    }
    return updated;
}
} // 匿名命名空间

size_t GaussianSurfaceMap::optimize_local(const std::vector<ObservationFrameRecord> &revisit_frames,
                                         size_t steps, const GaussianOptimizeConfig &config,
                                         const Checkpoint &checkpoint) {
    return optimize_impl(*this, index_by_surface_id_, revisit_frames, steps, config, false, checkpoint);
}

size_t GaussianSurfaceMap::optimize_global(const std::vector<ObservationFrameRecord> &training_frames,
                                          size_t steps, const GaussianOptimizeConfig &config) {
    return optimize_impl(*this, index_by_surface_id_, training_frames, steps, config, true, {});
}


} // 命名空间 embodied_navigation::unified_map
