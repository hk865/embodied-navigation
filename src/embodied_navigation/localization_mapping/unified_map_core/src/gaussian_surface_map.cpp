#include "embodied_navigation/unified_map_core/gaussian_surface_map.hpp"
#include "gaussian_surface_helpers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace embodied_navigation::unified_map {
namespace {

using gaussian_detail::clampd;
using gaussian_detail::project_gaussians;
using gaussian_detail::sample_texture;

constexpr double kProbabilityFloor = 1e-12;
constexpr uint16_t kNoSemanticClass = 0xFFFFu;

// Logistic 函数：由占据对数几率导出不透明度 α。
double sigmoid(double x) noexcept {
    if (x >= 0.0) return 1.0 / (1.0 + std::exp(-x));
    const double e = std::exp(x);
    return e / (1.0 + e);
}

// 由平均 Cluster10d 二阶矩构造切向主轴、主半轴、薄片厚度与正定协方差，并导出 α=σ(ℓ_occ)。
bool build_gaussian_geometry(uint64_t surface_id, const Cluster10d &agg, double occupancy_log_odds,
                             const GaussianMapConfig &cfg, GaussianSurface &out) {
    const auto geometry = agg.eigen_geometry(cfg.min_support_points);
    if (!geometry.valid) return false;
    GaussianSurface g;
    g.surface_id = surface_id;
    g.center_W = geometry.centroid;
    g.normal_W = geometry.normal;
    g.axis_u_W = geometry.major_axis;
    g.axis_v_W = g.normal_W.cross(g.axis_u_W).normalized();
    const auto &ev = geometry.eigenvalues_asc;
    g.s1 = clampd(std::sqrt(ev(2)), cfg.s_min_m, cfg.s_max_m);
    g.s2 = clampd(std::sqrt(ev(1)), cfg.s_min_m, cfg.s_max_m);
    g.epsilon = std::sqrt(ev(0));
    gaussian_detail::update_covariance(g, cfg);
    g.alpha = clampd(sigmoid(occupancy_log_odds), cfg.alpha_min, cfg.alpha_max);
    g.base_color = cfg.default_intensity;
    g.texture.fill(static_cast<float>(cfg.default_intensity));
    out = g;
    return true;
}

// 曝光归一化视觉块的双线性切平面反投影采样：把各视角 8x8 块投到规范纹理坐标并累加平均。
void initialize_texture(GaussianSurface &g, const std::vector<VisualPatchObservation> &patches,
                        const GaussianMapConfig &cfg) {
    constexpr int S = kGaussianTextureSide;
    std::array<double, kGaussianTexturePixels> acc{};
    std::array<double, kGaussianTexturePixels> wacc{};
    std::array<bool, kGaussianTexturePixels> filled{};
    double color_sum = 0.0;
    size_t color_count = 0;
    const Eigen::Vector3d center = g.center_W;
    for (const auto &p : patches) {
        const int side = p.patch_side;
        if (side <= 0 || p.ref_patch.size() != static_cast<size_t>(side) * side) continue;
        if (!p.T_C_W.matrix().allFinite() || !p.point_W.allFinite() || !(p.fx > 1e-6) ||
            !(p.fy > 1e-6) || !std::isfinite(p.exposure_a) || std::abs(p.exposure_a) < 1e-6) {
            continue;
        }
        const Eigen::Matrix3d R_wc = p.T_C_W.linear().transpose();
        const Eigen::Vector3d origin = -R_wc * p.T_C_W.translation();
        const double half = 0.5 * static_cast<double>(side - 1);
        for (int py = 0; py < side; ++py) {
            for (int px = 0; px < side; ++px) {
                const double raw = p.ref_patch[static_cast<size_t>(py) * side + px];
                if (!std::isfinite(raw)) continue;
                const Eigen::Vector3d d_C((p.uv_px.x() + px - half - p.cx) / p.fx,
                                          (p.uv_px.y() + py - half - p.cy) / p.fy, 1.0);
                const Eigen::Vector3d d_W = R_wc * d_C;
                const double denom = g.normal_W.dot(d_W);
                if (std::abs(denom) < 1e-5) continue;
                const double t = g.normal_W.dot(center - origin) / denom;
                if (!(t > 0.05) || !std::isfinite(t)) continue;
                const Eigen::Vector3d rel = origin + t * d_W - center;
                const double u = rel.dot(g.axis_u_W);
                const double v = rel.dot(g.axis_v_W);
                const double gx = u / (g.s1 * cfg.texture_extent_sigma);
                const double gy = v / (g.s2 * cfg.texture_extent_sigma);
                if (std::abs(gx) > 1.02 || std::abs(gy) > 1.02) continue;
                const double fx = (gx * 0.5 + 0.5) * (S - 1);
                const double fy = (gy * 0.5 + 0.5) * (S - 1);
                const int x0 = static_cast<int>(std::floor(fx));
                const int y0 = static_cast<int>(std::floor(fy));
                const double wx = fx - x0;
                const double wy = fy - y0;
                const double normalized = clampd((raw - p.exposure_b) / p.exposure_a, 0.0, 255.0);
                const auto splat = [&](int xx, int yy, double w) {
                    if (xx < 0 || xx >= S || yy < 0 || yy >= S || w <= 0.0) return;
                    const size_t k = static_cast<size_t>(yy) * S + xx;
                    acc[k] += w * normalized;
                    wacc[k] += w;
                    filled[k] = true;
                };
                splat(x0, y0, (1.0 - wx) * (1.0 - wy));
                splat(x0 + 1, y0, wx * (1.0 - wy));
                splat(x0, y0 + 1, (1.0 - wx) * wy);
                splat(x0 + 1, y0 + 1, wx * wy);
                color_sum += normalized;
                ++color_count;
            }
        }
    }
    g.patch_count = static_cast<uint32_t>(patches.size());
    if (color_count == 0) {
        g.base_color = cfg.default_intensity;
        g.texture.fill(static_cast<float>(cfg.default_intensity));
        g.has_texture = false;
        return;
    }
    g.base_color = color_sum / static_cast<double>(color_count);
    for (size_t k = 0; k < kGaussianTexturePixels; ++k) {
        g.texture[k] = filled[k] ? static_cast<float>(acc[k] / wacc[k])
                                 : static_cast<float>(g.base_color);
    }
    // 对未被任何视觉块覆盖的纹素用已填充邻居做两轮扩散，避免大片常量色块。
    for (int pass = 0; pass < 2; ++pass) {
        auto next_filled = filled;
        auto next_tex = g.texture;
        for (int y = 0; y < S; ++y) {
            for (int x = 0; x < S; ++x) {
                const size_t k = static_cast<size_t>(y) * S + x;
                if (filled[k]) continue;
                double sum = 0.0;
                int count = 0;
                const auto take = [&](int xx, int yy) {
                    if (xx < 0 || xx >= S || yy < 0 || yy >= S) return;
                    const size_t nk = static_cast<size_t>(yy) * S + xx;
                    if (!filled[nk]) return;
                    sum += g.texture[nk];
                    ++count;
                };
                take(x - 1, y);
                take(x + 1, y);
                take(x, y - 1);
                take(x, y + 1);
                if (count > 0) {
                    next_tex[k] = static_cast<float>(sum / count);
                    next_filled[k] = true;
                }
            }
        }
        filled = next_filled;
        g.texture = next_tex;
    }
    g.has_texture = true;
}

// 以剩余质量表示未知类，已知类别仅输出有观测历史的项。未知类获胜时保持无标签。
void project_semantic(GaussianRenderResult &out, size_t pixel, size_t classes, const double *probs) {
    double best = 0.0, known = 0.0;
    uint16_t top = kNoSemanticClass;
    for (size_t c = 0; c < classes; ++c) {
        out.semantic_prob[pixel * classes + c] = static_cast<float>(probs[c]);
        known += probs[c];
        if (probs[c] > best) {
            best = probs[c];
            top = static_cast<uint16_t>(c);
        }
    }
    if (best >= 1.0 - known) out.semantic_top1[pixel] = top;
}

} // 匿名命名空间

const char *recon_method_name(ReconMethod method) noexcept {
    switch (method) {
    case ReconMethod::SurfelDirect0: return "SurfelDirect0";
    case ReconMethod::GaussianInit0: return "GaussianInit0";
    case ReconMethod::GaussianOpt1: return "GaussianOpt1";
    case ReconMethod::GaussianOpt5: return "GaussianOpt5";
    case ReconMethod::GaussianOpt20: return "GaussianOpt20";
    case ReconMethod::OfflineGlobal2DGS: return "OfflineGlobal2DGS";
    }
    return "Unknown";
}

std::vector<ReconMethod> all_recon_methods() {
    return {ReconMethod::SurfelDirect0, ReconMethod::GaussianInit0, ReconMethod::GaussianOpt1,
            ReconMethod::GaussianOpt5, ReconMethod::GaussianOpt20, ReconMethod::OfflineGlobal2DGS};
}

GaussianSurfaceMap::GaussianSurfaceMap(GaussianMapConfig config) : config_(config) {}

size_t GaussianSurfaceMap::build_from_ledger(
    const UnifiedSurfaceLedger &ledger,
    const std::unordered_map<uint64_t, Eigen::Isometry3d> &keyframe_poses_W_I) {
    gaussians_.clear();
    index_by_surface_id_.clear();
    const auto surfaces = ledger.map().list_surfaces();
    for (const auto &listed : surfaces) {
        FusedSurfaceEstimate est;
        // 有效态以台账 lookup 为准：显式退役表面须即时按 Archived 排除。
        if (!ledger.lookup_surface(listed.surface_id, est)) continue;
        if (!est.plane_valid || est.needs_split) continue;
        if (est.state == LifecycleState::Disputed || est.state == LifecycleState::Archived) continue;
        Cluster10d agg;
        for (const auto &[kf_id, pose] : keyframe_poses_W_I) {
            const auto cluster = ledger.map().get_raw_cluster(est.surface_id, kf_id);
            if (cluster) agg.merge(cluster->transformed(pose));
        }
        GaussianSurface g;
        if (!build_gaussian_geometry(est.surface_id, agg, est.occupancy_log_odds, config_, g)) continue;
        const auto patches = ledger.visual_observations_for_surface(est.surface_id);
        initialize_texture(g, patches, config_);
        index_by_surface_id_[g.surface_id] = gaussians_.size();
        gaussians_.push_back(std::move(g));
    }
    return gaussians_.size();
}

size_t GaussianSurfaceMap::mark_revisit_coverage(
    const std::vector<ObservationFrameRecord> &revisit_frames) {
    for (auto &g : gaussians_) g.revisit_coverage = 0;
    for (const auto &frame : revisit_frames) {
        std::unordered_set<uint64_t> ids;
        if (frame.map_lidar_admitted) {
            for (const auto &p : frame.lidar_points) if (p.is_static && p.surface_id != 0) ids.insert(p.surface_id);
        }
        for (const auto &p : frame.visual_patches) if (p.surface_id != 0) ids.insert(p.surface_id);
        for (const auto &[sid, ev] : frame.semantic_updates) {
            if (sid != 0 && ev.hits) ids.insert(sid);
        }
        for (uint64_t sid : ids) {
            const auto it = index_by_surface_id_.find(sid);
            if (it != index_by_surface_id_.end()) ++gaussians_[it->second].revisit_coverage;
        }
    }
    size_t marked = 0;
    for (const auto &g : gaussians_) if (g.revisit_coverage > 0) ++marked;
    return marked;
}

size_t GaussianSurfaceMap::memory_bytes() const noexcept {
    return gaussians_.size() * (sizeof(GaussianSurface) + sizeof(uint64_t) + sizeof(size_t));
}

void GaussianSurfaceMap::apply_frame_semantics(
    const std::vector<std::pair<uint64_t, SemanticEvidence>> &updates) {
    // 一帧对应一次捕获。按类别合并重复证据，再把缺类和未知质量按 Python 的语义后验规则计入。
    struct Capture {
        std::array<double, kMaxGaussianSemanticClasses> sums{}, weights{};
        double hits = 0.0;
        size_t entries = 0;
    };
    std::unordered_map<uint64_t, Capture> grouped;
    for (const auto &[sid, ev] : updates) {
        if (!sid || !ev.hits) continue;
        if (ev.class_id >= kMaxGaussianSemanticClasses) throw std::invalid_argument("类别编号超出高斯表容量");
        auto &capture = grouped[sid];
        capture.sums[ev.class_id] += ev.hits * std::exp(std::min(0.0, double(ev.log_prob)));
        capture.weights[ev.class_id] += ev.hits;
        capture.hits += ev.hits;
        ++capture.entries;
    }
    for (auto &[sid, capture] : grouped) {
        const auto it = index_by_surface_id_.find(sid);
        if (it == index_by_surface_id_.end()) continue;
        auto &g = gaussians_[it->second];
        const double beta = capture.hits / capture.entries;
        double total = 0.0;
        for (size_t c = 0; c < kMaxGaussianSemanticClasses; ++c) {
            if (!capture.weights[c]) continue;
            g.observed_classes |= 1u << c;
            capture.sums[c] /= capture.weights[c];
            total += capture.sums[c];
        }
        for (size_t c = 0; c < kMaxGaussianSemanticClasses; ++c) {
            const double p = capture.sums[c] / std::max(1.0, total);
            g.semantic_logits[c] += static_cast<float>(beta * std::log(std::max(kProbabilityFloor, p)));
        }
        g.unknown_logit += static_cast<float>(beta * std::log(std::max(kProbabilityFloor, 1.0 - total)));
        g.semantic_hits += static_cast<uint64_t>(std::round(beta));
        g.semantic_valid = true;
    }
}

std::array<float, kMaxGaussianSemanticClasses> GaussianSurfaceMap::semantic_posterior(
    uint64_t surface_id) const {
    std::array<float, kMaxGaussianSemanticClasses> out{};
    const auto it = index_by_surface_id_.find(surface_id);
    if (it == index_by_surface_id_.end()) return out;
    const auto &g = gaussians_[it->second];
    double peak = g.unknown_logit;
    for (size_t c = 0; c < out.size(); ++c) {
        if (g.observed_classes & (1u << c)) peak = std::max(peak, double(g.semantic_logits[c]));
    }
    double sum = std::exp(g.unknown_logit - peak);
    for (size_t c = 0; c < out.size(); ++c) {
        if (!(g.observed_classes & (1u << c))) continue;
        out[c] = static_cast<float>(std::exp(g.semantic_logits[c] - peak));
        sum += out[c];
    }
    for (auto &p : out) p = static_cast<float>(p / sum);
    return out;
}

GaussianRenderResult GaussianSurfaceMap::render(const GaussianRenderConfig &render_config,
                                               const Eigen::Isometry3d &T_C_W, double fx, double fy,
                                               double cx, double cy, int width, int height) const {
    GaussianRenderResult out;
    out.width = width;
    out.height = height;
    if (width <= 0 || height <= 0) return out;
    if (render_config.num_semantic_classes > kMaxGaussianSemanticClasses) {
        throw std::invalid_argument("渲染请求的语义类别数超出高斯表容量");
    }
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    out.intensity.assign(pixels, 0.0f);
    out.depth.assign(pixels, 0.0f);
    out.coverage.assign(pixels, 0.0f);
    const size_t classes = render_config.num_semantic_classes;
    if (classes > 0) {
        out.semantic_top1.assign(pixels, kNoSemanticClass);
        out.semantic_prob.assign(pixels * classes, 0.0f);
    }
    if (!(fx > 0.0) || !(fy > 0.0) || gaussians_.empty() || !T_C_W.matrix().allFinite()) return out;
    const Eigen::Matrix3d R_cw = T_C_W.linear();
    const Eigen::Matrix3d R_wc = R_cw.transpose();
    const Eigen::Vector3d origin = -R_wc * T_C_W.translation();
    const double support = render_config.hard_surfel
                               ? render_config.surfel_extent_sigma
                               : gaussian_detail::support_radius(render_config.kernel_cutoff);
    const auto candidates = project_gaussians(gaussians_, T_C_W, fx, fy, cx, cy, width, height,
                                              support, render_config.max_depth_m);
    std::vector<std::array<float, kMaxGaussianSemanticClasses>> posteriors;
    if (classes > 0) {
        posteriors.resize(gaussians_.size());
        for (size_t i = 0; i < gaussians_.size(); ++i) {
            posteriors[i] = semantic_posterior(gaussians_[i].surface_id);
        }
    }
    std::vector<gaussian_detail::RayHit> hits;
    hits.reserve(48);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t p = static_cast<size_t>(y) * width + x;
            const Eigen::Vector3d d_C((x - cx) / fx, (y - cy) / fy, 1.0);
            const Eigen::Vector3d d_W = R_wc * d_C;
            const double d_norm = d_W.norm();
            if (!(d_norm > 1e-9)) continue;
            hits.clear();
            for (const auto &pg : candidates) {
                const double dx = x - pg.uc;
                const double dy = y - pg.vc;
                if (dx * dx + dy * dy > pg.r2) continue;
                gaussian_detail::intersect(hits, gaussians_[pg.gi], pg.gi, origin, d_W, d_norm,
                                           render_config, render_config.hard_surfel);
            }
            if (hits.empty()) continue;
            if (render_config.hard_surfel) {
                size_t best = 0;
                for (size_t i = 1; i < hits.size(); ++i) if (hits[i].t < hits[best].t) best = i;
                const auto &h = hits[best];
                const auto &g = gaussians_[h.gi];
                out.intensity[p] = static_cast<float>(sample_texture(g, h.u, h.v, render_config.texture_extent_sigma).value(g));
                out.depth[p] = static_cast<float>(h.t);
                out.coverage[p] = 1.0f;
                ++out.hit_pixels;
                if (classes > 0 && g.semantic_valid) {
                    double sem[kMaxGaussianSemanticClasses]{};
                    std::copy_n(posteriors[h.gi].begin(), classes, sem);
                    project_semantic(out, p, classes, sem);
                }
                continue;
            }
            std::sort(hits.begin(), hits.end());
            gaussian_detail::Composite ray;
            double sem[kMaxGaussianSemanticClasses]{};
            for (const auto &h : hits) {
                const auto &g = gaussians_[h.gi];
                const double opacity = clampd(g.alpha * h.g, 0.0, 1.0);
                const auto sample = sample_texture(g, h.u, h.v, render_config.texture_extent_sigma);
                const double w = ray.add(opacity, sample.value(g), h.t);
                if (classes > 0 && g.semantic_valid) {
                    for (size_t c = 0; c < classes; ++c) sem[c] += w * posteriors[h.gi][c];
                }
            }
            const double W = ray.coverage;
            if (!(W > 0.0)) continue;
            out.intensity[p] = static_cast<float>(ray.color / W);
            out.coverage[p] = static_cast<float>(W);
            if (W < kGaussianMinHitCoverage) continue;
            out.depth[p] = static_cast<float>(ray.depth / W);
            ++out.hit_pixels;
            if (classes > 0) {
                for (size_t c = 0; c < classes; ++c) sem[c] /= W;
                project_semantic(out, p, classes, sem);
            }
        }
    }
    return out;
}


} // 命名空间 embodied_navigation::unified_map
