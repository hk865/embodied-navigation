#include "embodied_navigation/unified_map_core/gaussian_surface_map.hpp"
#include "gaussian_surface_helpers.hpp"
#include "surface_reprojection.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace embodied_navigation::unified_map {
namespace {

using gaussian_detail::clampd;

double now_ms() noexcept {
    using Clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

// 从旧表面编号中保留槽位，按新世界坐标重编码表面编号。
uint64_t reencode_surface_id(const Eigen::Vector3d &point_W, uint64_t old_id, double voxel_size_m) {
    return detail::encode_surface_id_or_zero(point_W, voxel_size_m, detail::surface_slot_or_default(old_id));
}

} // 匿名命名空间

ObservationFrameRecord rebase_frame_pose(const ObservationFrameRecord &frame,
                                         const Eigen::Isometry3d &T_W_I_ref,
                                         double voxel_size_m) {
    if (!SnapshotMetadata{}.matches_calibration(frame.calibration_revision, frame.rays)) {
        throw std::invalid_argument("参考位姿重基前原始帧标定版本不匹配");
    }
    ObservationFrameRecord out = frame;
    const Eigen::Isometry3d T_W_I_online = frame.T_W_I;
    // T_W_I 为 I→W、T_C_W 为 W→C，故固定外参 T_C_I = T_C_W · T_W_I。
    const Eigen::Isometry3d T_C_I = frame.T_C_W * T_W_I_online;
    out.T_W_I = T_W_I_ref;
    out.T_C_W = T_C_I * T_W_I_ref.inverse();
    // 只有语义和退役记录没有三维落点，重用同帧支撑质心，缺失时使用原体素中心。
    if (!frame.semantic_updates.empty() || !frame.retired_surface_ids.empty()) {
        const Eigen::Isometry3d delta = T_W_I_ref * T_W_I_online.inverse();
        std::unordered_map<uint64_t, detail::SupportCentroidAccumulator> support;
        const auto add = [&](uint64_t sid, const Eigen::Vector3d &point) {
            if (!sid || !point.allFinite()) return;
            auto &entry = support[sid];
            entry.sum += point;
            ++entry.count;
        };
        for (const auto &p : frame.lidar_points) if (p.is_static) add(p.surface_id, p.point_W);
        for (const auto &p : frame.visual_patches) add(p.surface_id, p.point_W);
        const auto rebase_id = [&](uint64_t &sid) {
            sid = detail::transform_surface_id_to_reference(sid, delta, voxel_size_m, &support);
        };
        for (auto &ev : out.semantic_updates) rebase_id(ev.first);
        for (auto &sid : out.retired_surface_ids) rebase_id(sid);
    }
    for (auto &p : out.lidar_points) {
        if (!p.point_I.allFinite()) continue;
        p.point_W = T_W_I_ref * p.point_I;
        p.surface_id = reencode_surface_id(p.point_W, p.surface_id, voxel_size_m);
    }
    // 自由射线需按参考位姿重做 DDA 关联；本重基只保留命中射线并重编码，避免旧体素 ID 误扣权。
    std::vector<RawRayEvidence> kept_rays;
    kept_rays.reserve(out.rays.size());
    for (const auto &ray : out.rays) {
        if (!ray.is_hit) continue;
        RawRayEvidence rebased = ray;
        if (rebased.hit_point_I.allFinite()) {
            rebased.surface_id = reencode_surface_id(T_W_I_ref * rebased.hit_point_I, rebased.surface_id, voxel_size_m);
        }
        kept_rays.push_back(std::move(rebased));
    }
    out.rays = std::move(kept_rays);
    for (auto &patch : out.visual_patches) {
        if (!patch.point_W.allFinite()) continue;
        const Eigen::Vector3d p_local = T_W_I_online.inverse() * patch.point_W;
        patch.point_W = T_W_I_ref * p_local;
        patch.normal_W = T_W_I_ref.linear() * (T_W_I_online.linear().transpose() * patch.normal_W);
        patch.T_C_W = out.T_C_W;
        patch.surface_id = reencode_surface_id(patch.point_W, patch.surface_id, voxel_size_m);
    }
    return out;
}

GaussianBenchmarkInput build_real_benchmark_input(const std::vector<ObservationFrameRecord> &window_frames,
                                                  size_t base_frame_count, size_t heldout_view_count,
                                                  size_t revisit_frame_count, double voxel_size_m,
                                                  const std::string &name) {
    if (!(voxel_size_m > 0.0)) throw std::runtime_error("voxel_size_m 必须为正数");
    if (!base_frame_count || base_frame_count >= window_frames.size() || !heldout_view_count || !revisit_frame_count) {
        throw std::runtime_error("六档对照需要非空的建图、重访与留出帧");
    }
    GaussianBenchmarkInput input;
    input.name = name;
    input.base_frames.assign(window_frames.begin(), window_frames.begin() + base_frame_count);
    // 两个位姿分支按同一时间顺序取样。只依赖相机可用性，不用留出帧的点云、纹理或类别筛选训练帧。
    for (size_t i = base_frame_count; i < window_frames.size(); ++i) {
        const auto &f = window_frames[i];
        if (!f.has_camera || !f.heldout_gray_image.valid() || !(f.fx > 0.0 && f.fy > 0.0) ||
            !f.T_C_W.matrix().allFinite()) continue;
        if (input.revisit_frames.size() < revisit_frame_count) {
            input.revisit_frames.push_back(f);
            continue;
        }
        auto &view = input.heldout_views.emplace_back();
        view.frame = f;
        view.frame.visual_patches.clear();
        view.frame.rays.clear();
        view.frame.semantic_updates.clear();
        view.frame.retired_surface_ids.clear();
        if (input.heldout_views.size() == heldout_view_count) break;
    }
    if (input.heldout_views.size() != heldout_view_count) {
        throw std::runtime_error("窗口内有效相机帧不足，无法满足指定重访和留出数量");
    }
    for (const auto *frames : {&input.base_frames, &input.revisit_frames}) {
        for (const auto &frame : *frames) {
            for (const auto &[sid, ev] : frame.semantic_updates) {
                if (sid && ev.hits) input.semantic_classes = std::max(input.semantic_classes, size_t(ev.class_id) + 1);
            }
        }
    }
    return input;
}

namespace {

std::vector<uint8_t> hit_mask(const GaussianRenderResult &r) {
    const size_t n = static_cast<size_t>(r.width) * r.height;
    std::vector<uint8_t> m(n, 0);
    for (size_t i = 0; i < n; ++i) m[i] = r.depth[i] > 0.0f ? 1 : 0;
    return m;
}

size_t count_mask(const std::vector<uint8_t> &m) {
    size_t c = 0;
    for (uint8_t v : m) c += v != 0 ? 1 : 0;
    return c;
}

// 交集优先、过小时退化并集的公共评估掩码，保证各方法在同一像素集合上比较。
std::vector<uint8_t> common_mask(const std::vector<const GaussianRenderResult *> &renders, bool &union_fallback) {
    const size_t n = static_cast<size_t>(renders[0]->width) * renders[0]->height;
    std::vector<uint8_t> inter(n, 1), uni(n, 0);
    for (const auto *r : renders) {
        for (size_t i = 0; i < n; ++i) {
            const uint8_t h = r->depth[i] > 0.0f ? 1 : 0;
            inter[i] &= h;
            uni[i] |= h;
        }
    }
    union_fallback = false;
    if (count_mask(inter) >= 64) return inter;
    union_fallback = true;
    return uni;
}

double psnr_from(double sse, size_t pixels) {
    if (pixels == 0) return 0.0;
    const double mse = std::max(1e-9, sse / static_cast<double>(pixels));
    return 10.0 * std::log10(255.0 * 255.0 / mse);
}

void gaussian_blur_11(const std::vector<double> &src, std::vector<double> &dst, int W, int H,
                      const std::array<double, 11> &kernel) {
    const size_t n = static_cast<size_t>(W) * H;
    std::vector<double> tmp(n, 0.0);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            double s = 0.0;
            for (int t = -5; t <= 5; ++t) {
                const int xx = std::min(W - 1, std::max(0, x + t));
                s += kernel[static_cast<size_t>(t + 5)] * src[static_cast<size_t>(y) * W + xx];
            }
            tmp[static_cast<size_t>(y) * W + x] = s;
        }
    }
    dst.assign(n, 0.0);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            double s = 0.0;
            for (int t = -5; t <= 5; ++t) {
                const int yy = std::min(H - 1, std::max(0, y + t));
                s += kernel[static_cast<size_t>(t + 5)] * tmp[static_cast<size_t>(yy) * W + x];
            }
            dst[static_cast<size_t>(y) * W + x] = s;
        }
    }
}

// 标准 SSIM（11x11 高斯窗 σ=1.5、C1/C2 标准常数）；仅在掩码内部统计，过小时退化为全局公式。
double ssim_masked(const std::vector<double> &x, const std::vector<double> &y,
                   const std::vector<uint8_t> &mask, int W, int H, size_t &out_count) {
    std::array<double, 11> kernel{};
    double ksum = 0.0;
    for (int t = -5; t <= 5; ++t) {
        kernel[static_cast<size_t>(t + 5)] = std::exp(-0.5 * (t * t) / (1.5 * 1.5));
        ksum += kernel[static_cast<size_t>(t + 5)];
    }
    for (auto &v : kernel) v /= ksum;
    const size_t n = static_cast<size_t>(W) * H;
    std::vector<double> xw(n), yw(n), ww(n), x2w(n), y2w(n), xyw(n);
    for (size_t i = 0; i < n; ++i) {
        const double w = mask[i] != 0 ? 1.0 : 0.0;
        xw[i] = x[i] * w;
        yw[i] = y[i] * w;
        ww[i] = w;
        x2w[i] = x[i] * x[i] * w;
        y2w[i] = y[i] * y[i] * w;
        xyw[i] = x[i] * y[i] * w;
    }
    std::vector<double> bxw, byw, bww, bx2w, by2w, bxyw;
    gaussian_blur_11(xw, bxw, W, H, kernel);
    gaussian_blur_11(yw, byw, W, H, kernel);
    gaussian_blur_11(ww, bww, W, H, kernel);
    gaussian_blur_11(x2w, bx2w, W, H, kernel);
    gaussian_blur_11(y2w, by2w, W, H, kernel);
    gaussian_blur_11(xyw, bxyw, W, H, kernel);
    const double c1 = (0.01 * 255.0) * (0.01 * 255.0);
    const double c2 = (0.03 * 255.0) * (0.03 * 255.0);
    double total = 0.0;
    size_t cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        if (mask[i] == 0) continue;
        const double bw = bww[i];
        if (bw < 0.98) continue;
        const double mx = bxw[i] / bw;
        const double my = byw[i] / bw;
        const double vx = std::max(0.0, bx2w[i] / bw - mx * mx);
        const double vy = std::max(0.0, by2w[i] / bw - my * my);
        const double cxy = bxyw[i] / bw - mx * my;
        total += ((2.0 * mx * my + c1) * (2.0 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2));
        ++cnt;
    }
    if (cnt >= 32) {
        out_count = cnt;
        return total / static_cast<double>(cnt);
    }
    double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
    size_t m = 0;
    for (size_t i = 0; i < n; ++i) {
        if (mask[i] == 0) continue;
        sx += x[i];
        sy += y[i];
        sxx += x[i] * x[i];
        syy += y[i] * y[i];
        sxy += x[i] * y[i];
        ++m;
    }
    if (m == 0) {
        out_count = 0;
        return 0.0;
    }
    const double mx = sx / static_cast<double>(m), my = sy / static_cast<double>(m);
    const double vx = std::max(0.0, sxx / static_cast<double>(m) - mx * mx);
    const double vy = std::max(0.0, syy / static_cast<double>(m) - my * my);
    const double cxy = sxy / static_cast<double>(m) - mx * my;
    out_count = m;
    return ((2.0 * mx * my + c1) * (2.0 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2));
}

struct PhaseEval {
    double sse_aligned = 0.0;
    double sse_raw = 0.0;
    double ssim_sum = 0.0;
    size_t pixels = 0;
    size_t ssim_pixels = 0;
    size_t views = 0;
};

// 在固定掩码上做逐视角最小二乘曝光对齐，再累计 PSNR 与 SSIM。
void accumulate_phase(const GaussianRenderResult &render, const ObservationFrameRecord &frame,
                      const std::vector<uint8_t> &mask, PhaseEval &acc) {
    const auto &img = frame.heldout_gray_image;
    const int W = render.width;
    const int H = render.height;
    if (!img.valid() || img.width != W || img.height != H) return;
    const size_t n = static_cast<size_t>(W) * H;
    const size_t mask_n = count_mask(mask);
    if (mask_n == 0) return;
    double sr = 0.0, sg = 0.0, srr = 0.0, srg = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (mask[i] == 0) continue;
        const double rv = render.intensity[i];
        const double gv = img.intensities[i];
        sr += rv;
        sg += gv;
        srr += rv * rv;
        srg += rv * gv;
    }
    const double dn = static_cast<double>(mask_n);
    double a = 1.0;
    double b = 0.0;
    const double var = srr - sr * sr / dn;
    if (var > 1e-9) {
        a = clampd((srg - sr * sg / dn) / var, 0.25, 4.0);
    }
    b = (sg - a * sr) / dn;
    std::vector<double> x(n, 0.0), y(n, 0.0);
    double sse_aligned = 0.0, sse_raw = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (mask[i] == 0) continue;
        const double rv = render.intensity[i];
        const double gv = img.intensities[i];
        const double pa = clampd(a * rv + b, 0.0, 255.0);
        const double pr = clampd(frame.exposure_a * rv + frame.exposure_b, 0.0, 255.0);
        x[i] = pa;
        y[i] = gv;
        sse_aligned += (pa - gv) * (pa - gv);
        sse_raw += (pr - gv) * (pr - gv);
    }
    size_t ssim_n = 0;
    const double ssim = ssim_masked(x, y, mask, W, H, ssim_n);
    acc.sse_aligned += sse_aligned;
    acc.sse_raw += sse_raw;
    acc.ssim_sum += ssim * static_cast<double>(ssim_n);
    acc.ssim_pixels += ssim_n;
    acc.pixels += mask_n;
    acc.views += 1;
}

struct GeometryAcc {
    size_t eval_points = 0;
    size_t covered_points = 0;
    double abs_sum = 0.0;
    double sq_sum = 0.0;
    size_t depth_pixels = 0;
    size_t depth_covered = 0;
    double depth_abs = 0.0;
    double depth_sq = 0.0;
};

void accumulate_surface_geometry(const GaussianSurfaceMap &map, const ObservationFrameRecord &view,
                                 bool hard_surfel, size_t stride, const GaussianMapConfig &mc,
                                 GeometryAcc &acc) {
    const double q_limit = -2.0 * std::log(mc.kernel_cutoff);
    size_t index = 0;
    for (const auto &p : view.lidar_points) {
        if (!p.is_static) continue;
        if ((index++ % std::max<size_t>(1, stride)) != 0) continue;
        if (!p.point_I.allFinite()) continue;
        const Eigen::Vector3d pw = view.T_W_I * p.point_I;
        if (!pw.allFinite()) continue;
        ++acc.eval_points;
        double best = 1e9;
        for (const auto &g : map.gaussians()) {
            const double signed_d = g.normal_W.dot(pw - g.plane_center());
            if (std::abs(signed_d) > 0.25) continue;
            const Eigen::Vector3d rel = pw - g.center_W;
            const double u = rel.dot(g.axis_u_W);
            const double v = rel.dot(g.axis_v_W);
            if (hard_surfel) {
                const double ru = mc.surfel_extent_sigma * g.s1;
                const double rv = mc.surfel_extent_sigma * g.s2;
                if ((u * u) / (ru * ru) + (v * v) / (rv * rv) > 1.0) continue;
            } else {
                const double q = (u * u) / (g.s1 * g.s1) + (v * v) / (g.s2 * g.s2);
                if (q > q_limit + 1e-9) continue;
            }
            best = std::min(best, std::abs(signed_d));
        }
        if (best < 1e8) {
            ++acc.covered_points;
            acc.abs_sum += best;
            acc.sq_sum += best * best;
        }
    }
}

void accumulate_depth_geometry(const GaussianRenderResult &render, const ObservationFrameRecord &view,
                               GeometryAcc &acc) {
    const auto &img = view.heldout_gray_image;
    const int W = render.width;
    const int H = render.height;
    if (!img.valid() || img.width != W || img.height != H) return;
    std::vector<float> gt(static_cast<size_t>(W) * H, 0.0f);
    gaussian_detail::project_lidar_depth(view, gt);
    for (size_t i = 0; i < gt.size(); ++i) {
        if (gt[i] <= 0.0f) continue;
        ++acc.depth_pixels;
        const double d = render.depth[i];
        if (d > 0.0) {
            ++acc.depth_covered;
            const double diff = d - gt[i];
            acc.depth_abs += std::abs(diff);
            acc.depth_sq += diff * diff;
        }
    }
}

struct SemanticAcc {
    size_t surfaces_with = 0;
    size_t surfaces_eval = 0;
    size_t surface_top1 = 0;
    double surface_ce = 0.0;
    size_t pixels = 0;
    size_t pixel_top1 = 0;
    double pixel_ce = 0.0;
};

void accumulate_semantic_pixels(const GaussianRenderResult &render, const GaussianEvalView &view,
                                size_t classes, SemanticAcc &acc) {
    const int W = render.width;
    const int H = render.height;
    if (view.gt_semantic.size() != static_cast<size_t>(W) * H) return;
    if (render.semantic_prob.size() != static_cast<size_t>(W) * H * classes) return;
    for (size_t i = 0; i < view.gt_semantic.size(); ++i) {
        const auto gt = view.gt_semantic[i];
        if (gt >= classes || render.depth[i] <= 0.0f) continue;
        ++acc.pixels;
        if (render.semantic_top1[i] == gt) ++acc.pixel_top1;
        acc.pixel_ce += -std::log(std::max(1e-12, double(render.semantic_prob[i * classes + gt])));
    }
}

void accumulate_surface_semantics(const GaussianSurfaceMap &map, const GaussianSemanticObservation *obs,
                                  size_t obs_n, size_t classes, SemanticAcc &acc) {
    std::unordered_map<uint64_t, uint16_t> gt_map;
    for (size_t i = 0; i < obs_n; ++i) gt_map[obs[i].surface_id] = obs[i].gt_class;
    for (const auto &g : map.gaussians()) {
        if (!g.semantic_valid) continue;
        ++acc.surfaces_with;
        const auto it = gt_map.find(g.surface_id);
        if (it == gt_map.end() || it->second >= classes) continue;
        const auto post = map.semantic_posterior(g.surface_id);
        int top = -1;
        double best = -1.0;
        for (size_t c = 0; c < classes; ++c) {
            if (post[c] > best) { best = post[c]; top = static_cast<int>(c); }
        }
        ++acc.surfaces_eval;
        double known = 0.0;
        for (size_t c = 0; c < classes; ++c) known += post[c];
        if (best >= 1.0 - known && top == static_cast<int>(it->second)) ++acc.surface_top1;
        acc.surface_ce += -std::log(std::max(1e-12, static_cast<double>(post[it->second])));
    }
}

struct MethodAcc {
    GeometryAcc geometry;
    PhaseEval heldout;
    PhaseEval before;
    PhaseEval ingest;
    PhaseEval after;
    SemanticAcc semantic;
    size_t hit_pixels = 0;
    size_t total_pixels = 0;
};

} // 匿名命名空间

GaussianBenchmarkOutput run_gaussian_benchmark(const GaussianBenchmarkInput &input,
                                               const GaussianBenchmarkConfig &config) {
    GaussianBenchmarkOutput out;
    out.name = input.name;
    out.synthetic = input.synthetic;
    out.base_frames = input.base_frames.size();
    out.revisit_frames = input.revisit_frames.size();
    out.heldout_views = input.heldout_views.size();
    out.frames_read = out.base_frames + out.revisit_frames + out.heldout_views;
    out.semantic_classes = input.semantic_classes;
    if (input.semantic_classes > kMaxGaussianSemanticClasses) {
        throw std::invalid_argument("语义类别编号超出高斯表容量");
    }
    if (input.base_frames.empty() || input.revisit_frames.empty() || input.heldout_views.empty()) {
        throw std::invalid_argument("六档对照缺少建图、重访或留出帧");
    }
    SurfaceLedgerConfig ledger_cfg;
    ledger_cfg.map_config.voxel_size_m = config.voxel_size_m;
    ledger_cfg.map_config.store_raw_points = false;
    UnifiedSurfaceLedger ledger(ledger_cfg);
    std::unordered_map<uint64_t, Eigen::Isometry3d> kf_poses;
    const ObservationFrameRecord *previous = nullptr;
    const auto check_time = [&](const ObservationFrameRecord &f) {
        if (previous && (f.scan_seq <= previous->scan_seq || f.stamp_ns <= previous->stamp_ns)) {
            throw std::invalid_argument("建图、重访、留出必须按帧序号和时间戳严格递增");
        }
        previous = &f;
    };
    uint64_t last_keyframe = 0;
    const auto ingest = [&](const ObservationFrameRecord &f) {
        check_time(f);
        if ((f.keyframe_id && f.keyframe_id <= last_keyframe) || !ledger.ingest_observation_frame(f)) {
            throw std::runtime_error("训练帧未入账，停止评测，帧序号 " + std::to_string(f.scan_seq));
        }
        if (f.keyframe_id) {
            last_keyframe = f.keyframe_id;
            kf_poses.emplace(f.keyframe_id, f.T_W_I);
        }
    };
    for (const auto &f : input.base_frames) ingest(f);
    GaussianSurfaceMap base_map(config.map_config);
    double t0 = now_ms();
    (void)base_map.build_from_ledger(ledger, kf_poses);
    const double init_ms = now_ms() - t0;
    if (base_map.size() == 0) throw std::runtime_error("基准建图未产生有效高斯表面");
    t0 = now_ms();
    for (const auto &f : input.revisit_frames) {
        ingest(f);
        out.revisit_frame_indices.push_back(f.scan_seq);
    }
    GaussianSurfaceMap full_map(config.map_config);
    (void)full_map.build_from_ledger(ledger, kf_poses);
    const double revisit_ingest_ms = now_ms() - t0;
    out.training_max_scan_seq = previous->scan_seq;
    out.training_max_stamp_ns = previous->stamp_ns;
    for (const auto &v : input.heldout_views) {
        check_time(v.frame);
        out.heldout_frame_indices.push_back(v.frame.scan_seq);
    }
    out.heldout_min_scan_seq = input.heldout_views.front().frame.scan_seq;
    out.heldout_min_stamp_ns = input.heldout_views.front().frame.stamp_ns;
    if (full_map.size() == 0) throw std::runtime_error("重访入图后高斯表为空");
    for (const auto &f : input.base_frames) base_map.apply_frame_semantics(f.semantic_updates);
    for (const auto &f : input.base_frames) full_map.apply_frame_semantics(f.semantic_updates);
    for (const auto &f : input.revisit_frames) full_map.apply_frame_semantics(f.semantic_updates);
    full_map.mark_revisit_coverage(input.revisit_frames);
    GaussianOptimizeConfig local_cfg = config.optimize_config;
    local_cfg.optimize_normals = false;
    GaussianOptimizeConfig global_cfg = config.optimize_config;
    global_cfg.optimize_normals = true;
    GaussianSurfaceMap opt1_map, opt5_map, opt20_map = full_map;
    double t_opt1 = 0.0, t_opt5 = 0.0;
    // 只读保存中间状态，扣除拷贝时间。先验、信任域和训练探针在整条轨迹上固定。
    t0 = now_ms();
    const auto checkpoint = [&](size_t step, const GaussianSurfaceMap &map) {
        if (step != 1 && step != 5) return;
        const double start_copy = now_ms();
        (step == 1 ? t_opt1 : t_opt5) = start_copy - t0;
        (step == 1 ? opt1_map : opt5_map) = map;
        t0 += now_ms() - start_copy;
    };
    if (!opt20_map.optimize_local(input.revisit_frames, 20, local_cfg, checkpoint)) {
        throw std::runtime_error("重访未覆盖可优化的高斯，无法生成局部优化对照");
    }
    const double t_opt20 = now_ms() - t0;
    GaussianSurfaceMap global_map = full_map;
    double t_global = 0.0;
    // 全局批优化训练视角：全部局部重访帧 + 均匀抽样的建图前缀帧（受 max_training_views 预算约束），
    // 使 120 步批优化与 20 步局部优化在同数据集上可比且不因只看旧前缀帧而失真。
    std::vector<ObservationFrameRecord> train_frames;
    const size_t view_budget = std::max<size_t>(1, config.optimize_config.max_training_views);
    if (input.revisit_frames.size() >= view_budget) {
        const size_t k = view_budget;
        for (size_t j = 0; j < k; ++j) {
            train_frames.push_back(input.revisit_frames[k == 1 ? 0 : (j * (input.revisit_frames.size() - 1)) / (k - 1)]);
        }
    } else {
        train_frames = input.revisit_frames;
        const size_t base_budget = view_budget - train_frames.size();
        const size_t k = std::min(base_budget, input.base_frames.size());
        if (k == 1) train_frames.push_back(input.base_frames.back());
        else if (k > 1) {
            for (size_t j = 0; j < k; ++j) {
                train_frames.push_back(input.base_frames[(j * (input.base_frames.size() - 1)) / (k - 1)]);
            }
        }
    }
    if (config.global_steps > 0) {
        t0 = now_ms();
        if (!global_map.optimize_global(train_frames, config.global_steps, global_cfg)) {
            throw std::runtime_error("缺少有效训练视角，未执行全局批优化");
        }
        t_global = now_ms() - t0;
    }
    const auto methods = all_recon_methods();
    const size_t method_count = methods.size();
    std::vector<MethodAcc> acc(method_count);
    std::vector<const GaussianSurfaceMap *> final_maps = {&full_map, &full_map, &opt1_map, &opt5_map,
                                                          &opt20_map, &global_map};
    const std::vector<bool> final_hard = {true, false, false, false, false, false};
    const bool has_semantics = input.semantic_classes > 0;
    GaussianRenderConfig soft_cfg;
    soft_cfg.kernel_cutoff = config.map_config.kernel_cutoff;
    soft_cfg.min_cos_incidence = config.map_config.min_cos_incidence;
    soft_cfg.max_depth_m = config.map_config.max_depth_m;
    soft_cfg.surfel_extent_sigma = config.map_config.surfel_extent_sigma;
    soft_cfg.texture_extent_sigma = config.map_config.texture_extent_sigma;
    soft_cfg.num_semantic_classes = has_semantics ? input.semantic_classes : 0;
    GaussianRenderConfig hard_cfg = soft_cfg;
    hard_cfg.hard_surfel = true;
    bool heldout_union_fallback = false;
    for (const auto &view : input.heldout_views) {
        const auto &frame = view.frame;
        const auto &img = frame.heldout_gray_image;
        if (!img.valid() || !frame.has_camera) continue;
        const int W = img.width;
        const int H = img.height;
        const auto render_for = [&](const GaussianSurfaceMap &map, bool hard) {
            return map.render(hard ? hard_cfg : soft_cfg, frame.T_C_W, frame.fx, frame.fy, frame.cx,
                              frame.cy, W, H);
        };
        const GaussianRenderResult base_surfel = render_for(base_map, true);
        const GaussianRenderResult base_soft = render_for(base_map, false);
        const GaussianRenderResult full_surfel = render_for(full_map, true);
        const GaussianRenderResult full_soft = render_for(full_map, false);
        const GaussianRenderResult opt1_r = render_for(opt1_map, false);
        const GaussianRenderResult opt5_r = render_for(opt5_map, false);
        const GaussianRenderResult opt20_r = render_for(opt20_map, false);
        const GaussianRenderResult global_r = render_for(global_map, false);
        const GaussianRenderResult *finals[6] = {&full_surfel, &full_soft, &opt1_r, &opt5_r, &opt20_r,
                                                &global_r};
        const GaussianRenderResult *befores[6] = {&base_surfel, &base_soft, &base_soft, &base_soft,
                                                  &base_soft, &base_soft};
        const GaussianRenderResult *ingests[6] = {&full_surfel, &full_soft, &full_soft, &full_soft,
                                                  &full_soft, &full_soft};
        const GaussianRenderResult *afters[6] = {&full_surfel, &full_soft, &opt1_r, &opt5_r, &opt20_r,
                                                 &global_r};
        bool view_fallback = false;
        const auto hcommon = common_mask({&full_surfel, &full_soft, &opt1_r, &opt5_r, &opt20_r, &global_r}, view_fallback);
        if (view_fallback) heldout_union_fallback = true;
        const bool heldout_ok = count_mask(hcommon) > 0;
        for (size_t m = 0; m < method_count; ++m) {
            acc[m].total_pixels += static_cast<size_t>(W) * H;
            acc[m].hit_pixels += count_mask(hit_mask(*finals[m]));
            if (heldout_ok) {
                accumulate_phase(*finals[m], frame, hcommon, acc[m].heldout);
                accumulate_surface_geometry(*final_maps[m], frame, final_hard[m],
                                            config.heldout_lidar_stride, config.map_config, acc[m].geometry);
                accumulate_depth_geometry(*finals[m], frame, acc[m].geometry);
                if (has_semantics) accumulate_semantic_pixels(*finals[m], view, input.semantic_classes, acc[m].semantic);
            }
            bool revisit_fallback = false;
            const auto rmask = common_mask({befores[m], ingests[m], afters[m]}, revisit_fallback);
            if (count_mask(rmask) > 0) {
                accumulate_phase(*befores[m], frame, rmask, acc[m].before);
                accumulate_phase(*ingests[m], frame, rmask, acc[m].ingest);
                accumulate_phase(*afters[m], frame, rmask, acc[m].after);
            }
        }
    }
    // 语义观测按最终高斯表（GaussianInit0 所用地图）过滤，保证 C++ 与 Python semantic_posterior 复算集合一致。
    std::unordered_map<uint64_t, uint8_t> map_surface_ids;
    for (const auto &g : full_map.gaussians()) map_surface_ids[g.surface_id] = 1;
    std::vector<GaussianSemanticObservation> filtered_obs;
    for (const auto &obs : input.semantic_observations) {
        if (map_surface_ids.count(obs.surface_id) != 0 && !obs.views.empty()) filtered_obs.push_back(obs);
    }
    for (auto &obs : filtered_obs) {
        const auto post = full_map.semantic_posterior(obs.surface_id);
        obs.cpp_posterior.assign(post.begin(), post.begin() + input.semantic_classes);
    }
    out.semantic_observations = filtered_obs;
    if (has_semantics) {
        for (size_t m = 0; m < method_count; ++m) {
            accumulate_surface_semantics(*final_maps[m], filtered_obs.data(), filtered_obs.size(),
                                         input.semantic_classes, acc[m].semantic);
        }
    }
    const auto lifecycle = ledger.lifecycle_summary();
    out.keyframes = lifecycle.keyframes;
    out.lifecycle = lifecycle;
    out.gaussian_count = full_map.size();
    for (size_t m = 0; m < method_count; ++m) {
        MethodMetrics mm;
        mm.method = methods[m];
        const auto &ga = acc[m].geometry;
        mm.geometry.evaluated_points = ga.eval_points;
        mm.geometry.covered_points = ga.covered_points;
        mm.geometry.coverage_pct = ga.eval_points ? 100.0 * static_cast<double>(ga.covered_points) / ga.eval_points : 0.0;
        mm.geometry.surface_mae_mm = ga.covered_points ? 1000.0 * ga.abs_sum / ga.covered_points : 0.0;
        mm.geometry.surface_rmse_mm = ga.covered_points ? 1000.0 * std::sqrt(ga.sq_sum / ga.covered_points) : 0.0;
        mm.geometry.depth_pixels = ga.depth_pixels;
        mm.geometry.depth_covered_pixels = ga.depth_covered;
        mm.geometry.depth_coverage_pct = ga.depth_pixels ? 100.0 * static_cast<double>(ga.depth_covered) / ga.depth_pixels : 0.0;
        mm.geometry.depth_mae_mm = ga.depth_covered ? 1000.0 * ga.depth_abs / ga.depth_covered : 0.0;
        mm.geometry.depth_rmse_mm = ga.depth_covered ? 1000.0 * std::sqrt(ga.depth_sq / ga.depth_covered) : 0.0;
        const auto &h = acc[m].heldout;
        mm.heldout.views = h.views;
        mm.heldout.eval_pixels = h.pixels;
        mm.heldout.coverage_pct = acc[m].total_pixels ? 100.0 * static_cast<double>(acc[m].hit_pixels) / acc[m].total_pixels : 0.0;
        mm.heldout.psnr_db = psnr_from(h.sse_aligned, h.pixels);
        mm.heldout.psnr_raw_db = psnr_from(h.sse_raw, h.pixels);
        mm.heldout.ssim = h.ssim_pixels ? h.ssim_sum / static_cast<double>(h.ssim_pixels) : 0.0;
        mm.heldout.mask_policy = heldout_union_fallback ? "common_final_union_fallback" : "common_final_intersection";
        const auto &b = acc[m].before, &ing = acc[m].ingest, &a = acc[m].after;
        mm.revisit.views = b.views;
        mm.revisit.eval_pixels = b.pixels;
        mm.revisit.before_psnr_db = psnr_from(b.sse_aligned, b.pixels);
        mm.revisit.before_ssim = b.ssim_pixels ? b.ssim_sum / static_cast<double>(b.ssim_pixels) : 0.0;
        mm.revisit.ingest_only_psnr_db = psnr_from(ing.sse_aligned, ing.pixels);
        mm.revisit.ingest_only_ssim = ing.ssim_pixels ? ing.ssim_sum / static_cast<double>(ing.ssim_pixels) : 0.0;
        mm.revisit.after_psnr_db = psnr_from(a.sse_aligned, a.pixels);
        mm.revisit.after_ssim = a.ssim_pixels ? a.ssim_sum / static_cast<double>(a.ssim_pixels) : 0.0;
        mm.revisit.delta_psnr_db = mm.revisit.after_psnr_db - mm.revisit.before_psnr_db;
        mm.revisit.delta_ssim = mm.revisit.after_ssim - mm.revisit.before_ssim;
        const bool is_opt1 = methods[m] == ReconMethod::GaussianOpt1;
        const bool is_opt5 = methods[m] == ReconMethod::GaussianOpt5;
        const bool is_opt20 = methods[m] == ReconMethod::GaussianOpt20;
        const bool is_global = methods[m] == ReconMethod::OfflineGlobal2DGS;
        mm.opt_steps = is_opt1 ? 1 : is_opt5 ? 5 : is_opt20 ? 20 : is_global ? config.global_steps : 0;
        const double opt_ms = is_opt1 ? t_opt1 : is_opt5 ? t_opt5 : is_opt20 ? t_opt20 : is_global ? t_global : 0.0;
        mm.timing.init_ms = init_ms;
        mm.timing.revisit_ingest_ms = revisit_ingest_ms;
        mm.timing.opt_ms_total = opt_ms;
        mm.timing.opt_ms_per_step = mm.opt_steps ? opt_ms / static_cast<double>(mm.opt_steps) : 0.0;
        mm.timing.opt_steps = mm.opt_steps;
        mm.timing.revisit_frames = input.revisit_frames.size();
        mm.timing.offline_batch = is_global;
        mm.timing.revisit_update_ms_per_frame =
            input.revisit_frames.empty() ? 0.0 : (revisit_ingest_ms + opt_ms) / static_cast<double>(input.revisit_frames.size());
        mm.memory.gaussian_count = final_maps[m]->size();
        mm.memory.gaussian_table_bytes = final_maps[m]->memory_bytes();
        mm.memory.bytes_per_gaussian = mm.memory.gaussian_count ? mm.memory.gaussian_table_bytes / mm.memory.gaussian_count : 0;
        mm.memory.gaussian_table_mb = static_cast<double>(mm.memory.gaussian_table_bytes) / (1024.0 * 1024.0);
        if (!has_semantics) {
            mm.semantic.available = false;
            mm.semantic.reason = input.synthetic ? "synthetic_without_semantic_evidence" : "stream_has_no_semantic_updates";
        } else {
            const auto &sa = acc[m].semantic;
            mm.semantic.available = sa.surfaces_with > 0 || sa.pixels > 0;
            mm.semantic.reason = mm.semantic.available ? (input.synthetic ? "synthetic_semantic_benchmark" : "stream_semantic_updates") : "no_semantic_evidence";
            mm.semantic.surfaces_with_evidence = sa.surfaces_with;
            mm.semantic.surfaces_evaluated = sa.surfaces_eval;
            mm.semantic.surface_top1_agreement_pct = sa.surfaces_eval ? 100.0 * static_cast<double>(sa.surface_top1) / sa.surfaces_eval : 0.0;
            mm.semantic.surface_cross_entropy = sa.surfaces_eval ? sa.surface_ce / sa.surfaces_eval : 0.0;
            mm.semantic.pixel_count = sa.pixels;
            mm.semantic.pixel_top1_agreement_pct = sa.pixels ? 100.0 * static_cast<double>(sa.pixel_top1) / sa.pixels : 0.0;
            mm.semantic.pixel_cross_entropy = sa.pixels ? sa.pixel_ce / sa.pixels : 0.0;
        }
        out.methods.push_back(std::move(mm));
    }
    return out;
}

} // 命名空间 embodied_navigation::unified_map
