#include "unified_frontend_estimator_internal.hpp"
#include "unified_frontend_map_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>

namespace embodied_navigation::live_frontend::estimator_internal {

namespace {
constexpr double kMinDepthM = 0.15;
constexpr double kSaturationLow = 2.0;
constexpr double kSaturationHigh = 253.0;

bool usable_sample(const VisualRowResult &row, const UnifiedFrontendEstimatorConfig &config) {
    return row.valid && row.intensity > kSaturationLow && row.intensity < kSaturationHigh &&
           row.grad0.norm() >= std::max(0.0, config.visual_selection.min_grad_norm);
}

bool mat_to_gray_view(const cv::Mat &gray_in, unified_map::GrayImageView &out) {
    if (gray_in.empty() || gray_in.cols < 4 || gray_in.rows < 4) {
        return false;
    }
    cv::Mat gray = gray_in;
    if (gray.channels() == 3) {
        cv::cvtColor(gray, gray, cv::COLOR_BGR2GRAY);
    } else if (gray.channels() == 4) {
        cv::cvtColor(gray, gray, cv::COLOR_BGRA2GRAY);
    } else if (gray.channels() != 1) {
        return false;
    }
    out.width = gray.cols;
    out.height = gray.rows;
    out.intensities.resize(static_cast<size_t>(gray.cols) * static_cast<size_t>(gray.rows));
    if (gray.depth() == CV_8U) {
        for (int y = 0; y < gray.rows; ++y) {
            const uchar *row = gray.ptr<uchar>(y);
            for (int x = 0; x < gray.cols; ++x) {
                out.intensities[static_cast<size_t>(y) * gray.cols + x] = static_cast<float>(row[x]);
            }
        }
        return true;
    }
    cv::Mat f;
    gray.convertTo(f, CV_64F);
    double minv = 0.0, maxv = 0.0;
    cv::minMaxLoc(f, &minv, &maxv);
    // 浮点图落在 [0,1] 视为归一化灰度，统一放大到 0..255 口径（与 8U 图一致）。
    const double scale = (minv >= -1e-3 && maxv <= 1.0 + 1e-3) ? 255.0 : 1.0;
    for (int y = 0; y < f.rows; ++y) {
        const double *row = f.ptr<double>(y);
        for (int x = 0; x < f.cols; ++x) {
            out.intensities[static_cast<size_t>(y) * f.cols + x] = static_cast<float>(row[x] * scale);
        }
    }
    return true;
}

double compute_visual_score(const VisualRowResult &row, double w_eff,
                            const UnifiedFrontendEstimatorConfig &config,
                            const unified_map::LidarDiagnosisResult &diag) {
    const Mat6 D = lidar_scale_matrix(config.visual_selection.scale_l0_m);
    const Eigen::Matrix<double, 1, 6> J5 = row.J_state.leftCols<6>();
    if (diag.weak_basis_U_w.cols() > 0) {
        const Eigen::RowVectorXd proj = J5 * D * diag.weak_basis_U_w;
        return w_eff * proj.squaredNorm();
    }
    const Eigen::Matrix<double, 1, 6> proj = J5 * D;
    return w_eff * proj.squaredNorm();
}

// 根据纹素在像面的投影足迹选择 0..2 金字塔层：取两切向边投影长度较大者。
int choose_pyramid_level(const SurfacePlane &plane, const SurfaceTexelPatch &patch,
                         const TexelWorldGeometry &geom, const StatesGroup &state,
                         const CurrentImage &image, int num_levels, double max_footprint_px) {
    const Eigen::Vector3d p_I = state.rot_end.transpose() * (geom.point_W - state.pos_end);
    const Eigen::Vector3d p_C = image.T_C_I * p_I;
    if (!p_C.allFinite() || !(p_C.z() > kMinDepthM)) {
        return -1;
    }
    const double inv_z = 1.0 / p_C.z();
    const double inv_z2 = inv_z * inv_z;
    Eigen::Matrix<double, 2, 3> J_pi;
    J_pi << image.fx * inv_z, 0.0, -image.fx * p_C.x() * inv_z2,
        0.0, image.fy * inv_z, -image.fy * p_C.y() * inv_z2;
    const Eigen::Matrix3d R_CI = image.T_C_I.linear();
    const Eigen::Vector3d d1 = R_CI * (state.rot_end.transpose() * plane.e1) * patch.resolution_uv_m.x();
    const Eigen::Vector3d d2 = R_CI * (state.rot_end.transpose() * plane.e2) * patch.resolution_uv_m.y();
    const double footprint = std::max((J_pi * d1).norm(), (J_pi * d2).norm());
    int level = 0;
    while (level < 2 && level + 1 < num_levels &&
           footprint * std::ldexp(1.0, -level) > max_footprint_px) {
        ++level;
    }
    if (level >= num_levels) {
        level = num_levels - 1;
    }
    return level;
}

// 双线性插值跨格时斜率可突变。沿当前梯度方向，邻格若反向或为平台，
// 同一亮度可能对应多个位置，不能仅因中心梯度大就让它占据定位预算。
bool locally_monotone(const ImagePyramid &pyramid, int level, const VisualRowResult &row) {
    const double scale = std::ldexp(1.0, -level);
    const double u = (row.pixel_level_zero.x() + 0.5) * scale - 0.5;
    const double v = (row.pixel_level_zero.y() + 0.5) * scale - 0.5;
    for (const auto &offset : {Eigen::Vector2d(1, 0), Eigen::Vector2d(-1, 0),
                               Eigen::Vector2d(0, 1), Eigen::Vector2d(0, -1)}) {
        double intensity, du, dv;
        if (!pyramid.levels[level].sample_bilinear(u + offset.x(), v + offset.y(), intensity, du, dv) ||
            row.grad0.dot(Eigen::Vector2d(du, dv)) <= 0.0) {
            return false;
        }
    }
    return true;
}

// 单纹素评估：采样/梯度/饱和/残差门控/h=0 证据判定统一在此，选点与后续轮复用同一公式。
bool evaluate_texel_impl(const UnifiedFrontendEstimatorConfig &config,
                         const FrozenFrontendMapView &map_view,
                         const LiveSurfaceFrame &live_frame, const CurrentImage &image,
                         const ImagePyramid &pyramid, const StatesGroup &state,
                         const SurfacePrimitiveView &surface,
                         const std::shared_ptr<const SurfaceTexelPatch> &patch,
                         const SurfacePlane &plane, size_t texel_index, int forced_level,
                         const unified_map::LidarDiagnosisResult *lidar_diag, bool compute_score,
                         EvaluatedTexel &out) {
    out = EvaluatedTexel{};
    if (!patch || texel_index >= patch->texels.size() || !pyramid.valid()) {
        return false;
    }
    const SurfaceTexelPatch::Texel &texel = patch->texels[texel_index];
    const TexelWorldGeometry geom = texel_world_geometry(plane, *patch, texel_index);
    if (!geom.point_W.allFinite()) {
        return false;
    }
    if (live_frame.excluded(geom.point_W)) {
        return false;
    }
    const double max_fp = std::max(0.5, map_view.config.max_texel_footprint_px);
    int level = forced_level;
    if (level < 0) {
        level = choose_pyramid_level(plane, *patch, geom, state, image, pyramid.num_levels, max_fp);
        if (level < 0) {
            return false;
        }
    } else if (level >= pyramid.num_levels) {
        return false;
    }
    const double h = std::max(0.0, texel.history_precision);
    // 当前帧光度噪声始终使用当前帧约定（历史视图自身的 variance 已在写入时固化，不覆盖当前噪声）。
    const double sigma_I = frame_intensity_sigma(config);
    VisualRowContext ctx;
    ctx.plane = plane;
    ctx.point_W = geom.point_W;
    ctx.T_C_I = image.T_C_I;
    ctx.fx = image.fx;
    ctx.fy = image.fy;
    ctx.cx = image.cx;
    ctx.cy = image.cy;
    ctx.pyramid = &pyramid;
    ctx.level = level;
    ctx.c_mean = (h > 0.0) ? texel.mean : 0.0;
    ctx.exposure_estimate_en = config.exposure_estimate_en && config.visual.exposure_estimate_en;
    const VisualRowResult row = evaluate_visual_row(state, ctx, nullptr);
    if (!usable_sample(row, config)) return false;
    EvaluatedTexel ev;
    ev.plane = plane;
    ev.surface_id = surface.surface_id;
    ev.local_uv_m = geom.tangent_uv_from_anchor; // 相对 anchor q0 的切向坐标
    ev.pixel_level_zero = row.pixel_level_zero;
    ev.grad0 = row.grad0;
    ev.pyramid_level = level;
    ev.intensity = row.intensity;
    ev.intensity_sigma = sigma_I;
    ev.h = h;
    ev.selected.patch = patch;
    ev.selected.texel_index = texel_index;
    ev.selected.pyramid_level = level;
    if (h > 0.0) {
        const VisualWeight vw = effective_visual_weight(h, state.inv_expo_time, sigma_I);
        if (!(vw.w_eff > 0.0)) {
            return false;
        }
        ev.w_c = vw.w_c;
        ev.w_eff = vw.w_eff;
        ev.residual = row.residual;
        ev.residual_gate_sq = row.residual * row.residual * vw.w_eff;
        if (!std::isfinite(ev.residual_gate_sq) || ev.residual_gate_sq > config.chi2_gate) {
            return false;
        }
        // 邻格同向性只用于初选时分配预算，所有重投影都已复核中心梯度与饱和。
        if (compute_score && !locally_monotone(pyramid, level, row)) {
            return false;
        }
        if (compute_score && lidar_diag != nullptr) {
            ev.score = compute_visual_score(row, vw.w_eff, config, *lidar_diag);
        }
        ev.has_row = true;
        ev.row.surface_id = surface.surface_id;
        ev.row.J_state = row.J_state;
        ev.row.J_plane = row.J_plane;
        ev.row.residual = row.residual;
        // 视觉 Huber：按白化残差标准差单位重加权（|r|*sqrt(w_eff) 超过 delta 后权重按 delta/|r| 衰减）。
        const double norm_r = std::abs(row.residual) * std::sqrt(vw.w_eff);
        const double h_delta = std::max(1e-3, config.huber_delta_visual_sigma);
        const double huber_w = (norm_r <= h_delta) ? 1.0 : (h_delta / norm_r);
        ev.row.weight = vw.w_eff * huber_w;
        // 非线性代价复核上下文：evaluate_joint_nonlinear_cost 在候选状态 x_cand 重算本行。
        ev.row.has_context = true;
        ev.row.w_eff = vw.w_eff;
        ev.row.h = h;
        ev.row.sigma_I = sigma_I;
        ev.row.c_mean = texel.mean;
        ev.row.pyramid_level = level;
        ev.row.point_W = geom.point_W;
        ev.row.exposure_estimate_en = ctx.exposure_estimate_en;
    } else {
        // h==0：只记录证据（均值与精度为空），不出定位行；记录当前帧方差供 map 更新精度。
        const double a = state.inv_expo_time;
        ev.has_row = false;
        ev.w_c = (std::isfinite(a) && a * a * sigma_I * sigma_I > 0.0) ? 1.0 / (a * a * sigma_I * sigma_I) : 0.0;
        ev.w_eff = 0.0;
        ev.residual = 0.0;
        ev.score = 0.0;
    }
    ev.selected.weak_subspace_score = ev.score;
    out = ev;
    return true;
}

} // namespace

ImagePyramid build_image_pyramid(const cv::Mat &gray) {
    ImagePyramid out;
    if (!mat_to_gray_view(gray, out.levels[0])) {
        return out;
    }
    out.num_levels = 1;
    for (int level = 1; level < ImagePyramid::kMaxLevels; ++level) {
        const auto &prev = out.levels[level - 1];
        const int w = prev.width / 2;
        const int h = prev.height / 2;
        if (w < 4 || h < 4) {
            break;
        }
        auto &cur = out.levels[level];
        cur.width = w;
        cur.height = h;
        cur.intensities.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i00 = static_cast<size_t>(2 * y) * prev.width + 2 * x;
                const double sum = prev.intensities[i00] + prev.intensities[i00 + 1] +
                                   prev.intensities[i00 + prev.width] +
                                   prev.intensities[i00 + prev.width + 1];
                cur.intensities[static_cast<size_t>(y) * w + x] = static_cast<float>(0.25 * sum);
            }
        }
        ++out.num_levels;
    }
    return out;
}

TexelWorldGeometry texel_world_geometry(const SurfacePlane &plane,
                                        const SurfaceTexelPatch &patch, size_t texel_index) {
    TexelWorldGeometry out;
    const int gu = std::max(1, patch.grid_u);
    const int gv = std::max(1, patch.grid_v);
    if (texel_index >= static_cast<size_t>(gu) * static_cast<size_t>(gv)) {
        return out;
    }
    const int iu = static_cast<int>(texel_index % static_cast<size_t>(gu));
    const int iv = static_cast<int>(texel_index / static_cast<size_t>(gu));
    out.local_uv_from_patch_center = Eigen::Vector2d(
        ((static_cast<double>(iu) + 0.5) - 0.5 * gu) * patch.resolution_uv_m.x(),
        ((static_cast<double>(iv) + 0.5) - 0.5 * gv) * patch.resolution_uv_m.y());
    out.tangent_uv_from_anchor = patch.local_uv_center_m + out.local_uv_from_patch_center;
    const double height = plane.normal.dot(plane.center - plane.anchor);
    out.point_W = plane.anchor + plane.e1 * out.tangent_uv_from_anchor.x() +
                  plane.e2 * out.tangent_uv_from_anchor.y() + plane.normal * height;
    return out;
}

TexelWorldGeometry texel_world_geometry(const SurfacePrimitiveView &surface,
                                        const SurfaceTexelPatch &patch, size_t texel_index) {
    return texel_world_geometry(make_surface_plane(surface), patch, texel_index);
}

Eigen::Vector3d perturb_world_point_by_plane(const SurfacePlane &plane,
                                             const Eigen::Vector3d &point_W,
                                             const Eigen::Vector3d &eta) {
    const Eigen::Vector3d rel = point_W - plane.center;
    const double d = eta(2) - rel.dot(plane.e1) * eta(0) - rel.dot(plane.e2) * eta(1);
    return point_W + plane.normal * d;
}

VisualRowResult evaluate_visual_row(const StatesGroup &state, const VisualRowContext &ctx,
                                    const Eigen::Vector3d *plane_eta) {
    VisualRowResult out;
    if (!ctx.pyramid || !ctx.pyramid->valid()) {
        return out;
    }
    if (ctx.level < 0 || ctx.level >= ctx.pyramid->num_levels) {
        return out;
    }
    if (!(ctx.fx > 0.0) || !(ctx.fy > 0.0) || !std::isfinite(ctx.fx) || !std::isfinite(ctx.fy)) {
        return out;
    }
    Eigen::Vector3d X = ctx.point_W;
    if (plane_eta != nullptr) {
        X = perturb_world_point_by_plane(ctx.plane, ctx.point_W, *plane_eta);
    }
    const Eigen::Matrix3d &R = state.rot_end;
    const Eigen::Vector3d &t = state.pos_end;
    const Eigen::Vector3d p_I = R.transpose() * (X - t);
    const Eigen::Vector3d p_C = ctx.T_C_I * p_I;
    const double z = p_C.z();
    if (!(z > kMinDepthM) || !p_C.allFinite()) {
        return out;
    }
    const double inv_z = 1.0 / z;
    const double inv_z2 = inv_z * inv_z;
    const double u0 = ctx.fx * p_C.x() * inv_z + ctx.cx;
    const double v0 = ctx.fy * p_C.y() * inv_z + ctx.cy;
    if (!std::isfinite(u0) || !std::isfinite(v0)) {
        return out;
    }
    const double level_scale = std::ldexp(1.0, -ctx.level); // 2^{-l}
    const double u_l = (u0 + 0.5) * level_scale - 0.5;
    const double v_l = (v0 + 0.5) * level_scale - 0.5;
    double intensity = 0.0, grad_u_l = 0.0, grad_v_l = 0.0;
    if (!ctx.pyramid->levels[ctx.level].sample_bilinear(u_l, v_l, intensity, grad_u_l, grad_v_l)) {
        return out;
    }
    if (!std::isfinite(intensity) || !std::isfinite(grad_u_l) || !std::isfinite(grad_v_l)) {
        return out;
    }
    out.valid = true;
    out.pixel_level_zero = Eigen::Vector2d(u0, v0);
    out.grad0 = Eigen::Vector2d(grad_u_l * level_scale, grad_v_l * level_scale);
    out.intensity = intensity;
    const double a = state.inv_expo_time;
    out.residual = a * intensity - ctx.c_mean;
    Eigen::Matrix<double, 2, 3> J_pi0;
    J_pi0 << ctx.fx * inv_z, 0.0, -ctx.fx * p_C.x() * inv_z2, 0.0, ctx.fy * inv_z,
        -ctx.fy * p_C.y() * inv_z2;
    const Eigen::Matrix3d R_CI = ctx.T_C_I.linear();
    const Eigen::RowVector3d w = (a * out.grad0).transpose() * J_pi0 * R_CI;
    out.J_state.setZero();
    out.J_state.block<1, 3>(0, 0) = w * skew(p_I);
    out.J_state.block<1, 3>(0, 3) = -w * R.transpose();
    out.J_state(0, 6) = ctx.exposure_estimate_en ? intensity : 0.0;
    const double plane_gain = w.dot(R.transpose() * ctx.plane.normal);
    const Eigen::Vector3d rel = ctx.point_W - ctx.plane.center;
    out.J_plane(0) = -plane_gain * rel.dot(ctx.plane.e1);
    out.J_plane(1) = -plane_gain * rel.dot(ctx.plane.e2);
    out.J_plane(2) = plane_gain;
    return out;
}

VisualSelectionOutput select_weak_subspace_texels_impl(
    const UnifiedFrontendEstimatorConfig &config, const FrozenFrontendMapView &map_view,
    const LidarFrameInput &frame, const CurrentImage &image, const ImagePyramid &pyramid,
    const StatesGroup &trial_state, const LiveSurfaceFrame &live_frame,
    const unified_map::LidarDiagnosisResult &lidar_diag,
    const std::unordered_set<uint64_t> &rejected_sources) {
    VisualSelectionOutput out;
    if (image.rectified_gray.empty() || image.rectified_gray.cols <= 0 ||
        image.rectified_gray.rows <= 0 || !(image.fx > 0.0) || !(image.fy > 0.0) ||
        !pyramid.valid()) {
        return out;
    }
    Eigen::Isometry3d T_W_I = Eigen::Isometry3d::Identity();
    T_W_I.linear() = trial_state.rot_end;
    T_W_I.translation() = trial_state.pos_end;
    const Eigen::Isometry3d T_C_W = image.T_C_I * T_W_I.inverse();
    // 每轮按当前 T_C_W 查询共享可见性：query_unoccluded_texel_candidates 内部复用共享前景深度网
    // （本帧回波 + tracking/Disputed 历史面）与共享单纹素遮挡判据。
    const std::vector<VisibleTexels> visible = UnifiedFrontendMap::query_unoccluded_texel_candidates(
        map_view, frame.measured_returns, image.T_C_I, T_C_W, image.rectified_gray.cols,
        image.rectified_gray.rows, image.fx, image.fy, image.cx, image.cy);
    struct Candidate {
        EvaluatedTexel ev;
        int64_t cell = 0;
    };
    struct SurfCellKey {
        uint64_t sid = 0;
        int64_t cell = 0;
        bool operator==(const SurfCellKey &o) const noexcept { return sid == o.sid && cell == o.cell; }
    };
    struct SurfCellHash {
        size_t operator()(const SurfCellKey &k) const noexcept {
            return std::hash<uint64_t>{}(k.sid) ^ (std::hash<int64_t>{}(k.cell) * 0x9e3779b97f4a7c15ULL);
        }
    };
    std::vector<Candidate> row_cands;
    std::vector<Candidate> evidence_cands;
    std::unordered_map<SurfCellKey, size_t, SurfCellHash> evidence_best_pos;
    const int cell_px = std::max(8, config.visual_selection.grid_cell_px);
    for (const VisibleTexels &vis : visible) {
        if (!vis.patch) {
            continue;
        }
        const auto it = map_view.id_to_index.find(vis.patch->surface_id);
        if (it == map_view.id_to_index.end() || it->second >= map_view.tracking_surfaces.size()) {
            continue;
        }
        const SurfacePrimitiveView &surface = map_view.tracking_surfaces[it->second];
        if (surface.surface_id != vis.patch->surface_id) {
            continue;
        }
        const SurfacePlane plane = make_surface_plane(surface);
        if (rejected_sources.count(plane.source_group_id)) continue;
        for (const size_t idx : vis.indices) {
            EvaluatedTexel ev;
            if (!evaluate_texel_impl(config, map_view, live_frame, image, pyramid, trial_state,
                                     surface, vis.patch, plane, idx, -1, &lidar_diag, true, ev)) {
                continue;
            }
            Candidate cand;
            cand.ev = ev;
            const int gx = static_cast<int>(std::floor(ev.pixel_level_zero.x() / cell_px));
            const int gy = static_cast<int>(std::floor(ev.pixel_level_zero.y() / cell_px));
            cand.cell = (static_cast<int64_t>(gx) << 32) ^ static_cast<uint32_t>(gy);
            if (ev.has_row) {
                row_cands.push_back(cand);
            } else {
                // 同面同像面网格仅保留最小 (patch_id, texel_index)，与排序后 can_accept 严格等价。
                const SurfCellKey sc_key{ev.surface_id, cand.cell};
                auto pos_it = evidence_best_pos.find(sc_key);
                if (pos_it == evidence_best_pos.end()) {
                    evidence_best_pos.emplace(sc_key, evidence_cands.size());
                    evidence_cands.push_back(cand);
                } else {
                    Candidate &best = evidence_cands[pos_it->second];
                    const uint64_t new_pid = cand.ev.selected.patch->patch_id;
                    const uint64_t old_pid = best.ev.selected.patch->patch_id;
                    if (new_pid < old_pid ||
                        (new_pid == old_pid &&
                         cand.ev.selected.texel_index < best.ev.selected.texel_index)) {
                        best = cand;
                    }
                }
            }
        }
    }
    // 行按弱子空间得分降序（确定破平局）；证据纹素按面/块/下标确定序。
    std::sort(row_cands.begin(), row_cands.end(), [](const Candidate &a, const Candidate &b) {
        if (a.ev.score != b.ev.score) {
            return a.ev.score > b.ev.score;
        }
        if (a.ev.surface_id != b.ev.surface_id) {
            return a.ev.surface_id < b.ev.surface_id;
        }
        if (a.ev.selected.patch->patch_id != b.ev.selected.patch->patch_id) {
            return a.ev.selected.patch->patch_id < b.ev.selected.patch->patch_id;
        }
        return a.ev.selected.texel_index < b.ev.selected.texel_index;
    });
    std::sort(evidence_cands.begin(), evidence_cands.end(), [](const Candidate &a, const Candidate &b) {
        if (a.ev.surface_id != b.ev.surface_id) {
            return a.ev.surface_id < b.ev.surface_id;
        }
        if (a.ev.selected.patch->patch_id != b.ev.selected.patch->patch_id) {
            return a.ev.selected.patch->patch_id < b.ev.selected.patch->patch_id;
        }
        return a.ev.selected.texel_index < b.ev.selected.texel_index;
    });
    const bool degenerate =
        lidar_diag.status == unified_map::ObservabilityStatus::TrueGeometricDegeneracy ||
        lidar_diag.status == unified_map::ObservabilityStatus::JointObservabilityDeficit;
    const size_t row_budget =
        config.visual_selection.base_budget + (degenerate ? config.visual_selection.degeneracy_extra_budget : 0);
    const size_t evidence_budget = config.visual_selection.base_budget;
    const size_t max_per_surface = std::max<size_t>(1, config.visual_selection.max_per_surface);
    const double min_weak_score = config.visual_selection.min_weak_score;
    std::unordered_map<int64_t, size_t> cell_counts;
    std::unordered_map<uint64_t, size_t> surface_counts;
    auto can_accept = [&](const EvaluatedTexel &ev, int64_t cell) {
        if (cell_counts[cell] >= 1) {
            return false;
        }
        return surface_counts[ev.surface_id] < max_per_surface;
    };
    auto accept = [&](const Candidate &c) {
        ++cell_counts[c.cell];
        ++surface_counts[c.ev.surface_id];
        out.selected.push_back(c.ev.selected);
        out.evaluated.push_back(c.ev);
    };
    size_t row_count = 0;
    for (const Candidate &c : row_cands) {
        if (row_count >= row_budget) {
            break;
        }
        if (c.ev.score < min_weak_score) {
            break; // 已按得分降序，后续均不达标
        }
        if (!can_accept(c.ev, c.cell)) {
            continue;
        }
        accept(c);
        out.rows.push_back(c.ev.row);
        ++row_count;
    }
    size_t evidence_count = 0;
    for (const Candidate &c : evidence_cands) {
        if (evidence_count >= evidence_budget) {
            break;
        }
        if (!can_accept(c.ev, c.cell)) {
            continue;
        }
        accept(c);
        ++evidence_count;
    }
    return out;
}

SelectedTexelEvaluationOutput evaluate_selected_texels_impl(
    const UnifiedFrontendEstimatorConfig &config, const FrozenFrontendMapView &map_view,
    const LidarFrameInput &frame, const CurrentImage &image, const ImagePyramid &pyramid,
    const StatesGroup &state, const LiveSurfaceFrame &live_frame,
    const std::vector<SelectedVisualTexel> &selected, bool recheck_visibility,
    const std::unordered_set<uint64_t> &rejected_sources) {
    SelectedTexelEvaluationOutput out;
    if (selected.empty()) {
        return out;
    }
    const int img_w = image.rectified_gray.cols;
    const int img_h = image.rectified_gray.rows;
    if (image.rectified_gray.empty() || img_w <= 0 || img_h <= 0 || !(image.fx > 0.0) ||
        !(image.fy > 0.0) || !pyramid.valid()) {
        out.rejected_occluded = selected.size();
        return out;
    }
    Eigen::Isometry3d T_W_I = Eigen::Isometry3d::Identity();
    T_W_I.linear() = state.rot_end;
    T_W_I.translation() = state.pos_end;
    const Eigen::Isometry3d T_C_W = image.T_C_I * T_W_I.inverse();
    if (recheck_visibility && (!detail::finite_isometry(image.T_C_I) || !detail::finite_isometry(T_C_W))) {
        out.rejected_occluded = selected.size();
        return out;
    }
    // 每轮按当前 T_C_W 重建共享前景深度网（本帧回波 + tracking/Disputed 历史面），
    // 单纹素可见性与遮挡统一委托 texel_visible_in_shared_depth，与选点/地图查询同一判据。
    ForegroundDepthGrid shared_depth;
    if (recheck_visibility) {
        shared_depth = UnifiedFrontendMap::build_shared_foreground_depth_grid(
            map_view, frame.measured_returns, image.T_C_I, T_C_W, img_w, img_h, image.fx,
            image.fy, image.cx, image.cy);
    }

    for (const SelectedVisualTexel &sel : selected) {
        if (!sel.patch) {
            ++out.rejected_occluded;
            continue;
        }
        const auto it = map_view.id_to_index.find(sel.patch->surface_id);
        if (it == map_view.id_to_index.end() || it->second >= map_view.tracking_surfaces.size()) {
            ++out.rejected_occluded;
            continue;
        }
        const SurfacePrimitiveView &surface = map_view.tracking_surfaces[it->second];
        if (surface.surface_id != sel.patch->surface_id) {
            ++out.rejected_occluded;
            continue;
        }
        // 共享可见性判定复核选中纹素（2px 边距、支撑域、掠射角与历史+本帧深度遮挡）。
        if (recheck_visibility &&
            !UnifiedFrontendMap::texel_visible_in_shared_depth(
                map_view, shared_depth, surface, *sel.patch, sel.texel_index, T_C_W, img_w, img_h,
                image.fx, image.fy, image.cx, image.cy)) {
            ++out.rejected_occluded;
            continue;
        }
        const SurfacePlane plane = make_surface_plane(surface);
        if (rejected_sources.count(plane.source_group_id)) continue;
        EvaluatedTexel ev;
        if (!evaluate_texel_impl(config, map_view, live_frame, image, pyramid, state, surface,
                                 sel.patch, plane, sel.texel_index, sel.pyramid_level, nullptr, false, ev)) {
            ++out.rejected_occluded;
            continue;
        }
        ev.selected.weak_subspace_score = sel.weak_subspace_score;
        if (ev.has_row) {
            out.rows.push_back(ev.row);
        }
        out.evaluated.push_back(ev);
    }
    return out;
}

std::vector<FrameMapCommitBatch::MotionMatch> collect_visual_motion_matches(
    const UnifiedFrontendEstimatorConfig &config, const FrozenFrontendMapView &map_view,
    const LidarFrameInput &frame, const CurrentImage &image, const ImagePyramid &pyramid,
    const StatesGroup &state, const LiveSurfaceFrame &live_frame,
    const std::unordered_set<uint64_t> &rejected_sources) {
    std::vector<FrameMapCommitBatch::MotionMatch> out;
    if (image.rectified_gray.empty() || image.rectified_gray.cols <= 0 ||
        image.rectified_gray.rows <= 0 || !(image.fx > 0.0) || !(image.fy > 0.0) ||
        !pyramid.valid()) {
        return out;
    }
    const int img_w = image.rectified_gray.cols;
    const int img_h = image.rectified_gray.rows;
    Eigen::Isometry3d T_W_I = Eigen::Isometry3d::Identity();
    T_W_I.linear() = state.rot_end;
    T_W_I.translation() = state.pos_end;
    const Eigen::Isometry3d T_C_W = image.T_C_I * T_W_I.inverse();
    if (!detail::finite_isometry(image.T_C_I) || !detail::finite_isometry(T_C_W) ||
        !state.rot_end.allFinite() || !state.pos_end.allFinite()) {
        return out;
    }
    // 终态可见纹素（共享深度遮挡 + 支撑/掠射门）；这里只统计 h>0 既有纹理的异常大残差。
    const std::vector<VisibleTexels> visible = UnifiedFrontendMap::query_unoccluded_texel_candidates(
        map_view, frame.measured_returns, image.T_C_I, T_C_W, img_w, img_h, image.fx, image.fy,
        image.cx, image.cy);
    const double a = state.inv_expo_time;
    const double sigma_I = frame_intensity_sigma(config);
    const double max_fp = std::max(0.5, map_view.config.max_texel_footprint_px);
    struct Anomaly {
        uint64_t surface_id = 0;
        uint64_t patch_id = 0;
        size_t texel_index = 0;
        uint64_t reference_keyframe_id = 0;
        Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
        Eigen::Matrix2d match_cov = Eigen::Matrix2d::Identity();
        double norm_r = 0.0;
        bool positive = true;
    };
    std::unordered_map<uint64_t, std::vector<Anomaly>> by_surface;
    for (const VisibleTexels &vis : visible) {
        if (!vis.patch) {
            continue;
        }
        const auto it = map_view.id_to_index.find(vis.patch->surface_id);
        if (it == map_view.id_to_index.end() || it->second >= map_view.tracking_surfaces.size()) {
            continue;
        }
        const SurfacePrimitiveView &surface = map_view.tracking_surfaces[it->second];
        if (surface.surface_id != vis.patch->surface_id) {
            continue;
        }
        const SurfacePlane plane = make_surface_plane(surface);
        if (rejected_sources.count(plane.source_group_id)) continue;
        for (const size_t ti : vis.indices) {
            if (ti >= vis.patch->texels.size()) {
                continue;
            }
            const SurfaceTexelPatch::Texel &texel = vis.patch->texels[ti];
            const double h = std::max(0.0, texel.history_precision);
            if (!(h > 0.0)) {
                continue;
            }
            const TexelWorldGeometry geom = texel_world_geometry(plane, *vis.patch, ti);
            if (!geom.point_W.allFinite() || live_frame.excluded(geom.point_W)) {
                continue;
            }
            const int level = choose_pyramid_level(plane, *vis.patch, geom, state, image,
                                                    pyramid.num_levels, max_fp);
            if (level < 0) {
                continue;
            }
            VisualRowContext ctx;
            ctx.plane = plane;
            ctx.point_W = geom.point_W;
            ctx.T_C_I = image.T_C_I;
            ctx.fx = image.fx;
            ctx.fy = image.fy;
            ctx.cx = image.cx;
            ctx.cy = image.cy;
            ctx.pyramid = &pyramid;
            ctx.level = level;
            ctx.c_mean = texel.mean;
            ctx.exposure_estimate_en = config.exposure_estimate_en && config.visual.exposure_estimate_en;
            const VisualRowResult row = evaluate_visual_row(state, ctx, nullptr);
            if (!usable_sample(row, config) || !std::isfinite(row.residual)) {
                continue;
            }
            const VisualWeight vw = effective_visual_weight(h, a, sigma_I);
            if (!(vw.w_eff > 0.0) || !std::isfinite(vw.w_eff)) {
                continue;
            }
            // 白化残差标准差单位：|r|*sqrt(w_eff) 超过 3 视为异常候选（不以残差门提前丢弃，
            // 否则真实运动造成的大残差会在选点阶段被过滤而无法形成反证）。
            const double norm_r = std::abs(row.residual) * std::sqrt(vw.w_eff);
            if (!(norm_r > 3.0) || !std::isfinite(norm_r)) {
                continue;
            }
            uint64_t ref_kf_id = 0;
            for (auto vit = texel.views.rbegin(); vit != texel.views.rend(); ++vit) {
                if (vit->source && vit->source->evidence.keyframe_id != 0) {
                    ref_kf_id = vit->source->evidence.keyframe_id;
                    break;
                }
            }
            if (ref_kf_id == 0) {
                continue;
            }
            Anomaly an;
            an.surface_id = surface.surface_id;
            an.patch_id = vis.patch->patch_id;
            an.texel_index = ti;
            an.reference_keyframe_id = ref_kf_id;
            an.pixel = row.pixel_level_zero;
            an.norm_r = norm_r;
            an.positive = row.residual > 0.0;
            // 匹配协方差（像素平方）：仅含当前光度噪声经梯度折算的局部化误差，加 0.5 px² 下限。
            const double grad2 = row.grad0.squaredNorm();
            const double pix_var =
                std::clamp((a * a * sigma_I * sigma_I) / std::max(1.0, grad2) + 0.5, 0.25, 100.0);
            an.match_cov = Eigen::Matrix2d::Identity() * (std::isfinite(pix_var) ? pix_var : 4.0);
            by_surface[surface.surface_id].push_back(an);
        }
    }
    // 同面按残差符号分桶：同号 >=2 个超 3σ 异常，或单个 >=6σ 极强异常才作为一致运动反证输出。
    for (auto &entry : by_surface) {
        auto &list = entry.second;
        for (int sign = 0; sign < 2; ++sign) {
            const bool want_positive = (sign == 0);
            std::vector<size_t> bucket;
            double max_norm = 0.0;
            for (size_t i = 0; i < list.size(); ++i) {
                if (list[i].positive != want_positive) {
                    continue;
                }
                bucket.push_back(i);
                max_norm = std::max(max_norm, list[i].norm_r);
            }
            if (bucket.empty() || (bucket.size() < 2 && max_norm < 6.0)) {
                continue;
            }
            for (const size_t bi : bucket) {
                const Anomaly &an = list[bi];
                FrameMapCommitBatch::MotionMatch mm;
                mm.surface_id = an.surface_id;
                mm.patch_id = an.patch_id;
                mm.texel_index = an.texel_index;
                mm.reference_keyframe_id = an.reference_keyframe_id;
                mm.observed_pixel = an.pixel;
                mm.match_cov = an.match_cov;
                mm.residual_sign = an.positive ? 1 : -1;
                out.push_back(mm);
            }
        }
    }
    std::sort(out.begin(), out.end(), [](const FrameMapCommitBatch::MotionMatch &a,
                                         const FrameMapCommitBatch::MotionMatch &b) {
        if (a.surface_id != b.surface_id) return a.surface_id < b.surface_id;
        if (a.patch_id != b.patch_id) return a.patch_id < b.patch_id;
        return a.texel_index < b.texel_index;
    });
    return out;
}

} // namespace embodied_navigation::live_frontend::estimator_internal

namespace embodied_navigation::live_frontend {

using namespace estimator_internal;

std::vector<SelectedVisualTexel> UnifiedFrontendEstimator::select_weak_subspace_texels(
    const FrozenFrontendMapView &map_view, const LidarFrameInput &frame,
    const CurrentImage &image, const StatesGroup &trial_state, const LiveSurfaceFrame &live_frame,
    const unified_map::LidarDiagnosisResult &lidar_diag) const {
    const ImagePyramid pyramid = build_image_pyramid(image.rectified_gray);
    return select_weak_subspace_texels_impl(config_, map_view, frame, image, pyramid, trial_state,
                                            live_frame, lidar_diag)
        .selected;
}

} // namespace embodied_navigation::live_frontend
