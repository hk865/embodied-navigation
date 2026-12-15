// UnifiedFrontendMap 共享前景深度网格、单纹素可见性与不可见遮挡候选查询实现。
// 本帧实测回波与历史 tracking / Disputed 面统一栅格化到 8px 深度网，选点与终态重投影共用同一判据。
#include "unified_frontend_map_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace embodied_navigation::live_frontend {

ForegroundDepthGrid UnifiedFrontendMap::build_shared_foreground_depth_grid(
    const FrozenFrontendMapView &view, const std::vector<DeskewedReturn> &measured_returns,
    const Eigen::Isometry3d &T_C_I, const Eigen::Isometry3d &T_C_W, int img_width, int img_height,
    double fx, double fy, double cx, double cy) {
    using namespace detail;
    ForegroundDepthGrid grid;
    if (img_width <= 0 || img_height <= 0 || !(fx > 0.0) || !(fy > 0.0)) return grid;
    if (!finite_isometry(T_C_I) || !finite_isometry(T_C_W)) return grid;
    grid.img_width = img_width;
    grid.img_height = img_height;
    grid.cell_px = kForegroundCellPx;
    grid.cells_x = (img_width + kForegroundCellPx - 1) / kForegroundCellPx;
    grid.cells_y = (img_height + kForegroundCellPx - 1) / kForegroundCellPx;
    const size_t total_cells = static_cast<size_t>(grid.cells_x) * static_cast<size_t>(grid.cells_y);
    grid.min_depth.assign(total_cells, std::numeric_limits<double>::infinity());
    grid.min_owner_id.assign(total_cells, 0);
    const double cell_px = static_cast<double>(kForegroundCellPx);
    const auto cell_of = [&](double u, double v) -> size_t {
        const int cell_x = std::clamp(static_cast<int>(std::floor(u / cell_px)), 0, grid.cells_x - 1);
        const int cell_y = std::clamp(static_cast<int>(std::floor(v / cell_px)), 0, grid.cells_y - 1);
        return static_cast<size_t>(cell_y) * static_cast<size_t>(grid.cells_x) + static_cast<size_t>(cell_x);
    };

    // 1) 本帧实测回波（owner=0）：投影到像面取每单元最小正深度。
    for (const DeskewedReturn &ret : measured_returns) {
        if (!ret.valid || !ret.hit_I.allFinite()) continue;
        const Eigen::Vector3d p_C = T_C_I * ret.hit_I;
        const double z = p_C.z();
        if (!std::isfinite(z) || z <= 0.05) continue;
        const double u = fx * p_C.x() / z + cx;
        const double v = fy * p_C.y() / z + cy;
        if (!std::isfinite(u) || !std::isfinite(v) || u < 0.0 || u >= img_width || v < 0.0 || v >= img_height) {
            continue;
        }
        const size_t slot = cell_of(u, v);
        if (z < grid.min_depth[slot]) {
            grid.min_depth[slot] = z;
            grid.min_owner_id[slot] = 0;
        }
    }

    // 2) 历史面：tracking 面与 Disputed pending 面按当前 T_C_W 把支撑掩码活跃格栅格化。
    const Eigen::Matrix3d R_CW = T_C_W.linear();
    // 图像边界视锥平面，先做支撑域包围球粗剔以控制大地图开销。
    const Eigen::Vector3d n_L = Eigen::Vector3d(fx, 0.0, cx).normalized();
    const Eigen::Vector3d n_R = Eigen::Vector3d(-fx, 0.0, static_cast<double>(img_width - 1) - cx).normalized();
    const Eigen::Vector3d n_T = Eigen::Vector3d(0.0, fy, cy).normalized();
    const Eigen::Vector3d n_B = Eigen::Vector3d(0.0, -fy, static_cast<double>(img_height - 1) - cy).normalized();
    const auto rasterize_surface = [&](const SurfacePrimitiveView &s, ForegroundDepthGrid &target) {
        const SurfaceTangentFrame &frame = s.tangent_frame;
        if (!frame.has_valid_basis || frame.support_mask.empty() || frame.support_cols == 0) return;
        const double cell = frame.support_cell_m;
        if (!(cell > 1e-9)) return;
        const size_t rows = frame.support_mask.size() / frame.support_cols;
        if (rows == 0) return;
        const double normal_norm = s.normal_W.norm();
        if (!(normal_norm > 1e-9)) return;
        const Eigen::Vector3d normal = s.normal_W / normal_norm;
        const double plane_offset = normal.dot(s.center_W - frame.anchor_W);
        const Eigen::Vector3d base_W = frame.anchor_W + normal * plane_offset;
        const Eigen::Vector3d base_C = T_C_W * base_W;
        const Eigen::Vector3d n_C = R_CW * normal;
        if (!(std::abs(n_C.z()) > 1e-6)) return; // 法向与视线平行时投影面积无界，交给可见性掠射门拒绝
        const Eigen::Vector3d e1_C = R_CW * frame.e1_W;
        const Eigen::Vector3d e2_C = R_CW * frame.e2_W;
        const Eigen::Vector2d uv_mid = 0.5 * (frame.uv_min_m + frame.uv_max_m);
        const Eigen::Vector3d mid_C = base_C + e1_C * uv_mid.x() + e2_C * uv_mid.y();
        const double r_sphere =
            std::hypot(0.5 * (frame.uv_max_m.x() - frame.uv_min_m.x()),
                       0.5 * (frame.uv_max_m.y() - frame.uv_min_m.y())) +
            cell;
        if (!mid_C.allFinite() || mid_C.z() + r_sphere <= 0.05) return;
        if (n_L.dot(mid_C) < -r_sphere || n_R.dot(mid_C) < -r_sphere || n_T.dot(mid_C) < -r_sphere ||
            n_B.dot(mid_C) < -r_sphere) {
            return;
        }
        for (size_t row = 0; row < rows; ++row) {
            for (size_t col = 0; col < frame.support_cols; ++col) {
                if (frame.support_mask[row * frame.support_cols + col] == 0) continue;
                const double u0 = frame.uv_min_m.x() + (static_cast<double>(col) + 0.5) * cell;
                const double v0 = frame.uv_min_m.y() + (static_cast<double>(row) + 0.5) * cell;
                // 支撑格四角投影到像面得像素包围盒，用于候选 8px 格范围。
                double u_min = std::numeric_limits<double>::infinity();
                double u_max = -std::numeric_limits<double>::infinity();
                double v_min = std::numeric_limits<double>::infinity();
                double v_max = -std::numeric_limits<double>::infinity();
                bool any_front = false;
                for (int cu = -1; cu <= 1; cu += 2) {
                    for (int cv = -1; cv <= 1; cv += 2) {
                        const Eigen::Vector3d p_C = base_C + e1_C * (u0 + 0.5 * cell * cu) +
                                                    e2_C * (v0 + 0.5 * cell * cv);
                        if (!(p_C.z() > 0.05)) continue;
                        const double u = fx * p_C.x() / p_C.z() + cx;
                        const double v = fy * p_C.y() / p_C.z() + cy;
                        if (!std::isfinite(u) || !std::isfinite(v)) continue;
                        any_front = true;
                        u_min = std::min(u_min, u);
                        u_max = std::max(u_max, u);
                        v_min = std::min(v_min, v);
                        v_max = std::max(v_max, v);
                    }
                }
                if (!any_front) continue;
                if (u_max < 0.0 || v_max < 0.0 || u_min > static_cast<double>(img_width - 1) ||
                    v_min > static_cast<double>(img_height - 1)) {
                    continue;
                }
                const int cx0 = std::clamp(static_cast<int>(std::floor(std::max(0.0, u_min) / cell_px)), 0, grid.cells_x - 1);
                const int cx1 = std::clamp(static_cast<int>(std::floor(std::min(static_cast<double>(img_width - 1), u_max) / cell_px)), 0, grid.cells_x - 1);
                const int cy0 = std::clamp(static_cast<int>(std::floor(std::max(0.0, v_min) / cell_px)), 0, grid.cells_y - 1);
                const int cy1 = std::clamp(static_cast<int>(std::floor(std::min(static_cast<double>(img_height - 1), v_max) / cell_px)), 0, grid.cells_y - 1);
                const int span_x = cx1 - cx0 + 1;
                const int span_y = cy1 - cy0 + 1;
                // 极端掠射时包围盒可能很大：按步长抽样控制单格开销上限（>4096 格时）。
                const int stride = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(span_x) * span_y / 4096.0))));
                for (int cyi = cy0; cyi <= cy1; cyi += stride) {
                    for (int cxi = cx0; cxi <= cx1; cxi += stride) {
                        // 取 8px 单元中心像素射线与支撑面求交，交点落在该支撑格内才记遮挡。
                        const double px = std::min(static_cast<double>(img_width - 1),
                                                   static_cast<double>(cxi) * cell_px + 0.5 * cell_px);
                        const double py = std::min(static_cast<double>(img_height - 1),
                                                   static_cast<double>(cyi) * cell_px + 0.5 * cell_px);
                        const Eigen::Vector3d dir_C((px - cx) / fx, (py - cy) / fy, 1.0);
                        const double denom = n_C.dot(dir_C);
                        if (std::abs(denom) < 1e-9) continue;
                        const double t = n_C.dot(base_C) / denom;
                        if (!(t > 0.05) || !std::isfinite(t)) continue;
                        const Eigen::Vector3d p_C = t * dir_C;
                        const double z = p_C.z();
                        if (!(z > 0.05) || !std::isfinite(z)) continue;
                        const Eigen::Vector3d rel = p_C - base_C;
                        const double u_hit = rel.dot(e1_C);
                        const double v_hit = rel.dot(e2_C);
                        if (std::abs(u_hit - u0) > 0.5 * cell + 1e-9 || std::abs(v_hit - v0) > 0.5 * cell + 1e-9) {
                            continue;
                        }
                        const size_t slot = static_cast<size_t>(cyi) * static_cast<size_t>(grid.cells_x) +
                                            static_cast<size_t>(cxi);
                        if (z < target.min_depth[slot]) {
                            target.min_depth[slot] = z;
                            target.min_owner_id[slot] = s.surface_id;
                        }
                    }
                }
            }
        }
    };
    // 各块按原顺序独立栅格化，再按块序严格取小。等深时仍优先实测回波和先出现的面。
    const size_t n = view.tracking_surfaces.size();
    if (n < 256) {
        for (const auto &s : view.tracking_surfaces) rasterize_surface(s, grid);
    } else {
        constexpr size_t blocks = 4;
        std::vector<ForegroundDepthGrid> partial(blocks, grid);
        #pragma omp parallel for num_threads(blocks)
        for (size_t b = 0; b < blocks; ++b) {
            for (size_t i = n * b / blocks; i < n * (b + 1) / blocks; ++i) {
                rasterize_surface(view.tracking_surfaces[i], partial[b]);
            }
        }
        for (const auto &part : partial) {
            for (size_t i = 0; i < total_cells; ++i) {
                if (part.min_depth[i] < grid.min_depth[i]) {
                    grid.min_depth[i] = part.min_depth[i];
                    grid.min_owner_id[i] = part.min_owner_id[i];
                }
            }
        }
    }
    for (const auto &s : view.pending_surfaces) {
        if (s.state == unified_map::LifecycleState::Disputed) rasterize_surface(s, grid);
    }
    return grid;
}

bool UnifiedFrontendMap::texel_visible_in_shared_depth(
    const FrozenFrontendMapView &view, const ForegroundDepthGrid &depth,
    const SurfacePrimitiveView &surface, const SurfaceTexelPatch &patch, size_t texel_index,
    const Eigen::Isometry3d &T_C_W, int img_width, int img_height, double fx, double fy, double cx,
    double cy) {
    using namespace detail;
    if (!depth.valid() || depth.cell_px <= 0 || img_width <= 0 || img_height <= 0 || !(fx > 0.0) ||
        !(fy > 0.0)) {
        return false;
    }
    if (!finite_isometry(T_C_W)) return false;
    const SurfaceTangentFrame &frame = surface.tangent_frame;
    if (!frame.has_valid_basis || frame.support_mask.empty() || frame.support_cols == 0) return false;
    if (patch.grid_u <= 0 || patch.grid_v <= 0) return false;
    const size_t total = static_cast<size_t>(patch.grid_u) * static_cast<size_t>(patch.grid_v);
    if (texel_index >= total) return false;
    const double normal_norm = surface.normal_W.norm();
    if (!(normal_norm > 1e-9)) return false;
    const Eigen::Vector3d normal = surface.normal_W / normal_norm;
    const int iu = static_cast<int>(texel_index % static_cast<size_t>(patch.grid_u));
    const int iv = static_cast<int>(texel_index / static_cast<size_t>(patch.grid_u));
    const double u = patch.local_uv_center_m.x() +
                     (static_cast<double>(iu) + 0.5 - 0.5 * patch.grid_u) * patch.resolution_uv_m.x();
    const double v = patch.local_uv_center_m.y() +
                     (static_cast<double>(iv) + 0.5 - 0.5 * patch.grid_v) * patch.resolution_uv_m.y();
    if (!std::isfinite(u) || !std::isfinite(v)) return false;
    if (!support_contains_uv(frame, u, v, 0.0, false)) return false;
    const double plane_offset = normal.dot(surface.center_W - frame.anchor_W);
    const Eigen::Vector3d base_W = frame.anchor_W + normal * plane_offset;
    const Eigen::Vector3d X_W = base_W + frame.e1_W * u + frame.e2_W * v;
    const Eigen::Vector3d p_C = T_C_W * X_W;
    const double z = p_C.z();
    if (!std::isfinite(z) || z <= 0.15) return false;
    const double u_img = fx * p_C.x() / z + cx;
    const double v_img = fy * p_C.y() / z + cy;
    if (!std::isfinite(u_img) || !std::isfinite(v_img)) return false;
    if (u_img < 2.0 || v_img < 2.0 || u_img > static_cast<double>(img_width - 1) - 2.0 ||
        v_img > static_cast<double>(img_height - 1) - 2.0) {
        return false;
    }
    // 掠射保护：法向与视线夹角余弦过小时纹素投影病态，不参与光度匹配。
    const Eigen::Vector3d cam_origin_W = T_C_W.inverse().translation();
    const Eigen::Vector3d view_dir = X_W - cam_origin_W;
    const double view_norm = view_dir.norm();
    if (!(view_norm > 1e-9) || std::abs(normal.dot(view_dir)) / view_norm < 0.15) return false;
    const int cell_x = std::clamp(static_cast<int>(std::floor(u_img / static_cast<double>(depth.cell_px))), 0, depth.cells_x - 1);
    const int cell_y = std::clamp(static_cast<int>(std::floor(v_img / static_cast<double>(depth.cell_px))), 0, depth.cells_y - 1);
    const size_t slot = static_cast<size_t>(cell_y) * static_cast<size_t>(depth.cells_x) + static_cast<size_t>(cell_x);
    const double fg = depth.min_depth[slot];
    const uint64_t owner = depth.min_owner_id[slot];
    // 本面自身为最近来源时不构成自遮挡；否则有限且远于前景加遮挡裕量即判遮挡。
    if (owner == surface.surface_id) return true;
    if (std::isfinite(fg) && z > fg + view.config.occlusion_margin_m) return false;
    return true;
}

std::vector<VisibleTexels> UnifiedFrontendMap::query_unoccluded_texel_candidates(
    const FrozenFrontendMapView &view, const std::vector<DeskewedReturn> &measured_returns,
    const Eigen::Isometry3d &T_C_I, const Eigen::Isometry3d &T_C_W, int img_width, int img_height,
    double fx, double fy, double cx, double cy) {
    using namespace detail;
    std::vector<VisibleTexels> visible;
    if (img_width <= 0 || img_height <= 0 || !(fx > 0.0) || !(fy > 0.0)) return visible;
    if (!finite_isometry(T_C_I) || !finite_isometry(T_C_W)) return visible;
    const ForegroundDepthGrid depth = build_shared_foreground_depth_grid(
        view, measured_returns, T_C_I, T_C_W, img_width, img_height, fx, fy, cx, cy);
    if (!depth.valid()) return visible;
    const Eigen::Matrix3d R_CW = T_C_W.linear();
    const double max_u = static_cast<double>(img_width - 1) - 2.0;
    const double max_v = static_cast<double>(img_height - 1) - 2.0;
    // 预计算 2px 边距视锥四面单位内法向，用于逐 patch 包围球无损剔除，避免扫描全部视野外纹素。
    const Eigen::Vector3d n_L = Eigen::Vector3d(fx, 0.0, cx - 2.0).normalized();
    const Eigen::Vector3d n_R = Eigen::Vector3d(-fx, 0.0, max_u - cx).normalized();
    const Eigen::Vector3d n_T = Eigen::Vector3d(0.0, fy, cy - 2.0).normalized();
    const Eigen::Vector3d n_B = Eigen::Vector3d(0.0, -fy, max_v - cy).normalized();
    for (const SurfacePrimitiveView &s : view.tracking_surfaces) {
        const SurfaceTangentFrame &frame = s.tangent_frame;
        if (!frame.has_valid_basis || frame.support_mask.empty() || frame.support_cols == 0) continue;
        const double normal_norm = s.normal_W.norm();
        if (!(normal_norm > 1e-9)) continue;
        const Eigen::Vector3d normal = s.normal_W / normal_norm;
        const double plane_offset = normal.dot(s.center_W - frame.anchor_W);
        if (s.texels.empty()) continue;
        const Eigen::Vector3d base_W = frame.anchor_W + normal * plane_offset;
        const Eigen::Vector3d base_C = T_C_W * base_W;
        const Eigen::Vector3d e1_C = R_CW * frame.e1_W;
        const Eigen::Vector3d e2_C = R_CW * frame.e2_W;
        for (const std::shared_ptr<const SurfaceTexelPatch> &patch : s.texels) {
            if (!patch || patch->grid_u <= 0 || patch->grid_v <= 0) continue;
            const int grid_u = patch->grid_u;
            const int grid_v = patch->grid_v;
            const size_t total = static_cast<size_t>(grid_u) * static_cast<size_t>(grid_v);
            if (patch->texels.size() < total || total == 0) continue;
            const Eigen::Vector2d cu = patch->local_uv_center_m;
            const Eigen::Vector2d res = patch->resolution_uv_m;
            const Eigen::Vector3d C_C = base_C + e1_C * cu.x() + e2_C * cu.y();
            const double r_patch = 0.5 * std::hypot(grid_u * res.x(), grid_v * res.y()) + 1e-4;
            if (C_C.z() + r_patch <= 0.15 || n_L.dot(C_C) < -r_patch || n_R.dot(C_C) < -r_patch ||
                n_T.dot(C_C) < -r_patch || n_B.dot(C_C) < -r_patch) {
                continue;
            }
            VisibleTexels output;
            output.patch = patch;
            for (size_t t = 0; t < total; ++t) {
                if (texel_visible_in_shared_depth(view, depth, s, *patch, t, T_C_W, img_width, img_height,
                                                 fx, fy, cx, cy)) {
                    output.indices.push_back(t);
                }
            }
            if (!output.indices.empty()) visible.push_back(std::move(output));
        }
    }
    return visible;
}

} // namespace embodied_navigation::live_frontend
