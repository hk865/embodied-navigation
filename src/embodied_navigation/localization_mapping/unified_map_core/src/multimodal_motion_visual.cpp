#include "multimodal_motion_internal.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace embodied_navigation::unified_map::motion_detail {

namespace {

// 按参考像素网格采样目标灰度图，并返回双线性灰度与像面梯度。
bool sample_patch_grid(const GrayImageView &image, const std::vector<Eigen::Vector2d> &uv,
                       double dx, double dy, std::vector<double> &intensity,
                       std::vector<double> &grad_u, std::vector<double> &grad_v) {
    const size_t count = uv.size();
    intensity.resize(count);
    grad_u.resize(count);
    grad_v.resize(count);
    for (size_t k = 0; k < count; ++k) {
        if (!image.sample_bilinear(uv[k].x() + dx, uv[k].y() + dy, intensity[k], grad_u[k],
                                   grad_v[k])) {
            return false;
        }
    }
    return true;
}

// 计算两组灰度样本的 ZNCC，方差过小时返回 0 避免除零放大。
double compute_zncc(const std::vector<double> &observed, const std::vector<double> &predicted) {
    if (observed.empty() || observed.size() != predicted.size()) {
        return 0.0;
    }
    const double inv_n = 1.0 / static_cast<double>(observed.size());
    double mean_o = 0.0;
    double mean_p = 0.0;
    for (size_t k = 0; k < observed.size(); ++k) {
        mean_o += observed[k];
        mean_p += predicted[k];
    }
    mean_o *= inv_n;
    mean_p *= inv_n;
    double var_o = 0.0;
    double var_p = 0.0;
    double cov = 0.0;
    for (size_t k = 0; k < observed.size(); ++k) {
        const double dobs = observed[k] - mean_o;
        const double dpred = predicted[k] - mean_p;
        var_o += dobs * dobs;
        var_p += dpred * dpred;
        cov += dobs * dpred;
    }
    if (!(var_o > 1e-9) || !(var_p > 1e-9)) {
        return 0.0;
    }
    const double value = cov / std::sqrt(var_o * var_p);
    return std::isfinite(value) ? std::max(-1.0, std::min(1.0, value)) : 0.0;
}

// Huber 稳健损失：|r| <= delta 时为平方损失，否则线性增长。
double huber_loss(double residual, double delta) {
    const double abs_r = std::abs(residual);
    if (abs_r <= delta) {
        return 0.5 * residual * residual;
    }
    return delta * (abs_r - 0.5 * delta);
}

// Huber 权重：残差过大时降低对法方程的影响。
double huber_weight(double residual, double delta) {
    const double abs_r = std::abs(residual);
    if (abs_r <= delta || !(delta > 1e-9)) {
        return 1.0;
    }
    return delta / abs_r;
}

Eigen::Matrix3d skew_symmetric(const Eigen::Vector3d &vector) {
    Eigen::Matrix3d matrix;
    matrix << 0.0, -vector.z(), vector.y(), vector.z(), 0.0, -vector.x(), -vector.y(),
        vector.x(), 0.0;
    return matrix;
}

Eigen::Vector3d project_camera_point(const Eigen::Vector3d &point_C, double fx, double fy,
                                     double cx, double cy, double &u, double &v) {
    const double inv_z = 1.0 / point_C.z();
    u = fx * point_C.x() * inv_z + cx;
    v = fy * point_C.y() * inv_z + cy;
    return Eigen::Vector3d(u, v, point_C.z());
}

} // 命名空间

void CameraView::build_depth_grid(const std::vector<TransformedPoint> &points,
                                  const std::vector<TransformedRay> &rays) {
    grid_width = 0;
    grid_height = 0;
    min_depth.clear();
    if (!valid || gray == nullptr || !gray->valid() || !(cell_px > 0)) {
        return;
    }
    grid_width = (gray->width + cell_px - 1) / cell_px;
    grid_height = (gray->height + cell_px - 1) / cell_px;
    if (grid_width <= 0 || grid_height <= 0) {
        return;
    }
    min_depth.assign(static_cast<size_t>(grid_width) * static_cast<size_t>(grid_height),
                     std::numeric_limits<float>::infinity());
    const auto push_point = [&](const Eigen::Vector3d &point_W) {
        if (!point_W.allFinite()) {
            return;
        }
        const Eigen::Vector3d point_C = T_C_W * point_W;
        if (!point_C.allFinite() || !(point_C.z() > 0.15)) {
            return;
        }
        double u = 0.0;
        double v = 0.0;
        project_camera_point(point_C, fx, fy, cx, cy, u, v);
        if (!(u >= 0.0 && u <= static_cast<double>(gray->width - 1) && v >= 0.0 &&
              v <= static_cast<double>(gray->height - 1))) {
            return;
        }
        const int gx = std::min(grid_width - 1, std::max(0, static_cast<int>(u) / cell_px));
        const int gy = std::min(grid_height - 1, std::max(0, static_cast<int>(v) / cell_px));
        const float depth = static_cast<float>(point_C.z());
        float &cell = min_depth[static_cast<size_t>(gy) * grid_width + gx];
        if (depth < cell) {
            cell = depth;
        }
    };
    for (const auto &point : points) {
        push_point(point.point_W);
    }
    for (const auto &ray : rays) {
        // 穿空射线只定义自由区间，量程端点并非前景实测深度。
        if (ray.in_fov && ray.is_hit) {
            push_point(ray.hit_W);
        }
    }
}

bool CameraView::near_occluded(const Eigen::Vector2d &uv, double predicted_depth,
                               double margin_m, int radius_px) const {
    if (!valid || min_depth.empty() || gray == nullptr || !(predicted_depth > 0.15) ||
        !uv.allFinite() || !(margin_m >= 0.0) || !(cell_px > 0)) {
        return false;
    }
    if (!(uv.x() >= 0.0 && uv.x() <= static_cast<double>(gray->width - 1) && uv.y() >= 0.0 &&
          uv.y() <= static_cast<double>(gray->height - 1))) {
        return false;
    }
    const int center_x = std::min(grid_width - 1, std::max(0, static_cast<int>(uv.x()) / cell_px));
    const int center_y = std::min(grid_height - 1, std::max(0, static_cast<int>(uv.y()) / cell_px));
    const int radius_cells = std::max(1, (std::max(1, radius_px) + cell_px - 1) / cell_px);
    for (int gy = std::max(0, center_y - radius_cells);
         gy <= std::min(grid_height - 1, center_y + radius_cells); ++gy) {
        for (int gx = std::max(0, center_x - radius_cells);
             gx <= std::min(grid_width - 1, center_x + radius_cells); ++gx) {
            const float observed = min_depth[static_cast<size_t>(gy) * grid_width + gx];
            if (std::isfinite(observed) &&
                static_cast<double>(observed) < predicted_depth - margin_m) {
                return true;
            }
        }
    }
    return false;
}


PatchMotionResult evaluate_patch_motion(const SurfaceMotionConfig &config,
                                        const SampledPatch &ref,
                                        const Eigen::Vector3d &plane_center_W,
                                        const Eigen::Vector3d &plane_normal_W,
                                        const CameraView &camera, bool run_lk) {
    PatchMotionResult result;
    const int side = static_cast<int>(ref.patch_side);
    if (!camera.valid || camera.gray == nullptr || !camera.gray->valid() || side < 2 ||
        !ref.T_C_W.matrix().allFinite() || !(ref.fx > 0.0) || !(ref.fy > 0.0) ||
        ref.ref_patch.size() != static_cast<size_t>(side) * side) {
        return result;
    }
    const double normal_norm = plane_normal_W.norm();
    if (!plane_normal_W.allFinite() || !(normal_norm > 1e-9) ||
        !plane_center_W.allFinite()) {
        return result;
    }
    const Eigen::Vector3d normal_W = plane_normal_W / normal_norm;
    const Eigen::Isometry3d T_W_C_ref = ref.T_C_W.inverse();
    if (!T_W_C_ref.matrix().allFinite()) {
        return result;
    }
    const Eigen::Vector3d ref_origin_W = T_W_C_ref.translation();
    const Eigen::Matrix3d R_W_C_ref = T_W_C_ref.linear();

    // 参考块中心射线与先验平面求交，得到当前预测投影、深度与位姿雅可比基准点。
    const Eigen::Vector3d center_ray_C((ref.uv_px.x() - ref.cx) / ref.fx,
                                       (ref.uv_px.y() - ref.cy) / ref.fy, 1.0);
    const Eigen::Vector3d center_ray_W = R_W_C_ref * center_ray_C;
    const double center_denom = normal_W.dot(center_ray_W);
    if (!std::isfinite(center_denom) || std::abs(center_denom) < 1e-9) {
        return result;
    }
    const double center_distance =
        normal_W.dot(plane_center_W - ref_origin_W) / center_denom;
    if (!std::isfinite(center_distance) || !(center_distance > 0.05)) {
        return result;
    }
    const Eigen::Vector3d center_point_W = ref_origin_W + center_distance * center_ray_W;
    const Eigen::Vector3d center_point_C = camera.T_C_W * center_point_W;
    if (!center_point_C.allFinite() || !(center_point_C.z() > 0.1)) {
        return result;
    }
    const double depth_center = center_point_C.z();
    double u_center = 0.0;
    double v_center = 0.0;
    project_camera_point(center_point_C, camera.fx, camera.fy, camera.cx, camera.cy, u_center,
                         v_center);
    // 视场外的中心不提供可见性证据，不能抵消同一表面其他参考块的遮挡判据。
    if (!(u_center >= 0.0 && u_center <= camera.gray->width - 1 &&
          v_center >= 0.0 && v_center <= camera.gray->height - 1)) {
        return result;
    }
    result.predicted = true;
    result.predicted_uv = Eigen::Vector2d(u_center, v_center);
    result.predicted_depth_m = depth_center;
    result.occluded = camera.near_occluded(result.predicted_uv, depth_center,
                                           config.camera_occlusion_margin_m,
                                           config.camera_occlusion_radius_px);

    const size_t pixel_count = static_cast<size_t>(side) * side;
    const double half = 0.5 * static_cast<double>(side - 1);
    std::vector<Eigen::Vector2d> pred_uv(pixel_count);
    std::vector<double> pred_depth(pixel_count, depth_center);
    for (int py = 0; py < side; ++py) {
        for (int px = 0; px < side; ++px) {
            const size_t k = static_cast<size_t>(py) * side + px;
            const double u_ref = ref.uv_px.x() + (px - half);
            const double v_ref = ref.uv_px.y() + (py - half);
            const Eigen::Vector3d ray_C((u_ref - ref.cx) / ref.fx, (v_ref - ref.cy) / ref.fy, 1.0);
            const Eigen::Vector3d ray_W = R_W_C_ref * ray_C;
            const double denom = normal_W.dot(ray_W);
            if (!std::isfinite(denom) || std::abs(denom) < 1e-9) {
                return result;
            }
            const double distance = normal_W.dot(plane_center_W - ref_origin_W) / denom;
            if (!std::isfinite(distance) || !(distance > 0.05)) {
                return result;
            }
            const Eigen::Vector3d point_W = ref_origin_W + distance * ray_W;
            const Eigen::Vector3d point_C = camera.T_C_W * point_W;
            if (!point_C.allFinite() || !(point_C.z() > 0.1)) {
                return result;
            }
            double u_t = 0.0;
            double v_t = 0.0;
            project_camera_point(point_C, camera.fx, camera.fy, camera.cx, camera.cy, u_t, v_t);
            if (!std::isfinite(u_t) || !std::isfinite(v_t)) {
                return result;
            }
            pred_uv[k] = Eigen::Vector2d(u_t, v_t);
            pred_depth[k] = point_C.z();
        }
    }
    // 遮挡判断覆盖参考块中心与四角，避免行人等前景仅遮住斑块边缘时仍触发视觉流/纹理误报。
    if (!result.occluded) {
        const size_t corners[4] = {0, static_cast<size_t>(side - 1),
                                   static_cast<size_t>(side * (side - 1)),
                                   static_cast<size_t>(side * side - 1)};
        for (size_t corner : corners) {
            if (camera.near_occluded(pred_uv[corner], pred_depth[corner],
                                     config.camera_occlusion_margin_m,
                                     config.camera_occlusion_radius_px)) {
                result.occluded = true;
                break;
            }
        }
    }

    // 曝光补偿参考灰度：当前帧曝光增益除以历史块后验增益。
    const double ratio = camera.exposure_a / std::max(1e-6, ref.exposure_a);
    if (!std::isfinite(ratio)) {
        return result;
    }
    std::vector<double> ref_corr(pixel_count);
    for (size_t k = 0; k < pixel_count; ++k) {
        ref_corr[k] = ratio * (static_cast<double>(ref.ref_patch[k]) - ref.exposure_b) +
                      camera.exposure_b;
        if (!std::isfinite(ref_corr[k])) {
            return result;
        }
    }

    std::vector<double> observed;
    std::vector<double> grad_u;
    std::vector<double> grad_v;
    const bool predicted_sampling_ok =
        sample_patch_grid(*camera.gray, pred_uv, 0.0, 0.0, observed, grad_u, grad_v);
    if (predicted_sampling_ok) {
        double sq_sum = 0.0;
        for (size_t k = 0; k < pixel_count; ++k) {
            const double residual = observed[k] - ref_corr[k];
            sq_sum += residual * residual;
        }
        result.predicted_sampled = true;
        result.predicted_pixel_sq_sum = sq_sum;
        result.predicted_pixel_count = pixel_count;
        result.predicted_rmse = std::sqrt(sq_sum / static_cast<double>(pixel_count));
        result.predicted_zncc = compute_zncc(observed, ref_corr);
    }
    if (!run_lk || result.occluded || !predicted_sampling_ok) {
        return result;
    }

    // 前向加性 2D Lucas-Kanade 平移对齐；Huber 权重抑制遮挡/离群像素。
    const double huber_delta = std::max(2.0, ref.intensity_sigma);
    const auto refine = [&](const Eigen::Vector2d &initial, int max_iterations,
                            Eigen::Vector2d &out_shift) -> bool {
        Eigen::Vector2d current_shift = initial;
        std::vector<double> local_observed;
        std::vector<double> local_grad_u;
        std::vector<double> local_grad_v;
        for (int iteration = 0; iteration < max_iterations; ++iteration) {
            if (!sample_patch_grid(*camera.gray, pred_uv, current_shift.x(), current_shift.y(),
                                   local_observed, local_grad_u, local_grad_v)) {
                return false;
            }
            double h00 = 0.0;
            double h01 = 0.0;
            double h11 = 0.0;
            double b0 = 0.0;
            double b1 = 0.0;
            for (size_t k = 0; k < pixel_count; ++k) {
                const double residual = local_observed[k] - ref_corr[k];
                const double weight = huber_weight(residual, huber_delta);
                const double gx = local_grad_u[k];
                const double gy = local_grad_v[k];
                h00 += weight * gx * gx;
                h01 += weight * gx * gy;
                h11 += weight * gy * gy;
                b0 += weight * gx * residual;
                b1 += weight * gy * residual;
            }
            // 孔径约束须在求解时生效。条纹只有法向可观测，若直接转入粗搜，
            // 扫描顺序会把远处的周期等峰当成大运动，事后投影也无法消除。
            Eigen::Matrix2d h;
            h << h00, h01, h01, h11;
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> spectrum;
            spectrum.computeDirect(h);
            if (spectrum.info() != Eigen::Success || spectrum.eigenvalues()(1) <= 1e-6) {
                return false;
            }
            const auto &lambda = spectrum.eigenvalues();
            const auto &basis = spectrum.eigenvectors();
            Eigen::Vector2d step = basis.transpose() * Eigen::Vector2d(-b0, -b1);
            step.x() = lambda(0) > 0.0 && lambda(0) >= config.aperture_ratio * lambda(1)
                           ? step.x() / lambda(0)
                           : 0.0;
            step.y() /= lambda(1);
            step = basis * step;
            if (!step.allFinite()) {
                return false;
            }
            const double step_norm = step.norm();
            if (step_norm > config.lk_max_step_px) {
                step *= config.lk_max_step_px / step_norm;
            }
            current_shift += step;
            if (step.norm() < config.lk_convergence_px) {
                break;
            }
        }
        if (!current_shift.allFinite()) {
            return false;
        }
        out_shift = current_shift;
        return true;
    };
    Eigen::Vector2d shift = Eigen::Vector2d::Zero();
    const bool refined = refine(Eigen::Vector2d::Zero(), config.lk_max_iterations, shift);
    // 大位移（如 1 m/s 行人）会超出单次 LK 收敛域；仅在快速对齐失败或位移越界时执行粗搜索初始化。
    if (!refined || shift.norm() > config.flow_max_residual_px) {
        const int stride = std::max(1, config.flow_coarse_subsample);
        const double radius =
            std::min(config.flow_max_residual_px, config.flow_coarse_search_radius_px);
        const double step_px = std::max(1.0, config.flow_coarse_step_px);
        const int steps = static_cast<int>(std::floor(radius / step_px));
        std::vector<size_t> coarse_indices;
        for (int py = 0; py < side; py += stride) {
            for (int px = 0; px < side; px += stride) {
                coarse_indices.push_back(static_cast<size_t>(py) * side + px);
            }
        }
        double best_score = -2.0;
        Eigen::Vector2d best_shift = Eigen::Vector2d::Zero();
        std::vector<double> coarse_obs;
        std::vector<double> coarse_ref;
        coarse_ref.reserve(coarse_indices.size());
        for (size_t index : coarse_indices) {
            coarse_ref.push_back(ref_corr[index]);
        }
        for (int iy = -steps; iy <= steps; ++iy) {
            for (int ix = -steps; ix <= steps; ++ix) {
                const double dx = static_cast<double>(ix) * step_px;
                const double dy = static_cast<double>(iy) * step_px;
                coarse_obs.clear();
                bool ok = true;
                for (size_t index : coarse_indices) {
                    double intensity = 0.0;
                    double gu = 0.0;
                    double gv = 0.0;
                    if (!camera.gray->sample_bilinear(pred_uv[index].x() + dx,
                                                      pred_uv[index].y() + dy, intensity, gu,
                                                      gv)) {
                        ok = false;
                        break;
                    }
                    coarse_obs.push_back(intensity);
                }
                if (!ok || coarse_obs.size() < 4) {
                    continue;
                }
                const double score = compute_zncc(coarse_obs, coarse_ref);
                if (score > best_score ||
                    (score == best_score && dx * dx + dy * dy < best_shift.squaredNorm())) {
                    best_score = score;
                    best_shift = Eigen::Vector2d(dx, dy);
                }
            }
        }
        if (best_score < config.texture_min_zncc ||
            !refine(best_shift, config.lk_max_iterations + 2, shift)) {
            return result;
        }
    }
    if (!shift.allFinite() || shift.norm() > config.flow_max_residual_px) {
        return result;
    }
    if (!sample_patch_grid(*camera.gray, pred_uv, shift.x(), shift.y(), observed, grad_u,
                           grad_v)) {
        return result;
    }

    // 对齐后的光度统计与梯度能量/孔径矩阵。
    const double sigma_eff = std::max(2.0, std::hypot(config.visual_sigma_floor, ref.intensity_sigma));
    const double texture_delta = config.texture_huber_sigma * sigma_eff;
    double sq_sum = 0.0;
    double huber_sum = 0.0;
    double h00 = 0.0;
    double h01 = 0.0;
    double h11 = 0.0;
    for (size_t k = 0; k < pixel_count; ++k) {
        const double residual = observed[k] - ref_corr[k];
        sq_sum += residual * residual;
        huber_sum += huber_loss(residual, texture_delta);
        h00 += grad_u[k] * grad_u[k];
        h01 += grad_u[k] * grad_v[k];
        h11 += grad_v[k] * grad_v[k];
    }
    const double inv_count = 1.0 / static_cast<double>(pixel_count);
    const double aligned_rmse = std::sqrt(sq_sum * inv_count);
    const double aligned_zncc = compute_zncc(observed, ref_corr);
    const double huber_mean = huber_sum * inv_count;
    const double grad_energy = 0.5 * (h00 + h11) * inv_count;
    result.shift_px = shift;
    result.aligned_rmse = aligned_rmse;
    result.aligned_zncc = aligned_zncc;
    result.aligned_huber_mean = huber_mean;
    result.grad_energy = grad_energy;
    const double flow_raw_px = shift.norm();
    result.flow_raw_px = flow_raw_px;

    Eigen::Matrix2d hessian;
    hessian << h00, h01, h01, h11;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> hessian_solver(hessian);
    double lambda_max = 0.0;
    double lambda_min = 0.0;
    Eigen::Vector2d major_axis = Eigen::Vector2d::UnitX();
    if (hessian_solver.info() == Eigen::Success) {
        lambda_min = std::max(0.0, hessian_solver.eigenvalues()(0));
        lambda_max = std::max(0.0, hessian_solver.eigenvalues()(1));
        major_axis = hessian_solver.eigenvectors().col(1);
    }
    const double aperture_ratio =
        lambda_max > 1e-9 ? lambda_min / lambda_max : 0.0;
    result.aperture_ratio = aperture_ratio;
    Eigen::Matrix2d observable = Eigen::Matrix2d::Identity();
    if (aperture_ratio < config.aperture_ratio) {
        observable = major_axis * major_axis.transpose();
    }

    // 仅对可信的对应块计算纹理证据。两倍平均 Huber 损失开方在小残差区等于均方根。
    if (grad_energy >= config.texture_min_grad_energy && aligned_zncc >= config.texture_min_zncc) {
        const double photo_term = std::sqrt(2.0 * huber_mean) / sigma_eff;
        const double zncc_term = (1.0 - aligned_zncc) / std::max(1e-3, config.texture_zncc_scale);
        result.e_texture = std::max(0.0, std::min(50.0, std::max(photo_term, zncc_term)));
    }

    // 残余像素流：投影到位姿/孔径可观测子空间后减去位姿协方差与 LK 噪声半径。
    if (lambda_max <= 1e-9 || grad_energy < config.flow_min_grad_energy ||
        aligned_zncc < config.flow_min_zncc) {
        return result;
    }
    const Eigen::Vector2d shift_obs = observable * shift;
    const double shift_obs_norm = shift_obs.norm();

    const double z = depth_center;
    const double x = center_point_C.x();
    const double y = center_point_C.y();
    Eigen::Matrix<double, 2, 3> du_dp;
    du_dp << camera.fx / z, 0.0, -camera.fx * x / (z * z), 0.0, camera.fy / z,
        -camera.fy * y / (z * z);
    const Eigen::Matrix<double, 2, 3> jacobian_rotation = -du_dp * skew_symmetric(center_point_C);
    const Eigen::Matrix<double, 2, 3> jacobian_translation = du_dp;
    // 观测流未携带逐帧协方差，用配置给出的相对相机位姿标准差建模独立各向同性左扰动。
    const Eigen::Matrix2d pose_cov =
        config.pose_rotation_sigma_rad * config.pose_rotation_sigma_rad *
            (jacobian_rotation * jacobian_rotation.transpose()) +
        config.pose_translation_sigma_m * config.pose_translation_sigma_m *
            (jacobian_translation * jacobian_translation.transpose());

    // 仅保留可观测特征值方向上的 LK 参数协方差，弱梯度方向不计入噪声。
    Eigen::Matrix2d lk_cov = Eigen::Matrix2d::Zero();
    if (hessian_solver.info() == Eigen::Success) {
        const double sigma_pixel = std::max(1.0, config.lk_pixel_sigma);
        for (int axis = 0; axis < 2; ++axis) {
            const double eigenvalue = std::max(1e-6, hessian_solver.eigenvalues()(axis));
            if (axis == 0 && aperture_ratio < config.aperture_ratio) {
                continue;
            }
            const Eigen::Vector2d direction = hessian_solver.eigenvectors().col(axis);
            lk_cov += (sigma_pixel * sigma_pixel / eigenvalue) * (direction * direction.transpose());
        }
    }
    const Eigen::Matrix2d total_cov =
        observable * (pose_cov + lk_cov) * observable + 0.0025 * Eigen::Matrix2d::Identity();
    double noise_px = 0.0;
    if (shift_obs_norm > 1e-6) {
        const Eigen::Vector2d direction = shift_obs / shift_obs_norm;
        noise_px = config.flow_sigma_k * std::sqrt(std::max(0.0, direction.dot(total_cov * direction)));
    } else {
        noise_px = config.flow_sigma_k * std::sqrt(std::max(0.0, 0.5 * total_cov.trace()));
    }
    const double residual_px = std::max(0.0, shift_obs_norm - noise_px);
    result.flow_obs_px = shift_obs_norm;
    result.flow_noise_px = noise_px;
    result.flow_reliable = true;
    result.e_flow = std::max(0.0, std::min(50.0, residual_px / std::max(1e-6, config.flow_scale_px)));
    return result;
}


} // 命名空间 embodied_navigation::unified_map::motion_detail
