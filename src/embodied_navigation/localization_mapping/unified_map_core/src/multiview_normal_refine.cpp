#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>

namespace embodied_navigation::unified_map {
namespace {

// 构造确定性右手法向正交切基 [t_u, t_v]，供 2-DoF 法向扰动使用。
Eigen::Matrix<double, 3, 2> tangent_basis(const Eigen::Vector3d &unit_normal) noexcept {
    Eigen::Index min_axis = 0;
    unit_normal.cwiseAbs().minCoeff(&min_axis);
    const Eigen::Vector3d t_u = unit_normal.cross(Eigen::Vector3d::Unit(min_axis)).normalized();
    const Eigen::Vector3d t_v = unit_normal.cross(t_u).normalized();
    Eigen::Matrix<double, 3, 2> basis;
    basis.col(0) = t_u;
    basis.col(1) = t_v;
    return basis;
}

} // 匿名命名空间

UnifiedReversibleMap::NormalRefineResult
UnifiedReversibleMap::refine_surface_normal_multiview(uint64_t surface_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    NormalRefineResult res;
    auto it = surfaces_.find(surface_id);
    if (it == surfaces_.end()) {
        res.reason = "surface_not_found";
        return res;
    }
    auto &surf = it->second;
    if (surf.visual_patches.size() < 2) {
        res.reason = "insufficient_views";
        return res;
    }

    const auto &ref = surf.visual_patches.front();
    if (ref.sample_uv.size() != ref.sample_intensities.size() || ref.sample_uv.empty()) {
        res.reason = "empty_reference_samples";
        return res;
    }

    const Eigen::Matrix3d R_rw = ref.T_C_W.linear();
    const Eigen::Vector3d C_r = -R_rw.transpose() * ref.T_C_W.translation();
    const double depth_to_surface = std::max(0.1, (surf.center_W - C_r).norm());

    // 检查是否存在有效相机平移视差（纯旋转 t_cr == 0 对 n, d 无几何信息，必须拒绝）。
    std::vector<size_t> valid_comp_indices;
    for (size_t idx = 1; idx < surf.visual_patches.size(); ++idx) {
        const auto &comp = surf.visual_patches[idx];
        if (!comp.image.valid()) {
            continue;
        }
        const Eigen::Vector3d C_c = -comp.T_C_W.linear().transpose() * comp.T_C_W.translation();
        const double parallax_ratio = (C_c - C_r).norm() / depth_to_surface;
        if (parallax_ratio >= config_.min_parallax_ratio) {
            valid_comp_indices.push_back(idx);
        }
    }
    if (valid_comp_indices.empty()) {
        res.reason = "insufficient_parallax";
        return res;
    }

    // 在保留 LiDAR 锚点 center_W 下，对法向切空间 2 个自由度做联合光度-相机不确定度边缘化高斯-牛顿精化。
    Eigen::Vector3d n_cur = surf.normal_W.normalized();
    double prev_cost = std::numeric_limits<double>::infinity();
    Eigen::Matrix2d last_H_marg = Eigen::Matrix2d::Identity();

    auto eval_cost = [&](const Eigen::Vector3d &n_cand, size_t &used_obs) {
        double cost = 0.0;
        used_obs = 0;
        for (size_t idx : valid_comp_indices) {
            const auto &comp = surf.visual_patches[idx];
            const Eigen::Matrix3d R_cw = comp.T_C_W.linear();
            const Eigen::Vector3d t_cw = comp.T_C_W.translation();
            const double inv_var = 1.0 / std::max(1e-4, comp.intensity_sigma * comp.intensity_sigma);
            for (size_t s = 0; s < ref.sample_uv.size(); ++s) {
                const Eigen::Vector3d v_ref((ref.sample_uv[s].x() - ref.cx) / ref.fx,
                                            (ref.sample_uv[s].y() - ref.cy) / ref.fy, 1.0);
                const Eigen::Vector3d r_W = R_rw.transpose() * v_ref;
                const double denom = n_cand.dot(r_W);
                if (std::abs(denom) < 1e-5) {
                    continue;
                }
                const double lambda = n_cand.dot(surf.center_W - C_r) / denom;
                if (!(lambda > 0.1)) {
                    continue;
                }
                const Eigen::Vector3d X_W = C_r + lambda * r_W;
                const Eigen::Vector3d X_c = R_cw * X_W + t_cw;
                if (!(X_c.z() > 0.1)) {
                    continue;
                }
                const double u_c = comp.fx * (X_c.x() / X_c.z()) + comp.cx;
                const double v_c = comp.fy * (X_c.y() / X_c.z()) + comp.cy;
                double ic = 0.0, gu = 0.0, gv = 0.0;
                if (!comp.image.sample_bilinear(u_c, v_c, ic, gu, gv)) {
                    continue;
                }
                const double r = ic - (comp.exposure_a * ref.sample_intensities[s] + comp.exposure_b);
                cost += 0.5 * inv_var * r * r;
                ++used_obs;
            }
        }
        return cost;
    };

    size_t init_obs = 0;
    prev_cost = eval_cost(n_cur, init_obs);
    if (init_obs < 4) {
        res.reason = "insufficient_visible_samples";
        return res;
    }
    res.residual_before = prev_cost;
    res.residual_after = prev_cost;

    double total_grad_energy = 0.0;
    for (int iter = 0; iter < config_.refine_max_iterations; ++iter) {
        const Eigen::Matrix<double, 3, 2> basis = tangent_basis(n_cur);
        Eigen::Matrix2d H_theta = Eigen::Matrix2d::Zero();
        Eigen::Vector2d g_theta = Eigen::Vector2d::Zero();
        double iter_grad_energy = 0.0;

        for (size_t idx : valid_comp_indices) {
            const auto &comp = surf.visual_patches[idx];
            const Eigen::Matrix3d R_cw = comp.T_C_W.linear();
            const Eigen::Vector3d t_cw = comp.T_C_W.translation();
            const double inv_var = 1.0 / std::max(1e-4, comp.intensity_sigma * comp.intensity_sigma);

            Eigen::Matrix2d H_tt_pair = Eigen::Matrix2d::Zero();
            Eigen::Vector2d g_t_pair = Eigen::Vector2d::Zero();
            Eigen::Matrix<double, 2, 6> H_tx_pair = Eigen::Matrix<double, 2, 6>::Zero();
            Eigen::Matrix<double, 6, 6> H_xx_pair = Eigen::Matrix<double, 6, 6>::Zero();

            for (size_t s = 0; s < ref.sample_uv.size(); ++s) {
                const Eigen::Vector3d v_ref((ref.sample_uv[s].x() - ref.cx) / ref.fx,
                                            (ref.sample_uv[s].y() - ref.cy) / ref.fy, 1.0);
                const Eigen::Vector3d r_W = R_rw.transpose() * v_ref;
                const double denom = n_cur.dot(r_W);
                if (std::abs(denom) < 1e-5) {
                    continue;
                }
                const double lambda = n_cur.dot(surf.center_W - C_r) / denom;
                if (!(lambda > 0.1)) {
                    continue;
                }
                const Eigen::Vector3d X_W = C_r + lambda * r_W;
                const Eigen::Vector3d X_c = R_cw * X_W + t_cw;
                if (!(X_c.z() > 0.1)) {
                    continue;
                }
                const double u_c = comp.fx * (X_c.x() / X_c.z()) + comp.cx;
                const double v_c = comp.fy * (X_c.y() / X_c.z()) + comp.cy;
                double ic = 0.0, gu = 0.0, gv = 0.0;
                if (!comp.image.sample_bilinear(u_c, v_c, ic, gu, gv)) {
                    continue;
                }
                const double r = ic - (comp.exposure_a * ref.sample_intensities[s] + comp.exposure_b);
                iter_grad_energy += gu * gu + gv * gv;

                Eigen::Matrix<double, 2, 3> J_proj;
                const double inv_z = 1.0 / X_c.z();
                const double inv_z2 = inv_z * inv_z;
                J_proj << comp.fx * inv_z, 0.0, -comp.fx * X_c.x() * inv_z2, 0.0,
                    comp.fy * inv_z, -comp.fy * X_c.y() * inv_z2;

                const Eigen::RowVector3d g_X_W = Eigen::RowVector2d(gu, gv) * J_proj * R_cw;
                // 世界点对法向切向参数的导数：dX_W / dtheta = r_W * (center_W - X_W)^T * basis / (n^T r_W)
                const Eigen::RowVector2d J_theta =
                    (g_X_W * r_W) * (((surf.center_W - X_W).transpose() * basis) / denom);

                // 相机相对位姿不确定度块 J_x = dI/du * du/dX_c * [-skew(X_c), I_3]
                Eigen::Matrix<double, 3, 6> dXc_dxi;
                dXc_dxi << 0.0, X_c.z(), -X_c.y(), 1.0, 0.0, 0.0, -X_c.z(), 0.0, X_c.x(), 0.0, 1.0,
                    0.0, X_c.y(), -X_c.x(), 0.0, 0.0, 0.0, 1.0;
                const Eigen::Matrix<double, 1, 6> J_x =
                    Eigen::RowVector2d(gu, gv) * J_proj * dXc_dxi;

                H_tt_pair.noalias() += inv_var * (J_theta.transpose() * J_theta);
                g_t_pair.noalias() += inv_var * (J_theta.transpose() * r);
                H_tx_pair.noalias() += inv_var * (J_theta.transpose() * J_x);
                H_xx_pair.noalias() += inv_var * (J_x.transpose() * J_x);
            }

            // 边缘化相机位姿不确定度（IMU+里程计协方差越小，P_rel^-1 越大，H_marg 退化越少）。
            Eigen::Matrix<double, 6, 6> P_rel = ref.pose_cov + comp.pose_cov;
            P_rel += Eigen::Matrix<double, 6, 6>::Identity() * 1e-8;
            const Eigen::Matrix<double, 6, 6> info_xx = H_xx_pair + P_rel.inverse();
            const Eigen::Matrix<double, 2, 6> K_marg =
                H_tx_pair * info_xx.ldlt().solve(Eigen::Matrix<double, 6, 6>::Identity());
            H_theta += H_tt_pair - K_marg * H_tx_pair.transpose();
            g_theta += g_t_pair;
        }

        total_grad_energy = iter_grad_energy;
        if (iter == 0 && total_grad_energy < config_.min_grad_energy) {
            res.reason = "insufficient_texture_gradient";
            return res;
        }
        Eigen::Matrix2d H_damped = H_theta + Eigen::Matrix2d::Identity() * 1e-4;
        const Eigen::Vector2d step = -H_damped.ldlt().solve(g_theta);
        if (!step.allFinite()) {
            break;
        }
        last_H_marg = H_theta;
        const Eigen::Vector3d n_next = (n_cur + basis * step).normalized();
        size_t obs_next = 0;
        const double next_cost = eval_cost(n_next, obs_next);
        if (next_cost < prev_cost && obs_next >= 4) {
            n_cur = n_next;
            prev_cost = next_cost;
            res.residual_after = next_cost;
            if (step.norm() < 1e-5) {
                break;
            }
        } else {
            break;
        }
    }

    // 校验精化后法向是否仍然符合 LiDAR 10 标量原始面厚度（绝不篡改 Cluster10d 本身）。
    Cluster10d agg;
    for (const auto &[kf_id, local_cluster] : surf.kf_clusters_I) {
        auto it_pose = keyframe_poses_.find(kf_id);
        if (it_pose != keyframe_poses_.end()) {
            agg.merge(local_cluster.transformed(it_pose->second));
        }
    }
    const auto summary = agg.eigen_geometry(5);
    if (summary.valid) {
        const Eigen::Vector3d mu = agg.first_moment / agg.weight_sum;
        const Eigen::Matrix3d cov = (agg.second_moment / agg.weight_sum) - (mu * mu.transpose());
        const double projected_rms = std::sqrt(std::max(0.0, n_cur.dot(cov * n_cur)));
        if (projected_rms > config_.refine_max_lidar_rms_m) {
            surf.needs_split = true;
            res.needs_split = true;
            res.reason = "lidar_consistency_rejected_needs_split";
            return res;
        }
    }

    surf.normal_W = n_cur;
    surf.offset_W = -surf.normal_W.dot(surf.center_W);
    surf.has_visual_normal_override = true;
    const Eigen::Matrix2d cov_tan =
        (last_H_marg + Eigen::Matrix2d::Identity() * 1e-2).ldlt().solve(Eigen::Matrix2d::Identity());
    surf.cov_3x3.topLeftCorner<2, 2>() = cov_tan;
    ++surf.version;
    ++meta_.snapshot_id;
    push_snapshot_history_locked();

    res.updated = true;
    res.refined_normal_W = n_cur;
    res.reason = "ok";
    return res;
}

} // 命名空间 embodied_navigation::unified_map
