/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

// VIO 光度误差迭代卡尔曼滤波实现：投影雅可比、参考 patch 预计算、
// 状态逆更新与状态更新（V16 并行 patch 循环保留在此文件）、
// 帧状态提交，以及单帧处理与测量收尾。
#include "vio.h"
#include "visual_iteration.h"
// FASTLIVO_DIAG_BEGIN include
#include "diagnostics.h"
#include <limits>
// FASTLIVO_DIAG_END include

using namespace Eigen;
void VIOManager::computeProjectionJacobian(V3D p, MD(2, 3) & J) {
    const double x = p[0];
    const double y = p[1];
    const double z_inv = 1. / p[2];
    const double z_inv_2 = z_inv * z_inv;
    J(0, 0) = fx * z_inv;
    J(0, 1) = 0.0;
    J(0, 2) = -fx * x * z_inv_2;
    J(1, 0) = 0.0;
    J(1, 1) = fy * z_inv;
    J(1, 2) = -fy * y * z_inv_2;
}

void VIOManager::computeJacobianAndUpdateEKF(cv::Mat img) {
    // FASTLIVO_DIAG_BEGIN frame_cov_before
    auto &diag_log = fastlivo_diag::Logger::instance();
    std::vector<double> diag_frame_cov;
    if (diag_log.detail()) {
        diag_frame_cov = {3.0,
                          total_points == 0 ? 3.0 : 0.0,
                          static_cast<double>(new_frame_->id_),
                          static_cast<double>(total_points),
                          img_point_cov,
                          inverse_composition_en ? 1.0 : 0.0};
        fastlivo_diag::append(diag_frame_cov, state->cov);
        fastlivo_diag::state(diag_frame_cov, *state);
        if (total_points == 0) {
            fastlivo_diag::append(diag_frame_cov, state->cov);
            fastlivo_diag::state(diag_frame_cov, *state);
            diag_frame_cov.insert(diag_frame_cov.end(), DIM_STATE * DIM_STATE,
                                  std::numeric_limits<double>::quiet_NaN());
            diag_log.emit(200, -1, -1, std::move(diag_frame_cov));
            diag_log.emit(201, -1, -1,
                          std::vector<double>{inverse_composition_en ? 1.0 : 0.0,
                                              inverse_composition_en ? 6.0 : 7.0, 3.0});
        }
    }
    // FASTLIVO_DIAG_END frame_cov_before

    if (total_points == 0)
        return;

    compute_jacobian_time = update_ekf_time = 0.0;
    G.setZero();
    last_frame_ekf_updated = false;

    for (int level = patch_pyrimid_level - 1; level >= 0; level--) {
        if (inverse_composition_en) {
            has_ref_patch_cache = false;
            updateStateInverse(img, level);
        } else
            updateState(img, level);
    }
    if (!measurement_only && last_frame_ekf_updated) state->cov -= G * state->cov;
    // FASTLIVO_DIAG_BEGIN frame_cov_after
    if (diag_log.detail()) {
        fastlivo_diag::append(diag_frame_cov, state->cov);
        fastlivo_diag::state(diag_frame_cov, *state);
        fastlivo_diag::append(diag_frame_cov, G);
        diag_log.emit(200, -1, -1, std::move(diag_frame_cov));
    }
    // FASTLIVO_DIAG_END frame_cov_after

    updateFrameState(*state);
}

void VIOManager::precomputeReferencePatches(int level) {
    double t1 = omp_get_wtime();
    if (total_points == 0)
        return;
    MD(1, 2) Jimg;
    MD(2, 3) Jdpi;
    MD(1, 3) Jdphi, Jdp, JdR, Jdt;

    const int H_DIM = total_points * patch_size_total;

    H_sub_inv.resize(H_DIM, 6);
    H_sub_inv.setZero();
    reference_valid.assign(total_points, false);
    M3D p_w_hat;

    for (int i = 0; i < total_points; i++) {
        const int scale = (1 << level);

        VisualPoint *pt = visual_submap->voxel_points[i];
        if (!pt || !pt->ref_patch) continue;
        cv::Mat img = pt->ref_patch->img_;

        double depth((pt->pos_ - pt->ref_patch->pos()).norm());
        V3D pf = pt->ref_patch->f_ * depth;
        V2D pc = pt->ref_patch->px_;
        M3D R_ref_w = pt->ref_patch->T_f_w_.rotationMatrix();
        if (!pf.allFinite() || pf.z() <= 0. ||
            !live_visual::patch_fits(pc.x(), pc.y(), scale, patch_size, img.cols, img.rows, true))
            continue;
        reference_valid[i] = true;

        computeProjectionJacobian(pf, Jdpi);
        p_w_hat << SKEW_SYM_MATRX(pt->pos_);

        const float u_ref = pc[0];
        const float v_ref = pc[1];
        const int u_ref_i = floorf(pc[0] / scale) * scale;
        const int v_ref_i = floorf(pc[1] / scale) * scale;
        const float subpix_u_ref = (u_ref - u_ref_i) / scale;
        const float subpix_v_ref = (v_ref - v_ref_i) / scale;
        const float w_ref_tl = (1.0 - subpix_u_ref) * (1.0 - subpix_v_ref);
        const float w_ref_tr = subpix_u_ref * (1.0 - subpix_v_ref);
        const float w_ref_bl = (1.0 - subpix_u_ref) * subpix_v_ref;
        const float w_ref_br = subpix_u_ref * subpix_v_ref;

        for (int x = 0; x < patch_size; x++) {
            uint8_t *img_ptr = (uint8_t *)img.data +
                               (v_ref_i + x * scale - patch_size_half * scale) * width + u_ref_i -
                               patch_size_half * scale;
            for (int y = 0; y < patch_size; ++y, img_ptr += scale) {
                float du = 0.5f * ((w_ref_tl * img_ptr[scale] + w_ref_tr * img_ptr[scale * 2] +
                                    w_ref_bl * img_ptr[scale * width + scale] +
                                    w_ref_br * img_ptr[scale * width + scale * 2]) -
                                   (w_ref_tl * img_ptr[-scale] + w_ref_tr * img_ptr[0] +
                                    w_ref_bl * img_ptr[scale * width - scale] +
                                    w_ref_br * img_ptr[scale * width]));
                float dv = 0.5f * ((w_ref_tl * img_ptr[scale * width] +
                                    w_ref_tr * img_ptr[scale + scale * width] +
                                    w_ref_bl * img_ptr[width * scale * 2] +
                                    w_ref_br * img_ptr[width * scale * 2 + scale]) -
                                   (w_ref_tl * img_ptr[-scale * width] +
                                    w_ref_tr * img_ptr[-scale * width + scale] +
                                    w_ref_bl * img_ptr[0] + w_ref_br * img_ptr[scale]));

                Jimg << du, dv;
                Jimg = Jimg * (1.0 / scale);

                JdR = Jimg * Jdpi * R_ref_w * p_w_hat;
                Jdt = -Jimg * Jdpi * R_ref_w;

                H_sub_inv.block<1, 6>(i * patch_size_total + x * patch_size + y, 0) << JdR, Jdt;
            }
        }
    }
    has_ref_patch_cache = true;
}

void VIOManager::updateStateInverse(cv::Mat img, int level) {
    // FASTLIVO_DIAG_BEGIN iter_init_updateStateInverse
    auto &diag_log = fastlivo_diag::Logger::instance();
    const bool diag_enabled = diag_log.detail();
    if (diag_enabled && total_points == 0)
        diag_log.emit(201, -1, level, std::vector<double>{1.0, 6.0, 3.0});
    // FASTLIVO_DIAG_END iter_init_updateStateInverse

    if (total_points == 0)
        return;
    live_visual::Iteration checkpoint(*state, G);
    MD(1, 2) Jimg;
    MD(2, 3) Jdpi;
    VectorXd z;
    MatrixXd H_sub;
    bool EKF_end = false;
    float last_error = std::numeric_limits<float>::max();
    compute_jacobian_time = update_ekf_time = 0.0;
    M3D P_wi_hat;
    bool z_init = true;
    const int H_DIM = total_points * patch_size_total;

    z.resize(H_DIM);

    H_sub.resize(H_DIM, 6);

    for (int iteration = 0; iteration < max_iterations; iteration++) {
        double t1 = omp_get_wtime();
        H_sub.setZero();
        z.setZero();
        double count_outlier = 0;
        if (has_ref_patch_cache == false)
            precomputeReferencePatches(level);
        int n_meas = 0;
        float error = 0.0;
        // Independent patch slots; serial i-order aggregation preserves float rounding.
        std::vector<float> patch_errors(total_points, 0.0f);
        std::vector<int> patch_measurements(total_points, 0);
        M3D Rwi(state->rot_end);
        V3D Pwi(state->pos_end);
        P_wi_hat << SKEW_SYM_MATRX(Pwi);
        Rcw = Rci * Rwi.transpose();
        Pcw = -Rci * Rwi.transpose() * Pwi + Pci;

        M3D p_hat;

#ifdef V16_VIO_PATCH_THREADS
#pragma omp parallel for schedule(static)                                                          \
    num_threads(V16_VIO_PATCH_THREADS) if (total_points >= V16_VIO_PATCH_MIN_POINTS)
#endif
        for (int i = 0; i < total_points; i++) {
            float patch_error = 0.0;
            int patch_measurement_count = 0;

            const int scale = (1 << level);

            VisualPoint *pt = visual_submap->voxel_points[i];

            if (pt == nullptr)
                continue;

            V2D pc;
            MD(1, 3) JdR, Jdt;
            V3D pf = Rcw * pt->pos_ + Pcw;
            if (!reference_valid[i] || !pf.allFinite() || pf.z() <= 0.) continue;
            pc = cam->world2cam(pf);
            if (!live_visual::patch_fits(pc.x(), pc.y(), scale, patch_size, img.cols, img.rows, false))
                continue;

            const float u_ref = pc[0];
            const float v_ref = pc[1];
            const int u_ref_i = floorf(pc[0] / scale) * scale;
            const int v_ref_i = floorf(pc[1] / scale) * scale;
            const float subpix_u_ref = (u_ref - u_ref_i) / scale;
            const float subpix_v_ref = (v_ref - v_ref_i) / scale;
            const float w_ref_tl = (1.0 - subpix_u_ref) * (1.0 - subpix_v_ref);
            const float w_ref_tr = subpix_u_ref * (1.0 - subpix_v_ref);
            const float w_ref_bl = (1.0 - subpix_u_ref) * subpix_v_ref;
            const float w_ref_br = subpix_u_ref * subpix_v_ref;

            vector<float> P = visual_submap->warp_patch[i];
            for (int x = 0; x < patch_size; x++) {
                uint8_t *img_ptr = (uint8_t *)img.data +
                                   (v_ref_i + x * scale - patch_size_half * scale) * width +
                                   u_ref_i - patch_size_half * scale;
                for (int y = 0; y < patch_size; ++y, img_ptr += scale) {
                    double res = w_ref_tl * img_ptr[0] + w_ref_tr * img_ptr[scale] +
                                 w_ref_bl * img_ptr[scale * width] +
                                 w_ref_br * img_ptr[scale * width + scale] -
                                 P[patch_size_total * level + x * patch_size + y];
                    z(i * patch_size_total + x * patch_size + y) = res;
                    patch_error += res * res;
                    MD(1, 3)
                    J_dR = H_sub_inv.block<1, 3>(i * patch_size_total + x * patch_size + y, 0);
                    MD(1, 3)
                    J_dt = H_sub_inv.block<1, 3>(i * patch_size_total + x * patch_size + y, 3);
                    JdR = J_dR * Rwi + J_dt * P_wi_hat * Rwi;
                    Jdt = J_dt * Rwi;
                    H_sub.block<1, 6>(i * patch_size_total + x * patch_size + y, 0) << JdR, Jdt;
                    patch_measurement_count++;
                }
            }
            visual_submap->errors[i] = patch_error;
            patch_errors[i] = patch_error;
            patch_measurements[i] = patch_measurement_count;
        }

        for (int i = 0; i < total_points; i++) {
            // Keep the original nullptr continue and original float addition order.
            if (visual_submap->voxel_points[i] == nullptr)
                continue;
            error += patch_errors[i];
            n_meas += patch_measurements[i];
        }

        error = n_meas ? error / n_meas : std::numeric_limits<float>::infinity();

        compute_jacobian_time += omp_get_wtime() - t1;

        double t3 = omp_get_wtime();

        // FASTLIVO_DIAG_BEGIN iteration_before_updateStateInverse
        std::vector<double> diag_record;
        if (diag_enabled) {
            diag_record = {1.0,
                           6.0,
                           0.0,
                           static_cast<double>(total_points),
                           static_cast<double>(n_meas),
                           img_point_cov,
                           static_cast<double>(last_error),
                           static_cast<double>(error),
                           std::numeric_limits<double>::quiet_NaN(),
                           0.0,
                           0.0,
                           static_cast<double>(H_DIM)};
            fastlivo_diag::state(diag_record, *state_propagat);
            fastlivo_diag::state(diag_record, *state);
            fastlivo_diag::append(diag_record, state->cov);
        }

        // FASTLIVO_DIAG_END iteration_before_updateStateInverse
        if (error <= last_error) {
            last_error = error;

            auto &&H_sub_T = H_sub.transpose();
            H_T_H.setZero();
            decltype(G) candidate = decltype(G)::Zero();
            H_T_H.block<6, 6>(0, 0) = H_sub_T * H_sub;
            MD(DIM_STATE, DIM_STATE) &&K_1 =
                (H_T_H + (state->cov / img_point_cov).inverse()).inverse();
            auto &&HTz = H_sub_T * z;
            auto vec = (*state_propagat) - (*state);
            candidate.block<DIM_STATE, 6>(0, 0) = K_1.block<DIM_STATE, 6>(0, 0) * H_T_H.block<6, 6>(0, 0);
            const MD(DIM_STATE, 1) solution = -K_1.block<DIM_STATE, 6>(0, 0) * HTz + vec -
                            candidate.block<DIM_STATE, 6>(0, 0) * vec.block<6, 1>(0, 0);
            if (!checkpoint.advance(solution, candidate)) break;
            // FASTLIVO_DIAG_BEGIN iteration_accepted_updateStateInverse
            if (diag_enabled) {
                diag_record[9] = 1.0;
                fastlivo_diag::append(diag_record, H_T_H.block<6, 6>(0, 0) / img_point_cov);
                fastlivo_diag::append(diag_record, HTz / img_point_cov);
                fastlivo_diag::append(diag_record, solution);
            }
            // FASTLIVO_DIAG_END iteration_accepted_updateStateInverse

            auto &&rot_add = solution.block<3, 1>(0, 0);
            auto &&t_add = solution.block<3, 1>(3, 0);

            if ((rot_add.norm() * 57.3f < 0.001f) && (t_add.norm() * 100.0f < 0.001f)) {
                EKF_end = true;
            }
        } else {
            checkpoint.rollback();
            // FASTLIVO_DIAG_BEGIN iteration_rollback_updateStateInverse
            if (diag_enabled) {
                diag_record[9] = 0.0;
                const Eigen::MatrixXd diagnostic_M = (H_sub.transpose() * H_sub) / img_point_cov;
                const Eigen::VectorXd diagnostic_HTz = (H_sub.transpose() * z) / img_point_cov;
                fastlivo_diag::append(diag_record, diagnostic_M);
                fastlivo_diag::append(diag_record, diagnostic_HTz);
                diag_record.insert(diag_record.end(), DIM_STATE,
                                   std::numeric_limits<double>::quiet_NaN());
            }
            // FASTLIVO_DIAG_END iteration_rollback_updateStateInverse

            EKF_end = true;
        }

        // FASTLIVO_DIAG_BEGIN iteration_after_updateStateInverse
        if (diag_enabled) {
            diag_record[10] = EKF_end ? 1.0 : 0.0;
            if (n_meas == 0)
                diag_record[2] = 4.0;
            else if (!std::isfinite(error))
                diag_record[2] = 5.0;
            fastlivo_diag::state(diag_record, *state);
            fastlivo_diag::append(diag_record, state->cov);
            diag_log.emit(201, iteration, level, std::move(diag_record));
            if (diag_log.detail() &&
                (iteration == 0 || EKF_end || iteration == max_iterations - 1)) {
                std::vector<double> pixels{1.0, static_cast<double>(H_DIM), 6.0,
                                           static_cast<double>(n_meas), img_point_cov};
                fastlivo_diag::append(pixels, H_sub);
                fastlivo_diag::append(pixels, z);
                diag_log.emit(203, iteration, level, std::move(pixels));
            }
        }
        // FASTLIVO_DIAG_END iteration_after_updateStateInverse
        update_ekf_time += omp_get_wtime() - t3;

        if (iteration == max_iterations || EKF_end)
            break;
    }
    last_frame_ekf_updated = last_frame_ekf_updated || checkpoint.retained;
}

void VIOManager::updateState(cv::Mat img, int level) {
    // FASTLIVO_DIAG_BEGIN iter_init_updateState
    auto &diag_log = fastlivo_diag::Logger::instance();
    const bool diag_enabled = diag_log.detail();
    if (diag_enabled && total_points == 0)
        diag_log.emit(201, -1, level, std::vector<double>{0.0, 7.0, 3.0});
    // FASTLIVO_DIAG_END iter_init_updateState

    if (total_points == 0)
        return;
    live_visual::Iteration checkpoint(*state, G);

    VectorXd z;
    MatrixXd H_sub;
    bool EKF_end = false;
    float last_error = std::numeric_limits<float>::max();

    const int H_DIM = total_points * patch_size_total;
    z.resize(H_DIM);
    H_sub.resize(H_DIM, 7);

    for (int iteration = 0; iteration < max_iterations; iteration++) {
        double t1 = omp_get_wtime();
        H_sub.setZero();
        z.setZero();

        M3D Rwi(state->rot_end);
        V3D Pwi(state->pos_end);
        Rcw = Rci * Rwi.transpose();
        Pcw = -Rci * Rwi.transpose() * Pwi + Pci;
        Jdp_dt = Rci * Rwi.transpose();

        float error = 0.0;
        // Independent patch slots; serial i-order aggregation preserves float rounding.
        std::vector<float> patch_errors(total_points, 0.0f);
        std::vector<int> patch_measurements(total_points, 0);
        int n_meas = 0;
#ifdef V16_VIO_PATCH_THREADS
#pragma omp parallel for schedule(static)                                                          \
    num_threads(V16_VIO_PATCH_THREADS) if (total_points >= V16_VIO_PATCH_MIN_POINTS)
#endif
        for (int i = 0; i < total_points; i++) {
            // printf("thread is %d, i=%d, i address is %p\n", omp_get_thread_num(), i, &i);
            MD(1, 2) Jimg;
            MD(2, 3) Jdpi;
            MD(1, 3) Jdphi, Jdp, JdR, Jdt;

            float patch_error = 0.0;
            int patch_measurement_count = 0;
            int search_level = visual_submap->search_levels[i];
            int pyramid_level = level + search_level;
            int scale = (1 << pyramid_level);
            float inv_scale = 1.0f / scale;

            VisualPoint *pt = visual_submap->voxel_points[i];

            if (pt == nullptr)
                continue;

            V3D pf = Rcw * pt->pos_ + Pcw;
            if (!pf.allFinite() || pf.z() <= 0.) continue;
            V2D pc = cam->world2cam(pf);
            if (!live_visual::patch_fits(pc.x(), pc.y(), scale, patch_size, img.cols, img.rows, true))
                continue;

            computeProjectionJacobian(pf, Jdpi);
            M3D p_hat;
            p_hat << SKEW_SYM_MATRX(pf);

            float u_ref = pc[0];
            float v_ref = pc[1];
            int u_ref_i = floorf(pc[0] / scale) * scale;
            int v_ref_i = floorf(pc[1] / scale) * scale;
            float subpix_u_ref = (u_ref - u_ref_i) / scale;
            float subpix_v_ref = (v_ref - v_ref_i) / scale;
            float w_ref_tl = (1.0 - subpix_u_ref) * (1.0 - subpix_v_ref);
            float w_ref_tr = subpix_u_ref * (1.0 - subpix_v_ref);
            float w_ref_bl = (1.0 - subpix_u_ref) * subpix_v_ref;
            float w_ref_br = subpix_u_ref * subpix_v_ref;

            vector<float> P = visual_submap->warp_patch[i];
            double inv_ref_expo = visual_submap->inv_expo_list[i];
            // ROS_ERROR("inv_ref_expo: %.3lf, state->inv_expo_time: %.3lf\n", inv_ref_expo, state->inv_expo_time);

            for (int x = 0; x < patch_size; x++) {
                uint8_t *img_ptr = (uint8_t *)img.data +
                                   (v_ref_i + x * scale - patch_size_half * scale) * width +
                                   u_ref_i - patch_size_half * scale;
                for (int y = 0; y < patch_size; ++y, img_ptr += scale) {
                    float du = 0.5f * ((w_ref_tl * img_ptr[scale] + w_ref_tr * img_ptr[scale * 2] +
                                        w_ref_bl * img_ptr[scale * width + scale] +
                                        w_ref_br * img_ptr[scale * width + scale * 2]) -
                                       (w_ref_tl * img_ptr[-scale] + w_ref_tr * img_ptr[0] +
                                        w_ref_bl * img_ptr[scale * width - scale] +
                                        w_ref_br * img_ptr[scale * width]));
                    float dv = 0.5f * ((w_ref_tl * img_ptr[scale * width] +
                                        w_ref_tr * img_ptr[scale + scale * width] +
                                        w_ref_bl * img_ptr[width * scale * 2] +
                                        w_ref_br * img_ptr[width * scale * 2 + scale]) -
                                       (w_ref_tl * img_ptr[-scale * width] +
                                        w_ref_tr * img_ptr[-scale * width + scale] +
                                        w_ref_bl * img_ptr[0] + w_ref_br * img_ptr[scale]));

                    Jimg << du, dv;
                    Jimg = Jimg * state->inv_expo_time;
                    Jimg = Jimg * inv_scale;
                    Jdphi = Jimg * Jdpi * p_hat;
                    Jdp = -Jimg * Jdpi;
                    JdR = Jdphi * Jdphi_dR + Jdp * Jdp_dR;
                    Jdt = Jdp * Jdp_dt;

                    double cur_value = w_ref_tl * img_ptr[0] + w_ref_tr * img_ptr[scale] +
                                       w_ref_bl * img_ptr[scale * width] +
                                       w_ref_br * img_ptr[scale * width + scale];
                    double res = state->inv_expo_time * cur_value -
                                 inv_ref_expo * P[patch_size_total * level + x * patch_size + y];

                    z(i * patch_size_total + x * patch_size + y) = res;

                    patch_error += res * res;
                    patch_measurement_count += 1;

                    if (exposure_estimate_en) {
                        H_sub.block<1, 7>(i * patch_size_total + x * patch_size + y, 0) << JdR, Jdt,
                            cur_value;
                    } else {
                        H_sub.block<1, 6>(i * patch_size_total + x * patch_size + y, 0) << JdR, Jdt;
                    }
                }
            }
            visual_submap->errors[i] = patch_error;
            patch_errors[i] = patch_error;
            patch_measurements[i] = patch_measurement_count;
        }

        for (int i = 0; i < total_points; i++) {
            // Keep the original nullptr continue and original float addition order.
            if (visual_submap->voxel_points[i] == nullptr)
                continue;
            error += patch_errors[i];
            n_meas += patch_measurements[i];
        }

        error = n_meas ? error / n_meas : std::numeric_limits<float>::infinity();

        compute_jacobian_time += omp_get_wtime() - t1;

        // printf("\nPYRAMID LEVEL %i\n---------------\n", level);
        // std::cout << "It. " << iteration
        //           << "\t last_error = " << last_error
        //           << "\t new_error = " << error
        //           << std::endl;

        double t3 = omp_get_wtime();

        // A single common-prior linearization of the finest level only.
        // Pyramid levels reuse pixels and must not be counted as independent factors.
        if (measurement_only) {
            if (level == 0 && n_meas > 0 && std::isfinite(error)) {
                measurement_information = (H_sub.transpose() * H_sub) / img_point_cov;
                measurement_gradient = (H_sub.transpose() * z) / img_point_cov;
                measurement_pixels = n_meas;
                measurement_mse = error;
            }
            return;
        }

        // FASTLIVO_DIAG_BEGIN iteration_before_updateState
        std::vector<double> diag_record;
        if (diag_enabled) {
            diag_record = {0.0,
                           7.0,
                           0.0,
                           static_cast<double>(total_points),
                           static_cast<double>(n_meas),
                           img_point_cov,
                           static_cast<double>(last_error),
                           static_cast<double>(error),
                           std::numeric_limits<double>::quiet_NaN(),
                           0.0,
                           0.0,
                           static_cast<double>(H_DIM)};
            fastlivo_diag::state(diag_record, *state_propagat);
            fastlivo_diag::state(diag_record, *state);
            fastlivo_diag::append(diag_record, state->cov);
        }

        // FASTLIVO_DIAG_END iteration_before_updateState
        if (error <= last_error) {
            last_error = error;

            // K = (H.transpose() / img_point_cov * H + state->cov.inverse()).inverse() * H.transpose() / img_point_cov; auto
            // vec = (*state_propagat) - (*state); G = K*H;
            // (*state) += (-K*z + vec - G*vec);

            auto &&H_sub_T = H_sub.transpose();
            H_T_H.setZero();
            decltype(G) candidate = decltype(G)::Zero();
            H_T_H.block<7, 7>(0, 0) = H_sub_T * H_sub;
            MD(DIM_STATE, DIM_STATE) &&K_1 =
                (H_T_H + (state->cov / img_point_cov).inverse()).inverse();
            auto &&HTz = H_sub_T * z;
            // K = K_1.block<DIM_STATE,6>(0,0) * H_sub_T;
            auto vec = (*state_propagat) - (*state);
            candidate.block<DIM_STATE, 7>(0, 0) = K_1.block<DIM_STATE, 7>(0, 0) * H_T_H.block<7, 7>(0, 0);
            MD(DIM_STATE, 1)
            solution = -K_1.block<DIM_STATE, 7>(0, 0) * HTz + vec -
                       candidate.block<DIM_STATE, 7>(0, 0) * vec.block<7, 1>(0, 0);

            if (!checkpoint.advance(solution, candidate)) break;
            // FASTLIVO_DIAG_BEGIN iteration_accepted_updateState
            if (diag_enabled) {
                diag_record[9] = 1.0;
                fastlivo_diag::append(diag_record, H_T_H.block<7, 7>(0, 0) / img_point_cov);
                fastlivo_diag::append(diag_record, HTz / img_point_cov);
                fastlivo_diag::append(diag_record, solution);
            }
            // FASTLIVO_DIAG_END iteration_accepted_updateState

            auto &&rot_add = solution.block<3, 1>(0, 0);
            auto &&t_add = solution.block<3, 1>(3, 0);

            auto &&expo_add = solution.block<1, 1>(6, 0);
            // if ((rot_add.norm() * 57.3f < 0.001f) && (t_add.norm() * 100.0f < 0.001f) && (expo_add.norm() < 0.001f)) EKF_end = true;
            if ((rot_add.norm() * 57.3f < 0.001f) && (t_add.norm() * 100.0f < 0.001f))
                EKF_end = true;
        } else {
            checkpoint.rollback();
            // FASTLIVO_DIAG_BEGIN iteration_rollback_updateState
            if (diag_enabled) {
                diag_record[9] = 0.0;
                const Eigen::MatrixXd diagnostic_M = (H_sub.transpose() * H_sub) / img_point_cov;
                const Eigen::VectorXd diagnostic_HTz = (H_sub.transpose() * z) / img_point_cov;
                fastlivo_diag::append(diag_record, diagnostic_M);
                fastlivo_diag::append(diag_record, diagnostic_HTz);
                diag_record.insert(diag_record.end(), DIM_STATE,
                                   std::numeric_limits<double>::quiet_NaN());
            }
            // FASTLIVO_DIAG_END iteration_rollback_updateState

            EKF_end = true;
        }

        // FASTLIVO_DIAG_BEGIN iteration_after_updateState
        if (diag_enabled) {
            diag_record[10] = EKF_end ? 1.0 : 0.0;
            if (n_meas == 0)
                diag_record[2] = 4.0;
            else if (!std::isfinite(error))
                diag_record[2] = 5.0;
            fastlivo_diag::state(diag_record, *state);
            fastlivo_diag::append(diag_record, state->cov);
            diag_log.emit(201, iteration, level, std::move(diag_record));
            if (diag_log.detail() &&
                (iteration == 0 || EKF_end || iteration == max_iterations - 1)) {
                std::vector<double> pixels{0.0, static_cast<double>(H_DIM), 7.0,
                                           static_cast<double>(n_meas), img_point_cov};
                fastlivo_diag::append(pixels, H_sub);
                fastlivo_diag::append(pixels, z);
                diag_log.emit(203, iteration, level, std::move(pixels));
            }
        }
        // FASTLIVO_DIAG_END iteration_after_updateState
        update_ekf_time += omp_get_wtime() - t3;

        if (iteration == max_iterations || EKF_end)
            break;
    }
    // if (state->inv_expo_time < 0.0)  {ROS_ERROR("reset expo time!!!!!!!!!!\n"); state->inv_expo_time = 0.0;}
    last_frame_ekf_updated = last_frame_ekf_updated || checkpoint.retained;
}

void VIOManager::updateFrameState(StatesGroup state) {
    M3D Rwi(state.rot_end);
    V3D Pwi(state.pos_end);
    Rcw = Rci * Rwi.transpose();
    Pcw = -Rci * Rwi.transpose() * Pwi + Pci;
    new_frame_->T_f_w_ = SE3(Eigen::Quaterniond(Rcw).normalized().toRotationMatrix(),
                             Pcw); // avoid R is not orthogonal
}

void VIOManager::processFrame(cv::Mat &img, vector<pointWithVar> &pg,
                              const unordered_map<VOXEL_LOCATION, VoxelOctoTree *> &feat_map,
                              double img_time) {
    last_frame_ekf_updated = false;
    measurement_information.setZero(); measurement_gradient.setZero();
    measurement_pixels = 0; measurement_mse = 0.;

    // FASTLIVO_DIAG_BEGIN empty_image
    if (fastlivo_diag::Logger::instance().enabled() && img.empty())
        fastlivo_diag::Logger::instance().emit(200, -1, -1, std::vector<double>{0.0, 1.0});
    // FASTLIVO_DIAG_END empty_image
    if (img.empty()) { /* printf("[ VIO ] Empty Image, skipping frame!\n"); */
        // 空图像跳过当前帧时先清空视觉子图缓存与检索表，
        // 防止体素桶被外部销毁后残留悬空 VisualPoint 指针。
        clearVisualSubmapCaches();
        sub_feat_map.clear();
        return;
    }
    if (width != img.cols || height != img.rows) {
        cv::resize(img, img,
                   cv::Size(img.cols * image_resize_factor, img.rows * image_resize_factor), 0, 0,
                   CV_INTER_LINEAR);
    }
    if (img.cols != width || img.rows != height || img.type() != CV_8UC3)
        throw std::invalid_argument("VIO image does not match calibrated BGR8 geometry");
    img_rgb = img.clone();
    img_cp = img.clone();
    // img_test = img.clone();

    if (img.channels() == 3)
        cv::cvtColor(img, img, CV_BGR2GRAY);

    // printf("[ VIO Debug ] 1: before Frame\n"); fflush(stdout);
    new_frame_.reset(new Frame(cam, img));
    // FASTLIVO_DIAG_BEGIN frame_identity
    if (fastlivo_diag::Logger::instance().enabled())
        diagnostic_frame_stamps_[new_frame_->id_] =
            fastlivo_diag::Logger::instance().context().stamp_ns * 1e-9;
    // FASTLIVO_DIAG_END frame_identity

    // printf("[ VIO Debug ] 2: before updateFrameState\n"); fflush(stdout);
    updateFrameState(*state);

    // printf("[ VIO Debug ] 3: before resetGrid\n"); fflush(stdout);
    resetGrid();
    // printf("[ VIO Debug ] 4: before retrieveFromVisualSparseMap\n"); fflush(stdout);
    retrieveFromVisualSparseMap(img, pg, feat_map);
    // printf("[ VIO Debug ] 5: before computeJacobian\n"); fflush(stdout);
    computeJacobianAndUpdateEKF(img);
    if (measurement_only) return; // Finalize references only after the shared update.
    // printf("[ VIO Debug ] 6: before generateVisualMapPoints\n"); fflush(stdout);
    generateVisualMapPoints(img, pg);
    // printf("[ VIO Debug ] 7: before updateVisualMapPoints\n"); fflush(stdout);
    updateVisualMapPoints(img);
    // printf("[ VIO Debug ] 8: done\n"); fflush(stdout);

    if (colmap_output_en)
        dumpDataForColmap();

    frame_count++;
    // ave_total = ave_total * (frame_count - 1) / frame_count + (t7 - t1 - (t5 - t4)) / frame_count;  // debug: removed

    // printf("[ VIO ] feat_map.size(): %zu\n", feat_map.size());
    // printf("\033[1;32m[ VIO time ]: current frame: retrieveFromVisualSparseMap time: %.6lf secs.\033[0m\n", t2 - t1);
    // printf("\033[1;32m[ VIO time ]: current frame: computeJacobianAndUpdateEKF time: %.6lf secs, comp H: %.6lf secs, ekf: %.6lf secs.\033[0m\n", t3 - t2, computeH, ekf_time);
    // printf("\033[1;32m[ VIO time ]: current frame: generateVisualMapPoints time: %.6lf secs.\033[0m\n", t4 - t3);
    // printf("\033[1;32m[ VIO time ]: current frame: updateVisualMapPoints time: %.6lf secs.\033[0m\n", t6 - t5);
    // printf("\033[1;32m[ VIO time ]: current frame: updateReferencePatch time: %.6lf secs.\033[0m\n", t7 - t6);
    // printf("\033[1;32m[ VIO time ]: current total time: %.6lf, average total time: %.6lf secs.\033[0m\n", t7 - t1 - (t5 - t4), ave_total);

    // ave_build_residual_time = ave_build_residual_time * (frame_count - 1) / frame_count + (t2 - t1) / frame_count;
    // ave_ekf_time = ave_ekf_time * (frame_count - 1) / frame_count + (t3 - t2) / frame_count;

    // cout << BLUE << "ave_build_residual_time: " << ave_build_residual_time << RESET << endl;
    // cout << BLUE << "ave_ekf_time: " << ave_ekf_time << RESET << endl;

    // std::string text = std::to_string(int(1 / (t7 - t1 - (t5 - t4)))) + " HZ";
    // cv::Point2f origin;
    // origin.x = 20;
    // origin.y = 20;
    // cv::putText(img_cp, text, origin, cv::FONT_HERSHEY_COMPLEX, 0.6, cv::Scalar(255, 255, 255), 1, 8, 0);
}

void VIOManager::finishMeasurementFrame(std::vector<pointWithVar> &points) {
    if (!measurement_only || !new_frame_) throw std::logic_error("no prepared native measurement frame");
    updateFrameState(*state);
    generateVisualMapPoints(new_frame_->img_, points);
    updateVisualMapPoints(new_frame_->img_);
    ++frame_count;
}
