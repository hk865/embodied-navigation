/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

// VIO 仿射 warp 与 patch 投影实现：仿射矩阵、warp 采样、最优搜索层、NCC、
// 图像 patch 与插值像素提取，以及参考 patch 到当前帧的投影可视化。
#include "vio.h"
#include "visual_iteration.h"
// FASTLIVO_DIAG_BEGIN include
#include "diagnostics.h"
#include <limits>
// FASTLIVO_DIAG_END include

using namespace Eigen;
void VIOManager::getImagePatch(cv::Mat img, V2D pc, float *patch_tmp, int level) {
    const float u_ref = pc[0];
    const float v_ref = pc[1];
    const int scale = (1 << level);
    if (!live_visual::patch_fits(pc.x(), pc.y(), scale, patch_size, img.cols, img.rows, false)) {
        std::fill_n(patch_tmp + level * patch_size_total, patch_size_total, 0.f);
        return;
    }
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
                           (v_ref_i - patch_size_half * scale + x * scale) * width +
                           (u_ref_i - patch_size_half * scale);
        for (int y = 0; y < patch_size; y++, img_ptr += scale) {
            patch_tmp[patch_size_total * level + x * patch_size + y] =
                w_ref_tl * img_ptr[0] + w_ref_tr * img_ptr[scale] +
                w_ref_bl * img_ptr[scale * width] + w_ref_br * img_ptr[scale * width + scale];
        }
    }
}

V3F VIOManager::getInterpolatedPixel(cv::Mat img, V2D pc) {
    const float u_ref = pc[0];
    const float v_ref = pc[1];
    const int u_ref_i = floorf(pc[0]);
    const int v_ref_i = floorf(pc[1]);
    const float subpix_u_ref = (u_ref - u_ref_i);
    const float subpix_v_ref = (v_ref - v_ref_i);
    const float w_ref_tl = (1.0 - subpix_u_ref) * (1.0 - subpix_v_ref);
    const float w_ref_tr = subpix_u_ref * (1.0 - subpix_v_ref);
    const float w_ref_bl = (1.0 - subpix_u_ref) * subpix_v_ref;
    const float w_ref_br = subpix_u_ref * subpix_v_ref;
    uint8_t *img_ptr = (uint8_t *)img.data + ((v_ref_i)*width + (u_ref_i)) * 3;
    float B = w_ref_tl * img_ptr[0] + w_ref_tr * img_ptr[0 + 3] + w_ref_bl * img_ptr[width * 3] +
              w_ref_br * img_ptr[width * 3 + 0 + 3];
    float G = w_ref_tl * img_ptr[1] + w_ref_tr * img_ptr[1 + 3] +
              w_ref_bl * img_ptr[1 + width * 3] + w_ref_br * img_ptr[width * 3 + 1 + 3];
    float R = w_ref_tl * img_ptr[2] + w_ref_tr * img_ptr[2 + 3] +
              w_ref_bl * img_ptr[2 + width * 3] + w_ref_br * img_ptr[width * 3 + 2 + 3];
    V3F pixel(B, G, R);
    return pixel;
}

void VIOManager::getWarpMatrixAffineHomography(const vk::AbstractCamera &cam, const V2D &px_ref,
                                               const V3D &xyz_ref, const V3D &normal_ref,
                                               const SE3<double> &T_cur_ref, const int level_ref,
                                               Matrix2d &A_cur_ref) {
    // create homography matrix
    const V3D t = T_cur_ref.inverse().translation();
    const Eigen::Matrix3d H_cur_ref =
        T_cur_ref.rotationMatrix() *
        (normal_ref.dot(xyz_ref) * Eigen::Matrix3d::Identity() - t * normal_ref.transpose());
    // Compute affine warp matrix A_ref_cur using homography projection
    const int kHalfPatchSize = 4;
    V3D f_du_ref(cam.cam2world(px_ref + Eigen::Vector2d(kHalfPatchSize, 0) * (1 << level_ref)));
    V3D f_dv_ref(cam.cam2world(px_ref + Eigen::Vector2d(0, kHalfPatchSize) * (1 << level_ref)));
    //   f_du_ref = f_du_ref/f_du_ref[2];
    //   f_dv_ref = f_dv_ref/f_dv_ref[2];
    const V3D f_cur(H_cur_ref * xyz_ref);
    const V3D f_du_cur = H_cur_ref * f_du_ref;
    const V3D f_dv_cur = H_cur_ref * f_dv_ref;
    V2D px_cur(cam.world2cam(f_cur));
    V2D px_du_cur(cam.world2cam(f_du_cur));
    V2D px_dv_cur(cam.world2cam(f_dv_cur));
    A_cur_ref.col(0) = (px_du_cur - px_cur) / kHalfPatchSize;
    A_cur_ref.col(1) = (px_dv_cur - px_cur) / kHalfPatchSize;
}

void VIOManager::getWarpMatrixAffine(const vk::AbstractCamera &cam, const Vector2d &px_ref,
                                     const Vector3d &f_ref, const double depth_ref,
                                     const SE3<double> &T_cur_ref, const int level_ref,
                                     const int pyramid_level, const int halfpatch_size,
                                     Matrix2d &A_cur_ref) {
    // Compute affine warp matrix A_ref_cur
    const Vector3d xyz_ref(f_ref * depth_ref);
    Vector3d xyz_du_ref(cam.cam2world(px_ref + Vector2d(halfpatch_size, 0) * (1 << level_ref) *
                                                   (1 << pyramid_level)));
    Vector3d xyz_dv_ref(cam.cam2world(px_ref + Vector2d(0, halfpatch_size) * (1 << level_ref) *
                                                   (1 << pyramid_level)));
    xyz_du_ref *= xyz_ref[2] / xyz_du_ref[2];
    xyz_dv_ref *= xyz_ref[2] / xyz_dv_ref[2];
    const Vector2d px_cur(cam.world2cam(T_cur_ref * (xyz_ref)));
    const Vector2d px_du(cam.world2cam(T_cur_ref * (xyz_du_ref)));
    const Vector2d px_dv(cam.world2cam(T_cur_ref * (xyz_dv_ref)));
    A_cur_ref.col(0) = (px_du - px_cur) / halfpatch_size;
    A_cur_ref.col(1) = (px_dv - px_cur) / halfpatch_size;
}

void VIOManager::warpAffine(const Matrix2d &A_cur_ref, const cv::Mat &img_ref,
                            const Vector2d &px_ref, const int level_ref, const int search_level,
                            const int pyramid_level, const int halfpatch_size, float *patch) {
    const int patch_size = halfpatch_size * 2;
    const Matrix2f A_ref_cur = A_cur_ref.inverse().cast<float>();
    if (isnan(A_ref_cur(0, 0))) {
        printf("Affine warp is NaN, probably camera has no translation\n"); // TODO
        return;
    }

    float *patch_ptr = patch;
    for (int y = 0; y < patch_size; ++y) {
        for (int x = 0; x < patch_size; ++x) //, ++patch_ptr)
        {
            Vector2f px_patch(x - halfpatch_size, y - halfpatch_size);
            px_patch *= (1 << search_level);
            px_patch *= (1 << pyramid_level);
            const Vector2f px(A_ref_cur * px_patch + px_ref.cast<float>());
            if (!px.allFinite() || px[0] < 0 || px[1] < 0 || px[0] >= img_ref.cols - 1 || px[1] >= img_ref.rows - 1)
                patch_ptr[patch_size_total * pyramid_level + y * patch_size + x] = 0;
            else
                patch_ptr[patch_size_total * pyramid_level + y * patch_size + x] =
                    (float)vk::interpolateMat_8u(img_ref, px[0], px[1]);
        }
    }
}

int VIOManager::getBestSearchLevel(const Matrix2d &A_cur_ref, const int max_level) {
    // Compute patch level in other image
    int search_level = 0;
    double D = A_cur_ref.determinant();
    while (D > 3.0 && search_level < max_level) {
        search_level += 1;
        D *= 0.25;
    }
    return search_level;
}

double VIOManager::calculateNCC(float *ref_patch, float *cur_patch, int patch_size) {
    double sum_ref = std::accumulate(ref_patch, ref_patch + patch_size, 0.0);
    double mean_ref = sum_ref / patch_size;

    double sum_cur = std::accumulate(cur_patch, cur_patch + patch_size, 0.0);
    double mean_curr = sum_cur / patch_size;

    double numerator = 0, demoniator1 = 0, demoniator2 = 0;
    for (int i = 0; i < patch_size; i++) {
        double n = (ref_patch[i] - mean_ref) * (cur_patch[i] - mean_curr);
        numerator += n;
        demoniator1 += (ref_patch[i] - mean_ref) * (ref_patch[i] - mean_ref);
        demoniator2 += (cur_patch[i] - mean_curr) * (cur_patch[i] - mean_curr);
    }
    // NCC in [-1, 1]; the 1e-10 term only guards the zero-variance denominator.
    return numerator / sqrt(demoniator1 * demoniator2 + 1e-10);
}

void VIOManager::projectPatchFromRefToCur(
    const unordered_map<VOXEL_LOCATION, VoxelOctoTree *> &plane_map) {
    if (total_points == 0)
        return;
    // if(new_frame_->id_ != 2) return; //124

    int patch_size = 25;
    string dir = string(ROOT_DIR) + "Log/ref_cur_combine/";

    cv::Mat result = cv::Mat::zeros(height, width, CV_8UC1);
    cv::Mat result_normal = cv::Mat::zeros(height, width, CV_8UC1);
    cv::Mat result_dense = cv::Mat::zeros(height, width, CV_8UC1);

    cv::Mat img_photometric_error = new_frame_->img_.clone();

    uchar *it = (uchar *)result.data;
    uchar *it_normal = (uchar *)result_normal.data;
    uchar *it_dense = (uchar *)result_dense.data;

    struct pixel_member {
        Vector2f pixel_pos;
        uint8_t pixel_value;
    };

    int num = 0;
    for (int i = 0; i < visual_submap->voxel_points.size(); i++) {
        VisualPoint *pt = visual_submap->voxel_points[i];

        if (pt->is_normal_initialized_) {
            Feature *ref_ftr;
            ref_ftr = pt->ref_patch;
            // Feature* ref_ftr;
            V2D pc(new_frame_->w2c(pt->pos_));
            V2D pc_prior(new_frame_->w2c_prior(pt->pos_));

            V3D norm_vec(ref_ftr->T_f_w_.rotationMatrix() * pt->normal_);
            V3D pf(ref_ftr->T_f_w_ * pt->pos_);

            if (pf.dot(norm_vec) < 0)
                norm_vec = -norm_vec;

            // norm_vec << norm_vec(1), norm_vec(0), norm_vec(2);
            cv::Mat img_cur = new_frame_->img_;
            cv::Mat img_ref = ref_ftr->img_;

            SE3 T_cur_ref = new_frame_->T_f_w_ * ref_ftr->T_f_w_.inverse();
            Matrix2d A_cur_ref;
            getWarpMatrixAffineHomography(*cam, ref_ftr->px_, pf, norm_vec, T_cur_ref, 0,
                                          A_cur_ref);

            // const Matrix2f A_ref_cur = A_cur_ref.inverse().cast<float>();
            int search_level = getBestSearchLevel(A_cur_ref.inverse(), 2);

            double D = A_cur_ref.determinant();
            if (D > 3)
                continue;

            num++;

            cv::Mat ref_cur_combine_temp;
            int radius = 20;
            cv::hconcat(img_cur, img_ref, ref_cur_combine_temp);
            cv::cvtColor(ref_cur_combine_temp, ref_cur_combine_temp, CV_GRAY2BGR);

            getImagePatch(img_cur, pc, patch_buffer.data(), 0);

            float error_est = 0.0;
            float error_gt = 0.0;

            for (int ind = 0; ind < patch_size_total; ind++) {
                error_est += (ref_ftr->inv_expo_time_ * visual_submap->warp_patch[i][ind] -
                              state->inv_expo_time * patch_buffer[ind]) *
                             (ref_ftr->inv_expo_time_ * visual_submap->warp_patch[i][ind] -
                              state->inv_expo_time * patch_buffer[ind]);
            }
            std::string ref_est = "ref_est " + std::to_string(1.0 / ref_ftr->inv_expo_time_);
            std::string cur_est = "cur_est " + std::to_string(1.0 / state->inv_expo_time);
            std::string cur_propa = "cur_gt " + std::to_string(error_gt);
            std::string cur_optimize = "cur_est " + std::to_string(error_est);

            cv::putText(ref_cur_combine_temp, ref_est,
                        cv::Point2f(ref_ftr->px_[0] + img_cur.cols - 40, ref_ftr->px_[1] + 40),
                        cv::FONT_HERSHEY_COMPLEX, 0.4, cv::Scalar(0, 255, 0), 1, 8, 0);

            cv::putText(ref_cur_combine_temp, cur_est, cv::Point2f(pc[0] - 40, pc[1] + 40),
                        cv::FONT_HERSHEY_COMPLEX, 0.4, cv::Scalar(0, 255, 0), 1, 8, 0);
            cv::putText(ref_cur_combine_temp, cur_propa, cv::Point2f(pc[0] - 40, pc[1] + 60),
                        cv::FONT_HERSHEY_COMPLEX, 0.4, cv::Scalar(0, 0, 255), 1, 8, 0);
            cv::putText(ref_cur_combine_temp, cur_optimize, cv::Point2f(pc[0] - 40, pc[1] + 80),
                        cv::FONT_HERSHEY_COMPLEX, 0.4, cv::Scalar(0, 255, 0), 1, 8, 0);

            cv::rectangle(
                ref_cur_combine_temp,
                cv::Point2f(ref_ftr->px_[0] + img_cur.cols - radius, ref_ftr->px_[1] - radius),
                cv::Point2f(ref_ftr->px_[0] + img_cur.cols + radius, ref_ftr->px_[1] + radius),
                cv::Scalar(0, 0, 255), 1);
            cv::rectangle(ref_cur_combine_temp, cv::Point2f(pc[0] - radius, pc[1] - radius),
                          cv::Point2f(pc[0] + radius, pc[1] + radius), cv::Scalar(0, 255, 0), 1);
            cv::rectangle(ref_cur_combine_temp,
                          cv::Point2f(pc_prior[0] - radius, pc_prior[1] - radius),
                          cv::Point2f(pc_prior[0] + radius, pc_prior[1] + radius),
                          cv::Scalar(255, 255, 255), 1);
            cv::circle(ref_cur_combine_temp,
                       cv::Point2f(ref_ftr->px_[0] + img_cur.cols, ref_ftr->px_[1]), 1,
                       cv::Scalar(0, 0, 255), -1, 8);
            cv::circle(ref_cur_combine_temp, cv::Point2f(pc[0], pc[1]), 1, cv::Scalar(0, 255, 0),
                       -1, 8);
            cv::circle(ref_cur_combine_temp, cv::Point2f(pc_prior[0], pc_prior[1]), 1,
                       cv::Scalar(255, 255, 255), -1, 8);
            cv::imwrite(dir + std::to_string(new_frame_->id_) + "_" + std::to_string(ref_ftr->id_) +
                            "_" + std::to_string(num) + ".png",
                        ref_cur_combine_temp);

            std::vector<std::vector<pixel_member>> pixel_warp_matrix;

            for (int y = 0; y < patch_size; ++y) {
                vector<pixel_member> pixel_warp_vec;
                for (int x = 0; x < patch_size; ++x) //, ++patch_ptr)
                {
                    Vector2f px_patch(x - patch_size / 2, y - patch_size / 2);
                    px_patch *= (1 << search_level);
                    const Vector2f px_ref(px_patch + ref_ftr->px_.cast<float>());
                    uint8_t pixel_value =
                        (uint8_t)vk::interpolateMat_8u(img_ref, px_ref[0], px_ref[1]);

                    const Vector2f px(A_cur_ref.cast<float>() * px_patch + pc.cast<float>());
                    if (px[0] < 0 || px[1] < 0 || px[0] >= img_cur.cols - 1 ||
                        px[1] >= img_cur.rows - 1)
                        continue;
                    else {
                        pixel_member pixel_warp;
                        pixel_warp.pixel_pos << px[0], px[1];
                        pixel_warp.pixel_value = pixel_value;
                        pixel_warp_vec.push_back(pixel_warp);
                    }
                }
                pixel_warp_matrix.push_back(pixel_warp_vec);
            }

            float x_min = 1000;
            float y_min = 1000;
            float x_max = 0;
            float y_max = 0;

            for (int i = 0; i < pixel_warp_matrix.size(); i++) {
                vector<pixel_member> pixel_warp_row = pixel_warp_matrix[i];
                for (int j = 0; j < pixel_warp_row.size(); j++) {
                    float x_temp = pixel_warp_row[j].pixel_pos[0];
                    float y_temp = pixel_warp_row[j].pixel_pos[1];
                    if (x_temp < x_min)
                        x_min = x_temp;
                    if (y_temp < y_min)
                        y_min = y_temp;
                    if (x_temp > x_max)
                        x_max = x_temp;
                    if (y_temp > y_max)
                        y_max = y_temp;
                }
            }
            int x_min_i = floor(x_min);
            int y_min_i = floor(y_min);
            int x_max_i = ceil(x_max);
            int y_max_i = ceil(y_max);
            Matrix2f A_cur_ref_Inv = A_cur_ref.inverse().cast<float>();
            for (int i = x_min_i; i < x_max_i; i++) {
                for (int j = y_min_i; j < y_max_i; j++) {
                    Eigen::Vector2f pc_temp(i, j);
                    Vector2f px_patch = A_cur_ref_Inv * (pc_temp - pc.cast<float>());
                    if (px_patch[0] > (-patch_size / 2 * (1 << search_level)) &&
                        px_patch[0] < (patch_size / 2 * (1 << search_level)) &&
                        px_patch[1] > (-patch_size / 2 * (1 << search_level)) &&
                        px_patch[1] < (patch_size / 2 * (1 << search_level))) {
                        const Vector2f px_ref(px_patch + ref_ftr->px_.cast<float>());
                        uint8_t pixel_value =
                            (uint8_t)vk::interpolateMat_8u(img_ref, px_ref[0], px_ref[1]);
                        it_normal[width * j + i] = pixel_value;
                    }
                }
            }
        }
    }
    for (int i = 0; i < visual_submap->voxel_points.size(); i++) {
        VisualPoint *pt = visual_submap->voxel_points[i];

        if (!pt->is_normal_initialized_)
            continue;

        Feature *ref_ftr;
        V2D pc(new_frame_->w2c(pt->pos_));
        ref_ftr = pt->ref_patch;

        Matrix2d A_cur_ref;
        getWarpMatrixAffine(*cam, ref_ftr->px_, ref_ftr->f_, (ref_ftr->pos() - pt->pos_).norm(),
                            new_frame_->T_f_w_ * ref_ftr->T_f_w_.inverse(), 0, 0, patch_size_half,
                            A_cur_ref);
        int search_level = getBestSearchLevel(A_cur_ref.inverse(), 2);
        double D = A_cur_ref.determinant();
        if (D > 3)
            continue;

        cv::Mat img_cur = new_frame_->img_;
        cv::Mat img_ref = ref_ftr->img_;
        for (int y = 0; y < patch_size; ++y) {
            for (int x = 0; x < patch_size; ++x) //, ++patch_ptr)
            {
                Vector2f px_patch(x - patch_size / 2, y - patch_size / 2);
                px_patch *= (1 << search_level);
                const Vector2f px_ref(px_patch + ref_ftr->px_.cast<float>());
                uint8_t pixel_value = (uint8_t)vk::interpolateMat_8u(img_ref, px_ref[0], px_ref[1]);

                const Vector2f px(A_cur_ref.cast<float>() * px_patch + pc.cast<float>());
                if (px[0] < 0 || px[1] < 0 || px[0] >= img_cur.cols - 1 ||
                    px[1] >= img_cur.rows - 1)
                    continue;
                else {
                    int col = int(px[0]);
                    int row = int(px[1]);
                    it[width * row + col] = pixel_value;
                }
            }
        }
    }
    cv::Mat ref_cur_combine;
    cv::Mat ref_cur_combine_normal;
    cv::Mat ref_cur_combine_error;

    cv::hconcat(result, new_frame_->img_, ref_cur_combine);
    cv::hconcat(result_normal, new_frame_->img_, ref_cur_combine_normal);

    cv::cvtColor(ref_cur_combine, ref_cur_combine, CV_GRAY2BGR);
    cv::cvtColor(ref_cur_combine_normal, ref_cur_combine_normal, CV_GRAY2BGR);
    cv::absdiff(img_photometric_error, result_normal, img_photometric_error);
    cv::hconcat(img_photometric_error, new_frame_->img_, ref_cur_combine_error);

    cv::imwrite(dir + std::to_string(new_frame_->id_) + "_0_" + ".png", ref_cur_combine);
    cv::imwrite(dir + std::to_string(new_frame_->id_) + +"_0_" +
                    "photometric"
                    ".png",
                ref_cur_combine_error);
    cv::imwrite(dir + std::to_string(new_frame_->id_) + "_0_" + "normal" + ".png",
                ref_cur_combine_normal);
}
