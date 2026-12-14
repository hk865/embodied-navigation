/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

// VIO 稀疏地图点检索实现：把视觉子地图的参考 patch 投到当前帧并做
// 极线/仿射搜索与光度一致性筛选。
#include "vio.h"
#include "visual_iteration.h"
// FASTLIVO_DIAG_BEGIN include
#include "diagnostics.h"
#include <limits>
// FASTLIVO_DIAG_END include

using namespace Eigen;
void VIOManager::retrieveFromVisualSparseMap(
    cv::Mat img, vector<pointWithVar> &pg,
    const unordered_map<VOXEL_LOCATION, VoxelOctoTree *> &plane_map) {
    // FASTLIVO_DIAG_BEGIN retrieval_init
    auto &diag_log = fastlivo_diag::Logger::instance();
    const bool diag_enabled = diag_log.detail();
    std::vector<double> diag_counts;
    if (diag_enabled) {
        diag_counts.assign(24, 0.0);
        diag_counts[0] = 1;                        // phase retrieval
        diag_counts[1] = feat_map.empty() ? 2 : 0; // empty map skip
        diag_counts[2] = new_frame_->id_;
        diag_counts[3] = pg.size();
        diag_counts[4] = feat_map.size();
        for (const auto &entry : feat_map)
            diag_counts[5] += entry.second->voxel_points.size();
        diag_counts[18] = ncc_en ? 0 : std::numeric_limits<double>::quiet_NaN();
        diag_counts[19] = ncc_en ? 1 : 0;
        diag_counts[20] = ncc_en ? 0 : std::numeric_limits<double>::quiet_NaN();
        diag_counts[21] = normal_en ? 1 : 0;
        diag_counts[22] = raycast_en ? 1 : 0;
        if (feat_map.empty()) {
            diag_counts[23] = 0;
            diag_log.emit(200, -1, -1, std::move(diag_counts));
        }
    }
    // FASTLIVO_DIAG_END retrieval_init

    if (feat_map.size() <= 0) {
        // 视觉地图已经为空：上一帧遗留的子图向量、逐像素检索表与追加表里只保存
        // 非拥有指针，必须在这里做与正常路径相同的收束，否则后续帧会解引用已销毁的
        // 视觉点（最后一个体素桶被退役后尤其危险）。
        clearVisualSubmapCaches();
        // 与正常路径一致地清空逐帧子键表，保证下一帧从零开始干净重建。
        sub_feat_map.clear();
        return;
    }
    double ts0 = omp_get_wtime();

    // pg_down->reserve(feat_map.size());
    // downSizeFilter.setInputCloud(pg);
    // downSizeFilter.filter(*pg_down);

    // resetRvizDisplay();
    visual_submap->reset();

    // Controls whether to include the visual submap from the previous frame.
    sub_feat_map.clear();

    float voxel_size = 0.5;

    if (!normal_en)
        warp_map.clear();

    cv::Mat depth_img = cv::Mat::zeros(height, width, CV_32FC1);
    float *it = (float *)depth_img.data;

    // float it[height * width] = {0.0};

    // double t_insert, t_depth, t_position;
    // t_insert=t_depth=t_position=0;

    int loc_xyz[3];

    // printf("A0. initial depthmap: %.6lf \n", omp_get_wtime() - ts0);
    // double ts1 = omp_get_wtime();

    // printf("pg size: %zu \n", pg.size());

    for (int i = 0; i < pg.size(); i++) {
        // double t0 = omp_get_wtime();

        V3D pt_w = pg[i].point_w;

    for (int j = 0; j < 3; j++)
    {
      loc_xyz[j] = floor(pt_w[j] / voxel_size);
      // floor() already handles negative coordinates; shared insertion/retrieval key.
    }
    VOXEL_LOCATION position(loc_xyz[0], loc_xyz[1], loc_xyz[2]);

        // t_position += omp_get_wtime()-t0;
        // double t1 = omp_get_wtime();

        auto iter = sub_feat_map.find(position);
        if (iter == sub_feat_map.end()) {
            sub_feat_map[position] = 0;
        } else {
            iter->second = 0;
        }

        // t_insert += omp_get_wtime()-t1;
        // double t2 = omp_get_wtime();

        V3D pt_c(new_frame_->w2f(pt_w));

        if (pt_c[2] > 0) {
            V2D px;
            // px[0] = fx * pt_c[0]/pt_c[2] + cx;
            // px[1] = fy * pt_c[1]/pt_c[2]+ cy;
            px = new_frame_->cam_->world2cam(pt_c);

            if (live_visual::inside_image(px.x(), px.y(), width, height) &&
                new_frame_->cam_->isInFrame(px.cast<int>(), border)) {
                // cv::circle(img_cp, cv::Point2f(px[0], px[1]), 3, cv::Scalar(0, 0, 255), -1, 8);
                float depth = pt_c[2];
                int col = int(px[0]);
                int row = int(px[1]);
                it[width * row + col] = depth;
            }
        }
        // t_depth += omp_get_wtime()-t2;
    }

    // imshow("depth_img", depth_img);
    // printf("A1: %.6lf \n", omp_get_wtime() - ts1);
    // printf("A11. calculate pt position: %.6lf \n", t_position);
    // printf("A12. sub_postion.insert(position): %.6lf \n", t_insert);
    // printf("A13. generate depth map: %.6lf \n", t_depth);
    // printf("A. projection: %.6lf \n", omp_get_wtime() - ts0);

    // double t1 = omp_get_wtime();
    vector<VOXEL_LOCATION> DeleteKeyList;

    for (auto &iter : sub_feat_map) {
        VOXEL_LOCATION position = iter.first;

        // double t4 = omp_get_wtime();
        auto corre_voxel = feat_map.find(position);
        // double t5 = omp_get_wtime();

        if (corre_voxel != feat_map.end()) {
            bool voxel_in_fov = false;
            std::vector<VisualPoint *> &voxel_points = corre_voxel->second->voxel_points;
            int voxel_num = voxel_points.size();

            for (int i = 0; i < voxel_num; i++) {
                VisualPoint *pt = voxel_points[i];
                // FASTLIVO_DIAG_BEGIN candidate_main
                if (diag_enabled) {
                    diag_counts[7]++;
                    if (pt == nullptr)
                        diag_counts[8]++;
                    else if (pt->obs_.empty())
                        diag_counts[9]++;
                }
                // FASTLIVO_DIAG_END candidate_main

                if (pt == nullptr)
                    continue;
                if (pt->obs_.size() == 0)
                    continue;

                V3D norm_vec(new_frame_->T_f_w_.rotationMatrix() * pt->normal_);
                V3D dir(new_frame_->T_f_w_ * pt->pos_);

                // FASTLIVO_DIAG_BEGIN behind_camera
                if (diag_enabled && dir[2] < 0)
                    diag_counts[10]++;
                // FASTLIVO_DIAG_END behind_camera
                if (dir[2] < 0)
                    continue;
                // dir.normalize();
                // if (dir.dot(norm_vec) <= 0.17) continue; // 0.34 70 degree  0.17 80 degree 0.08 85 degree

                V2D pc(new_frame_->w2c(pt->pos_));
                if (live_visual::inside_image(pc.x(), pc.y(), width, height) && new_frame_->cam_->isInFrame(pc.cast<int>(), border)) {
                    // FASTLIVO_DIAG_BEGIN candidate_fov
                    if (diag_enabled)
                        diag_counts[11]++;
                    // FASTLIVO_DIAG_END candidate_fov

                    // cv::circle(img_cp, cv::Point2f(pc[0], pc[1]), 3, cv::Scalar(0, 255, 255), -1, 8);
                    voxel_in_fov = true;
                    int index = static_cast<int>(pc[1] / grid_size) * grid_n_width +
                                static_cast<int>(pc[0] / grid_size);
                    grid_num[index] = TYPE_MAP;
                    Vector3d obs_vec(new_frame_->pos() - pt->pos_);
                    float cur_dist = obs_vec.norm();
                    if (cur_dist <= map_dist[index]) {
                        map_dist[index] = cur_dist;
                        retrieve_voxel_points[index] = pt;
                    }
                }
            }
            if (!voxel_in_fov) {
                DeleteKeyList.push_back(position);
            }
        }
    }

    // RayCasting Module
    if (raycast_en) {
        for (int i = 0; i < length; i++) {
            if (grid_num[i] == TYPE_MAP || border_flag[i] == 1)
                continue;

            // int row = static_cast<int>(i / grid_n_width) * grid_size + grid_size /
            // 2; int col = (i - static_cast<int>(i / grid_n_width) * grid_n_width) *
            // grid_size + grid_size / 2;

            // cv::circle(img_cp, cv::Point2f(col, row), 3, cv::Scalar(255, 255, 0),
            // -1, 8);

            // vector<V3D> sample_points_temp;
            // bool add_sample = false;

            for (const auto &it : rays_with_sample_points[i]) {
                V3D sample_point_w = new_frame_->f2w(it);
                // sample_points_temp.push_back(sample_point_w);

        for (int j = 0; j < 3; j++)
        {
          loc_xyz[j] = floor(sample_point_w[j] / voxel_size);
          // floor() already handles negative coordinates; shared insertion/retrieval key.
        }

        VOXEL_LOCATION sample_pos(loc_xyz[0], loc_xyz[1], loc_xyz[2]);

                auto corre_sub_feat_map = sub_feat_map.find(sample_pos);
                if (corre_sub_feat_map != sub_feat_map.end())
                    break;

                auto corre_feat_map = feat_map.find(sample_pos);
                if (corre_feat_map != feat_map.end()) {
                    bool voxel_in_fov = false;

                    std::vector<VisualPoint *> &voxel_points = corre_feat_map->second->voxel_points;
                    int voxel_num = voxel_points.size();
                    if (voxel_num == 0)
                        continue;

                    for (int j = 0; j < voxel_num; j++) {
                        VisualPoint *pt = voxel_points[j];
                        // FASTLIVO_DIAG_BEGIN candidate_raycast
                        if (diag_enabled) {
                            diag_counts[7]++;
                            if (pt == nullptr)
                                diag_counts[8]++;
                            else if (pt->obs_.empty())
                                diag_counts[9]++;
                        }
                        // FASTLIVO_DIAG_END candidate_raycast

                        if (pt == nullptr)
                            continue;
                        if (pt->obs_.size() == 0)
                            continue;

                        // sub_map_ray.push_back(pt); // cloud_visual_sub_map
                        // add_sample = true;

                        V3D norm_vec(new_frame_->T_f_w_.rotationMatrix() * pt->normal_);
                        V3D dir(new_frame_->T_f_w_ * pt->pos_);

                        // FASTLIVO_DIAG_BEGIN behind_camera
                        if (diag_enabled && dir[2] < 0)
                            diag_counts[10]++;
                        // FASTLIVO_DIAG_END behind_camera
                        if (dir[2] < 0)
                            continue;
                        dir.normalize();
                        // if (dir.dot(norm_vec) <= 0.17) continue; // 0.34 70 degree 0.17 80 degree 0.08 85 degree

                        V2D pc(new_frame_->w2c(pt->pos_));

                        if (live_visual::inside_image(pc.x(), pc.y(), width, height) && new_frame_->cam_->isInFrame(pc.cast<int>(), border)) {
                            // FASTLIVO_DIAG_BEGIN candidate_fov_ray
                            if (diag_enabled)
                                diag_counts[11]++;
                            // FASTLIVO_DIAG_END candidate_fov_ray

                            // cv::circle(img_cp, cv::Point2f(pc[0], pc[1]), 3, cv::Scalar(255, 255, 0), -1, 8);
                            // sub_map_ray_fov.push_back(pt);

                            voxel_in_fov = true;
                            int index = static_cast<int>(pc[1] / grid_size) * grid_n_width +
                                        static_cast<int>(pc[0] / grid_size);
                            grid_num[index] = TYPE_MAP;
                            Vector3d obs_vec(new_frame_->pos() - pt->pos_);

                            float cur_dist = obs_vec.norm();

                            if (cur_dist <= map_dist[index]) {
                                map_dist[index] = cur_dist;
                                retrieve_voxel_points[index] = pt;
                            }
                        }
                    }

                    if (voxel_in_fov)
                        sub_feat_map[sample_pos] = 0;
                    break;
                } else {
                    VOXEL_LOCATION sample_pos(loc_xyz[0], loc_xyz[1], loc_xyz[2]);
                    auto iter = plane_map.find(sample_pos);
                    if (iter != plane_map.end()) {
                        VoxelOctoTree *current_octo;
                        current_octo = iter->second->find_correspond(sample_point_w);
                        if (current_octo->plane_ptr_->is_plane_) {
                            pointWithVar plane_center;
                            VoxelPlane &plane = *current_octo->plane_ptr_;
                            plane_center.point_w = plane.center_;
                            plane_center.normal = plane.normal_;
                            visual_submap->add_from_voxel_map.push_back(plane_center);
                            break;
                        }
                    }
                }
            }
            // if(add_sample) sample_points.push_back(sample_points_temp);
        }
    }

    // 退役本帧没有任何可视点落入视野的体素键；删空最后一个键时该助手会立刻
    // 清空子图缓存，使检索表不再保留任何可能悬垂的 VisualPoint*。
    retireVisualVoxelKeys(DeleteKeyList);

    // double t2 = omp_get_wtime();

    // cout<<"B. feat_map.find: "<<t2-t1<<endl;

    // double t_2, t_3, t_4, t_5;
    // t_2=t_3=t_4=t_5=0;

    for (int i = 0; i < length; i++) {
        if (grid_num[i] == TYPE_MAP) {
            // double t_1 = omp_get_wtime();

            VisualPoint *pt = retrieve_voxel_points[i];
            if (pt == nullptr) continue;
            // 若旧视觉点落入后端 LVFT 动态剔除盒，禁止其进入本帧视觉子图参与 VIO 更新。
            if (live_frame_ && live_frame_->excluded(pt->pos_)) continue;
            // visual_sub_map_cur.push_back(pt); // before

            V2D pc(new_frame_->w2c(pt->pos_));

            // cv::circle(img_cp, cv::Point2f(pc[0], pc[1]), 3, cv::Scalar(0, 0, 255), -1, 8); // Green Sparse Align tracked

            V3D pt_cam(new_frame_->w2f(pt->pos_));
            bool depth_continous = false;
            for (int u = -patch_size_half; u <= patch_size_half; u++) {
                for (int v = -patch_size_half; v <= patch_size_half; v++) {
                    if (u == 0 && v == 0)
                        continue;

                    float depth = it[width * (v + int(pc[1])) + u + int(pc[0])];

                    if (depth == 0.)
                        continue;

                    double delta_dist = abs(pt_cam[2] - depth);

                    if (delta_dist > 0.5) {
                        depth_continous = true;
                        break;
                    }
                }
                if (depth_continous)
                    break;
            }

            // FASTLIVO_DIAG_BEGIN depth_reject
            if (diag_enabled) {
                diag_counts[12]++;
                if (depth_continous)
                    diag_counts[13]++;
            }
            // FASTLIVO_DIAG_END depth_reject
            if (depth_continous)
                continue;

            // t_2 += omp_get_wtime() - t_1;

            // t_1 = omp_get_wtime();
            Feature *ref_ftr = nullptr;
            // FASTLIVO_DIAG_BEGIN track_local
            double diag_ncc = std::numeric_limits<double>::quiet_NaN();
            // FASTLIVO_DIAG_END track_local

            std::vector<float> patch_wrap(warp_len);

            int search_level;
            Matrix2d A_cur_ref_zero;

            // FASTLIVO_DIAG_BEGIN normal_reject
            if (diag_enabled && !pt->is_normal_initialized_)
                diag_counts[14]++;
            // FASTLIVO_DIAG_END normal_reject
            if (!pt->is_normal_initialized_)
                continue;

            if (normal_en) {
                float phtometric_errors_min = std::numeric_limits<float>::max();

                if (pt->obs_.size() == 1) {
                    ref_ftr = *pt->obs_.begin();
                    pt->ref_patch = ref_ftr;
                    pt->has_ref_patch_ = true;
                } else if (!pt->has_ref_patch_) {
                    for (auto it = pt->obs_.begin(), ite = pt->obs_.end(); it != ite; ++it) {
                        Feature *ref_patch_temp = *it;
                        float *patch_temp = ref_patch_temp->patch_;
                        float phtometric_errors = 0.0;
                        int count = 0;
                        for (auto itm = pt->obs_.begin(), itme = pt->obs_.end(); itm != itme;
                             ++itm) {
                            if ((*itm)->id_ == ref_patch_temp->id_)
                                continue;
                            float *patch_cache = (*itm)->patch_;

                            for (int ind = 0; ind < patch_size_total; ind++) {
                                phtometric_errors += (patch_temp[ind] - patch_cache[ind]) *
                                                     (patch_temp[ind] - patch_cache[ind]);
                            }
                            count++;
                        }
                        if (!count) continue;
                        phtometric_errors = phtometric_errors / count;
                        if (phtometric_errors < phtometric_errors_min) {
                            phtometric_errors_min = phtometric_errors;
                            ref_ftr = ref_patch_temp;
                        }
                    }
                    if (!ref_ftr) continue;
                    pt->ref_patch = ref_ftr;
                    pt->has_ref_patch_ = true;
                } else {
                    ref_ftr = pt->ref_patch;
                }
            } else {
                if (!pt->getCloseViewObs(new_frame_->pos(), ref_ftr, pc))
                    continue;
                if (inverse_composition_en) pt->ref_patch = ref_ftr;
            }

            // FASTLIVO_DIAG_BEGIN reference_selected
            if (diag_enabled)
                diag_counts[15]++;
            // FASTLIVO_DIAG_END reference_selected
            if (normal_en) {
                V3D norm_vec = (ref_ftr->T_f_w_.rotationMatrix() * pt->normal_).normalized();

                V3D pf(ref_ftr->T_f_w_ * pt->pos_);
                // V3D pf_norm = pf.normalized();

                // double cos_theta = norm_vec.dot(pf_norm);
                // if(cos_theta < 0) norm_vec = -norm_vec;
                // if (abs(cos_theta) < 0.08) continue; // 0.5 60 degree 0.34 70 degree 0.17 80 degree 0.08 85 degree

                SE3 T_cur_ref = new_frame_->T_f_w_ * ref_ftr->T_f_w_.inverse();

                getWarpMatrixAffineHomography(*cam, ref_ftr->px_, pf, norm_vec, T_cur_ref, 0,
                                              A_cur_ref_zero);

                search_level = getBestSearchLevel(A_cur_ref_zero, 2);
            } else {
                auto iter_warp = warp_map.find(ref_ftr->id_);
                if (iter_warp != warp_map.end()) {
                    search_level = iter_warp->second->search_level;
                    A_cur_ref_zero = iter_warp->second->A_cur_ref;
                } else {
                    getWarpMatrixAffine(*cam, ref_ftr->px_, ref_ftr->f_,
                                        (ref_ftr->pos() - pt->pos_).norm(),
                                        new_frame_->T_f_w_ * ref_ftr->T_f_w_.inverse(),
                                        ref_ftr->level_, 0, patch_size_half, A_cur_ref_zero);

                    search_level = getBestSearchLevel(A_cur_ref_zero, 2);

                    Warp *ot = new Warp(search_level, A_cur_ref_zero);
                    warp_map[ref_ftr->id_] = ot;
                }
            }
            // t_4 += omp_get_wtime() - t_1;

            // t_1 = omp_get_wtime();

            for (int pyramid_level = 0; pyramid_level <= patch_pyrimid_level - 1; pyramid_level++) {
                warpAffine(A_cur_ref_zero, ref_ftr->img_, ref_ftr->px_, ref_ftr->level_,
                           search_level, pyramid_level, patch_size_half, patch_wrap.data());
            }

            getImagePatch(img, pc, patch_buffer.data(), 0);

            float error = 0.0;
            for (int ind = 0; ind < patch_size_total; ind++) {
                error += (ref_ftr->inv_expo_time_ * patch_wrap[ind] -
                          state->inv_expo_time * patch_buffer[ind]) *
                         (ref_ftr->inv_expo_time_ * patch_wrap[ind] -
                          state->inv_expo_time * patch_buffer[ind]);
            }

            if (ncc_en) {
                double ncc = calculateNCC(patch_wrap.data(), patch_buffer.data(), patch_size_total);
                // FASTLIVO_DIAG_BEGIN ncc_actual
                if (diag_enabled) {
                    diag_counts[18]++;
                    diag_ncc = ncc;
                    if (ncc < ncc_thre)
                        diag_counts[20]++;
                }
                // FASTLIVO_DIAG_END ncc_actual

                if (ncc < ncc_thre) {
                    // grid_num[i] = TYPE_UNKNOWN;
                    continue;
                }
            }

            // FASTLIVO_DIAG_BEGIN sse_reject
            if (diag_enabled && error > outlier_threshold * patch_size_total)
                diag_counts[16]++;
            // FASTLIVO_DIAG_END sse_reject
            if (error > outlier_threshold * patch_size_total)
                continue;

            visual_submap->voxel_points.push_back(pt);
            visual_submap->propa_errors.push_back(error);
            visual_submap->search_levels.push_back(search_level);
            visual_submap->errors.push_back(error);
            visual_submap->warp_patch.push_back(patch_wrap);
            visual_submap->inv_expo_list.push_back(ref_ftr->inv_expo_time_);
            // FASTLIVO_DIAG_BEGIN track_detail
            if (diag_enabled && diag_log.detail()) {
                auto entry = diagnostic_point_ids_.emplace(pt, diagnostic_next_point_id_);
                if (entry.second)
                    ++diagnostic_next_point_id_;
                double ref_stamp = std::numeric_limits<double>::quiet_NaN();
                const auto frame_stamp = diagnostic_frame_stamps_.find(ref_ftr->id_);
                if (frame_stamp != diagnostic_frame_stamps_.end())
                    ref_stamp = frame_stamp->second;
                const double cur_stamp = diag_log.context().stamp_ns * 1e-9;
                std::vector<double> record{static_cast<double>(entry.first->second),
                                           static_cast<double>(new_frame_->id_),
                                           static_cast<double>(ref_ftr->id_),
                                           ref_stamp,
                                           cur_stamp - ref_stamp,
                                           static_cast<double>(pt->obs_.size()),
                                           static_cast<double>(search_level),
                                           static_cast<double>(ref_ftr->level_),
                                           static_cast<double>(error),
                                           diag_ncc,
                                           ncc_en ? 1.0 : 0.0,
                                           pt->is_normal_initialized_ ? 1.0 : 0.0};
                fastlivo_diag::append(record, pt->pos_);
                fastlivo_diag::append(record, pc);
                fastlivo_diag::append(record, ref_ftr->px_);
                if (pt->is_normal_initialized_)
                    fastlivo_diag::append(record, pt->normal_);
                else
                    record.insert(record.end(), 3, std::numeric_limits<double>::quiet_NaN());
                fastlivo_diag::append(record, ref_ftr->T_f_w_.rotationMatrix());
                fastlivo_diag::append(record, ref_ftr->T_f_w_.translation());
                record.push_back(ref_ftr->inv_expo_time_);
                record.push_back(state->inv_expo_time);
                diag_log.emit(202, -1, search_level, std::move(record));
            }
            // FASTLIVO_DIAG_END track_detail

            // t_5 += omp_get_wtime() - t_1;
        }
    }
    // 当 LIO 诊断可用时，使用完整 6-DoF 视觉雅可比 J_V D U_w 精选稀疏子图块并过滤弱纹理。
    if (lidar_diag_ != nullptr && visual_submap->voxel_points.size() > 8 && state != nullptr) {
        std::vector<embodied_navigation::unified_map::VisualPatchCandidate> vcands;
        vcands.reserve(visual_submap->voxel_points.size());
        for (size_t k = 0; k < visual_submap->voxel_points.size(); ++k) {
            VisualPoint *vp = visual_submap->voxel_points[k];
            if (vp == nullptr) {
                continue;
            }
            const V2D pc_v(new_frame_->w2c(vp->pos_));
            const int px = static_cast<int>(std::lround(pc_v.x()));
            const int py = static_cast<int>(std::lround(pc_v.y()));
            if (px < 1 || px + 1 >= img.cols || py < 1 || py + 1 >= img.rows) {
                continue;
            }
            const double gx = 0.5 * (static_cast<double>(img.at<uchar>(py, px + 1)) -
                                     static_cast<double>(img.at<uchar>(py, px - 1)));
            const double gy = 0.5 * (static_cast<double>(img.at<uchar>(py + 1, px)) -
                                     static_cast<double>(img.at<uchar>(py - 1, px)));
            embodied_navigation::unified_map::VisualPatchCandidate c;
            c.patch_id = k;
            // 持久 SurfaceId 回填：尚未绑定的点按当前世界坐标计算一次并写入全局索引，
            // 后续帧沿用同一 SurfaceId，而不是候选序号，保证跨帧表面标识稳定。
            if (vp->surface_id_ == 0) {
                vp->surface_id_ = embodied_navigation::unified_map::encode_surface_id_from_point(vp->pos_, 0.5, 0);
                surface_to_visual_points_[vp->surface_id_].insert(vp);
            }
            // 持久 SurfaceId 仅用于观测身份与 O(1) 退役索引；求解器配额分组键必须保持
            // Stage 0 的候选序号 k，避免改变 max_per_surface = 4 的分组行为而影响定位数值。
            c.surface_id = static_cast<uint64_t>(k);
            c.point_world = vp->pos_;
            c.pixel_uv = pc_v;
            c.image_grad = Eigen::Vector2d(gx, gy);
            c.fx = fx;
            c.fy = fy;
            c.intensity_sigma = std::max(1.0, std::sqrt(std::max(1.0, img_point_cov)));
            c.quality_ok = true;
            vcands.push_back(c);
        }
        Eigen::Isometry3d T_W_B = Eigen::Isometry3d::Identity();
        T_W_B.linear() = state->rot_end;
        T_W_B.translation() = state->pos_end;
        Eigen::Isometry3d T_C_B = Eigen::Isometry3d::Identity();
        T_C_B.linear() = Rci;
        T_C_B.translation() = Pci;
        embodied_navigation::unified_map::VisualSelectionConfig vcfg;
        vcfg.base_budget = 64;
        vcfg.degeneracy_extra_budget = 64;
        vcfg.grid_cell_px = std::max(8, grid_size / 2);
        vcfg.max_per_surface = 4;
        const auto picked = embodied_navigation::unified_map::score_and_select_visual_patches(
            vcands, T_W_B, T_C_B, *lidar_diag_, vcfg);
        if (picked.size() >= 8 && picked.size() < visual_submap->voxel_points.size()) {
            std::vector<float> next_propa_err, next_err;
            std::vector<int> next_lvl;
            std::vector<vector<float>> next_warp;
            std::vector<VisualPoint *> next_pts;
            std::vector<double> next_expo;
            next_propa_err.reserve(picked.size());
            next_err.reserve(picked.size());
            next_lvl.reserve(picked.size());
            next_warp.reserve(picked.size());
            next_pts.reserve(picked.size());
            next_expo.reserve(picked.size());
            for (const auto &p : picked) {
                const size_t idx = static_cast<size_t>(vcands[p.candidate_index].patch_id);
                next_propa_err.push_back(visual_submap->propa_errors[idx]);
                next_err.push_back(visual_submap->errors[idx]);
                next_lvl.push_back(visual_submap->search_levels[idx]);
                next_warp.push_back(std::move(visual_submap->warp_patch[idx]));
                next_pts.push_back(visual_submap->voxel_points[idx]);
                next_expo.push_back(visual_submap->inv_expo_list[idx]);
            }
            visual_submap->propa_errors = std::move(next_propa_err);
            visual_submap->errors = std::move(next_err);
            visual_submap->search_levels = std::move(next_lvl);
            visual_submap->warp_patch = std::move(next_warp);
            visual_submap->voxel_points = std::move(next_pts);
            visual_submap->inv_expo_list = std::move(next_expo);
        }
    }
    total_points = visual_submap->voxel_points.size();
    // FASTLIVO_DIAG_BEGIN retrieval_summary
    if (diag_enabled) {
        diag_counts[6] = sub_feat_map.size();
        diag_counts[17] = total_points;
        diag_counts[23] = total_points;
        diag_log.emit(200, -1, -1, std::move(diag_counts));
    }
    // FASTLIVO_DIAG_END retrieval_summary

    // double t3 = omp_get_wtime();
    // cout<<"C. addSubSparseMap: "<<t3-t2<<endl;
    // cout<<"depthcontinuous: C1 "<<t_2<<" C2 "<<t_3<<" C3 "<<t_4<<" C4
    // "<<t_5<<endl;
}
