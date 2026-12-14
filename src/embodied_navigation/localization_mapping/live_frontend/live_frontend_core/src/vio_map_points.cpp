/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

// VIO 地图点生命周期实现：构造/析构、外参注入、稀疏视觉地图初始化、
// 网格重置、点写入体素图、视觉地图点生成与更新、参考 patch 更新，
// 以及跟踪点绘制与 COLMAP 导出。
#include "vio.h"
#include "visual_iteration.h"
// FASTLIVO_DIAG_BEGIN include
#include "diagnostics.h"
#include <limits>
// FASTLIVO_DIAG_END include

using namespace Eigen;
VIOManager::VIOManager() : visual_submap(nullptr) {
    // downSizeFilter.setLeafSize(0.2, 0.2, 0.2);
}

VIOManager::~VIOManager() {
    delete visual_submap;
    // surface_to_visual_points_ 只保存非拥有裸指针；必须在删除 feat_map 桶
    //（其析构会 delete 桶内 VisualPoint）之前清空，避免索引表残留悬垂指针。
    surface_to_visual_points_.clear();
    for (auto &pair : warp_map)
        delete pair.second;
    warp_map.clear();
    for (auto &pair : feat_map)
        delete pair.second;
    feat_map.clear();
}

void VIOManager::setImuToLidarExtrinsic(const V3D &transl, const M3D &rot) {
    Pli = -rot.transpose() * transl;
    Rli = rot.transpose();
}

void VIOManager::setLidarToCameraExtrinsic(vector<double> &R, vector<double> &P) {
    Rcl << MAT_FROM_ARRAY(R);
    Pcl << VEC_FROM_ARRAY(P);
}

void VIOManager::initializeVIO() {
    visual_submap = new SubSparseMap;

    fx = cam->fx();
    fy = cam->fy();
    cx = cam->cx();
    cy = cam->cy();
    image_resize_factor = cam->scale();

    printf("intrinsic: %.6lf, %.6lf, %.6lf, %.6lf\n", fx, fy, cx, cy);

    width = cam->width();
    height = cam->height();

    printf("width: %d, height: %d, scale: %f\n", width, height, image_resize_factor);
    Rci = Rcl * Rli;
    Pci = Rcl * Pli + Pcl;
    printf("[ VIO INIT ] Rli(extR)=\n%.4f %.4f %.4f\n%.4f %.4f %.4f\n%.4f %.4f %.4f\n", Rli(0, 0),
           Rli(0, 1), Rli(0, 2), Rli(1, 0), Rli(1, 1), Rli(1, 2), Rli(2, 0), Rli(2, 1), Rli(2, 2));
    printf("[ VIO INIT ] Pli(extT)=(%.4f, %.4f, %.4f)\n", Pli[0], Pli[1], Pli[2]);
    printf("[ VIO INIT ] Rcl=\n%.4f %.4f %.4f\n%.4f %.4f %.4f\n%.4f %.4f %.4f\n", Rcl(0, 0),
           Rcl(0, 1), Rcl(0, 2), Rcl(1, 0), Rcl(1, 1), Rcl(1, 2), Rcl(2, 0), Rcl(2, 1), Rcl(2, 2));
    printf("[ VIO INIT ] Pcl=(%.4f, %.4f, %.4f)\n", Pcl[0], Pcl[1], Pcl[2]);
    printf("[ VIO INIT ] Rci(C_to_I)=\n%.4f %.4f %.4f\n%.4f %.4f %.4f\n%.4f %.4f %.4f\n", Rci(0, 0),
           Rci(0, 1), Rci(0, 2), Rci(1, 0), Rci(1, 1), Rci(1, 2), Rci(2, 0), Rci(2, 1), Rci(2, 2));
    printf("[ VIO INIT ] Pci(C_in_I)=(%.4f, %.4f, %.4f)\n", Pci[0], Pci[1], Pci[2]);

    V3D Pic;
    M3D tmp;
    Jdphi_dR = Rci;
    Pic = -Rci.transpose() * Pci;
    tmp << SKEW_SYM_MATRX(Pic);
    Jdp_dR = -Rci * tmp;

    // 金字塔搜索还会多用两级，必须保证移位、索引及图块本身有界。
    if (patch_size < 1 || patch_size > std::min(width, height) || patch_pyrimid_level < 1 ||
        patch_pyrimid_level > 28 || (patch_size / 2 + 1LL) * (1LL << patch_pyrimid_level) > std::numeric_limits<int>::max() ||
        (grid_size <= 10 && (grid_n_height < 1 || grid_n_height > height)))
        throw std::invalid_argument("invalid VIO patch or grid configuration");
    if (grid_size > 10) {
        grid_n_width = ceil(static_cast<double>(width) / grid_size);
        grid_n_height = ceil(static_cast<double>(height) / grid_size);
    } else {
        grid_size = static_cast<int>(height / grid_n_height);
        grid_n_height = ceil(static_cast<double>(height) / grid_size);
        grid_n_width = ceil(static_cast<double>(width) / grid_size);
    }
    length = grid_n_width * grid_n_height;

    if (raycast_en) {
        // cv::Mat img_test = cv::Mat::zeros(height, width, CV_8UC1);
        // uchar* it = (uchar*)img_test.data;

        border_flag.resize(length, 0);

        std::vector<std::vector<V3D>>().swap(rays_with_sample_points);
        rays_with_sample_points.reserve(length);
        printf("grid_size: %d, grid_n_height: %d, grid_n_width: %d, length: %d\n", grid_size,
               grid_n_height, grid_n_width, length);

        // Ray-casting sample depths along the optical ray of each grid cell:
        // 0.1 m .. 3.0 m in 0.2 m steps (depth in camera frame, metres).
        float d_min = 0.1;
        float d_max = 3.0;
        float step = 0.2;
        for (int grid_row = 1; grid_row <= grid_n_height; grid_row++) {
            for (int grid_col = 1; grid_col <= grid_n_width; grid_col++) {
                std::vector<V3D> SamplePointsEachGrid;
                int index = (grid_row - 1) * grid_n_width + grid_col - 1;

                if (grid_row == 1 || grid_col == 1 || grid_row == grid_n_height ||
                    grid_col == grid_n_width)
                    border_flag[index] = 1;

                int u = grid_size / 2 + (grid_col - 1) * grid_size;
                int v = grid_size / 2 + (grid_row - 1) * grid_size;
                // it[ u + v * width ] = 255;
                for (float d_temp = d_min; d_temp <= d_max; d_temp += step) {
                    V3D xyz;
                    xyz = cam->cam2world(u, v);
                    xyz *= d_temp / xyz[2];
                    // xyz[0] = (u - cx) / fx * d_temp;
                    // xyz[1] = (v - cy) / fy * d_temp;
                    // xyz[2] = d_temp;
                    SamplePointsEachGrid.push_back(xyz);
                }
                rays_with_sample_points.push_back(SamplePointsEachGrid);
            }
        }
        // printf("rays_with_sample_points: %d, RaysWithSamplePointsCapacity: %d,
        // rays_with_sample_points[0].capacity(): %d, rays_with_sample_points[0]: %d\n",
        // rays_with_sample_points.size(), rays_with_sample_points.capacity(),
        // rays_with_sample_points[0].capacity(), rays_with_sample_points[0].size()); for
        // (const auto & it : rays_with_sample_points[0]) cout << it.transpose() << endl;
        // cv::imshow("img_test", img_test);
        // cv::waitKey(1);
    }

    if (colmap_output_en) {
        pinhole_cam = dynamic_cast<vk::PinholeCamera *>(cam);
        fout_colmap.open(DEBUG_FILE_DIR("Colmap/sparse/0/images.txt"), ios::out);
        fout_colmap << "# Image list with two lines of data per image:\n";
        fout_colmap << "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n";
        fout_colmap << "#   POINTS2D[] as (X, Y, POINT3D_ID)\n";
        fout_camera.open(DEBUG_FILE_DIR("Colmap/sparse/0/cameras.txt"), ios::out);
        fout_camera << "# Camera list with one line of data per camera:\n";
        fout_camera << "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n";
        fout_camera << "1 PINHOLE " << width << " " << height << " " << std::fixed
                    << std::setprecision(6) // 控制浮点数精度为10位
                    << fx << " " << fy << " " << cx << " " << cy << std::endl;
        fout_camera.close();
    }
    grid_num.resize(length);
    map_index.resize(length);
    map_dist.resize(length);
    update_flag.resize(length);
    scan_value.resize(length);

    patch_size_total = patch_size * patch_size;
    patch_size_half = static_cast<int>(patch_size / 2);
    patch_buffer.resize(patch_size_total);
    warp_len = patch_size_total * patch_pyrimid_level;
    border = (patch_size_half + 1) * (1 << patch_pyrimid_level);

    retrieve_voxel_points.reserve(length);
    append_voxel_points.reserve(length);

    sub_feat_map.clear();
}

void VIOManager::clearVisualSubmapCaches() {
    // 子图与两张点表都只保存非拥有指针；所属体素桶一旦销毁，这些指针立即悬垂。
    // 这里统一收束：子图向量、逐像素检索表、追加表全部回到空状态。
    if (visual_submap != nullptr) {
        visual_submap->reset();
    }
    // 检索表按像素格索引（index = 行 * grid_n_width + 列），因此清空内容后仍补回
    // length 个空槽；这与 resetGrid() 的槽位约定一致，避免同帧后续索引越界。
    const size_t slots = length > 0 ? static_cast<size_t>(length) : 0;
    retrieve_voxel_points.assign(slots, nullptr);
    append_voxel_points.assign(slots, pointWithVar{});
    total_points = 0;
}

void VIOManager::retireVisualVoxelKeys(const std::vector<VOXEL_LOCATION> &keys) {
    for (const auto &key : keys) {
        sub_feat_map.erase(key);
    }
    if (!sub_feat_map.empty()) {
        return;
    }
    // 删空最后一个键意味着本帧已没有任何可选体素桶，子图缓存里可能留存非拥有指针，
    // 因此按审计要求立刻整体清空。唯一的例外是本轮射线投射收集到的平面中心：
    // 它按值保存、不持有任何指针，若一并丢弃会改变同一帧的新建视觉点行为，
    // 故先取出、清空后再放回，保证内存安全与算法等价同时成立。
    std::vector<pointWithVar> pending_plane_centers;
    if (visual_submap != nullptr) {
        pending_plane_centers.swap(visual_submap->add_from_voxel_map);
    }
    clearVisualSubmapCaches();
    if (visual_submap != nullptr) {
        visual_submap->add_from_voxel_map.swap(pending_plane_centers);
    }
}

size_t VIOManager::retireVisualPointsBySurfaceIds(const std::vector<uint64_t> &retired_ids) {
    // 先收集全部唯一待退役指针与 id；SurfaceId 为 0 的点从未登记，直接跳过。
    std::unordered_set<uint64_t> unique_ids;
    std::unordered_set<VisualPoint *> retired_points;
    for (uint64_t id : retired_ids) {
        if (id == 0 || !unique_ids.insert(id).second) {
            continue;
        }
        auto map_it = surface_to_visual_points_.find(id);
        if (map_it == surface_to_visual_points_.end()) {
            continue;
        }
        for (VisualPoint *vp : map_it->second) {
            if (vp != nullptr) {
                retired_points.insert(vp);
            }
        }
    }
    if (retired_points.empty()) {
        for (uint64_t id : unique_ids) {
            surface_to_visual_points_.erase(id);
        }
        return 0;
    }

    // 从指定体素桶中精确擦除 vp，返回实际擦除次数；桶清空时安全释放桶对象。
    const auto erase_from_bucket =
        [&](std::unordered_map<VOXEL_LOCATION, VOXEL_POINTS *>::iterator iter, VisualPoint *vp) {
            std::vector<VisualPoint *> &points = iter->second->voxel_points;
            size_t removed = 0;
            for (auto it_pt = points.begin(); it_pt != points.end();) {
                if (*it_pt == vp) {
                    it_pt = points.erase(it_pt);
                    ++removed;
                } else {
                    ++it_pt;
                }
            }
            if (removed > 0 && iter->second->count > 0) {
                const int next_count = iter->second->count - static_cast<int>(removed);
                iter->second->count = next_count > 0 ? next_count : 0;
            }
            if (points.empty()) {
                delete iter->second;
                feat_map.erase(iter);
            }
            return removed;
        };

    // 先按插入时使用的 floor(pos/0.5) 定位体素桶；若桶未命中或其中没有该指针，
    // 再遍历全部桶兜底。只有确实从 feat_map 摘除过至少一次的指针才允许 delete，
    // 确保从未由 feat_map 拥有的指针不会被误释放，且图内绝不残留已释放裸指针。
    size_t deleted_count = 0;
    for (VisualPoint *vp : retired_points) {
        float loc_xyz[3];
        for (int j = 0; j < 3; j++) {
            loc_xyz[j] = floor(vp->pos_[j] / 0.5);
        }
        const VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1],
                                      (int64_t)loc_xyz[2]);
        size_t removed = 0;
        auto iter = feat_map.find(position);
        if (iter != feat_map.end()) {
            removed = erase_from_bucket(iter, vp);
        }
        if (removed == 0) {
            for (auto it_bucket = feat_map.begin(); it_bucket != feat_map.end();) {
                // 先取后继再擦除，避免 erase 使当前迭代器失效。
                auto current = it_bucket++;
                removed += erase_from_bucket(current, vp);
            }
        }
        if (removed == 0) {
            continue;
        }
        // 删除前同步清理诊断点编号表，防止后续新点复用同一地址造成编号串号。
        diagnostic_point_ids_.erase(vp);
        delete vp;
        ++retired_visual_points_total_;
        ++deleted_count;
    }

    // 删点后子图、逐像素检索表与 sub_feat_map 都可能仍持有这些裸指针；
    // 一律清空以杜绝悬垂引用，并按 retireVisualVoxelKeys 的做法保留按值保存的
    // 平面中心，避免影响同帧后续新建视觉点的行为。
    std::vector<pointWithVar> pending_plane_centers;
    if (visual_submap != nullptr) {
        pending_plane_centers.swap(visual_submap->add_from_voxel_map);
    }
    clearVisualSubmapCaches();
    if (visual_submap != nullptr) {
        visual_submap->add_from_voxel_map.swap(pending_plane_centers);
    }
    sub_feat_map.clear();

    for (uint64_t id : unique_ids) {
        surface_to_visual_points_.erase(id);
    }
    return deleted_count;
}

void VIOManager::resetGrid() {
    fill(grid_num.begin(), grid_num.end(), TYPE_UNKNOWN);
    fill(map_index.begin(), map_index.end(), 0);
    fill(map_dist.begin(), map_dist.end(), 10000.0f);
    fill(update_flag.begin(), update_flag.end(), 0);
    fill(scan_value.begin(), scan_value.end(), 0.0f);

    // 每帧网格重置同时清空视觉子图缓存：检索可能在 feat_map 为空时提前返回，
    // 若只依赖检索路径清理，上一帧的非拥有指针会跨帧存活。
    clearVisualSubmapCaches();

    // sub_feat_map 是逐帧临时表；此处清空可保证上一帧退役到零后下一帧干净重建。
    sub_feat_map.clear();
}

// void VIOManager::resetRvizDisplay()
// {
// sub_map_ray.clear();
// sub_map_ray_fov.clear();
// visual_sub_map_cur.clear();
// visual_converged_point.clear();
// map_cur_frame.clear();
// sample_points.clear();
// }

void VIOManager::insertPointIntoVoxelMap(VisualPoint *pt_new) {
    V3D pt_w(pt_new->pos_[0], pt_new->pos_[1], pt_new->pos_[2]);
    // Visual insertion/retrieval use fixed 0.5 m world-frame voxel keys.
    // Plane-map lookups below also assume 0.5 m; that producer's configurable
    // voxel size must match for compatible keys.
    double voxel_size = 0.5;
  float loc_xyz[3];
  for (int j = 0; j < 3; j++)
  {
    loc_xyz[j] = floor(pt_w[j] / voxel_size);
    // floor() already handles negative coordinates; shared insertion/retrieval key.
  }
  VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
  auto iter = feat_map.find(position);
    if (iter != feat_map.end()) {
        iter->second->voxel_points.push_back(pt_new);
        iter->second->count++;
    } else {
        VOXEL_POINTS *ot = new VOXEL_POINTS(0);
        ot->voxel_points.push_back(pt_new);
        feat_map[position] = ot;
    }
    // 在函数末尾统一登记索引，覆盖已有桶与新建桶两条分支；每个插入点只登记一次，
    // 集合本身对同一指针天然去重。
    if (pt_new != nullptr && pt_new->surface_id_ != 0) {
        surface_to_visual_points_[pt_new->surface_id_].insert(pt_new);
    }
}

void VIOManager::generateVisualMapPoints(cv::Mat img, vector<pointWithVar> &pg) {
    // FASTLIVO_DIAG_BEGIN generate_skip
    if (fastlivo_diag::Logger::instance().enabled() && pg.size() <= 10)
        fastlivo_diag::Logger::instance().emit(
            200, -1, -1,
            std::vector<double>{5.0, 6.0, static_cast<double>(new_frame_->id_), 0.0,
                                static_cast<double>(feat_map.size())});
    // FASTLIVO_DIAG_END generate_skip

    if (pg.size() <= 10)
        return;

    // double t0 = omp_get_wtime();
    for (int i = 0; i < pg.size(); i++) {
        if (pg[i].normal == V3D(0, 0, 0))
            continue;

        V3D pt = pg[i].point_w;
        V2D pc(new_frame_->w2c(pt));

        if (live_visual::inside_image(pc.x(), pc.y(), width, height) &&
            new_frame_->cam_->isInFrame(pc.cast<int>(), border))
        {
            int index = static_cast<int>(pc[1] / grid_size) * grid_n_width +
                        static_cast<int>(pc[0] / grid_size);

            if (grid_num[index] != TYPE_MAP) {
                float cur_value = vk::shiTomasiScore(img, pc[0], pc[1]);
                // if (cur_value < 5) continue;
                if (cur_value > 0.0f) {
                    if (cur_value > scan_value[index]) {
                        scan_value[index] = cur_value;
                        append_voxel_points[index] = pg[i];
                        grid_num[index] = TYPE_POINTCLOUD;
                    }
                }
            }
        }
    }

    for (int j = 0; j < visual_submap->add_from_voxel_map.size(); j++) {
        V3D pt = visual_submap->add_from_voxel_map[j].point_w;
        V2D pc(new_frame_->w2c(pt));

        if (live_visual::inside_image(pc.x(), pc.y(), width, height) &&
            new_frame_->cam_->isInFrame(pc.cast<int>(), border))
        {
            int index = static_cast<int>(pc[1] / grid_size) * grid_n_width +
                        static_cast<int>(pc[0] / grid_size);

            if (grid_num[index] != TYPE_MAP) {
                float cur_value = vk::shiTomasiScore(img, pc[0], pc[1]);
                if (cur_value > scan_value[index]) {
                    scan_value[index] = cur_value;
                    append_voxel_points[index] = visual_submap->add_from_voxel_map[j];
                    grid_num[index] = TYPE_POINTCLOUD;
                }
            }
        }
    }

    // double t_b1 = omp_get_wtime() - t0;
    // t0 = omp_get_wtime();

    int add = 0;
    for (int i = 0; i < length; i++) {
        if (grid_num[i] == TYPE_POINTCLOUD) // && (scan_value[i]>=50))
        {
            pointWithVar pt_var = append_voxel_points[i];
            V3D pt = pt_var.point_w;

            V3D norm_vec(new_frame_->T_f_w_.rotationMatrix() * pt_var.normal);
            V3D dir(new_frame_->T_f_w_ * pt);
            dir.normalize();
            double cos_theta = dir.dot(norm_vec);
            // if(std::fabs(cos_theta)<0.34) continue; // 70 degree
            V2D pc(new_frame_->w2c(pt));

            float *patch = new float[patch_size_total];
            getImagePatch(img, pc, patch, 0);

            VisualPoint *pt_new = new VisualPoint(pt);

            Vector3d f = cam->cam2world(pc);
            Feature *ftr_new = new Feature(pt_new, patch, pc, f, new_frame_->T_f_w_, 0);
            ftr_new->img_ = img;
            ftr_new->id_ = new_frame_->id_;
            ftr_new->inv_expo_time_ = state->inv_expo_time;

            pt_new->addFrameRef(ftr_new);
            pt_new->covariance_ = pt_var.var;
            pt_new->is_normal_initialized_ = true;

            if (cos_theta < 0) {
                pt_new->normal_ = -pt_var.normal;
            } else {
                pt_new->normal_ = pt_var.normal;
            }

            pt_new->previous_normal_ = pt_new->normal_;

            // 写入体素图前先绑定持久的 SurfaceId 并累计绑定计数。
            pt_new->surface_id_ = embodied_navigation::unified_map::encode_surface_id_from_point(
                pt_new->pos_, 0.5, 0);
            ++bound_visual_points_total_;

            insertPointIntoVoxelMap(pt_new);
            add += 1;
            // map_cur_frame.push_back(pt_new);
        }
    }

    // double t_b2 = omp_get_wtime() - t0;

    // printf("pg.size: %d \n", pg.size());
    // printf("B1. : %.6lf \n", t_b1);
    // printf("B2. : %.6lf \n", t_b2);
    // FASTLIVO_DIAG_BEGIN generated_points
    if (fastlivo_diag::Logger::instance().enabled())
        fastlivo_diag::Logger::instance().emit(
            200, -1, -1,
            std::vector<double>{5.0, 0.0, static_cast<double>(new_frame_->id_),
                                static_cast<double>(add), static_cast<double>(feat_map.size())});
    // FASTLIVO_DIAG_END generated_points
}

void VIOManager::updateVisualMapPoints(cv::Mat img) {
    // FASTLIVO_DIAG_BEGIN reference_skip
    if (fastlivo_diag::Logger::instance().enabled() && total_points == 0)
        fastlivo_diag::Logger::instance().emit(
            200, -1, -1,
            std::vector<double>{6.0, 3.0, static_cast<double>(new_frame_->id_), 0.0, 0.0});
    // FASTLIVO_DIAG_END reference_skip

    if (total_points == 0)
        return;

    int update_num = 0;
    SE3 pose_cur = new_frame_->T_f_w_;
    for (int i = 0; i < total_points; i++) {
        VisualPoint *pt = visual_submap->voxel_points[i];
        if (pt == nullptr)
            continue;
        if (pt->is_converged_) {
            pt->deleteNonRefPatchFeatures();
            continue;
        }

        V2D pc(new_frame_->w2c(pt->pos_));
        bool add_flag = false;

        if (!live_visual::patch_fits(pc.x(), pc.y(), 1, patch_size, img.cols, img.rows, false)) continue;
        // TODO: condition: distance and view_angle
        // Step 1: time
        Feature *last_feature = pt->obs_.back();
        // if(new_frame_->id_ >= last_feature->id_ + 10) add_flag = true; // 10

        // Step 2: delta_pose
        SE3 pose_ref = last_feature->T_f_w_;
        SE3 delta_pose = pose_ref * pose_cur.inverse();
        double delta_p = delta_pose.translation().norm();
        double delta_theta = (delta_pose.rotationMatrix().trace() > 3.0 - 1e-6)
                                 ? 0.0
                                 : std::acos(0.5 * (delta_pose.rotationMatrix().trace() - 1));
        // Add an observation for > 0.5 m or > 0.3 rad (~17 deg) relative
        // to obs_.back(), the oldest retained observation (new ones push_front).
        if (delta_p > 0.5 || delta_theta > 0.3)
            add_flag = true; // 0.5 || 0.3

        // Step 3: pixel distance
        Vector2d last_px = last_feature->px_;
        double pixel_dist = (pc - last_px).norm();
        // ... or when the projection shifted more than 40 px.
        if (pixel_dist > 40)
            add_flag = true;

        // Maintain the size of 3D point observation features.
        if (pt->obs_.size() >= 30) {
            Feature *ref_ftr;
            pt->findMinScoreFeature(new_frame_->pos(), ref_ftr);
            pt->deleteFeatureRef(ref_ftr);
            // cout<<"pt->obs_.size() exceed 20 !!!!!!"<<endl;
        }
        if (add_flag) {
            update_num += 1;
            update_flag[i] = 1;
            Vector3d f = cam->cam2world(pc);
            // 仅在确实创建观测时分配纹理，避免静止期间逐点逐帧泄漏。
            float *patch_temp = new float[patch_size_total];
            getImagePatch(img, pc, patch_temp, 0);
            Feature *ftr_new = new Feature(pt, patch_temp, pc, f, new_frame_->T_f_w_,
                                           visual_submap->search_levels[i]);
            ftr_new->img_ = img;
            ftr_new->id_ = new_frame_->id_;
            ftr_new->inv_expo_time_ = state->inv_expo_time;
            pt->addFrameRef(ftr_new);
        }
    }
    // FASTLIVO_DIAG_BEGIN updated_references
    if (fastlivo_diag::Logger::instance().enabled())
        fastlivo_diag::Logger::instance().emit(
            200, -1, -1,
            std::vector<double>{6.0, 0.0, static_cast<double>(new_frame_->id_),
                                static_cast<double>(update_num),
                                static_cast<double>(total_points)});
    // FASTLIVO_DIAG_END updated_references
}

void VIOManager::updateReferencePatch(
    const unordered_map<VOXEL_LOCATION, VoxelOctoTree *> &plane_map) {
    if (total_points == 0)
        return;

    for (int i = 0; i < visual_submap->voxel_points.size(); i++) {
        VisualPoint *pt = visual_submap->voxel_points[i];

        if (!pt->is_normal_initialized_)
            continue;
        if (pt->is_converged_)
            continue;
        if (pt->obs_.size() <= 5)
            continue;
        if (update_flag[i] == 0)
            continue;

        const V3D &p_w = pt->pos_;
    float loc_xyz[3];
    for (int j = 0; j < 3; j++)
    {
      loc_xyz[j] = floor(p_w[j] / 0.5);
      // floor() already handles negative coordinates; shared insertion/retrieval key.
    }
    VOXEL_LOCATION position((int64_t)loc_xyz[0], (int64_t)loc_xyz[1], (int64_t)loc_xyz[2]);
    auto iter = plane_map.find(position);
        if (iter != plane_map.end()) {
            VoxelOctoTree *current_octo;
            current_octo = iter->second->find_correspond(p_w);
            if (current_octo->plane_ptr_->is_plane_) {
                VoxelPlane &plane = *current_octo->plane_ptr_;
                float dis_to_plane = plane.normal_(0) * p_w(0) + plane.normal_(1) * p_w(1) +
                                     plane.normal_(2) * p_w(2) + plane.d_;
                float dis_to_plane_abs = fabs(dis_to_plane);
                float dis_to_center = (plane.center_(0) - p_w(0)) * (plane.center_(0) - p_w(0)) +
                                      (plane.center_(1) - p_w(1)) * (plane.center_(1) - p_w(1)) +
                                      (plane.center_(2) - p_w(2)) * (plane.center_(2) - p_w(2));
                float range_dis = sqrt(dis_to_center - dis_to_plane * dis_to_plane);
                if (range_dis <= 3 * plane.radius_) {
                    Eigen::Matrix<double, 1, 6> J_nq;
                    J_nq.block<1, 3>(0, 0) = p_w - plane.center_;
                    J_nq.block<1, 3>(0, 3) = -plane.normal_;
                    double sigma_l = J_nq * plane.plane_var_ * J_nq.transpose();
                    sigma_l += plane.normal_.transpose() * pt->covariance_ * plane.normal_;

                    if (dis_to_plane_abs < 3 * sqrt(sigma_l)) {
                        // V3D norm_vec(new_frame_->T_f_w_.rotation_matrix() * plane.normal_);
                        // V3D pf(new_frame_->T_f_w_ * pt->pos_);
                        // V3D pf_ref(pt->ref_patch->T_f_w_ * pt->pos_);
                        // V3D norm_vec_ref(pt->ref_patch->T_f_w_.rotation_matrix() *
                        // plane.normal); double cos_ref = pf_ref.dot(norm_vec_ref);

                        if (pt->previous_normal_.dot(plane.normal_) < 0) {
                            pt->normal_ = -plane.normal_;
                        } else {
                            pt->normal_ = plane.normal_;
                        }

                        double normal_update = (pt->normal_ - pt->previous_normal_).norm();

                        pt->previous_normal_ = pt->normal_;

                        if (normal_update < 0.0001 && pt->obs_.size() > 10) {
                            pt->is_converged_ = true;
                            // visual_converged_point.push_back(pt);
                        }
                    }
                }
            }
        }

        float score_max = -1000.;
        for (auto it = pt->obs_.begin(), ite = pt->obs_.end(); it != ite; ++it) {
            Feature *ref_patch_temp = *it;
            float *patch_temp = ref_patch_temp->patch_;
            float NCC_up = 0.0;
            float NCC_down1 = 0.0;
            float NCC_down2 = 0.0;
            float NCC = 0.0;
            float score = 0.0;
            int count = 0;

            V3D pf = ref_patch_temp->T_f_w_ * pt->pos_;
            V3D norm_vec = ref_patch_temp->T_f_w_.rotationMatrix() * pt->normal_;
            pf.normalize();
            double cos_angle = pf.dot(norm_vec);
            // if(fabs(cos_angle) < 0.86) continue; // 20 degree

            float ref_mean;
            if (abs(ref_patch_temp->mean_) < 1e-6) {
                float ref_sum = std::accumulate(patch_temp, patch_temp + patch_size_total, 0.0);
                ref_mean = ref_sum / patch_size_total;
                ref_patch_temp->mean_ = ref_mean;
            }

            for (auto itm = pt->obs_.begin(), itme = pt->obs_.end(); itm != itme; ++itm) {
                if ((*itm)->id_ == ref_patch_temp->id_)
                    continue;
                float *patch_cache = (*itm)->patch_;

                float other_mean;
                if (abs((*itm)->mean_) < 1e-6) {
                    float other_sum =
                        std::accumulate(patch_cache, patch_cache + patch_size_total, 0.0);
                    other_mean = other_sum / patch_size_total;
                    (*itm)->mean_ = other_mean;
                }

                for (int ind = 0; ind < patch_size_total; ind++) {
                    NCC_up += (patch_temp[ind] - ref_mean) * (patch_cache[ind] - other_mean);
                    NCC_down1 += (patch_temp[ind] - ref_mean) * (patch_temp[ind] - ref_mean);
                    NCC_down2 += (patch_cache[ind] - other_mean) * (patch_cache[ind] - other_mean);
                }
                NCC += fabs(NCC_up / sqrt(NCC_down1 * NCC_down2));
                count++;
            }

            NCC = NCC / count;

            score = NCC + cos_angle;

            ref_patch_temp->score_ = score;

            if (score > score_max) {
                score_max = score;
                pt->ref_patch = ref_patch_temp;
                pt->has_ref_patch_ = true;
            }
        }
    }
}

void VIOManager::plotTrackedPoints() {
    int total_points = visual_submap->voxel_points.size();
    if (total_points == 0)
        return;
    // int inlier_count = 0;
    // for (int i = 0; i < img_cp.rows / grid_size; i++)
    // {
    //   cv::line(img_cp, cv::Poaint2f(0, grid_size * i), cv::Point2f(img_cp.cols, grid_size * i), cv::Scalar(255, 255, 255), 1, CV_AA);
    // }
    // for (int i = 0; i < img_cp.cols / grid_size; i++)
    // {
    //   cv::line(img_cp, cv::Point2f(grid_size * i, 0), cv::Point2f(grid_size * i, img_cp.rows), cv::Scalar(255, 255, 255), 1, CV_AA);
    // }
    // for (int i = 0; i < img_cp.rows / grid_size; i++)
    // {
    //   cv::line(img_cp, cv::Point2f(0, grid_size * i), cv::Point2f(img_cp.cols, grid_size * i), cv::Scalar(255, 255, 255), 1, CV_AA);
    // }
    // for (int i = 0; i < img_cp.cols / grid_size; i++)
    // {
    //   cv::line(img_cp, cv::Point2f(grid_size * i, 0), cv::Point2f(grid_size * i, img_cp.rows), cv::Scalar(255, 255, 255), 1, CV_AA);
    // }
    for (int i = 0; i < total_points; i++) {
        VisualPoint *pt = visual_submap->voxel_points[i];
        V2D pc(new_frame_->w2c(pt->pos_));

        if (visual_submap->errors[i] <= visual_submap->propa_errors[i]) {
            // inlier_count++;
            cv::circle(img_cp, cv::Point2f(pc[0], pc[1]), 7, cv::Scalar(0, 255, 0), -1,
                       8); // Green Sparse Align tracked
        } else {
            cv::circle(img_cp, cv::Point2f(pc[0], pc[1]), 7, cv::Scalar(255, 0, 0), -1,
                       8); // Blue Sparse Align tracked
        }
    }
    // std::string text = std::to_string(inlier_count) + " " + std::to_string(total_points);
    // cv::Point2f origin;
    // origin.x = img_cp.cols - 110;
    // origin.y = 20;
    // cv::putText(img_cp, text, origin, cv::FONT_HERSHEY_COMPLEX, 0.7, cv::Scalar(0, 255, 0), 2, 8, 0);
}

void VIOManager::dumpDataForColmap() {
    static int cnt = 1;
    std::ostringstream ss;
    ss << std::setw(5) << std::setfill('0') << cnt;
    std::string cnt_str = ss.str();
    std::string image_path = std::string(ROOT_DIR) + "Log/Colmap/images/" + cnt_str + ".png";

    cv::Mat img_rgb_undistort;
    pinhole_cam->undistortImage(img_rgb, img_rgb_undistort);
    cv::imwrite(image_path, img_rgb_undistort);

    Eigen::Quaterniond q(new_frame_->T_f_w_.rotationMatrix());
    Eigen::Vector3d t = new_frame_->T_f_w_.translation();
    fout_colmap << cnt << " " << std::fixed << std::setprecision(6) // 保证浮点数精度为6位
                << q.w() << " " << q.x() << " " << q.y() << " " << q.z() << " " << t.x() << " "
                << t.y() << " " << t.z() << " " << 1 << " " // CAMERA_ID (假设相机ID为1)
                << cnt_str << ".png" << std::endl;
    fout_colmap << "0.0 0.0 -1" << std::endl;
    cnt++;
}
