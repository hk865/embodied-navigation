/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#include "liv_mapper_internal.hpp"
// 统一自由射线几何预检：与 unified_map_core 共用有限体素精确平面求交判据。
#include "unified_free_ray_validation.hpp"

void LIVMapper::handleFirstFrame() {
    if (!is_first_frame) {
        _first_lidar_time = LidarMeasures.last_lio_update_time;
        p_imu->first_lidar_time = _first_lidar_time; // Only for IMU data log
        is_first_frame = true;
        cout << "FIRST LIDAR FRAME!" << endl;
    }
}

void LIVMapper::gravityAlignment() {
    if (!p_imu->imu_need_init && !gravity_align_finished) {
        std::cout << "Gravity Alignment Starts" << std::endl;
        V3D ez(0, 0, -1), gz(_state.gravity);
        Eigen::Quaterniond G_q_I0 = Eigen::Quaterniond::FromTwoVectors(gz, ez);
        M3D G_R_I0 = G_q_I0.toRotationMatrix();

        _state.pos_end = G_R_I0 * _state.pos_end;
        _state.rot_end = G_R_I0 * _state.rot_end;
        _state.vel_end = G_R_I0 * _state.vel_end;
        _state.gravity = G_R_I0 * _state.gravity;
        gravity_align_finished = true;
        std::cout << "Gravity Alignment Finished" << std::endl;
    }
}

void LIVMapper::processImu() {
    PendingPairExceptionGuard pair_exception_guard{pending_pair, same_pair_vio_handoff};
    // double t0 = omp_get_wtime();

    auto &diag = fastlivo_diag::Logger::instance();
    if (diag.enabled()) {
        const auto &m = LidarMeasures.measures.back();
        const double target = LidarMeasures.lio_vio_flg == LIO ? m.lio_time : m.vio_time;
        diag.set_context(LidarMeasures.lio_vio_flg, fastlivo_diag::nanoseconds(target));
        std::vector<double> values{diag_receipt(),
                                   LidarMeasures.lidar_frame_beg_time,
                                   LidarMeasures.lidar_frame_end_time,
                                   LidarMeasures.last_lio_update_time,
                                   m.lio_time,
                                   m.vio_time,
                                   double(m.imu.size()),
                                   double(p_imu->imu_need_init),
                                   double(gravity_align_en),
                                   double(gravity_align_finished),
                                   _first_lidar_time};
        double front = -1, back = -1, maxgap = 0;
        if (!m.imu.empty()) {
            front = double(diag_stamp(m.imu.front()->header.stamp));
            back = double(diag_stamp(m.imu.back()->header.stamp));
            for (size_t i = 1; i < m.imu.size(); ++i)
                maxgap = std::max(maxgap, stamp2Sec(m.imu[i]->header.stamp) -
                                              stamp2Sec(m.imu[i - 1]->header.stamp));
        }
        values.insert(values.end(), {front, back, maxgap});
        fastlivo_diag::state(values, _state);
        fastlivo_diag::append(values, _state.cov);
        diag.emit(10, -1, -1, std::move(values));
    }
    const bool pair_lio = same_pair_vio_handoff && slam_mode_ == LIVO && LidarMeasures.lio_vio_flg == LIO;
    const bool pair_vio = same_pair_vio_handoff && slam_mode_ == LIVO && LidarMeasures.lio_vio_flg == VIO;
    if ((pair_lio && pending_pair.phase != PendingLivoPair::LioSelected) ||
        (pair_vio && pending_pair.phase != PendingLivoPair::VioSelected))
        throw std::logic_error("LIVO pair IMU phase already consumed or not selected");
    const bool initializing_before = p_imu->imu_need_init;
    if (pair_lio && initializing_before)
        feats_undistort->clear(); // Initialization returns without replacing this output.
    const bool sync_observe_initializing = fastlivo_sync::enabled() && initializing_before;
    p_imu->Process2(LidarMeasures, _state, feats_undistort);
    fastlivo_sync::stage(*this, "imu_processed", true, false, sync_observe_initializing);

    if (gravity_align_en)
        gravityAlignment();

    if (diag.enabled()) {
        std::vector<double> values{diag_receipt(), LidarMeasures.last_lio_update_time,
                                   double(p_imu->imu_need_init), double(gravity_align_finished),
                                   double(feats_undistort->size())};
        fastlivo_diag::state(values, _state);
        fastlivo_diag::append(values, _state.cov);
        diag.emit(11, -1, -1, std::move(values));
    }
    if (pair_lio) {
        if (initializing_before || p_imu->imu_need_init)
            pending_pair.skip(PendingLivoPair::Initializing);
        else if (!feats_undistort || feats_undistort->empty())
            pending_pair.skip(PendingLivoPair::EmptyCloud);
        else if (LidarMeasures.last_lio_update_time != pending_pair.target_time)
            pending_pair.skip(PendingLivoPair::InvalidOutput);
        else
            pending_pair.phase = PendingLivoPair::ImuProcessed;
    } else if (pair_vio) {
        pending_pair.phase = PendingLivoPair::VioImuProcessed;
    }
    state_propagat = _state;
    voxelmap_manager->state_ = _state;
    voxelmap_manager->feats_undistort_ = feats_undistort;

    // double t_prop = omp_get_wtime();

    // std::cout << "[ Mapping ] feats_undistort: " << feats_undistort->size() << std::endl;
    // std::cout << "[ Mapping ] predict cov: " << _state.cov.diagonal().transpose() << std::endl;
    // std::cout << "[ Mapping ] predict sta: " << state_propagat.pos_end.transpose() << state_propagat.vel_end.transpose() << std::endl;
}

void LIVMapper::stateEstimationAndMapping() {
    switch (LidarMeasures.lio_vio_flg) {
    case VIO:
        handleVIO();
        break;
    case LIO:
    case LO:
        handleLIO();
        break;
    }
    // GPS / ground-truth fusion: correct ESIKF state with absolute position
    if (use_gps && gps_received) {
        gpsUpdate();
    }
}

void LIVMapper::handleVIO() {
    PendingPairExceptionGuard pair_exception_guard{pending_pair, same_pair_vio_handoff};
    if (same_pair_vio_handoff && slam_mode_ == LIVO &&
        pending_pair.phase != PendingLivoPair::VioImuProcessed)
        throw std::logic_error("LIVO pair VIO handler without current IMU handoff");
    // BOUNDARY_TIMING_BEGIN handle_vio_all
    fastlivo_timing::Scope timing_handle_vio_all(15);
    // BOUNDARY_TIMING_END handle_vio_all
    // fprintf(stderr, "[ VIO ] handleVIO entered, img empty=%d\n", LidarMeasures.measures.empty() ? -1 : LidarMeasures.measures.back().img.empty());
    // fflush(stderr);
    euler_cur = RotMtoEuler(_state.rot_end);
    fout_pre << std::setw(20) << LidarMeasures.last_lio_update_time - _first_lidar_time << " "
             << euler_cur.transpose() * 57.3 << " " << _state.pos_end.transpose() << " "
             << _state.vel_end.transpose() << " " << _state.bias_g.transpose() << " "
             << _state.bias_a.transpose() << " " << V3D(_state.inv_expo_time, 0, 0).transpose()
             << std::endl;

    // 空点云、非有限位姿、或 handoff 已判无效的 LIO 输出，都不能进入视觉更新。
    const bool empty_cloud = !pcl_w_wait_pub || pcl_w_wait_pub->empty();
    const bool invalid_lio = !isFullStatesGroupFinite(_state) ||
        (slam_mode_ == LIVO && pending_pair.outcome == PendingLivoPair::InvalidOutput);
    if (empty_cloud || invalid_lio) {
        fastlivo_sync::stage(*this,
                             empty_cloud ? "vio_skipped_empty_cloud" : "vio_skipped_invalid_lio",
                             false, false);
        diag_stage(12, 0, _state);
        backendVioSnapshot(false);
        // 无效输入按中止终止配对：绝不让下游收到基于无效 LIO 的视觉提交。
        closePendingSurfaceScan(false, nullptr, false, "vio_skipped_invalid_lio");
        pending_pair.retire(empty_cloud ? PendingLivoPair::VioSkipped
                                        : PendingLivoPair::InvalidOutput);
        fastlivo_sync::stage(*this, "pair_retired", false, false);
        return;
    }

    // 本扫描是否真的带有效图像：空图像既不能做视觉检索，也不能把旧图像当成新关键帧。
    const bool has_valid_image =
        !LidarMeasures.measures.empty() && !LidarMeasures.measures.back().img.empty();

    if (fabs((LidarMeasures.last_lio_update_time - _first_lidar_time) - plot_time) <
        (frame_cnt / 2 * 0.1)) {
        vio_manager->plot_flag = true;
    } else {
        vio_manager->plot_flag = false;
    }

    // 只有本扫描带有效图像、且该扫描在 LIO 阶段确实发过表面观测时才触发检索前回调：
    // 没发过 on_post_lio_surfaces 的扫描绝不向之后新挂载的实例发出孤立 pre。
    auto surface_hook = pending_surface_scan_active_ ? pending_surface_scan_hook_ : nullptr;
    if (has_valid_image && surface_hook) {
        surface_hook->on_pre_vio_retrieve(std::llround(LidarMeasures.last_lio_update_time * 1e9),
                                          *vio_manager);
    }
    // BOUNDARY_TIMING_BEGIN vio_process_open
    {
        fastlivo_timing::Scope timing_vio_process(6);
        // BOUNDARY_TIMING_END vio_process_open
        if (!fastlivo_multicamera::process_archive_frame(*this)) {
            vio_manager->live_frame_ = &voxelmap_manager->live_frame_;
            vio_manager->lidar_diag_ = &voxelmap_manager->last_lidar_diag_;
            vio_manager->processFrame(LidarMeasures.measures.back().img, _pv_list,
                                      voxelmap_manager->voxel_map_,
                                      LidarMeasures.last_lio_update_time - _first_lidar_time);
        }
        // BOUNDARY_TIMING_BEGIN vio_process_close
    }
    // BOUNDARY_TIMING_END vio_process_close
    // 本关键帧的 VIO 结果已确定：位姿非有限按中止；缺少有效图像时传 nullptr，
    // 绝不把 vio_manager 里滞留在上一帧的图像当成新关键帧提交给下游。
    if (!isFullStatesGroupFinite(_state)) {
        closePendingSurfaceScan(false, nullptr, false, "nonfinite_post_vio_state");
    } else if (!has_valid_image) {
        closePendingSurfaceScan(true, nullptr, false, nullptr);
    } else {
        closePendingSurfaceScan(true, vio_manager.get(), vio_manager->last_frame_ekf_updated,
                                nullptr);
    }

    fastlivo_sync::stage(*this, "vio_processed", true, vio_manager->last_frame_ekf_updated);
    const double stamp_s = LidarMeasures.measures.back().vio_time;
    if (const auto final = control_monitor_.on_vio(
            stamp_s, _state.pos_end, _state.rot_end.transpose() * _state.vel_end))
        publishControlHealth(stamp_s, *final);
    backendVioSnapshot(vio_manager->last_frame_ekf_updated);
    diag_stage(12, 1, _state);
    publish_post_vio_odometry(vio_manager->last_frame_ekf_updated);
    if (imu_prop_enable) {
        ekf_finish_once = true;
        latest_ekf_state = _state;
        latest_ekf_time = LidarMeasures.last_lio_update_time;
        state_update_flg = true;
    }

    // int size_sub_map = vio_manager->visual_sub_map_cur.size();
    // visual_sub_map->reserve(size_sub_map);
    // for (int i = 0; i < size_sub_map; i++)
    // {
    //   PointType temp_map;
    //   temp_map.x = vio_manager->visual_sub_map_cur[i]->pos_[0];
    //   temp_map.y = vio_manager->visual_sub_map_cur[i]->pos_[1];
    //   temp_map.z = vio_manager->visual_sub_map_cur[i]->pos_[2];
    //   temp_map.intensity = 0.;
    //   visual_sub_map->push_back(temp_map);
    // }

    publish_frame_world(pubLaserCloudFullRes, vio_manager);
    publish_img_rgb(pubImage, vio_manager);

    euler_cur = RotMtoEuler(_state.rot_end);
    fout_out << std::setw(20) << LidarMeasures.last_lio_update_time - _first_lidar_time << " "
             << euler_cur.transpose() * 57.3 << " " << _state.pos_end.transpose() << " "
             << _state.vel_end.transpose() << " " << _state.bias_g.transpose() << " "
             << _state.bias_a.transpose() << " " << V3D(_state.inv_expo_time, 0, 0).transpose()
             << " " << feats_undistort->points.size() << std::endl;
    pending_pair.retire(PendingLivoPair::VioCompleted);
    fastlivo_sync::stage(*this, "pair_retired", true, vio_manager->last_frame_ekf_updated);
}

void LIVMapper::handleLIO() {
    // 新扫描开始前，上一扫描若仍未配对（例如 VIO 从未运行），按“被新扫描覆盖”中止。
    closePendingSurfaceScan(false, nullptr, false, "superseded_by_new_scan");
    PendingPairExceptionGuard pair_exception_guard{pending_pair, same_pair_vio_handoff};
    if (same_pair_vio_handoff && slam_mode_ == LIVO) {
        if (pending_pair.phase == PendingLivoPair::Skip) {
            fastlivo_sync::stage(*this, "lio_pair_skipped", false, false);
            return;
        }
        if (pending_pair.phase != PendingLivoPair::ImuProcessed)
            throw std::logic_error("LIVO pair LIO handler without current IMU output");
    }
    fastlivo_timing::frame_mark(4);
    // BOUNDARY_TIMING_BEGIN handle_lio_all
    fastlivo_timing::Scope timing_handle_lio_all(14);
    // BOUNDARY_TIMING_END handle_lio_all
    euler_cur = RotMtoEuler(_state.rot_end);
    fout_pre << setw(20) << LidarMeasures.last_lio_update_time - _first_lidar_time << " "
             << euler_cur.transpose() * 57.3 << " " << _state.pos_end.transpose() << " "
             << _state.vel_end.transpose() << " " << _state.bias_g.transpose() << " "
             << _state.bias_a.transpose() << " " << V3D(_state.inv_expo_time, 0, 0).transpose()
             << endl;

    if (!feats_undistort || feats_undistort->empty()) {
        fastlivo_sync::stage(*this, p_imu->imu_need_init ? "lio_skipped_initializing" : "lio_skipped_empty_cloud", false, false);
        diag_stage(13, 0, _state);
        if (slam_mode_ == LIVO) pending_pair.skip(PendingLivoPair::EmptyCloud);
        return;
    }

    double t0 = omp_get_wtime();

    auto &frame = voxelmap_manager->live_frame_;
    PointCloudXYZI::Ptr registration = feats_undistort;
    if (!frontend_features_shm_path.empty()) {
        if (!lvft_reader_.is_open()) lvft_reader_.open(frontend_features_shm_path);
        const bool current = lvft_reader_.is_open() && lvft_reader_.read_latest(lvft_snap_);
        const int64_t scan_ns = std::llround(LidarMeasures.last_lio_update_time * 1e9);
        frame.prepare(current ? &lvft_snap_ : nullptr, scan_ns);
        if (current) {
            registration = live_control::registration_cloud<PointCloudXYZI>(
                feats_undistort, lvft_snap_, scan_ns,
                _state.rot_end * extR, _state.rot_end * extT + _state.pos_end);
            if (registration->size() < feats_undistort->size()) {
                voxelmap_manager->pre_dyn_box_pts_ += (feats_undistort->size() - registration->size());
            }
        }
    } else {
        frame.prepare(nullptr, 0);
    }
    const auto masked = [&](const PointType &point) {
        PointType odom;
        pointBodyToWorld(point, odom);
        return frame.excluded(V3D(odom.x, odom.y, odom.z));
    };
    const auto removeMasked = [&](PointCloudXYZI &cloud) {
        cloud.erase(std::remove_if(cloud.begin(), cloud.end(), masked), cloud.end());
    };
    if (registration->empty()) {
        feats_down_body->clear();
    } else {
        downSizeFilterSurf.setInputCloud(registration);
        downSizeFilterSurf.filter(*feats_down_body);
    }
    if (frame.hasBoxes()) {
        const size_t before_mask_n = feats_down_body->points.size();
        removeMasked(*feats_down_body);
        if (feats_down_body->points.size() < before_mask_n) {
            voxelmap_manager->pre_dyn_box_pts_ += (before_mask_n - feats_down_body->points.size());
        }
    }

    double t_down = omp_get_wtime();

    feats_down_size = feats_down_body->points.size();
    if (feats_down_size == 0) {
        // 全帧命中动态盒时，不得把原点云重新送入建图，也不能复用上一帧的视觉配对。
        pcl_w_wait_pub->clear();
        _pv_list.clear();
        if (same_pair_vio_handoff && slam_mode_ == LIVO) pending_pair.skip(PendingLivoPair::EmptyCloud);
        updateLiveControl();
        fastlivo_sync::stage(*this, "lio_pair_skipped", false, false);
        return;
    }
    voxelmap_manager->feats_down_body_ = feats_down_body;
    transformLidar(_state.rot_end, _state.pos_end, feats_down_body, feats_down_world);
    voxelmap_manager->feats_down_world_ = feats_down_world;
    voxelmap_manager->feats_down_size_ = feats_down_size;

    // 有动态盒的首帧延后到校正位姿确定后，由 UpdateVoxelMap 直接初始化静态体素。
    if (!lidar_map_inited && !frame.hasBoxes()) {
        lidar_map_inited = true;
        voxelmap_manager->BuildVoxelMap();
    }

    double t1 = omp_get_wtime();

    voxelmap_manager->StateEstimation(state_propagat);
    _state = voxelmap_manager->state_;
    updateLiveControl();
    diag_stage(13, 1, _state);
    if (const size_t n_priors = frame.lastScanPriorCount(); n_priors > 0) {
        ++lvft_fused_frames_;
        lvft_fused_priors_ += n_priors;
        RCLCPP_INFO_THROTTLE(this->node->get_logger(), *this->node->get_clock(), 5000,
                             "[LVFT_FUSION] fused_frames=%zu total_priors=%zu last_priors=%zu",
                             lvft_fused_frames_, lvft_fused_priors_, n_priors);
    }
    if (frame.hasBoxes()) {
        // 最终位姿可能把点移入盒内。同步压紧同一索引下的束和协方差，后端与静态图共用。
        auto &manager = *voxelmap_manager;
        size_t kept = 0;
        for (size_t i = 0; i < feats_down_body->size(); ++i) {
            if (masked(feats_down_body->points[i])) continue;
            if (kept != i) {
                feats_down_body->points[kept] = feats_down_body->points[i];
                manager.pv_list_[kept] = manager.pv_list_[i];
                manager.cross_mat_list_[kept] = manager.cross_mat_list_[i];
                manager.body_cov_list_[kept] = manager.body_cov_list_[i];
            }
            ++kept;
        }
        feats_down_body->resize(kept);
        manager.pv_list_.resize(kept);
        manager.cross_mat_list_.resize(kept);
        manager.body_cov_list_.resize(kept);
        manager.feats_down_size_ = feats_down_size = kept;
        if (dense_map_en) removeMasked(*feats_undistort);
        if (kept) lidar_map_inited = true;
    }
    _pv_list = voxelmap_manager->pv_list_;
    backendLioSnapshot();

    double t2 = omp_get_wtime();

    if (imu_prop_enable) {
        ekf_finish_once = true;
        latest_ekf_state = _state;
        latest_ekf_time = LidarMeasures.last_lio_update_time;
        state_update_flg = true;
    }

    if (pose_output_en) {
        static bool pos_opend = false;
        static int ocount = 0;
        std::ofstream outFile, evoFile;
        if (!pos_opend) {
            evoFile.open(std::string(ROOT_DIR) + "Log/result/" + seq_name + ".txt", std::ios::out);
            pos_opend = true;
            if (!evoFile.is_open())
                RCLCPP_ERROR(this->node->get_logger(), "open fail\n");
        } else {
            evoFile.open(std::string(ROOT_DIR) + "Log/result/" + seq_name + ".txt", std::ios::app);
            if (!evoFile.is_open())
                RCLCPP_ERROR(this->node->get_logger(), "open fail\n");
        }
        Eigen::Matrix4d outT;
        Eigen::Quaterniond q(_state.rot_end);
        evoFile << std::fixed;
        evoFile << LidarMeasures.last_lio_update_time << " " << _state.pos_end[0] << " "
                << _state.pos_end[1] << " " << _state.pos_end[2] << " " << q.x() << " " << q.y()
                << " " << q.z() << " " << q.w() << std::endl;
    }

    euler_cur = RotMtoEuler(_state.rot_end);
    geoQuat = tf::createQuaternionMsgFromRollPitchYaw(euler_cur(0), euler_cur(1), euler_cur(2));
    fastlivo_timing::frame_mark(5);
    publish_odometry(pubOdomAftMapped);
    fastlivo_timing::frame_mark(6);

    double t3 = omp_get_wtime();

    PointCloudXYZI::Ptr world_lidar(new PointCloudXYZI());
    transformLidar(_state.rot_end, _state.pos_end, feats_down_body, world_lidar);
    for (size_t i = 0; i < world_lidar->points.size(); i++) {
        voxelmap_manager->pv_list_[i].point_w << world_lidar->points[i].x, world_lidar->points[i].y,
            world_lidar->points[i].z;
        M3D point_crossmat = voxelmap_manager->cross_mat_list_[i];
        M3D var = voxelmap_manager->body_cov_list_[i];
        var = (_state.rot_end * extR) * var * (_state.rot_end * extR).transpose() +
              (-point_crossmat) * _state.cov.block<3, 3>(0, 0) * (-point_crossmat).transpose() +
              _state.cov.block<3, 3>(3, 3);
        voxelmap_manager->pv_list_[i].var = var;
    }
    if (fastlivo_diag::Logger::instance().detail()) {
        std::vector<double> values{double(voxelmap_manager->pv_list_.size()), 15};
        fastlivo_diag::state(values, _state);
        for (const auto &pv : voxelmap_manager->pv_list_) {
            fastlivo_diag::append(values, pv.point_b);
            fastlivo_diag::append(values, pv.point_w);
            fastlivo_diag::append(values, pv.var);
        }
        fastlivo_diag::Logger::instance().emit(14, -1, -1, std::move(values));
    }
    const V3D sensor_origin_W = _state.rot_end * extT + _state.pos_end;
    const int64_t rev_scan_ns = std::llround(LidarMeasures.last_lio_update_time * 1e9);
    const bool rev_pose_valid = isFullStatesGroupFinite(_state);
    const uint64_t rev_calib_rev =
        voxelmap_manager->unified_reversible_map_.current_metadata().calibration_revision;
    voxelmap_manager->SeparateDynamicAndStaticPoints(
        sensor_origin_W, rev_scan_ns, rev_pose_valid, true, rev_calib_rev);
    if (voxelmap_manager->static_pv_list_.size() >= 20) {
        voxelmap_manager->UpdateVoxelMap(voxelmap_manager->static_pv_list_);
    }
    _pv_list = voxelmap_manager->static_pv_list_;
    if (pubDynamicCloud && !voxelmap_manager->dynamic_points_world_.empty()) {
        PointCloudXYZI dyn_cloud(voxelmap_manager->dynamic_points_world_.size(), 1);
        for (size_t di = 0; di < voxelmap_manager->dynamic_points_world_.size(); ++di) {
            const auto &dp = voxelmap_manager->dynamic_points_world_[di];
            dyn_cloud.points[di].x = static_cast<float>(dp.x());
            dyn_cloud.points[di].y = static_cast<float>(dp.y());
            dyn_cloud.points[di].z = static_cast<float>(dp.z());
            dyn_cloud.points[di].intensity = 1.0f;
        }
        sensor_msgs::msg::PointCloud2 dyn_msg;
        pcl::toROSMsg(dyn_cloud, dyn_msg);
        dyn_msg.header.frame_id = odom_frame;
        dyn_msg.header.stamp = sec2Stamp(LidarMeasures.last_lio_update_time);
        pubDynamicCloud->publish(dyn_msg);
    }

    // 按关键帧位移(>=0.5m)、旋转(>=0.2rad)或存在待提交负射线证据，更新 UnifiedReversibleMap 四态与 4D 区间。
    const double kf_trans_m = (_state.pos_end - last_rev_kf_pos_).norm();
    const double rot_trace =
        std::clamp(0.5 * ((last_rev_kf_rot_.transpose() * _state.rot_end).trace() - 1.0), -1.0, 1.0);
    const double kf_rot_rad = std::acos(rot_trace);
    const bool need_rev_kf = !has_last_rev_kf_ || kf_trans_m >= 0.5 || kf_rot_rad >= 0.2;
    uint64_t rev_kf_id_for_scan = 0;
    // 每扫描先失效上一扫描的射线副本；只有本扫描真正写入可逆关键帧时才重新填充。
    voxelmap_manager->last_rev_kf_rays_.clear();
    voxelmap_manager->last_rev_kf_lidar_admitted_ = false;
    if (rev_pose_valid && (need_rev_kf || !voxelmap_manager->pending_cleared_rays_.empty())) {
        embodied_navigation::unified_map::KeyframeObservationBatch rev_batch;
        rev_batch.keyframe_id = next_rev_kf_id_++;
        rev_kf_id_for_scan = rev_batch.keyframe_id;
        rev_batch.stamp_ns = rev_scan_ns;
        rev_batch.T_W_I = Eigen::Isometry3d::Identity();
        rev_batch.T_W_I.linear() = _state.rot_end;
        rev_batch.T_W_I.translation() = _state.pos_end;
        rev_batch.pose_valid = rev_pose_valid;
        rev_batch.extrinsic_valid = true;
        rev_batch.calibration_revision = rev_calib_rev;

        const Eigen::Isometry3d T_I_W = rev_batch.T_W_I.inverse();
        std::unordered_map<uint64_t, std::vector<Eigen::Vector3d>> grouped_pts_I;
        if (need_rev_kf && voxelmap_manager->static_pv_list_.size() >= 20) {
            // 进入正几何点簇入图分支才标记本关键帧允许正几何准入。
            voxelmap_manager->last_rev_kf_lidar_admitted_ = true;
            grouped_pts_I.reserve(voxelmap_manager->static_pv_list_.size() / 4 + 16);
            for (const auto &pv : voxelmap_manager->static_pv_list_) {
                const uint64_t sid =
                    embodied_navigation::unified_map::UnifiedReversibleMap::pack_grid_surface_id(
                        pv.point_w, 0.5);
                grouped_pts_I[sid].push_back(T_I_W * pv.point_w);
            }
            rev_batch.lidar_clusters.reserve(grouped_pts_I.size());
            const size_t ray_stride =
                std::max<size_t>(1, grouped_pts_I.size() / static_cast<size_t>(512));
            size_t cluster_idx = 0;
            for (auto &kv : grouped_pts_I) {
                if (kv.second.empty()) {
                    continue;
                }
                embodied_navigation::unified_map::KeyframeObservationBatch::SurfacePointsI sp;
                sp.surface_id = kv.first;
                sp.static_prior = 0.5;
                if ((cluster_idx % ray_stride) == 0 && rev_batch.rays.size() < 512) {
                    embodied_navigation::unified_map::RawRayEvidence ray;
                    ray.keyframe_id = rev_batch.keyframe_id;
                    ray.surface_id = kv.first;
                    ray.stamp_ns = rev_batch.stamp_ns;
                    ray.origin_I = extT;
                    ray.hit_point_I = kv.second.front();
                    ray.is_hit = true;
                    ray.pose_valid = rev_batch.pose_valid;
                    ray.extrinsic_valid = true;
                    ray.in_fov = true;
                    ray.calibration_revision = rev_batch.calibration_revision;
                    rev_batch.rays.push_back(ray);
                }
                sp.points_I = std::move(kv.second);
                rev_batch.lidar_clusters.push_back(std::move(sp));
                ++cluster_idx;
            }
        }
        // 将 10 Hz 射线穿空产出的真实负观测射线（is_hit=false，保留原始采集时刻与校验标志）补入统一可逆地图。
        // 入账前先做世界系自由射线几何预检：丢弃错格/未命中/无效表面的负射线，避免污染主图状态与录制流；
        // 预检与 UMC apply_ray_pass_locked 共享同一套有限体素精确平面求交判据（DDA + test_ray_voxel_surface_clearance）。
        const embodied_navigation::unified_map::UnifiedMapConfig free_ray_config{};
        for (const auto &cr : voxelmap_manager->pending_cleared_rays_) {
            const uint64_t sid =
                embodied_navigation::unified_map::UnifiedReversibleMap::pack_grid_surface_id(
                    cr.voxel_center_W, free_ray_config.voxel_size_m);
            if (!embodied_navigation::live_frontend::validate_online_free_ray(
                    sid, cr.origin_W, cr.ray_hit_W,
                    voxelmap_manager->unified_reversible_map_, free_ray_config)) {
                continue;
            }
            embodied_navigation::unified_map::RawRayEvidence free_ray;
            free_ray.keyframe_id = rev_batch.keyframe_id;
            free_ray.surface_id = sid;
            free_ray.stamp_ns = cr.stamp_ns;
            free_ray.origin_I = T_I_W * cr.origin_W;
            free_ray.hit_point_I = T_I_W * cr.ray_hit_W;
            free_ray.is_hit = false;
            free_ray.pose_valid = cr.pose_valid;
            free_ray.extrinsic_valid = cr.extrinsic_valid;
            free_ray.in_fov = true;
            free_ray.calibration_revision = cr.calibration_revision;
            rev_batch.rays.push_back(free_ray);
        }
        // 在清空待提交负射线之前整体留一份副本，供 on_post_lio_surfaces 写入统一观测流。
        voxelmap_manager->last_rev_kf_rays_ = rev_batch.rays;
        voxelmap_manager->pending_cleared_rays_.clear();
        const bool rev_admitted =
            voxelmap_manager->unified_reversible_map_.ingest_keyframe(rev_batch);
        if (!rev_admitted) {
            // 底层拒收该关键帧时，撤销本扫描的全部准入标记与射线副本，避免下游误用。
            voxelmap_manager->last_rev_kf_rays_.clear();
            voxelmap_manager->last_rev_kf_lidar_admitted_ = false;
        }
        // 只有真正被采纳的关键帧才推进上一次关键帧位姿，否则下一扫描仍会重试建帧。
        if (rev_admitted && need_rev_kf) {
            last_rev_kf_pos_ = _state.pos_end;
            last_rev_kf_rot_ = _state.rot_end;
            has_last_rev_kf_ = true;
        }
    } else {
        // 位姿非有限时不写入任何可逆关键帧，但仍清掉待提交负射线，避免污染后续扫描。
        voxelmap_manager->pending_cleared_rays_.clear();
    }

    double t4 = omp_get_wtime();

    if (voxelmap_manager->config_setting_.map_sliding_en) {
        voxelmap_manager->mapSliding();
    }

    PointCloudXYZI::Ptr laserCloudFullRes(dense_map_en ? feats_undistort : feats_down_body);
    int size = laserCloudFullRes->points.size();
    PointCloudXYZI::Ptr laserCloudWorld(new PointCloudXYZI(size, 1));

    for (int i = 0; i < size; i++) {
        RGBpointBodyToWorld(&laserCloudFullRes->points[i], &laserCloudWorld->points[i]);
    }
    *pcl_w_wait_pub = *laserCloudWorld;

    // Occupancy mapping needs the complete deskewed scan, including points
    // outside the camera field of view. Keep the coloured topic unchanged.
    // BOUNDARY_TIMING_BEGIN navigation_cloud_open
    {
        fastlivo_timing::Scope timing_navigation_cloud(7);
        // BOUNDARY_TIMING_END navigation_cloud_open
        fastlivo_timing::frame_mark(7);
        sensor_msgs::msg::PointCloud2 navigation_cloud;
        pcl::toROSMsg(*laserCloudWorld, navigation_cloud);
        navigation_cloud.header.frame_id = odom_frame;
        navigation_cloud.header.stamp = sec2Stamp(LidarMeasures.last_lio_update_time);
        fastlivo_timing::frame_mark(8);
        pubNavigationCloud->publish(navigation_cloud);
        fastlivo_timing::frame_mark(9);
        // BOUNDARY_TIMING_BEGIN navigation_cloud_close
    }
    // BOUNDARY_TIMING_END navigation_cloud_close

    publish_frame_world(pubLaserCloudFullRes, vio_manager);
    if (pub_effect_point_en)
        publish_effect_world(pubLaserCloudEffect, voxelmap_manager->ptpl_list_);
    if (voxelmap_manager->config_setting_.is_pub_plane_map_)
        voxelmap_manager->pubVoxelMap();
    publish_path(pubPath);
    publish_mavros(mavros_pose_publisher);

    frame_num++;
    aver_time_consu = aver_time_consu * (frame_num - 1) / frame_num + (t4 - t0) / frame_num;

    // aver_time_icp = aver_time_icp * (frame_num - 1) / frame_num + (t2 - t1) / frame_num;
    // aver_time_map_inre = aver_time_map_inre * (frame_num - 1) / frame_num + (t4 - t3) / frame_num;
    // aver_time_solve = aver_time_solve * (frame_num - 1) / frame_num + (solve_time) / frame_num;
    // aver_time_const_H_time = aver_time_const_H_time * (frame_num - 1) / frame_num + solve_const_H_time / frame_num;
    // printf("[ mapping time ]: per scan: propagation %0.6f downsample: %0.6f match: %0.6f solve: %0.6f  ICP: %0.6f  map incre: %0.6f total: %0.6f \n"
    //         "[ mapping time ]: average: icp: %0.6f construct H: %0.6f, total: %0.6f \n",
    //         t_prop - t0, t1 - t_prop, match_time, solve_time, t3 - t1, t5 - t3, t5 - t0, aver_time_icp, aver_time_const_H_time, aver_time_consu);

    // printf("\033[1;36m[ LIO mapping time ]: current scan: icp: %0.6f secs, map incre: %0.6f secs, total: %0.6f secs.\033[0m\n"
    //         "\033[1;36m[ LIO mapping time ]: average: icp: %0.6f secs, map incre: %0.6f secs, total: %0.6f secs.\033[0m\n",
    //         t2 - t1, t4 - t3, t4 - t0, aver_time_icp, aver_time_map_inre, aver_time_consu);
    euler_cur = RotMtoEuler(_state.rot_end);
    fout_out << std::setw(20) << LidarMeasures.last_lio_update_time - _first_lidar_time << " "
             << euler_cur.transpose() * 57.3 << " " << _state.pos_end.transpose() << " "
             << _state.vel_end.transpose() << " " << _state.bias_g.transpose() << " "
             << _state.bias_a.transpose() << " " << V3D(_state.inv_expo_time, 0, 0).transpose()
             << " " << feats_undistort->points.size() << std::endl;
    if (slam_mode_ == LIVO) {
        // No residual threshold: normal bootstrap/map-building is a valid LIO
        // completion too. Never authorize VIO from an old cloud or nonfinite state.
        if (isFullStatesGroupFinite(_state) && pcl_w_wait_pub && !pcl_w_wait_pub->empty() &&
            LidarMeasures.last_lio_update_time == pending_pair.target_time)
            pending_pair.phase = PendingLivoPair::LioReady;
        else
            pending_pair.skip(PendingLivoPair::InvalidOutput);
    }
    // 只有位姿有限、点云已就绪、且 LIVO 配对已授权的扫描才对外发出表面观测；
    // 无效扫描（含 handoff 下被跳过的配对）根本不发 on_post_lio_surfaces，因此不存在悬挂观测。
    const bool can_emit_surface_scan = isFullStatesGroupFinite(_state) && pcl_w_wait_pub &&
        !pcl_w_wait_pub->empty() &&
        (slam_mode_ != LIVO || img_en == 0 || pending_pair.phase == PendingLivoPair::LioReady);
    if (can_emit_surface_scan) {
        // 发出观测的同时把本扫描固定到这个钩子实例上，后续收尾不再读取当前挂载的实例。
        if (auto surface_hook = acquireSurfacePipelineHook()) {
            ++surface_scan_seq_;
            pending_surface_scan_active_ = true;
            pending_surface_scan_seq_ = surface_scan_seq_;
            pending_surface_scan_rev_kf_id_ = rev_kf_id_for_scan;
            pending_surface_scan_stamp_ns_ = rev_scan_ns;
            pending_surface_scan_hook_ = surface_hook;
            surface_hook->on_post_lio_surfaces(surface_scan_seq_, rev_kf_id_for_scan, rev_scan_ns,
                                               _state, *voxelmap_manager, feats_down_body);
        }
        // 没有视觉后继（ONLY_LIO / ONLY_LO / 关闭视觉）时立即按“无视觉更新”提交。
        if (slam_mode_ != LIVO || img_en == 0)
            closePendingSurfaceScan(true, nullptr, false, nullptr);
    }
    fastlivo_sync::stage(*this, "lio_completed", true, false);
    // Optional diagnostic copy only, after the current LIO/map update and before
    // the paired VIO. The default-disabled exporter never changes native state.
    fastlivo_visual_snapshot::export_if_requested(_state, _pv_list,
        voxelmap_manager->voxel_map_, LidarMeasures.last_lio_update_time,
        pending_pair.source_stamp_valid ? pending_pair.source_stamp_ns : 0,
        odom_frame, raw_body_frame, voxelmap_manager->config_setting_.max_voxel_size_);

}

void LIVMapper::run(rclcpp::Node::SharedPtr &node) {
    int status_interval = 0;
    start_ingress();
    std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> serial_executor;
    std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> imu_priority_executor;
    try {
        if (pipeline_mode == "serial") {
            serial_executor = std::make_unique<rclcpp::executors::SingleThreadedExecutor>();
            serial_executor->add_node(this->node);
            if (serial_imu_priority) {
                imu_priority_executor =
                    std::make_unique<rclcpp::executors::SingleThreadedExecutor>();
                imu_priority_executor->add_callback_group(imu_priority_group,
                                                          this->node->get_node_base_interface());
            }
        }
        while (rclcpp::ok()) {
            // BOUNDARY_TIMING_BEGIN spin_some_open
            {
                fastlivo_timing::Scope timing_spin_some(8);
                // BOUNDARY_TIMING_END spin_some_open
                if (fast_livo2_core::mapping_stop_requested())
                    break;
                // One owner and original callbacks, with a cooperative1ms ready-work
                // budget. Re-collect queued sensor work without dropping old IMU samples.
                // A running callback is not preempted by the executor time budget.
                // Both passes execute on this owner thread, before receive assigns a sequence.
                if (imu_priority_executor) {
                    imu_priority_executor->spin_all(std::chrono::milliseconds(1));
                    if (!rclcpp::ok())
                        break;
                }
                if (pipeline_mode == "serial")
                    serial_executor->spin_all(std::chrono::milliseconds(1));
                else
                    commit_ingress();
                // BOUNDARY_TIMING_BEGIN spin_some_close
            }
            // BOUNDARY_TIMING_END spin_some_close
            // SIGINT may invalidate the context while spin_some() is returning.  Do
            // not enter one more synchronization / mapping cycle with that context.
            if (!rclcpp::ok())
                break;
            // Periodic status: print buffer sizes every ~1s (5000 iterations)
            if (++status_interval >= 5000) {
                status_interval = 0;
                if (img_en || lidar_en || imu_en) {
                    RCLCPP_INFO(this->node->get_logger(),
                                "[ STATUS ] lid_buf=%zu img_buf=%zu imu_buf=%zu first_frame=%d lio_time=%.1f",
                                lid_raw_data_buffer.size(), img_buffer.size(), imu_buffer.size(),
                                (int)is_first_frame, LidarMeasures.last_lio_update_time);
                }
            }
            // fprintf(stderr, "[ Main ] after spin_some\n"); fflush(stderr);
            fastlivo_timing::frame_reset();
            if (!sync_packages(LidarMeasures)) {
                // rclcpp::Rate::sleep() may throw after SIGINT invalidates the context,
                // turning a normal launch shutdown into an abort before final PCD save.
                std::this_thread::sleep_for(std::chrono::microseconds(200));
                continue;
            }
            // fprintf(stderr, "[ Main ] after sync_packages\n"); fflush(stderr);
            fastlivo_timing::frame_mark(1);
            handleFirstFrame();

            // fprintf(stderr, "[ Main ] before processImu\n"); fflush(stderr);
            fastlivo_timing::frame_mark(2);
            processImu();
            fastlivo_timing::frame_mark(3);
            // fprintf(stderr, "[ Main ] before stateEstimation\n"); fflush(stderr);

            stateEstimationAndMapping();
            // fprintf(stderr, "[ Main ] after stateEstimation\n"); fflush(stderr);
        }
    } catch (...) {
        // PRIMARY_EXCEPTION_PRESERVATION_BEGIN
        const auto primary_exception = std::current_exception();
        pending_pair.retire(PendingLivoPair::Aborted);
        try {
            ingress_queue.fail("owner run exception");
        } catch (...) {
        }
        try {
            stop_ingress(false);
        } catch (const std::exception &cleanup_error) {
            std::fprintf(stderr, "V19 secondary cleanup failure: %.512s\n", cleanup_error.what());
        } catch (...) {
            std::fprintf(stderr, "V19 secondary cleanup failure: non-std exception\n");
        }
        std::rethrow_exception(primary_exception);
        // PRIMARY_EXCEPTION_PRESERVATION_END
    }
    stop_ingress(rclcpp::ok() && fast_livo2_core::mapping_stop_requested());
    pending_pair.retire(PendingLivoPair::Aborted);
    fastlivo_sync::flush(*this);
    savePCD();
    // 正常退出路径显式收尾统一表面观测流（幂等）：校验观测流尾收据/刷新/关闭与最终摘要原子发布。
    // 位于主循环 try/catch 之外，失败抛异常经 run_mapping 传到 live_frontend_ros main 返回码 2；
    // 未挂载挂钩时 acquireSurfacePipelineHook() 为空，零钩子路径行为不变。
    if (auto surface_hook = acquireSurfacePipelineHook()) {
        std::string finalize_err;
        if (!surface_hook->finalize(&finalize_err)) {
            throw std::runtime_error("统一表面观测流收尾失败: " + finalize_err);
        }
    }
}

void LIVMapper::prop_imu_once(StatesGroup &imu_prop_state, const double dt, V3D acc_avr,
                              V3D angvel_avr) {
    double mean_acc_norm = p_imu->IMU_mean_acc_norm;
    // Normalize accelerometer scale by the initial mean norm using
    // G_m_s2 / mean_acc_norm, then subtract the accelerometer bias.
    acc_avr = acc_avr * G_m_s2 / mean_acc_norm - imu_prop_state.bias_a;
    angvel_avr -= imu_prop_state.bias_g;

    M3D Exp_f = Exp(angvel_avr, dt);
    /* propogation of IMU attitude */
    imu_prop_state.rot_end = imu_prop_state.rot_end * Exp_f;

    /* Specific acceleration (global frame) of IMU */
    V3D acc_imu =
        imu_prop_state.rot_end * acc_avr +
        V3D(imu_prop_state.gravity[0], imu_prop_state.gravity[1], imu_prop_state.gravity[2]);

    /* propogation of IMU */
    imu_prop_state.pos_end =
        imu_prop_state.pos_end + imu_prop_state.vel_end * dt + 0.5 * acc_imu * dt * dt;

    /* velocity of IMU */
    imu_prop_state.vel_end = imu_prop_state.vel_end + acc_imu * dt;
}

void LIVMapper::imu_prop_callback() {
    if (p_imu->imu_need_init || !new_imu || !ekf_finish_once) {
        return;
    }
    mtx_buffer_imu_prop.lock();
    new_imu = false; // 控制 propagate 频率和 IMU 频率一致
    if (imu_prop_enable && !prop_imu_buffer.empty()) {
        static double last_t_from_lidar_end_time = 0;
        if (state_update_flg) {
            imu_propagate = latest_ekf_state;
            // drop all useless imu pkg
            while ((!prop_imu_buffer.empty() &&
                    stamp2Sec(prop_imu_buffer.front().header.stamp) < latest_ekf_time)) {
                prop_imu_buffer.pop_front();
            }
            last_t_from_lidar_end_time = 0;
            for (int i = 0; i < prop_imu_buffer.size(); i++) {
                double t_from_lidar_end_time =
                    stamp2Sec(prop_imu_buffer[i].header.stamp) - latest_ekf_time;
                double dt = t_from_lidar_end_time - last_t_from_lidar_end_time;
                // cout << "prop dt" << dt << ", " << t_from_lidar_end_time << ", " << last_t_from_lidar_end_time << endl;
                V3D acc_imu(prop_imu_buffer[i].linear_acceleration.x,
                            prop_imu_buffer[i].linear_acceleration.y,
                            prop_imu_buffer[i].linear_acceleration.z);
                V3D omg_imu(prop_imu_buffer[i].angular_velocity.x,
                            prop_imu_buffer[i].angular_velocity.y,
                            prop_imu_buffer[i].angular_velocity.z);
                prop_imu_once(imu_propagate, dt, acc_imu, omg_imu);
                last_t_from_lidar_end_time = t_from_lidar_end_time;
            }
            state_update_flg = false;
        } else {
            V3D acc_imu(newest_imu.linear_acceleration.x, newest_imu.linear_acceleration.y,
                        newest_imu.linear_acceleration.z);
            V3D omg_imu(newest_imu.angular_velocity.x, newest_imu.angular_velocity.y,
                        newest_imu.angular_velocity.z);
            double t_from_lidar_end_time = stamp2Sec(newest_imu.header.stamp) - latest_ekf_time;
            double dt = t_from_lidar_end_time - last_t_from_lidar_end_time;
            prop_imu_once(imu_propagate, dt, acc_imu, omg_imu);
            last_t_from_lidar_end_time = t_from_lidar_end_time;
        }

        V3D posi, vel_i;
        Eigen::Quaterniond q;
        posi = imu_propagate.pos_end;
        vel_i = imu_propagate.vel_end;
        q = Eigen::Quaterniond(imu_propagate.rot_end);
        imu_prop_odom.header.frame_id = "world";
        imu_prop_odom.header.stamp = newest_imu.header.stamp;
        imu_prop_odom.pose.pose.position.x = posi.x();
        imu_prop_odom.pose.pose.position.y = posi.y();
        imu_prop_odom.pose.pose.position.z = posi.z();
        imu_prop_odom.pose.pose.orientation.w = q.w();
        imu_prop_odom.pose.pose.orientation.x = q.x();
        imu_prop_odom.pose.pose.orientation.y = q.y();
        imu_prop_odom.pose.pose.orientation.z = q.z();
        imu_prop_odom.twist.twist.linear.x = vel_i.x();
        imu_prop_odom.twist.twist.linear.y = vel_i.y();
        imu_prop_odom.twist.twist.linear.z = vel_i.z();
        pubImuPropOdom->publish(imu_prop_odom);
    }
    mtx_buffer_imu_prop.unlock();
}
