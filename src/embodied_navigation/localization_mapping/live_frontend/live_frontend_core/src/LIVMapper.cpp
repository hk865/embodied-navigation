/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#include "liv_mapper_internal.hpp"
#include <opencv2/imgproc.hpp>
#include <vikit/pinhole_camera.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

// 读取 Linux 运行时伪文件 /proc/self/status 的峰值常驻内存 VmHWM（kB）并换算为 MB。
// 该路径由内核提供、用于进程自省，不属于工程路径；读取失败或无该字段时返回 0。
double read_peak_rss_mb() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmHWM:", 0) != 0) continue;
        const char *p = line.c_str() + 6;
        while (*p == ' ' || *p == '\t') ++p;
        char *end = nullptr;
        const double kb = std::strtod(p, &end);
        if (end == p || !std::isfinite(kb) || kb < 0.0) return 0.0;
        return kb / 1024.0;
    }
    return 0.0;
}

} // namespace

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
    const bool pair_lio = slam_mode_ == LIVO && LidarMeasures.lio_vio_flg == LIO;
    const bool pair_vio = slam_mode_ == LIVO && LidarMeasures.lio_vio_flg == VIO;
    if ((pair_lio && pending_pair.phase != PendingLivoPair::LioSelected) ||
        (pair_vio && pending_pair.phase != PendingLivoPair::VioSelected))
        throw std::logic_error("LIVO pair IMU phase already consumed or not selected");
    if (pair_vio) {
        // 图像只消费同一传播终点。新到的 IMU 仍在队列中，重跑 Process2 会清空本对点云。
        const auto &m = LidarMeasures.measures.back();
        if (!m.imu.empty() || m.vio_time != pending_pair.target_time ||
            m.lio_time != m.vio_time || !pending_frame_ ||
            pending_frame_->stamp_ns != std::llround(m.vio_time * 1e9))
            throw std::logic_error("inconsistent LIVO handoff");
        pending_pair.phase = PendingLivoPair::VioImuProcessed;
        fastlivo_sync::stage(*this, "vio_prior_handoff", true, false);
        return;
    }
    last_effective_residual_count_ = 0;
    const bool initializing_before = p_imu->imu_need_init;
    if (initializing_before) feats_undistort->clear();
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
    }
    state_propagat = _state;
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
}

// 所有入口共用一次估计。提交被拒或只有初始化证据时，绝不发布为已收敛后验。
std::optional<bool> LIVMapper::runUnifiedEstimationAndCommit(LidarFrameInput &frame,
                                                              const cv::Mat &raw_img) {
    using namespace embodied_navigation::live_frontend;
    ++uf_calls_total_;
    std::optional<CurrentImage> image;
    if (!raw_img.empty()) {
        last_raw_rgb_img_ = raw_img;
        if (raw_img.cols != visual_cam_->width() || raw_img.rows != visual_cam_->height()) {
            const double scale = visual_cam_->scale();
            if (int(raw_img.cols * scale) != visual_cam_->width() ||
                int(raw_img.rows * scale) != visual_cam_->height())
                throw std::invalid_argument("image size does not match camera calibration");
            cv::resize(raw_img, last_raw_rgb_img_, {visual_cam_->width(), visual_cam_->height()});
        }
        last_rgb_img_ = last_raw_rgb_img_;
        cv::Mat gray;
        cv::cvtColor(last_raw_rgb_img_, gray, cv::COLOR_BGR2GRAY);
        visual_frame_ = std::make_unique<Frame>(visual_cam_.get(), gray);
        const M3D R_C_W =
            Eigen::Quaterniond(R_C_I_ * frame.prior.rot_end.transpose()).normalized().toRotationMatrix();
        visual_frame_->T_f_w_prior_ = Sophus::SE3<double>(R_C_W, t_C_I_ - R_C_W * frame.prior.pos_end);
        // 显示投影沿用原相机模型。只有校正后的针孔图像可交给光度行。
        if (auto *camera = dynamic_cast<vk::PinholeCamera *>(visual_cam_.get())) {
            image.emplace();
            image->source_stamp_ns = pending_pair.source_stamp_ns;
            image->stamp_ns = frame.stamp_ns;
            image->T_C_I.linear() = R_C_I_;
            image->T_C_I.translation() = t_C_I_;
            image->fx = cam_fx_;
            image->fy = cam_fy_;
            image->cx = cam_cx_;
            image->cy = cam_cy_;
            // 加载器以首项判断畸变。仅高阶或切向项非零时仍须按实际标定校正。
            if (std::abs(camera->d0()) <= 1e-7 &&
                (camera->d1() || camera->d2() || camera->d3() || camera->d4())) {
                const cv::Mat K = (cv::Mat_<double>(3, 3) <<
                    cam_fx_, 0., cam_cx_, 0., cam_fy_, cam_cy_, 0., 0., 1.);
                const cv::Vec<double, 5> distortion(camera->d0(), camera->d1(), camera->d2(),
                                                    camera->d3(), camera->d4());
                cv::undistort(gray, image->rectified_gray, K, distortion);
            } else {
                camera->undistortImage(gray, image->rectified_gray);
            }
        } else {
            RCLCPP_WARN_ONCE(node->get_logger(), "Non-pinhole image excluded from photometric update");
        }
    }

    const auto view = unified_map_->acquire_read_view();
    if (frame.reset_generation != view.meta.reset_generation ||
        frame.calibration_revision != view.meta.calibration_revision) {
        ++uf_rejected_frames_;
        return std::nullopt;
    }
    auto est = unified_estimator_->estimate_frame(view, frame, image ? &*image : nullptr, live_frame_);
    // 只记录终态选择与候选信息谱，按模块日志等级开启，不改变关联、门限或估计。
    const auto &obs = est.lidar_diag;
    RCLCPP_DEBUG(rclcpp::get_logger("observation_budget"),
                 "call=%zu ok=%d input=%zu gated=%zu points=%zu groups=%zu ambig=%zu "
                 "status=%d cand_min=%.10g selected_min=%.10g floor=%d",
                 uf_calls_total_, int(est.converged), est.candidate_points, obs.gated_in_count,
                 est.selected_lidar_points, obs.selected_indices.size(), est.rejected_ambiguous,
                 int(obs.status), obs.evals_candidate(0), obs.evals_selected(0), int(obs.stopped_by_gain_floor));
    uf_solve_ms_.push_back(
        std::isfinite(est.solve_time_ms) && est.solve_time_ms >= 0.0 ? est.solve_time_ms : 0.0);
    auto &batch = est.commit_batch;
    const bool bootstrap = batch.mode == CommitMode::Bootstrap;
    if (batch.mode == CommitMode::Reject || !est.state_valid || !batch.pose_valid ||
        !batch.extrinsic_valid || !isFullStatesGroupFinite(est.final_state) ||
        (bootstrap ? !view.bootstrap_allowed : !est.converged)) {
        ++uf_rejected_frames_;
        return std::nullopt;
    }

    // 同一终态生成写图姿态和输出姿态。初始化只允许沿用原始先验。
    const auto &state = bootstrap ? frame.prior : est.final_state;
    batch.T_W_I.linear() = state.rot_end;
    batch.T_W_I.translation() = state.pos_end;
    batch.pose_cov = state.cov.topLeftCorner<6, 6>();
    batch.measured_returns = std::move(frame.measured_returns);
    if (!unified_map_->commit_frame_observations(batch)) {
        ++uf_commit_failed_frames_;
        ++uf_rejected_frames_;
        return std::nullopt;
    }
    if (bootstrap) {
        // 冷启动帧只写初始化证据，不发布为已收敛跟踪输出；仅计 bootstrap，不计 tracking。
        ++uf_bootstrap_frames_;
        return std::nullopt;
    }
    ++uf_tracking_frames_;

    _state = state;
    last_lidar_diag_ = est.lidar_diag;
    last_effect_ptpl_ = std::move(est.effect_ptpl_for_viz);
    last_effective_residual_count_ = est.selected_lidar_points;
    unified_zupt_fired_ += est.used_zupt;
    unified_zupt_cv_blocked_ += est.velocity_uncertain;
    if (visual_frame_) {
        // 对外参乘积作四元数归一化正交投影，满足 Sophus::SO3 严苛正交检查。
        const M3D R_C_W =
            Eigen::Quaterniond(R_C_I_ * _state.rot_end.transpose()).normalized().toRotationMatrix();
        visual_frame_->T_f_w_ = Sophus::SE3<double>(R_C_W, t_C_I_ - R_C_W * _state.pos_end);
    }
    const double stamp_s = LidarMeasures.last_lio_update_time;
    if (const auto final = control_monitor_.on_vio(
            stamp_s, _state.pos_end, _state.rot_end.transpose() * _state.vel_end))
        publishControlHealth(stamp_s, *final);
    if (const size_t n_priors = live_frame_.lastScanPriorCount(); n_priors > 0) {
        ++lvft_fused_frames_;
        lvft_fused_priors_ += n_priors;
    }
    publishDynamicCloud(est.dynamic_points_W, stamp_s);
    if (!batch.static_lidar_points.empty()) {
        backendLioSnapshot(batch);
        if (slam_mode_ == LIVO) backendVioSnapshot(est.used_visual);
    }
    return est.used_visual;
}

void LIVMapper::publishDynamicCloud(const std::vector<V3D> &points_W, double stamp_s) {
    if (!pubDynamicCloud || points_W.empty()) return;
    PointCloudXYZI cloud(points_W.size(), 1);
    for (size_t i = 0; i < points_W.size(); ++i) {
        cloud[i].x = static_cast<float>(points_W[i].x());
        cloud[i].y = static_cast<float>(points_W[i].y());
        cloud[i].z = static_cast<float>(points_W[i].z());
        cloud[i].intensity = 1.0f;
    }
    sensor_msgs::msg::PointCloud2 message;
    pcl::toROSMsg(cloud, message);
    message.header.frame_id = odom_frame;
    message.header.stamp = sec2Stamp(stamp_s);
    pubDynamicCloud->publish(message);
}

void LIVMapper::publishConvergedScanOutputs(bool is_livo_pair,
                                            bool visual_applied,
                                            double update_time_s,
                                            double t_start) {
    if (imu_prop_enable) {
        ekf_finish_once = true;
        latest_ekf_state = _state;
        latest_ekf_time = update_time_s;
        state_update_flg = true;
    }

    if (pose_output_en) {
        static bool pos_opend = false;
        std::ofstream evoFile;
        const std::string pose_path = (log_directory / "result" / (std::filesystem::path(seq_name).filename().string() + ".txt")).string();
        if (!pos_opend) {
            evoFile.open(pose_path, std::ios::out);
            pos_opend = true;
        } else {
            evoFile.open(pose_path, std::ios::app);
        }
        if (evoFile.is_open()) {
            const Eigen::Quaterniond q(_state.rot_end);
            evoFile << std::fixed << update_time_s << " " << _state.pos_end[0] << " "
                    << _state.pos_end[1] << " " << _state.pos_end[2] << " " << q.x() << " "
                    << q.y() << " " << q.z() << " " << q.w() << std::endl;
        }
    }

    euler_cur = RotMtoEuler(_state.rot_end);
    geoQuat = tf::createQuaternionMsgFromRollPitchYaw(euler_cur(0), euler_cur(1), euler_cur(2));
    fastlivo_timing::frame_mark(5);
    publish_odometry(pubOdomAftMapped);
    fastlivo_timing::frame_mark(6);

    PointCloudXYZI::Ptr laserCloudFullRes(dense_map_en ? feats_undistort : feats_down_body);
    const int size = static_cast<int>(laserCloudFullRes->points.size());
    PointCloudXYZI::Ptr laserCloudWorld(new PointCloudXYZI(size, 1));
    for (int i = 0; i < size; i++) {
        RGBpointBodyToWorld(&laserCloudFullRes->points[i], &laserCloudWorld->points[i]);
    }
    *pcl_w_wait_pub = *laserCloudWorld;

    // BOUNDARY_TIMING_BEGIN navigation_cloud_open
    {
        fastlivo_timing::Scope timing_navigation_cloud(7);
        // BOUNDARY_TIMING_END navigation_cloud_open
        fastlivo_timing::frame_mark(7);
        sensor_msgs::msg::PointCloud2 navigation_cloud;
        pcl::toROSMsg(*laserCloudWorld, navigation_cloud);
        navigation_cloud.header.frame_id = odom_frame;
        navigation_cloud.header.stamp = sec2Stamp(update_time_s);
        fastlivo_timing::frame_mark(8);
        pubNavigationCloud->publish(navigation_cloud);
        fastlivo_timing::frame_mark(9);
        // BOUNDARY_TIMING_BEGIN navigation_cloud_close
    }
    // BOUNDARY_TIMING_END navigation_cloud_close

    publish_frame_world(pubLaserCloudFullRes);
    if (is_livo_pair) {
        publish_post_vio_odometry(visual_applied);
        publish_img_rgb(pubImage);
    }
    if (pub_effect_point_en)
        publish_effect_world(pubLaserCloudEffect, last_effect_ptpl_);
    publish_path(pubPath);
    publish_mavros(mavros_pose_publisher);

    const double t_end = omp_get_wtime();
    frame_num++;
    aver_time_consu = aver_time_consu * (frame_num - 1) / frame_num + (t_end - t_start) / frame_num;

    euler_cur = RotMtoEuler(_state.rot_end);
    fout_out << std::setw(20) << update_time_s - _first_lidar_time << " "
             << euler_cur.transpose() * 57.3 << " " << _state.pos_end.transpose() << " "
             << _state.vel_end.transpose() << " " << _state.bias_g.transpose() << " "
             << _state.bias_a.transpose() << " " << V3D(_state.inv_expo_time, 0, 0).transpose()
             << " " << feats_undistort->points.size() << std::endl;
}

void LIVMapper::handleVIO() {
    PendingPairExceptionGuard pair_exception_guard{pending_pair, same_pair_vio_handoff};
    if (slam_mode_ == LIVO &&
        pending_pair.phase != PendingLivoPair::VioImuProcessed)
        throw std::logic_error("LIVO pair VIO handler without current IMU handoff");
    // BOUNDARY_TIMING_BEGIN handle_vio_all
    fastlivo_timing::Scope timing_handle_vio_all(15);
    // BOUNDARY_TIMING_END handle_vio_all
    const double t0 = omp_get_wtime();
    euler_cur = RotMtoEuler(_state.rot_end);
    fout_pre << std::setw(20) << LidarMeasures.last_lio_update_time - _first_lidar_time << " "
             << euler_cur.transpose() * 57.3 << " " << _state.pos_end.transpose() << " "
             << _state.vel_end.transpose() << " " << _state.bias_g.transpose() << " "
             << _state.bias_a.transpose() << " " << V3D(_state.inv_expo_time, 0, 0).transpose()
             << std::endl;

    auto frame = std::move(*pending_frame_);
    pending_frame_.reset();
    const auto &measurement = LidarMeasures.measures.back();
    const auto visual_applied = runUnifiedEstimationAndCommit(frame, measurement.img);
    if (!visual_applied.has_value()) {
        pending_pair.retire(PendingLivoPair::VioSkipped);
        fastlivo_sync::stage(*this, "pair_retired", false, false);
        return;
    }

    transformLidar(_state.rot_end, _state.pos_end, feats_down_body, feats_down_world);
    fastlivo_sync::stage(*this, "vio_processed", true, *visual_applied);
    diag_stage(12, *visual_applied, _state);
    publishConvergedScanOutputs(true, *visual_applied, measurement.vio_time, t0);
    pending_pair.retire(PendingLivoPair::VioCompleted);
    fastlivo_sync::stage(*this, "pair_retired", true, *visual_applied);
}

void LIVMapper::handleLIO() {
    PendingPairExceptionGuard pair_exception_guard{pending_pair, same_pair_vio_handoff};
    if (slam_mode_ == LIVO) {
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
        pending_frame_.reset();
        fastlivo_sync::stage(*this, p_imu->imu_need_init ? "lio_skipped_initializing" : "lio_skipped_empty_cloud", false, false);
        diag_stage(13, 0, _state);
        if (slam_mode_ == LIVO) pending_pair.skip(PendingLivoPair::EmptyCloud);
        return;
    }

    double t0 = omp_get_wtime();

    PointCloudXYZI::Ptr registration = feats_undistort;
    if (!frontend_features_shm_path.empty()) {
        if (!lvft_reader_.is_open()) lvft_reader_.open(frontend_features_shm_path);
        const bool current = lvft_reader_.is_open() && lvft_reader_.read_latest(lvft_snap_);
        const int64_t scan_ns = std::llround(LidarMeasures.last_lio_update_time * 1e9);
        live_frame_.prepare(current ? &lvft_snap_ : nullptr, scan_ns);
        if (current) {
            registration = live_control::registration_cloud<PointCloudXYZI>(
                feats_undistort, lvft_snap_, scan_ns,
                _state.rot_end * extR, _state.rot_end * extT + _state.pos_end);
            if (registration->size() < feats_undistort->size()) {
                pre_dyn_box_pts_ += (feats_undistort->size() - registration->size());
            }
        }
    } else {
        live_frame_.prepare(nullptr, 0);
    }
    const auto masked = [&](const PointType &point) {
        PointType odom;
        pointBodyToWorld(point, odom);
        return live_frame_.excluded(V3D(odom.x, odom.y, odom.z));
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
    if (live_frame_.hasBoxes()) {
        const size_t before_mask_n = feats_down_body->points.size();
        removeMasked(*feats_down_body);
        if (feats_down_body->points.size() < before_mask_n) {
            pre_dyn_box_pts_ += (before_mask_n - feats_down_body->points.size());
        }
    }

    feats_down_size = feats_down_body->points.size();
    if (feats_down_size == 0) {
        pending_frame_.reset();
        pcl_w_wait_pub->clear();
        if (slam_mode_ == LIVO) pending_pair.skip(PendingLivoPair::EmptyCloud);
        fastlivo_sync::stage(*this, "lio_pair_skipped", false, false);
        return;
    }

    LidarFrameInput frame;
    frame.prior = state_propagat;
    if (!isFullStatesGroupFinite(frame.prior)) {
        if (slam_mode_ == LIVO) pending_pair.skip(PendingLivoPair::InvalidOutput);
        return;
    }
    const auto meta = unified_map_->current_metadata();
    frame.reset_generation = meta.reset_generation;
    frame.calibration_revision = meta.calibration_revision;
    frame.keyframe_id = next_rev_kf_id_++;
    frame.stamp_ns = std::llround(LidarMeasures.last_lio_update_time * 1e9);
    frame.measured_returns = std::move(p_imu->measured_returns);
    for (size_t i = 0; i < frame.measured_returns.size(); ++i)
        frame.measured_returns[i].scan_stamp_ns = LidarMeasures.current_scan_stamps_ns[i];
    prepareLiveControl(frame);
    frame.points_body.resize(feats_down_body->size());
    for (size_t i = 0; i < frame.points_body.size(); ++i) {
        auto &pv = frame.points_body[i];
        const auto &p = feats_down_body->points[i];
        pv.point_b = V3D(p.x, p.y, p.z);
        V3D beam = pv.point_b;
        calcBodyCov(beam, voxel_config_.dept_err_, voxel_config_.beam_err_, pv.body_var);
        pv.point_i = extR * pv.point_b + extT;
        pv.cov_I = extR * pv.body_var * extR.transpose();
    }

    if (slam_mode_ == LIVO) {
        // 激光阶段只交接，不写图、不发布、不再传播。
        pending_frame_.emplace(std::move(frame));
        pending_pair.phase = PendingLivoPair::LioReady;
        fastlivo_sync::stage(*this, "lio_completed", true, false);
        return;
    }

    const auto result = runUnifiedEstimationAndCommit(frame, {});
    fastlivo_sync::stage(*this, "lio_completed", result.has_value(), false);
    if (!result.has_value()) return;
    transformLidar(_state.rot_end, _state.pos_end, feats_down_body, feats_down_world);
    diag_stage(13, 1, _state);
    publishConvergedScanOutputs(false, false, LidarMeasures.last_lio_update_time, t0);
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

LIVMapper::~LIVMapper() {
    pending_frame_.reset();
    if (this->node && (lvft_fused_frames_ > 0 || !frontend_features_shm_path.empty())) {
        RCLCPP_INFO(this->node->get_logger(),
                    "[LVFT_FUSION] summary fused_frames=%zu total_priors=%zu",
                    lvft_fused_frames_, lvft_fused_priors_);
    }
    if (this->node && unified_map_) {
        const auto rev_sum = unified_map_->lifecycle_summary();
        RCLCPP_INFO(
            this->node->get_logger(),
            "[UNIFIED_FRONTEND] summary pre_dyn_box=%zu zupt_fired=%zu zupt_cv_blocked=%zu "
            "rev_kfs=%zu rev_verified=%zu rev_active=%zu rev_disputed=%zu rev_archived=%zu",
            pre_dyn_box_pts_, unified_zupt_fired_, unified_zupt_cv_blocked_,
            rev_sum.keyframes, rev_sum.verified, rev_sum.active, rev_sum.disputed,
            rev_sum.archived);
    }
    // 统一前端帧账本与求解耗时遥测：calls 为入口总次数，rejected 与 bootstrap/tracking
    // 互斥，commit_fail 是 rejected 中写图失败的子集；p95 取排序后最近秩，无样本输出 0。
    {
        std::vector<double> samples = uf_solve_ms_;
        double solve_mean_ms = 0.0, solve_p95_ms = 0.0, solve_max_ms = 0.0;
        if (!samples.empty()) {
            std::sort(samples.begin(), samples.end());
            double sum = 0.0;
            for (double v : samples) sum += v;
            solve_mean_ms = sum / static_cast<double>(samples.size());
            const size_t rank =
                static_cast<size_t>(std::ceil(0.95 * static_cast<double>(samples.size())));
            solve_p95_ms = samples[std::min(samples.size(), std::max<size_t>(1, rank)) - 1];
            solve_max_ms = samples.back();
        }
        const double rss_hwm_mb = read_peak_rss_mb();
        if (this->node) {
            RCLCPP_INFO(this->node->get_logger(),
                        "[UNIFIED_FRONTEND] perf calls=%zu bootstrap=%zu tracking=%zu rejected=%zu "
                        "commit_fail=%zu solve_mean_ms=%.3f solve_p95_ms=%.3f solve_max_ms=%.3f "
                        "rss_hwm_mb=%.1f",
                        uf_calls_total_, uf_bootstrap_frames_, uf_tracking_frames_,
                        uf_rejected_frames_, uf_commit_failed_frames_, solve_mean_ms,
                        solve_p95_ms, solve_max_ms, rss_hwm_mb);
        }
    }
    try {
        stop_ingress(false);
    } catch (...) {
    }
}
