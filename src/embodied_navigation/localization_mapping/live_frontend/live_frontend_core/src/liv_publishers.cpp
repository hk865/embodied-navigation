/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#include "liv_mapper_internal.hpp"

void LIVMapper::transformLidar(const Eigen::Matrix3d rot, const Eigen::Vector3d t,
                               const PointCloudXYZI::Ptr &input_cloud,
                               PointCloudXYZI::Ptr &trans_cloud) {
    PointCloudXYZI().swap(*trans_cloud);
    trans_cloud->reserve(input_cloud->size());
    for (size_t i = 0; i < input_cloud->size(); i++) {
        pcl::PointXYZINormal p_c = input_cloud->points[i];
        Eigen::Vector3d p(p_c.x, p_c.y, p_c.z);
        p = (rot * (extR * p + extT) + t);
        PointType pi;
        pi.x = p(0);
        pi.y = p(1);
        pi.z = p(2);
        pi.intensity = p_c.intensity;
        trans_cloud->points.push_back(pi);
    }
}

void LIVMapper::pointBodyToWorld(const PointType &pi, PointType &po) {
    V3D p_body(pi.x, pi.y, pi.z);
    V3D p_global(_state.rot_end * (extR * p_body + extT) + _state.pos_end);
    po.x = p_global(0);
    po.y = p_global(1);
    po.z = p_global(2);
    po.intensity = pi.intensity;
}

void LIVMapper::RGBpointBodyToWorld(PointType const *const pi, PointType *const po) {
    V3D p_body(pi->x, pi->y, pi->z);
    V3D p_global(_state.rot_end * (extR * p_body + extT) + _state.pos_end);
    po->x = p_global(0);
    po->y = p_global(1);
    po->z = p_global(2);
    po->intensity = pi->intensity;
    po->curvature = pi->curvature;
    po->normal_x = pi->normal_x;
    po->normal_y = pi->normal_y;
    po->normal_z = pi->normal_z;
}

void LIVMapper::RGBpointBodyLidarToIMU(PointType const *const pi, PointType *const po) {
    V3D p_body_lidar(pi->x, pi->y, pi->z);
    V3D p_body_imu(extR * p_body_lidar + extT);

    po->x = p_body_imu(0);
    po->y = p_body_imu(1);
    po->z = p_body_imu(2);
    po->intensity = pi->intensity;
    po->curvature = pi->curvature;
    po->normal_x = pi->normal_x;
    po->normal_y = pi->normal_y;
    po->normal_z = pi->normal_z;
}

void LIVMapper::standard_pcl_cbk(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &msg) {
    // BOUNDARY_TIMING_BEGIN standard_lidar_callback
    fastlivo_timing::Scope timing_standard_lidar_callback(9);
    // BOUNDARY_TIMING_END standard_lidar_callback
    if (fastlivo_diag::Logger::instance().enabled()) {
        std::vector<double> values{committing_ingress ? committing_ingress->receipt
                                                      : diag_receipt(),
                                   double(lidar_en),
                                   lidar_time_offset,
                                   double(msg->width),
                                   double(msg->height),
                                   double(msg->point_step),
                                   double(msg->row_step)};
        fastlivo_diag::Logger::instance().raw(2, diag_stamp(msg->header.stamp), std::move(values));
    }
    if (complete_scan_watermark && (!committing_ingress || !committing_ingress->complete_scan)) {
        scan_watermark.failed = true;
        throw std::runtime_error("complete scan mode rejects uncertified raw cloud ingress");
    }
    if (!lidar_en)
        return;
    std::unique_lock<std::mutex> sensor_buffer_lock(mtx_buffer);

    double cur_head_time = stamp2Sec(msg->header.stamp) + lidar_time_offset;
    // cout<<"got feature"<<endl;
    if (cur_head_time < last_timestamp_lidar) {
        RCLCPP_ERROR(this->node->get_logger(), "lidar loop back, clear buffer");
        throw std::runtime_error("R60 source timestamp rollback requires a new owned run");
    }
    // ROS_INFO("get point cloud at time: %.6f", stamp2Sec(msg->header.stamp));
    PointCloudXYZI::Ptr ptr =
        committing_ingress ? committing_ingress->cloud : PointCloudXYZI::Ptr(new PointCloudXYZI());
    // BOUNDARY_TIMING_BEGIN standard_preprocess_open
    {
        fastlivo_timing::Scope timing_standard_preprocess(12);
        // BOUNDARY_TIMING_END standard_preprocess_open
        if (committing_ingress && committing_ingress->decode_error)
            std::rethrow_exception(committing_ingress->decode_error);
        if (!committing_ingress)
            p_pre->process(msg, ptr);
        // BOUNDARY_TIMING_BEGIN standard_preprocess_close
    }
    // BOUNDARY_TIMING_END standard_preprocess_close
    if (fastlivo_diag::Logger::instance().detail_at(cur_head_time)) {
        std::vector<double> values{double(ptr->size()), 5, cur_head_time};
        values.reserve(3 + ptr->size() * 5);
        for (const auto &point : ptr->points)
            values.insert(values.end(),
                          {point.x, point.y, point.z, point.intensity, point.curvature});
        fastlivo_diag::Logger::instance().raw(4, diag_stamp(msg->header.stamp), std::move(values));
    }
    if (lid_raw_data_buffer.size() >= 8 || ptr->size() > 65536)
        throw std::runtime_error("LiDAR buffered source capacity");
    if (complete_scan_watermark && committing_ingress && committing_ingress->complete_scan)
        scan_watermark.commit(*committing_ingress->complete_scan, msg.get());
    else if (complete_scan_watermark)
        throw std::runtime_error("complete scan metadata missing after certified stream started");
    lid_raw_data_buffer.push_back(PairedCloud{ptr});
    lid_header_time_buffer.push_back(cur_head_time);
    last_timestamp_lidar = cur_head_time;

    sensor_buffer_lock.unlock();
    sig_buffer.notify_all();
}

void LIVMapper::livox_pcl_cbk(const livox_ros_driver2::msg::CustomMsg::ConstSharedPtr &msg_in) {
    // BOUNDARY_TIMING_BEGIN livox_lidar_callback
    fastlivo_timing::Scope timing_livox_lidar_callback(9);
    // BOUNDARY_TIMING_END livox_lidar_callback
    if (!lidar_en)
        return;
    mtx_buffer.lock();
    livox_ros_driver2::msg::CustomMsg::SharedPtr msg(
        new livox_ros_driver2::msg::CustomMsg(*msg_in));
    // if ((abs(stamp2Sec(msg->header.stamp) - last_timestamp_lidar) > 0.2 && last_timestamp_lidar > 0) || sync_jump_flag)
    // {
    //   ROS_WARN("lidar jumps %.3f\n", stamp2Sec(msg->header.stamp) - last_timestamp_lidar);
    //   sync_jump_flag = true;
    //   msg->header.stamp = rclcpp::Time().fromSec(last_timestamp_lidar + 0.1);
    // }
    if (abs(last_timestamp_imu - stamp2Sec(msg->header.stamp)) > 1.0 && !imu_buffer.empty()) {
        double timediff_imu_wrt_lidar = last_timestamp_imu - stamp2Sec(msg->header.stamp);
        RCLCPP_INFO(this->node->get_logger(),
                    "\033[95mSelf sync IMU and LiDAR, HARD time lag is %.10lf \n\033[0m",
                    timediff_imu_wrt_lidar - 0.100);
        // imu_time_offset = timediff_imu_wrt_lidar;
    }

    double cur_head_time = stamp2Sec(msg->header.stamp);
    // RCLCPP_INFO(this->node->get_logger(), "Get LiDAR, its header time: %.6f", cur_head_time);
    if (cur_head_time < last_timestamp_lidar) {
        RCLCPP_ERROR(this->node->get_logger(), "lidar loop back, clear buffer");
        lid_raw_data_buffer.clear();
    }
    // RCLCPP_INFO(this->node->get_logger(), "get point cloud at time: %.6f", stamp2Sec(msg->header.stamp));
    PointCloudXYZI::Ptr ptr(new PointCloudXYZI());
    // BOUNDARY_TIMING_BEGIN livox_preprocess_open
    {
        fastlivo_timing::Scope timing_livox_preprocess(12);
        // BOUNDARY_TIMING_END livox_preprocess_open
        p_pre->process(msg, ptr);
        // BOUNDARY_TIMING_BEGIN livox_preprocess_close
    }
    // BOUNDARY_TIMING_END livox_preprocess_close

    if (!ptr || ptr->empty()) {
        RCLCPP_ERROR(this->node->get_logger(), "Received an empty point cloud");
        mtx_buffer.unlock();
        return;
    }

    lid_raw_data_buffer.push_back(PairedCloud{ptr});
    lid_header_time_buffer.push_back(cur_head_time);
    last_timestamp_lidar = cur_head_time;

    mtx_buffer.unlock();
    sig_buffer.notify_all();
}

void LIVMapper::imu_cbk(const sensor_msgs::msg::Imu::ConstSharedPtr &msg_in) {
    // BOUNDARY_TIMING_BEGIN imu_callback
    fastlivo_timing::Scope timing_imu_callback(10);
    // BOUNDARY_TIMING_END imu_callback
    if (fastlivo_diag::Logger::instance().enabled()) {
        std::vector<double> values{committing_ingress ? committing_ingress->receipt
                                                      : diag_receipt(),
                                   double(imu_en),
                                   last_timestamp_lidar,
                                   imu_time_offset,
                                   double(ros_driver_fix_en),
                                   msg_in->angular_velocity.x,
                                   msg_in->angular_velocity.y,
                                   msg_in->angular_velocity.z,
                                   msg_in->linear_acceleration.x,
                                   msg_in->linear_acceleration.y,
                                   msg_in->linear_acceleration.z,
                                   msg_in->orientation.x,
                                   msg_in->orientation.y,
                                   msg_in->orientation.z,
                                   msg_in->orientation.w};
        values.insert(values.end(), msg_in->orientation_covariance.begin(),
                      msg_in->orientation_covariance.end());
        values.insert(values.end(), msg_in->angular_velocity_covariance.begin(),
                      msg_in->angular_velocity_covariance.end());
        values.insert(values.end(), msg_in->linear_acceleration_covariance.begin(),
                      msg_in->linear_acceleration_covariance.end());
        fastlivo_diag::Logger::instance().raw(1, diag_stamp(msg_in->header.stamp),
                                              std::move(values));
    }
    if (!imu_en)
        return;

    if (last_timestamp_lidar < 0.0)
        return;
    // RCLCPP_INFO(this->node->get_logger(), "get imu at time: %.6f", stamp2Sec(msg_in->header.stamp));
    sensor_msgs::msg::Imu::SharedPtr msg(new sensor_msgs::msg::Imu(*msg_in));
    msg->header.stamp = sec2Stamp(stamp2Sec(msg->header.stamp) - imu_time_offset);
    double timestamp = stamp2Sec(msg->header.stamp);

    if (fabs(last_timestamp_lidar - timestamp) > 0.5 && (!ros_driver_fix_en)) {
        RCLCPP_WARN(this->node->get_logger(), "IMU and LiDAR not synced! delta time: %lf .\n",
                    last_timestamp_lidar - timestamp);
    }

    if (ros_driver_fix_en)
        timestamp += std::round(last_timestamp_lidar - timestamp);
    msg->header.stamp = sec2Stamp(timestamp);

    std::unique_lock<std::mutex> sensor_buffer_lock(mtx_buffer);

    if (last_timestamp_imu > 0.0 && timestamp < last_timestamp_imu) {
        sensor_buffer_lock.unlock();
        sig_buffer.notify_all();
        RCLCPP_ERROR(this->node->get_logger(), "imu loop back, offset: %lf \n",
                     last_timestamp_imu - timestamp);
        return;
    }

    // Receiver/decoder threads never access these owner-only deques. Check
    // before either queue or timestamp changes; preserve rejected-old semantics.
    checkBufferCapacity("imu_buffer", imu_buffer.size(), max_buffered_imu);
    if (imu_prop_enable && !p_imu->imu_need_init)
        checkBufferCapacity("prop_imu_buffer", prop_imu_buffer.size(), max_buffered_prop_imu);

    if (last_timestamp_imu > 0.0 && timestamp > last_timestamp_imu + 0.2) {
        // A late subscription or a temporary sensor dropout legitimately creates
        // a forward gap. Rejecting this sample freezes last_timestamp_imu, which
        // makes every later IMU sample look like another gap and deadlocks SLAM.
        RCLCPP_WARN(this->node->get_logger(),
                    "IMU forward time gap of %.4f s; accepting the new stream head",
                    timestamp - last_timestamp_imu);
    }

    last_timestamp_imu = timestamp;

    imu_buffer.push_back(msg);
    // cout<<"got imu: "<<timestamp<<" imu size "<<imu_buffer.size()<<endl;
    sensor_buffer_lock.unlock();
    if (imu_prop_enable) {
        mtx_buffer_imu_prop.lock();
        if (imu_prop_enable && !p_imu->imu_need_init) {
            prop_imu_buffer.push_back(*msg);
        }
        newest_imu = *msg;
        new_imu = true;
        mtx_buffer_imu_prop.unlock();
    }
    sig_buffer.notify_all();
}

cv::Mat LIVMapper::getImageFromMsg(const sensor_msgs::msg::Image::ConstSharedPtr &img_msg) {
    if (img_msg->data.empty())
        return cv::Mat();
    // 手动构造 cv::Mat 绕过 cv_bridge SIGSEGV
    if (img_msg->encoding == "rgb8" || img_msg->encoding == "bgr8") {
        if (!live_visual::complete_rgb(img_msg->width, img_msg->height, img_msg->step, img_msg->data.size()))
            throw std::invalid_argument("truncated RGB image");
        cv::Mat img(img_msg->height, img_msg->width, CV_8UC3, (void *)img_msg->data.data(),
                    img_msg->step);
        if (img_msg->encoding == "rgb8") {
            cv::Mat bgr;
            cv::cvtColor(img, bgr, cv::COLOR_RGB2BGR);
            return image_copy_opt ? bgr : bgr.clone();
        }
        return img.clone();
    }
    cv_bridge::CvImagePtr cv_ptr = cv_bridge::toCvCopy(img_msg, sensor_msgs::image_encodings::BGR8);
    return cv_ptr->image;
}

// static int i = 0;
void LIVMapper::img_cbk(const sensor_msgs::msg::Image::ConstSharedPtr &msg_in) {
    // BOUNDARY_TIMING_BEGIN image_callback
    fastlivo_timing::Scope timing_image_callback(11);
    // BOUNDARY_TIMING_END image_callback
    if (fastlivo_diag::Logger::instance().enabled()) {
        std::vector<double> values{committing_ingress ? committing_ingress->receipt
                                                      : diag_receipt(),
                                   double(img_en),
                                   img_time_offset,
                                   double(msg_in->width),
                                   double(msg_in->height),
                                   double(msg_in->step),
                                   double(hilti_en)};
        fastlivo_diag::Logger::instance().raw(3, diag_stamp(msg_in->header.stamp),
                                              std::move(values));
    }
    if (!img_en)
        return;
    sensor_msgs::msg::Image::ConstSharedPtr msg =
        image_copy_opt
            ? msg_in
            : sensor_msgs::msg::Image::ConstSharedPtr(new sensor_msgs::msg::Image(*msg_in));
    // if ((abs(stamp2Sec(msg->header.stamp) - last_timestamp_img) > 0.2 && last_timestamp_img > 0) || sync_jump_flag)
    // {
    //   RCLCPP_WARN(this->node->get_logger(), "img jumps %.3f\n", stamp2Sec(msg->header.stamp) - last_timestamp_img);
    //   sync_jump_flag = true;
    //   msg->header.stamp = rclcpp::Time().fromSec(last_timestamp_img + 0.1);
    // }

    // Hiliti2022 40Hz
    if (hilti_en) {
        static int frame_counter = 0;
        if (++frame_counter % 4 != 0)
            return;
    }
    // double msg_header_time =  stamp2Sec(msg->header.stamp);
    double msg_header_time = stamp2Sec(msg->header.stamp) + img_time_offset;
    if (abs(msg_header_time - last_timestamp_img) < 0.001)
        return;
    // RCLCPP_INFO(this->node->get_logger(), "Get image, its header time: %.6f", msg_header_time);
    // Allow buffering images even before LiDAR arrives (needed for Gazebo simulation
    // where camera may start before LiDAR). sync_packages will handle the alignment.
    // if (last_timestamp_lidar < 0) return;

    if (msg_header_time < last_timestamp_img) {
        RCLCPP_ERROR(this->node->get_logger(), "image loop back. \n");
        return;
    }

    std::unique_lock<std::mutex> sensor_buffer_lock(mtx_buffer);

    double img_time_correct = msg_header_time; // last_timestamp_lidar + 0.105;

    if (img_time_correct - last_timestamp_img < 0.02) {
        RCLCPP_WARN(this->node->get_logger(), "Image need Jumps: %.6f", img_time_correct);
        sensor_buffer_lock.unlock();
        sig_buffer.notify_all();
        return;
    }

    checkBufferCapacity("img_buffer", img_buffer.size(), max_buffered_images);
    if (committing_ingress && committing_ingress->decode_error)
        std::rethrow_exception(committing_ingress->decode_error);
    cv::Mat img_cur = committing_ingress ? committing_ingress->image : getImageFromMsg(msg);
    img_buffer.push_back(img_cur);
    img_time_buffer.push_back(img_time_correct);
    img_source_stamp_buffer.push_back(diag_stamp(msg_in->header.stamp));

    // ROS_INFO("Correct Image time: %.6f", img_time_correct);

    last_timestamp_img = img_time_correct;
    // cv::imshow("img", img);
    // cv::waitKey(1);
    // cout<<"last_timestamp_img:::"<<last_timestamp_img<<endl;
    sensor_buffer_lock.unlock();
    sig_buffer.notify_all();
}

// ===== GPS / Ground Truth Fusion =====
void LIVMapper::gps_cbk(const nav_msgs::msg::Odometry::ConstSharedPtr &msg) {
    bool first_time = !gps_received;
    gps_position << msg->pose.pose.position.x, msg->pose.pose.position.y, msg->pose.pose.position.z;
    // Extract Euler angles from quaternion
    tf2::Quaternion q(msg->pose.pose.orientation.x, msg->pose.pose.orientation.y,
                      msg->pose.pose.orientation.z, msg->pose.pose.orientation.w);
    tf2::Matrix3x3 m(q);
    m.getRPY(gps_orientation(0), gps_orientation(1), gps_orientation(2));
    gps_received = true;
    if (first_time) {
        RCLCPP_INFO(this->node->get_logger(), "[ GPS ] First GPS received: pos=(%.2f, %.2f, %.2f)",
                    gps_position.x(), gps_position.y(), gps_position.z());
    }
}

void LIVMapper::gpsUpdate() {
    if (!ekf_finish_once)
        return;

    // ---- Position observation ----
    V3D pos_residual = gps_position - _state.pos_end;

    // Build H matrix: 3 rows x 19 cols, only position columns (3-5) = identity
    Eigen::Matrix<double, 3, 19> H_pos = Eigen::Matrix<double, 3, 19>::Zero();
    H_pos.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity();

    // Measurement covariance R (3x3)
    Eigen::Matrix3d R_pos = Eigen::Matrix3d::Identity() * gps_cov;
    Eigen::Matrix3d R_pos_inv = R_pos.inverse();

    // ---- ESIKF update for position (direct measurement, zero prior) ----
    // Note: GPS update happens AFTER LIO already corrected _state.
    // Using state_propagat - _state as prior would fight the LIO result.
    // Instead, use zero prior → pure measurement correction.
    Eigen::Matrix<double, 19, 19> H_T_H = H_pos.transpose() * R_pos_inv * H_pos;
    Eigen::Matrix<double, 19, 19> I_STATE = Eigen::Matrix<double, 19, 19>::Identity();
    Eigen::Matrix<double, 19, 19> K_1 = (H_T_H + _state.cov.inverse()).inverse();
    Eigen::Matrix<double, 19, 19> G = K_1 * H_T_H;
    Eigen::Matrix<double, 19, 1> HTz = H_pos.transpose() * R_pos_inv * pos_residual;

    // Zero prior: solution = K_1 * HTz (no prior correction term)
    Eigen::Matrix<double, 19, 1> solution = K_1 * HTz;

    V3D pos_correction = solution.block<3, 1>(3, 0);
    RCLCPP_INFO_ONCE(
        this->node->get_logger(),
        "[ GPS ] Correction applied: pos_delta=(%.3f, %.3f, %.3f), residual=(%.3f, %.3f, %.3f)",
        pos_correction.x(), pos_correction.y(), pos_correction.z(), pos_residual.x(),
        pos_residual.y(), pos_residual.z());

    _state += solution;
    _state.cov = (I_STATE - G) * _state.cov;

    // ---- Orientation observation (optional) ----
    if (gps_fuse_orientation) {
        // Use current state orientation and GPS orientation
        V3D euler_state = _state.rot_end.eulerAngles(2, 1, 0);
        V3D ori_residual = gps_orientation - euler_state;

        // Wrap yaw to [-pi, pi]
        ori_residual(2) = fmod(ori_residual(2) + M_PI, 2 * M_PI) - M_PI;

        // H_ori: only rotation columns (0-2) = identity
        Eigen::Matrix<double, 3, 19> H_ori = Eigen::Matrix<double, 3, 19>::Zero();
        H_ori.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();

        Eigen::Matrix3d R_ori =
            Eigen::Matrix3d::Identity() * (gps_cov * 10.0); // orientation less trusted
        Eigen::Matrix3d R_ori_inv = R_ori.inverse();

        Eigen::Matrix<double, 19, 19> H_T_H_ori = H_ori.transpose() * R_ori_inv * H_ori;
        Eigen::Matrix<double, 19, 19> K_1_ori = (H_T_H_ori + _state.cov.inverse()).inverse();
        Eigen::Matrix<double, 19, 19> G_ori = K_1_ori * H_T_H_ori;
        Eigen::Matrix<double, 19, 1> HTz_ori = H_ori.transpose() * R_ori_inv * ori_residual;

        // Zero prior: same reason as position update
        Eigen::Matrix<double, 19, 1> solution_ori = K_1_ori * HTz_ori;

        _state += solution_ori;
        _state.cov = (I_STATE - G_ori) * _state.cov;
    }
}

void LIVMapper::publish_img_rgb(
    const rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr &pubImage,
    VIOManagerPtr vio_manager) {
    // BOUNDARY_TIMING_BEGIN pub_publish_img_rgb
    fastlivo_timing::Scope timing_pub_publish_img_rgb(7);
    // BOUNDARY_TIMING_END pub_publish_img_rgb
    cv::Mat img_rgb = vio_manager->img_cp;
    if (img_rgb.empty()) {
        RCLCPP_WARN(this->node->get_logger(), "[ RGB ] img_cp is empty, skipping publish");
        return;
    }
    cv_bridge::CvImage out_msg;
    out_msg.header.stamp = this->node->get_clock()->now();
    // out_msg.header.frame_id = odom_frame;
    out_msg.encoding = sensor_msgs::image_encodings::BGR8;
    out_msg.image = img_rgb;
    sensor_msgs::msg::Image ros_img;
    out_msg.toImageMsg(ros_img);
    pubImage->publish(ros_img);
}

// Provide output format for LiDAR-visual BA
void LIVMapper::publish_frame_world(
    const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubLaserCloudFullRes,
    VIOManagerPtr vio_manager) {
    // BOUNDARY_TIMING_BEGIN pub_publish_frame_world
    fastlivo_timing::Scope timing_pub_publish_frame_world(7);
    // BOUNDARY_TIMING_END pub_publish_frame_world
    if (pcl_w_wait_pub->empty())
        return;
    const double update_time = (LidarMeasures.lio_vio_flg == VIO)
                                   ? LidarMeasures.measures.back().vio_time
                                   : LidarMeasures.measures.back().lio_time;
    PointCloudXYZRGB::Ptr laserCloudWorldRGB(new PointCloudXYZRGB());
    static int pending_scan_num = 0;
    bool projection_attempted = false;

    if (LidarMeasures.lio_vio_flg == VIO) {
        *pcl_wait_pub += *pcl_w_wait_pub;
        ++pending_scan_num;
        const int scans_per_publish = std::max(1, pub_scan_num);
        const bool camera_ready = vio_manager->new_frame_ && !vio_manager->img_rgb.empty();
        if (pending_scan_num >= scans_per_publish && camera_ready) {
            pending_scan_num = 0;
            projection_attempted = true;
            size_t size = pcl_wait_pub->points.size();
            laserCloudWorldRGB->reserve(size);
            // double inv_expo = _state.inv_expo_time;
            cv::Mat img_rgb = vio_manager->img_rgb;
            for (size_t i = 0; i < size; i++) {
                PointTypeRGB pointRGB;
                pointRGB.x = pcl_wait_pub->points[i].x;
                pointRGB.y = pcl_wait_pub->points[i].y;
                pointRGB.z = pcl_wait_pub->points[i].z;

                V3D p_w(pcl_wait_pub->points[i].x, pcl_wait_pub->points[i].y,
                        pcl_wait_pub->points[i].z);
                V3D pf(vio_manager->new_frame_->w2f(p_w));
                if (!pf.allFinite() || pf[2] <= 0)
                    continue;
                V2D pc(vio_manager->new_frame_->w2c(p_w));

                if (live_visual::inside_image(pc.x(), pc.y(), img_rgb.cols, img_rgb.rows) &&
                    vio_manager->new_frame_->cam_->isInFrame(pc.cast<int>(), 3)) {
                    V3F pixel = vio_manager->getInterpolatedPixel(img_rgb, pc);
                    if (!pixel.allFinite())
                        continue;
                    pointRGB.r = pixel[2];
                    pointRGB.g = pixel[1];
                    pointRGB.b = pixel[0];
                    // pointRGB.r = pixel[2] * inv_expo; pointRGB.g = pixel[1] * inv_expo; pointRGB.b = pixel[0] * inv_expo;
                    // if (pointRGB.r > 255) pointRGB.r = 255; else if (pointRGB.r < 0) pointRGB.r = 0;
                    // if (pointRGB.g > 255) pointRGB.g = 255; else if (pointRGB.g < 0) pointRGB.g = 0;
                    // if (pointRGB.b > 255) pointRGB.b = 255; else if (pointRGB.b < 0) pointRGB.b = 0;
                    if (pf.norm() > blind_rgb_points)
                        laserCloudWorldRGB->push_back(pointRGB);
                }
            }
        }
    }

    /*** Publish Frame ***/
    sensor_msgs::msg::PointCloud2 laserCloudmsg;
    bool should_publish = false;
    if (slam_mode_ == LIVO && LidarMeasures.lio_vio_flg == VIO) {
        // /cloud_registered keeps the upstream FAST-LIVO2 contract: a coloured
        // cloud in LIVO mode. Do not publish a header-only cloud when projection
        // produced no camera-visible points.
        if (!laserCloudWorldRGB->empty()) {
            pcl::toROSMsg(*laserCloudWorldRGB, laserCloudmsg);
            should_publish = true;
        }
    }
    if (slam_mode_ == ONLY_LIO || slam_mode_ == ONLY_LO) {
        pcl::toROSMsg(*pcl_w_wait_pub, laserCloudmsg);
        should_publish = true;
    }
    if (should_publish) {
        laserCloudmsg.header.stamp = sec2Stamp(update_time);
        laserCloudmsg.header.frame_id = odom_frame;
        pubLaserCloudFullRes->publish(laserCloudmsg);
    }

    /**************** save map ****************/
    /* 1. make sure you have enough memories
  /* 2. noted that pcd save will influence the real-time performences **/
    std::stringstream ss_time;
    ss_time << std::fixed << std::setprecision(6) << update_time;

    if (pcd_save_en) {
        static int scan_wait_num = 0;

        switch (pcd_save_type) {
        case 0: /** world frame **/
            if (slam_mode_ == LIVO) {
                *pcl_wait_save += *laserCloudWorldRGB;
            } else {
                *pcl_wait_save_intensity += *pcl_w_wait_pub;
            }
            if (LidarMeasures.lio_vio_flg == LIO || LidarMeasures.lio_vio_flg == LO)
                scan_wait_num++;
            break;

        case 1: /** body frame **/
            if (LidarMeasures.lio_vio_flg == LIO || LidarMeasures.lio_vio_flg == LO) {
                int size = feats_undistort->points.size();
                PointCloudXYZI::Ptr laserCloudBody(new PointCloudXYZI(size, 1));
                for (int i = 0; i < size; i++) {
                    RGBpointBodyLidarToIMU(&feats_undistort->points[i], &laserCloudBody->points[i]);
                }
                *pcl_wait_save_intensity += *laserCloudBody;
                scan_wait_num++;
                cout << "save body frame points: " << pcl_wait_save_intensity->points.size()
                     << endl;
            }
            pcd_save_interval = 1;

            break;

        default:
            pcd_save_interval = 1;
            scan_wait_num++;
            break;
        }
        if ((pcl_wait_save->size() > 0 || pcl_wait_save_intensity->size() > 0) &&
            pcd_save_interval > 0 && scan_wait_num >= pcd_save_interval) {
            string all_points_dir(string(string(ROOT_DIR) + "Log/pcd/") + ss_time.str() +
                                  string(".pcd"));

            pcl::PCDWriter pcd_writer;

            try {
                if (pcl_wait_save->points.size() > 0) {
                    pcd_writer.writeBinary(all_points_dir, *pcl_wait_save);
                    PointCloudXYZRGB().swap(*pcl_wait_save);
                }
                if (pcl_wait_save_intensity->points.size() > 0) {
                    pcd_writer.writeBinary(all_points_dir, *pcl_wait_save_intensity);
                    PointCloudXYZI().swap(*pcl_wait_save_intensity);
                }
                RCLCPP_INFO(this->node->get_logger(), "Saved PCD chunk: %s",
                            all_points_dir.c_str());
            } catch (const pcl::IOException &error) {
                RCLCPP_ERROR(
                    this->node->get_logger(),
                    "PCD chunk write failed for '%s': %s. Disabling PCD saving to keep SLAM alive.",
                    all_points_dir.c_str(), error.what());
                pcd_save_en = false;
            }
            scan_wait_num = 0;
        }

        if (LidarMeasures.lio_vio_flg == LIO || LidarMeasures.lio_vio_flg == LO) {
            Eigen::Quaterniond q(_state.rot_end);
            fout_lidar_pos << std::fixed << std::setprecision(6);
            fout_lidar_pos << LidarMeasures.measures.back().lio_time << " " << _state.pos_end[0]
                           << " " << _state.pos_end[1] << " " << _state.pos_end[2] << " " << q.x()
                           << " " << q.y() << " " << q.z() << " " << q.w() << " " << endl;
        }
    }
    if (img_save_en && LidarMeasures.lio_vio_flg == VIO) {
        static int img_wait_num = 0;
        img_wait_num++;

        if (img_save_interval > 0 && img_wait_num >= img_save_interval) {
            imwrite(string(string(ROOT_DIR) + "Log/image/") + ss_time.str() + string(".png"),
                    vio_manager->img_rgb);

            Eigen::Quaterniond q(_state.rot_end);
            fout_visual_pos << std::fixed << std::setprecision(6);
            fout_visual_pos << LidarMeasures.measures.back().vio_time << " " << _state.pos_end[0]
                            << " " << _state.pos_end[1] << " " << _state.pos_end[2] << " " << q.x()
                            << " " << q.y() << " " << q.z() << " " << q.w() << std::endl;
            img_wait_num = 0;
        }
    }

    // A projection batch has been consumed even if it produced zero RGB points.
    // Keeping it for a later camera frame mixes stale scans and grows memory.
    if (projection_attempted)
        PointCloudXYZI().swap(*pcl_wait_pub);
    if (LidarMeasures.lio_vio_flg == VIO)
        PointCloudXYZI().swap(*pcl_w_wait_pub);
}

void LIVMapper::publish_visual_sub_map(
    const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubSubVisualMap) {
    PointCloudXYZI::Ptr laserCloudFullRes(visual_sub_map);
    int size = laserCloudFullRes->points.size();
    if (size == 0)
        return;
    PointCloudXYZI::Ptr sub_pcl_visual_map_pub(new PointCloudXYZI());
    *sub_pcl_visual_map_pub = *laserCloudFullRes;
    if (1) {
        sensor_msgs::msg::PointCloud2 laserCloudmsg;
        pcl::toROSMsg(*sub_pcl_visual_map_pub, laserCloudmsg);
        laserCloudmsg.header.stamp = this->node->get_clock()->now();
        laserCloudmsg.header.frame_id = odom_frame;
        pubSubVisualMap->publish(laserCloudmsg);
    }
}

void LIVMapper::publish_effect_world(
    const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubLaserCloudEffect,
    const std::vector<PointToPlane> &ptpl_list) {
    // BOUNDARY_TIMING_BEGIN pub_publish_effect_world
    fastlivo_timing::Scope timing_pub_publish_effect_world(7);
    // BOUNDARY_TIMING_END pub_publish_effect_world
    int effect_feat_num = ptpl_list.size();
    PointCloudXYZI::Ptr laserCloudWorld(new PointCloudXYZI(effect_feat_num, 1));
    for (int i = 0; i < effect_feat_num; i++) {
        laserCloudWorld->points[i].x = ptpl_list[i].point_w_[0];
        laserCloudWorld->points[i].y = ptpl_list[i].point_w_[1];
        laserCloudWorld->points[i].z = ptpl_list[i].point_w_[2];
    }
    sensor_msgs::msg::PointCloud2 laserCloudFullRes3;
    pcl::toROSMsg(*laserCloudWorld, laserCloudFullRes3);
    laserCloudFullRes3.header.stamp = this->node->get_clock()->now();
    laserCloudFullRes3.header.frame_id = odom_frame;
    pubLaserCloudEffect->publish(laserCloudFullRes3);
}

void LIVMapper::publish_post_vio_odometry(bool visual_update_applied) {
    if (!post_vio_odometry_en || !pubPostVioOdometry || !pubPostVioOdometryStatus ||
        LidarMeasures.lio_vio_flg != VIO || LidarMeasures.measures.empty())
        return;

    const double source_time = LidarMeasures.measures.back().vio_time;
    if (!std::isfinite(source_time) || source_time < 0.0 ||
        source_time >= static_cast<double>(std::numeric_limits<int32_t>::max()) + 1.0 ||
        !_state.pos_end.allFinite() || !_state.rot_end.allFinite() ||
        !(_state.rot_end.transpose() * _state.rot_end).isApprox(M3D::Identity(), 1e-6) ||
        std::abs(_state.rot_end.determinant() - 1.0) > 1e-6 || odom_frame.empty() ||
        raw_body_frame.empty()) {
        RCLCPP_WARN(this->node->get_logger(),
                    "[ POST_VIO_POSE ] invalid final pose/time/frame; output withheld");
        return;
    }
    const rclcpp::Time stamp = sec2Stamp(source_time);
    const int64_t source_ns = stamp.nanoseconds();
    if (post_vio_has_published_stamp && source_ns <= post_vio_last_published_stamp_ns) {
        RCLCPP_WARN(this->node->get_logger(),
                    "[ POST_VIO_POSE ] duplicate/backward image stamp=%lld previous=%lld; output withheld",
                    static_cast<long long>(source_ns),
                    static_cast<long long>(post_vio_last_published_stamp_ns));
        return;
    }

    nav_msgs::msg::Odometry message;
    message.header.stamp = stamp;
    message.header.frame_id = odom_frame;
    message.child_frame_id = raw_body_frame;
    message.pose.pose.position.x = _state.pos_end.x();
    message.pose.pose.position.y = _state.pos_end.y();
    message.pose.pose.position.z = _state.pos_end.z();
    const Eigen::Quaterniond quaternion(_state.rot_end);
    message.pose.pose.orientation.w = quaternion.w();
    message.pose.pose.orientation.x = quaternion.x();
    message.pose.pose.orientation.y = quaternion.y();
    message.pose.pose.orientation.z = quaternion.z();
    // Pose-only contract: do not silently treat the 19-D right-tangent state
    // covariance as ROS fixed-axis pose covariance. The VIO MeasureGroup also
    // has no synchronized gyro sample. Twist's default zeros are unavailable
    // placeholders, never measured rest. Status makes both omissions explicit;
    // consumers must use measured pose windows and a measured IMU yaw rate.
    for (size_t axis = 0; axis < 6; ++axis) {
        message.pose.covariance[axis * 7] = 1e12;
        message.twist.covariance[axis * 7] = 1e12;
    }
    std_msgs::msg::String status;
    status.data = nlohmann::json{
        {"schema", "fastlivo_post_vio_pose/v1"},
        {"image_stamp_ns", source_ns},
        {"pose_source", "livo_post_vio"},
        {"state_stage", "post_vio"},
        {"visual_update_applied", visual_update_applied},
        {"pose_covariance_available", false},
        {"twist_available", false},
        {"unavailable_covariance_diagonal", 1e12},
    }.dump();
    post_vio_has_published_stamp = true;
    post_vio_last_published_stamp_ns = source_ns;
    pubPostVioOdometry->publish(message);
    pubPostVioOdometryStatus->publish(status);
}

void LIVMapper::publish_odometry(
    const rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr &pubOdomAftMapped) {
    // BOUNDARY_TIMING_BEGIN pub_publish_odometry
    fastlivo_timing::Scope timing_pub_publish_odometry(7);
    // BOUNDARY_TIMING_END pub_publish_odometry
    odomAftMapped.header.frame_id = odom_frame;
    odomAftMapped.child_frame_id = raw_body_frame;
    odomAftMapped.header.stamp = LidarMeasures.last_lio_update_time > 0.0
                                     ? sec2Stamp(LidarMeasures.last_lio_update_time)
                                     : this->node->get_clock()->now();
    set_posestamp(odomAftMapped.pose.pose);
    // Rotate linear velocity from world into child/body axes. The angular
    // fields below use gyro minus bias without this additional rotation.
    const V3D body_velocity = _state.rot_end.transpose() * _state.vel_end;
    odomAftMapped.twist.twist.linear.x = body_velocity.x();
    odomAftMapped.twist.twist.linear.y = body_velocity.y();
    odomAftMapped.twist.twist.linear.z = body_velocity.z();
    V3D body_omega = V3D::Zero();
    if (!LidarMeasures.measures.empty() && !LidarMeasures.measures.back().imu.empty()) {
        const auto &gyro = LidarMeasures.measures.back().imu.back()->angular_velocity;
        body_omega = V3D(gyro.x, gyro.y, gyro.z) - _state.bias_g;
    }
    odomAftMapped.twist.twist.angular.x = body_omega.x();
    odomAftMapped.twist.twist.angular.y = body_omega.y();
    odomAftMapped.twist.twist.angular.z = body_omega.z();

    // Maintain a single TransformBroadcaster instance across calls
    static std::shared_ptr<tf2_ros::TransformBroadcaster> br;
    if (!br) {
        br = std::make_shared<tf2_ros::TransformBroadcaster>(this->node);
    }
    tf2::Transform transform;
    tf2::Quaternion q;
    transform.setOrigin(tf2::Vector3(_state.pos_end(0), _state.pos_end(1), _state.pos_end(2)));
    q.setW(geoQuat.w);
    q.setX(geoQuat.x);
    q.setY(geoQuat.y);
    q.setZ(geoQuat.z);
    transform.setRotation(q);
    // TF for backward compatibility (RViz etc.)
    br->sendTransform(geometry_msgs::msg::TransformStamped(
        createTransformStamped(transform, odomAftMapped.header.stamp, odom_frame, raw_body_frame)));
    // The adapter/launch layer owns the choice between SLAM and ground-truth TF.
    if (publish_base_tf) {
        br->sendTransform(geometry_msgs::msg::TransformStamped(
            createTransformStamped(transform, odomAftMapped.header.stamp, odom_frame, base_frame)));
    }

    pubOdomAftMapped->publish(odomAftMapped);
}

void LIVMapper::publish_mavros(
    const rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr &mavros_pose_publisher) {
    // BOUNDARY_TIMING_BEGIN pub_publish_mavros
    fastlivo_timing::Scope timing_pub_publish_mavros(7);
    // BOUNDARY_TIMING_END pub_publish_mavros
    msg_body_pose.header.stamp = this->node->get_clock()->now();
    msg_body_pose.header.frame_id = odom_frame;
    set_posestamp(msg_body_pose.pose);
    mavros_pose_publisher->publish(msg_body_pose);
}

void LIVMapper::publish_path(const rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr &pubPath) {
    // BOUNDARY_TIMING_BEGIN pub_publish_path
    fastlivo_timing::Scope timing_pub_publish_path(7);
    // BOUNDARY_TIMING_END pub_publish_path
    set_posestamp(msg_body_pose.pose);
    msg_body_pose.header.stamp = this->node->get_clock()->now();
    msg_body_pose.header.frame_id = odom_frame;
    path.poses.push_back(msg_body_pose);
    pubPath->publish(path);
}
