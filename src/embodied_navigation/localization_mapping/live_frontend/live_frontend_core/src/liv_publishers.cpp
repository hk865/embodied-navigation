/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#include "liv_mapper_internal.hpp"
#include <algorithm>
#include <array>

namespace {
// 将 StatesGroup 前 6 维后验协方差 C6 = [C_φφ C_φt; C_tφ C_tt]（右乘机体系旋转误差
// 在前、里程计世界系平移误差在后）换基并重排为 ROS nav_msgs/Odometry 的标准顺序
// [平移(x,y,z); 世界固定轴旋转(rx,ry,rz)]，按行优先写入 6x6：
//   C_ros = [[C_tt, C_tφ R^T], [R C_φt, R C_φφ R^T]]，R = state.rot_end。
// 若协方差非有限、非对称、非正定或姿态非正交，则回退 1e12 对角占位并返回 false，
// 禁止把坏值或全零矩阵伪装成确定位姿。
bool writeOdomPoseCovariance(const StatesGroup &state, std::array<double, 36> &out) {
    out.fill(0.0);
    const auto body = state.cov.topLeftCorner<6, 6>();
    const M3D &R = state.rot_end;
    const bool pose_valid = body.allFinite() && R.allFinite() &&
        (R.transpose() * R).isApprox(M3D::Identity(), 1e-6) &&
        std::abs(R.determinant() - 1.0) <= 1e-6 && body.isApprox(body.transpose(), 1e-6);
    bool symmetric_positive = false;
    Eigen::Matrix<double, 6, 6> symmetric = Eigen::Matrix<double, 6, 6>::Zero();
    if (pose_valid) {
        symmetric = 0.5 * (body + body.transpose());
        Eigen::LLT<Eigen::Matrix<double, 6, 6>> llt(symmetric);
        symmetric_positive = llt.info() == Eigen::Success;
    }
    Eigen::Matrix<double, 6, 6> world = Eigen::Matrix<double, 6, 6>::Zero();
    if (symmetric_positive) {
        world.topLeftCorner<3, 3>() = symmetric.bottomRightCorner<3, 3>();
        world.topRightCorner<3, 3>() = symmetric.bottomLeftCorner<3, 3>() * R.transpose();
        world.bottomLeftCorner<3, 3>() = R * symmetric.topRightCorner<3, 3>();
        world.bottomRightCorner<3, 3>() = R * symmetric.topLeftCorner<3, 3>() * R.transpose();
        world = 0.5 * (world + world.transpose());
    }
    if (!symmetric_positive || !world.allFinite()) {
        for (size_t axis = 0; axis < 6; ++axis)
            out[axis * 7] = 1e12;
        return false;
    }
    for (int row = 0; row < 6; ++row)
        for (int col = 0; col < 6; ++col)
            out[row * 6 + col] = world(row, col);
    return true;
}
} // namespace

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
    lid_raw_data_buffer.push_back(PairedCloud{ptr, diag_stamp(msg->header.stamp)});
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

    lid_raw_data_buffer.push_back(PairedCloud{ptr, diag_stamp(msg->header.stamp)});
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
    // 空消息无法绑定有效图像身份，不能留到激光传播后再发现。
    if (img_cur.empty()) return;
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

void LIVMapper::publish_img_rgb(
    const rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr &pubImage) {
    // BOUNDARY_TIMING_BEGIN pub_publish_img_rgb
    fastlivo_timing::Scope timing_pub_publish_img_rgb(7);
    // BOUNDARY_TIMING_END pub_publish_img_rgb
    if (last_rgb_img_.empty()) {
        return;
    }
    cv_bridge::CvImage out_msg;
    out_msg.header.stamp = sec2Stamp(LidarMeasures.last_lio_update_time);
    out_msg.encoding = sensor_msgs::image_encodings::BGR8;
    out_msg.image = last_rgb_img_;
    sensor_msgs::msg::Image ros_img;
    out_msg.toImageMsg(ros_img);
    pubImage->publish(ros_img);
}

// 为下游提供世界系彩色点云（LIVO）或强度点云（LIO/LO）
void LIVMapper::publish_frame_world(
    const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubLaserCloudFullRes) {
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
        const bool camera_ready = visual_frame_ && !last_raw_rgb_img_.empty();
        if (pending_scan_num >= scans_per_publish && camera_ready) {
            pending_scan_num = 0;
            projection_attempted = true;
            const size_t size = pcl_wait_pub->points.size();
            laserCloudWorldRGB->reserve(size);
            const cv::Mat img_rgb = last_raw_rgb_img_;
            for (size_t i = 0; i < size; i++) {
                PointTypeRGB pointRGB;
                pointRGB.x = pcl_wait_pub->points[i].x;
                pointRGB.y = pcl_wait_pub->points[i].y;
                pointRGB.z = pcl_wait_pub->points[i].z;

                const V3D p_w(pcl_wait_pub->points[i].x, pcl_wait_pub->points[i].y,
                              pcl_wait_pub->points[i].z);
                const V3D pf(visual_frame_->w2f(p_w));
                if (!pf.allFinite() || pf[2] <= 0)
                    continue;
                const V2D pc(visual_frame_->w2c(p_w));

                if (live_visual::inside_image(pc.x(), pc.y(), img_rgb.cols, img_rgb.rows) &&
                    visual_frame_->cam_->isInFrame(pc.cast<int>(), 3)) {
                    const int px = static_cast<int>(std::floor(pc.x()));
                    const int py = static_cast<int>(std::floor(pc.y()));
                    if (px < 0 || py < 0 || px >= img_rgb.cols || py >= img_rgb.rows)
                        continue;
                    const cv::Vec3b bgr = img_rgb.at<cv::Vec3b>(py, px);
                    pointRGB.r = bgr[2];
                    pointRGB.g = bgr[1];
                    pointRGB.b = bgr[0];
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
            // 两种模式均只在终态到达此处，图像阶段也须推进落盘计数。
            ++scan_wait_num;
            break;

        case 1: {
            int size = feats_undistort->points.size();
            PointCloudXYZI::Ptr laserCloudBody(new PointCloudXYZI(size, 1));
            for (int i = 0; i < size; i++) {
                RGBpointBodyLidarToIMU(&feats_undistort->points[i], &laserCloudBody->points[i]);
            }
            *pcl_wait_save_intensity += *laserCloudBody;
            scan_wait_num++;
            cout << "save body frame points: " << pcl_wait_save_intensity->points.size()
                 << endl;
            pcd_save_interval = 1;
            break;
        }

        default:
            pcd_save_interval = 1;
            scan_wait_num++;
            break;
        }
        if ((pcl_wait_save->size() > 0 || pcl_wait_save_intensity->size() > 0) &&
            pcd_save_interval > 0 && scan_wait_num >= pcd_save_interval) {
            const auto all_points_dir = (log_directory / "pcd" / (ss_time.str() + ".pcd")).string();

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

        {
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

        if (img_save_interval > 0 && img_wait_num >= img_save_interval && !last_raw_rgb_img_.empty()) {
            imwrite((log_directory / "image" / (ss_time.str() + ".png")).string(),
                    last_raw_rgb_img_);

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
    laserCloudFullRes3.header.stamp = sec2Stamp(LidarMeasures.last_lio_update_time);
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
    // 位姿协方差按 ROS 标准 [平移; 世界固定轴旋转] 顺序发布，可直接用于 NEES；
    // 原始右乘机体系旋转误差约定与换算关系写入状态 JSON。VIO MeasureGroup 没有
    // 同步陀螺样本，twist 保持 1e12 不可用占位，禁止把零角速当作静止。
    std::array<double, 36> pose_covariance{};
    const bool pose_covariance_available = writeOdomPoseCovariance(_state, pose_covariance);
    std::copy(pose_covariance.begin(), pose_covariance.end(),
              message.pose.covariance.begin());
    for (size_t axis = 0; axis < 6; ++axis)
        message.twist.covariance[axis * 7] = 1e12;
    std_msgs::msg::String status;
    status.data = nlohmann::json{
        {"schema", "fastlivo_post_vio_pose/v1"},
        {"image_stamp_ns", source_ns},
        {"pose_source", "livo_post_vio"},
        {"state_stage", "post_vio"},
        {"visual_update_applied", visual_update_applied},
        {"pose_covariance_available", pose_covariance_available},
        {"pose_covariance_convention", "trans_W_rot_W_left"},
        {"pose_covariance_frame", odom_frame},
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
    // 与 post_vio 共用同一世界系换算；协方差不可用时诚实回退 1e12 占位。
    std::array<double, 36> pose_covariance{};
    writeOdomPoseCovariance(_state, pose_covariance);
    std::copy(pose_covariance.begin(), pose_covariance.end(),
              odomAftMapped.pose.covariance.begin());
    // 速度估计可用，但未携带可信运动学方差，禁止保留零协方差。
    std::fill(odomAftMapped.twist.covariance.begin(), odomAftMapped.twist.covariance.end(),
              0.0);
    for (size_t axis = 0; axis < 6; ++axis)
        odomAftMapped.twist.covariance[axis * 7] = 1e12;
    // Rotate linear velocity from world into child/body axes. The angular
    // fields below use gyro minus bias without this additional rotation.
    const V3D body_velocity = _state.rot_end.transpose() * _state.vel_end;
    odomAftMapped.twist.twist.linear.x = body_velocity.x();
    odomAftMapped.twist.twist.linear.y = body_velocity.y();
    odomAftMapped.twist.twist.linear.z = body_velocity.z();
    // 图像交接包没有 IMU，读取本次实际传播末样本，避免把空队列发布为零角速。
    const auto &gyro = p_imu->last_imu_sample()->angular_velocity;
    const V3D body_omega = V3D(gyro.x, gyro.y, gyro.z) - _state.bias_g;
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
    msg_body_pose.header.stamp = sec2Stamp(LidarMeasures.last_lio_update_time);
    msg_body_pose.header.frame_id = odom_frame;
    set_posestamp(msg_body_pose.pose);
    mavros_pose_publisher->publish(msg_body_pose);
}

void LIVMapper::publish_path(const rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr &pubPath) {
    // BOUNDARY_TIMING_BEGIN pub_publish_path
    fastlivo_timing::Scope timing_pub_publish_path(7);
    // BOUNDARY_TIMING_END pub_publish_path
    set_posestamp(msg_body_pose.pose);
    msg_body_pose.header.stamp = sec2Stamp(LidarMeasures.last_lio_update_time);
    msg_body_pose.header.frame_id = odom_frame;
    path.poses.push_back(msg_body_pose);
    pubPath->publish(path);
}
