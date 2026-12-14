#include "LIVMapper.h"
#include <pcl_conversions/pcl_conversions.h>

namespace um = embodied_navigation::unified_map;

void LIVMapper::attachTexture() {
    // 单目针孔分支的 processFrame 已完成图像缩放与灰度化。
    auto *camera = dynamic_cast<vk::PinholeCamera *>(vio_manager->cam);
    const auto &measure = LidarMeasures.measures.back();
    if (!pending_scan_ || !camera || measure.img.empty()) return;
    cv::Mat gray;
    camera->undistortImage(measure.img, gray);
    um::VisualPatchEvidence view;
    view.stamp_ns = sec2Stamp(measure.vio_time).nanoseconds();
    view.fx = camera->fx();
    view.fy = camera->fy();
    view.cx = camera->cx();
    view.cy = camera->cy();
    // 簇的世界点由本次 LIO 位姿生成，同一帧的相机外参也以这个锚为准。
    Eigen::Isometry3d T_C_I = Eigen::Isometry3d::Identity();
    T_C_I.linear() = vio_manager->Rci;
    T_C_I.translation() = vio_manager->Pci;
    view.T_C_W = T_C_I * pending_scan_->T_W_I.inverse();
    view.pose_cov = _state.cov.block<6, 6>(0, 0);
    view.image.width = gray.cols;
    view.image.height = gray.rows;
    view.image.intensities.resize(gray.total());
    cv::Mat target(gray.rows, gray.cols, CV_32FC1, view.image.intensities.data());
    gray.convertTo(target, CV_32FC1);
    window_cameras_ += pending_scan_->attach_camera(std::move(view));
}

void LIVMapper::advanceVisibility(int64_t stamp_ns, uint64_t revision) {
    auto &manager = *voxelmap_manager;
    // 上一帧若未收到对应图像，仍允许用激光独立验证。
    if (pending_scan_) commitVisibility();
    auto &frame = pending_scan_.emplace();
    frame.scan.stamp_ns = stamp_ns;
    frame.scan.origin_W = _state.rot_end * extT + _state.pos_end;
    frame.T_W_I.linear() = _state.rot_end;
    frame.T_W_I.translation() = _state.pos_end;
    frame.calibration_revision = revision;
    frame.cleared.swap(manager.pending_cleared_rays_);
    frame.rejected.swap(manager.rejected_for_mapping_);
    frame.scan.points_W.reserve(manager.pv_list_.size());
    for (const auto &pv : manager.pv_list_) frame.scan.points_W.push_back(pv.point_w);
    if (slam_mode_ != LIVO) commitVisibility();
}

void LIVMapper::commitVisibility() {
    if (!pending_scan_) return;
    const auto start = std::chrono::steady_clock::now();
    auto &map = voxelmap_manager->unified_reversible_map_;
    const auto stamp_ns = pending_scan_->scan.stamp_ns;
    recordLagObservations(stamp_ns);
    const auto before = map.current_metadata().snapshot_id;
    const auto delayed = visibility_queue_.push(std::move(*pending_scan_), map);
    pending_scan_.reset();
    if (lag_stream_.is_open()) {
        const int64_t center_ns = delayed ? delayed->stamp_ns : 0;
        lag_stream_.write(reinterpret_cast<const char *>(&center_ns), sizeof(center_ns));
        if (delayed) {
            const uint32_t count = delayed->dynamic_indices.size();
            lag_stream_.write(reinterpret_cast<const char *>(&count), sizeof(count));
            for (size_t i = 0; i < count; ++i) {
                lag_stream_.write(reinterpret_cast<const char *>(&delayed->dynamic_indices[i]), 4);
                lag_stream_.write(reinterpret_cast<const char *>(delayed->dynamic_W[i].data()), 24);
            }
        }
    }
    window_ms_ += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    if (!delayed) return;
    ++window_count_;
    window_keyframes_ += delayed->keyframe;
    window_confirmed_ += delayed->confirmed_W.size();
    window_dynamic_ += delayed->dynamic_W.size();
    window_unknown_ += delayed->unknown;
    window_trials_ += delayed->patch_trials;
    window_patches_ += delayed->patches;

    // 中心帧点云沿用采集时刻，因果避障继续读原先完整点云。
    const auto send = [&](const auto &publisher, const auto &points) {
        if (!publisher->get_subscription_count()) return;
        pcl::PointCloud<pcl::PointXYZ> cloud;
        cloud.reserve(points.size());
        for (const auto &p : points) cloud.emplace_back(p.x(), p.y(), p.z());
        sensor_msgs::msg::PointCloud2 msg;
        pcl::toROSMsg(cloud, msg);
        msg.header.frame_id = odom_frame;
        msg.header.stamp = rclcpp::Time(delayed->stamp_ns);
        publisher->publish(msg);
    };
    send(pubConfirmed, delayed->confirmed_W);
    send(pubWindowDynamic, delayed->dynamic_W);
    const auto meta = map.current_metadata();
    if (before == meta.snapshot_id || !pubVerified->get_subscription_count()) return;

    // 由当前版统一表面直接派生完整视图，强度表示该表面留存的纹理观测数。
    pcl::PointCloud<pcl::PointXYZI> verified;
    for (const auto &s : map.query_tracking_surfaces(meta)) {
        if (s.state != um::LifecycleState::Verified || s.needs_split) continue;
        const auto &p = s.center_W;
        verified.emplace_back(p.x(), p.y(), p.z(), static_cast<float>(s.texture_views));
    }
    sensor_msgs::msg::PointCloud2 msg;
    pcl::toROSMsg(verified, msg);
    msg.header.frame_id = odom_frame;
    msg.header.stamp = rclcpp::Time(stamp_ns);
    pubVerified->publish(msg);
}
