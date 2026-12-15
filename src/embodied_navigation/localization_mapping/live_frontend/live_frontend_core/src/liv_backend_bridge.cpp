/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#include "liv_mapper_internal.hpp"

// Optional export only: the estimator remains the sole owner of _state and maps.
void LIVMapper::initializeBackendSnapshots() {
    node->declare_parameter<std::string>("backend.snapshot_directory", "");
    node->declare_parameter<int>("backend.queue_capacity", 4);
    node->declare_parameter<int>("backend.max_points", 4096);
    node->declare_parameter<int>("backend.max_ready_directories", 16);
    node->declare_parameter<double>("backend.min_interval_s", 1.0);
    node->declare_parameter<double>("backend.max_interval_s", 2.0);
    node->declare_parameter<double>("backend.min_translation_m", 0.8);
    node->declare_parameter<double>("backend.min_rotation_rad", 0.2);
    const auto directory = node->get_parameter("backend.snapshot_directory").as_string();
    if (directory.empty())
        return; // Default disabled: no worker, cloud copy or I/O.
    try {
        fastlivo_backend::BridgeOptions options;
        options.spool_directory = directory;
        options.epoch = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::system_clock::now().time_since_epoch())
                                     .count());
        const auto capacity = node->get_parameter("backend.queue_capacity").as_int();
        const auto points = node->get_parameter("backend.max_points").as_int();
        const auto ready = node->get_parameter("backend.max_ready_directories").as_int();
        const double interval = node->get_parameter("backend.min_interval_s").as_double();
        if (capacity <= 0 || points <= 0 || ready <= 0 || !std::isfinite(interval) ||
            interval < 0 || interval > 3600)
            throw std::invalid_argument("invalid backend export bounds");
        options.queue_capacity = size_t(capacity);
        options.max_points = size_t(points);
        options.max_ready_directories = size_t(ready);
        options.min_interval_ns = uint64_t(interval * 1e9);
        const double maximum = node->get_parameter("backend.max_interval_s").as_double();
        if (!std::isfinite(maximum) || maximum < interval || maximum > 3600)
            throw std::invalid_argument("invalid backend maximum interval");
        options.max_interval_ns = uint64_t(maximum * 1e9);
        options.min_translation_m = node->get_parameter("backend.min_translation_m").as_double();
        options.min_rotation_rad = node->get_parameter("backend.min_rotation_rad").as_double();
        backend_snapshots = std::make_unique<fastlivo_backend::SnapshotBridge>(options);
        RCLCPP_INFO(node->get_logger(),
                    "Backend keyframe snapshots enabled (bounded, asynchronous I/O): %s",
                    directory.c_str());
    } catch (const std::exception &error) {
        RCLCPP_WARN(node->get_logger(), "Backend snapshots disabled: %s", error.what());
    }
}
namespace {
fastlivo_backend::PoseCovariance backend_covariance(const StatesGroup &state) {
    // 与 StatesGroup::operator+= 的右乘旋转、加性平移一致，不能当作 ROS 固定轴协方差。
    const Eigen::Matrix<double, 6, 6> block = state.cov.topLeftCorner<6, 6>();
    if (!block.allFinite() || !block.isApprox(block.transpose(), 1e-6))
        return std::nullopt;
    const Eigen::Matrix<double, 6, 6> symmetric = 0.5 * (block + block.transpose());
    if (symmetric.llt().info() != Eigen::Success)
        return std::nullopt;
    std::array<double, 36> values;
    for (int r = 0; r < 6; ++r)
        for (int c = 0; c < 6; ++c)
            values[6*r + c] = symmetric(r, c);
    return values;
}

fastlivo_backend::Transform backend_transform(const M3D &rotation, const V3D &translation) {
    auto result = fastlivo_backend::identity_transform();
    for (size_t r = 0; r < 3; ++r) {
        for (size_t c = 0; c < 3; ++c)
            result[4 * r + c] = rotation(r, c);
        result[4 * r + 3] = translation(r);
    }
    return result;
}
}
void LIVMapper::backendLioSnapshot(const embodied_navigation::live_frontend::FrameMapCommitBatch &batch) {
    const auto &points = batch.static_lidar_points;
    if (!backend_snapshots || points.empty())
        return;
    // Constant-size state health, never a full-cloud integrity pass.
    if (p_imu->imu_need_init || !_state.rot_end.allFinite() || !_state.pos_end.allFinite() ||
        !_state.cov.allFinite())
        return;
    const auto stamp_ns = diag_stamp(sec2Stamp(LidarMeasures.last_lio_update_time));
    backend_snapshots->on_lio(stamp_ns, backend_transform(_state.rot_end, _state.pos_end),
                              backend_transform(extR, extT), slam_mode_ == LIVO,
                              points.size(), [this, &points](size_t i) noexcept {
                                  const auto &p = feats_down_body->points[points[i].point_index];
                                  return fastlivo_backend::PointXYZ{p.x, p.y, p.z};
                              }, backend_covariance(_state));
}
void LIVMapper::backendVioSnapshot(bool updated) {
    if (!backend_snapshots)
        return;
    const bool finite = _state.rot_end.allFinite() && _state.pos_end.allFinite();
    backend_snapshots->on_vio(diag_stamp(sec2Stamp(LidarMeasures.last_lio_update_time)),
                              updated && finite, backend_transform(_state.rot_end, _state.pos_end),
                              backend_covariance(_state));
}
