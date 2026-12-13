#pragma once

#include "live_map_shm.hpp"
#include <Eigen/Core>
#include <Eigen/LU>
#include <optional>

namespace live_control {

// LVFT 采用行主序。合法的单位变换可直接使用，损坏或未定位的头不能猜测为单位变换。
inline std::optional<Eigen::Matrix4d> world_from_odom(
    const embodied_navigation::live_map_shm::LiveFrontendFeaturesSnapshot &snapshot,
    int64_t scan_ns) {
    constexpr int64_t max_age_ns = 500'000'000;
    if (!snapshot.generation || snapshot.as_of_ns < 0 || snapshot.as_of_ns > scan_ns ||
        scan_ns - snapshot.as_of_ns > max_age_ns ||
        (snapshot.health_flags & embodied_navigation::live_map_shm::kHealthTransformInvalid))
        return std::nullopt;
    const Eigen::Matrix4d T = Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>>(
        snapshot.T_world_odom.data());
    const Eigen::Matrix3d R = T.topLeftCorner<3, 3>();
    if (!T.allFinite() || !T.row(3).isApprox(Eigen::RowVector4d(0., 0., 0., 1.), 1e-6) ||
        !(R.transpose() * R).isApprox(Eigen::Matrix3d::Identity(), 1e-6) ||
        std::abs(R.determinant() - 1.) > 1e-6)
        return std::nullopt;
    return T;
}

template <class Cloud>
typename Cloud::Ptr registration_cloud(
    const typename Cloud::Ptr &input,
    const embodied_navigation::live_map_shm::LiveFrontendFeaturesSnapshot &snapshot,
    int64_t scan_ns, const Eigen::Matrix3d &R_odom_lidar, const Eigen::Vector3d &t_odom_lidar) {
    const auto T = world_from_odom(snapshot, scan_ns);
    if (!T || snapshot.dynamic_boxes.empty()) return input;
    // 下采样前剔除动态点，避免它们污染同体素的质心。仅 AABB 查询转到世界系。
    const Eigen::Matrix3d R = T->topLeftCorner<3, 3>() * R_odom_lidar;
    const Eigen::Vector3d t = T->topLeftCorner<3, 3>() * t_odom_lidar + T->topRightCorner<3, 1>();
    // 发布端已外推到 as_of_ns，仅读取剩余时间差，每盒计算一次；mask 已对齐到 scan_ns，避免重复外推。
    embodied_navigation::live_map_shm::LiveFrontendFeaturesSnapshot mask;
    mask.as_of_ns = scan_ns;
    const double dt = static_cast<double>(scan_ns - snapshot.as_of_ns) * 1.e-9;
    for (auto box : snapshot.dynamic_boxes) {
        if (box.valid_until_ns != -1 && scan_ns > box.valid_until_ns) continue;
        for (int i = 0; i < 3; ++i) {
            const double offset = box.vel_xyz[i] * dt;
            box.bounds_min[i] += offset;
            box.bounds_max[i] += offset;
        }
        mask.dynamic_boxes.push_back(box);
    }
    if (mask.dynamic_boxes.empty()) return input;
    typename Cloud::Ptr kept(new Cloud);
    kept->points.reserve(input->points.size());
    for (const auto &point : input->points) {
        const Eigen::Vector3d world = R * Eigen::Vector3d(point.x, point.y, point.z) + t;
        if (!mask.point_in_dynamic_exclusion(world.x(), world.y(), world.z(), scan_ns))
            kept->points.push_back(point);
    }
    kept->width = kept->points.size();
    kept->height = 1;
    kept->is_dense = input->is_dense;
    return kept;
}

} // namespace live_control
