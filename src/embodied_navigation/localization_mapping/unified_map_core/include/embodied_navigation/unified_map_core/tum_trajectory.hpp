#pragma once

// 参考轨迹（TUM 格式）读取、插值与覆盖校验：供表面预测与距离自适应评测共用。

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace embodied_navigation::unified_map {

// 单条参考位姿：时间戳（秒）与 SLAM 世界系下的 T_W_I。
struct TumPose {
    double time_s = 0.0;
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
};

// 严格加载 TUM 参考轨迹：拒绝空文件、非法数值、四元数退化、乱序与重复时间戳。
[[nodiscard]] inline std::vector<TumPose> load_tum_poses(const std::string &path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("无法打开参考轨迹文件");
    }
    std::vector<TumPose> poses;
    std::string line;
    size_t line_number = 0;
    bool has_prev_time = false;
    double prev_time_s = 0.0;
    while (std::getline(input, line)) {
        ++line_number;
        const auto first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos || line[first] == '#') {
            continue;
        }
        std::istringstream stream(line);
        double time_s = 0.0;
        double tx = 0.0;
        double ty = 0.0;
        double tz = 0.0;
        double qx = 0.0;
        double qy = 0.0;
        double qz = 0.0;
        double qw = 0.0;
        if (!(stream >> time_s >> tx >> ty >> tz >> qx >> qy >> qz >> qw)) {
            throw std::runtime_error("参考轨迹第 " + std::to_string(line_number) + " 行格式非法");
        }
        if (!std::isfinite(time_s) || !std::isfinite(tx) || !std::isfinite(ty) ||
            !std::isfinite(tz) || !std::isfinite(qx) || !std::isfinite(qy) ||
            !std::isfinite(qz) || !std::isfinite(qw)) {
            throw std::runtime_error("参考轨迹包含非有限数值");
        }
        if (has_prev_time && !(time_s > prev_time_s)) {
            throw std::runtime_error("参考轨迹第 " + std::to_string(line_number) +
                                     " 行时间戳未严格递增（禁止乱序或重复）");
        }
        prev_time_s = time_s;
        has_prev_time = true;
        const double norm = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
        if (!(norm > 1e-9)) {
            throw std::runtime_error("参考轨迹四元数非法");
        }
        const Eigen::Quaterniond quaternion(qw / norm, qx / norm, qy / norm, qz / norm);
        TumPose pose;
        pose.time_s = time_s;
        pose.pose = Eigen::Isometry3d::Identity();
        pose.pose.linear() = quaternion.toRotationMatrix();
        pose.pose.translation() = Eigen::Vector3d(tx, ty, tz);
        poses.push_back(pose);
    }
    if (poses.empty()) {
        throw std::runtime_error("参考轨迹为空");
    }
    return poses;
}

// 按时间线性插值平移并以四元数球面插值旋转；首尾外推直接夹到端点。
[[nodiscard]] inline Eigen::Isometry3d interpolate_tum_pose(const std::vector<TumPose> &poses,
                                                          double time_s) {
    if (poses.size() == 1 || time_s <= poses.front().time_s) {
        return poses.front().pose;
    }
    if (time_s >= poses.back().time_s) {
        return poses.back().pose;
    }
    const auto upper = std::lower_bound(
        poses.begin(), poses.end(), time_s,
        [](const TumPose &pose, double value) { return pose.time_s < value; });
    const TumPose &right = *upper;
    const TumPose &left = *(upper - 1);
    const double span = right.time_s - left.time_s;
    if (!(span > 1e-12)) {
        return left.pose;
    }
    const double alpha = std::max(0.0, std::min(1.0, (time_s - left.time_s) / span));
    Eigen::Isometry3d out = Eigen::Isometry3d::Identity();
    out.translation() = (1.0 - alpha) * left.pose.translation() + alpha * right.pose.translation();
    Eigen::Quaterniond q_left(left.pose.linear());
    Eigen::Quaterniond q_right(right.pose.linear());
    if (q_left.dot(q_right) < 0.0) {
        q_right.coeffs() = -q_right.coeffs();
    }
    const Eigen::Quaterniond blended = q_left.slerp(alpha, q_right);
    if (!(blended.norm() > 1e-9) || !blended.coeffs().allFinite()) {
        throw std::runtime_error("参考轨迹四元数插值非法");
    }
    out.linear() = blended.normalized().toRotationMatrix();
    return out;
}

// 校验参考轨迹是否几乎恒定：全部采样相对首点的平移差 <=1e-6 m 且旋转差 <=1e-6 rad。
[[nodiscard]] inline bool reference_pose_is_almost_constant(const std::vector<TumPose> &poses) {
    if (poses.empty()) {
        return false;
    }
    constexpr double kPositionToleranceM = 1e-6;
    constexpr double kRotationToleranceRad = 1e-6;
    const TumPose &first = poses.front();
    for (const auto &pose : poses) {
        if ((pose.pose.translation() - first.pose.translation()).norm() > kPositionToleranceM) {
            return false;
        }
        const Eigen::AngleAxisd rotation_delta(first.pose.linear().transpose() * pose.pose.linear());
        if (!std::isfinite(rotation_delta.angle()) ||
            std::abs(rotation_delta.angle()) > kRotationToleranceRad) {
            return false;
        }
    }
    return true;
}

// 校验参考轨迹覆盖与插值跨度：已验证恒定的参考轨迹可豁免覆盖检查；非恒定时要求目标时间落在 [front, back]
// 内，精确命中采样点（<=1e-9 s）直接接受，否则要求左右相邻采样跨度与最近邻差均不超过 max_ref_gap_s。
inline void validate_reference_pose_time(const std::vector<TumPose> &poses, double time_s,
                                         bool allow_constant_ref, double max_ref_gap_s) {
    if (!std::isfinite(max_ref_gap_s) || !(max_ref_gap_s > 0.0)) {
        throw std::runtime_error("--max-ref-gap-s 必须为正有限数");
    }
    if (allow_constant_ref) {
        // 调用方已在加载参考轨迹时完成几乎恒定校验，常量参考对任意时间均给出同一姿态。
        return;
    }
    if (poses.empty()) {
        throw std::runtime_error("参考轨迹为空");
    }
    if (time_s < poses.front().time_s || time_s > poses.back().time_s) {
        throw std::runtime_error("参考轨迹未覆盖观测流时间范围");
    }
    const auto upper = std::lower_bound(
        poses.begin(), poses.end(), time_s,
        [](const TumPose &pose, double value) { return pose.time_s < value; });
    constexpr double kExactTimeToleranceS = 1e-9;
    if (upper != poses.end() && std::abs(upper->time_s - time_s) <= kExactTimeToleranceS) {
        return;
    }
    if (upper != poses.begin() && std::abs((upper - 1)->time_s - time_s) <= kExactTimeToleranceS) {
        return;
    }
    if (upper == poses.begin() || upper == poses.end()) {
        throw std::runtime_error("参考轨迹未覆盖观测流时间范围");
    }
    const TumPose &left = *(upper - 1);
    const TumPose &right = *upper;
    const double span = right.time_s - left.time_s;
    const double nearest_gap = std::min(time_s - left.time_s, right.time_s - time_s);
    if (!(span <= max_ref_gap_s) || !(nearest_gap <= max_ref_gap_s)) {
        throw std::runtime_error("参考轨迹相邻采样跨度超过 --max-ref-gap-s 允许的最大插值差");
    }
}

} // 命名空间 embodied_navigation::unified_map
