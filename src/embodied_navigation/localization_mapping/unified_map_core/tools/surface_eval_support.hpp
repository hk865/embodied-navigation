#pragma once

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// 两个表面评测入口共用数值解析与参考轨迹插值，覆盖范围由各自的评测协议决定。
namespace embodied_navigation::unified_map::evaluation {

struct TumPose {
    double time_s = 0.0;
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
};

inline size_t parse_size(const std::string &text, const std::string &name) {
    if (text.empty() ||
        !std::all_of(text.begin(), text.end(),
                     [](unsigned char c) { return c >= '0' && c <= '9'; })) {
        throw std::runtime_error(name + " 参数必须为纯十进制非负整数");
    }
    try {
        size_t consumed = 0;
        const unsigned long long value = std::stoull(text, &consumed, 10);
        if (consumed != text.size() || value > std::numeric_limits<size_t>::max()) {
            throw std::runtime_error(name + " 参数不是完整整数或超出范围");
        }
        return static_cast<size_t>(value);
    } catch (const std::invalid_argument &) {
        throw std::runtime_error(name + " 参数必须为纯十进制非负整数");
    } catch (const std::out_of_range &) {
        throw std::runtime_error(name + " 参数超出整数范围");
    }
}

// 解析严格有限浮点参数：拒绝空串、空白、非数字、NaN、Inf 与尾随字符。
inline double parse_finite_double(const std::string &text, const std::string &name) {
    if (text.empty()) {
        throw std::runtime_error(name + " 参数必须为有限浮点数");
    }
    for (unsigned char c : text) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            throw std::runtime_error(name + " 参数不能包含空白字符");
        }
    }
    size_t consumed = 0;
    double value = 0.0;
    try {
        value = std::stod(text, &consumed);
    } catch (const std::invalid_argument &) {
        throw std::runtime_error(name + " 参数必须为有限浮点数");
    } catch (const std::out_of_range &) {
        throw std::runtime_error(name + " 参数超出有限浮点数范围");
    }
    if (consumed != text.size() || !std::isfinite(value)) {
        throw std::runtime_error(name + " 参数必须为有限浮点数");
    }
    return value;
}

// 按时间顺序读入 TUM 绝对位姿，归一化四元数。
inline std::vector<TumPose> load_tum(const std::string &path) {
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
        if (!std::isfinite(norm) || !(norm > 1e-9)) {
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

// 位置线性插值、姿态球面插值。容差为正时，临近采样点直接采用该点位姿。
inline Eigen::Isometry3d interpolate_pose(const std::vector<TumPose> &poses, double time_s,
                                          double snap_tolerance_s = 0.0) {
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
    if (snap_tolerance_s > 0.0) {
        if (right.time_s - time_s <= snap_tolerance_s) return right.pose;
        if (time_s - left.time_s <= snap_tolerance_s) return left.pose;
    }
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

} // 命名空间 embodied_navigation::unified_map::evaluation
