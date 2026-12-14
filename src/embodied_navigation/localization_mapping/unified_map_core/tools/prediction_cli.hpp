#pragma once

#include "embodied_navigation/unified_map_core/prediction_evaluator.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace embodied_navigation::unified_map::prediction_cli {

// 两个评测入口共享流、轨迹与地图参数，各自解析独有的筛选选项。
using OptionValue = std::function<std::string()>;

struct CommonOptions {
    std::string stream_path;
    std::string ref_tum_path;
    bool has_ref_tum = false;
    size_t warmup = 5;
    size_t stride = 1;
    bool allow_constant_ref = false;
    double max_ref_gap_s = 0.5;
    bool allow_legacy_v1 = false;
    size_t max_surfaces = 0;
    double retain_radius_m = 0.0;
};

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

template <typename Options>
Options parse_options(int argc, char **argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        const auto require_value = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(flag + " 缺少参数值");
            }
            return argv[++i];
        };
        if (flag == "--stream") {
            options.stream_path = require_value();
        } else if (flag == "--ref-tum") {
            options.ref_tum_path = require_value();
            options.has_ref_tum = true;
        } else if (flag == "--warmup") {
            options.warmup = parse_size(require_value(), flag);
        } else if (flag == "--stride") {
            options.stride = parse_size(require_value(), flag);
            if (options.stride == 0) {
                throw std::runtime_error("--stride 必须为正整数");
            }
        } else if (flag == "--allow-constant-ref") {
            options.allow_constant_ref = true;
        } else if (flag == "--max-ref-gap-s") {
            const std::string value = require_value();
            options.max_ref_gap_s = parse_finite_double(value, flag);
            if (!(options.max_ref_gap_s > 0.0)) {
                throw std::runtime_error("--max-ref-gap-s 必须为正有限数");
            }
        } else if (flag == "--allow-legacy-v1") {
            options.allow_legacy_v1 = true;
        } else if (flag == "--max-surfaces") {
            options.max_surfaces = parse_size(require_value(), flag);
        } else if (flag == "--retain-radius-m") {
            const std::string value = require_value();
            options.retain_radius_m = parse_finite_double(value, flag);
            if (options.retain_radius_m < 0.0) {
                throw std::runtime_error("--retain-radius-m 必须为非负有限数");
            }
        } else {
            options.parse_specific(flag, require_value);
        }
    }
    if (options.stream_path.empty()) {
        throw std::runtime_error("缺少必填参数 --stream");
    }
    return options;
}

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

inline Eigen::Isometry3d interpolate_pose(const std::vector<TumPose> &poses, double time_s) {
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
inline bool reference_pose_is_almost_constant(const std::vector<TumPose> &poses) {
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

// 加载一次并由回调持有轨迹，所有参考位姿组合执行同一覆盖检查和插值。
inline ReferencePoseProvider make_reference_pose_provider(const CommonOptions &options) {
    if (!options.has_ref_tum) return {};
    auto poses = load_tum(options.ref_tum_path);
    if (options.allow_constant_ref && !reference_pose_is_almost_constant(poses)) {
        throw std::runtime_error(
            "--allow-constant-ref 仅允许几乎恒定的参考轨迹（位置差 <=1e-6 m 且旋转差 <=1e-6 rad）");
    }
    return [poses = std::move(poses), allow_constant_ref = options.allow_constant_ref,
            max_ref_gap_s = options.max_ref_gap_s](const ObservationFrameRecord &frame,
                                                  Eigen::Isometry3d &pose) {
        const double time_s = static_cast<double>(frame.stamp_ns) * 1e-9;
        validate_reference_pose_time(poses, time_s, allow_constant_ref, max_ref_gap_s);
        pose = interpolate_pose(poses, time_s);
        return true;
    };
}

} // 命名空间 embodied_navigation::unified_map::prediction_cli
