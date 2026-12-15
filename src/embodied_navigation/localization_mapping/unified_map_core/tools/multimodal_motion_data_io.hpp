#pragma once

#include "embodied_navigation/unified_map_core/multimodal_surface_motion.hpp"
#include "embodied_navigation/unified_map_core/surface_observation.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace embodied_navigation::unified_map::motion_eval {

// 参考轨迹单条位姿采样。
struct TumPose {
    long double time_s = 0.0L;
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
};

// 读取参考 TUM 轨迹：要求 8 列、数值有限、时间戳严格递增、四元数非退化。
inline std::vector<TumPose> load_reference_tum(const std::string &path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("无法打开参考轨迹文件: " + path);
    }
    std::vector<TumPose> poses;
    std::string line;
    size_t line_number = 0;
    bool has_prev_time = false;
    long double prev_time_s = 0.0L;
    while (std::getline(input, line)) {
        ++line_number;
        const auto first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos || line[first] == '#') {
            continue;
        }
        std::istringstream stream(line);
        long double time_s = 0.0L;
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
                                     " 行时间戳未严格递增");
        }
        prev_time_s = time_s;
        has_prev_time = true;
        const double norm = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
        if (!(norm > 1e-9)) {
            throw std::runtime_error("参考轨迹四元数非法");
        }
        Eigen::Quaterniond quaternion(qw / norm, qx / norm, qy / norm, qz / norm);
        TumPose pose;
        pose.time_s = time_s;
        pose.pose = Eigen::Isometry3d::Identity();
        pose.pose.linear() = quaternion.normalized().toRotationMatrix();
        pose.pose.translation() = Eigen::Vector3d(tx, ty, tz);
        poses.push_back(pose);
    }
    if (poses.empty()) {
        throw std::runtime_error("参考轨迹为空");
    }
    return poses;
}

// 只给参考臂提供截至本帧可见的最近一条位姿，不用下一时刻的平移或旋转做插值。
inline const TumPose &reference_pose_as_of(const std::vector<TumPose> &poses,
                                           int64_t stamp_ns, double max_gap_s) {
    const long double time_s = static_cast<long double>(stamp_ns) / 1'000'000'000.0L;
    const auto upper = std::upper_bound(
        poses.begin(), poses.end(), time_s,
        [](long double value, const TumPose &pose) { return value < pose.time_s; });
    if (upper == poses.begin() || time_s - (upper - 1)->time_s > max_gap_s) {
        throw std::runtime_error("观测时刻缺少足够近的历史参考位姿");
    }
    return *(upper - 1);
}

namespace detail {

inline void read_exact(std::istream &stream, void *buffer, size_t bytes,
                       const char *label) {
    stream.read(static_cast<char *>(buffer), static_cast<std::streamsize>(bytes));
    if (stream.gcount() != static_cast<std::streamsize>(bytes)) {
        throw std::runtime_error(std::string("扫描流读取失败: ") + label);
    }
}

inline uint32_t read_u32(std::istream &stream, const char *label) {
    unsigned char bytes[4] = {};
    read_exact(stream, bytes, 4, label);
    return static_cast<uint32_t>(bytes[0]) | (static_cast<uint32_t>(bytes[1]) << 8) |
           (static_cast<uint32_t>(bytes[2]) << 16) | (static_cast<uint32_t>(bytes[3]) << 24);
}

inline uint64_t read_u64(std::istream &stream, const char *label) {
    unsigned char bytes[8] = {};
    read_exact(stream, bytes, 8, label);
    uint64_t value = 0;
    for (int i = 7; i >= 0; --i) {
        value = (value << 8) | static_cast<uint64_t>(bytes[i]);
    }
    return value;
}

inline int64_t read_i64(std::istream &stream, const char *label) {
    const uint64_t bits = read_u64(stream, label);
    int64_t value = 0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

inline float read_f32(std::istream &stream, const char *label) {
    const uint32_t bits = read_u32(stream, label);
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

inline double read_f64(std::istream &stream, const char *label) {
    const uint64_t bits = read_u64(stream, label);
    double value = 0.0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

} // 命名空间 detail

// 读取 Python 转换后的 UMCSCN01 激光扫描流（无相机通道）；points 为局部系坐标，T_W_I 为局部到世界刚体变换。
inline std::vector<ObservationFrameRecord> load_umcscan(const std::string &path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("无法打开 UMCSCN01 扫描流: " + path);
    }
    char magic[8] = {};
    detail::read_exact(stream, magic, 8, "magic");
    if (std::memcmp(magic, "UMCSCN01", 8) != 0) {
        throw std::runtime_error("UMCSCN01 扫描流魔数不匹配");
    }
    const uint32_t version = detail::read_u32(stream, "version");
    if (version != 1) {
        throw std::runtime_error("不支持的 UMCSCN01 扫描流版本");
    }
    const uint64_t frame_count = detail::read_u64(stream, "frame_count");
    if (frame_count == 0 || frame_count > 1000000) {
        throw std::runtime_error("UMCSCN01 扫描流帧数非法");
    }
    std::vector<ObservationFrameRecord> frames;
    frames.reserve(static_cast<size_t>(frame_count));
    for (uint64_t index = 0; index < frame_count; ++index) {
        ObservationFrameRecord frame;
        frame.scan_seq = index + 1;
        frame.keyframe_id = index + 1;
        frame.stamp_ns = detail::read_i64(stream, "stamp_ns");
        if (!frames.empty() && frame.stamp_ns <= frames.back().stamp_ns) {
            throw std::runtime_error("外部扫描帧时间戳必须严格递增");
        }
        double matrix[16] = {};
        for (double &value : matrix) {
            value = detail::read_f64(stream, "T_W_I");
        }
        Eigen::Matrix4d T = Eigen::Matrix4d::Zero();
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 4; ++col) {
                T(row, col) = matrix[row * 4 + col];
            }
        }
        if (!T.allFinite()) {
            throw std::runtime_error("UMCSCN01 位姿矩阵包含非有限值");
        }
        const Eigen::Matrix3d rotation = T.block<3, 3>(0, 0);
        if ((rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).norm() > 1e-4 ||
            std::abs(rotation.determinant() - 1.0) > 1e-4) {
            throw std::runtime_error("UMCSCN01 位姿旋转部分非正交刚体变换");
        }
        if ((T.row(3) - Eigen::RowVector4d(0.0, 0.0, 0.0, 1.0)).norm() > 1e-6) {
            throw std::runtime_error("UMCSCN01 位姿矩阵末行非法");
        }
        frame.T_W_I = Eigen::Isometry3d::Identity();
        frame.T_W_I.linear() = rotation;
        frame.T_W_I.translation() = T.block<3, 1>(0, 3);
        frame.T_C_W = Eigen::Isometry3d::Identity();
        frame.has_camera = false;
        frame.map_lidar_admitted = true;
        frame.calibration_revision = 1;
        const uint32_t point_count = detail::read_u32(stream, "point_count");
        if (point_count > 2000000) {
            throw std::runtime_error("UMCSCN01 单帧点数超出合理上限");
        }
        frame.lidar_points.reserve(point_count);
        for (uint32_t p = 0; p < point_count; ++p) {
            const float x = detail::read_f32(stream, "point_x");
            const float y = detail::read_f32(stream, "point_y");
            const float z = detail::read_f32(stream, "point_z");
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                throw std::runtime_error("UMCSCN01 点坐标非有限");
            }
            ObservationFrameRecord::LidarPointObs point;
            point.point_I = Eigen::Vector3d(x, y, z);
            point.point_W = frame.T_W_I * point.point_I;
            point.surface_id = 0;
            point.is_static = true;
            frame.lidar_points.push_back(point);
        }
        frames.push_back(std::move(frame));
    }
    char footer[8] = {};
    detail::read_exact(stream, footer, 8, "footer");
    if (std::memcmp(footer, "UMCSEND1", 8) != 0) {
        throw std::runtime_error("UMCSCN01 流尾标记不匹配");
    }
    const uint64_t footer_count = detail::read_u64(stream, "footer_count");
    if (footer_count != frame_count) {
        throw std::runtime_error("UMCSCN01 流尾帧数不匹配");
    }
    if (stream.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("UMCSCN01 流尾后存在多余数据");
    }
    return frames;
}

// JSON 数值格式化：非有限值写为 null，其余采用 10 位有效数字避免破坏对齐精度。
inline std::string json_number(double value) {
    if (!std::isfinite(value)) {
        return "null";
    }
    std::ostringstream out;
    out << std::setprecision(10) << value;
    return out.str();
}

inline std::string json_percent(double numerator, double denominator) {
    if (!(denominator > 0.0)) {
        return "null";
    }
    return json_number(100.0 * numerator / denominator);
}

// 计算最近秩分位数；空数组返回 0。
inline double percentile(const std::vector<double> &values, double ratio) {
    if (values.empty()) {
        return 0.0;
    }
    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end());
    const double clamped = std::max(0.0, std::min(1.0, ratio));
    const size_t rank = static_cast<size_t>(std::ceil(clamped * sorted.size()));
    return sorted[std::max<size_t>(1, rank) - 1];
}

} // 命名空间 embodied_navigation::unified_map::motion_eval
