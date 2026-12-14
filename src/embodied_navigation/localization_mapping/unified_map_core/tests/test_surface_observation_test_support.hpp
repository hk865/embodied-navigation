#pragma once

#include "embodied_navigation/unified_map_core/surface_observation.hpp"

#include <Eigen/Geometry>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace umc_test {

using Vec = Eigen::Vector3d;
using Vec2 = Eigen::Vector2d;

// 断言为真，否则抛出带说明的异常由测试入口统一转为非零退出码。
inline void require(bool passed, const std::string &message) {
    if (!passed) {
        throw std::runtime_error(message);
    }
}

// 断言浮点误差不超过容差。
inline void require_near(double actual, double expected, double tolerance, const std::string &message) {
    require(std::abs(actual - expected) <= tolerance, message);
}

// 断言调用抛出指定异常类型。
template <typename Exception, typename Function>
inline void require_throws(Function &&function, const std::string &message) {
    bool caught = false;
    try {
        function();
    } catch (const Exception &) {
        caught = true;
    }
    require(caught, message);
}

// 生成进程隔离的临时文件路径，避免并行测试互相覆盖。
inline std::string temp_path(const std::string &tag, const std::string &name) {
    static const std::string prefix = []() {
        std::random_device rd;
        return "umc_obs_" + std::to_string(rd()) + "_" + std::to_string(rd()) + "_";
    }();
    return (std::filesystem::temp_directory_path() / (prefix + tag + "_" + name)).string();
}

// 读取文件的全部字节内容。
inline std::vector<char> read_bytes(const std::string &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("无法读取临时文件");
    }
    return std::vector<char>(std::istreambuf_iterator<char>(input),
                             std::istreambuf_iterator<char>());
}

// 将字节内容原子覆盖写入文件。
inline void write_bytes(const std::string &path, const std::vector<char> &bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("无法写入临时文件");
    }
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!output) {
        throw std::runtime_error("写入临时文件失败");
    }
}

// 按测试可执行文件位置定位同构建目录下的评测二进制。
inline std::filesystem::path eval_binary_path(const std::string &argv0) {
    const auto self = std::filesystem::absolute(argv0);
    return self.parent_path() / "eval_surface_prediction";
}

// 执行 shell 命令并返回退出码；仅用于测试真实 CLI 行为。
inline int run_shell(const std::string &command) {
    return std::system(command.c_str());
}

// 构造只含静态平面点与指定表面编号的观测帧。
inline embodied_navigation::unified_map::ObservationFrameRecord make_plane_frame(
    uint64_t keyframe_id, int64_t stamp_ns, const std::vector<Vec> &points, uint64_t surface_id,
    bool map_lidar_admitted = true, uint64_t calibration_revision = 1) {
    embodied_navigation::unified_map::ObservationFrameRecord frame;
    frame.scan_seq = keyframe_id;
    frame.keyframe_id = keyframe_id;
    frame.stamp_ns = stamp_ns;
    frame.T_W_I = Eigen::Isometry3d::Identity();
    frame.map_lidar_admitted = map_lidar_admitted;
    frame.calibration_revision = calibration_revision;
    for (const auto &point : points) {
        embodied_navigation::unified_map::ObservationFrameRecord::LidarPointObs observation;
        observation.surface_id = surface_id;
        observation.point_I = point;
        observation.point_W = point;
        observation.is_static = true;
        frame.lidar_points.push_back(observation);
    }
    return frame;
}

} // 命名空间 umc_test
