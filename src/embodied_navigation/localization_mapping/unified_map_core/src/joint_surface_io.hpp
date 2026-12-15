#pragma once

// 联合表面估计基准的私有 I/O 与伪 IMU 辅助：NPZ/NPY 解析、TUM 读写、参考轨迹插值与 Euler 一致伪 IMU 重构。
// 仅由 joint_surface_window.cpp 引用；不改变公共头与构建目标。
#include "embodied_navigation/unified_map_core/joint_surface_benchmark.hpp"
#include "embodied_navigation/unified_map_core/surface_observation.hpp"

#include "joint_surface_detail.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace embodied_navigation::unified_map::benchmark_detail {

using Clock = std::chrono::steady_clock;
inline constexpr double kGravityZ = -9.81;
inline constexpr size_t kLagCenterIndex = 3;
// 多模态流每帧参与关联/选点的静态点均匀抽样上限；与选点预算（dynamic_candidate_budget / 160）相互独立。
inline constexpr size_t kStreamCandidateCap = 2048;

inline double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

inline Eigen::Quaterniond normalized_quaternion(double x, double y, double z, double w, const char *context) {
    const double norm = std::sqrt(x * x + y * y + z * z + w * w);
    if (!std::isfinite(norm) || !(norm > 1e-9)) throw std::runtime_error(context);
    return Eigen::Quaterniond(w / norm, x / norm, y / norm, z / norm);
}

// 由位置序列与时间戳做中心差分求端点速度；端点用单边差分（夹取）。
inline std::vector<Eigen::Vector3d> central_velocities(const std::vector<Eigen::Vector3d> &positions,
                                                       const std::vector<int64_t> &stamps) {
    const size_t n = positions.size();
    std::vector<Eigen::Vector3d> velocities(n, Eigen::Vector3d::Zero());
    if (n < 2) return velocities;
    velocities[0] = (positions[1] - positions[0]) / (static_cast<double>(stamps[1] - stamps[0]) * 1e-9);
    velocities[n - 1] = (positions[n - 1] - positions[n - 2]) /
                        (static_cast<double>(stamps[n - 1] - stamps[n - 2]) * 1e-9);
    for (size_t i = 1; i + 1 < n; ++i) {
        velocities[i] = (positions[i + 1] - positions[i - 1]) /
                        (static_cast<double>(stamps[i + 1] - stamps[i - 1]) * 1e-9);
    }
    return velocities;
}

// 取 index 处最近的有效运动方向（速度范数 > min_speed），先向后向前扫描；全零速度时回退到 fallback。
inline Eigen::Vector3d nearest_forward(const std::vector<Eigen::Vector3d> &velocities, size_t index,
                                       const Eigen::Vector3d &fallback = Eigen::Vector3d::UnitX(),
                                       double min_speed = 1e-2) {
    const size_t n = velocities.size();
    for (size_t d = 0; d < n; ++d) {
        if (index + d < n && velocities[index + d].norm() > min_speed) {
            return velocities[index + d] / velocities[index + d].norm();
        }
        if (d > 0 && index >= d && velocities[index - d].norm() > min_speed) {
            return velocities[index - d] / velocities[index - d].norm();
        }
    }
    return fallback;
}

// 从 [0, count) 中等步长均匀取至多 cap 个互不重复的下标。
inline std::vector<size_t> uniform_indices(size_t count, size_t cap) {
    std::vector<size_t> indices;
    if (count == 0 || cap == 0) return indices;
    if (count <= cap) {
        indices.resize(count);
        std::iota(indices.begin(), indices.end(), static_cast<size_t>(0));
        return indices;
    }
    indices.reserve(cap);
    for (size_t i = 0; i < cap; ++i) indices.push_back((i * count) / cap);
    return indices;
}

// 线性插值分位数（与 numpy 默认 linear 口径一致）。
inline EigenPercentiles percentiles_of(std::vector<double> values) {
    EigenPercentiles out;
    if (values.empty()) return out;
    std::sort(values.begin(), values.end());
    const auto at = [&](double p) {
        const double pos = std::clamp(p, 0.0, 100.0) / 100.0 * static_cast<double>(values.size() - 1);
        const size_t lo = static_cast<size_t>(std::floor(pos));
        const size_t hi = std::min(values.size() - 1, lo + 1);
        const double frac = pos - static_cast<double>(lo);
        return values[lo] * (1.0 - frac) + values[hi] * frac;
    };
    out.p0 = values.front();
    out.p5 = at(5.0);
    out.p25 = at(25.0);
    out.p50 = at(50.0);
    out.p75 = at(75.0);
    out.p95 = at(95.0);
    out.p100 = values.back();
    return out;
}

inline double median_of(std::vector<double> values) { return percentiles_of(std::move(values)).p50; }

inline JointCovariance initial_prior_covariance() {
    JointTangent std;
    const std::array<Eigen::Vector3d, 5> blocks = {Eigen::Vector3d::Constant(0.02), Eigen::Vector3d::Constant(0.05),
                                                   Eigen::Vector3d::Constant(0.1), Eigen::Vector3d::Constant(1e-3),
                                                   Eigen::Vector3d::Constant(1e-3)};
    for (size_t i = 0; i < blocks.size(); ++i) std.segment<3>(static_cast<Eigen::Index>(3 * i)) = blocks[i];
    return std.array().square().matrix().asDiagonal();
}

struct TimedPose {
    int64_t stamp_ns = 0;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p = Eigen::Vector3d::Zero();
};

struct TrajSample {
    int64_t stamp_ns = 0;
    Eigen::Vector3d p = Eigen::Vector3d::Zero();
    Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
};

inline void push_traj(std::vector<TrajSample> &traj, int64_t stamp_ns, const JointNavState &state) {
    TrajSample sample;
    sample.stamp_ns = stamp_ns;
    sample.p = state.p;
    sample.q = Eigen::Quaterniond(state.R).normalized();
    traj.push_back(sample);
}

// 写出 TUM 轨迹：时间戳精确到纳秒（秒 + 9 位小数），位置与四元数 15 位有效数字，四元数顺序 xyzw。
inline void write_tum(const std::filesystem::path &path, const std::vector<TrajSample> &traj) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("无法写出轨迹文件: " + path.string());
    out << std::setprecision(15);
    for (const auto &sample : traj) {
        const int64_t seconds = sample.stamp_ns / 1000000000LL;
        const int64_t nanoseconds = sample.stamp_ns % 1000000000LL;
        out << seconds << '.' << std::setw(9) << std::setfill('0') << (nanoseconds < 0 ? -nanoseconds : nanoseconds)
            << std::setfill(' ') << ' ' << sample.p.x() << ' ' << sample.p.y() << ' ' << sample.p.z() << ' '
            << sample.q.x() << ' ' << sample.q.y() << ' ' << sample.q.z() << ' ' << sample.q.w() << '\n';
    }
    out.close();
    if (!out) throw std::runtime_error("写出轨迹文件失败: " + path.string());
}

// 参考轨迹：位置线性插值、姿态归一化四元数线性插值；按帧戳缓存位姿与中心差分归一化前向。
class ReferenceTrack {
  public:
    void load(const std::string &path) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("无法打开参考轨迹: " + path);
        std::string line;
        size_t line_number = 0;
        while (std::getline(in, line)) {
            ++line_number;
            if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
            std::istringstream stream(line);
            double t = 0.0, x = 0.0, y = 0.0, z = 0.0, qx = 0.0, qy = 0.0, qz = 0.0, qw = 0.0;
            if (!(stream >> t >> x >> y >> z >> qx >> qy >> qz >> qw)) {
                throw std::runtime_error("参考轨迹行格式非法（行 " + std::to_string(line_number) + "）");
            }
            std::string extra;
            if (stream >> extra) throw std::runtime_error("参考轨迹存在多余字段（行 " + std::to_string(line_number) + "）");
            if (!std::isfinite(t) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                throw std::runtime_error("参考轨迹位置或时间非有限（行 " + std::to_string(line_number) + "）");
            }
            if (!t_.empty() && !(t > t_.back())) throw std::runtime_error("参考轨迹时间戳非严格递增");
            const Eigen::Quaterniond q = normalized_quaternion(qx, qy, qz, qw, "参考轨迹四元数非法");
            t_.push_back(t);
            p_.push_back(Eigen::Vector3d(x, y, z));
            q_.push_back(q);
        }
        if (t_.empty()) throw std::runtime_error("参考轨迹为空: " + path);
    }

    // 在给定纳秒戳处插值；落在覆盖区间外返回 false。
    bool sample(int64_t stamp_ns, Eigen::Matrix3d &R, Eigen::Vector3d &p) const {
        if (t_.empty()) return false;
        const double t = static_cast<double>(stamp_ns) * 1e-9;
        if (t < t_.front() - 1e-9 || t > t_.back() + 1e-9) return false;
        const auto it = std::lower_bound(t_.begin(), t_.end(), t);
        if (it == t_.begin()) {
            R = q_.front().toRotationMatrix();
            p = p_.front();
            return true;
        }
        if (it == t_.end()) {
            R = q_.back().toRotationMatrix();
            p = p_.back();
            return true;
        }
        const size_t hi = static_cast<size_t>(it - t_.begin());
        const size_t lo = hi - 1;
        const double alpha = std::clamp((t - t_[lo]) / (t_[hi] - t_[lo]), 0.0, 1.0);
        p = p_[lo] * (1.0 - alpha) + p_[hi] * alpha;
        Eigen::Quaterniond q_hi = q_[hi];
        if (q_[lo].dot(q_hi) < 0.0) q_hi.coeffs() *= -1.0;
        Eigen::Quaterniond q(q_[lo].coeffs() * (1.0 - alpha) + q_hi.coeffs() * alpha);
        q.normalize();
        R = q.toRotationMatrix();
        return true;
    }

    // 按帧戳缓存参考位姿与归一化前向；中心差分、端点单边夹取，近零速度取最近有效运动方向。
    void set_frame_stamps(const std::vector<int64_t> &stamps) {
        frame_poses_.clear();
        frame_poses_.reserve(stamps.size());
        std::vector<Eigen::Vector3d> positions;
        positions.reserve(stamps.size());
        for (int64_t stamp : stamps) {
            TimedPose pose;
            pose.stamp_ns = stamp;
            if (!sample(stamp, pose.R, pose.p)) throw std::runtime_error("参考轨迹未覆盖帧时间戳");
            frame_poses_.push_back(pose);
            positions.push_back(pose.p);
        }
        const auto velocities = central_velocities(positions, stamps);
        frame_forwards_.clear();
        frame_forwards_.reserve(stamps.size());
        for (size_t i = 0; i < stamps.size(); ++i) frame_forwards_.push_back(nearest_forward(velocities, i));
    }

    [[nodiscard]] const TimedPose &frame_pose(size_t index) const { return frame_poses_.at(index); }
    [[nodiscard]] Eigen::Vector3d forward_at(size_t index) const { return frame_forwards_.at(index); }

  private:
    std::vector<double> t_;
    std::vector<Eigen::Vector3d> p_;
    std::vector<Eigen::Quaterniond> q_;
    std::vector<TimedPose> frame_poses_;
    std::vector<Eigen::Vector3d> frame_forwards_;
};

// Euler 一致伪 IMU 运动序列：v0=(p1-p0)/dt0；a_W,k=2(p_k-p_{k-1}-v_{k-1}dt_k)/dt_k²；v_k=v_{k-1}+a_W,k dt_k。
// 说明：真实 .umcobs 无 200Hz 原始 IMU，本序列由帧间位姿离线重构（10Hz 帧间运动频率边界）；仅理想恒加速度积分从各段锚点出发时满足端点位置约束。
struct PseudoMotion {
    std::vector<Eigen::Vector3d> velocities;
    std::vector<Eigen::Vector3d> omega;
    std::vector<Eigen::Vector3d> accel_W;
    std::vector<double> dt;
};

inline PseudoMotion build_pseudo_motion(const std::vector<TimedPose> &poses, const std::vector<int64_t> &stamps,
                                        bool stable_velocity = false) {
    const size_t n = poses.size();
    if (stamps.size() != n) throw std::invalid_argument("位姿与时间戳数量不一致");
    PseudoMotion motion;
    motion.velocities.assign(n, Eigen::Vector3d::Zero());
    motion.omega.assign(n, Eigen::Vector3d::Zero());
    motion.accel_W.assign(n, Eigen::Vector3d::Zero());
    motion.dt.assign(n, 0.0);
    if (n < 2) return motion;
    const auto interval_s = [&](size_t k) {
        if (!(stamps[k] > stamps[k - 1])) throw std::invalid_argument("伪 IMU 序列时间戳非严格递增");
        const double seconds = static_cast<double>(stamps[k] - stamps[k - 1]) * 1e-9;
        if (!(seconds > 0.0) || !std::isfinite(seconds)) throw std::invalid_argument("伪 IMU 序列区间时长非法");
        return seconds;
    };
    motion.dt[1] = interval_s(1);
    if (!stable_velocity) {
        // 默认欧拉递推：帧间隔大（Corridor02 约 1.2s）时速度/加速度自洽且噪声小。
        motion.velocities[0] = (poses[1].p - poses[0].p) / motion.dt[1];
        for (size_t k = 1; k < n; ++k) {
            if (k > 1) motion.dt[k] = interval_s(k);
            const double dt = motion.dt[k];
            const Eigen::Vector3d accel =
                2.0 * (poses[k].p - poses[k - 1].p - motion.velocities[k - 1] * dt) / (dt * dt);
            motion.accel_W[k] = accel;
            motion.velocities[k] = motion.velocities[k - 1] + accel * dt;
            motion.omega[k] = so3_log(poses[k - 1].R.transpose() * poses[k].R) / dt;
        }
        return motion;
    }
    // 高速率流（Dynamic01 约 10Hz）：速度取中心差分（端点单边），逐区间欧拉一致加速度配合 v_{k-1}
    // 满足单段理想位置约束，末速未必等于下一帧中心差分速度；可避免递推放大位置噪声。
    for (size_t k = 2; k < n; ++k) motion.dt[k] = interval_s(k);
    std::vector<Eigen::Vector3d> positions;
    positions.reserve(n);
    for (const auto &pose : poses) positions.push_back(pose.p);
    motion.velocities = central_velocities(positions, stamps);
    for (size_t k = 1; k < n; ++k) {
        const double dt = motion.dt[k];
        motion.accel_W[k] = 2.0 * (poses[k].p - poses[k - 1].p - motion.velocities[k - 1] * dt) / (dt * dt);
        motion.omega[k] = so3_log(poses[k - 1].R.transpose() * poses[k].R) / dt;
    }
    return motion;
}

// 由相邻帧位姿、区间世界系加速度与重力构造伪 IMU 区间：常数角速度与常数世界加速度，10 个子样本覆盖 [t0,t1]。
inline InertialInterval inertial_interval_between(const TimedPose &prev, const TimedPose &cur,
                                                 const Eigen::Vector3d &accel_W,
                                                 const Eigen::Vector3d &gravity) {
    if (!(cur.stamp_ns > prev.stamp_ns)) throw std::invalid_argument("伪 IMU 区间时间戳非递增");
    const int64_t dt_ns = cur.stamp_ns - prev.stamp_ns;
    const double dt = static_cast<double>(dt_ns) * 1e-9;
    if (!(dt > 0.0) || !std::isfinite(dt) || !prev.R.allFinite() || !cur.R.allFinite() ||
        !accel_W.allFinite() || !gravity.allFinite()) {
        throw std::invalid_argument("伪 IMU 区间输入非法");
    }
    const Eigen::Vector3d omega = so3_log(prev.R.transpose() * cur.R) / dt;
    const size_t intervals = std::min<size_t>(9, static_cast<size_t>(dt_ns));
    std::vector<ImuReading> samples;
    samples.reserve(intervals + 1);
    for (size_t k = 0; k <= intervals; ++k) {
        int64_t stamp = cur.stamp_ns;
        if (k < intervals) {
            stamp = prev.stamp_ns + static_cast<int64_t>(std::llround(static_cast<long double>(dt_ns) *
                                                                     static_cast<long double>(k) /
                                                                     static_cast<long double>(intervals)));
        }
        if (k > 0 && stamp <= samples.back().stamp_ns) stamp = samples.back().stamp_ns + 1;
        const double tau = static_cast<double>(stamp - prev.stamp_ns) * 1e-9;
        const Eigen::Matrix3d R_tau = prev.R * so3_exp(omega * tau);
        ImuReading reading;
        reading.stamp_ns = stamp;
        reading.gyro = omega;
        reading.accel = R_tau.transpose() * (accel_W - gravity);
        samples.push_back(reading);
    }
    return InertialInterval(samples, InertialState{});
}

// 伪 IMU 的静止假设观测：陀螺取帧间相对旋转/dt，比力取 10 个子样本平均，无底盘指令。
inline StationaryObservation stationary_observation_between(const TimedPose &prev, const TimedPose &cur,
                                                           const Eigen::Vector3d &accel_W,
                                                           const Eigen::Vector3d &gravity) {
    const double dt = static_cast<double>(cur.stamp_ns - prev.stamp_ns) * 1e-9;
    const Eigen::Vector3d omega = so3_log(prev.R.transpose() * cur.R) / dt;
    constexpr size_t kSamples = 10;
    Eigen::Vector3d mean_force = Eigen::Vector3d::Zero();
    for (size_t s = 0; s < kSamples; ++s) {
        const double tau = dt * static_cast<double>(s) / static_cast<double>(kSamples - 1);
        const Eigen::Matrix3d R_tau = prev.R * so3_exp(omega * tau);
        mean_force += R_tau.transpose() * (accel_W - gravity);
    }
    mean_force /= static_cast<double>(kSamples);
    StationaryObservation obs;
    obs.gyro_debiased_rads = omega;
    obs.specific_force_debiased_mps2 = mean_force;
    obs.cmd_vel_mps = Eigen::Vector3d::Zero();
    obs.has_cmd_vel = false;
    obs.lv_observable = true;
    obs.lv_rel_shift_m = (cur.p - prev.p).norm();
    obs.visual_parallax_px = 0.0;
    return obs;
}

// 写图点相对参考位置的逐帧 RMS（米）；状态 T 作用于局部点 p_I 后与参考位姿 T_ref 比较。
inline double distortion_rms_m(const JointNavState &state, const Eigen::Matrix3d &R_ref,
                               const Eigen::Vector3d &p_ref, const std::vector<Eigen::Vector3d> &points) {
    if (points.empty()) return 0.0;
    double sum_sq = 0.0;
    for (const auto &point_I : points) {
        const Eigen::Vector3d estimated = state.R * point_I + state.p;
        const Eigen::Vector3d reference = R_ref * point_I + p_ref;
        sum_sq += (estimated - reference).squaredNorm();
    }
    return std::sqrt(sum_sq / static_cast<double>(points.size()));
}

// ---- NPZ（ZIP_STORED 未压缩）与 NPY 解析：C++ 无 zlib，只接受本地文件头中直接给出尺寸的 STORED 条目 ----
inline uint16_t read_u16(const uint8_t *data, size_t offset) {
    return static_cast<uint16_t>(static_cast<uint16_t>(data[offset]) |
                                 (static_cast<uint16_t>(data[offset + 1]) << 8));
}
inline uint32_t read_u32(const uint8_t *data, size_t offset) {
    return static_cast<uint32_t>(data[offset]) | (static_cast<uint32_t>(data[offset + 1]) << 8) |
           (static_cast<uint32_t>(data[offset + 2]) << 16) | (static_cast<uint32_t>(data[offset + 3]) << 24);
}
inline uint64_t read_u64(const uint8_t *data, size_t offset) {
    uint64_t value = 0;
    for (int i = 7; i >= 0; --i) value = (value << 8) | static_cast<uint64_t>(data[offset + i]);
    return value;
}

// NPY 数组视图：仅支持小端 <i8/<i4/<f8/<f4 的 C-order 数组。
struct NpyView {
    bool floating = false;
    size_t elem_size = 0;
    std::vector<size_t> shape;
    const uint8_t *payload = nullptr;
    size_t count = 0;

    [[nodiscard]] double at_double(size_t i) const {
        if (floating && elem_size == 4) {
            const uint32_t bits = read_u32(payload, i * 4);
            float value = 0.0F;
            std::memcpy(&value, &bits, sizeof(value));
            return static_cast<double>(value);
        }
        if (floating && elem_size == 8) {
            const uint64_t bits = read_u64(payload, i * 8);
            double value = 0.0;
            std::memcpy(&value, &bits, sizeof(value));
            return value;
        }
        return static_cast<double>(at_int(i));
    }
    [[nodiscard]] int64_t at_int(size_t i) const {
        if (floating) throw std::runtime_error("期望整数数组但读到浮点数组");
        if (elem_size == 4) {
            const uint32_t bits = read_u32(payload, i * 4);
            int32_t value = 0;
            std::memcpy(&value, &bits, sizeof(value));
            return value;
        }
        const uint64_t bits = read_u64(payload, i * 8);
        int64_t value = 0;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
};

inline NpyView parse_npy(const uint8_t *data, size_t size, const std::string &name) {
    if (size < 10 || data[0] != 0x93 || std::memcmp(data + 1, "NUMPY", 5) != 0) {
        throw std::runtime_error("NPY 魔数非法: " + name);
    }
    size_t header_len = 0;
    size_t header_start = 0;
    if (data[6] == 1) {
        header_len = read_u16(data, 8);
        header_start = 10;
    } else if (data[6] == 2) {
        if (size < 12) throw std::runtime_error("NPY 头截断: " + name);
        header_len = read_u32(data, 8);
        header_start = 12;
    } else {
        throw std::runtime_error("不支持的 NPY 版本: " + name);
    }
    if (header_start + header_len > size) throw std::runtime_error("NPY 头越界: " + name);
    const std::string header(reinterpret_cast<const char *>(data + header_start), header_len);
    size_t pos = header.find("descr");
    if (pos == std::string::npos) throw std::runtime_error("NPY 头缺少 descr: " + name);
    pos = header.find(':', pos);
    if (pos == std::string::npos) throw std::runtime_error("NPY descr 格式非法: " + name);
    size_t quote_pos = pos + 1;
    // ASCII 39 为单引号、34 为双引号；numpy 默认用单引号，兼容双引号写法。
    while (quote_pos < header.size() && header[quote_pos] != 39 && header[quote_pos] != 34) ++quote_pos;
    if (quote_pos >= header.size()) throw std::runtime_error("NPY descr 格式非法: " + name);
    const char quote = header[quote_pos];
    const size_t quote_end = header.find(quote, quote_pos + 1);
    if (quote_end == std::string::npos) throw std::runtime_error("NPY descr 未闭合: " + name);
    const std::string descr = header.substr(quote_pos + 1, quote_end - quote_pos - 1);
    if (descr.size() != 3 || descr[0] != '<' || (descr[1] != 'i' && descr[1] != 'f') ||
        (descr[2] != '4' && descr[2] != '8')) {
        throw std::runtime_error("仅支持小端 <i8/<i4/<f8/<f4 NPY 数组: " + name);
    }
    pos = header.find("fortran_order");
    if (pos == std::string::npos) throw std::runtime_error("NPY 头缺少 fortran_order: " + name);
    pos = header.find(':', pos);
    if (pos == std::string::npos) throw std::runtime_error("NPY fortran_order 格式非法: " + name);
    pos = header.find_first_not_of(" \t", pos + 1);
    if (pos == std::string::npos || header.compare(pos, 4, "True") == 0) {
        throw std::runtime_error("仅支持 C-order NPY 数组: " + name);
    }
    pos = header.find("shape");
    if (pos == std::string::npos) throw std::runtime_error("NPY 头缺少 shape: " + name);
    const size_t open = header.find('(', pos);
    const size_t close = open == std::string::npos ? std::string::npos : header.find(')', open);
    if (open == std::string::npos || close == std::string::npos) throw std::runtime_error("NPY shape 格式非法: " + name);
    std::vector<size_t> shape;
    size_t value = 0;
    bool has_digit = false;
    for (size_t i = open + 1; i < close; ++i) {
        const char c = header[i];
        if (c >= '0' && c <= '9') {
            value = value * 10 + static_cast<size_t>(c - '0');
            has_digit = true;
        } else if (has_digit) {
            shape.push_back(value);
            value = 0;
            has_digit = false;
        }
    }
    if (has_digit) shape.push_back(value);
    NpyView view;
    view.floating = descr[1] == 'f';
    view.elem_size = descr[2] == '8' ? 8 : 4;
    view.shape = std::move(shape);
    view.count = 1;
    for (size_t dim : view.shape) view.count *= dim;
    view.payload = data + header_start + header_len;
    if (size - header_start - header_len != view.count * view.elem_size) {
        throw std::runtime_error("NPY 数据长度与 shape 不一致: " + name);
    }
    return view;
}

struct CorridorData {
    std::vector<int64_t> stamps_ns;
    std::vector<TimedPose> poses;
    std::vector<Eigen::Vector3d> points;
    std::vector<size_t> lengths;
    std::vector<size_t> point_offsets;
};

// 读取 ZIP_STORED 格式的 Corridor02 npz：严格校验本地文件头、形状、类型、有限值与 lengths 总和。
inline CorridorData load_corridor_npz(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("无法打开走廊 npz: " + path);
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::unordered_map<std::string, std::pair<const uint8_t *, size_t>> entries;
    size_t pos = 0;
    while (pos + 30 <= bytes.size()) {
        const uint32_t signature = read_u32(bytes.data(), pos);
        if (signature != 0x04034b50u) {
            if (signature == 0x02014b50u || signature == 0x06054b50u) break;
            throw std::runtime_error("npz 本地文件头损坏: " + path);
        }
        const uint16_t flags = read_u16(bytes.data(), pos + 6);
        const uint16_t method = read_u16(bytes.data(), pos + 8);
        uint64_t compressed_size = read_u32(bytes.data(), pos + 18);
        uint64_t uncompressed_size = read_u32(bytes.data(), pos + 22);
        const uint16_t name_length = read_u16(bytes.data(), pos + 26);
        const uint16_t extra_length = read_u16(bytes.data(), pos + 28);
        if (method != 0) throw std::runtime_error("npz 含压缩条目，需使用 ZIP_STORED 未压缩副本: " + path);
        const size_t name_pos = pos + 30;
        const size_t extra_pos = name_pos + name_length;
        if (extra_pos + extra_length > bytes.size()) throw std::runtime_error("npz 本地头越界: " + path);
        // numpy 的 np.savez 即使条目很小也常写 ZIP64 扩展字段（本地头尺寸为 0xFFFFFFFF），需从 0x0001 扩展读取真实尺寸。
        if (compressed_size == 0xFFFFFFFFULL || uncompressed_size == 0xFFFFFFFFULL) {
            bool found_zip64 = false;
            size_t cursor = extra_pos;
            const size_t extra_end = extra_pos + extra_length;
            while (cursor + 4 <= extra_end) {
                const uint16_t field_id = read_u16(bytes.data(), cursor);
                const uint16_t field_size = read_u16(bytes.data(), cursor + 2);
                cursor += 4;
                if (cursor + field_size > extra_end) throw std::runtime_error("npz 扩展字段越界: " + path);
                if (field_id == 0x0001 && field_size >= 16) {
                    uncompressed_size = read_u64(bytes.data(), cursor);
                    compressed_size = read_u64(bytes.data(), cursor + 8);
                    found_zip64 = true;
                    break;
                }
                cursor += field_size;
            }
            if (!found_zip64) throw std::runtime_error("npz ZIP64 尺寸缺失: " + path);
        }
        if ((flags & 0x08u) != 0 || compressed_size != uncompressed_size) {
            throw std::runtime_error("npz 条目尺寸未在本地文件头给出: " + path);
        }
        const size_t data_pos = extra_pos + extra_length;
        if (name_length == 0 || data_pos + compressed_size > bytes.size()) {
            throw std::runtime_error("npz 条目越界: " + path);
        }
        entries[std::string(reinterpret_cast<const char *>(bytes.data() + name_pos), name_length)] =
            {bytes.data() + data_pos, static_cast<size_t>(compressed_size)};
        pos = data_pos + static_cast<size_t>(compressed_size);
    }
    const auto entry = [&](const std::string &name) {
        const auto it = entries.find(name);
        if (it == entries.end()) throw std::runtime_error("npz 缺少数组 " + name + ": " + path);
        return parse_npy(it->second.first, it->second.second, name);
    };
    CorridorData data;
    const NpyView stamps_view = entry("stamps_ns.npy");
    if (stamps_view.shape.size() != 1 || stamps_view.floating) {
        throw std::runtime_error("stamps_ns 须为一维整数数组");
    }
    const size_t frames = stamps_view.shape[0];
    data.stamps_ns.resize(frames);
    for (size_t i = 0; i < frames; ++i) {
        data.stamps_ns[i] = stamps_view.at_int(i);
        if (i > 0 && !(data.stamps_ns[i] > data.stamps_ns[i - 1])) {
            throw std::runtime_error("npz 时间戳非严格递增");
        }
    }
    const NpyView poses_view = entry("poses_pq.npy");
    if (!poses_view.floating || poses_view.shape.size() != 2 || poses_view.shape[0] != frames ||
        poses_view.shape[1] != 7) {
        throw std::runtime_error("poses_pq 须为 (N,7) 浮点数组");
    }
    data.poses.resize(frames);
    for (size_t i = 0; i < frames; ++i) {
        const size_t base = i * 7;
        const Eigen::Vector3d p(poses_view.at_double(base), poses_view.at_double(base + 1),
                                poses_view.at_double(base + 2));
        const Eigen::Quaterniond q = normalized_quaternion(
            poses_view.at_double(base + 3), poses_view.at_double(base + 4), poses_view.at_double(base + 5),
            poses_view.at_double(base + 6), "poses_pq 四元数非法");
        if (!p.allFinite()) throw std::runtime_error("poses_pq 含非有限位置");
        data.poses[i].stamp_ns = data.stamps_ns[i];
        data.poses[i].R = q.toRotationMatrix();
        data.poses[i].p = p;
    }
    const NpyView points_view = entry("points_flat.npy");
    if (!points_view.floating || points_view.shape.size() != 2 || points_view.shape[1] != 3) {
        throw std::runtime_error("points_flat 须为 (M,3) 浮点数组");
    }
    const size_t point_count = points_view.shape[0];
    data.points.resize(point_count);
    for (size_t i = 0; i < point_count; ++i) {
        const size_t base = i * 3;
        const Eigen::Vector3d point(points_view.at_double(base), points_view.at_double(base + 1),
                                    points_view.at_double(base + 2));
        if (!point.allFinite()) throw std::runtime_error("points_flat 含非有限点");
        data.points[i] = point;
    }
    const NpyView lengths_view = entry("lengths.npy");
    if (lengths_view.floating || lengths_view.shape.size() != 1 || lengths_view.shape[0] != frames) {
        throw std::runtime_error("lengths 须为长度 N 的整数数组");
    }
    data.lengths.resize(frames);
    data.point_offsets.resize(frames);
    size_t offset = 0;
    for (size_t i = 0; i < frames; ++i) {
        const int64_t length = lengths_view.at_int(i);
        if (length < 0) throw std::runtime_error("lengths 含负值");
        data.lengths[i] = static_cast<size_t>(length);
        data.point_offsets[i] = offset;
        offset += data.lengths[i];
        if (offset > point_count) throw std::runtime_error("lengths 总和超过 points_flat 行数");
    }
    if (offset != point_count) throw std::runtime_error("lengths 总和与 points_flat 行数不一致");
    return data;
}

// ---- 观测、视觉路标与多模态流帧准备 ----

LidarSurfaceObservation surface_observation(const Eigen::Vector3d &point_I, const JointSurfacePlane &plane) {
    LidarSurfaceObservation obs;
    obs.surface_id = plane.surface_id;
    obs.point_I = point_I;
    obs.normal_W = plane.normal_W;
    obs.center_W = plane.center_W;
    obs.point_var_m2 = 9e-4;
    obs.surface_proj_var_m2 = plane.surface_proj_var_m2;
    obs.model_var_m2 = 4e-4;
    return obs;
}

// 纯几何 LiDAR 候选（q=1）：供走廊可观测性诊断，R_i 不乘 trust 权重。
std::vector<LidarCandidate> build_geometry_candidates(const JointNavState &state,
                                                      const std::vector<LidarSurfaceObservation> &observations) {
    std::vector<LidarCandidate> candidates;
    candidates.reserve(observations.size());
    for (const auto &obs : observations) {
        LidarCandidate candidate;
        candidate.surface_id = obs.surface_id;
        candidate.jacobian = lidar_pose_jacobian(state, obs);
        candidate.residual_m = evaluate_lidar_residual(state, obs);
        candidate.point_var_m2 = obs.point_var_m2;
        candidate.surface_proj_var_m2 = obs.surface_proj_var_m2;
        candidate.model_var_m2 = obs.model_var_m2;
        if (candidate.jacobian.allFinite() && std::isfinite(candidate.residual_m)) {
            candidates.push_back(candidate);
        }
    }
    return candidates;
}

// 视觉点重绑定到另一表面后必须使用新参考块，两个协议编号均保留完整 64 位。
using VisualKey = std::pair<uint64_t, uint64_t>; // 表面编号、视觉点编号

// 视觉路标：首次观测的 8x8 像素锚定世界点与参考灰度。
struct VisualLandmark {
    size_t first_frame_index = 0;
    Eigen::Vector3d center_W = Eigen::Vector3d::Zero();
    std::array<Eigen::Vector3d, kJointVisualPatchPixels> reference_points_W{};
    std::array<float, kJointVisualPatchPixels> reference_intensity{};
};

using LandmarkSet = std::map<VisualKey, VisualLandmark>;

// 用图块自带的平面与前端相机位姿做 8x8 射线求交，避免依赖激光地图的覆盖率。
bool build_visual_landmark(const VisualPatchObservation &first, const TimedPose &ref_pose,
                           const Eigen::Isometry3d &T_I_C, VisualLandmark &out) {
    if (!(first.fx > 1.0) || !(first.fy > 1.0) || !std::isfinite(first.cx) || !std::isfinite(first.cy) ||
        !first.uv_px.allFinite() || !first.point_W.allFinite() || !first.normal_W.allFinite()) {
        return false;
    }
    const double normal_norm = first.normal_W.norm();
    if (!(normal_norm > 0.5)) return false;
    const Eigen::Vector3d normal_W = first.normal_W / normal_norm;
    const double plane_offset = normal_W.dot(first.point_W);
    // 用首次观测的前端位姿构造相机位姿 T_W_C = T_W_I * T_CI^{-1}。
    const Eigen::Matrix3d R_W_C = ref_pose.R * T_I_C.linear();
    const Eigen::Vector3d camera_W = ref_pose.p + ref_pose.R * T_I_C.translation();
    const Eigen::Vector3d nan_point = Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
    const float nan_intensity = std::numeric_limits<float>::quiet_NaN();
    size_t valid = 0;
    for (int py = 0; py < 8; ++py) {
        for (int px = 0; px < 8; ++px) {
            const size_t k = static_cast<size_t>(py * 8 + px);
            const double u = first.uv_px.x() + static_cast<double>(px) - 3.5;
            const double v = first.uv_px.y() + static_cast<double>(py) - 3.5;
            const Eigen::Vector3d ray_C((u - first.cx) / first.fx, (v - first.cy) / first.fy, 1.0);
            const Eigen::Vector3d direction_W = R_W_C * ray_C;
            const double denominator = normal_W.dot(direction_W);
            double distance = 0.0;
            if (std::abs(denominator) > 0.15) {
                distance = (plane_offset - normal_W.dot(camera_W)) / denominator;
            }
            if (std::abs(denominator) > 0.15 && std::isfinite(distance) && distance >= 0.2 && distance <= 15.0) {
                const Eigen::Vector3d point_W = camera_W + distance * direction_W;
                if (point_W.allFinite()) {
                    out.reference_points_W[k] = point_W;
                    out.reference_intensity[k] = first.ref_patch[k];
                    ++valid;
                    continue;
                }
            }
            out.reference_points_W[k] = nan_point;
            out.reference_intensity[k] = nan_intensity;
        }
    }
    if (valid < 48) return false;
    // 选点原语以 reference_points_W[0] 有限作为质量门；若首像素无效则与首个有效像素交换点与灰度，保持点-灰度配对。
    if (!out.reference_points_W[0].allFinite()) {
        for (size_t k = 1; k < kJointVisualPatchPixels; ++k) {
            if (out.reference_points_W[k].allFinite()) {
                std::swap(out.reference_points_W[0], out.reference_points_W[k]);
                std::swap(out.reference_intensity[0], out.reference_intensity[k]);
                break;
            }
        }
    }
    const size_t center_indices[4] = {27, 28, 35, 36};
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    size_t center_count = 0;
    for (size_t index : center_indices) {
        if (out.reference_points_W[index].allFinite()) {
            center += out.reference_points_W[index];
            ++center_count;
        }
    }
    if (center_count == 0) {
        for (size_t k = 0; k < kJointVisualPatchPixels; ++k) {
            if (out.reference_points_W[k].allFinite()) {
                center += out.reference_points_W[k];
                ++center_count;
            }
        }
    }
    if (center_count == 0) return false;
    out.center_W = center / static_cast<double>(center_count);
    return true;
}

struct StreamFramePrepared {
    JointFrameObservations observations;
    JointFrameCamera camera;
    std::vector<Eigen::Vector3d> static_points;
    size_t masked = 0;
    size_t unmasked = 0;
};

// 多模态流单帧准备：共享 trust 更新（每 sid 每帧一次，动态优先）→ 静态候选关联参考地图 → 视觉块因果配对。
StreamFramePrepared prepare_stream_frame(const ObservationFrameRecord &frame, const TimedPose &ref_pose,
                                         const JointPlaneMap &map, const LandmarkSet &landmarks, size_t frame_index,
                                         const Eigen::Matrix3d &R_CI, const Eigen::Vector3d &t_CI,
                                         const Eigen::Vector3d *mask_forward, double mask_threshold,
                                         StaticTrustTable &trust, std::vector<uint64_t> &new_retracted) {
    StreamFramePrepared out;
    out.observations.calibration_revision = frame.calibration_revision;
    out.observations.map_lidar_admitted = frame.map_lidar_admitted;
    std::unordered_map<uint64_t, bool> sid_dynamic;
    // 同一体素可容纳多个表面槽位，抽样保留输入点的原始编号，坐标仅用于几何计算。
    std::vector<uint64_t> static_ids;
    static_ids.reserve(frame.lidar_points.size());
    out.static_points.reserve(frame.lidar_points.size());
    for (const auto &point : frame.lidar_points) {
        if (!is_valid_surface_id(point.surface_id)) continue;
        const auto inserted = sid_dynamic.emplace(point.surface_id, !point.is_static);
        if (!inserted.second && !point.is_static) inserted.first->second = true;
        if (point.is_static) {
            static_ids.push_back(point.surface_id);
            out.static_points.push_back(point.point_I);
        }
    }
    new_retracted.clear();
    for (const auto &[sid, has_dynamic] : sid_dynamic) {
        if (trust.observe(sid, !has_dynamic)) new_retracted.push_back(sid);
    }
    const std::vector<size_t> sample = uniform_indices(out.static_points.size(), kStreamCandidateCap);
    out.observations.lidar.reserve(sample.size());
    for (size_t index : sample) {
        const Eigen::Vector3d point_I = out.static_points[index];
        const JointSurfacePlane *plane = map.find(static_ids[index]);
        if (plane == nullptr) continue;
        if (mask_forward != nullptr) {
            const double along_forward = plane->normal_W.dot(*mask_forward);
            if (std::abs(along_forward) > mask_threshold) {
                ++out.masked;
                continue;
            }
            ++out.unmasked;
            // 受控纯走廊几何：将剩余平面法向投影到垂直前向子空间（n' = n - (n·fwd) fwd）并单位化，
            // 同时把平面中心改为参考位姿下的候选点 p_W（过该点、法向 n' 的平面），使参考位姿处残差恒为 0、
            // 前向平移雅可比列严格为 0；由此在室内非走廊序列上无偏地构造前向不可观退化几何。
            const Eigen::Vector3d projected = plane->normal_W - along_forward * (*mask_forward);
            if (projected.norm() < 0.2) continue;
            const Eigen::Vector3d projected_normal = projected.normalized();
            LidarSurfaceObservation obs = surface_observation(point_I, *plane);
            obs.normal_W = projected_normal;
            obs.center_W = ref_pose.R * point_I + ref_pose.p;
            out.observations.lidar.push_back(obs);
            continue;
        }
        out.observations.lidar.push_back(surface_observation(point_I, *plane));
    }
    out.camera.valid = true;
    out.camera.fx = frame.fx;
    out.camera.fy = frame.fy;
    out.camera.cx = frame.cx;
    out.camera.cy = frame.cy;
    out.camera.R_CI = R_CI;
    out.camera.t_CI = t_CI;
    out.camera.image = &frame.heldout_gray_image;
    std::set<VisualKey> seen;
    for (const auto &patch : frame.visual_patches) {
        const VisualKey key{patch.surface_id, patch.visual_point_id};
        const auto found = landmarks.find(key);
        if (found == landmarks.end()) continue;
        const VisualLandmark &landmark = found->second;
        // 仅使用首次出现帧早于当前帧的参考块，保持因果可用。
        if (landmark.first_frame_index >= frame_index) continue;
        if (!seen.insert(key).second) continue;
        VisualPhotometricObservation obs;
        obs.surface_id = patch.surface_id;
        obs.visual_point_id = patch.visual_point_id;
        obs.reference_points_W = landmark.reference_points_W;
        obs.reference_intensity = landmark.reference_intensity;
        obs.center_W = landmark.center_W;
        obs.observed_uv = patch.uv_px;
        obs.observed_grad_uv = patch.grad_uv;
        obs.intensity_sigma = patch.intensity_sigma;
        obs.observed_patch = patch.ref_patch;
        out.observations.visual.push_back(obs);
    }
    return out;
}


void fill_summary(GroupTrajectorySummary &out, double ate_sq, size_t ate_count, double distortion_sum,
                  size_t distortion_frames, const std::string &traj_file, const std::string &lag_file) {
    out.matched_reference = ate_count;
    out.raw_ate_3d_rmse_mm =
        ate_count > 0 ? std::sqrt(ate_sq / static_cast<double>(ate_count)) * 1000.0 : 0.0;
    out.map_distortion_vs_reference_mm =
        distortion_frames > 0 ? distortion_sum / static_cast<double>(distortion_frames) * 1000.0 : 0.0;
    out.per_frame_ms =
        out.frames_processed > 0 ? out.elapsed_ms / static_cast<double>(out.frames_processed) : 0.0;
    out.trajectory_file = traj_file;
    out.lag_trajectory_file = lag_file;
}
} // 命名空间 embodied_navigation::unified_map::benchmark_detail
