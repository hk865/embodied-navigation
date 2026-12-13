#pragma once

#include "stationary_imu_initialization.h"
#include <Eigen/Geometry>
#include <cstdint>
#include <deque>

namespace live_frontend {

struct Command {
    int64_t stamp_ns;
    Eigen::Vector3d twist;
};

// Twist 无源时间戳，按 ROS 接收时间与扫描结束时间因果配对，避免积压帧套用未来指令。
class CommandHistory {
    std::deque<Command> samples_;

  public:
    void push(const Command &sample) {
        if (!samples_.empty() && sample.stamp_ns < samples_.back().stamp_ns) samples_.clear();
        samples_.push_back(sample);
        if (samples_.size() > 128) samples_.pop_front();
    }

    bool at(int64_t stamp_ns, Eigen::Vector3d &twist) const {
        for (auto it = samples_.rbegin(); it != samples_.rend(); ++it) {
            if (it->stamp_ns > stamp_ns) continue;
            twist = it->twist;
            return stamp_ns - it->stamp_ns <= 300000000 && twist.allFinite();
        }
        return false;
    }
};

class ControlConsistency {
    int64_t previous_ns_ = -1, divergence_ns_ = -1;
    Eigen::Vector3d expected_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d previous_position_ = Eigen::Vector3d::Zero();

  public:
    double residual = 0.;
    bool degraded = false;

    // 必须在零速观测之前计算残差，否则软约束自身会掩盖失锁。
    bool observe(int64_t stamp_ns, const Eigen::Vector3d &twist, const Eigen::Matrix3d &rotation,
                 const Eigen::Vector3d &position, const Eigen::Vector3d &velocity,
                 double threshold, int64_t window_ns) {
        const auto dt_ns = stamp_ns - previous_ns_;
        const bool continuous = previous_ns_ >= 0 && dt_ns > 0 && dt_ns <= 300000000;
        if (!continuous) divergence_ns_ = -1;
        const double alpha = continuous ? std::exp(-dt_ns * 1.e-9 / .25) : 0.;
        const Eigen::Vector3d target = rotation * Eigen::Vector3d(twist.x(), twist.y(), 0.);
        expected_ = alpha * expected_ + (1. - alpha) * target;
        residual = (velocity - expected_).norm();
        const bool runaway = !std::isfinite(residual) || !position.allFinite() ||
                             position.norm() > 200. ||
                             (continuous && (position - previous_position_).norm() > 10.);
        previous_ns_ = stamp_ns;
        previous_position_ = position;
        if (residual <= threshold) divergence_ns_ = -1;
        else if (divergence_ns_ < 0) divergence_ns_ = stamp_ns;
        degraded = runaway || (divergence_ns_ >= 0 && stamp_ns - divergence_ns_ >= window_ns);
        return !degraded && twist.isZero(0.) && velocity.norm() < .25 && expected_.norm() < .1;
    }
};

// 对可观测方向作有限增益的标量更新。只修正选中的状态块，协方差按 Joseph 形式同步交叉项。
template <class State>
void applyStationaryPrior(State &state, const StationaryImuInitialization &imu, bool estimate_bias) {
    using Vec = Eigen::Vector3d;
    auto update = [&](int index, const Vec &axis, double error, double sigma, double limit) {
        auto &cov = state.cov;
        const auto projected = (cov.middleCols(index, 3) * axis).eval();
        const double variance = axis.dot(projected.segment(index, 3));
        if (!(variance > 0.)) return 0.;
        const double innovation = variance + sigma * sigma;
        const double gain = std::min(limit, variance / innovation);
        const Vec correction = gain * axis;
        cov.middleCols(index, 3) -= projected * correction.transpose();
        cov.middleRows(index, 3) -= correction * projected.transpose();
        cov.block(index, index, 3, 3) += innovation * correction * correction.transpose();
        return gain * error;
    };
    for (int i = 0; i < 3; ++i) {
        state.vel_end[i] += update(7, Vec::Unit(i), -state.vel_end[i], .05, .75);
        if (estimate_bias) state.bias_g[i] += update(10, Vec::Unit(i), imu.mean_gyro[i], .02, .05);
    }
    // 右扰动在机体系表达，重力只约束两个倾角，航向保持自由。
    const Vec up = state.rot_end.transpose() * (-state.gravity.normalized());
    const Vec error = imu.mean_acc.normalized().cross(up);
    const Vec first = up.unitOrthogonal();
    const Vec second = up.cross(first);
    Vec tilt = first * update(0, first, first.dot(error), .05, .08);
    tilt += second * update(0, second, second.dot(error), .05, .08);
    const double angle = tilt.norm();
    if (angle > 0.) state.rot_end *= Eigen::AngleAxisd(angle, tilt / angle).toRotationMatrix();
}

}
