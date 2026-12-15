#pragma once

#include "stationary_imu_initialization.h"
#include <Eigen/Core>
#include <deque>
#include <optional>

namespace live_control {

inline constexpr double command_lifetime_s = .25;

// 传感器时钟决定因果顺序，单调时钟只检查消息是否滞留。
struct Command {
    double stamp_s;
    double receipt_s;
    Eigen::Vector3d body;
    double zero_since_s = -1.;
};

class CommandHistory {
  public:
    void push(Command command, bool stamped);
    std::optional<Command> at(double scan_s, double now_s);

  private:
    std::deque<Command> history_;
    bool stamped_ = false;
    double last_scan_s_ = -1.;
};

struct Verdict {
    bool degraded = false;
    bool changed = false;
    bool allow_stationary = false;
    std::optional<double> residual_mps;
};

class DivergenceGuard {
  public:
    Verdict update(double stamp_s, const Eigen::Vector3d &position,
                   const Eigen::Vector3d &body_velocity, const std::optional<Command> &command,
                   double threshold_mps, double window_s);

  private:
    double previous_s_ = -1., start_s_ = -1.;
    Eigen::Vector3d previous_position_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d expected_ = Eigen::Vector3d::Zero();
    bool tracking_ = false, degraded_ = false;
};

// 同一测量有两个候选后验时，两次检查从同一个历史状态出发，只向前计时一次。
class ControlMonitor {
  public:
    Verdict on_lio(double stamp_s, const Eigen::Vector3d &position,
                   const Eigen::Vector3d &body_velocity, const std::optional<Command> &command,
                   double threshold_mps, double window_s, bool expect_vio);
    std::optional<Verdict> on_vio(double stamp_s, const Eigen::Vector3d &position,
                                  const Eigen::Vector3d &body_velocity);

  private:
    struct Pending {
        double stamp_s, threshold_mps, window_s;
        std::optional<Command> command;
        DivergenceGuard before;
        Verdict lio;
    };
    DivergenceGuard guard_;
    std::optional<Pending> pending_;
};

// 每帧只使用本次传播的 IMU 样本，防止把重叠窗口重复当作独立观测。
class StationaryWindow {
  public:
    StationaryWindow();
    void add(double stamp_s, const Eigen::Vector3d &specific_force,
             const Eigen::Vector3d &angular_rate);
    bool ready(double scan_s) const;
    const StationaryImuInitialization &statistics() const { return samples_; }

  private:
    StationaryImuInitialization samples_;
};

using Covariance = Eigen::Matrix<double, 19, 19>;
struct Correction {
    Eigen::Matrix<double, 19, 1> delta;
    Covariance covariance;
};

// 与 StatesGroup 的右扰动和 19 维误差排列一致。输入加速度和角速率已按传播器去偏。
std::optional<Correction> stationary_correction(
    const StationaryImuInitialization &samples, const Eigen::Vector3d &velocity,
    const Eigen::Matrix3d &rotation, const Eigen::Vector3d &gravity,
    const Covariance &covariance, bool estimate_bias, bool estimate_gravity);

} // namespace live_control
