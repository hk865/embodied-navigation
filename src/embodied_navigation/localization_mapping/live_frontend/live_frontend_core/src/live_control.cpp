#include "live_control.h"
#include "utils/so3_math.h"
#include <Eigen/Cholesky>

namespace live_control {
using Eigen::Matrix3d;
using Eigen::MatrixXd;
using Eigen::Vector3d;
constexpr double command_lifetime_s = .25;

void CommandHistory::push(Command command, bool stamped) {
    // 实际执行的带戳控制一经接入，就不允许普通 Twist 覆盖它或在断流时顶替。
    if (stamped_ && !stamped) return;
    if (stamped && !stamped_) {
        history_.clear();
        stamped_ = true;
    }
    if (!std::isfinite(command.stamp_s) || command.stamp_s < 0. ||
        !command.body.allFinite() || !std::isfinite(command.receipt_s)) {
        history_.clear();
        return;
    }
    if (!history_.empty() && command.stamp_s < history_.back().stamp_s) return;
    if (command.body.isZero(0.)) {
        command.zero_since_s = command.stamp_s;
        if (!history_.empty()) {
            const auto &last = history_.back();
            if (last.zero_since_s >= 0. && command.stamp_s - last.stamp_s <= command_lifetime_s &&
                command.receipt_s - last.receipt_s <= command_lifetime_s)
                command.zero_since_s = last.zero_since_s;
        }
    }
    history_.push_back(command);
    while (history_.size() > 128) history_.pop_front();
}

std::optional<Command> CommandHistory::at(double scan_s, double now_s) {
    if (scan_s < last_scan_s_) history_.clear();
    last_scan_s_ = scan_s;
    while (history_.size() > 1 && history_[1].stamp_s <= scan_s) history_.pop_front();
    if (history_.empty()) return std::nullopt;
    const auto &command = history_.front();
    const double age = scan_s - command.stamp_s, wall_age = now_s - command.receipt_s;
    if (age >= 0. && age <= command_lifetime_s && wall_age >= 0. && wall_age <= command_lifetime_s)
        return command;
    return std::nullopt;
}

Verdict DivergenceGuard::update(double stamp_s, const Vector3d &position,
                                const Vector3d &body_velocity, const std::optional<Command> &command,
                                double threshold_mps, double window_s) {
    Verdict verdict;
    const bool previous_degraded = degraded_;
    const double dt = stamp_s - previous_s_;
    const bool continuous = previous_s_ >= 0. && dt > 0. && dt <= window_s + 1e-6;
    if (!continuous || !command) {
        tracking_ = false;
        start_s_ = -1.;
    }
    if (command) {
        // 控制在机体系定义，角速度只参与零速准入，不能当成线速度。
        const Vector3d target(command->body.x(), command->body.y(), 0.);
        const double alpha = tracking_ ? std::exp(-dt / .25) : 0.;
        expected_ = alpha * expected_ + (1. - alpha) * target;
        tracking_ = true;
        verdict.residual_mps = (body_velocity - expected_).norm();
    }
    // 非物理飞点立即上报。速度越界须连续成立，恢复也须在低阈值以下持续一个窗口。
    if (!position.allFinite() || !body_velocity.allFinite() || position.norm() > 200. ||
        (continuous && (position - previous_position_).norm() > 10.)) {
        degraded_ = true;
        start_s_ = -1.;
    } else if (verdict.residual_mps) {
        const bool crossing = degraded_ ? *verdict.residual_mps < .8 * threshold_mps
                                        : *verdict.residual_mps > threshold_mps;
        if (!crossing) {
            start_s_ = -1.;
        } else if (start_s_ < 0.) {
            start_s_ = stamp_s;
        } else if (stamp_s - start_s_ + 1e-6 >= window_s) {
            degraded_ = !degraded_;
            start_s_ = -1.;
        }
    }
    verdict.degraded = degraded_;
    verdict.changed = previous_degraded != degraded_;
    verdict.allow_stationary = command && command->zero_since_s >= 0. &&
        stamp_s - command->zero_since_s >= command_lifetime_s && !degraded_ && start_s_ < 0.;
    previous_s_ = stamp_s;
    previous_position_ = position;
    return verdict;
}

Verdict ControlMonitor::on_lio(double stamp_s, const Vector3d &position, const Vector3d &body_velocity,
                               const std::optional<Command> &command,
                               double threshold_mps, double window_s, bool expect_vio) {
    pending_.reset();
    const auto before = guard_;
    const auto lio = guard_.update(stamp_s, position, body_velocity, command, threshold_mps, window_s);
    if (expect_vio) pending_ = Pending{stamp_s, threshold_mps, window_s, command, before, lio};
    return lio;
}

std::optional<Verdict> ControlMonitor::on_vio(double stamp_s, const Vector3d &position,
                                              const Vector3d &body_velocity) {
    if (!pending_ || pending_->stamp_s != stamp_s) return std::nullopt;
    auto frame = *pending_;
    pending_.reset();
    auto final = frame.before.update(stamp_s, position, body_velocity, frame.command,
                                     frame.threshold_mps, frame.window_s);
    // 两个阶段任一失锁即撤销。若判定一致，保留更大的残差，防止软量测掩盖异常。
    const bool take_final = final.degraded != frame.lio.degraded
        ? final.degraded : final.residual_mps >= frame.lio.residual_mps;
    if (take_final) guard_ = frame.before;
    // 失锁已在 LIO 阶段立即发出，不能由同戳视觉修正将其清除。
    if (frame.lio.degraded) return std::nullopt;
    return take_final ? final : frame.lio;
}

StationaryWindow::StationaryWindow() {
    samples_.limits.gyro_norm = .08;
    samples_.limits.acceleration_axis_std = .5;
    samples_.limits.min_span = .015;
}

void StationaryWindow::add(double stamp_s, const Vector3d &specific_force, const Vector3d &angular_rate) {
    samples_.add(stamp_s, specific_force, angular_rate);
}

bool StationaryWindow::ready(double scan_s) const {
    return samples_.reset_count == 0 && samples_.ready(3) &&
           samples_.first_stamp >= scan_s - command_lifetime_s &&
           samples_.last_stamp <= scan_s && scan_s - samples_.last_stamp <= samples_.limits.max_sample_gap &&
           samples_.acceleration_std().squaredNorm() <= .25;
}

std::optional<Correction> stationary_correction(
    const StationaryImuInitialization &samples, const Vector3d &velocity, const Matrix3d &rotation,
    const Vector3d &gravity, const Covariance &covariance, bool estimate_bias, bool estimate_gravity) {
    // 传播器使用 a_W = R a_B + g_W。静止时比力朝上，右扰动的雅可比为 [−Rᵀg]×。
    const Vector3d up = -rotation.transpose() * gravity;
    if (!up.allFinite() || up.norm() < 5. || up.dot(samples.mean_acc) <= 0.) return std::nullopt;
    const Vector3d axis = up.normalized();
    const Matrix3d tangent = Matrix3d::Identity() - axis * axis.transpose();
    Matrix3d cross;
    cross << SKEW_SYM_MATRX(up);
    const int rows = estimate_bias ? 9 : 6;
    MatrixXd H = MatrixXd::Zero(rows, 19);
    Eigen::VectorXd innovation(rows), variance(rows);
    H.block<3, 3>(0, 7).setIdentity();
    innovation.head<3>() = -velocity;
    variance.head<3>().setConstant(.05 * .05);
    H.block<3, 3>(3, 0) = cross;
    innovation.segment<3>(3) = tangent * (samples.mean_acc - up);
    variance.segment<3>(3).setConstant(.5 * .5);
    if (estimate_gravity) H.block<3, 3>(3, 16) = -tangent * rotation.transpose();
    if (estimate_bias) {
        H.block<3, 3>(3, 13) = tangent;
        H.block<3, 3>(6, 10).setIdentity();
        innovation.tail<3>() = samples.mean_gyro;
        variance.tail<3>().setConstant(.02 * .02);
    }

    // 用同一增益修正状态和整块协方差，保留位姿、速度和偏置之间的互相关。
    const MatrixXd prior = .5 * (covariance + covariance.transpose());
    const MatrixXd HP = H * prior;
    MatrixXd S = HP * H.transpose();
    S.diagonal() += variance;
    const Eigen::LLT<MatrixXd> chol(S);
    if (chol.info() != Eigen::Success) return std::nullopt;
    MatrixXd K = chol.solve(HP).transpose();
    if (!estimate_bias) K.middleRows(10, 6).setZero();
    if (!estimate_gravity) K.bottomRows(3).setZero();
    Correction result;
    result.delta = K * innovation;
    const MatrixXd A = MatrixXd::Identity(19, 19) - K * H;
    const MatrixXd joseph = A * prior * A.transpose() + K * variance.asDiagonal() * K.transpose();
    MatrixXd reset = MatrixXd::Identity(19, 19);
    reset.topLeftCorner<3, 3>() = so3_right_jacobian(result.delta.head<3>());
    const MatrixXd posterior = reset * joseph * reset.transpose();
    result.covariance = .5 * (posterior + posterior.transpose());
    if (!result.delta.allFinite() || !result.covariance.allFinite() ||
        Eigen::LLT<MatrixXd>(result.covariance).info() != Eigen::Success) return std::nullopt;
    return result;
}

} // namespace live_control
