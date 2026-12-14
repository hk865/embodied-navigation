#include "embodied_navigation/unified_map_core/inertial_interval.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <cmath>
#include <stdexcept>

namespace embodied_navigation::unified_map {
namespace {

using V3 = Eigen::Vector3d;
using M3 = Eigen::Matrix3d;
using M15 = Eigen::Matrix<double, 15, 15>;

M3 rotation(const V3 &w) {
    return Eigen::AngleAxisd(w.norm(), w.normalized()).toRotationMatrix();
}

// Log(R Exp(δ)) 在 δ=0 处的导数。半角表达式在转角接近 π 时仍稳定。
M3 log_derivative(const V3 &w) {
    const double t = w.norm();
    const M3 cross = M3::Identity().colwise().cross(-w);
    const double scale = t < 1e-4 ? 1. / 12. + t * t / 720.
                                  : (1. - 0.5 * t / std::tan(0.5 * t)) / (t * t);
    return M3::Identity() + 0.5 * cross + scale * cross * cross;
}

} // 匿名命名空间

InertialInterval::InertialInterval(const std::vector<ImuReading> &samples, const InertialState &start,
                                   const ImuNoiseParams &noise)
    : bg0_(start.bg), ba0_(start.ba) {
    // 非正或非有限功率谱会破坏协方差正定性，必须在任何积分前明确拒绝。
    if (!std::isfinite(noise.gyro_psd) || !(noise.gyro_psd > 0.0) ||
        !std::isfinite(noise.accel_psd) || !(noise.accel_psd > 0.0) ||
        !std::isfinite(noise.bias_psd) || !(noise.bias_psd > 0.0)) {
        throw std::invalid_argument("IMU noise PSDs must be finite and strictly positive");
    }
    if (samples.size() < 2) {
        throw std::invalid_argument("IMU interval requires at least two samples");
    }
    M15 covariance = M15::Zero();
    bias_jacobian_.setZero();
    for (size_t i = 1; i < samples.size(); ++i) {
        const auto &a = samples[i - 1];
        const auto &b = samples[i];
        if (!(b.stamp_ns > a.stamp_ns) || !a.gyro.allFinite() || !a.accel.allFinite() ||
            !b.gyro.allFinite() || !b.accel.allFinite()) {
            throw std::invalid_argument("IMU samples must have increasing timestamps and finite readings");
        }
        // 先以扩展精度求差，避免极端时间戳在做差时发生有符号整数溢出。
        const double h = static_cast<double>(static_cast<long double>(b.stamp_ns) -
                                             static_cast<long double>(a.stamp_ns)) * 1e-9;
        if (!std::isfinite(h) || !(h > 0.0)) {
            throw std::invalid_argument("IMU sample interval must be finite and strictly positive");
        }
        const V3 w = (0.5 * (a.gyro + b.gyro) - bg0_) * h;
        const V3 f = 0.5 * (a.accel + b.accel) - ba0_;
        const M3 half = rotation(0.5 * w);
        const M3 step = half * half;
        const M3 mid = dR_ * half;
        const V3 acceleration = mid * f;

        // 中点加速度对起点姿态和角速度零偏均有导数。沿相同离散轨迹传播偏置灵敏度和噪声。
        const M3 direction = mid * M3::Identity().colwise().cross(f);
        M15 F = M15::Identity();
        F.block<3, 3>(0, 0) = step.transpose();
        F.block<3, 3>(0, 9) = -h * log_derivative(w).inverse();
        F.block<3, 3>(6, 0) = h * direction * half.transpose();
        F.block<3, 3>(6, 9) = -0.5 * h * h * direction * log_derivative(0.5 * w).inverse();
        F.block<3, 3>(6, 12) = -h * mid;
        F.block<3, 3>(3, 6) = h * M3::Identity();
        F.block<3, 3>(3, 0) = 0.5 * h * F.block<3, 3>(6, 0);
        F.block<3, 6>(3, 9) = 0.5 * h * F.block<3, 6>(6, 9);
        bias_jacobian_ = F.topLeftCorner<9, 9>() * bias_jacobian_ + F.topRightCorner<9, 6>();

        covariance = F * covariance * F.transpose();
        const auto gyro = F.block<9, 3>(0, 9);
        const auto accel = F.block<9, 3>(0, 12);
        covariance.topLeftCorner<9, 9>().noalias() += (noise.gyro_psd / h) * gyro * gyro.transpose();
        covariance.topLeftCorner<9, 9>().noalias() += (noise.accel_psd / h) * accel * accel.transpose();
        // 连续白噪声积分给出 Qpp=q h³/3。中点已贡献 q h³/4，补齐余项保留位置速度相关性。
        covariance.diagonal().segment<3>(3).array() += noise.accel_psd * h * h * h / 12.;
        covariance.diagonal().tail<6>().array() += noise.bias_psd * h;

        dp_ += h * dv_ + 0.5 * h * h * acceleration;
        dv_ += h * acceleration;
        dR_ *= step;
        dt_ += h;
    }
    if (!covariance.allFinite()) {
        throw std::runtime_error("non-finite IMU covariance");
    }
    const Eigen::LLT<M15> factor(covariance);
    if (factor.info() != Eigen::Success) {
        throw std::runtime_error("IMU covariance factorization failed");
    }
    whiten_ = factor.matrixL().solve(M15::Identity());
    if (!whiten_.allFinite()) {
        throw std::runtime_error("non-finite IMU covariance whitening");
    }
}

InertialState InertialInterval::predict(const InertialState &start, const V3 &gravity) const {
    Eigen::Matrix<double, 6, 1> db;
    db << start.bg - bg0_, start.ba - ba0_;
    const Eigen::Matrix<double, 9, 1> correction = bias_jacobian_ * db;
    InertialState end = start;
    end.R = start.R * dR_ * rotation(correction.head<3>());
    end.p += dt_ * start.v + 0.5 * dt_ * dt_ * gravity + start.R * (dp_ + correction.segment<3>(3));
    end.v += dt_ * gravity + start.R * (dv_ + correction.tail<3>());
    return end;
}

InertialRows InertialInterval::linearize(const InertialState &start, const InertialState &end,
                                         const V3 &gravity) const {
    const M3 Rt = start.R.transpose();
    const InertialState predicted = predict(start, gravity);
    const Eigen::AngleAxisd error(predicted.R.transpose() * end.R);
    const V3 phi = error.angle() * error.axis();
    InertialRows rows;
    rows.residual << phi, Rt * (end.p - predicted.p), Rt * (end.v - predicted.v),
        end.bg - start.bg, end.ba - start.ba;

    auto &J = rows.J;
    J.setZero();
    const V3 dbg = bias_jacobian_.topLeftCorner<3, 3>() * (start.bg - bg0_);
    const M3 left = log_derivative(-phi);
    J.block<3, 3>(0, 0) = -left * predicted.R.transpose() * start.R;
    J.block<3, 3>(0, 9) = -left * log_derivative(dbg).inverse() * bias_jacobian_.topLeftCorner<3, 3>();
    J.block<3, 3>(0, 15) = log_derivative(phi);
    const V3 y_p = Rt * (end.p - start.p - dt_ * start.v - 0.5 * dt_ * dt_ * gravity);
    const V3 y_v = Rt * (end.v - start.v - dt_ * gravity);
    J.block<3, 3>(3, 0) = M3::Identity().colwise().cross(-y_p);
    J.block<3, 3>(6, 0) = M3::Identity().colwise().cross(-y_v);
    J.block<3, 3>(3, 3) = -Rt;
    J.block<3, 3>(3, 6) = -dt_ * Rt;
    J.block<3, 3>(6, 6) = -Rt;
    J.block<6, 6>(3, 9) = -bias_jacobian_.bottomRows<6>();
    J.block<3, 3>(3, 18) = Rt;
    J.block<3, 3>(6, 21) = Rt;
    J.block<6, 6>(9, 9) = -Eigen::Matrix<double, 6, 6>::Identity();
    J.block<6, 6>(9, 24).setIdentity();
    return {whiten_ * J, whiten_ * rows.residual};
}

} // 命名空间 embodied_navigation::unified_map
