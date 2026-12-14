#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <vector>

namespace embodied_navigation::unified_map {

// R 从 IMU 系旋转到世界系，位置和速度取世界系，零偏取 IMU 系。
struct InertialState {
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p = Eigen::Vector3d::Zero();
    Eigen::Vector3d v = Eigen::Vector3d::Zero();
    Eigen::Vector3d bg = Eigen::Vector3d::Zero();
    Eigen::Vector3d ba = Eigen::Vector3d::Zero();
};

struct ImuReading {
    int64_t stamp_ns;
    Eigen::Vector3d gyro, accel;
};

// 连续白噪声功率谱密度，各向同性；默认值保持原离散噪声权重完全不变。
// 三项均须为有限严格正数，否则构造函数抛出 std::invalid_argument。
struct ImuNoiseParams {
    double gyro_psd = 0.3 / 200.0;
    double accel_psd = 0.5 / 200.0;
    double bias_psd = 0.0001 / 200.0;
};

// 两帧各按右乘旋转、位置、速度、角速度零偏、加速度零偏排列，代价为 ||残差 + J δ||²。
struct InertialRows {
    Eigen::Matrix<double, 15, 30> J;
    Eigen::Matrix<double, 15, 1> residual;
};

// 输入按时间严格递增，已插值到两端帧时刻。量测采用弧度、米和秒。
// 至少两个样本且角速度、加速度均有限；违例抛出 std::invalid_argument。
// 协方差非有限、分解失败或白化结果非有限时抛出 std::runtime_error。
class InertialInterval {
  public:
    InertialInterval(const std::vector<ImuReading> &samples, const InertialState &start,
                     const ImuNoiseParams &noise = ImuNoiseParams{});
    [[nodiscard]] InertialState predict(const InertialState &start, const Eigen::Vector3d &gravity) const;
    [[nodiscard]] InertialRows linearize(const InertialState &start, const InertialState &end,
                                         const Eigen::Vector3d &gravity) const;

  private:
    double dt_ = 0.;
    Eigen::Matrix3d dR_ = Eigen::Matrix3d::Identity();
    Eigen::Vector3d dp_ = Eigen::Vector3d::Zero(), dv_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d bg0_, ba0_;
    Eigen::Matrix<double, 9, 6> bias_jacobian_;
    Eigen::Matrix<double, 15, 15> whiten_;
};

} // 命名空间 embodied_navigation::unified_map
