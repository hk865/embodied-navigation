// 联合表面估计单测的合成场景、独立 GN 对照与公共断言辅助。
// 仅由 tests/test_joint_surface_estimation.cpp 引用；不依赖真实数据文件或外部测试框架。
#pragma once

#include "embodied_navigation/unified_map_core/joint_surface_estimator.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace joint_surface_test {

using namespace embodied_navigation::unified_map;

using V3 = Eigen::Vector3d;
using T15 = JointTangent;
using M15 = JointCovariance;
using Factor = RetractableJointWindow::FactorRecord;

// 断言为真，否则抛出带说明的异常由 main 统一转为非零退出码。
void require(bool passed, const std::string &message) {
    if (!passed) throw std::runtime_error(message);
}
void require_near(double actual, double expected, double tolerance, const std::string &message) {
    require(std::abs(actual - expected) <= tolerance, message);
}
template <typename Exception, typename Function>
void require_throws(Function &&function, const std::string &message) {
    bool caught = false;
    try { function(); } catch (const Exception &) { caught = true; }
    require(caught, message);
}

// 两个 15 维状态在右乘切空间下的差：旋转取 Log(R_b^T R_a)，其余直接相减。
T15 state_difference(const JointNavState &left, const JointNavState &right) {
    T15 diff;
    diff.head<3>() = so3_log(right.R.transpose() * left.R);
    diff.segment<3>(3) = left.p - right.p;
    diff.segment<3>(6) = left.v - right.v;
    diff.segment<3>(9) = left.bg - right.bg;
    diff.segment<3>(12) = left.ba - right.ba;
    return diff;
}
// 对角先验协方差：旋转、位置、速度、陀螺零偏、加速度零偏。
M15 diagonal_covariance(double rot, double pos, double vel, double bg, double ba) {
    T15 std;
    std << V3::Constant(rot), V3::Constant(pos), V3::Constant(vel), V3::Constant(bg), V3::Constant(ba);
    return std.array().square().matrix().asDiagonal();
}
// 平滑合成灰度图：线性项叠加低频正弦，中心差分落在双线性单元内部且梯度非零。
GrayImageView smooth_image(int width, int height, double grad_u, double grad_v) {
    GrayImageView image;
    image.width = width; image.height = height;
    image.intensities.resize(static_cast<size_t>(width) * static_cast<size_t>(height));
    for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
        image.intensities[static_cast<size_t>(y) * width + x] = static_cast<float>(
            60.0 + grad_u * x + grad_v * y + 2.0 * std::sin(0.15 * x) * std::cos(0.12 * y));
    }
    return image;
}
// 相机朝 +y 观察 y=y_wall 侧墙：像面 u 对应世界前向 +x，v 对应世界 -z。
JointFrameCamera side_camera(const GrayImageView *image, double focal, double cx, double cy) {
    JointFrameCamera camera;
    camera.valid = true; camera.fx = focal; camera.fy = focal; camera.cx = cx; camera.cy = cy;
    camera.R_CI << 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0;
    camera.t_CI = V3::Zero(); camera.image = image;
    return camera;
}
// 将真值位姿下侧墙像素坐标反投影为世界点；侧墙深度由 y_wall - p_y 给出。
V3 pixel_to_wall(const JointFrameCamera &camera, const JointNavState &truth, double y_wall,
                 double u, double v) {
    const double depth = y_wall - truth.p.y();
    const V3 p_C((u - camera.cx) / camera.fx * depth, (v - camera.cy) / camera.fy * depth, depth);
    return truth.R * camera.R_CI.transpose() * (p_C - camera.t_CI) + truth.p;
}
// 构造 8x8 参考点锚定在参考平面的视觉光度观测；真值处每点投影回对应像素。
VisualPhotometricObservation make_patch(const GrayImageView &image, const JointFrameCamera &camera,
                                        const JointNavState &truth, double y_wall, double uc,
                                        double vc, uint64_t surface_id, double sigma) {
    VisualPhotometricObservation obs;
    obs.surface_id = surface_id;
    obs.visual_point_id = static_cast<uint64_t>(uc + 1000.0 * vc);
    obs.intensity_sigma = sigma;
    obs.center_W = pixel_to_wall(camera, truth, y_wall, uc, vc);
    obs.observed_uv = Eigen::Vector2d(uc, vc);
    double intensity_0 = 0.0, grad_u = 0.0, grad_v = 0.0;
    image.sample_bilinear(uc, vc, intensity_0, grad_u, grad_v);
    obs.observed_grad_uv = Eigen::Vector2d(grad_u, grad_v);
    for (int py = 0; py < 8; ++py) for (int px = 0; px < 8; ++px) {
        const double u = uc + (px - 3.5), v = vc + (py - 3.5);
        const size_t k = static_cast<size_t>(py) * 8 + static_cast<size_t>(px);
        obs.reference_points_W[k] = pixel_to_wall(camera, truth, y_wall, u, v);
        double reference = 0.0, unused_u = 0.0, unused_v = 0.0;
        image.sample_bilinear(u, v, reference, unused_u, unused_v);
        obs.reference_intensity[k] = static_cast<float>(reference);
    }
    return obs;
}
// 在世界点处构造已关联平面观测，点坐标转换到给定真值位姿的传感器系。
LidarSurfaceObservation make_lidar(const JointNavState &truth, const V3 &point_W, const V3 &normal_W,
                                   const V3 &center_W, uint64_t surface_id) {
    LidarSurfaceObservation obs;
    obs.surface_id = surface_id;
    obs.point_I = truth.R.transpose() * (point_W - truth.p);
    obs.normal_W = normal_W.normalized();
    obs.center_W = center_W;
    return obs;
}
// 合成走廊：±y 墙面与 ±z 顶/地面，法向均不含前向 x，前向平移对 LiDAR 严格不可观。
void add_corridor_lidar(const JointNavState &truth, JointFrameObservations &observations) {
    struct PlanePoint { V3 point, normal, center; };
    const std::array<PlanePoint, 10> points = {{
        {V3(0.2, 1.5, 0.4), V3(0, 1, 0), V3(1.0, 1.5, 0.0)},
        {V3(1.8, 1.5, -0.3), V3(0, 1, 0), V3(1.0, 1.5, 0.0)},
        {V3(1.0, 1.5, 1.0), V3(0, 1, 0), V3(1.0, 1.5, 0.0)},
        {V3(0.3, -1.5, 0.5), V3(0, -1, 0), V3(1.0, -1.5, 0.0)},
        {V3(1.7, -1.5, -0.4), V3(0, -1, 0), V3(1.0, -1.5, 0.0)},
        {V3(1.0, -1.5, 1.0), V3(0, -1, 0), V3(1.0, -1.5, 0.0)},
        {V3(0.4, 0.8, 1.4), V3(0, 0, 1), V3(1.0, 0.0, 1.4)},
        {V3(1.6, -0.6, 1.4), V3(0, 0, 1), V3(1.0, 0.0, 1.4)},
        {V3(0.4, 0.7, -1.2), V3(0, 0, -1), V3(1.0, 0.0, -1.2)},
        {V3(1.6, -0.5, -1.2), V3(0, 0, -1), V3(1.0, 0.0, -1.2)},
    }};
    for (size_t i = 0; i < points.size(); ++i) {
        const uint64_t surface_id = encode_surface_id_from_point(
            V3(0.1 * static_cast<double>(i), 0.2 * static_cast<double>(i), 0.3), 0.5);
        observations.lidar.push_back(make_lidar(truth, points[i].point, points[i].normal,
                                                points[i].center, surface_id));
    }
}
// 在给定位姿处残差为零的 LiDAR 观测，便于精确控制门控与候选矩阵。
LidarSurfaceObservation zero_residual_lidar(const JointNavState &state, const V3 &point_I,
                                            const V3 &normal, double point_var, double proj_var,
                                            double model_var, const V3 &id_shift) {
    LidarSurfaceObservation obs;
    obs.surface_id = encode_surface_id_from_point(point_I + id_shift, 0.5);
    obs.point_I = point_I; obs.normal_W = normal.normalized();
    obs.center_W = state.R * point_I + state.p;
    obs.point_var_m2 = point_var; obs.surface_proj_var_m2 = proj_var; obs.model_var_m2 = model_var;
    return obs;
}

// 与联合迭代同构的独立 15 维 Gauss-Newton：prior_strength=1 先验只计一次，=2 模拟先验双算。
JointNavState independent_gauss_newton(const JointPrior &prior,
                                       const std::vector<LidarSurfaceObservation> &lidar,
                                       const StaticTrustTable &trust,
                                       const JointEstimatorConfig &config, double prior_strength,
                                       M15 *covariance = nullptr) {
    const M15 information = prior.covariance.inverse();
    JointNavState state = prior.state;
    M15 H = M15::Zero();
    T15 g = T15::Zero();
    const auto build_normal = [&](const JointNavState &current) {
        H.setZero(); g.setZero();
        const PriorLinearization prior_lin = linearize_prior_factor(current, prior);
        H.noalias() += prior_strength * prior_lin.jacobian.transpose() * information * prior_lin.jacobian;
        g.noalias() += prior_strength * prior_lin.jacobian.transpose() * information * prior_lin.residual;
        for (const auto &obs : lidar) {
            const double q = trust.probability(obs.surface_id);
            if (!(q > 1e-6)) continue;
            const double variance = (obs.point_var_m2 + obs.surface_proj_var_m2 + obs.model_var_m2) / q;
            const double inv_sigma = 1.0 / std::sqrt(variance);
            T15 jacobian = T15::Zero();
            jacobian.head<6>() = lidar_pose_jacobian(current, obs).transpose() * inv_sigma;
            H.noalias() += jacobian * jacobian.transpose();
            g.noalias() += jacobian * (evaluate_lidar_residual(current, obs) * inv_sigma);
        }
        H = 0.5 * (H + H.transpose());
    };
    for (int iteration = 0; iteration < config.max_iterations; ++iteration) {
        build_normal(state);
        const T15 delta = Eigen::LDLT<M15>(H).solve(-g);
        state = retract_joint_state(state, delta);
        if (delta.norm() < config.convergence_tol) break;
    }
    build_normal(state);
    if (covariance != nullptr) {
        const M15 cov = Eigen::LLT<M15>(H).solve(M15::Identity());
        *covariance = 0.5 * (cov + cov.transpose());
    }
    return state;
}
// 先验 + 全部选中 LiDAR/视觉因子的目标代价（视觉采用与实现一致的 Huber 核）。
double joint_cost(const JointPrior &prior, const JointFrameObservations &observations,
                  const JointFrameCamera &camera, const StaticTrustTable &trust,
                  const JointNavState &state) {
    const PriorLinearization prior_lin = linearize_prior_factor(state, prior);
    const M15 information = prior.covariance.inverse();
    double cost = (prior_lin.residual.transpose() * information * prior_lin.residual)(0, 0);
    for (const auto &obs : observations.lidar) {
        const double q = trust.probability(obs.surface_id);
        if (!(q > 1e-6)) continue;
        const double variance = (obs.point_var_m2 + obs.surface_proj_var_m2 + obs.model_var_m2) / q;
        const double whitened = evaluate_lidar_residual(state, obs) / std::sqrt(variance);
        cost += whitened * whitened;
    }
    for (const auto &obs : observations.visual) {
        const double q = trust.probability(obs.surface_id);
        if (!(q > 1e-6) || !camera.valid || camera.image == nullptr) continue;
        const double sigma = std::max(0.5, obs.intensity_sigma) / std::sqrt(q);
        for (size_t k = 0; k < kJointVisualPatchPixels; ++k) {
            double residual = 0.0;
            Eigen::Matrix<double, 1, 6> unused_jacobian;
            if (!evaluate_visual_pixel(state, obs.reference_points_W[k], obs.reference_intensity[k],
                                       camera, residual, unused_jacobian)) continue;
            const double whitened = residual / sigma, magnitude = std::abs(whitened);
            const double weight = magnitude > 8.0 ? 0.0 : (magnitude > 2.5 ? 2.5 / magnitude : 1.0);
            cost += weight * whitened * whitened;
        }
    }
    return cost;
}
// 以单因子构造器生成非零 PoseGram，供 C 组滑窗按精确 SurfaceId 留存与撤销。
Factor make_lidar_factor(const InertialState &anchor, uint64_t surface_id, double residual) {
    const JointNavState state = from_inertial_state(anchor);
    LidarSurfaceObservation obs;
    obs.surface_id = surface_id; obs.point_I = V3(0.35, 0.7, 0.45); obs.normal_W = V3(1, 0, 0);
    obs.center_W = state.R * obs.point_I + state.p - residual * obs.normal_W;
    Factor record; record.surface_id = surface_id; record.visual = false;
    record.gram = lidar_factor_pose_gram(state, obs, 1.0);
    return record;
}
Factor make_visual_factor(const InertialState &anchor, uint64_t surface_id,
                          const GrayImageView &image, const JointFrameCamera &camera,
                          const JointEstimatorConfig &config) {
    const JointNavState state = from_inertial_state(anchor);
    VisualPhotometricObservation obs = make_patch(image, camera, state, 1.5, 32.0, 32.0, surface_id, 10.0);
    obs.visual_point_id = 1000 + surface_id % 1000;
    Factor record; record.surface_id = surface_id; record.visual_point_id = obs.visual_point_id;
    record.visual = true; record.gram = visual_factor_pose_gram(state, obs, camera, 1.0, config);
    return record;
}

// 生成 7 节点匀速 1 m/s 合成 IMU 序列：每帧 0.1s（6 采样点、5 段 0.02s），节点间距 0.1m。
struct ConstantVelocitySequence {
    std::vector<JointNavState> anchors;
    std::vector<InertialRows> edges;
    V3 gravity = V3(0.0, 0.0, -9.81);
};
ConstantVelocitySequence make_constant_velocity_sequence() {
    ConstantVelocitySequence sequence;
    sequence.anchors.resize(7);
    sequence.edges.resize(7);
    sequence.anchors[0].R = Eigen::Matrix3d::Identity();
    sequence.anchors[0].v = V3(1.0, 0.0, 0.0);
    for (int i = 1; i < 7; ++i) {
        std::vector<ImuReading> samples;
        for (int s = 0; s <= 5; ++s) {
            ImuReading reading;
            reading.stamp_ns = static_cast<int64_t>(i - 1) * 100000000LL + static_cast<int64_t>(s) * 20000000LL;
            reading.gyro = V3::Zero();
            reading.accel = V3(0.0, 0.0, 9.81);
            samples.push_back(reading);
        }
        const InertialState previous = to_inertial_state(sequence.anchors[i - 1]);
        const InertialInterval interval(samples, previous);
        const InertialState predicted = interval.predict(previous, sequence.gravity);
        sequence.anchors[i] = from_inertial_state(predicted);
        sequence.edges[i] = interval.linearize(previous, predicted, sequence.gravity);
    }
    return sequence;
}

} // 命名空间 joint_surface_test
