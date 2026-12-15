// 联合表面估计、退化补偿与可撤销滑窗的 C++ 自验单测。
// 合成场景、独立 GN 对照与公共断言位于同目录 support 头文件；main 返回 0 表示全部通过。
#include "test_joint_surface_estimation_support.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace embodied_navigation::unified_map;
using namespace joint_surface_test;

namespace {
#include "test_joint_surface_math.hpp"

// ===== 1. 解析 Jacobian 数值校验（LiDAR 点面、视觉 64 像素 6-DoF、先验 15 维）=====
void test_jacobian_numeric_checks() {
    const JacobianCheckResult self = run_jacobian_self_check();
    require(self.passed && self.tolerance == 1e-6, "run_jacobian_self_check 应通过且容差为 1e-6");
    require(self.lidar_max_abs_error < 1e-6, "自检 LiDAR 雅可比误差超限");
    require(self.visual_max_abs_error < 1e-6, "自检视觉雅可比误差超限");
    require(self.prior_max_abs_error < 1e-6, "自检先验雅可比误差超限");
    // 独立再算一遍：换用不同位姿/平面/相机与 8x8=64 个参考像素，中心差分步长 1e-6。
    const double h = 1e-6;
    JointNavState state;
    state.R = so3_exp(V3(-0.18, 0.11, 0.27)); state.p = V3(0.7, -0.4, 1.3);
    state.v = V3(0.3, 0.1, -0.2); state.bg = V3(0.002, -0.001, 0.001); state.ba = V3(0.01, -0.005, 0.008);
    LidarSurfaceObservation lidar;
    lidar.point_I = V3(1.7, -0.9, 2.2); lidar.normal_W = V3(-0.2, 0.5, -0.84).normalized();
    lidar.center_W = V3(0.4, 0.3, 1.1);
    const Eigen::Matrix<double, 1, 6> lidar_jacobian = lidar_pose_jacobian(state, lidar);
    double lidar_error = 0.0;
    for (int d = 0; d < 6; ++d) {
        T15 plus = T15::Zero(), minus = T15::Zero();
        plus(d) = h; minus(d) = -h;
        const double fd = (evaluate_lidar_residual(retract_joint_state(state, plus), lidar) -
                           evaluate_lidar_residual(retract_joint_state(state, minus), lidar)) / (2.0 * h);
        lidar_error = std::max(lidar_error, std::abs(fd - lidar_jacobian(0, d)));
    }
    require(lidar_error < 1e-6, "独立 LiDAR 点面有限差分与解析雅可比不一致");
    GrayImageView image = smooth_image(64, 48, 1.3, 0.7);
    JointFrameCamera camera;
    camera.valid = true; camera.fx = 90.0; camera.fy = 90.0; camera.cx = 32.0; camera.cy = 24.0;
    camera.R_CI = so3_exp(V3(0.02, -0.03, 0.04)); camera.t_CI = V3(0.02, -0.015, 0.01);
    camera.image = &image;
    double visual_error = 0.0;
    int pixels = 0;
    for (int py = 0; py < 8; ++py) for (int px = 0; px < 8; ++px) {
        const double u = 8.5 + 6.0 * px, v = 6.5 + 5.0 * py, depth = 2.0 + 0.15 * ((px + py) % 5);
        const V3 p_C((u - camera.cx) / camera.fx * depth, (v - camera.cy) / camera.fy * depth, depth);
        const V3 p_W = state.R * (camera.R_CI.transpose() * (p_C - camera.t_CI)) + state.p;
        double reference = 0.0, gu = 0.0, gv = 0.0;
        if (!image.sample_bilinear(u, v, reference, gu, gv)) continue;
        double residual = 0.0; Eigen::Matrix<double, 1, 6> jacobian;
        if (!evaluate_visual_pixel(state, p_W, static_cast<float>(reference), camera, residual, jacobian)) continue;
        ++pixels;
        for (int d = 0; d < 6; ++d) {
            T15 plus = T15::Zero(), minus = T15::Zero(); plus(d) = h; minus(d) = -h;
            double r_plus = 0.0, r_minus = 0.0;
            Eigen::Matrix<double, 1, 6> unused_plus, unused_minus;
            require(evaluate_visual_pixel(retract_joint_state(state, plus), p_W, static_cast<float>(reference),
                                          camera, r_plus, unused_plus) &&
                        evaluate_visual_pixel(retract_joint_state(state, minus), p_W, static_cast<float>(reference),
                                              camera, r_minus, unused_minus),
                    "视觉 64 像素有限差分的正负摄动投影越界");
            visual_error = std::max(visual_error, std::abs((r_plus - r_minus) / (2.0 * h) - jacobian(0, d)));
        }
    }
    require(pixels == 64 && visual_error < 1e-6, "独立视觉 64 像素 6-DoF 有限差分与解析雅可比不一致");
    JointPrior prior;
    prior.state = state;
    prior.state.R = state.R * so3_exp(V3(0.07, -0.04, 0.05));
    prior.state.p += V3(0.03, -0.02, 0.04); prior.state.v += V3(-0.02, 0.03, 0.01);
    prior.state.bg += V3(0.0004, -0.0003, 0.0002); prior.state.ba += V3(0.002, -0.001, 0.003);
    const PriorLinearization prior_lin = linearize_prior_factor(state, prior);
    double prior_error = 0.0;
    for (int d = 0; d < 15; ++d) {
        T15 plus = T15::Zero(), minus = T15::Zero(); plus(d) = h; minus(d) = -h;
        const T15 fd = (linearize_prior_factor(retract_joint_state(state, plus), prior).residual -
                        linearize_prior_factor(retract_joint_state(state, minus), prior).residual) / (2.0 * h);
        prior_error = std::max(prior_error, (fd - prior_lin.jacobian.col(d)).cwiseAbs().maxCoeff());
    }
    require(prior_error < 1e-6, "独立先验 15 维有限差分与右逆雅可比不一致");
    std::cout << "[PASS] jacobian: self=" << self.lidar_max_abs_error << "/" << self.visual_max_abs_error
              << "/" << self.prior_max_abs_error << " indep=" << lidar_error << "/" << visual_error
              << "/" << prior_error << "\n";
}

// ===== 2. 先验不被双算：B 与独立 15 维 GN（先验只计一次）一致，双算解明显不同 =====
void test_prior_counted_once() {
    StaticTrustTable trust;
    JointPrior prior;
    prior.state.R = so3_exp(V3(0.02, -0.01, 0.03));
    prior.state.p = V3(0.1, -0.05, 0.2); prior.state.v = V3(0.2, 0.0, -0.1);
    prior.state.bg = V3(0.001, -0.002, 0.0005); prior.state.ba = V3(0.005, -0.004, 0.003);
    prior.covariance = diagonal_covariance(0.03, 0.08, 0.05, 1e-3, 2e-3);
    // 在给定先验处构造残差约 0.11~0.16m 的观测，确保创新门控放行。
    const auto make_obs = [&](const V3 &point_I, const V3 &normal, double residual, const V3 &id_shift) {
        LidarSurfaceObservation obs;
        obs.surface_id = encode_surface_id_from_point(point_I + id_shift, 0.5);
        obs.point_I = point_I; obs.normal_W = normal.normalized();
        obs.center_W = prior.state.R * point_I + prior.state.p - residual * obs.normal_W;
        return obs;
    };
    JointFrameCamera camera;
    JointEstimatorConfig config; config.lidar_cfg.max_selected = 8; config.lidar_expanded_budget = 16;
    JointFrameObservations single, multi;
    single.lidar.push_back(make_obs(V3(0.3, 0.8, 0.5), V3(1, 0, 0), 0.15, V3(0.01, 0.02, 0.03)));
    multi.lidar.push_back(single.lidar[0]);
    multi.lidar.push_back(make_obs(V3(-0.4, 0.6, -0.5), V3(-1, 0, 0), -0.12, V3(-0.02, 0.01, 0.0)));
    multi.lidar.push_back(make_obs(V3(0.9, -0.2, 0.7), V3(0, 1, 0), 0.13, V3(0.0, 0.02, -0.01)));
    multi.lidar.push_back(make_obs(V3(-0.8, 0.3, 0.6), V3(0, -1, 0), -0.14, V3(0.01, -0.01, 0.02)));
    multi.lidar.push_back(make_obs(V3(-0.6, 0.8, 0.1), V3(0, 0, 1), 0.11, V3(0.02, 0.0, 0.01)));
    multi.lidar.push_back(make_obs(V3(0.7, -0.6, 0.2), V3(0, 0, -1), -0.16, V3(-0.01, 0.02, 0.0)));
    const auto check_case = [&](const JointFrameObservations &observations, size_t expected_count,
                                const char *label) {
        const FrameMeasurementPlan plan = plan_frame_measurements(prior, observations, camera, trust, config);
        require(plan.lidar_indices.size() == expected_count, std::string(label) + ": 选点数量与预期不符");
        const JointIteratedResult result = run_joint_iterated_frame(prior, observations, camera, trust, config);
        require(result.lidar_selected == expected_count, std::string(label) + ": B 组因子数与计划不一致");
        std::vector<LidarSurfaceObservation> selected;
        for (size_t index : plan.lidar_indices) selected.push_back(observations.lidar[index]);
        M15 gn_cov = M15::Zero();
        const JointNavState gn_once = independent_gauss_newton(prior, selected, trust, config, 1.0, &gn_cov);
        const JointNavState gn_twice = independent_gauss_newton(prior, selected, trust, config, 2.0);
        require(state_difference(result.state, gn_once).cwiseAbs().maxCoeff() < 1e-9,
                std::string(label) + ": B 终态与先验只计一次的独立 GN 不一致");
        require((result.covariance - gn_cov).cwiseAbs().maxCoeff() < 1e-9,
                std::string(label) + ": B 协方差与先验只计一次的独立 GN 不一致");
        require((result.state.p - prior.state.p).norm() > 0.02, std::string(label) + ": 联合解未显著吸收观测");
        const double double_count_diff = (gn_twice.p - result.state.p).norm();
        require(double_count_diff > 0.005, std::string(label) + ": 先验双算解与 B 差异过小，无法证明先验只计一次");
        return double_count_diff;
    };
    const double single_diff = check_case(single, 1, "单因子");
    const double multi_diff = check_case(multi, 6, "多因子");
    // 零观测：B 必须原样返回先验均值与协方差，不引入额外信息或先验平移。
    const JointFrameObservations empty;
    const JointIteratedResult zero = run_joint_iterated_frame(prior, empty, camera, trust, config);
    require(zero.lidar_selected == 0 && zero.visual_selected == 0, "零观测不应选中任何因子");
    require(state_difference(zero.state, prior.state).cwiseAbs().maxCoeff() < 1e-12, "零观测时 B 终态应等于先验均值");
    require((zero.covariance - prior.covariance).cwiseAbs().maxCoeff() < 1e-12, "零观测时 B 协方差应等于先验协方差");
    std::cout << "[PASS] prior_single_count: single_pos_diff=" << single_diff * 1000.0 << "mm multi_pos_diff="
              << multi_diff * 1000.0 << "mm zero_obs=exact\n";
}

// ===== 3. A 组半途写图分裂 vs B 组单次原子提交 =====
void test_serial_split_vs_joint_commit() {
    JointNavState truth; truth.R = Eigen::Matrix3d::Identity(); truth.p = V3(1.0, 0.0, 0.0);
    JointPrior prior; prior.state.R = Eigen::Matrix3d::Identity(); prior.state.p = V3(1.1, 0.0, 0.0);
    prior.covariance = diagonal_covariance(0.005, 0.10, 0.05, 1e-3, 2e-3);  // 先验含 +0.10m 前向漂移
    StaticTrustTable trust(StaticTrustConfig{1.0, 0.5, 1.0, 0.0, 0.5});
    const GrayImageView image = smooth_image(64, 64, 2.6, 0.8);
    JointFrameCamera camera = side_camera(&image, 100.0, 32.0, 32.0);
    JointFrameObservations observations;
    add_corridor_lidar(truth, observations);
    const uint64_t visual_surface = encode_surface_id_from_point(V3(1.0, 1.5, 0.0), 0.5);
    observations.visual.push_back(make_patch(image, camera, truth, 1.5, 32.0, 32.0, visual_surface, 10.0));
    JointEstimatorConfig config; config.lidar_cfg.max_selected = 64; config.lidar_expanded_budget = 64;
    const FrameMeasurementPlan plan = plan_frame_measurements(prior, observations, camera, trust, config);
    require(plan.diagnosis.status == ObservabilityStatus::TrueGeometricDegeneracy,
            "走廊法向仅横向/垂向时应诊断为真实几何退化");
    require(plan.visual_reinforced && plan.visual_indices.size() == 1 && plan.weak_visual_information > 1.0,
            "退化走廊应由弱向视觉因子补强");
    const SerialIekfResult serial = run_serial_iekf_frame(prior, observations, camera, trust, config);
    const JointIteratedResult joint = run_joint_iterated_frame(prior, observations, camera, trust, config);
    require(serial.lidar_selected == 10 && serial.visual_selected == 1 && joint.lidar_selected == 10 &&
                joint.visual_selected == 1, "A/B 组因子数与计划不符");
    // LiDAR 无法修正前向，x_L 应停留在先验前向 1.10m；视觉把 x_V 拉回真值 1.00m。
    require((serial.lidar_state.p - prior.state.p).norm() < 1e-6, "LiDAR-only 半途位姿不应修正不可观前向");
    const double prior_error = std::abs(prior.state.p.x() - truth.p.x());
    const double lidar_error = std::abs(serial.lidar_state.p.x() - truth.p.x());
    const double joint_error = std::abs(joint.state.p.x() - truth.p.x());
    const double forward_split = std::abs(serial.visual_state.p.x() - serial.lidar_state.p.x());
    const double pose_split_3d = (serial.visual_state.p - serial.lidar_state.p).norm();
    require(lidar_error > 0.05 && forward_split > 0.05 && pose_split_3d > 0.05,
            "A 组半途写图前向/三维分裂应显著大于 5mm");
    // 共享表面分裂：对相同传感器点分别施加 x_L 与 x_V，统计三维与法向 RMS。
    double split_3d_sum = 0.0, split_normal_sum = 0.0; size_t split_count = 0;
    const auto accumulate_split = [&](const V3 &point_I, const V3 &normal) {
        const V3 world_L = serial.lidar_state.R * point_I + serial.lidar_state.p;
        const V3 world_V = serial.visual_state.R * point_I + serial.visual_state.p;
        const V3 difference = world_V - world_L;
        split_3d_sum += difference.squaredNorm();
        split_normal_sum += std::pow(normal.normalized().dot(difference), 2);
        ++split_count;
    };
    for (const auto &obs : observations.lidar) accumulate_split(obs.point_I, obs.normal_W);
    for (const auto &obs : observations.visual) {
        for (size_t k = 0; k < kJointVisualPatchPixels; ++k) {
            accumulate_split(truth.R.transpose() * (obs.reference_points_W[k] - truth.p), V3(0.0, 1.0, 0.0));
        }
    }
    const double split_3d_rms = std::sqrt(split_3d_sum / static_cast<double>(split_count));
    const double split_normal_rms = std::sqrt(split_normal_sum / static_cast<double>(split_count));
    require(split_3d_rms > 0.05, "A 组共享表面三维分裂 RMS 应显著大于 5mm");
    require(split_normal_rms < 0.005, "侧墙/顶地面法向垂直于前向，法向分裂应接近零");
    // 另加带前向法向的共享表面：其法向分裂直接暴露半途写图的前向误差。
    const V3 front_point_I(0.9, 0.4, 0.3);
    const V3 front_L = serial.lidar_state.R * front_point_I + serial.lidar_state.p;
    const V3 front_V = serial.visual_state.R * front_point_I + serial.visual_state.p;
    const double front_normal_split = std::abs(front_V.x() - front_L.x());
    require(front_normal_split > 0.05, "带前向法向共享表面的法向分裂应暴露 A 组写图误差");
    // B 组：单一联合状态同时满足 LiDAR 与视觉，前向误差显著小于先验与 A 的 x_L。
    require(joint_error < 0.25 * prior_error && joint_error < 0.1 * lidar_error && joint_error < 0.01,
            "B 组前向误差应显著小于先验与 A 组 x_L，并进入厘米级以内");
    require(joint_error < 0.05 * forward_split, "B 组前向误差应远小于 A 组前向分裂");
    // B 状态单一：以联合目标代价检验其同时拟合 L/V；写图分裂恒为 0（无半途位姿）。
    const double cost_lidar = joint_cost(prior, observations, camera, trust, serial.lidar_state);
    const double cost_visual = joint_cost(prior, observations, camera, trust, serial.visual_state);
    const double cost_joint = joint_cost(prior, observations, camera, trust, joint.state);
    require(cost_joint < 0.02 * cost_lidar, "B 联合状态总代价应远低于 A 组半途 x_L 状态");
    require(cost_joint <= cost_visual * 1.001 + 1e-9, "B 联合状态代价不应劣于 A 组 x_V");
    // 在同一真实表面键上核验输出地图的水位、位姿及迭代耗尽时的零写入。
    observations.lidar.front().surface_id = visual_surface;
    auto &patch = observations.visual.front();
    patch.observed_patch.assign(patch.reference_intensity.begin(), patch.reference_intensity.end());
    UnifiedReversibleMap serial_map, joint_map;
    const JointMapTarget a{serial_map, 1, 100}, b{joint_map, 1, 100};
    const auto split = run_serial_iekf_frame(prior, observations, camera, trust, config, &a);
    const auto committed = run_joint_iterated_frame(prior, observations, camera, trust, config, nullptr, nullptr, &b);
    require(serial_map.current_metadata().observation_watermark == 2 && split.map_write.commits == 2 &&
                split.map_write.shared_points == 1 && split.map_write.split_3d_sq > 0.05 * 0.05,
            "串行更新必须留下两个已提交批次，且共享表面有显著分裂");
    require(committed.converged && joint_map.current_metadata().observation_watermark == 1 &&
                committed.map_write.commits == 1 && committed.map_write.shared_points == 1 &&
                committed.map_write.split_3d_sq == 0.0, "联合更新只能在收敛后写入同一批次");
    const auto surface = joint_map.get_surface(visual_surface);
    const auto &point = observations.lidar.front().point_I;
    require(surface && (surface->center_W - (committed.state.R * point + committed.state.p)).norm() < 1e-10,
            "联合地图未使用最终收敛位姿");
    JointEstimatorConfig one = config;
    one.max_iterations = 1;
    const JointMapTarget next{joint_map, 2, 200};
    const auto limited = run_joint_iterated_frame(prior, observations, camera, trust, one, nullptr, nullptr, &next);
    require(!limited.converged && !limited.map_write.commits &&
                joint_map.current_metadata().observation_watermark == 1, "未收敛帧不得写入地图");
    observations.calibration_revision = 2;
    require_throws<std::runtime_error>([&]() {
        (void)run_joint_iterated_frame(prior, observations, camera, trust, config, nullptr, nullptr, &next);
    }, "标定错版必须整批拒收");
    require(joint_map.current_metadata().observation_watermark == 1 &&
                !joint_map.get_raw_cluster(visual_surface, 2), "批次拒收不能留下半帧激光数据");
    // 激光未获正几何准入时仍参与定位，只允许提交视觉，纯激光帧不提交空批次。
    observations.calibration_revision = 1;
    observations.map_lidar_admitted = false;
    UnifiedReversibleMap visual_only;
    const JointMapTarget restricted{visual_only, 1, 100};
    const auto filtered = run_joint_iterated_frame(prior, observations, camera, trust, config, nullptr, nullptr,
                                                   &restricted);
    require(filtered.lidar_selected == committed.lidar_selected && filtered.map_write.commits == 1 &&
                filtered.map_write.shared_points == 0 && !visual_only.get_surface(visual_surface) &&
                (filtered.state.p - committed.state.p).norm() < 1e-12, "未准入激光只能参与估计");
    observations.visual.clear();
    const auto empty = run_serial_iekf_frame(prior, observations, camera, trust, config, &restricted);
    require(!empty.map_write.commits && visual_only.current_metadata().observation_watermark == 1,
            "无视觉且激光未准入时不能提交空批次");
    std::cout << "[PASS] serial_vs_joint: A_fwd_split=" << forward_split * 1000.0 << "mm A_3d_rms="
              << split_3d_rms * 1000.0 << "mm A_normal_rms=" << split_normal_rms * 1000.0
              << "mm front_normal_split=" << front_normal_split * 1000.0 << "mm B_fwd_err="
              << joint_error * 1000.0 << "mm cost(B/A_L/A_V)=" << cost_joint << "/" << cost_lidar << "/"
              << cost_visual << "\n";
}

// ===== 4. SelectionCoverageDeficit 与 TrueGeometricDegeneracy 分离、预算扩充与弱向视觉调度 =====
void test_degeneracy_separation_and_visual_scheduling() {
    JointNavState state; state.R = Eigen::Matrix3d::Identity(); state.p = V3::Zero();
    JointPrior prior; prior.state = state; prior.covariance = diagonal_covariance(0.02, 0.05, 0.05, 1e-3, 2e-3);
    StaticTrustTable trust;
    JointFrameCamera invalid_camera;
    // --- 4a. 六方向非共线候选使 H_candidate 满秩；小预算覆盖不足，扩充预算后恢复良态。
    JointFrameObservations coverage;
    const double pv = 5e-5, sv = 2.5e-5, mv = 2.5e-5;
    coverage.lidar.push_back(zero_residual_lidar(state, V3(0.0, 1.4, 1.8), V3(1, 0, 0), pv, sv, mv, V3(0.01, 0, 0)));
    coverage.lidar.push_back(zero_residual_lidar(state, V3(0.0, -1.2, 1.6), V3(-1, 0, 0), pv, sv, mv, V3(0.02, 0, 0)));
    coverage.lidar.push_back(zero_residual_lidar(state, V3(1.9, 0.0, 1.5), V3(0, 1, 0), pv, sv, mv, V3(0, 0.01, 0)));
    coverage.lidar.push_back(zero_residual_lidar(state, V3(-1.7, 0.0, 1.7), V3(0, -1, 0), pv, sv, mv, V3(0, 0.02, 0)));
    coverage.lidar.push_back(zero_residual_lidar(state, V3(1.5, 1.8, 0.0), V3(0, 0, 1), pv, sv, mv, V3(0, 0, 0.01)));
    coverage.lidar.push_back(zero_residual_lidar(state, V3(-1.4, -1.7, 0.0), V3(0, 0, -1), pv, sv, mv, V3(0, 0, 0.02)));
    std::vector<LidarCandidate> coverage_candidates;
    for (const auto &obs : coverage.lidar) {
        LidarCandidate candidate;
        candidate.surface_id = obs.surface_id; candidate.jacobian = lidar_pose_jacobian(state, obs);
        candidate.residual_m = evaluate_lidar_residual(state, obs);
        candidate.point_var_m2 = obs.point_var_m2; candidate.surface_proj_var_m2 = obs.surface_proj_var_m2;
        candidate.model_var_m2 = obs.model_var_m2; coverage_candidates.push_back(candidate);
    }
    const Eigen::Matrix<double, 6, 6> pose_covariance = prior.covariance.topLeftCorner<6, 6>();
    LidarSelectionConfig small_config; small_config.max_selected = 3; small_config.info_threshold = 20.0;
    const LidarDiagnosisResult small = select_lidar_and_diagnose(coverage_candidates, pose_covariance, small_config);
    require(small.status == ObservabilityStatus::SelectionCoverageDeficit && small.selected_indices.size() == 3,
            "小预算下满秩候选应诊断为选择覆盖不足且只选 3 点");
    require(small.evals_candidate(0) >= small_config.info_threshold, "满秩候选 H_candidate 最小特征值应达阈值");
    require(small.evals_selected(0) < small_config.info_threshold, "小预算 H_selected 最小特征值应低于阈值");
    LidarSelectionConfig full_config = small_config; full_config.max_selected = 8;
    const LidarDiagnosisResult full = select_lidar_and_diagnose(coverage_candidates, pose_covariance, full_config);
    require(full.status == ObservabilityStatus::WellConditioned && full.selected_indices.size() == 6,
            "预算充足后同一候选集应恢复良态");
    JointEstimatorConfig coverage_config;
    coverage_config.lidar_cfg.max_selected = 3; coverage_config.lidar_cfg.info_threshold = 20.0;
    coverage_config.lidar_expanded_budget = 8;
    const FrameMeasurementPlan coverage_plan =
        plan_frame_measurements(prior, coverage, invalid_camera, trust, coverage_config);
    require(coverage_plan.lidar_budget_expanded, "覆盖不足后应触发 LiDAR 预算扩充");
    require(coverage_plan.diagnosis.status == ObservabilityStatus::WellConditioned,
            "预算扩充后诊断状态应恢复 WellConditioned");
    require(coverage_plan.lidar_indices.size() == 6 &&
                coverage_plan.diagnosis.evals_selected(0) >= coverage_config.lidar_cfg.info_threshold,
            "预算扩充后选点数与 H_selected 最小特征值均应提升");
    // --- 4b. 仅 ±x/±y 法向使 z 平移真退化；弱向视觉应选沿 z 的中等梯度块而非正交大梯度块。
    JointFrameObservations degenerate;
    const double pv2 = 9e-5, sv2 = 4e-5, mv2 = 1e-5;
    degenerate.lidar.push_back(zero_residual_lidar(state, V3(0.0, 1.0, 1.2), V3(1, 0, 0), pv2, sv2, mv2, V3(0.01, 0, 0)));
    degenerate.lidar.push_back(zero_residual_lidar(state, V3(0.0, -0.9, 1.4), V3(1, 0, 0), pv2, sv2, mv2, V3(0.01, 0.1, 0)));
    degenerate.lidar.push_back(zero_residual_lidar(state, V3(0.0, 0.8, 1.5), V3(-1, 0, 0), pv2, sv2, mv2, V3(0.02, 0, 0)));
    degenerate.lidar.push_back(zero_residual_lidar(state, V3(0.0, -0.7, 1.1), V3(-1, 0, 0), pv2, sv2, mv2, V3(0.02, 0.1, 0)));
    degenerate.lidar.push_back(zero_residual_lidar(state, V3(1.2, 0.0, 1.3), V3(0, 1, 0), pv2, sv2, mv2, V3(0, 0.01, 0)));
    degenerate.lidar.push_back(zero_residual_lidar(state, V3(-1.1, 0.0, 1.2), V3(0, 1, 0), pv2, sv2, mv2, V3(0, 0.02, 0)));
    degenerate.lidar.push_back(zero_residual_lidar(state, V3(1.0, 0.0, 1.5), V3(0, -1, 0), pv2, sv2, mv2, V3(0.01, 0.02, 0)));
    degenerate.lidar.push_back(zero_residual_lidar(state, V3(-1.3, 0.0, 1.1), V3(0, -1, 0), pv2, sv2, mv2, V3(0.01, 0.03, 0)));
    GrayImageView dummy_output; dummy_output.width = 8; dummy_output.height = 8; dummy_output.intensities.assign(64, 128.0f);
    JointFrameCamera forward_camera;
    forward_camera.valid = true; forward_camera.fx = 100.0; forward_camera.fy = 100.0;
    forward_camera.cx = 32.0; forward_camera.cy = 32.0;
    forward_camera.R_CI << 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0;  // 相机朝 +x
    forward_camera.t_CI = V3::Zero(); forward_camera.image = &dummy_output;
    const auto camera_point = [&](double u, double v, double depth) -> V3 {
        const V3 p_C((u - forward_camera.cx) / forward_camera.fx * depth,
                     (v - forward_camera.cy) / forward_camera.fy * depth, depth);
        return state.R * forward_camera.R_CI.transpose() * (p_C - forward_camera.t_CI) + state.p;
    };
    const auto make_visual = [&](double u, double v, double grad_u, double grad_v, uint64_t surface_id) {
        VisualPhotometricObservation obs;
        obs.surface_id = surface_id; obs.visual_point_id = static_cast<uint64_t>(u + 100.0 * v);
        obs.center_W = camera_point(u, v, 2.0); obs.observed_uv = Eigen::Vector2d(u, v);
        obs.observed_grad_uv = Eigen::Vector2d(grad_u, grad_v); obs.intensity_sigma = 2.0;
        for (auto &point : obs.reference_points_W) point = camera_point(u, v, 2.0);
        return obs;
    };
    const uint64_t surface_a = encode_surface_id_from_point(V3(1.0, 0.0, 0.0), 0.5);
    const uint64_t surface_b = encode_surface_id_from_point(V3(1.0, 1.0, 0.0), 0.5);
    degenerate.visual.push_back(make_visual(32.0, 32.0, 10.0, 0.0, surface_a));  // 大梯度纯 u，位于光轴中心
    degenerate.visual.push_back(make_visual(48.0, 20.0, 0.0, 3.0, surface_b));   // 中等梯度纯 v，沿弱向 z
    JointEstimatorConfig degenerate_config;
    degenerate_config.lidar_cfg.max_selected = 400; degenerate_config.lidar_expanded_budget = 400;
    const FrameMeasurementPlan degenerate_plan =
        plan_frame_measurements(prior, degenerate, forward_camera, trust, degenerate_config);
    require(degenerate_plan.diagnosis.status == ObservabilityStatus::TrueGeometricDegeneracy,
            "仅 x/y 法向候选应诊断为真实几何退化");
    require(degenerate_plan.diagnosis.weak_basis_U_w.cols() == 1 &&
                std::abs(degenerate_plan.diagnosis.weak_basis_U_w(5, 0)) > 0.999,
            "真退化弱基应仅含平移 z 方向");
    require(degenerate_plan.visual_reinforced && degenerate_plan.visual_indices.size() == 1 &&
                degenerate_plan.visual_indices[0] == 1,
            "弱向视觉应选沿弱向 z 的中等梯度块而非正交大梯度块");
    require(degenerate_plan.weak_visual_information > 1.0, "弱向视觉信息应严格为正");
    // 三模式对比：6 个候选（3 弱向对齐、3 大梯度正交），预算 4、每表面上限 2、网格 64px。
    const std::array<std::array<double, 5>, 6> specs = {{
        {32.0, 32.0, 10.0, 0.0, 0.0}, {96.0, 32.0, 0.0, 3.0, 0.0}, {160.0, 32.0, 9.0, 0.0, 0.0},
        {32.0, 96.0, 0.0, 2.5, 1.0}, {96.0, 96.0, 8.0, 0.0, 1.0}, {160.0, 96.0, 0.0, 4.0, 1.0},
    }};
    std::vector<VisualPatchCandidate> candidates;
    for (size_t i = 0; i < specs.size(); ++i) {
        VisualPatchCandidate candidate;
        candidate.patch_id = i; candidate.surface_id = specs[i][4] < 0.5 ? surface_a : surface_b;
        candidate.point_world = camera_point(specs[i][0], specs[i][1], 2.0);
        candidate.pixel_uv = Eigen::Vector2d(specs[i][0], specs[i][1]);
        candidate.image_grad = Eigen::Vector2d(specs[i][2], specs[i][3]);
        candidate.fx = 100.0; candidate.fy = 100.0; candidate.intensity_sigma = 2.0; candidate.quality_ok = true;
        candidates.push_back(candidate);
    }
    Eigen::Isometry3d T_W_B = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d T_C_B = Eigen::Isometry3d::Identity(); T_C_B.linear() = forward_camera.R_CI;
    VisualSelectionConfig visual_config;
    visual_config.base_budget = 4; visual_config.degeneracy_extra_budget = 0;
    visual_config.max_per_surface = 2; visual_config.grid_cell_px = 64;
    const auto select = [&](VisualSelectionMode mode, uint64_t seed, const VisualSelectionConfig &cfg) {
        return select_visual_patch_indices(candidates, T_W_B, T_C_B, degenerate_plan.diagnosis, cfg, mode, seed);
    };
    const auto has = [](const std::vector<size_t> &picked, size_t index) {
        return std::find(picked.begin(), picked.end(), index) != picked.end();
    };
    const auto weak = select(VisualSelectionMode::WeakSubspace, 7, visual_config);
    const auto gradient = select(VisualSelectionMode::GradientMagnitude, 7, visual_config);
    require(weak.size() == 3 && has(weak, 1) && has(weak, 3) && has(weak, 5) && !has(weak, 0) && !has(weak, 2) &&
                !has(weak, 4), "弱向模式应选中全部弱向对齐块并排除正交大梯度块");
    require(gradient.size() == 4 && has(gradient, 0) && has(gradient, 2) && has(gradient, 4) && has(gradient, 5) &&
                !has(gradient, 1) && !has(gradient, 3), "梯度模式应按梯度幅值优先选满预算并排除中等梯度弱向块");
    const auto random_a = select(VisualSelectionMode::Random, 7, visual_config);
    const auto random_b = select(VisualSelectionMode::Random, 7, visual_config);
    const auto random_other = select(VisualSelectionMode::Random, 99, visual_config);
    require(random_a == random_b && random_a != random_other && random_a != weak && random_a != gradient,
            "随机模式应同 seed 确定、不同 seed 变化且不退化为确定性排序");
    const auto check_constraints = [&](const std::vector<size_t> &picked, size_t budget, size_t surface_cap) {
        require(picked.size() <= budget, "选点数超过预算上限");
        std::array<size_t, 2> counts{{0, 0}};
        std::array<int64_t, 6> cells{{-1, -1, -1, -1, -1, -1}};
        for (size_t index : picked) {
            require(index < candidates.size(), "选点下标越界");
            const int gx = static_cast<int>(std::floor(candidates[index].pixel_uv.x() / 64.0));
            const int gy = static_cast<int>(std::floor(candidates[index].pixel_uv.y() / 64.0));
            const int64_t cell = (static_cast<int64_t>(gx) << 32) ^ static_cast<uint32_t>(gy);
            require(std::count(cells.begin(), cells.end(), cell) == 0, "同一像面网格重复选点");
            for (size_t c = 0; c < cells.size(); ++c) if (cells[c] < 0) { cells[c] = cell; break; }
            const size_t slot = candidates[index].surface_id == surface_a ? 0 : 1;
            require(++counts[slot] <= surface_cap, "同一表面选点数超过每表面上限");
        }
    };
    check_constraints(random_a, 4, 2);
    VisualSelectionConfig tight = visual_config; tight.base_budget = 3; tight.max_per_surface = 1;
    check_constraints(select(VisualSelectionMode::GradientMagnitude, 7, tight), 3, 1);
    check_constraints(select(VisualSelectionMode::Random, 7, tight), 3, 1);
    VisualSelectionConfig one = visual_config; one.base_budget = 1;
    const auto gradient_one = select(VisualSelectionMode::GradientMagnitude, 7, one);
    require(gradient_one.size() == 1 && gradient_one[0] == 0, "预算为 1 时梯度模式应选最大梯度块");
    std::cout << "[PASS] degeneracy: deficit_cand=" << small.evals_candidate(0) << " deficit_sel="
              << small.evals_selected(0) << " expanded_status=" << static_cast<int>(coverage_plan.diagnosis.status)
              << " weak_info=" << degenerate_plan.weak_visual_information << "\n";
}

// ===== 5. J_V D U_w 弱向选点端到端优于仅按梯度幅值选点 =====
void test_weak_visual_beats_gradient_magnitude() {
    JointNavState truth; truth.R = Eigen::Matrix3d::Identity(); truth.p = V3(1.0, 0.0, 0.0);
    JointPrior prior; prior.state.R = Eigen::Matrix3d::Identity(); prior.state.p = V3(1.1, 0.0, 0.0);
    prior.covariance = diagonal_covariance(0.005, 0.10, 0.05, 1e-3, 2e-3);
    StaticTrustTable trust(StaticTrustConfig{1.0, 0.5, 1.0, 0.0, 0.5});
    // 合成 640x480 图像：左区 u 梯度 2.6（弱向前向），右区 v 梯度 10（正交大梯度）。
    const int width = 640, height = 480;
    GrayImageView image; image.width = width; image.height = height;
    image.intensities.resize(static_cast<size_t>(width) * static_cast<size_t>(height));
    for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
        double blend = 0.0;
        if (x >= 170) blend = 1.0;
        else if (x > 150) { const double t = static_cast<double>(x - 150) / 20.0; blend = t * t * (3.0 - 2.0 * t); }
        image.intensities[static_cast<size_t>(y) * width + x] = static_cast<float>(
            100.0 + 2.6 * x * (1.0 - blend) + 10.0 * y * blend);
    }
    JointFrameCamera camera = side_camera(&image, 200.0, 320.0, 240.0);
    JointFrameObservations observations; add_corridor_lidar(truth, observations);
    const uint64_t weak_surface_a = encode_surface_id_from_point(V3(-2.0, 1.5, 0.0), 0.5);
    const uint64_t weak_surface_b = encode_surface_id_from_point(V3(-3.0, 1.5, 0.0), 0.5);
    int weak_index = 0;
    for (double uc : {32.0, 96.0}) for (double vc : {64.0, 192.0, 320.0}) {
        observations.visual.push_back(make_patch(image, camera, truth, 1.5, uc, vc,
                                                 weak_index % 2 == 0 ? weak_surface_a : weak_surface_b, 10.0));
        ++weak_index;
    }
    // 40 个正交大梯度块铺满 7x6 网格中的 40 个像元格，分属 10 个表面（每表面 4 块）。
    int orth_index = 0;
    for (double vc : {32.0, 96.0, 160.0, 224.0, 288.0, 352.0}) {
        for (double uc : {224.0, 288.0, 352.0, 416.0, 480.0, 544.0, 608.0}) {
            if (orth_index >= 40) break;
            const uint64_t surface_id = encode_surface_id_from_point(
                V3(1.0 + 0.5 * static_cast<double>(orth_index / 4), 2.0, 3.0), 0.5);
            observations.visual.push_back(make_patch(image, camera, truth, 1.5, uc, vc, surface_id, 10.0));
            ++orth_index;
        }
    }
    require(observations.visual.size() == 46 && observations.lidar.size() == 10, "端到端弱向对照观测数量不符");
    JointEstimatorConfig config; config.lidar_cfg.max_selected = 64; config.lidar_expanded_budget = 64;
    const auto run_mode = [&](VisualSelectionMode mode, FrameMeasurementPlan *plan_out,
                              JointIteratedResult *result_out) {
        JointEstimatorConfig mode_config = config; mode_config.visual_mode = mode;
        *plan_out = plan_frame_measurements(prior, observations, camera, trust, mode_config);
        *result_out = run_joint_iterated_frame(prior, observations, camera, trust, mode_config);
    };
    FrameMeasurementPlan weak_plan, gradient_plan;
    JointIteratedResult weak_result, gradient_result;
    run_mode(VisualSelectionMode::WeakSubspace, &weak_plan, &weak_result);
    run_mode(VisualSelectionMode::GradientMagnitude, &gradient_plan, &gradient_result);
    require(weak_plan.diagnosis.status == ObservabilityStatus::TrueGeometricDegeneracy &&
                gradient_plan.diagnosis.status == ObservabilityStatus::TrueGeometricDegeneracy,
            "前向退化走廊在两模式下均应诊断为真实几何退化");
    require(weak_plan.visual_indices.size() == 6 && weak_plan.visual_reinforced,
            "弱向模式应只选中 6 个弱向对齐块");
    require(gradient_plan.visual_indices.size() == 32, "梯度模式预算 32 应被 40 个正交大梯度块占满");
    require(weak_plan.weak_visual_information > 1000.0, "弱向模式应累加显著弱向信息");
    require(gradient_plan.weak_visual_information < 1e-6, "梯度模式选中的正交块对前向弱向信息应接近零");
    require(weak_result.visual_selected == 6 && gradient_result.visual_selected == 32,
            "两种模式的视觉因子数应与计划一致");
    const double weak_forward_error = std::abs(weak_result.state.p.x() - truth.p.x());
    const double gradient_forward_error = std::abs(gradient_result.state.p.x() - truth.p.x());
    require(weak_forward_error < 0.005, "弱向模式端到端前向误差应小于 5mm");
    require(gradient_forward_error > 0.09, "梯度模式无法约束前向，误差应保留约 100mm");
    require(weak_forward_error < 0.1 * gradient_forward_error, "弱向模式前向误差应严格小于梯度模式的十分之一");
    require((weak_result.state.p - prior.state.p).norm() > 0.05, "弱向模式应把前向状态从先验拉回真值");
    require((gradient_result.state.p - prior.state.p).norm() < 1e-9, "梯度模式无前向信息时不应凭空移动前向状态");
    std::cout << "[PASS] weak_vs_gradient: weak_fwd_err=" << weak_forward_error * 1000.0
              << "mm gradient_fwd_err=" << gradient_forward_error * 1000.0
              << "mm weak_info=" << weak_plan.weak_visual_information
              << " gradient_info=" << gradient_plan.weak_visual_information << "\n";
}

// ===== 6. C 组：七帧可撤销滑窗按精确 SurfaceId 撤销（零 10cm 近邻依赖）=====
void test_retractable_window_exact_surface_id() {
    // A、B 世界位置相距 2cm（同一 10cm 邻域）但跨越 0.5m 体素边界，因此是两个不同合法 SurfaceId。
    const V3 position_a(0.49, 0.25, 0.25), position_b(0.51, 0.25, 0.25);
    const uint64_t id_a = encode_surface_id_from_point(position_a, 0.5);
    const uint64_t id_b = encode_surface_id_from_point(position_b, 0.5);
    const uint64_t id_absent = encode_surface_id_from_point(V3(5.0, 5.0, 5.0), 0.5);
    VoxelKey voxel_a, voxel_b; uint8_t slot_a = 0, slot_b = 0;
    require(is_valid_surface_id(id_a) && is_valid_surface_id(id_b) && id_a != id_b, "A/B 应为不同合法 SurfaceId");
    require(decode_surface_id(id_a, voxel_a, slot_a) && decode_surface_id(id_b, voxel_b, slot_b) &&
                std::abs(voxel_b.x - voxel_a.x) == 1 && (position_b - position_a).norm() < 0.1,
            "A/B 应处于同一 10cm 邻域但分属相邻体素");
    const GrayImageView image = smooth_image(64, 64, 2.8, 0.8);
    JointFrameCamera camera = side_camera(&image, 100.0, 32.0, 32.0);
    const JointEstimatorConfig estimator_config;
    // 合成 IMU：1 m/s 沿 +x 匀速，每帧 0.1s（6 采样点、5 段 0.02s），7 节点锚点间隔 0.1m。
    const ConstantVelocitySequence sequence = make_constant_velocity_sequence();
    const std::vector<JointNavState> &anchors = sequence.anchors;
    const std::vector<InertialRows> &edges = sequence.edges;
    const M15 prior_covariance = diagonal_covariance(0.02, 0.05, 0.05, 1e-3, 1e-3);
    // 因子布局：node1=A(L 近端)，node2=A(V 近端)+B(L 近端)，node3=B(V 近端)，node6=A(L+V 远距 0.5m)。
    std::vector<std::vector<Factor>> factors(7);
    factors[1].push_back(make_lidar_factor(to_inertial_state(anchors[1]), id_a, 0.15));
    factors[2].push_back(make_visual_factor(to_inertial_state(anchors[2]), id_a, image, camera, estimator_config));
    factors[2].push_back(make_lidar_factor(to_inertial_state(anchors[2]), id_b, 0.12));
    factors[3].push_back(make_visual_factor(to_inertial_state(anchors[3]), id_b, image, camera, estimator_config));
    factors[6].push_back(make_lidar_factor(to_inertial_state(anchors[6]), id_a, 0.18));
    factors[6].push_back(make_visual_factor(to_inertial_state(anchors[6]), id_a, image, camera, estimator_config));
    for (const auto &node_factors : factors) for (const auto &record : node_factors) {
        require(record.gram.allFinite() && record.gram.norm() > 1.0, "因子 PoseGram 应为非零有限矩阵");
    }
    const auto stamp = [](int i) { return static_cast<int64_t>(i) * 100000000LL; };
    RetractableJointWindow window;
    window.reset(stamp(0), anchors[0], prior_covariance, factors[0]);
    for (int i = 1; i < 7; ++i) window.append(stamp(i), edges[i], anchors[i], factors[i]);
    require(window.size() == 7 && window.lag_size() == 7, "滑窗应装载 7 个节点");
    const std::vector<LagVector> initial_solution = window.solve();
    require(initial_solution.size() == 7 && window.last_eliminations() == 7, "首次完整求解应消元 7 个节点");
    for (const auto &delta : initial_solution) require(delta.allFinite(), "首次求解增量应有限");
    // 撤销 A：仅精确匹配 A 的 L/V 因子（含 node6 的 0.5m 远距因子），B 因子保持。
    const RetractableJointWindow::RetractionResult removed = window.retract_surface(id_a);
    require(removed.removed_lidar == 2 && removed.removed_visual == 2 && removed.removed_nodes == 3,
            "撤销 A 应移除 2 L + 2 V 因子并改动 node1/node2/node6 共 3 个节点");
    require(window.retraction_events() == 1 && window.retracted_lidar() == 2 && window.retracted_visual() == 2,
            "撤销事件的累计计数不符");
    require(window.last_eliminations() == 7, "retract_surface 本身不触发 solve，消元数应保持上次值");
    const auto &nodes = window.nodes();
    require(nodes[1].factors.empty() && nodes[6].factors.empty(), "A 的近端与 0.5m 远距因子应全部移除");
    require(nodes[2].factors.size() == 1 && nodes[2].factors[0].surface_id == id_b && !nodes[2].factors[0].visual &&
                nodes[3].factors.size() == 1 && nodes[3].factors[0].surface_id == id_b && nodes[3].factors[0].visual,
            "2cm 近邻不同 ID 的 B 因子不应被误撤（node2 留 B(L)，node3 留 B(V)）");
    require(nodes[0].factors.empty() && nodes[4].factors.empty() && nodes[5].factors.empty(), "未涉及节点不应被改动");
    for (const auto &node : nodes) {
        PoseGram expected = PoseGram::Zero();
        for (const auto &record : node.factors) expected += record.gram;
        expected = 0.5 * (expected + expected.transpose());
        require((node.coarse_gram - expected).norm() < 1e-12, "节点 coarse_gram 应等于剩余因子之和");
    }
    const std::vector<LagVector> after = window.solve();
    const size_t incremental_eliminations = window.last_eliminations();
    require(after.size() == 7, "撤销后求解应返回 7 维节点增量");
    for (const auto &delta : after) require(delta.allFinite(), "撤销后求解增量应有限");
    require(incremental_eliminations == 6, "最早被改节点为 node1，增量重算应只消元 7-1=6 个节点");
    // 用仅含剩余因子的全新窗口重放同一惯性边，验证撤销后求解与剩余因子完全一致。
    RetractableJointWindow reference;
    reference.reset(stamp(0), anchors[0], prior_covariance, {});
    for (int i = 1; i < 7; ++i) reference.append(stamp(i), edges[i], anchors[i], nodes[i].factors);
    const std::vector<LagVector> expected_solution = reference.solve();
    require(reference.last_eliminations() == 7, "参考窗口首次求解应消元 7 个节点");
    double solution_difference = 0.0;
    for (int i = 0; i < 7; ++i) {
        solution_difference = std::max(solution_difference, (after[i] - expected_solution[i]).cwiseAbs().maxCoeff());
    }
    require(solution_difference < 1e-9, "撤销后求解应与仅含剩余因子的重放窗口一致");
    // estimate：中心/延迟节点（index 3）与在线末节点（index 6）均有限且位姿不同。
    const JointNavState center_estimate = window.estimate(3, after[3]);
    const JointNavState online_estimate = window.estimate(6, after[6]);
    const JointNavState first_estimate = window.estimate(0, after[0]);
    require(center_estimate.p.allFinite() && center_estimate.R.allFinite() && online_estimate.p.allFinite() &&
                online_estimate.R.allFinite(), "中心延迟与在线末节点估计均应有限");
    require((center_estimate.R.transpose() * center_estimate.R - Eigen::Matrix3d::Identity()).norm() < 1e-9 &&
                std::abs(center_estimate.R.determinant() - 1.0) < 1e-9 &&
                std::abs(online_estimate.R.determinant() - 1.0) < 1e-9, "estimate 旋转应保持严格 SO(3)");
    require((online_estimate.p - center_estimate.p).norm() > 0.2 &&
                (center_estimate.p - first_estimate.p).norm() > 0.2, "不同节点估计位姿应反映各帧锚点差异");
    // 幂等：再次撤销 A 应 0 移除且不新增事件。
    const RetractableJointWindow::RetractionResult repeat = window.retract_surface(id_a);
    require(repeat.removed_lidar == 0 && repeat.removed_visual == 0 && repeat.removed_nodes == 0 &&
                window.retraction_events() == 1 && window.retracted_lidar() == 2 && window.retracted_visual() == 2,
            "重复撤销 A 应为幂等零移除且不新增事件");
    // 非法 ID（0、未编码 12345）拒绝且不撤因子；合法但窗口内无因子的 ID 返回零移除。
    const auto invalid_zero = window.retract_surface(0);
    const auto invalid_small = window.retract_surface(12345);
    const auto valid_absent = window.retract_surface(id_absent);
    require(invalid_zero.removed_lidar == 0 && invalid_zero.removed_visual == 0 && invalid_zero.removed_nodes == 0 &&
                invalid_small.removed_lidar == 0 && invalid_small.removed_visual == 0 && invalid_small.removed_nodes == 0 &&
                window.invalid_surface_rejections() == 2, "非法 SurfaceId 不应移除任何因子且应累计 2 次拒绝");
    require(valid_absent.removed_lidar == 0 && valid_absent.removed_visual == 0 && valid_absent.removed_nodes == 0 &&
                window.invalid_surface_rejections() == 2 && window.retraction_events() == 1,
            "合法但无因子的 SurfaceId 应零移除且不增加拒绝/事件");
    const std::vector<LagVector> after_invalid = window.solve();
    require(after_invalid.size() == 7 && after_invalid[6].allFinite() && window.nodes()[2].factors.size() == 1 &&
                window.nodes()[3].factors.size() == 1, "非法撤销后窗口仍应可求解且不改动剩余 B 因子");
    // 滑窗契约：非法窗长/中心下标/未 reset 追加/越界 estimate 均明确报错。
    require_throws<std::invalid_argument>([] {
        RetractableJointWindow::Config bad; bad.window = 5; RetractableJointWindow invalid_window(bad);
    }, "非 7 帧窗长应抛出 invalid_argument");
    require_throws<std::invalid_argument>([] {
        RetractableJointWindow::Config bad; bad.center_index = 7; RetractableJointWindow invalid_window(bad);
    }, "中心下标越界应抛出 invalid_argument");
    RetractableJointWindow fresh;
    require(fresh.solve().empty(), "未 reset 的窗口求解应返回空向量");
    require_throws<std::runtime_error>([&] { fresh.append(0, InertialRows{}, JointNavState{}, {}); },
                                       "未 reset 即 append 应抛出 runtime_error");
    require_throws<std::out_of_range>([&] { (void)fresh.estimate(0, LagVector::Zero()); },
                                      "空窗口越界 estimate 应抛出 out_of_range");
    require_throws<std::invalid_argument>([&] { fresh.reset(0, JointNavState{}, JointCovariance::Zero()); },
                                          "零先验协方差 reset 应抛出 invalid_argument");
    std::cout << "[PASS] retractable_window: removed(L/V/nodes)=" << removed.removed_lidar << "/"
              << removed.removed_visual << "/" << removed.removed_nodes << " last_elim_after="
              << incremental_eliminations << " replay_diff=" << solution_difference << "\n";
}

// ===== 7. ZUPT：0.5 m/s 匀速 0% 误触发 vs 真静止零漂抑制；附属表/地图/传播一致性 =====
void test_zupt_and_auxiliaries() {
    const ZuptCheckResult check = run_zupt_check();
    require(check.constant_velocity_frames == 120 && check.constant_velocity_false_triggers == 0 &&
                check.constant_velocity_false_trigger_rate == 0.0, "0.5 m/s 匀速与空白走廊 120 帧应 0 误触发");
    require(check.stationary_frames == 60 && check.stationary_triggered, "真静止 60 帧应触发 ZUPT");
    require(check.drift_without_zupt_mm > 100.0 && check.drift_with_zupt_mm > 0.0 &&
                check.drift_with_zupt_mm < 5.0 &&
                check.drift_with_zupt_mm < check.drift_without_zupt_mm * 0.1,
            "ZUPT 应把零漂抑制到无 ZUPT 的 10% 以下并保持毫米级");
    require(std::isfinite(check.velocity_covariance_trace) && check.velocity_covariance_trace > 0.0,
            "ZUPT 应保留有限正速度协方差而非硬锁零");
    require(std::isfinite(check.zupt_velocity_norm_mps) && check.zupt_velocity_norm_mps < 0.01,
            "ZUPT 后速度应被约束在静止邻域");
    // 直接构造检测器序列：匀速直行 0 触发、空白走廊（L/V 不可观）0 触发、真静止迟滞后保持触发。
    StationaryHypothesisDetector velocity_detector;
    int velocity_triggers = 0;
    for (int frame = 0; frame < 60; ++frame) {
        StationaryObservation obs;
        obs.gyro_debiased_rads = V3(0.001 * std::sin(0.3 * frame), 0.0, 0.0);
        obs.specific_force_debiased_mps2 = V3(0.0, 0.0, 9.81);
        obs.cmd_vel_mps = V3(0.5, 0.0, 0.0); obs.has_cmd_vel = true; obs.lv_observable = true;
        obs.lv_rel_shift_m = 0.05; obs.visual_parallax_px = 2.0;
        if (velocity_detector.update(obs).is_stationary) ++velocity_triggers;
    }
    require(velocity_triggers == 0, "0.5 m/s 匀速直行 60 帧应 0 误触发");
    StationaryHypothesisDetector blind_detector;
    int blind_triggers = 0; bool uncertain_flag = true;
    for (int frame = 0; frame < 60; ++frame) {
        StationaryObservation obs; obs.lv_observable = false;
        obs.specific_force_debiased_mps2 = V3(0.0, 0.0, 9.81);
        const auto decision = blind_detector.update(obs);
        if (decision.is_stationary) ++blind_triggers;
        uncertain_flag = uncertain_flag && decision.velocity_uncertain;
    }
    require(blind_triggers == 0 && uncertain_flag, "空白走廊 60 帧应 0 误触发且标记 velocity_uncertain");
    StationaryHypothesisDetector stationary_detector;
    int stationary_triggers = 0, first_trigger = -1; bool stayed_active = true;
    for (int frame = 0; frame < 60; ++frame) {
        StationaryObservation obs;
        obs.specific_force_debiased_mps2 = V3(0.0, 0.0, 9.81); obs.cmd_vel_mps = V3::Zero();
        obs.has_cmd_vel = true; obs.lv_observable = true; obs.lv_rel_shift_m = 0.0; obs.visual_parallax_px = 0.0;
        const bool stationary = stationary_detector.update(obs).is_stationary;
        if (stationary) { ++stationary_triggers; if (first_trigger < 0) first_trigger = frame; }
        else if (first_trigger >= 0) stayed_active = false;
    }
    require(first_trigger >= 2 && stationary_triggers >= 57 && stayed_active,
            "真静止应经迟滞确认后持续保持 ZUPT 触发");
    // enable_zupt=false 时 B 不追加 ZUPT：10 帧静止 + 0.05 m/s^2 前向偏差注入下对比漂移。
    const auto run_stationary_frames = [](bool enable_zupt, int *applied_count) {
        JointEstimatorConfig config; config.enable_zupt = enable_zupt; config.max_iterations = 2;
        JointNavState state;
        M15 covariance = diagonal_covariance(0.02, 0.05, 0.10, 1e-3, 1e-3);
        StationaryHypothesisDetector detector; StaticTrustTable trust;
        JointFrameObservations empty; JointFrameCamera invalid_camera;
        StationaryObservation observation;
        observation.specific_force_debiased_mps2 = V3(0.0, 0.0, 9.81);
        observation.cmd_vel_mps = V3::Zero(); observation.has_cmd_vel = true;
        observation.lv_observable = true; observation.lv_rel_shift_m = 0.0005; observation.visual_parallax_px = 0.02;
        int count = 0;
        for (int frame = 0; frame < 10; ++frame) {
            std::vector<ImuReading> samples;
            for (int s = 0; s <= 5; ++s) {
                ImuReading reading;
                reading.stamp_ns = static_cast<int64_t>(frame) * 100000000LL + static_cast<int64_t>(s) * 20000000LL;
                reading.gyro = V3::Zero(); reading.accel = V3(0.05, 0.0, 9.81);
                samples.push_back(reading);
            }
            const InertialInterval interval(samples, to_inertial_state(state));
            const JointPrior prior = propagate_prior(state, covariance, interval, V3(0, 0, -9.81), config);
            const JointIteratedResult result = run_joint_iterated_frame(
                prior, empty, invalid_camera, trust, config, &detector, &observation);
            if (result.zupt_applied) ++count;
            state = result.state; covariance = result.covariance;
        }
        if (applied_count != nullptr) *applied_count = count;
        return state.p.norm() * 1000.0;
    };
    int disabled_count = -1, enabled_count = -1;
    const double drift_disabled = run_stationary_frames(false, &disabled_count);
    const double drift_enabled = run_stationary_frames(true, &enabled_count);
    require(disabled_count == 0 && enabled_count == 8, "ZUPT 开关应分别对应 0 次与迟滞后的 8 次追加");
    require(drift_disabled > 5.0 && drift_enabled < drift_disabled * 0.1, "开启 ZUPT 应把零漂抑制到 10% 以下");
    // StaticTrustTable：动态证据跌破阈值触发一次撤回事件，非法 ID 忽略，静态证据可恢复。
    StaticTrustTable trust;
    const uint64_t trust_id = encode_surface_id_from_point(V3(0.2, 0.3, 0.4), 0.5);
    require_near(trust.probability(trust_id), 0.9, 1e-12, "静态信任初值应为 0.9");
    require(trust.observe(trust_id, false), "首次跌破阈值应返回撤回事件");
    require_near(trust.probability(trust_id), 0.45, 1e-12, "一次动态证据后静态概率应为 0.45");
    require(trust.should_retract(trust_id) && trust.retract_events() == 1, "动态证据跌破阈值应标记撤回且仅记一次事件");
    require(!trust.observe(trust_id, false), "已低于阈值后再次动态观察不应重复计事件");
    require_near(trust.probability(trust_id), 0.225, 1e-12, "二次动态证据后静态概率应为 0.225");
    trust.observe(trust_id, true); trust.observe(trust_id, true);
    require(!trust.should_retract(trust_id) && trust.retract_events() == 1, "连续静态证据应恢复信任且不新增事件");
    require_near(trust.probability(trust_id), 0.80625, 1e-12, "两次静态证据后静态概率应为 0.80625");
    require(!trust.observe(0, false) && !trust.observe(12345, true) && trust.tracked_surfaces() == 1 &&
                trust.retract_events() == 1 && trust.probability(0) == 0.0 && !trust.should_retract(0),
            "非法 SurfaceId 的信任观察应忽略且不入表/不撤回");
    // JointPlaneMap：平面拟合成功、非平面/点数不足拒绝、非法 ID 与 NaN 点忽略。
    JointPlaneMap map;
    const uint64_t plane_id = encode_surface_id_from_point(V3(0.5, 0.5, 0.5), 0.5);
    for (int i = 0; i < 16; ++i) {
        map.add_point(plane_id, V3(-0.6 + 0.08 * i, -0.4 + 0.05 * (i % 7), 1.5 + 0.002 * std::sin(3.0 * i)));
    }
    const uint64_t nonplanar_id = encode_surface_id_from_point(V3(2.5, 0.5, 0.5), 0.5);
    for (int i = 0; i < 16; ++i) map.add_point(nonplanar_id, V3(i % 4, (i / 4) % 4, (i * 7) % 4));
    const uint64_t few_id = encode_surface_id_from_point(V3(4.5, 0.5, 0.5), 0.5);
    for (int i = 0; i < 5; ++i) map.add_point(few_id, V3(i, 0.0, 0.0));
    map.add_point(0, V3(0.0, 0.0, 0.0));
    map.add_point(encode_surface_id_from_point(V3(5.0, 5.0, 5.0), 0.5),
                  V3(std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0));
    map.finalize();
    const JointSurfacePlane *plane = map.find(plane_id);
    require(map.size() == 1 && plane != nullptr && plane->valid && plane->support_points == 16, "仅有效平面应进入地图");
    require(std::abs(plane->normal_W.z()) > 0.999 && std::abs(plane->center_W.z() - 1.5) < 0.01 &&
                plane->planarity < 0.05 && plane->residual_rms_m < 0.01, "平面法向/中心/平面度应符合预期");
    require(map.find(nonplanar_id) == nullptr && map.find(few_id) == nullptr && map.find(0) == nullptr,
            "非平面、点数不足与非法 ID 均不应入图");
    // propagate_prior：0.1s 匀速传播位置前进 v*dt；静止零偏补偿传播不漂移且协方差正定。
    const JointEstimatorConfig prop_config;
    JointNavState moving; moving.R = Eigen::Matrix3d::Identity(); moving.p = V3(1.0, 2.0, 3.0); moving.v = V3(0.5, 0.0, 0.0);
    const M15 moving_cov = M15::Identity() * 1e-4;
    std::vector<ImuReading> moving_samples;
    for (int s = 0; s <= 5; ++s) {
        ImuReading reading; reading.stamp_ns = static_cast<int64_t>(s) * 20000000LL;
        reading.gyro = V3::Zero(); reading.accel = V3(0.0, 0.0, 9.81); moving_samples.push_back(reading);
    }
    const InertialInterval moving_interval(moving_samples, to_inertial_state(moving));
    const JointPrior propagated = propagate_prior(moving, moving_cov, moving_interval, V3(0, 0, -9.81), prop_config);
    require((propagated.state.p - V3(1.05, 2.0, 3.0)).norm() < 1e-9 && (propagated.state.v - moving.v).norm() < 1e-9 &&
                so3_log(propagated.state.R).norm() < 1e-9, "匀速传播位置/速度/姿态不符合 v*dt 预期");
    require(propagated.covariance.allFinite() &&
                Eigen::SelfAdjointEigenSolver<M15>(propagated.covariance).eigenvalues()(0) > 0.0,
            "传播协方差应有限正定");
    JointNavState biased; biased.R = Eigen::Matrix3d::Identity(); biased.p = V3(-0.5, 1.2, 0.4);
    biased.ba = V3(0.01, -0.02, 0.005);  // 采样比力需含零偏（z 轴叠加在重力上）
    std::vector<ImuReading> biased_samples;
    for (int s = 0; s <= 5; ++s) {
        ImuReading reading; reading.stamp_ns = static_cast<int64_t>(s) * 20000000LL;
        reading.gyro = V3::Zero(); reading.accel = V3(0.01, -0.02, 9.815); biased_samples.push_back(reading);
    }
    const InertialInterval biased_interval(biased_samples, to_inertial_state(biased));
    const JointPrior compensated = propagate_prior(biased, moving_cov, biased_interval, V3(0, 0, -9.81), prop_config);
    require((compensated.state.p - biased.p).norm() < 1e-9 && compensated.state.v.norm() < 1e-9,
            "静止零偏补偿传播不应产生位置与速度漂移");
    std::cout << "[PASS] zupt: false_triggers=" << check.constant_velocity_false_triggers
              << " drift(no/zupt)=" << check.drift_without_zupt_mm << "/" << check.drift_with_zupt_mm
              << "mm cov_trace=" << check.velocity_covariance_trace << " toggle_drift(off/on)="
              << drift_disabled << "/" << drift_enabled << "mm\n";
}

} // 匿名命名空间

int main() {
    struct Case { const char *name; void (*function)(); };
    const std::array<Case, 8> cases = {{
        {"1. 解析 Jacobian 数值校验", &test_jacobian_numeric_checks},
        {"2. 先验不被双算", &test_prior_counted_once},
        {"3. A 组半途写图分裂 vs B 组单次原子提交", &test_serial_split_vs_joint_commit},
        {"4. 两类退化分离与弱向视觉调度", &test_degeneracy_separation_and_visual_scheduling},
        {"5. 弱向视觉选点端到端优于梯度幅值", &test_weak_visual_beats_gradient_magnitude},
        {"6. C 组精确 SurfaceId 跨帧因子撤销", &test_retractable_window_exact_surface_id},
        {"7. ZUPT 匀速/静止与附属一致性", &test_zupt_and_auxiliaries},
        {"8. 惯性双端雅可比与联合首步差分", &test_joint_surface_math},
    }};
    int failed = 0;
    for (const auto &test_case : cases) {
        try {
            test_case.function();
        } catch (const std::exception &error) {
            ++failed;
            std::cerr << "[FAIL] " << test_case.name << ": " << error.what() << "\n";
        }
    }
    if (failed > 0) {
        std::cerr << "test_joint_surface_estimation: " << failed << " 项用例失败\n";
        return 1;
    }
    std::cout << "test_joint_surface_estimation: 全部 " << cases.size() << " 项用例通过\n";
    return 0;
}
