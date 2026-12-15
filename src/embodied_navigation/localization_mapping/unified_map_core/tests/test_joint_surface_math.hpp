#pragma once

// 在独立测试场景中核验双端惯性雅可比，以及联合迭代首步的起点与先验锚点。
void test_joint_surface_math() {
    const V3 gravity(0.0, 0.0, -9.81);
    const InertialInterval interval({
        {0, V3(0.41, -0.3, 0.08), V3(0.3, 0.1, 9.8)},
        {50000000, V3(0.39, -0.2, 0.10), V3(0.2, -0.1, 9.9)},
        {110000000, V3(0.36, -0.1, 0.12), V3(0.4, -0.2, 9.7)}
    }, InertialState{});
    JointNavState start;
    start.R = so3_exp(V3(0.1, -0.2, 0.3));
    start.p = V3(0.3, -0.2, 0.1);
    start.v = V3(0.7, 0.1, -0.1);
    start.bg = V3(0.004, 0.001, -0.005);
    start.ba = V3(-0.03, 0.01, 0.02);
    // 使两端姿态的对数微分均不退化为单位阵，并让预积分偏置修正量非零。
    const auto predicted = interval.predict(to_inertial_state(start), gravity);
    T15 offset;
    offset << 0.17, -0.09, 0.05, 0.02, 0.01, -0.01, 0.03, -0.04, 0.02,
              0.0001, 0.0002, -0.0001, -0.001, 0.0003, 0.0004;
    const auto end = retract_joint_state(from_inertial_state(predicted), offset);
    const auto rows = interval.linearize(to_inertial_state(start), to_inertial_state(end), gravity);
    constexpr double h = 1e-6;
    double imu_error = 0.0;
    for (int i = 0; i < 30; ++i) {
        const auto residual = [&](double step) {
            Eigen::Matrix<double, 30, 1> delta = Eigen::Matrix<double, 30, 1>::Zero();
            delta(i) = step;
            return interval.linearize(to_inertial_state(retract_joint_state(start, delta.head<15>())),
                                      to_inertial_state(retract_joint_state(end, delta.tail<15>())),
                                      gravity).residual;
        };
        const T15 fd = (residual(h) - residual(-h)) / (2.0 * h);
        const double error = (fd - rows.J.col(i)).cwiseAbs().maxCoeff();
        require(error < 1e-6, "非零残差白化惯性雅可比绝对误差超限，列 " + std::to_string(i));
        imu_error = std::max(imu_error, error);
    }

    // 传播协方差独立使用中心差分得到 F，并与解析隐式微分结果核对。
    M15 transition;
    for (int i = 0; i < 15; ++i) {
        const auto prediction = [&](double step) {
            return from_inertial_state(interval.predict(
                to_inertial_state(retract_joint_state(start, T15::Unit(i) * step)), gravity));
        };
        transition.col(i) = state_difference(prediction(h), prediction(-h)) / (2 * h);
    }
    JointEstimatorConfig noiseless;
    noiseless.process_rot_std_rad = noiseless.process_pos_std_m = 0;
    noiseless.process_vel_std_mps = noiseless.process_bias_std = 0;
    const auto propagated = propagate_prior(start, M15::Identity(), interval, gravity, noiseless);
    require((propagated.covariance - transition * transition.transpose()).cwiseAbs().maxCoeff() < 1e-6,
            "协方差传播与双端中心差分不一致");

    // 前向与横向同时偏离真值，确保激光试算有修正，视觉投影在两处的线性化不同。
    JointNavState truth;
    truth.p = V3(1.0, 0.0, 0.0);
    JointPrior prior;
    prior.state.p = truth.p + V3(0.06, 0.10, -0.03);
    prior.state.R = so3_exp(V3(0.02, -0.015, 0.01));
    prior.covariance = diagonal_covariance(0.03, 0.08, 0.05, 1e-3, 2e-3);
    const GrayImageView image = smooth_image(80, 72, 2.6, 0.8);
    const JointFrameCamera camera = side_camera(&image, 96.0, 40.0, 36.0);
    JointFrameObservations observations;
    add_corridor_lidar(truth, observations);
    const uint64_t sid = encode_surface_id_from_point(V3(1.0, 1.5, 0.0), 0.5);
    observations.visual.push_back(make_patch(image, camera, truth, 1.5, 42.3, 31.7, sid, 10.0));
    StaticTrustTable trust;
    JointEstimatorConfig config;
    config.max_iterations = 1;
    const auto plan = plan_frame_measurements(prior, observations, camera, trust, config);
    require(plan.lidar_indices.size() == observations.lidar.size() && plan.visual_indices.size() == 1,
            "联合首步测试须选中全部激光与视觉因子");
    const auto trial = independent_gauss_newton(prior, observations.lidar, trust, config, 1.0);
    require(state_difference(trial, plan.lidar_trial_state).norm() < 1e-10 &&
                (trial.p - prior.state.p).norm() > 0.05, "激光试算初值错误或未与先验区分");

    // 直接对完整白化残差做差分，先验始终只包含一份原始均值和原始对角方差。
    const auto residuals = [&](const JointNavState &state) {
        Eigen::VectorXd r(15 + observations.lidar.size() + kJointVisualPatchPixels);
        r.head<15>() = state_difference(state, prior.state).array() / prior.covariance.diagonal().array().sqrt();
        Eigen::Index row = 15;
        for (const auto &obs : observations.lidar) {
            const double variance = obs.point_var_m2 + obs.surface_proj_var_m2 + obs.model_var_m2;
            r(row++) = evaluate_lidar_residual(state, obs) * std::sqrt(trust.probability(obs.surface_id) / variance);
        }
        const auto &patch = observations.visual.front();
        for (size_t k = 0; k < kJointVisualPatchPixels; ++k) {
            double value = 0.0;
            Eigen::Matrix<double, 1, 6> unused;
            require(evaluate_visual_pixel(state, patch.reference_points_W[k], patch.reference_intensity[k],
                                          camera, value, unused), "联合首步差分投影越界");
            const double whitened = value * std::sqrt(trust.probability(patch.surface_id)) / patch.intensity_sigma;
            require(std::abs(whitened) < config.huber_delta, "联合首步测试应处于光度核的二次区间");
            r(row++) = whitened;
        }
        return r;
    };
    const auto one_step = [&](const JointNavState &initial) {
        const Eigen::VectorXd r = residuals(initial);
        Eigen::MatrixXd jacobian(r.size(), 15);
        for (int i = 0; i < 15; ++i) {
            const T15 delta = T15::Unit(i) * h;
            jacobian.col(i) = (residuals(retract_joint_state(initial, delta)) -
                               residuals(retract_joint_state(initial, -delta))) / (2.0 * h);
        }
        const M15 normal = jacobian.transpose() * jacobian;
        const T15 step = normal.ldlt().solve(-jacobian.transpose() * r);
        return retract_joint_state(initial, step);
    };
    const auto expected = one_step(trial);
    const auto cold = one_step(prior.state);
    const auto result = run_joint_iterated_frame(prior, observations, camera, trust, config);
    const double start_gap = state_difference(expected, cold).norm();
    const double step_error = state_difference(result.state, expected).norm();
    require(start_gap > 1e-4, "非线性测试无法区分试算初值与先验初值");
    require(result.iterations == 1 && step_error < 1e-7, "联合首步未从试算值出发或未使用唯一原始先验");
    // 像素折线上，右导数给出的方向可能处处上升，回溯拒步不能假报收敛。
    GrayImageView ridge = image;
    for (int y = 0; y < ridge.height; ++y) {
        for (int x = 0; x < ridge.width; ++x) {
            ridge.intensities[y * ridge.width + x] = 50 + 3 * std::abs(x - 40) + 0.1 * (y - 36);
        }
    }
    JointFrameCamera ridge_camera = camera;
    ridge_camera.image = &ridge;
    JointFrameObservations ridge_obs;
    auto &pixel = ridge_obs.visual.emplace_back();
    pixel.center_W = V3(0, 2, 0);
    pixel.reference_points_W.fill(pixel.center_W);
    pixel.reference_intensity.fill(49.0f);
    pixel.observed_uv = Eigen::Vector2d(40, 36);
    pixel.observed_grad_uv = Eigen::Vector2d(3, 0.1);
    pixel.surface_id = sid;
    pixel.visual_point_id = 1;
    UnifiedReversibleMap map;
    const JointMapTarget target{map, 1, 100};
    const auto stalled = run_joint_iterated_frame({}, ridge_obs, ridge_camera, trust, {}, nullptr, nullptr, &target);
    require(stalled.line_search_stalled && !stalled.converged && !map.current_metadata().observation_watermark,
            "折点回溯失败不得写图");
    std::cout << "[PASS] imu_max_abs=" << imu_error << " joint_step_error=" << step_error
              << " initial_state_gap=" << start_gap << "\n";
}
