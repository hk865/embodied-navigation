#include "embodied_navigation/unified_map_core/joint_surface_benchmark.hpp"

#include "joint_surface_detail.hpp"
#include "joint_surface_io.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
namespace embodied_navigation::unified_map {
namespace {
using namespace benchmark_detail;
// ---- 分组估计状态机：A 串行 IEKF、B 联合迭代（可多视觉臂）、C 七帧可撤销滑窗 ----
// 实验输出图只用于核验写入。保留每面有界的局部统计，避免对长序列逐帧重算全部原始点。
struct OutputMap {
    std::unique_ptr<UnifiedReversibleMap> map;
    double normal_sq = 0.0, spatial_sq = 0.0;
    size_t points = 0;

    OutputMap() {
        UnifiedMapConfig config;
        config.store_raw_points = false;
        map = std::make_unique<UnifiedReversibleMap>(config);
    }
    void accumulate(const JointMapWrite &write) {
        normal_sq += write.split_normal_sq;
        spatial_sq += write.split_3d_sq;
        points += write.shared_points;
    }
    void summarize(GroupTrajectorySummary &summary) const {
        summary.map_commits = map->current_metadata().observation_watermark;
        summary.map_shared_points = points;
        if (points > 0) {
            summary.map_split_mm = 1000.0 * std::sqrt(normal_sq / static_cast<double>(points));
            summary.map_split_3d_mm = 1000.0 * std::sqrt(spatial_sq / static_cast<double>(points));
        }
    }
};
struct SerialRunner {
    OutputMap output;
    JointNavState lidar_state;
    JointNavState visual_state;
    JointCovariance visual_cov = JointCovariance::Identity();
    std::vector<TrajSample> traj;
    double ate_sq = 0.0, distortion_sum = 0.0;
    size_t ate_count = 0, distortion_frames = 0;
    GroupTrajectorySummary summary;
};
struct JointArmRunner {
    OutputMap output;
    JointNavState state;
    JointCovariance cov = JointCovariance::Identity();
    JointEstimatorConfig config;
    std::vector<TrajSample> traj;
    double ate_sq = 0.0, distortion_sum = 0.0;
    size_t ate_count = 0, distortion_frames = 0;
    GroupTrajectorySummary summary;
};
struct LagRunner {
    RetractableJointWindow window;
    JointNavState online;
    std::vector<TrajSample> traj;
    std::vector<TrajSample> delayed;
    double ate_sq = 0.0, distortion_sum = 0.0;
    size_t ate_count = 0, distortion_frames = 0;
    GroupTrajectorySummary summary;
};
struct GroupSet {
    JointNavState x0;
    JointCovariance P0 = JointCovariance::Identity();
    Eigen::Vector3d gravity = Eigen::Vector3d(0.0, 0.0, kGravityZ);
    JointEstimatorConfig serial_cfg;
    JointEstimatorConfig lag_cfg;
    bool enable_zupt = false;
    bool lag_all_lidar = false; // 动态流 C 组保留全部静态候选因子，便于精确 SurfaceId 撤销
    StationaryHypothesisDetector detector;
    SerialRunner serial;
    std::vector<JointArmRunner> joints;
    LagRunner lag;
    GroupSet(const JointNavState &initial, const JointCovariance &initial_covariance,
             const Eigen::Vector3d &gravity_vector, const JointEstimatorConfig &serial_config,
             const JointEstimatorConfig &lag_config, const std::vector<JointEstimatorConfig> &joint_configs,
             bool zupt_enabled, bool lag_all_lidar_factors = false)
        : x0(initial), P0(initial_covariance), gravity(gravity_vector), serial_cfg(serial_config),
          lag_cfg(lag_config), enable_zupt(zupt_enabled), lag_all_lidar(lag_all_lidar_factors) {
        joints.resize(joint_configs.size());
        for (size_t i = 0; i < joint_configs.size(); ++i) joints[i].config = joint_configs[i];
    }
    // 处理一帧：A/B/C 及附加视觉臂共享同一帧观测与 trust；elapsed_ms 只累计各组自身估计循环。
    void step(size_t frame_index, int64_t stamp_ns, const JointFrameObservations &observations,
              const JointFrameCamera &camera, const StaticTrustTable &trust, const InertialInterval *interval,
              const JointNavState &anchor, const std::vector<uint64_t> &new_retracted, const Eigen::Matrix3d &R_ref,
              const Eigen::Vector3d &p_ref, const std::vector<Eigen::Vector3d> &static_points,
              const StationaryObservation *stationary_obs) {
        // A 组分别为激光和视觉预留相邻的两个输出关键帧编号。
        const Clock::time_point t_a = Clock::now();
        const JointPrior a_prior = interval == nullptr ? JointPrior{x0, P0}
                                                       : propagate_prior(serial.visual_state, serial.visual_cov,
                                                                         *interval, gravity, serial_cfg);
        const JointMapTarget a_target{*serial.output.map, 2 * frame_index + 1, stamp_ns};
        const SerialIekfResult a_result =
            run_serial_iekf_frame(a_prior, observations, camera, trust, serial_cfg, &a_target);
        serial.output.accumulate(a_result.map_write);
        serial.lidar_state = a_result.lidar_state;
        serial.visual_state = a_result.visual_state;
        serial.visual_cov = a_result.visual_covariance;
        ++serial.summary.frames_processed;
        serial.summary.selected_lidar_total += a_result.lidar_selected;
        serial.summary.selected_visual_total += a_result.visual_selected;
        if (a_result.lidar_budget_expanded) ++serial.summary.lidar_budget_expanded_frames;
        if (a_result.visual_reinforced) ++serial.summary.visual_reinforced_frames;
        serial.summary.weak_visual_information += a_result.weak_visual_information;
        serial.ate_sq += (a_result.visual_state.p - p_ref).squaredNorm();
        ++serial.ate_count;
        push_traj(serial.traj, stamp_ns, a_result.visual_state);
        if (!static_points.empty()) {
            serial.distortion_sum += distortion_rms_m(a_result.lidar_state, R_ref, p_ref, static_points);
            ++serial.distortion_frames;
        }
        serial.summary.elapsed_ms += elapsed_ms(t_a);
        // B 组：各视觉选点臂均从唯一先验联合迭代；主臂可启用 ZUPT。
        for (size_t arm_index = 0; arm_index < joints.size(); ++arm_index) {
            JointArmRunner &arm = joints[arm_index];
            const Clock::time_point t_b = Clock::now();
            const JointPrior prior = interval == nullptr ? JointPrior{x0, P0}
                                                        : propagate_prior(arm.state, arm.cov, *interval, gravity,
                                                                          arm.config);
            const bool use_zupt = arm_index == 0 && enable_zupt && stationary_obs != nullptr;
            const JointMapTarget b_target{*arm.output.map, frame_index + 1, stamp_ns};
            const JointIteratedResult result = run_joint_iterated_frame(
                prior, observations, camera, trust, arm.config, use_zupt ? &detector : nullptr,
                use_zupt ? stationary_obs : nullptr, &b_target);
            arm.output.accumulate(result.map_write);
            if (result.line_search_stalled) ++arm.summary.line_search_stalled_frames;
            else if (!result.converged) ++arm.summary.iteration_limit_frames;
            arm.state = result.state;
            arm.cov = result.covariance;
            ++arm.summary.frames_processed;
            arm.summary.selected_lidar_total += result.lidar_selected;
            arm.summary.selected_visual_total += result.visual_selected;
            if (result.lidar_budget_expanded) ++arm.summary.lidar_budget_expanded_frames;
            if (result.visual_reinforced) ++arm.summary.visual_reinforced_frames;
            if (result.zupt_applied) ++arm.summary.zupt_frames;
            arm.summary.weak_visual_information += result.weak_visual_information;
            arm.ate_sq += (result.state.p - p_ref).squaredNorm();
            ++arm.ate_count;
            push_traj(arm.traj, stamp_ns, result.state);
            if (!static_points.empty()) {
                arm.distortion_sum += distortion_rms_m(result.state, R_ref, p_ref, static_points);
                ++arm.distortion_frames;
            }
            arm.summary.elapsed_ms += elapsed_ms(t_b);
        }
        // C 组：先对当前窗口（此前 k-7..k-1 帧）精确撤销本帧新判动态表面，再规划、建因子、追加并求解。
        const Clock::time_point t_c = Clock::now();
        for (uint64_t surface_id : new_retracted) lag.window.retract_surface(surface_id);
        // 锚点取参考/前端位姿（含 Euler 一致速度）；edge 在相邻节点锚点间线性化并吸收 IMU 偏差残差；规划先验使用 {anchor_k, P0}。
        const JointPrior c_prior{anchor, P0};
        const FrameMeasurementPlan c_plan =
            plan_frame_measurements(c_prior, observations, camera, trust, lag_cfg);
        std::vector<RetractableJointWindow::FactorRecord> factors;
        const size_t c_lidar_count = lag_all_lidar ? observations.lidar.size() : c_plan.lidar_indices.size();
        for (size_t pos = 0; pos < c_lidar_count; ++pos) {
            const size_t index = lag_all_lidar ? pos : c_plan.lidar_indices[pos];
            const auto &obs = observations.lidar[index];
            if (trust.should_retract(obs.surface_id)) continue;
            const PoseGram gram = lidar_factor_pose_gram(anchor, obs, trust.probability(obs.surface_id));
            if (!gram.allFinite() || gram.cwiseAbs().maxCoeff() <= 0.0) continue;
            RetractableJointWindow::FactorRecord record;
            record.surface_id = obs.surface_id;
            record.gram = gram;
            factors.push_back(record);
            ++lag.summary.selected_lidar_total;
        }
        for (size_t index : c_plan.visual_indices) {
            const auto &obs = observations.visual[index];
            if (trust.should_retract(obs.surface_id)) continue;
            const PoseGram gram =
                visual_factor_pose_gram(anchor, obs, camera, trust.probability(obs.surface_id), lag_cfg);
            if (!gram.allFinite() || gram.cwiseAbs().maxCoeff() <= 0.0) continue;
            RetractableJointWindow::FactorRecord record;
            record.surface_id = obs.surface_id;
            record.visual_point_id = obs.visual_point_id;
            record.visual = true;
            record.gram = gram;
            factors.push_back(record);
            ++lag.summary.selected_visual_total;
        }
        ++lag.summary.frames_processed;
        if (c_plan.lidar_budget_expanded) ++lag.summary.lidar_budget_expanded_frames;
        if (c_plan.visual_reinforced) ++lag.summary.visual_reinforced_frames;
        lag.summary.weak_visual_information += c_plan.weak_visual_information;
        std::vector<LagVector> dx;
        if (interval == nullptr) {
            lag.window.reset(stamp_ns, anchor, P0, std::move(factors));
            dx = lag.window.solve();
        } else {
            const InertialState previous_anchor = lag.window.nodes().back().anchor;
            const InertialRows edge = interval->linearize(previous_anchor, to_inertial_state(anchor), gravity);
            lag.window.append(stamp_ns, edge, anchor, std::move(factors));
            dx = lag.window.solve();
        }
        if (dx.empty() || dx.size() != lag.window.size()) {
            throw std::runtime_error("滑窗求解结果与节点数不一致");
        }
        lag.online = lag.window.estimate(lag.window.size() - 1, dx.back());
        if (lag.window.size() == 7) {
            const JointNavState delayed_state = lag.window.estimate(kLagCenterIndex, dx[kLagCenterIndex]);
            push_traj(lag.delayed, lag.window.nodes()[kLagCenterIndex].stamp_ns, delayed_state);
        }
        lag.ate_sq += (lag.online.p - p_ref).squaredNorm();
        ++lag.ate_count;
        push_traj(lag.traj, stamp_ns, lag.online);
        if (!static_points.empty()) {
            lag.distortion_sum += distortion_rms_m(lag.online, R_ref, p_ref, static_points);
            ++lag.distortion_frames;
        }
        lag.summary.elapsed_ms += elapsed_ms(t_c);
    }
};
// 汇总三组结果、填充 C 撤销计数、按约定文件名写出全部轨迹，并在消融时填充视觉选点对照臂。
void finalize_group_set(GroupSet &groups, const std::string &trajectory_dir, const std::string &prefix,
                        bool write_trajectories, GroupTrajectorySummary &serial_out,
                        GroupTrajectorySummary &joint_out, GroupTrajectorySummary &lag_out,
                        std::vector<VisualSelectionArmSummary> *arms) {
    const auto file_name = [&](const std::string &suffix) { return prefix + "_" + suffix + ".tum"; };
    serial_out = groups.serial.summary;
    fill_summary(serial_out, groups.serial.ate_sq, groups.serial.ate_count, groups.serial.distortion_sum,
                 groups.serial.distortion_frames, file_name("serial"), "");
    groups.serial.output.summarize(serial_out);
    if (!groups.joints.empty()) {
        const JointArmRunner &primary = groups.joints[0];
        joint_out = primary.summary;
        primary.output.summarize(joint_out);
        fill_summary(joint_out, primary.ate_sq, primary.ate_count, primary.distortion_sum,
                     primary.distortion_frames, file_name("joint"), "");
    }
    lag_out = groups.lag.summary;
    lag_out.lag_frames_processed = groups.lag.delayed.size();
    fill_summary(lag_out, groups.lag.ate_sq, groups.lag.ate_count, groups.lag.distortion_sum,
                 groups.lag.distortion_frames, file_name("lag_online"), file_name("lag_delayed"));
    lag_out.retracted_lidar_factors = groups.lag.window.retracted_lidar();
    lag_out.retracted_visual_factors = groups.lag.window.retracted_visual();
    lag_out.retraction_events = groups.lag.window.retraction_events();
    lag_out.invalid_surface_id_rejections = groups.lag.window.invalid_surface_rejections();
    if (write_trajectories) {
        if (trajectory_dir.empty()) throw std::runtime_error("轨迹输出目录为空");
        std::filesystem::create_directories(trajectory_dir);
        const auto path_of = [&](const std::string &name) { return std::filesystem::path(trajectory_dir) / name; };
        write_tum(path_of(file_name("serial")), groups.serial.traj);
        write_tum(path_of(file_name("joint")), groups.joints.empty() ? std::vector<TrajSample>{} : groups.joints[0].traj);
        write_tum(path_of(file_name("lag_online")), groups.lag.traj);
        write_tum(path_of(file_name("lag_delayed")), groups.lag.delayed);
        if (arms != nullptr) {
            static const char *kArmSuffix[3] = {"visual_weak", "visual_gradient", "visual_random"};
            for (size_t i = 0; i < groups.joints.size() && i < 3; ++i) {
                write_tum(path_of(file_name(kArmSuffix[i])), groups.joints[i].traj);
            }
        }
    }
    if (arms != nullptr) {
        static const char *kArmSuffix[3] = {"visual_weak", "visual_gradient", "visual_random"};
        static const char *kArmName[3] = {"weak_subspace", "gradient_magnitude", "random"};
        arms->clear();
        for (size_t i = 0; i < groups.joints.size() && i < 3; ++i) {
            const JointArmRunner &arm_runner = groups.joints[i];
            VisualSelectionArmSummary arm;
            arm.name = kArmName[i];
            arm.selected_visual_total = arm_runner.summary.selected_visual_total;
            arm.weak_visual_information = arm_runner.summary.weak_visual_information;
            arm.raw_ate_3d_rmse_mm = arm_runner.ate_count > 0
                                         ? std::sqrt(arm_runner.ate_sq / static_cast<double>(arm_runner.ate_count)) *
                                               1000.0
                                         : 0.0;
            arm.trajectory_file = file_name(kArmSuffix[i]);
            arms->push_back(arm);
        }
    }
}
// ---- Corridor02 驱动：参考地图、纯几何可观测性诊断、预算压缩恢复与 A/B/C 三组估计 ----
void run_corridor(const BenchmarkPaths &paths, const BenchmarkConfig &config, CorridorBenchmarkResult &out) {
    CorridorData data = load_corridor_npz(paths.corridor_npz);
    const size_t frame_count = data.stamps_ns.size();
    out.frames = frame_count;
    const Eigen::Vector3d gravity(0.0, 0.0, kGravityZ);
    // 参考位姿序列（R,p）与 Euler 一致伪 IMU 运动（v_k, a_W,k, omega_k）。
    const PseudoMotion motion = build_pseudo_motion(data.poses, data.stamps_ns);
    std::vector<double> interval_values;
    for (size_t k = 1; k < frame_count; ++k) interval_values.push_back(motion.dt[k]);
    out.frame_interval_s = median_of(interval_values);
    out.initial_forward_velocity_offset_mps = config.corridor_forward_velocity_offset_mps;
    // 参考地图：全部帧全部 4096 点按参考位姿变换到世界系、0.5m 体素编号；FitConfig 按 lead 探针口径 (min20 / planarity 0.03)。
    JointPlaneMap::FitConfig fit_config;
    fit_config.min_points = 20;
    fit_config.max_planarity = 0.03;
    fit_config.default_proj_var_m2 = 4e-4;
    JointPlaneMap map(fit_config);
    std::vector<std::vector<Eigen::Vector3d>> frame_points(frame_count);
    for (size_t i = 0; i < frame_count; ++i) {
        const TimedPose &pose = data.poses[i];
        auto &points = frame_points[i];
        out.max_points_per_frame = std::max(out.max_points_per_frame, data.lengths[i]);
        points.reserve(data.lengths[i]);
        for (size_t j = 0; j < data.lengths[i]; ++j) {
            const Eigen::Vector3d point_I = data.points[data.point_offsets[i] + j];
            const Eigen::Vector3d point_W = pose.R * point_I + pose.p;
            points.push_back(point_I);
            map.add_point(encode_surface_id_from_point(point_W, 0.5), point_W);
        }
    }
    map.finalize();
    out.map_planes = map.size();
    // 初值：x0 = 参考位姿 0，v0 = v_ref[0] + offset * fwd0；首帧近静止时 fwd0 取最近有效运动方向 fallback。
    const Eigen::Vector3d fwd0 = nearest_forward(motion.velocities, 0);
    JointNavState x0;
    x0.R = data.poses[0].R;
    x0.p = data.poses[0].p;
    x0.v = motion.velocities[0] + config.corridor_forward_velocity_offset_mps * fwd0;
    const JointCovariance P0 = initial_prior_covariance();
    JointEstimatorConfig base_cfg;
    base_cfg.lidar_cfg.max_selected = config.corridor_candidate_budget;
    base_cfg.enable_zupt = false;
    // Euler 一致伪 IMU 对参考位姿的积分复现误差 <0.5mm，故走廊估计采用较小过程噪声以匹配该先验精度。
    base_cfg.process_rot_std_rad = 0.003;
    base_cfg.process_pos_std_m = 0.005;
    base_cfg.process_vel_std_mps = 0.03;
    base_cfg.process_bias_std = 3e-5;
    GroupSet groups(x0, P0, gravity, base_cfg, base_cfg, {base_cfg}, false);
    StaticTrustTable trust;
    // 诊断口径：q=1 纯几何；full=160、compressed=max(4,round(160*ratio))、expanded=full(160)；P_pose=diag(0.02²×3,0.05²×3)。
    const size_t full_budget = config.corridor_candidate_budget;
    const double scaled_budget =
        std::max(0.0, static_cast<double>(full_budget) * config.corridor_compressed_budget_ratio);
    const size_t compressed_budget = std::max<size_t>(4, static_cast<size_t>(std::llround(scaled_budget)));
    LidarSelectionConfig diag_full;
    diag_full.max_selected = full_budget;
    LidarSelectionConfig diag_compressed = diag_full;
    diag_compressed.max_selected = compressed_budget;
    Eigen::Matrix<double, 6, 6> P_pose = Eigen::Matrix<double, 6, 6>::Zero();
    P_pose.topLeftCorner<3, 3>() = (0.02 * 0.02) * Eigen::Matrix3d::Identity();
    P_pose.bottomRightCorner<3, 3>() = (0.05 * 0.05) * Eigen::Matrix3d::Identity();
    std::vector<double> candidate_min_values, selected_min_values;
    std::vector<double> compressed_selected_values, expanded_selected_values;
    candidate_min_values.reserve(frame_count);
    selected_min_values.reserve(frame_count);
    size_t well_conditioned = 0, coverage_deficit = 0, true_degeneracy = 0;
    size_t compressed_deficit = 0, compressed_true_degeneracy = 0, recovered = 0;
    std::vector<uint64_t> no_retraction;
    for (size_t frame_index = 0; frame_index < frame_count; ++frame_index) {
        const TimedPose &pose = data.poses[frame_index];
        // 信任表每帧对出现表面记一次静态证据（仅估计器 q 加权使用；诊断按 q=1 纯几何）。
        std::unordered_set<uint64_t> frame_sids;
        frame_sids.reserve(frame_points[frame_index].size());
        for (const auto &point_I : frame_points[frame_index]) {
            frame_sids.insert(encode_surface_id_from_point(pose.R * point_I + pose.p, 0.5));
        }
        for (uint64_t surface_id : frame_sids) trust.observe(surface_id, true);
        // 按 lead 探针口径：候选与估计观测均使用全部帧点（4096 点，不做 stride 截断），统一在参考位姿处关联有效平面。
        JointFrameObservations observations;
        observations.lidar.reserve(frame_points[frame_index].size());
        for (const auto &point_I : frame_points[frame_index]) {
            const JointSurfacePlane *plane =
                map.find(encode_surface_id_from_point(pose.R * point_I + pose.p, 0.5));
            if (plane == nullptr) continue;
            observations.lidar.push_back(surface_observation(point_I, *plane));
        }
        JointNavState ref_state;
        ref_state.R = pose.R;
        ref_state.p = pose.p;
        const std::vector<LidarCandidate> candidates = build_geometry_candidates(ref_state, observations.lidar);
        const LidarDiagnosisResult full = select_lidar_and_diagnose(candidates, P_pose, diag_full);
        candidate_min_values.push_back(full.evals_candidate(0));
        selected_min_values.push_back(full.evals_selected(0));
        if (full.status == ObservabilityStatus::WellConditioned) ++well_conditioned;
        else if (full.status == ObservabilityStatus::SelectionCoverageDeficit) ++coverage_deficit;
        else if (full.status == ObservabilityStatus::TrueGeometricDegeneracy) ++true_degeneracy;
        const LidarDiagnosisResult compressed = select_lidar_and_diagnose(candidates, P_pose, diag_compressed);
        if (compressed.status == ObservabilityStatus::SelectionCoverageDeficit) {
            ++compressed_deficit;
            compressed_selected_values.push_back(compressed.evals_selected(0));
            // 扩充预算 = 满预算 160，直接复用 full 诊断（同一候选集）。
            expanded_selected_values.push_back(full.evals_selected(0));
            if (full.status != ObservabilityStatus::SelectionCoverageDeficit ||
                full.evals_selected(0) >= diag_full.info_threshold) {
                ++recovered;
            }
        } else if (compressed.status == ObservabilityStatus::TrueGeometricDegeneracy) {
            ++compressed_true_degeneracy;
        }
        std::unique_ptr<InertialInterval> interval;
        JointNavState anchor;
        if (frame_index == 0) {
            anchor = x0;
        } else {
            interval = std::make_unique<InertialInterval>(inertial_interval_between(
                data.poses[frame_index - 1], data.poses[frame_index], motion.accel_W[frame_index], gravity));
            anchor.R = data.poses[frame_index].R;
            anchor.p = data.poses[frame_index].p;
            anchor.v = motion.velocities[frame_index];
        }
        JointFrameCamera invalid_camera;
        groups.step(frame_index, data.stamps_ns[frame_index], observations, invalid_camera, trust, interval.get(),
                    anchor, no_retraction, pose.R, pose.p, frame_points[frame_index], nullptr);
    }
    out.observability.frames = frame_count;
    out.observability.candidate_min_eigen = percentiles_of(candidate_min_values);
    out.observability.selected_min_eigen = percentiles_of(selected_min_values);
    out.observability.well_conditioned = well_conditioned;
    out.observability.selection_coverage_deficit = coverage_deficit;
    out.observability.true_geometric_degeneracy = true_degeneracy;
    // select_lidar_and_diagnose 只产出前三类状态，联合 L/V 退化判定不在本纯几何诊断中，故计数为 0。
    out.observability.joint_observability_deficit = 0;
    out.observability.selection_coverage_deficit_rate =
        frame_count > 0 ? static_cast<double>(coverage_deficit) / static_cast<double>(frame_count) : 0.0;
    out.observability.true_geometric_degeneracy_rate =
        frame_count > 0 ? static_cast<double>(true_degeneracy) / static_cast<double>(frame_count) : 0.0;
    out.budget_recovery.compressed_budget = compressed_budget;
    out.budget_recovery.expanded_budget = full_budget;
    out.budget_recovery.compressed_coverage_deficit = compressed_deficit;
    out.budget_recovery.recovered_frames = recovered;
    out.budget_recovery.compressed_true_degeneracy = compressed_true_degeneracy;
    out.budget_recovery.median_candidate_min_eigen = median_of(candidate_min_values);
    out.budget_recovery.median_selected_min_eigen_compressed = median_of(compressed_selected_values);
    out.budget_recovery.median_selected_min_eigen_expanded = median_of(expanded_selected_values);
    finalize_group_set(groups, paths.trajectory_dir, "corridor", config.write_trajectories, out.serial, out.joint,
                       out.lag, nullptr);
}
// ---- Dynamic01 驱动：参考地图/视觉路标 Pass 1，全流估计 Pass 2 与走廊退化消融 ----
void run_dynamic(const BenchmarkPaths &paths, const BenchmarkConfig &config, DynamicStreamBenchmarkResult &out,
                 CorridorAblationResult &ablation) {
    if (paths.ref_tum_path.empty()) throw std::runtime_error("多模态流基准需要参考轨迹路径");
    ReferenceTrack reference;
    reference.load(paths.ref_tum_path);
    const Eigen::Vector3d gravity(0.0, 0.0, kGravityZ);
    JointPlaneMap map; // 默认 FitConfig：min_points=12, max_planarity=0.05, default_proj_var_m2=4e-4
    std::vector<TimedPose> frontend_poses;
    std::vector<int64_t> stamps;
    LandmarkSet landmarks;
    Eigen::Matrix3d R_CI = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_CI = Eigen::Vector3d::Zero();
    {
        std::set<VisualKey> seen_visual_points;
        Eigen::Isometry3d T_I_C = Eigen::Isometry3d::Identity();
        ObservationStreamReader reader(paths.stream_path);
        ObservationFrameRecord frame;
        const size_t limit = config.max_stream_frames;
        while ((limit == 0 || stamps.size() < limit) && reader.read_next(frame)) {
            if (!stamps.empty() && frame.stamp_ns <= stamps.back()) {
                throw std::runtime_error("观测流时间戳非递增");
            }
            const size_t frame_index = stamps.size();
            if (frame_index == 0) {
                if (!frame.has_camera) throw std::runtime_error("观测流首帧缺少相机外参");
                const Eigen::Isometry3d T_CI = frame.T_C_W * frame.T_W_I;
                R_CI = T_CI.linear();
                t_CI = T_CI.translation();
                T_I_C = T_CI.inverse();
            }
            stamps.push_back(frame.stamp_ns);
            TimedPose frontend_pose;
            frontend_pose.stamp_ns = frame.stamp_ns;
            frontend_pose.R = frame.T_W_I.linear();
            frontend_pose.p = frame.T_W_I.translation();
            frontend_poses.push_back(frontend_pose);
            TimedPose reference_pose;
            reference_pose.stamp_ns = frame.stamp_ns;
            if (!reference.sample(frame.stamp_ns, reference_pose.R, reference_pose.p)) {
                throw std::runtime_error("参考轨迹未覆盖观测流帧时间戳");
            }
            // 坐标按前端位姿变换，表面身份沿用观测流的完整槽位编号。
            for (const auto &point : frame.lidar_points) {
                if (!point.is_static) continue;
                const Eigen::Vector3d point_W = frontend_pose.R * point.point_I + frontend_pose.p;
                map.add_point(point.surface_id, point_W);
            }
            // 表面与视觉点的组合首次出现时，在前端世界系用图块自带的几何锚定路标。
            for (const auto &patch : frame.visual_patches) {
                if (!is_valid_surface_id(patch.surface_id) || patch.visual_point_id == 0 ||
                    patch.patch_side != kJointVisualPatchSide || patch.ref_patch.size() != kJointVisualPatchPixels) continue;
                const VisualKey key{patch.surface_id, patch.visual_point_id};
                if (!seen_visual_points.insert(key).second) continue;
                VisualLandmark landmark;
                if (!build_visual_landmark(patch, frontend_pose, T_I_C, landmark)) continue;
                landmark.first_frame_index = frame_index;
                landmarks.emplace(key, std::move(landmark));
            }
        }
    }
    const size_t frames_read = stamps.size();
    if (frames_read == 0) throw std::runtime_error("观测流不含任何帧");
    reference.set_frame_stamps(stamps);
    map.finalize();
    out.frames = frames_read;
    out.map_planes = map.size();
    out.visual_landmarks = landmarks.size();
    // 前端 Euler 一致伪 IMU 运动与初值 x0 = 前端首帧位姿/速度。
    const PseudoMotion motion = build_pseudo_motion(frontend_poses, stamps, true);
    // 消融前向方向取前端轨迹中心差分（与前端地图/先验同系，避免引入参考真值方向）。
    std::vector<Eigen::Vector3d> frontend_positions;
    frontend_positions.reserve(frontend_poses.size());
    for (const auto &pose : frontend_poses) frontend_positions.push_back(pose.p);
    const std::vector<Eigen::Vector3d> frontend_velocities = central_velocities(frontend_positions, stamps);
    std::vector<Eigen::Vector3d> frontend_forwards(frames_read, Eigen::Vector3d::UnitX());
    for (size_t i = 0; i < frames_read; ++i) frontend_forwards[i] = nearest_forward(frontend_velocities, i);
    const JointCovariance P0 = initial_prior_covariance();
    JointNavState x0;
    x0.R = frontend_poses[0].R;
    x0.p = frontend_poses[0].p;
    x0.v = motion.velocities[0];
    JointEstimatorConfig base_cfg;
    base_cfg.lidar_cfg.max_selected = config.dynamic_candidate_budget;
    // 双线性光度项和鲁棒权重需要反复线性化，动态流各臂使用相同的迭代上限。
    base_cfg.max_iterations = config.dynamic_max_iterations;
    base_cfg.enable_zupt = true;
    // ---- 全流估计：A/B/C 与 B 的 ZUPT 在同一流式 pass 内运行 ----
    {
        GroupSet groups(x0, P0, gravity, base_cfg, base_cfg, {base_cfg}, true, true);
        StaticTrustTable trust;
        ObservationStreamReader reader(paths.stream_path);
        ObservationFrameRecord frame;
        std::vector<uint64_t> new_retracted;
        for (size_t frame_index = 0; frame_index < frames_read; ++frame_index) {
            if (!reader.read_next(frame)) throw std::runtime_error("第二遍读取观测流帧数不足");
            const TimedPose &ref_pose = reference.frame_pose(frame_index);
            const TimedPose &frontend_pose = frontend_poses[frame_index];
            StreamFramePrepared prepared = prepare_stream_frame(frame, frontend_pose, map, landmarks, frame_index,
                                                                 R_CI, t_CI, nullptr, 0.0, trust, new_retracted);
            std::unique_ptr<InertialInterval> interval;
            std::unique_ptr<StationaryObservation> stationary;
            JointNavState anchor;
            if (frame_index == 0) {
                anchor = x0;
            } else {
                const InertialInterval pseudo = inertial_interval_between(
                    frontend_poses[frame_index - 1], frontend_poses[frame_index], motion.accel_W[frame_index], gravity);
                interval = std::make_unique<InertialInterval>(pseudo);
                stationary = std::make_unique<StationaryObservation>(stationary_observation_between(
                    frontend_poses[frame_index - 1], frontend_poses[frame_index], motion.accel_W[frame_index], gravity));
                anchor.R = frontend_poses[frame_index].R;
                anchor.p = frontend_poses[frame_index].p;
                anchor.v = motion.velocities[frame_index];
            }
            groups.step(frame_index, frame.stamp_ns, prepared.observations, prepared.camera, trust, interval.get(),
                        anchor, new_retracted, ref_pose.R, ref_pose.p, prepared.static_points, stationary.get());
        }
        finalize_group_set(groups, paths.trajectory_dir, "dynamic", config.write_trajectories, out.serial, out.joint,
                           out.lag, nullptr);
    }
    // ---- 走廊退化消融：同一地图/路标/流；屏蔽 |n_W·forward_k|>threshold 的静态 LiDAR 因子并注入前向加速度偏差 ----
    if (config.skip_ablation) return;
    const size_t ablation_limit =
        std::min(frames_read, config.ablation_frames > 0 ? config.ablation_frames : frames_read);
    ablation.mask_threshold = config.mask_threshold;
    ablation.forward_accel_bias_mps2 = config.ablation_forward_bias_mps2;
    ablation.frames = ablation_limit;
    if (ablation_limit > 0) {
        JointEstimatorConfig ablation_cfg = base_cfg;
        ablation_cfg.enable_zupt = false;
        JointEstimatorConfig gradient_cfg = ablation_cfg;
        gradient_cfg.visual_mode = VisualSelectionMode::GradientMagnitude;
        JointEstimatorConfig random_cfg = ablation_cfg;
        random_cfg.visual_mode = VisualSelectionMode::Random;
        GroupSet groups(x0, P0, gravity, ablation_cfg, ablation_cfg, {ablation_cfg, gradient_cfg, random_cfg}, false, true);
        StaticTrustTable trust;
        ObservationStreamReader reader(paths.stream_path);
        ObservationFrameRecord frame;
        std::vector<uint64_t> new_retracted;
        for (size_t frame_index = 0; frame_index < ablation_limit; ++frame_index) {
            if (!reader.read_next(frame)) throw std::runtime_error("消融遍读取观测流帧数不足");
            const TimedPose &ref_pose = reference.frame_pose(frame_index);
            const TimedPose &frontend_pose = frontend_poses[frame_index];
            const Eigen::Vector3d forward = frontend_forwards[frame_index];
            StreamFramePrepared prepared = prepare_stream_frame(frame, frontend_pose, map, landmarks, frame_index,
                                                                 R_CI, t_CI, &forward, config.mask_threshold, trust,
                                                                 new_retracted);
            ablation.masked_lidar_total += prepared.masked;
            ablation.unmasked_lidar_total += prepared.unmasked;
            std::unique_ptr<InertialInterval> interval;
            JointNavState anchor;
            if (frame_index == 0) {
                anchor = x0;
            } else {
                // 前向加速度偏差叠加在 Euler 一致世界系加速度上；锚点仍取无偏前端位姿。
                const Eigen::Vector3d biased_accel =
                    motion.accel_W[frame_index] + config.ablation_forward_bias_mps2 * forward;
                const InertialInterval pseudo =
                    inertial_interval_between(frontend_poses[frame_index - 1], frontend_poses[frame_index],
                                              biased_accel, gravity);
                interval = std::make_unique<InertialInterval>(pseudo);
                anchor.R = frontend_poses[frame_index].R;
                anchor.p = frontend_poses[frame_index].p;
                anchor.v = motion.velocities[frame_index];
            }
            groups.step(frame_index, frame.stamp_ns, prepared.observations, prepared.camera, trust, interval.get(),
                        anchor, new_retracted, ref_pose.R, ref_pose.p, prepared.static_points, nullptr);
        }
        const size_t candidate_total = ablation.masked_lidar_total + ablation.unmasked_lidar_total;
        // 屏蔽比例在“每帧均匀抽样且关联到有效平面”的静态候选上统计（与选点因子同口径）；未关联点无平面法向无法判定。
        ablation.masked_lidar_fraction =
            candidate_total > 0
                ? static_cast<double>(ablation.masked_lidar_total) / static_cast<double>(candidate_total)
                : 0.0;
        finalize_group_set(groups, paths.trajectory_dir, "ablation", config.write_trajectories, ablation.serial,
                           ablation.joint, ablation.lag, &ablation.visual_arms);
    }
}
} // 匿名命名空间
RetractableJointWindow::RetractableJointWindow() : RetractableJointWindow(Config{}) {}
RetractableJointWindow::RetractableJointWindow(const Config &config) : config_(config) {
    // RetractableLag 在节点数达到 7 时内部自动滑出队首，因此窗口容量必须固定为 7 帧。
    if (config_.window != 7) throw std::invalid_argument("可撤销滑窗仅支持 7 帧窗长");
    if (config_.center_index >= config_.window) throw std::invalid_argument("滑窗中心节点下标越界");
    if (!config_.gravity.allFinite()) throw std::invalid_argument("滑窗重力向量非法");
}
void RetractableJointWindow::reset(int64_t stamp_ns, const JointNavState &anchor,
                                   const JointCovariance &prior_covariance,
                                   std::vector<FactorRecord> factors) {
    if (!prior_covariance.allFinite()) throw std::invalid_argument("窗口先验协方差非有限");
    // 先验协方差须严格正定；以 Cholesky 分解成功为判据并求逆得到 15 维先验信息矩阵。
    const Eigen::LLT<JointCovariance> factor(prior_covariance);
    if (factor.info() != Eigen::Success) throw std::invalid_argument("窗口先验协方差非正定");
    LagPrior lag_prior;
    lag_prior.H = factor.solve(JointCovariance::Identity());
    lag_prior.H = (0.5 * (lag_prior.H + lag_prior.H.transpose())).eval();
    lag_prior.g = LagVector::Zero();
    if (!lag_prior.H.allFinite()) throw std::invalid_argument("窗口先验信息矩阵非有限");
    auto lag = std::make_unique<RetractableLag>(lag_prior);
    Node node;
    node.stamp_ns = stamp_ns;
    node.anchor = to_inertial_state(anchor);
    node.factors = std::move(factors);
    for (const auto &record : node.factors) node.coarse_gram += record.gram;
    node.coarse_gram = (0.5 * (node.coarse_gram + node.coarse_gram.transpose())).eval();
    // 首节点观测因子作为节点 0 观测 Gram 写入；空因子时保留先验本身。
    if (!node.factors.empty()) lag->replace(0, node.coarse_gram);
    nodes_.clear();
    nodes_.push_back(std::move(node));
    lag_ = std::move(lag);
    retracted_lidar_ = 0;
    retracted_visual_ = 0;
    retraction_events_ = 0;
    invalid_surface_rejections_ = 0;
}
void RetractableJointWindow::append(int64_t stamp_ns, const InertialRows &edge,
                                    const JointNavState &anchor,
                                    std::vector<FactorRecord> factors) {
    if (!lag_) throw std::runtime_error("窗口尚未重置，无法追加节点");
    // RetractableLag::append 在长度为 7 时自动 pop_front，节点向量需同步滑出队首。
    if (nodes_.size() == config_.window) nodes_.erase(nodes_.begin());
    PoseGram sum_gram = PoseGram::Zero();
    for (const auto &record : factors) sum_gram += record.gram;
    sum_gram = (0.5 * (sum_gram + sum_gram.transpose())).eval();
    lag_->append(edge, sum_gram);
    Node node;
    node.stamp_ns = stamp_ns;
    node.anchor = to_inertial_state(anchor);
    node.coarse_gram = sum_gram;
    node.factors = std::move(factors);
    nodes_.push_back(std::move(node));
    if (lag_->size() != nodes_.size()) throw std::runtime_error("滑窗节点与滞后求解器节点数不一致");
}
std::vector<LagVector> RetractableJointWindow::solve() {
    if (!lag_) return {};
    return lag_->solve();
}
RetractableJointWindow::RetractionResult RetractableJointWindow::retract_surface(uint64_t surface_id) {
    RetractionResult result;
    // 仅接受协议编码后的合法表面编号；0 与未编码小整数一律拒绝且不改动窗口。
    if (!is_valid_surface_id(surface_id)) {
        ++invalid_surface_rejections_;
        return result;
    }
    if (!lag_) return result;
    for (size_t node_index = 0; node_index < nodes_.size(); ++node_index) {
        Node &node = nodes_[node_index];
        // 只按完整表面编号撤销该面的全部点和图块；未命中时不移动任何因子。
        const auto end = std::remove_if(node.factors.begin(), node.factors.end(), [&](const FactorRecord &record) {
            if (record.surface_id != surface_id) return false;
            if (record.visual) ++result.removed_visual;
            else ++result.removed_lidar;
            return true;
        });
        if (end == node.factors.end()) continue;
        ++result.removed_nodes;
        node.factors.erase(end, node.factors.end());
        // 逐节点以剩余因子 Gram 重新求和（而非相减），避免半正定矩阵的舍入漂移。
        PoseGram gram = PoseGram::Zero();
        for (const auto &record : node.factors) gram += record.gram;
        node.coarse_gram = 0.5 * (gram + gram.transpose());
        lag_->replace(node_index, node.coarse_gram);
    }
    if (result.removed_lidar + result.removed_visual > 0) {
        ++retraction_events_;
        retracted_lidar_ += result.removed_lidar;
        retracted_visual_ += result.removed_visual;
    }
    return result;
}
const std::vector<RetractableJointWindow::Node> &RetractableJointWindow::nodes() const noexcept {
    return nodes_;
}
size_t RetractableJointWindow::size() const noexcept { return nodes_.size(); }
size_t RetractableJointWindow::lag_size() const noexcept { return lag_ ? lag_->size() : 0; }
size_t RetractableJointWindow::last_eliminations() const noexcept { return lag_ ? lag_->last_eliminations() : 0; }
JointNavState RetractableJointWindow::estimate(size_t node_index, const LagVector &delta) const {
    const Node &node = nodes_.at(node_index);
    // 节点估计 = 锚点右乘 15 维切空间增量（旋转右乘 Exp，其余分量直接相加）。
    return retract_joint_state(from_inertial_state(node.anchor), delta);
}
size_t RetractableJointWindow::retracted_lidar() const noexcept { return retracted_lidar_; }
size_t RetractableJointWindow::retracted_visual() const noexcept { return retracted_visual_; }
size_t RetractableJointWindow::retraction_events() const noexcept { return retraction_events_; }
size_t RetractableJointWindow::invalid_surface_rejections() const noexcept { return invalid_surface_rejections_; }
BenchmarkReport run_joint_surface_benchmarks(const BenchmarkPaths &paths, const BenchmarkConfig &config) {
    BenchmarkReport report;
    report.config = config;
    // 有限差分雅可比与 ZUPT 开关自检始终运行。
    report.jacobian = run_jacobian_self_check();
    report.zupt = run_zupt_check();
    if (!paths.corridor_npz.empty()) run_corridor(paths, config, report.corridor);
    if (!paths.stream_path.empty()) run_dynamic(paths, config, report.dynamic_stream, report.ablation);
    return report;
}

} // 命名空间 embodied_navigation::unified_map
