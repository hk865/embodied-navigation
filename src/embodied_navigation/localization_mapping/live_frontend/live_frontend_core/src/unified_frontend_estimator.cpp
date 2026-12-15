#include "unified_frontend_estimator_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <set>
#include <tuple>
#include <utility>

namespace embodied_navigation::live_frontend {

using namespace estimator_internal;

namespace {
constexpr size_t kNoSurfaceIndex = std::numeric_limits<size_t>::max();

double elapsed_ms(const std::chrono::steady_clock::time_point &start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

bool image_usable(const CurrentImage *image) {
    return image != nullptr && !image->rectified_gray.empty() &&
           image->rectified_gray.cols > 0 && image->rectified_gray.rows > 0 &&
           std::isfinite(image->fx) && image->fx > 0.0 && std::isfinite(image->fy) && image->fy > 0.0;
}

Eigen::Isometry3d pose_of(const StatesGroup &state) {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.linear() = state.rot_end;
    T.translation() = state.pos_end;
    return T;
}

// 参考帧证据：当前图、位姿、曝光、噪声与内参一并固化；sample 列表与观测纹素同序。
std::shared_ptr<const ReferenceImage> make_reference_image(
    const CurrentImage &image, const LidarFrameInput &frame, const StatesGroup &state,
    const Eigen::Matrix<double, 6, 6> &pose_cov, const ImagePyramid &pyramid,
    const UnifiedFrontendEstimatorConfig &config, const std::vector<Eigen::Vector2d> &sample_uv,
    const std::vector<double> &sample_intensities) {
    auto ref = std::make_shared<ReferenceImage>();
    ref->camera_id = image.camera_id;
    ref->source_stamp_ns = image.source_stamp_ns;
    ref->calibration_revision = frame.calibration_revision;
    ref->T_C_I = image.T_C_I;
    ref->evidence.keyframe_id = frame.keyframe_id;
    ref->evidence.stamp_ns = frame.stamp_ns;
    ref->evidence.T_C_W = image.T_C_I * pose_of(state).inverse();
    ref->evidence.pose_cov = pose_cov;
    ref->evidence.fx = image.fx;
    ref->evidence.fy = image.fy;
    ref->evidence.cx = image.cx;
    ref->evidence.cy = image.cy;
    ref->evidence.exposure_a = state.inv_expo_time;
    ref->evidence.exposure_b = 0.0;
    ref->evidence.intensity_sigma = frame_intensity_sigma(config);
    ref->evidence.image = pyramid.levels[0];
    ref->evidence.sample_uv = sample_uv;
    ref->evidence.sample_intensities = sample_intensities;
    return ref;
}

// 当前选中激光组中属于地图静态面（非 LVFT 虚拟面）的组数：可信静态 LiDAR 参照判据。
size_t count_selected_map_groups(const std::vector<VerifiedSurfaceLidarGroup> &groups,
                                 const std::vector<size_t> &selected_group_indices) {
    size_t count = 0;
    for (const size_t gi : selected_group_indices) {
        if (gi < groups.size() && groups[gi].surface_index != kNoSurfaceIndex) {
            ++count;
        }
    }
    return count;
}

// 视觉视差：对 h>0 已评估纹素，当前零层投影与最新参考视图 pixel_level_zero 的 RMS。
double visual_parallax_rms(const std::vector<EvaluatedTexel> &evaluated) {
    double sum_sq = 0.0;
    size_t count = 0;
    for (const EvaluatedTexel &ev : evaluated) {
        if (!ev.has_row || !ev.selected.patch) {
            continue;
        }
        const auto &texels = ev.selected.patch->texels;
        if (ev.selected.texel_index >= texels.size()) {
            continue;
        }
        const auto &views = texels[ev.selected.texel_index].views;
        const TexelObservation *latest = nullptr;
        for (auto it = views.rbegin(); it != views.rend(); ++it) {
            if (it->source && it->pixel_level_zero.allFinite()) {
                latest = &(*it);
                break;
            }
        }
        if (latest == nullptr) {
            continue;
        }
        sum_sq += (ev.pixel_level_zero - latest->pixel_level_zero).squaredNorm();
        ++count;
    }
    return count > 0 ? std::sqrt(sum_sq / static_cast<double>(count)) : 0.0;
}

// 单源关键组剔除总数（按 source_group 组数，与 selected 剔除、点归属严格一致）。
size_t count_rejected_groups(const std::vector<unsigned char> &mask) {
    size_t count = 0;
    for (const unsigned char v : mask) {
        count += (v != 0) ? 1 : 0;
    }
    return count;
}

// 每帧至多提交一次静止判定，证据不足时透传速度不确定标志。
struct ZuptDecision {
    bool active = false;
    bool velocity_uncertain = false;
};
} // namespace

UnifiedFrontendEstimator::UnifiedFrontendEstimator(UnifiedFrontendEstimatorConfig config)
    : config_(std::move(config)) {}

FrameEstimationResult UnifiedFrontendEstimator::estimate_frame(
    const FrozenFrontendMapView &map_view, const LidarFrameInput &frame,
    const CurrentImage *image, const LiveSurfaceFrame &live_frame) {
    const auto t_start = std::chrono::steady_clock::now();
    FrameEstimationResult result;
    // 每次试算从同一帧前状态出发，只在终态提交一次滞回。提前拒绝或初始化均中断连续性。
    const auto before_frame = stationary_detector_;
    stationary_detector_.reset();
    result.velocity_uncertain = config_.zupt_enabled;
    result.final_state = frame.prior;
    result.candidate_points = frame.points_body.size();
    result.commit_batch.base = map_view.meta;
    result.commit_batch.keyframe_id = frame.keyframe_id;
    result.commit_batch.stamp_ns = frame.stamp_ns;
    result.commit_batch.T_W_I = pose_of(frame.prior);
    result.commit_batch.pose_cov = frame.prior.cov.topLeftCorner<6, 6>();
    result.commit_batch.mode = CommitMode::Reject;

    // 前置校验：reset/calibration 匹配、prior 有限且协方差正定、候选点非空。
    if (frame.reset_generation != map_view.meta.reset_generation ||
        frame.calibration_revision != map_view.meta.calibration_revision ||
        !prior_is_finite(frame.prior) || !prior_cov_is_spd(frame.prior) ||
        frame.points_body.empty()) {
        result.solve_time_ms = elapsed_ms(t_start);
        return result;
    }
    const bool image_ok = image_usable(image);
    ImagePyramid frame_pyr;
    if (image_ok) {
        frame_pyr = build_image_pyramid(image->rectified_gray);
    }

    // 跟踪集为空：仅在初始化期走 Bootstrap，只积累动态过滤后的候选证据。
    if (map_view.tracking_surfaces.empty()) {
        if (!map_view.bootstrap_allowed) {
            result.solve_time_ms = elapsed_ms(t_start);
            return result;
        }
        const PointScanStampResolver scan_stamps(frame);
        FrameMapCommitBatch &batch = result.commit_batch;
        const Eigen::Matrix3d &R = frame.prior.rot_end;
        const Eigen::Vector3d &t = frame.prior.pos_end;
        for (size_t i = 0; i < frame.points_body.size(); ++i) {
            const pointWithVar &pt = frame.points_body[i];
            if (!pt.point_i.allFinite() || !pt.cov_I.allFinite()) {
                continue;
            }
            const Eigen::Vector3d p_W = R * pt.point_i + t;
            if (live_frame.excluded(p_W)) {
                ++result.rejected_dynamic_box;
                result.dynamic_points_W.push_back(p_W);
                continue;
            }
            FrameMapCommitBatch::PointSampleI sample;
            sample.point_index = i;
            sample.surface_id = 0;
            sample.point_I = pt.point_i;
            sample.cov_I = pt.cov_I;
            sample.static_prior = 0.5;
            sample.scan_stamp_ns = scan_stamps.resolve(pt.point_i);
            batch.candidate_lidar_points.push_back(sample);
        }
        result.final_state = frame.prior;
        result.converged = false;
        result.state_valid = true;
        batch.mode = CommitMode::Bootstrap;
        batch.T_W_I = pose_of(frame.prior);
        batch.pose_cov = frame.prior.cov.topLeftCorner<6, 6>();
        batch.pose_valid = true;
        batch.extrinsic_valid = true;
        batch.lidar_admitted = !batch.candidate_lidar_points.empty();
        batch.visual_admitted = false;
        batch.measured_returns = frame.measured_returns;
        if (image_ok && frame_pyr.valid()) {
            batch.reference_image = make_reference_image(*image, frame, frame.prior,
                                                         batch.pose_cov, frame_pyr, config_, {}, {});
        }
        result.solve_time_ms = elapsed_ms(t_start);
        return result;
    }

    const int max_iterations = std::max(0, config_.max_iterations);
    StatesGroup x = frame.prior;
    StatesGroup last_assoc_state = x;
    std::vector<VerifiedSurfaceLidarGroup> cached_groups;
    std::vector<VerifiedSurfaceLidarGroup> active;
    CompressedLidarSelection cached_sel;
    const LvftPlaneCache *lvft_cache = nullptr;
    // 候选和写图使用全量新关联，抛光用的点面子集只可收缩。
    auto refresh_assoc = [&](bool keep_subset) {
        cached_groups = verify_and_associate_geometry(map_view, frame, x, live_frame, result);
        lvft_cache = static_cast<const LvftPlaneCache *>(lvft_plane_cache_.get());
        cached_sel = select_associated_lidar(lvft_cache, map_view, frame, cached_groups, x,
                                             config_, active, keep_subset);
        last_assoc_state = x;
    };
    const auto moved_far = [&](const StatesGroup &anchor) {
        return (x.pos_end - anchor.pos_end).norm() >= 0.008 ||
               log_so3(anchor.rot_end.transpose() * x.rot_end).norm() >= 0.008;
    };
    refresh_assoc(false);

    // 试算与联合抛光共用状态更新预算。纯激光帧直接进入联合循环。
    int steps = 0;
    auto take_step = [&](const JointSystem &sys, const std::vector<JointSurfaceInput> &inputs,
                         bool include_zupt, double &lambda, bool &small_full_step) {
        const NonlinearCostFunctor cost = [&](const StatesGroup &xc) {
            return evaluate_joint_nonlinear_cost(xc, frame.prior, frame.points_body, inputs,
                                                 image, &frame_pyr, config_, include_zupt, 0.02);
        };
        Vec19 delta;
        double alpha = 0.0;
        double accepted_lambda = 0.0;
        if (!sys.valid || !compute_lm_step_with_cost(sys.H, sys.g, x, cost, lambda, delta,
                                                     alpha, &accepted_lambda)) {
            return false;
        }
        x = apply_state_delta(x, delta);
        ++steps;
        // 使用实际解方程时的阻尼，不能用为下一轮缩小后的值。
        small_full_step = alpha >= 0.999 && accepted_lambda <= 1e-2 &&
                          step_converged(delta, config_.rot_converge_deg, config_.trans_converge_cm);
        return true;
    };
    if (image_ok && frame_pyr.valid() && max_iterations > 1) {
        double trial_lambda = 1e-4;
        const auto inputs = build_joint_surfaces(lvft_cache, map_view, frame, active, {}, x, config_,
                                                  cached_sel.rejected_sources);
        const auto sys = assemble_joint_system(x, frame.prior, inputs);
        bool small = false;
        if (!take_step(sys, inputs, false, trial_lambda, small)) {
            result.solve_time_ms = elapsed_ms(t_start);
            return result;
        }
    }

    double gn_lambda = 1e-4;
    bool gn_failed = false;
    std::vector<SelectedVisualTexel> selected;
    size_t initial_texel_count = 0;
    ZuptDecision zupt;
    bool visual_initialized = false;
    StatesGroup visual_anchor = x;
    bool reselected = false;
    auto tentative_detector = before_frame;
    // 选中集在抛光中可能收缩。逐轮复核实际信息，禁止用候选池的满秩结论替代。
    auto decide_zupt = [&](const CompressedLidarSelection &sel, const std::vector<VisualRowBlock> &rows,
                           const std::vector<EvaluatedTexel> &evaluated,
                           const StatesGroup &state) -> ZuptDecision {
        ZuptDecision decision;
        if (!config_.zupt_enabled) {
            return decision;
        }
        const double scan_s = static_cast<double>(frame.stamp_ns) * 1e-9;
        const auto &cmd = frame.command;
        if (!frame.imu_window.ready(scan_s) || !frame.control_allows_stationary ||
            !cmd || !cmd->body.isZero(0.) || !(scan_s >= cmd->stamp_s &&
                                              scan_s - cmd->stamp_s <= live_control::command_lifetime_s)) {
            tentative_detector.reset();
            decision.velocity_uncertain = true;
            return decision;
        }
        const bool have_static_lidar = count_selected_map_groups(cached_groups, sel.selected_group_indices) > 0;
        bool have_visual_rows = false;
        Mat6 H = sel.diag.H_selected;
        for (const auto &row : rows) {
            if (!(row.weight > 0.0) || !std::isfinite(row.weight) || !row.J_state.allFinite()) continue;
            const auto J = row.J_state.leftCols<6>();
            H.noalias() += row.weight * J.transpose() * J;
            have_visual_rows = true;
        }
        const Mat6 D = lidar_scale_matrix(config_.scale_l0_m);
        const Mat6 normalized = D.transpose() * H * D;
        const Eigen::SelfAdjointEigenSolver<Mat6> spectrum(normalized, Eigen::EigenvaluesOnly);
        const bool lv_observable = (have_static_lidar || have_visual_rows) &&
            spectrum.info() == Eigen::Success && spectrum.eigenvalues().minCoeff() > config_.info_threshold;
        double rel_shift_m = 0.0;
        if (have_static_lidar || have_visual_rows) {
            if (map_view.last_tracking_id != 0 && have_static_lidar) {
                rel_shift_m = (state.pos_end - map_view.last_tracking_T_W_I.translation()).norm();
            } else {
                rel_shift_m = (state.pos_end - frame.prior.pos_end).norm();
            }
            if (!std::isfinite(rel_shift_m)) {
                rel_shift_m = 0.0;
            }
        }
        unified_map::StationaryObservation obs;
        const StationaryImuInitialization &stats = frame.imu_window.statistics();
        obs.gyro_debiased_rads = stats.mean_gyro;
        obs.specific_force_debiased_mps2 = stats.mean_acc;
        obs.has_cmd_vel = true;
        obs.cmd_vel_mps = cmd->body;
        obs.lv_observable = lv_observable;
        obs.lv_rel_shift_m = rel_shift_m;
        obs.visual_parallax_px = have_visual_rows ? visual_parallax_rms(evaluated) : 0.0;
        tentative_detector = before_frame;
        const auto dec = tentative_detector.update(obs);
        decision.velocity_uncertain = dec.velocity_uncertain;
        decision.active = dec.is_stationary && !dec.velocity_uncertain;
        return decision;
    };

    SelectedTexelEvaluationOutput final_vis;
    JointSystem final_sys;
    bool check_convergence = false;
    for (;;) {
        const bool exhausted = steps >= max_iterations;
        // 每步复核已选点，尽早消化门控引起的变化。终态和单源判定必须核验整个候选池。
        if (exhausted || check_convergence || gn_failed) {
            refresh_assoc(true);
        } else if (steps == 1 && moved_far(last_assoc_state) && steps + 2 < max_iterations) {
            // 只在首次校正后允许重新分配预算，后续每步仅缩减失效的点面配对。
            refresh_assoc(false);
        } else if (steps > 0 && (config_.zupt_enabled || live_frame.hasPriors())) {
            // 试算可能改变静态参照与外部平面归属，两者均须重验。
            refresh_assoc(true);
        } else if (steps > 0 && config_.selection_enabled) {
            recheck_active_points(map_view, frame, x, live_frame, config_, active);
        }

        if (image_ok && frame_pyr.valid()) {
            // 大位移后原格网的高梯度采样会失效。在尚有抛光预算时按当前投影重新分配视觉预算。
            const bool refresh_rows = visual_initialized && !reselected && moved_far(visual_anchor) &&
                !check_convergence && !gn_failed && steps + 2 < max_iterations && !final_vis.rows.empty();
            if (!visual_initialized || refresh_rows) {
                visual_anchor = x;
                auto vis = select_weak_subspace_texels_impl(
                    config_, map_view, frame, *image, frame_pyr, x, live_frame, cached_sel.diag,
                    cached_sel.rejected_sources);
                if (refresh_rows) {
                    // 首见证据不参与定位，保持原采样身份直至终态，禁止在失效时换点写图。
                    vis.selected.resize(vis.rows.size());
                    for (const auto &texel : selected) {
                        if (!(texel.patch->texels[texel.texel_index].history_precision > 0.0))
                            vis.selected.push_back(texel);
                    }
                    reselected = true;
                } else {
                    final_vis.rows = std::move(vis.rows);
                    final_vis.evaluated = std::move(vis.evaluated);
                }
                selected = std::move(vis.selected);
                initial_texel_count = selected.size();
            }
            if (visual_initialized) {
                // 图像梯度随亚像素位置变化。缓存只保留身份，每轮重采样并仅使用本轮通过门控的行。
                final_vis = evaluate_selected_texels_impl(
                    config_, map_view, frame, *image, frame_pyr, x, live_frame, selected, true,
                    cached_sel.rejected_sources);
            }
        }
        visual_initialized = true;
        zupt = decide_zupt(cached_sel, final_vis.rows, final_vis.evaluated, x);
        const auto inputs = build_joint_surfaces(lvft_cache, map_view, frame, active,
                                                 final_vis.rows, x, config_, cached_sel.rejected_sources);
        final_sys = assemble_joint_system(x, frame.prior, inputs, zupt.active, 0.02);
        if (exhausted || gn_failed) break;
        if (check_convergence && final_sys.valid) {
            // 小全步只触发复核。新关联的无阻尼步仍大时，继续在剩余预算内抛光。
            Eigen::LLT<Mat19> llt(final_sys.H);
            if (llt.info() == Eigen::Success &&
                step_converged(-llt.solve(final_sys.g), config_.rot_converge_deg, config_.trans_converge_cm)) {
                break;
            }
        }
        gn_failed = !take_step(final_sys, inputs, zupt.active, gn_lambda, check_convergence);
    }

    const auto &final_groups = cached_groups;
    const auto &final_sel = cached_sel;
    const auto &rejection_mask = final_sel.rejection_mask;

    size_t selected_lidar_points = 0;
    for (const auto &g : active) {
        selected_lidar_points += g.point_indices.size();
    }
    bool healthy = final_sys.valid && !gn_failed && x.rot_end.allFinite() && x.pos_end.allFinite() &&
                   x.vel_end.allFinite() && x.bias_g.allFinite() && x.bias_a.allFinite() &&
                   x.gravity.allFinite() && std::isfinite(x.inv_expo_time) &&
                   rotation_is_orthonormal(x.rot_end);
    Mat19 P_final = Mat19::Zero();
    Vec19 delta_final = Vec19::Zero();
    bool spd = false;
    if (healthy) {
        const Mat19 A_final = 0.5 * (final_sys.H + final_sys.H.transpose());
        Eigen::LLT<Mat19> llt(A_final);
        if (llt.info() == Eigen::Success) {
            P_final = llt.solve(Mat19::Identity());
            if (P_final.allFinite()) {
                P_final = 0.5 * (P_final + P_final.transpose());
                delta_final = -llt.solve(final_sys.g);
                spd = delta_final.allFinite();
            }
        }
    }
    // 有效观测只认真实 LiDAR 关联或视觉定位行；ZUPT 单独存在不构成有效定位观测。
    const bool effective_obs = selected_lidar_points > 0 || !final_vis.rows.empty();
    healthy = healthy && spd && effective_obs;
    // 严格终态收敛判据：始终按配置阈值检查无阻尼终态步长，不做任何放宽；预算用尽未达标即 Reject。
    const bool final_step_small =
        healthy && step_converged(delta_final, config_.rot_converge_deg, config_.trans_converge_cm);
    const bool converged = healthy && final_step_small;

    // 结果摘要（失败也保留终态计数，便于诊断）。
    result.selected_lidar_points = selected_lidar_points;
    result.selected_texels = final_vis.evaluated.size();
    result.used_visual = !final_vis.rows.empty();
    result.used_zupt = zupt.active;
    result.velocity_uncertain = zupt.velocity_uncertain;
    result.rejected_occluded = initial_texel_count - final_vis.evaluated.size();
    result.rejected_single_source = count_rejected_groups(rejection_mask);
    result.lidar_diag = final_sel.diag;
    result.converged = converged;
    result.state_valid = converged;
    if (converged) {
        StatesGroup final_state = x;
        final_state.cov = P_final;
        result.final_state = final_state;
    } else {
        result.final_state = frame.prior;
    }

    FrameMapCommitBatch &batch = result.commit_batch;
    if (!converged) {
        batch.mode = CommitMode::Reject;
        batch.T_W_I = pose_of(frame.prior);
        batch.pose_cov = frame.prior.cov.topLeftCorner<6, 6>();
        batch.pose_valid = false;
        batch.extrinsic_valid = false;
        result.solve_time_ms = elapsed_ms(t_start);
        return result;
    }

    if (config_.zupt_enabled) stationary_detector_ = std::move(tentative_detector);
    batch.mode = CommitMode::Tracking;
    batch.T_W_I = pose_of(x);
    batch.pose_cov = P_final.topLeftCorner<6, 6>();
    batch.pose_valid = true;
    batch.extrinsic_valid = true;
    batch.lidar_admitted = result.verified_points > 0;
    batch.visual_admitted = result.used_visual;
    batch.measured_returns = frame.measured_returns;

    // 终态点归属：静态=通过门控且属于未被单源剔除的地图面；候选=其余非动态有效点。
    const PointScanStampResolver scan_stamps(frame);
    const Eigen::Matrix3d &Rf = x.rot_end;
    const Eigen::Vector3d &tf = x.pos_end;
    std::vector<unsigned char> is_dynamic(frame.points_body.size(), 0);
    std::vector<unsigned char> is_static(frame.points_body.size(), 0);
    std::vector<uint64_t> static_sid(frame.points_body.size(), 0);
    std::vector<double> static_prior_val(frame.points_body.size(), 0.5);
    for (size_t i = 0; i < frame.points_body.size(); ++i) {
        const pointWithVar &pt = frame.points_body[i];
        if (!pt.point_i.allFinite() || !pt.cov_I.allFinite()) {
            is_dynamic[i] = 1; // 非有限点不写图
            continue;
        }
        if (live_frame.excluded(Rf * pt.point_i + tf)) {
            is_dynamic[i] = 1;
        }
    }
    for (size_t gi = 0; gi < final_groups.size(); ++gi) {
        const VerifiedSurfaceLidarGroup &g = final_groups[gi];
        if (gi < rejection_mask.size() && rejection_mask[gi] != 0) {
            continue; // 单源关键组整组剔除，点归候选
        }
        if (g.surface_index == kNoSurfaceIndex) {
            continue; // LVFT 弱先验不算地图精确关联，点归候选
        }
        SurfacePlane plane;
        if (!resolve_group_plane(lvft_cache, map_view, g, plane)) {
            continue;
        }
        for (const size_t idx : g.point_indices) {
            if (idx >= frame.points_body.size() || is_dynamic[idx] != 0) {
                continue;
            }
            is_static[idx] = 1;
            static_sid[idx] = g.surface_id;
            static_prior_val[idx] = plane.static_prior;
        }
    }
    std::vector<int64_t> stamps(frame.points_body.size());
    #pragma omp parallel for num_threads(4) if(frame.points_body.size() >= 1024)
    for (size_t i = 0; i < frame.points_body.size(); ++i) {
        if (!is_dynamic[i]) stamps[i] = scan_stamps.resolve(frame.points_body[i].point_i);
    }
    for (size_t i = 0; i < frame.points_body.size(); ++i) {
        if (is_dynamic[i] != 0) {
            continue;
        }
        const pointWithVar &pt = frame.points_body[i];
        FrameMapCommitBatch::PointSampleI sample;
        sample.point_index = i;
        sample.point_I = pt.point_i;
        sample.cov_I = pt.cov_I;
        sample.scan_stamp_ns = stamps[i];
        if (is_static[i] != 0) {
            sample.surface_id = static_sid[i];
            sample.static_prior = static_prior_val[i];
            batch.static_lidar_points.push_back(sample);
        } else {
            sample.surface_id = 0;
            sample.static_prior = 0.5;
            batch.candidate_lidar_points.push_back(sample);
        }
    }

    // 终态射线关联（命中/穿空，覆盖 tracking 与 Disputed 争议面），仅在实际传感器参数齐备时生成。
    batch.rays = build_rays(map_view, batch.measured_returns, batch.T_W_I, batch.pose_cov);

    // 视觉运动反证：仅当终态系统健康且全局 LiDAR 良态（mean_nis<=4 且 WellConditioned）时，
    // 生成 MotionMatch 供 map 降权/争议判定；异常纹素不得进入 observed_texels 污染静态纹理均值。
    if (healthy && final_sys.valid && !gn_failed && result.mean_nis <= 4.0 &&
        final_sel.diag.status == unified_map::ObservabilityStatus::WellConditioned && image_ok &&
        frame_pyr.valid()) {
        batch.motion_matches = collect_visual_motion_matches(config_, map_view, frame, *image,
                                                             frame_pyr, x, live_frame, final_sel.rejected_sources);
    }
    std::set<std::tuple<uint64_t, uint64_t, size_t>> motion_keys;
    for (const FrameMapCommitBatch::MotionMatch &mm : batch.motion_matches) {
        motion_keys.emplace(mm.surface_id, mm.patch_id, mm.texel_index);
    }
    const auto is_motion_texel = [&](const EvaluatedTexel &ev) -> bool {
        if (!ev.selected.patch) {
            return false;
        }
        return motion_keys.count(std::make_tuple(ev.surface_id, ev.selected.patch->patch_id,
                                                 ev.selected.texel_index)) != 0;
    };

    // 参考图像与终态观测纹素（含 h==0 证据纹素），供 map 可逆纹理池记录。
    if (image_ok && frame_pyr.valid()) {
        std::vector<Eigen::Vector2d> sample_uv;
        std::vector<double> sample_intensities;
        sample_uv.reserve(final_vis.evaluated.size());
        sample_intensities.reserve(final_vis.evaluated.size());
        for (const EvaluatedTexel &ev : final_vis.evaluated) {
            if (is_motion_texel(ev)) {
                continue;
            }
            sample_uv.push_back(ev.pixel_level_zero);
            sample_intensities.push_back(ev.intensity);
        }
        batch.reference_image = make_reference_image(*image, frame, x, batch.pose_cov, frame_pyr,
                                                      config_, sample_uv, sample_intensities);
    }
    if (batch.reference_image && !final_vis.evaluated.empty()) {
        const double a = x.inv_expo_time;
        batch.observed_texels.reserve(final_vis.evaluated.size());
        for (const EvaluatedTexel &ev : final_vis.evaluated) {
            if (!ev.selected.patch || is_motion_texel(ev)) {
                continue;
            }
            FrameMapCommitBatch::PatchSample ps;
            ps.surface_id = ev.surface_id;
            ps.patch_id = ev.selected.patch->patch_id; // 已有 patch 传真实 id；0 表示由 map 自动建默认 patch
            ps.candidate_index = 0;
            ps.observation.source = batch.reference_image;
            // 契约与 map 约定：local_uv_m 为相对 anchor q0 的切向坐标 (u,v)。
            ps.observation.local_uv_m = ev.local_uv_m;
            ps.observation.pixel_level_zero = ev.pixel_level_zero;
            ps.observation.pyramid_level = ev.pyramid_level;
            ps.observation.intensity = a * ev.intensity;
            const double variance = a * a * ev.intensity_sigma * ev.intensity_sigma;
            ps.observation.variance = (variance > 0.0 && std::isfinite(variance)) ? variance : 1.0;
            batch.observed_texels.push_back(ps);
        }
    }
    result.solve_time_ms = elapsed_ms(t_start);
    return result;
}

} // namespace embodied_navigation::live_frontend
