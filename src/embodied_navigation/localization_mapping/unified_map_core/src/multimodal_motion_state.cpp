#include "multimodal_motion_internal.hpp"

#include "embodied_navigation/unified_map_core/ray_traversal.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <vector>

namespace embodied_navigation::unified_map::motion_detail {

namespace {

constexpr double kMinSpectralGap = 1e-6;

// 将曲面法向统一朝向传感器一侧，保证跨帧点面偏移符号一致。
Eigen::Vector3d orient_normal_toward(const Eigen::Vector3d &normal, const Eigen::Vector3d &center,
                                     const Eigen::Vector3d &sensor_origin) {
    if (!normal.allFinite() || !center.allFinite() || !sensor_origin.allFinite()) {
        return normal;
    }
    if (normal.dot(sensor_origin - center) < 0.0) {
        return -normal;
    }
    return normal;
}

// 判断本次未遮挡穿空是否来自独立视角：只有射线原点距离或观察方向夹角能提供空间基线。
bool is_independent_pass(const SurfaceMotionConfig &config, const SurfaceState &st,
                         const RayEvidence &evidence) {
    if (!st.has_pass_origin) {
        return true;
    }
    if ((evidence.pass_origin - st.last_pass_origin_W).norm() >=
        config.independent_view_distance_m) {
        return true;
    }
    if (st.plane_valid && st.center_W.allFinite()) {
        const Eigen::Vector3d view_now = (evidence.pass_origin - st.center_W).normalized();
        const Eigen::Vector3d view_last = (st.last_pass_origin_W - st.center_W).normalized();
        const double cosine = clamp_value(view_now.dot(view_last), -1.0, 1.0);
        if (std::acos(cosine) >= config.independent_view_angle_rad) {
            return true;
        }
    }
    return false;
}

} // 命名空间

void update_prior_surface_state(const SurfaceMotionConfig &config, SurfaceState &st,
                                int64_t stamp_ns, const std::vector<Eigen::Vector3d> *points,
                                const ClusterGeometry *cluster, const RayEvidence *ray_ev,
                                const SurfaceVisualEvidence *vis_ev) {
    const size_t n_points = points ? points->size() : 0;
    const size_t n_ray_consistent = ray_ev ? ray_ev->consistent : 0;
    const size_t n_ray_pass = ray_ev ? ray_ev->pass : 0;
    const size_t n_ray_occluded = ray_ev ? ray_ev->occluded : 0;
    const bool observed = n_points > 0 || n_ray_consistent > 0;
    // 同一支撑域内近景与穿空可同时出现。只要还有近景，穿空就不能给消失投票。
    const bool any_occluded = n_ray_occluded > 0 || (vis_ev && vis_ev->occluded_count > 0);
    const bool pass_now = !observed && !any_occluded && n_ray_pass > 0;
    const double total_geo =
        static_cast<double>(n_ray_consistent + n_ray_pass + n_ray_occluded);
    const auto set_state = [&](SurfaceMotionState next) {
        if (st.state != next) {
            st.state = next;
            st.state_since_ns = stamp_ns;
        }
    };
    MotionInconsistencyVector e{};
    if (!any_occluded && total_geo > 0.0) {
        e.visibility = std::min(1.0, static_cast<double>(n_ray_pass) / total_geo);
    }
    st.occlusion_protected = false;

    st.e = e;
    st.restart_geometry = false;
    if (st.state == SurfaceMotionState::DisappearedStructure) {
        if (n_points == 0) {
            return;
        }
        st.restart_geometry = true;
        st.appeared_in_verified_free_space = true;
        set_state(config.arm == SurfaceMotionArm::LidarVoxelVisibilityOnly
                      ? SurfaceMotionState::StaticBackground
                      : SurfaceMotionState::NewlyAppearedForeground);
        st.log_odds = config.initial_log_odds;
        st.q = sigmoid_value(st.log_odds);
        st.stable_static_frames = 0;
        st.observations = 0;
        st.motion_confirmations = 0;
        st.relocated_object = false;
        st.first_seen_ns = stamp_ns;
        st.existence_first_seen_ns = stamp_ns;
        st.existence_last_seen_ns = stamp_ns;
    }
    // 三臂都只对无遮挡、视角独立的穿空投票。
    if (!observed && any_occluded) {
        if (st.state == SurfaceMotionState::StaticBackground ||
            st.state == SurfaceMotionState::RelocatedStoppedObject) {
            set_state(SurfaceMotionState::TemporaryOcclusion);
        }
        st.occlusion_protected = true;
        return;
    }
    if (st.state == SurfaceMotionState::TemporaryOcclusion) {
        set_state(st.relocated_object ? SurfaceMotionState::RelocatedStoppedObject
                                      : SurfaceMotionState::StaticBackground);
    }
    if (pass_now) {
        st.motion_confirmations = 0;
        st.stable_static_frames = 0;
        if (is_independent_pass(config, st, *ray_ev)) {
            ++st.independent_free_passes;
            st.last_pass_origin_W = ray_ev->pass_origin;
            st.has_pass_origin = true;
            st.log_odds = clamp_value(st.log_odds - config.visibility_pass_penalty,
                                      config.log_odds_min, config.log_odds_max);
            st.q = sigmoid_value(st.log_odds);
        }
        if (st.independent_free_passes >= config.disappear_confirm_passes) {
            set_state(SurfaceMotionState::DisappearedStructure);
            st.log_odds = config.log_odds_min;
            st.q = sigmoid_value(st.log_odds);
            st.relocated_object = false;
            return;
        }
        return;
    }
    if (config.arm == SurfaceMotionArm::LidarVoxelVisibilityOnly) {
        if (observed) {
            set_state(SurfaceMotionState::StaticBackground);
            st.independent_free_passes = 0;
            st.has_pass_origin = false;
            st.log_odds = clamp_value(st.log_odds + 0.5 * config.static_support_gain,
                                      config.log_odds_min, config.log_odds_max);
            st.q = sigmoid_value(st.log_odds);
            st.observations++;
            st.last_seen_ns = stamp_ns;
            if (st.existence_first_seen_ns == 0) {
                st.existence_first_seen_ns = stamp_ns;
            }
            st.existence_last_seen_ns = stamp_ns;
            return;
        }
        return;
    }

    // 仅当先验平面已积累足够多帧支撑、当前点簇仍可拟合平面时启用亚体素几何证据，
    // 抑制新表面冷启动和混合体素带来的早期平面噪声。
    const bool mature_geometry =
        st.observations >= 3 && st.plane_valid && points != nullptr && cluster != nullptr &&
        n_points >= config.min_subvoxel_support && cluster->valid &&
        cluster->eigen_asc(1) > kMinSpectralGap && cluster->thickness <= config.motion_max_plane_thickness_m &&
        st.weight >= config.min_motion_plane_weight &&
        st.weight >= config.min_motion_support_ratio * static_cast<double>(n_points);

    // 亚体素几何与视觉特征均严格基于 M_{t-1} 平面与历史参考块计算。
    double motion_score = 0.0;
    bool plane_evaluated = false;
    GeometryPrior prior;
    prior.plane_valid = st.plane_valid;
    prior.center_W = st.center_W;
    prior.normal_W = st.normal_W;
    prior.plane_variance = st.plane_variance;
    prior.support_radius_m = st.support_radius_m;
    prior.support_weight = st.weight;
    prior.drift_W = st.drift_W;
    prior.monotonic_normal_drift_m = st.monotonic_normal_drift_m;
    prior.last_normal_offset_m = st.last_normal_offset_m;
    prior.last_center_W = st.last_center_W;
    prior.prev_points = &st.last_points;
    if (mature_geometry) {
        const double dt_s = static_cast<double>(stamp_ns - st.last_geometry_ns) * 1e-9;
        const auto motion = evaluate_geometry_motion(config, prior, *points, *cluster, dt_s);
        plane_evaluated = motion.plane_evaluated;
        e.depth = motion.e_depth;
        e.plane = motion.e_plane;
        st.monotonic_normal_drift_m = motion.monotonic_normal_drift_m;
        st.last_normal_offset_m = motion.last_normal_offset_m;
        st.drift_W = motion.drift_W;
    }
    if (config.arm == SurfaceMotionArm::FullMultimodalSurfaceMotion && vis_ev != nullptr) {
        e.flow = vis_ev->e_flow;
        e.texture = vis_ev->e_texture;
    }
    motion_score = config.weight_depth * std::max(0.0, e.depth - 1.0) +
                   config.weight_plane * std::max(0.0, e.plane - 1.0);
    if (config.arm == SurfaceMotionArm::FullMultimodalSurfaceMotion) {
        motion_score += config.weight_flow * std::max(0.0, e.flow - 1.0) +
                        config.weight_texture * std::max(0.0, e.texture - 1.0);
    }
    // 只有切平面几何证据可评估的帧才允许把“低运动证据”解释为静止并重置确认计数；
    // 视觉分支只在出现强运动证据（motion_now）时正向确认，不用弱纹理/弱流证据清零几何确认。
    const bool motion_informative = plane_evaluated;
    const bool motion_now = motion_score >= 1.0;
    const bool quiet_now = motion_score <= config.static_motion_ceiling;
    // 停稳/重定位要求所有多模态分量均处于静面噪声区，避免支撑稀疏导致 e_plane 回落到阈值附近时误判停稳。
    const bool quiet_for_relocation =
        quiet_now && e.depth <= config.relocation_component_ceiling &&
        e.plane <= config.relocation_component_ceiling &&
        e.flow <= config.relocation_component_ceiling &&
        e.texture <= config.relocation_component_ceiling;
    st.e = e;

    if (observed || motion_now) {
        // 可靠视觉运动可在激光漏采时触发，但视觉静默不能充当几何停稳证据。
        st.last_seen_ns = stamp_ns;
        st.observations++;
        if (st.existence_first_seen_ns == 0) {
            st.existence_first_seen_ns = stamp_ns;
        }
        st.existence_last_seen_ns = stamp_ns;
        st.independent_free_passes = 0;
        st.has_pass_origin = false;
        const double reliability =
            n_points > 0
                ? clamp_value(std::sqrt(static_cast<double>(n_points) / 4.0), 0.25, 1.0)
                : 0.5;
        const auto apply_weak_penalty = [&]() {
            // 只保护已过门的静态面，负证据不能把低后验抬升到准入线。
            const double floor = std::min(st.log_odds, logit_value(config.q_matching_threshold) + 0.2);
            st.log_odds = std::max(floor, st.log_odds - 0.5 * std::min(motion_score, 2.0));
            st.q = sigmoid_value(st.log_odds);
        };
        if (st.state == SurfaceMotionState::NewlyAppearedForeground) {
            if (motion_now) {
                st.motion_confirmations++;
                st.stable_static_frames = 0;
                if (st.motion_confirmations >= config.moving_confirm_frames) {
                    set_state(SurfaceMotionState::MovingForeground);
                    st.log_odds = std::min(
                        std::max(config.log_odds_min,
                                 st.log_odds - config.motion_penalty_gain *
                                                   (1.0 + std::min(motion_score, 3.0))),
                        -2.0);
                    st.q = sigmoid_value(st.log_odds);
                    st.relocated_object = false;
                    st.existence_first_seen_ns = stamp_ns;
                    st.existence_last_seen_ns = stamp_ns;
                } else {
                    st.log_odds = clamp_value(
                        st.log_odds - 0.5 * std::min(motion_score, 2.0), config.log_odds_min,
                        config.log_odds_max);
                    st.q = sigmoid_value(st.log_odds);
                }
                return;
            }
            if (motion_informative) {
                st.motion_confirmations = 0;
            }
            if (!quiet_for_relocation) {
                // 运动证据处于观察灰区时不计稳定帧，也不给静态支撑；持续灰区会压低后验并保持隔离。
                st.stable_static_frames = 0;
                st.log_odds = clamp_value(st.log_odds - 0.5 * std::min(motion_score, 2.0),
                                          config.log_odds_min, config.log_odds_max);
                st.q = sigmoid_value(st.log_odds);
                return;
            }
            // 单排点无法支持平面，不能计入稳定窗。
            const bool cluster_geometrically_supported =
                cluster != nullptr && cluster->valid && cluster->eigen_asc(1) > kMinSpectralGap &&
                cluster->count >= config.min_plane_support &&
                cluster->thickness <= config.max_plane_thickness_m;
            // 冷启动时还不能确认运动，但质心明显位移已足以否定连续停稳。
            const double dt_s = static_cast<double>(stamp_ns - st.last_geometry_ns) * 1e-9;
            const bool stable_pair = cluster_geometrically_supported &&
                (st.restart_geometry || (st.plane_valid &&
                    (cluster->center - st.last_center_W).norm() <=
                        dt_s * config.plane_velocity_scale_mps * config.relocation_component_ceiling));
            if (stable_pair && (!mature_geometry || motion_informative)) {
                st.stable_static_frames++;
                st.log_odds = clamp_value(st.log_odds + config.static_support_gain * reliability,
                                          config.log_odds_min, config.log_odds_max);
                st.q = sigmoid_value(st.log_odds);
            } else {
                st.stable_static_frames = 0;
            }
            if (motion_informative && mature_geometry &&
                st.stable_static_frames >= config.static_confirm_frames &&
                st.log_odds >= logit_value(config.q_static_threshold)) {
                if (st.appeared_in_verified_free_space) {
                    set_state(SurfaceMotionState::RelocatedStoppedObject);
                    st.relocated_object = true;
                    st.existence_first_seen_ns = stamp_ns;
                    st.existence_last_seen_ns = stamp_ns;
                } else {
                    set_state(SurfaceMotionState::StaticBackground);
                    st.relocated_object = false;
                }
            }
            return;
        }
        if (st.state == SurfaceMotionState::MovingForeground) {
            if (motion_now) {
                st.motion_confirmations++;
                st.stable_static_frames = 0;
                st.log_odds = clamp_value(
                    st.log_odds - config.motion_penalty_gain * (1.0 + std::min(motion_score, 3.0)),
                    config.log_odds_min, config.log_odds_max);
                st.q = sigmoid_value(st.log_odds);
                return;
            }
            // 丢失对应关系、只有射线或零星点都不能证明运动物体已经停稳。
            const bool can_stabilize = motion_informative && quiet_for_relocation;
            if (!can_stabilize) {
                st.stable_static_frames = 0;
                if (motion_informative) {
                    st.motion_confirmations = 0;
                    st.log_odds = clamp_value(st.log_odds - 0.5 * std::min(motion_score, 2.0),
                                              config.log_odds_min, config.log_odds_max);
                    st.q = sigmoid_value(st.log_odds);
                }
                return;
            }
            st.motion_confirmations = 0;
            st.stable_static_frames++;
            st.log_odds = clamp_value(st.log_odds + config.relocation_support_gain,
                                      config.log_odds_min, config.log_odds_max);
            st.q = sigmoid_value(st.log_odds);
            if (st.stable_static_frames >= config.relocation_stable_frames &&
                st.log_odds >= logit_value(config.q_static_threshold)) {
                // 原在验证自由空间新现并停稳的物体记为重定位静止；此前静态表面误判运动后恢复则回归静态背景。
                const SurfaceMotionState settled =
                    st.appeared_in_verified_free_space
                        ? SurfaceMotionState::RelocatedStoppedObject
                        : SurfaceMotionState::StaticBackground;
                set_state(settled);
                st.restart_geometry = true;
                st.relocated_object = settled == SurfaceMotionState::RelocatedStoppedObject;
                st.existence_first_seen_ns = stamp_ns;
                st.existence_last_seen_ns = stamp_ns;
            }
            return;
        }
        // 静态背景或重定位静止物体。
        if (motion_now) {
            st.motion_confirmations++;
            st.stable_static_frames = 0;
            if (st.motion_confirmations >= config.moving_confirm_frames) {
                set_state(SurfaceMotionState::MovingForeground);
                st.relocated_object = false;
                st.log_odds = std::min(
                    std::max(config.log_odds_min,
                             st.log_odds - config.motion_penalty_gain *
                                               (1.0 + std::min(motion_score, 3.0))),
                    -2.0);
                st.q = sigmoid_value(st.log_odds);
                st.existence_first_seen_ns = stamp_ns;
                st.existence_last_seen_ns = stamp_ns;
                return;
            }
            apply_weak_penalty();
            return;
        }
        if (!motion_informative) {
            // 切平面/视觉证据不足时不做运动确认重置，但若深度残差安静仍允许静态支撑积累。
            if (quiet_now) {
                st.stable_static_frames++;
                st.log_odds = clamp_value(st.log_odds + config.static_support_gain * reliability,
                                          config.log_odds_min, config.log_odds_max);
                st.q = sigmoid_value(st.log_odds);
            }
            return;
        }
        st.motion_confirmations = 0;
        if (!quiet_now) {
            // 灰区运动证据不提供静态支撑，只施以弱惩罚；避免真实慢运动被误当作稳定静面。
            st.stable_static_frames = 0;
            apply_weak_penalty();
            return;
        }
        st.stable_static_frames++;
        st.log_odds = clamp_value(st.log_odds + config.static_support_gain * reliability,
                                  config.log_odds_min, config.log_odds_max);
        st.q = sigmoid_value(st.log_odds);
        return;
    }
    // 当前帧无观测、无遮挡、无有效穿空：保持状态与后验不变。
}

void recompute_surface_geometry(const SurfaceMotionConfig &config, SurfaceState &st,
                                const ClusterGeometry &current,
                                const Eigen::Vector3d &sensor_origin, int64_t stamp_ns) {
    if (!(st.weight > 1e-9)) {
        return;
    }
    const Eigen::Vector3d mean = st.sum / st.weight;
    const Eigen::Matrix3d covariance = st.outer / st.weight - mean * mean.transpose();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
    if (solver.info() != Eigen::Success) {
        return;
    }
    Eigen::Vector3d eigenvalues = solver.eigenvalues();
    for (int axis = 0; axis < 3; ++axis) {
        eigenvalues(axis) = std::max(0.0, eigenvalues(axis));
    }
    Eigen::Vector3d normal = solver.eigenvectors().col(0).normalized();
    const double thickness = std::sqrt(eigenvalues(0));
    const bool cumulative_valid =
        st.weight >= static_cast<double>(config.min_plane_support) &&
        thickness <= config.max_plane_thickness_m && eigenvalues(1) > kMinSpectralGap &&
        normal.allFinite();
    const bool current_valid =
        current.valid && current.eigen_asc(1) > kMinSpectralGap &&
        current.count >= config.min_plane_support &&
        current.thickness <= config.max_plane_thickness_m;
    const double local_radius = current.count > 0 ? current.max_radius + 0.02 : 0.0;
    if (cumulative_valid) {
        st.center_W = mean;
        st.normal_W = orient_normal_toward(normal, mean, sensor_origin);
        st.eigen_asc = eigenvalues;
        st.plane_variance = std::max(1e-5, eigenvalues(0));
        st.plane_valid = true;
        const double decayed_radius =
            std::max(config.geometry_decay * st.support_radius_m, local_radius);
        st.support_radius_m = clamp_value(decayed_radius, 0.05, 0.60);
    } else if (current_valid) {
        st.center_W = current.center;
        st.normal_W = orient_normal_toward(current.normal, current.center, sensor_origin);
        st.eigen_asc = current.eigen_asc;
        st.plane_variance = std::max(1e-5, current.eigen_asc(0));
        st.plane_valid = true;
        st.support_radius_m = clamp_value(local_radius, 0.05, 0.60);
    } else {
        st.plane_valid = false;
        st.center_W = mean;
        st.normal_W = orient_normal_toward(st.normal_W, mean, sensor_origin);
        st.eigen_asc = eigenvalues;
        st.plane_variance = std::max(1e-5, eigenvalues(0));
        st.support_radius_m = clamp_value(
            std::max(config.geometry_decay * st.support_radius_m, local_radius), 0.05, 0.60);
    }
    st.last_geometry_ns = stamp_ns;
}

void evaluate_visual_evidence(
    const SurfaceMotionConfig &config, const std::unordered_map<uint64_t, SurfaceState> &states,
    const std::vector<uint64_t> &prior_ids, const std::unordered_set<uint64_t> &prior_set,
    const CameraView &camera, SurfaceMotionFrameResult &result,
    std::unordered_map<uint64_t, SurfaceVisualEvidence> &visual_evidence,
    std::vector<VisualProbeEval> &probes) {
    if (!camera.valid) {
        return;
    }
    const size_t decision_cap = config.arm == SurfaceMotionArm::FullMultimodalSurfaceMotion
                                    ? config.max_motion_patches_per_frame : 0;
    const size_t probe_cap = config.evaluate_heldout ? config.max_visual_probes_per_frame : 0;
    if (decision_cap == 0 && probe_cap == 0) {
        return;
    }
    struct Candidate {
        uint64_t surface_id = 0;
        int64_t stamp_ns = 0;
        uint64_t visual_point_id = 0;
        const SampledPatch *ref = nullptr;
    };
    std::vector<Candidate> candidates;
    for (uint64_t surface_id : prior_ids) {
        const auto state_it = states.find(surface_id);
        if (state_it == states.end()) {
            continue;
        }
        const SurfaceState &st = state_it->second;
        if (!st.plane_valid || st.patches.empty() ||
            st.state == SurfaceMotionState::DisappearedStructure) {
            continue;
        }
        std::vector<const SampledPatch *> sorted;
        sorted.reserve(st.patches.size());
        for (const auto &patch : st.patches) {
            // 先筛除视场外的历史中心，避免不可见候选挤占预算并被当成预测失败。
            const Eigen::Vector3d pc = camera.T_C_W * patch.point_W;
            if (!(pc.z() > 0.1)) {
                continue;
            }
            const double u = camera.fx * pc.x() / pc.z() + camera.cx;
            const double v = camera.fy * pc.y() / pc.z() + camera.cy;
            if (u >= 0 && v >= 0 && u <= camera.gray->width - 1 && v <= camera.gray->height - 1) {
                sorted.push_back(&patch);
            }
        }
        std::sort(sorted.begin(), sorted.end(),
                  [](const SampledPatch *left, const SampledPatch *right) {
                      if (left->stamp_ns != right->stamp_ns) {
                          return left->stamp_ns > right->stamp_ns;
                      }
                      return left->visual_point_id < right->visual_point_id;
                  });
        const size_t take = std::min<size_t>(2, sorted.size());
        for (size_t index = 0; index < take; ++index) {
            Candidate candidate;
            candidate.surface_id = surface_id;
            candidate.stamp_ns = sorted[index]->stamp_ns;
            candidate.visual_point_id = sorted[index]->visual_point_id;
            candidate.ref = sorted[index];
            candidates.push_back(std::move(candidate));
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate &left, const Candidate &right) {
                  if (left.stamp_ns != right.stamp_ns) {
                      return left.stamp_ns > right.stamp_ns;
                  }
                  if (left.surface_id != right.surface_id) {
                      return left.surface_id < right.surface_id;
                  }
                  return left.visual_point_id < right.visual_point_id;
              });
    const size_t count = std::min(candidates.size(), std::max(decision_cap, probe_cap));
    for (size_t index = 0; index < count; ++index) {
        const auto &candidate = candidates[index];
        const bool run_lk = index < decision_cap;
        if (prior_set.count(candidate.surface_id) == 0) {
            continue;
        }
        const SurfaceState &st = states.at(candidate.surface_id);
        const PatchMotionResult mr = evaluate_patch_motion(
            config, *candidate.ref, st.center_W, st.normal_W, camera, run_lk);
        if (!mr.predicted) {
            continue;
        }
        if (run_lk) {
            SurfaceVisualEvidence &ve = visual_evidence[candidate.surface_id];
            if (mr.occluded) {
                ++ve.occluded_count;
            }
            if (!mr.occluded && mr.predicted_sampled) {
                ++result.flow_patches_evaluated;
                ve.e_texture = std::max(ve.e_texture, mr.e_texture);
                if (mr.flow_reliable) {
                    ve.e_flow = std::max(ve.e_flow, mr.e_flow);
                    ++result.flow_patches_reliable;
                    result.flow_abs_sum_px += mr.flow_raw_px;
                }
            }
        }
        if (index >= probe_cap) {
            continue;
        }
        VisualProbeEval probe;
        probe.surface_id = candidate.surface_id;
        probe.sampled = mr.predicted_sampled;
        probe.occluded = mr.occluded;
        probe.pixel_sq_sum = mr.predicted_pixel_sq_sum;
        probe.pixel_count = mr.predicted_pixel_count;
        if (mr.predicted_sampled && mr.predicted_pixel_count > 0) {
            probe.rmse = mr.predicted_rmse;
            probe.zncc = mr.predicted_zncc;
            const double sigma2 =
                std::max(1e-6, config.visual_sigma_floor * config.visual_sigma_floor) +
                std::max(0.0, candidate.ref->intensity_sigma * candidate.ref->intensity_sigma);
            probe.nis = (probe.rmse * probe.rmse) / sigma2;
        }
        probes.push_back(probe);
    }
}

std::optional<double> range_to_supported_plane(
    const SurfaceMotionConfig &config, const SurfaceState &st, const Eigen::Vector3d &origin,
    const Eigen::Vector3d &direction, double seg_enter, double seg_exit) {
    if (!st.plane_valid || st.state == SurfaceMotionState::DisappearedStructure) {
        return std::nullopt;
    }
    const double cosine = direction.dot(st.normal_W);
    if (std::abs(cosine) < config.min_pass_cos) {
        return std::nullopt;
    }
    const double range = st.normal_W.dot(st.center_W - origin) / cosine;
    if (range < config.min_clear_range_m || range > config.max_visibility_range_m ||
        range < seg_enter - kRayVoxelBoundaryTolerance ||
        range > seg_exit + kRayVoxelBoundaryTolerance) {
        return std::nullopt;
    }
    const double radius = std::max(st.support_radius_m, 0.15) + config.ray_support_margin_m;
    if ((origin + range * direction - st.center_W).squaredNorm() > radius * radius) {
        return std::nullopt;
    }
    return range;
}

void collect_ray_evidence(
    const SurfaceMotionConfig &config, const std::vector<TransformedRay> &rays,
    const std::unordered_map<uint64_t, SurfaceState> &states,
    const std::unordered_map<VoxelKey, std::vector<uint64_t>, VoxelKeyHash> &voxel_index,
    std::unordered_map<uint64_t, RayEvidence> &evidence, std::vector<VoxelKey> &frame_free_voxels) {
    const double voxel_size_m = config.voxel_size_m;
    for (const auto &ray : rays) {
        if (!ray.in_fov || !ray.origin_W.allFinite() || !ray.hit_W.allFinite()) {
            continue;
        }
        const Eigen::Vector3d delta = ray.hit_W - ray.origin_W;
        const double measured_range = delta.norm();
        if (!std::isfinite(measured_range) || !(measured_range > config.min_clear_range_m) ||
            !(measured_range > 1e-9)) {
            continue;
        }
        const Eigen::Vector3d direction = delta / measured_range;
        traverse_ray_voxels_dda(
            ray.origin_W, direction, config.min_clear_range_m, config.max_visibility_range_m,
            voxel_size_m, [&](const VoxelKey &key, double seg_enter, double seg_exit) {
                // 仅把实测终点之前的自由空间记入已验证自由体素，供新现前景判定。
                if (seg_exit <= measured_range - config.occlusion_margin_m) {
                    frame_free_voxels.push_back(key);
                }
                const auto found = voxel_index.find(key);
                if (found == voxel_index.end()) {
                    return true;
                }
                for (uint64_t surface_id : found->second) {
                    const auto state_it = states.find(surface_id);
                    if (state_it == states.end()) {
                        continue;
                    }
                    const SurfaceState &st = state_it->second;
                    const auto hit = range_to_supported_plane(
                        config, st, ray.origin_W, direction, seg_enter, seg_exit);
                    if (!hit) {
                        continue;
                    }
                    const double t_plane = *hit;
                    RayEvidence &entry = evidence[surface_id];
                    if (measured_range > t_plane + config.occlusion_margin_m) {
                        ++entry.pass;
                        if (!entry.has_pass) {
                            entry.has_pass = true;
                            entry.pass_origin = ray.origin_W;
                        }
                    } else if (!ray.is_hit) {
                        // 未命中射线的量程终点不是近景，也不能证明旧面仍在。
                        continue;
                    } else if (measured_range < t_plane - config.occlusion_margin_m) {
                        ++entry.occluded;
                    } else {
                        ++entry.consistent;
                    }
                }
                return true;
            });
    }
}

} // 命名空间 embodied_navigation::unified_map::motion_detail
