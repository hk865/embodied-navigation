#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"
#include "embodied_navigation/unified_map_core/selection_and_zupt.hpp"

#include <cassert>
#include <cmath>
#include <iostream>

using namespace embodied_navigation::unified_map;

namespace {

// 渲染垂直于视角且带清晰二维正弦纹理的合成平面（真值平面满足 n_true^T (X - anchor) = 0）。
VisualPatchEvidence make_planar_view(const Eigen::Isometry3d &T_C_W,
                                     const Eigen::Vector3d &anchor_W,
                                     const Eigen::Vector3d &n_true,
                                     uint64_t kf_id,
                                     bool extract_samples,
                                     double intensity_sigma = 1.5,
                                     double pose_cov_scale = 1e-5) {
    VisualPatchEvidence ev;
    ev.keyframe_id = kf_id;
    ev.stamp_ns = static_cast<int64_t>(kf_id) * 200'000'000;
    ev.T_C_W = T_C_W;
    ev.pose_cov = Eigen::Matrix<double, 6, 6>::Identity() * pose_cov_scale;
    ev.fx = 320.0;
    ev.fy = 320.0;
    ev.cx = 160.0;
    ev.cy = 120.0;
    ev.intensity_sigma = intensity_sigma;
    ev.image.width = 320;
    ev.image.height = 240;
    ev.image.intensities.resize(320 * 240, 0.0f);

    const Eigen::Matrix3d R_cw = T_C_W.linear();
    const Eigen::Vector3d C_W = -R_cw.transpose() * T_C_W.translation();

    auto tex_fn = [](const Eigen::Vector3d &Xw) -> float {
        return static_cast<float>(128.0 + 45.0 * std::sin(5.0 * Xw.x() + 2.0 * Xw.y()) *
                                              std::cos(4.5 * Xw.y() - 1.5 * Xw.x()));
    };

    for (int py = 0; py < ev.image.height; ++py) {
        for (int px = 0; px < ev.image.width; ++px) {
            const Eigen::Vector3d v_c((px - ev.cx) / ev.fx, (py - ev.cy) / ev.fy, 1.0);
            const Eigen::Vector3d r_W = R_cw.transpose() * v_c;
            const double denom = n_true.dot(r_W);
            if (std::abs(denom) < 1e-5) {
                continue;
            }
            const double lam = n_true.dot(anchor_W - C_W) / denom;
            if (lam <= 0.1) {
                continue;
            }
            const Eigen::Vector3d Xw = C_W + lam * r_W;
            ev.image.intensities[static_cast<size_t>(py) * ev.image.width + px] = tex_fn(Xw);
        }
    }

    if (extract_samples) {
        for (int py = 96; py <= 144; py += 4) {
            for (int px = 136; px <= 184; px += 4) {
                ev.sample_uv.emplace_back(static_cast<double>(px), static_cast<double>(py));
                ev.sample_intensities.push_back(
                    static_cast<double>(ev.image.intensities[static_cast<size_t>(py) * ev.image.width + px]));
            }
        }
    }
    return ev;
}

// 用固定扰动点填充关键帧局部点簇（故意给 LiDAR 初始拟合留 6° 倾角偏移，检验视觉精化效果）。
std::vector<Eigen::Vector3d> make_plane_points(const Eigen::Vector3d &anchor,
                                               const Eigen::Vector3d &n_init) {
    Eigen::Vector3d t1 = n_init.cross(Eigen::Vector3d::UnitX());
    if (t1.norm() < 1e-3) {
        t1 = n_init.cross(Eigen::Vector3d::UnitY());
    }
    t1.normalize();
    const Eigen::Vector3d t2 = n_init.cross(t1).normalized();
    std::vector<Eigen::Vector3d> pts;
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            for (int k = -1; k <= 1; k += 2) {
                pts.push_back(anchor + 0.12 * i * t1 + 0.12 * j * t2 + 0.008 * k * n_init);
            }
        }
    }
    return pts;
}

void test_case1_zupt_vs_constant_velocity() {
    StationaryHypothesisDetector det;
    StationaryObservation obs;
    obs.gyro_debiased_rads = Eigen::Vector3d(0.002, -0.001, 0.001);
    obs.specific_force_debiased_mps2 = Eigen::Vector3d(0.01, -0.02, 9.81); // 静止时比力接近 g 而非 0
    obs.has_cmd_vel = true;
    obs.cmd_vel_mps = Eigen::Vector3d::Zero();
    obs.lv_observable = true;
    obs.lv_rel_shift_m = 0.002;
    obs.visual_parallax_px = 0.05;

    for (int i = 0; i < 2; ++i) {
        auto d = det.update(obs);
        assert(!d.is_stationary); // 进入滞回未满 3 帧
    }
    auto d3 = det.update(obs);
    assert(d3.is_stationary);

    // 关键风险 1a：与静止一模一样的 IMU 读数，以 0.5 m/s 匀速直线巡航（仅 L/V 检出位移）必须立刻退出。
    auto const_vel = obs;
    const_vel.lv_rel_shift_m = 0.05;
    const_vel.visual_parallax_px = 3.2;
    auto d_cv = det.update(const_vel);
    assert(!d_cv.is_stationary);

    // 关键风险 1b：空白长廊匀速直行时 L/V 纵向不可观，严禁因 IMU 零角速度+恒重比力误锁零速！
    StationaryHypothesisDetector det2;
    auto unobs = obs;
    unobs.lv_observable = false;
    unobs.lv_rel_shift_m = 0.0;
    unobs.visual_parallax_px = 0.0;
    for (int i = 0; i < 5; ++i) {
        auto d = det2.update(unobs);
        assert(!d.is_stationary);
        assert(d.velocity_uncertain);
    }
    std::cout << "[PASS] Case 1: Stationary vs Constant-Velocity ZUPT" << std::endl;
}

void test_case2_visual_jacobian_and_multiview_normal_refinement() {
    // 子测试 2A：完整 6-DoF 视觉雅可比选点 + 无纹理/单向条纹墙拒绝虚假置信
    LidarDiagnosisResult deg;
    deg.status = ObservabilityStatus::TrueGeometricDegeneracy;
    deg.weak_basis_U_w = Eigen::MatrixXd::Zero(6, 1);
    deg.weak_basis_U_w(3, 0) = 1.0; // X 向平移弱方向

    Eigen::Isometry3d T_W_B = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d T_C_B = Eigen::Isometry3d::Identity(); // 相机 Z 朝前看墙（X_C = X_B）

    VisualPatchCandidate helpful;
    helpful.patch_id = 1;
    helpful.surface_id = 10;
    helpful.point_world = Eigen::Vector3d(0.0, 0.0, 3.0);
    helpful.pixel_uv = Eigen::Vector2d(320.0, 240.0);
    helpful.image_grad = Eigen::Vector2d(35.0, 2.0); // 沿 u_c 方向强梯度 -> 对 X 平移极敏感

    VisualPatchCandidate orthogonal_stripe = helpful;
    orthogonal_stripe.patch_id = 2;
    orthogonal_stripe.pixel_uv = Eigen::Vector2d(100.0, 100.0);
    orthogonal_stripe.image_grad = Eigen::Vector2d(0.0, 40.0); // 垂直条纹 -> 对 X 平移零约束（孔径问题）

    VisualPatchCandidate blank_wall = helpful;
    blank_wall.patch_id = 3;
    blank_wall.pixel_uv = Eigen::Vector2d(450.0, 240.0);
    blank_wall.image_grad = Eigen::Vector2d(0.1, 0.1); // 纯白无纹理墙

    auto picked = score_and_select_visual_patches({helpful, orthogonal_stripe, blank_wall}, T_W_B,
                                                  T_C_B, deg);
    assert(picked.size() == 1);
    assert(picked[0].candidate_index == 0);
    assert(picked[0].weak_subspace_score > 1.0);

    // 子测试 2B：纯旋转 t_cr=0 不产生平面法向约束；有平移视差时多视角 V+I 精化共享法向且不修改 LiDAR 原始点簇
    UnifiedReversibleMap umap;
    const Eigen::Vector3d anchor(0.0, 0.0, 4.0);
    const Eigen::Vector3d n_true(0.12, -0.08, -0.9895);
    Eigen::Vector3d n_true_unit = n_true.normalized();
    // 给 LiDAR 初始拟合留 6° 倾角误差
    const Eigen::AngleAxisd tilt(0.105, Eigen::Vector3d(1.0, 0.5, 0.0).normalized());
    const Eigen::Vector3d n_init = (tilt * n_true_unit).normalized();

    KeyframeObservationBatch kf1;
    kf1.keyframe_id = 1;
    kf1.stamp_ns = 1'000'000'000;
    kf1.T_W_I = Eigen::Isometry3d::Identity();
    kf1.lidar_clusters.push_back({101, make_plane_points(anchor, n_init), 0.8});

    // 构造纯旋转两帧（光心均在原点 -> t_cr == 0）
    Eigen::Isometry3d T_cw_rot0 = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d T_cw_rot1 = Eigen::Isometry3d::Identity();
    T_cw_rot1.linear() = Eigen::AngleAxisd(0.08, Eigen::Vector3d::UnitY()).toRotationMatrix();

    kf1.visual_patches.emplace_back(101, make_planar_view(T_cw_rot0, anchor, n_true_unit, 1, true));
    kf1.visual_patches.emplace_back(101, make_planar_view(T_cw_rot1, anchor, n_true_unit, 2, false));
    umap.ingest_keyframe(kf1);

    auto pure_rot_res = umap.refine_surface_normal_multiview(101);
    assert(!pure_rot_res.updated);
    assert(pure_rot_res.reason == "insufficient_parallax");

    // 加入存在明显平移视差的视角（C_c = (0.8, 0.25, 0.0)），验证精化收敛且不篡改 Cluster10d
    auto raw_before = umap.get_raw_cluster(101, 1);
    auto surf_before = umap.get_surface(101);
    assert(raw_before.has_value() && surf_before.has_value());

    Eigen::Isometry3d T_cw_trans = Eigen::Isometry3d::Identity();
    const Eigen::Vector3d C_trans(0.8, 0.25, 0.0);
    T_cw_trans.translation() = -T_cw_trans.linear() * C_trans;

    KeyframeObservationBatch kf2;
    kf2.keyframe_id = 2;
    kf2.stamp_ns = 1'400'000'000;
    kf2.visual_patches.emplace_back(101, make_planar_view(T_cw_trans, anchor, n_true_unit, 2, false));
    umap.ingest_keyframe(kf2);

    auto ref_res = umap.refine_surface_normal_multiview(101);
    assert(ref_res.updated);
    assert(ref_res.residual_after < ref_res.residual_before * 0.2);

    const double err_before = std::acos(std::min(1.0, std::abs(surf_before->normal_W.dot(n_true_unit))));
    const double err_after = std::acos(std::min(1.0, std::abs(ref_res.refined_normal_W.dot(n_true_unit))));
    assert(err_after < err_before * 0.35);

    auto surf_after = umap.get_surface(101);
    auto raw_after = umap.get_raw_cluster(101, 1);
    assert(surf_after->version == surf_before->version + 1);
    assert(raw_after->first_moment.isApprox(raw_before->first_moment, 1e-12));
    assert(raw_after->second_moment.isApprox(raw_before->second_moment, 1e-12));
    std::cout << "[PASS] Case 2: 6D Visual Jacobian Selection & Multi-View Normal Refinement" << std::endl;
}

void test_case3_candidate_vs_selected_degeneracy_and_cov_isolation() {
    // 构造在 6 个方向均满秩的候选集：3 个互相正交的平面方向各配离轴点形成力臂。
    std::vector<LidarCandidate> room_cands;
    auto add_obs = [&](const Eigen::Vector3d &p, const Eigen::Vector3d &n) {
        LidarCandidate c;
        c.surface_id = 1;
        c.jacobian.block<1, 3>(0, 0) = p.cross(n).transpose();
        c.jacobian.block<1, 3>(0, 3) = n.transpose();
        c.residual_m = 0.005;
        c.point_var_m2 = 0.0004;
        room_cands.push_back(c);
    };
    for (int a = -1; a <= 1; a += 2) {
        for (int b = -1; b <= 1; b += 2) {
            add_obs(Eigen::Vector3d(a * 1.5, b * 1.5, 0.0), Eigen::Vector3d::UnitZ());
            add_obs(Eigen::Vector3d(2.0, a * 1.5, b * 1.5 + 1.0), Eigen::Vector3d::UnitX());
            add_obs(Eigen::Vector3d(a * 1.5, -2.0, b * 1.5 + 1.0), Eigen::Vector3d::UnitY());
        }
    }

    const Eigen::Matrix<double, 6, 6> P_minus = Eigen::Matrix<double, 6, 6>::Identity() * 0.05;
    const Eigen::Matrix<double, 6, 6> P_copy = P_minus;

    // 风险 3a：人为把选点预算压到仅 3 个，Candidate 满秩但 Selected 覆盖不足 -> SelectionCoverageDeficit
    LidarSelectionConfig tiny_budget;
    tiny_budget.max_selected = 3;
    tiny_budget.info_threshold = 50.0;
    auto tiny_res = select_lidar_and_diagnose(room_cands, P_minus, tiny_budget);
    assert(tiny_res.status == ObservabilityStatus::SelectionCoverageDeficit);
    assert(P_minus.isApprox(P_copy, 1e-12)); // 工作协方差绝不回写污染 P_minus

    // 风险 3b：去掉法向 X 的横墙，真无纵向约束 -> TrueGeometricDegeneracy
    std::vector<LidarCandidate> corridor_cands;
    for (const auto &c : room_cands) {
        if (std::abs(c.jacobian(0, 3)) < 0.5) {
            corridor_cands.push_back(c);
        }
    }
    LidarSelectionConfig normal_budget;
    normal_budget.max_selected = 32;
    normal_budget.info_threshold = 50.0;
    auto corr_res = select_lidar_and_diagnose(corridor_cands, P_minus, normal_budget);
    assert(corr_res.status == ObservabilityStatus::TrueGeometricDegeneracy);
    std::cout << "[PASS] Case 3: Candidate vs Selected Degeneracy & P_minus Isolation" << std::endl;
}

void test_case4_to_6_cold_start_atomic_commit_and_4d_occlusion() {
    UnifiedMapConfig cfg;
    cfg.active_min_hits = 2;
    cfg.verify_min_hits = 3;
    cfg.verify_span_ns = 1'000'000'000; // 1.0s
    cfg.log_odds_hit = 4.0;
    cfg.log_odds_free = 4.0;
    cfg.log_odds_max = 5.0; // 测试饱和截断 log-odds (clip(4+4)=5) 不可靠减法逆向撤销
    UnifiedReversibleMap umap(cfg);

    const Eigen::Vector3d wall_center(5.0, 0.0, 1.0);
    const auto wall_pts = make_plane_points(wall_center, Eigen::Vector3d(-1.0, 0.0, 0.0));

    // 第 1 帧：进入空房间，状态应先为 Candidate（不立即拉偏跟踪）
    KeyframeObservationBatch b1;
    b1.keyframe_id = 1;
    b1.stamp_ns = 1'000'000'000;
    b1.lidar_clusters.push_back({1, wall_pts, 0.9});
    umap.ingest_keyframe(b1);
    assert(umap.query_tracking_surfaces(umap.current_metadata()).empty());

    // 第 2 帧（未到 verify_span_ns）：升级为 Active，冷启动跟踪查询立刻可用且带保守膨胀方差
    KeyframeObservationBatch b2 = b1;
    b2.keyframe_id = 2;
    b2.stamp_ns = 1'200'000'000;
    umap.ingest_keyframe(b2);
    auto active_list = umap.query_tracking_surfaces(umap.current_metadata());
    assert(active_list.size() == 1);
    assert(active_list[0].state == LifecycleState::Active);
    assert(active_list[0].tracking_variance_scale == cfg.active_cov_inflation);

    // 第 3 帧（跨越 1.0s）：晋升为 Verified，方差缩放恢复 1.0，此时 occupancy_log_odds 饱和在 5.0
    KeyframeObservationBatch b3 = b1;
    b3.keyframe_id = 3;
    b3.stamp_ns = 2'200'000'000;
    umap.ingest_keyframe(b3);
    auto snap1 = umap.current_metadata();
    auto verified_list = umap.query_tracking_surfaces(snap1);
    assert(verified_list.size() == 1);
    assert(verified_list[0].state == LifecycleState::Verified);
    assert(verified_list[0].tracking_variance_scale == 1.0);
    assert(std::abs(verified_list[0].occupancy_log_odds - 5.0) < 1e-9);

    // 风险 6a：前方 2.0m 处走过行人遮挡 5.0m 的 Verified 墙面 -> 绝不能误清或降级墙面！
    KeyframeObservationBatch occ;
    occ.keyframe_id = 4;
    occ.stamp_ns = 2'600'000'000;
    occ.rays.push_back(RawRayEvidence{4, 1, occ.stamp_ns, Eigen::Vector3d::Zero(),
                                      Eigen::Vector3d(2.0, 0.0, 1.0), false, true, true, true, 1});
    umap.ingest_keyframe(occ);
    assert(umap.get_surface(1)->state == LifecycleState::Verified);

    // 风险 5：在后台依据 snap1 优化期间，前端又并发新入一帧关键帧 5（建表面 2）
    KeyframeObservationBatch b5;
    b5.keyframe_id = 5;
    b5.stamp_ns = 3'000'000'000;
    b5.lidar_clusters.push_back({2, make_plane_points(Eigen::Vector3d(0.0, 3.0, 1.0), Eigen::Vector3d(0.0, -1.0, 0.0)), 0.8});
    umap.ingest_keyframe(b5);

    BackendDeltaProposal delta;
    delta.base_snapshot_id = snap1.snapshot_id;
    delta.reset_generation = snap1.reset_generation;
    delta.base_observation_watermark = snap1.observation_watermark;
    delta.correction_reference_keyframe_id = 3;
    Eigen::Isometry3d shifted_kf = Eigen::Isometry3d::Identity();
    shifted_kf.translation() = Eigen::Vector3d(0.7, 0.0, 0.0); // 跨体素 0.5m 边界平移以验证重分桶
    delta.updated_keyframe_poses[1] = shifted_kf;
    delta.updated_keyframe_poses[2] = shifted_kf;
    delta.updated_keyframe_poses[3] = shifted_kf;
    auto c_res = umap.commit_backend_delta(delta);
    assert(c_res.committed);
    assert(c_res.rebucketed_surfaces >= 1);
    assert(umap.get_surface(2).has_value()); // 并发写入的新表面 2 绝不能被旧 delta 抹掉

    // 风险 6b：真实物品搬走后两条无遮挡穿空射线（击中后方 7.5m 处）依次推进 Verified -> Disputed -> Archived
    // 并封闭 4D PresenceEpisode，随后再次出现开启第二段 PresenceEpisode
    KeyframeObservationBatch clear1;
    clear1.keyframe_id = 6;
    clear1.stamp_ns = 3'400'000'000;
    clear1.rays.push_back(RawRayEvidence{6, 1, clear1.stamp_ns, Eigen::Vector3d::Zero(),
                                         Eigen::Vector3d(7.5, 0.0, 1.0), false, true, true, true, 1});
    umap.ingest_keyframe(clear1);
    assert(umap.get_surface(1)->state == LifecycleState::Disputed);

    KeyframeObservationBatch clear2 = clear1;
    clear2.keyframe_id = 7;
    clear2.stamp_ns = 3'800'000'000;
    clear2.rays[0].keyframe_id = 7;
    clear2.rays[0].stamp_ns = clear2.stamp_ns;
    umap.ingest_keyframe(clear2);
    assert(umap.get_surface(1)->state == LifecycleState::Archived);
    auto eps1 = umap.get_presence_episodes(1);
    assert(eps1.size() == 1);
    assert(!eps1[0].is_open);
    assert(eps1[0].t_last_confirmed_present_ns == 2'200'000'000);
    assert(eps1[0].t_first_confirmed_cleared_ns.value() == 3'800'000'000);

    // 物体再次出现，开启第 2 段存在区间
    KeyframeObservationBatch reappear = b1;
    reappear.keyframe_id = 8;
    reappear.stamp_ns = 5'000'000'000;
    umap.ingest_keyframe(reappear);
    auto eps2 = umap.get_presence_episodes(1);
    assert(eps2.size() == 2);
    assert(eps2[1].is_open && eps2[1].t_first_seen_ns == 5'000'000'000);

    // Reset 防护：递增 reset_generation 后，旧会话 delta 必须被拒绝
    auto pre_reset_snap = umap.current_metadata();
    umap.trigger_reset();
    BackendDeltaProposal stale_delta;
    stale_delta.base_snapshot_id = 1;
    stale_delta.reset_generation = pre_reset_snap.reset_generation;
    auto stale_res = umap.commit_backend_delta(stale_delta);
    assert(!stale_res.committed);
    assert(stale_res.rejection_reason == "stale_reset_generation");
    std::cout << "[PASS] Cases 4-6: Cold-Start, Atomic Snapshot, Occlusion & 4D Episodes" << std::endl;
}

// 风险 8：10 Hz 动静分流（走廊行人穿透空域分离 + 遮挡后墙保护 + 新房间冷启动零误杀 + 摘要统计）
void test_case8_realtime_dynamic_filter_and_lifecycle_summary() {
    RealtimeDynamicFilterConfig fcfg;
    fcfg.voxel_size_m = 0.25;
    fcfg.warmup_scans = 5;
    fcfg.min_free_passes = 3;
    fcfg.verify_static_hits = 4;
    fcfg.min_cluster_points = 3;
    RealtimeDynamicFilter filter(fcfg);

    const Eigen::Vector3d origin_W(0.0, 0.0, 0.5);
    std::vector<Eigen::Vector3d> static_walls;
    for (double y = -2.0; y <= 2.0; y += 0.25) {
        for (double z = 0.0; z <= 3.25; z += 0.25) {
            static_walls.emplace_back(10.0, y, z); // x=10m 正前方 3.25m 高静态墙体
        }
    }

    // 前 6 帧只有静态后墙：射线连续穿过 x=3m 空域，建立自由空域证据与 Verified 后墙。
    for (int f = 0; f < 6; ++f) {
        std::vector<uint8_t> zeros(static_walls.size(), 0);
        const auto res = filter.classify_and_update(origin_W, static_walls, zeros, zeros);
        assert(res.free_space_dynamic_count == 0);
        assert(res.static_kept_count == static_walls.size());
    }

    // 第 7 帧行人在 x=3.1m, y∈[-0.15,0.15], z∈[0.4,1.2] 穿过已穿空走廊（含 15 个在射线锥内的密集点）并遮挡局部后墙。
    std::vector<Eigen::Vector3d> pts_with_ped = static_walls;
    const size_t wall_n = static_walls.size();
    for (double dy = -0.15; dy <= 0.151; dy += 0.15) {
        for (double dz = 0.4; dz <= 1.21; dz += 0.2) {
            pts_with_ped.emplace_back(3.1, dy, dz);
        }
    }
    std::vector<uint8_t> zeros(pts_with_ped.size(), 0);
    const auto split = filter.classify_and_update(origin_W, pts_with_ped, zeros, zeros);
    assert(split.free_space_dynamic_count >= 8);
    // 静态墙体点绝不能因为前有行人而被误判动态或清除。
    for (size_t i = 0; i < wall_n; ++i) {
        assert(split.is_dynamic[i] == 0);
    }

    // 新区域冷启动：首次转向未见侧廊（x=-8m 墙体），即使连续出现也不得被误删。
    std::vector<Eigen::Vector3d> unseen_wall;
    for (double y = -1.0; y <= 1.0; y += 0.25) {
        for (double z = 0.25; z <= 1.25; z += 0.25) {
            unseen_wall.emplace_back(-8.0, y, z);
        }
    }
    std::vector<uint8_t> z_unseen(unseen_wall.size(), 0);
    const auto unseen_split = filter.classify_and_update(origin_W, unseen_wall, z_unseen, z_unseen);
    assert(unseen_split.free_space_dynamic_count == 0);
    assert(unseen_split.static_kept_count == unseen_wall.size());

    // 校验无碰撞网格表面 ID：正负对称网格坐标 (1,1,0) 与 (-1,-1,0) 不得碰撞。
    assert(UnifiedReversibleMap::pack_grid_surface_id(Eigen::Vector3d(0.6, 0.6, 0.1), 0.5) !=
           UnifiedReversibleMap::pack_grid_surface_id(Eigen::Vector3d(-0.4, -0.4, 0.1), 0.5));

    // 纯空域（static_hits == 0）连续穿空不得误归档或产出负射线。
    assert(split.newly_evicted_rays.empty());

    // 校验 UnifiedReversibleMap 超 8 帧旋转位姿折叠统计等价性与负观测完整生命周期（Verified->Disputed->Archived->Reactivated）。
    UnifiedMapConfig ucfg;
    ucfg.store_raw_points = false;
    ucfg.max_surfaces = 6000;
    ucfg.retain_radius_m = 30.0;
    UnifiedReversibleMap umap(ucfg);
    const Eigen::Vector3d box_W(3.0, 0.0, 0.8);
    const uint64_t box_sid = UnifiedReversibleMap::pack_grid_surface_id(box_W, 0.5);
    const auto box_pts = make_plane_points(box_W, Eigen::Vector3d(-1.0, 0.0, 0.0));
    Cluster10d expected_world_agg;
    for (uint64_t kf = 1; kf <= 10; ++kf) {
        KeyframeObservationBatch b;
        b.keyframe_id = kf;
        b.stamp_ns = static_cast<int64_t>(kf) * 400'000'000;
        b.T_W_I.linear() =
            Eigen::AngleAxisd(0.15 * static_cast<double>(kf), Eigen::Vector3d::UnitZ()).toRotationMatrix();
        b.T_W_I.translation() = Eigen::Vector3d(0.05 * static_cast<double>(kf), 0.02 * kf, 0.5);
        std::vector<Eigen::Vector3d> pts_I;
        pts_I.reserve(box_pts.size());
        const Eigen::Isometry3d T_I_W = b.T_W_I.inverse();
        for (size_t pi = 0; pi < box_pts.size(); ++pi) {
            const Eigen::Vector3d p_shifted = box_pts[pi] + Eigen::Vector3d(0.0, 0.002 * kf, 0.0);
            expected_world_agg.add_point(p_shifted, 1.0);
            pts_I.push_back(T_I_W * p_shifted);
        }
        b.lidar_clusters.push_back({box_sid, std::move(pts_I), 0.8});
        umap.ingest_keyframe(b);
    }
    const auto sum = umap.lifecycle_summary();
    assert(sum.keyframes == 10);
    assert(sum.verified == 1);
    const auto s_box = umap.get_surface(box_sid);
    assert(s_box.has_value());
    const Eigen::Vector3d expected_mu = expected_world_agg.first_moment / expected_world_agg.weight_sum;
    assert((s_box->center_W - expected_mu).norm() < 1e-6);

    // 模拟物体移走：连续穿空 box_W，验证 RealtimeDynamicFilter -> ClearedRayEvidence -> Disputed -> Archived -> Reactivated。
    RealtimeDynamicFilter box_clear_f;
    std::vector<Eigen::Vector3d> obs_wall_only;
    for (double y = -0.3; y <= 0.31; y += 0.1) {
        for (double z = 0.5; z <= 1.1; z += 0.15) {
            obs_wall_only.emplace_back(10.0, y, z);
        }
    }
    std::vector<Eigen::Vector3d> obs_with_box = obs_wall_only;
    for (double y = -0.3; y <= 0.31; y += 0.1) {
        for (double z = 0.5; z <= 1.1; z += 0.15) {
            obs_with_box.emplace_back(3.12, y, z);
        }
    }
    for (int i = 0; i < 6; ++i) {
        std::vector<uint8_t> zvec(obs_with_box.size(), 0);
        box_clear_f.classify_and_update(origin_W, obs_with_box, zvec, zvec, (i + 1) * 100'000'000LL);
    }
    uint64_t next_kf = 11;
    bool saw_disputed = false, saw_archived = false;
    for (int pass = 0; pass < 3; ++pass) {
        std::vector<uint8_t> zvec(obs_wall_only.size(), 0);
        const int64_t scan_ts = (10 + pass) * 100'000'000LL;
        const auto sp = box_clear_f.classify_and_update(origin_W, obs_wall_only, zvec, zvec, scan_ts);
        if (!sp.newly_evicted_rays.empty()) {
            KeyframeObservationBatch b;
            b.keyframe_id = next_kf++;
            b.stamp_ns = scan_ts;
            for (const auto &cr : sp.newly_evicted_rays) {
                const uint64_t sid = UnifiedReversibleMap::pack_grid_surface_id(cr.voxel_center_W, 0.5);
                if (sid != box_sid) continue;
                RawRayEvidence ray;
                ray.keyframe_id = b.keyframe_id;
                ray.surface_id = sid;
                ray.stamp_ns = cr.stamp_ns;
                ray.origin_I = cr.origin_W;
                ray.hit_point_I = cr.ray_hit_W;
                ray.is_hit = false;
                ray.pose_valid = cr.pose_valid;
                ray.extrinsic_valid = cr.extrinsic_valid;
                ray.in_fov = true;
                ray.calibration_revision = cr.calibration_revision;
                b.rays.push_back(ray);
            }
            umap.ingest_keyframe(b);
            const auto st = umap.lifecycle_summary();
            if (st.disputed >= 1) saw_disputed = true;
            if (st.archived >= 1) saw_archived = true;
        }
    }
    assert(saw_disputed && saw_archived);

    // 验证重现自锁解除：新静止物体在已归档位置停留 15+ 帧后可重新进入地图（不再永久锁定动态）。
    bool reactivated = false;
    for (int f = 0; f < 18; ++f) {
        std::vector<uint8_t> zvec(obs_with_box.size(), 0);
        const auto sp_back = box_clear_f.classify_and_update(
            origin_W, obs_with_box, zvec, zvec, (20 + f) * 100'000'000LL);
        if (sp_back.free_space_dynamic_count == 0 && f >= 14) {
            reactivated = true;
            break;
        }
    }
    assert(reactivated);
    std::cout << "[PASS] Case 8: RealtimeDynamicFilter Separation, Occlusion & LifecycleSummary" << std::endl;
}

// 正负坐标、贴邻回波、同格前景及重复时间均直接通过生产接口检验。
void test_independent_visibility() {
    using Vec = Eigen::Vector3d;
    for (const double sign : {-1., 1.}) {
        const Vec origin(sign * 0.125, 0.125, 0.125);
        const Vec old(sign * 2.125, 0.125, 0.125);
        const Vec back(sign * 2.425, 0.125, 0.125);
        const Vec adjacent(sign * 2.125, 0.375, 0.125);
        RealtimeDynamicFilter filter;
        const auto scan = [&](int t, std::vector<Vec> points, bool valid = true) {
            return filter.classify_and_update(origin, points, {}, {}, t * 100'000'000LL, valid);
        };
        for (int t = 1; t <= 6; ++t) scan(t, {old});
        for (int t = 7; t <= 10; ++t) {
            assert(scan(t, {back, old}).newly_evicted_rays.empty());
        }
        assert(!scan(11, {back}, false).integrated);
        assert(scan(11, {back, adjacent}).newly_evicted_rays.empty());
        assert(!scan(11, {back, adjacent}).integrated);
        const auto disputed = scan(12, {back, adjacent});
        assert(disputed.newly_evicted_rays.size() == 1 && disputed.retired_surfaces.empty());
        const auto result = scan(13, {back, adjacent});
        assert(result.retired_surfaces.size() == 1);
        const auto &event = result.retired_surfaces.front();
        assert(event.first.stamp_ns == 1100000000 && event.last.stamp_ns == 1300000000);
        assert(event.last.interval.entry_m < 2. && event.last.interval.exit_m > 2.);
        assert((event.last.voxel_center_W - old).norm() < 1e-8);
        assert(filter.is_known_dynamic_voxel(old));
        assert(!filter.is_known_dynamic_voxel(adjacent));
        assert(scan(14, {old, old, old}).free_space_dynamic_count == 3);
        assert(scan(15, {back}).retired_surfaces.empty());
        assert(scan(16, {old, old, old}).free_space_dynamic_count == 3);
        assert(scan(17, {back}).retired_surfaces.empty());
        const auto retry = scan(18, {back});
        assert(retry.retired_surfaces.size() == 1);
        assert(retry.retired_surfaces.front().first.stamp_ns == 1700000000);
        assert(retry.newly_evicted_rays.empty() && retry.newly_evicted_centers_W.empty());
        assert(scan(1, {old}).static_kept_count == 1);
    }
}

// 同一个大格中，远处无限平面的交点不能给近处子格的穿空背书。
void test_bounded_clear_ray() {
    const Eigen::Vector3d center(2.375, 0., 0.);
    UnifiedReversibleMap map;
    KeyframeObservationBatch b;
    b.lidar_clusters.push_back({7, make_plane_points(center, Eigen::Vector3d::UnitX()), 0.8});
    for (int i = 1; i <= 3; ++i) {
        b.keyframe_id = i;
        b.stamp_ns = i * 500'000'000LL;
        map.ingest_keyframe(b);
    }
    b.lidar_clusters.clear();
    auto &r = b.rays.emplace_back();
    r.surface_id = 7;
    r.is_hit = false;
    r.hit_point_I = Eigen::Vector3d(5., 0., 0.);
    for (int i = 4; i <= 7; ++i) {
        r.keyframe_id = b.keyframe_id = i;
        r.stamp_ns = b.stamp_ns = i * 500'000'000LL;
        r.cleared_interval = i < 6 ? RayCellInterval{2., 2.25} : RayCellInterval{2.25, 2.5};
        map.ingest_keyframe(b);
        const auto expected = i < 6 ? LifecycleState::Verified :
                              i == 6 ? LifecycleState::Disputed : LifecycleState::Archived;
        assert(map.get_surface(7)->state == expected);
    }
}

} // namespace

int main() {
    test_case1_zupt_vs_constant_velocity();
    test_case2_visual_jacobian_and_multiview_normal_refinement();
    test_case3_candidate_vs_selected_degeneracy_and_cov_isolation();
    test_case4_to_6_cold_start_atomic_commit_and_4d_occlusion();
    test_case8_realtime_dynamic_filter_and_lifecycle_summary();
    test_independent_visibility();
    test_bounded_clear_ray();
    return 0;
}
