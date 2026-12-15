// 合成 X 向长廊退化消融测试：纯激光（L）漂移 vs 激光+视觉（L+V）弱方向选点纠偏。
//
// 场景（与 s4_impl_contract.md §1/§2/§3 对齐）：
//   - 世界 X 为走廊轴；四面法向均 ⊥ X：墙 y=±1.25（±Y）、地 z=-1.25（+Z）、顶 z=+1.25（-Z）。
//     点面残差对平移 X 的雅可比列恒为零，纯激光在 X 方向退化；Y/Z 与三轴旋转由四面跨度约束。
//   - 相机外参非单位：R_CI 使 +Z_C→世界 +X、+X_C→-Y、+Y_C→-Z；针孔 u=fx*X_C/Z_C+cx、
//     v=fy*Y_C/Z_C+cy，像素中心取整数（与 GrayImageView::sample_bilinear 一致）。
//   - 参考图在 T_W_I=(I,0)（x=0）渲染；当前真值 x=0.5 m；先验 x=0.68 m（+0.18 m 偏移），
//     P^- X 方差 0.09、Y/Z 0.0025、旋转 1e-5。
//   - 纹理沿世界 X 为多频条纹：主三角波周期 0.70 m（斜率幅值恒定，避免正弦极值点梯度归零
//     造成后段信息塌缩）+ 低频正弦 1.90 m 包络 + 弱 y/z 分量；参考/当前图按同一位姿逐像素
//     光线求交渲染为 0..255 灰度，保证纹理、几何与外参一致。当前帧另给与 LiDAR 点一致的
//     真实起止回波（origin_I=0、hit_I=真值点）供视觉前景遮挡与射线关联使用。
//   - 预置地图：0.5 m 体素内 3×3 点（每簇 9 点）；第 1 帧 Bootstrap 建 Candidate，第 2 帧显式
//     surface_id 附着升 Active（自动建默认 patch），第 3 帧 Tracking 附着升 Verified（3 个独立
//     扫描、跨视角、span>=500 ms）。随后按读回的默认 patch 几何写入参考图 texel 历史
//     （mean/history_precision/views）。
//
// 验收（契约 §4.5）：
//   L  ：weak_basis_U_w.cols()>0 且 TrueGeometricDegeneracy；X 误差>=0.10 m；X 协方差>0.03；
//        Y/Z/旋转不发散。
//   L+V：weak_basis_U_w.cols()>0、selected_texels>0、used_visual=true；X 误差<0.03 m 且 <L 的 25%；
//        X 方差 <L 的 40%；Y/Z 误差<0.05 m、旋转小；commit_batch 完整。
//   全链路：预置 map commit → estimate（L / L+V）→ L+V batch commit 成功，元数据推进、patch 视图/
//            历史精度增加。

#include "unified_frontend_corridor_support.hpp"

int main() {
    Checks checks;

    // 1. 空地图与预置配置（契约 §2）。
    UnifiedFrontendMapConfig map_cfg;
    map_cfg.voxel_size_m = 0.5;
    map_cfg.max_slots_per_voxel = 8;
    map_cfg.max_active_surfaces = 8000;
    map_cfg.min_plane_points = 5;
    map_cfg.max_plane_thickness_m = 0.08;
    map_cfg.min_second_span_m = 0.05;
    map_cfg.min_spectral_gap = 1e-4;
    map_cfg.freeze_min_points = 50;
    map_cfg.support_margin_m = 0.05;
    map_cfg.active_min_hits = 2;
    map_cfg.verify_min_hits = 3;
    map_cfg.verify_span_ns = 500'000'000LL;
    map_cfg.active_cov_inflation = 4.0;
    map_cfg.ray_max_range_m = 0.0;              // 不启用穿空清理：0 表示未知/关闭
    map_cfg.ray_angular_resolution_rad = 0.0;
    UnifiedFrontendMap map(map_cfg);

    const Eigen::Isometry3d T_C_I = cameraExtrinsic();
    const std::vector<Eigen::Vector3d> support_pts = makeSupportWorldPoints();
    const std::vector<CurrentPoint> cur = makeCurrentWorldPoints();

    // 2. 3 帧预置：Bootstrap Candidate → 显式附着 Active（自动默认 patch）→ Tracking Verified。
    FrozenFrontendMapView view_prepop;
    std::vector<uint64_t> support_ids;
    bool prepop_ok = true;
    for (int fi = 0; fi < 3 && prepop_ok; ++fi) {
        const uint64_t kf = static_cast<uint64_t>(fi + 1);
        const int64_t stamp = kStamp1 + static_cast<int64_t>(fi) * 1'000'000'000LL;
        const Eigen::Isometry3d T_W_I = poseX(0.2 * fi);
        const FrozenFrontendMapView before = map.acquire_read_view();
        const bool use_tracking = !before.tracking_surfaces.empty();
        const CommitMode mode = use_tracking ? CommitMode::Tracking : CommitMode::Bootstrap;
        if (!use_tracking && !before.bootstrap_allowed) {
            CHECK(false, "prepop: bootstrap not allowed before first Active");
            prepop_ok = false;
            break;
        }
        FrameMapCommitBatch batch = makeBaseBatch(before, mode, kf, stamp, T_W_I);
        if (fi == 0) addLidarPoints(batch, T_W_I, support_pts, {}, /*candidate_list=*/true);
        else addLidarPoints(batch, T_W_I, support_pts, support_ids, /*candidate_list=*/false);
        if (!map.commit_frame_observations(batch)) {
            CHECK(false, "prepop frame " + std::to_string(kf) + ": commit rejected");
            prepop_ok = false;
            break;
        }
        const FrozenFrontendMapView after = map.acquire_read_view();
        if (fi == 0) {
            CHECK(after.pending_surfaces.size() >= 4, "prepop frame1: pending candidates >= 4");
            CHECK(after.tracking_surfaces.empty(), "prepop frame1: no tracking surfaces yet");
            CHECK(map.lifecycle_summary().candidate == after.pending_surfaces.size(),
                  "prepop frame1: lifecycle candidate count matches pending surfaces");
            CHECK(after.bootstrap_allowed, "prepop frame1: bootstrap_allowed still true");
            support_ids = assignSupportSurfaceIds(after, support_pts);
            size_t assigned = 0;
            for (uint64_t id : support_ids) assigned += (id != 0) ? 1 : 0;
            CHECK(assigned == support_pts.size(), "prepop frame1: all support points mapped, got " +
                                                       std::to_string(assigned) + "/" +
                                                       std::to_string(support_pts.size()));
            if (assigned != support_pts.size()) { prepop_ok = false; break; }
            std::cerr << "[info] prepop frame1 pending_surfaces=" << after.pending_surfaces.size()
                      << " support_ids=" << assigned << std::endl;
        } else if (fi == 1) {
            CHECK(!after.bootstrap_allowed, "prepop frame2: bootstrap closed after Active promotion");
            CHECK(!after.tracking_surfaces.empty(), "prepop frame2: Active surfaces enter tracking");
            size_t active = 0, verified = 0;
            for (const auto &s : after.tracking_surfaces) {
                active += (s.state == LifecycleState::Active) ? 1 : 0;
                verified += (s.state == LifecycleState::Verified) ? 1 : 0;
            }
            CHECK(active == after.tracking_surfaces.size() && verified == 0,
                  "prepop frame2: all tracking surfaces Active (capture=2<verify_min_hits)");
            std::cerr << "[info] prepop frame2 tracking=" << after.tracking_surfaces.size()
                      << " active=" << active << " verified=" << verified << std::endl;
        } else {
            size_t verified = 0;
            for (const auto &s : after.tracking_surfaces) verified += (s.state == LifecycleState::Verified) ? 1 : 0;
            CHECK(verified == after.tracking_surfaces.size(),
                  "prepop frame3: all tracking surfaces Verified, got " + std::to_string(verified) + "/" +
                      std::to_string(after.tracking_surfaces.size()));
            CHECK(verified >= 4, "prepop frame3: >=4 Verified surfaces");
            CHECK(map.lifecycle_summary().verified == verified, "prepop frame3: lifecycle verified matches view");
            view_prepop = after;
            std::cerr << "[info] prepop frame3 tracking=" << after.tracking_surfaces.size()
                      << " verified=" << verified << " keyframes=" << map.lifecycle_summary().keyframes
                      << std::endl;
        }
    }
    if (!prepop_ok || view_prepop.tracking_surfaces.empty()) {
        std::cout << "{\"result\":\"FAIL\",\"stage\":\"prepopulate\"}" << std::endl;
        return 1;
    }

    // 3. 预置查询覆盖：当前帧点经先验 +0.18 m 偏移后仍唯一命中 Verified 面。
    const Eigen::Vector3d prior_offset(kPriorOffsetX, 0.0, 0.0);
    {
        size_t found = 0, verified = 0, ambiguous = 0, not_found = 0, wrong = 0;
        for (const CurrentPoint &cp : cur) {
            const auto hit = UnifiedFrontendMap::query_surface_correspondence(
                view_prepop, cp.world + prior_offset, Eigen::Matrix3d::Identity() * 1e-4);
            if (!hit.found) { ++not_found; continue; }
            ++found;
            const auto &s = view_prepop.tracking_surfaces[hit.surface_index];
            if (s.state == LifecycleState::Verified) ++verified;
            if (hit.ambiguous) ++ambiguous;
            if (hit.rejected_infinite_extrapolation || hit.rejected_spectral_gap ||
                std::abs(s.normal_W.dot(kPlanes[cp.plane].normal)) < 0.98 ||
                std::abs(hit.signed_distance_m) > 0.01 || !(hit.total_meas_var_m2 > 0.0)) ++wrong;
        }
        std::cerr << "[info] prepop coverage: found=" << found << " verified=" << verified
                  << " ambiguous=" << ambiguous << " not_found=" << not_found << " wrong=" << wrong
                  << " total=" << cur.size() << std::endl;
        CHECK(not_found == 0, "coverage: all current points found at prior");
        CHECK(verified == cur.size(), "coverage: all matched surfaces Verified");
        CHECK(ambiguous == 0, "coverage: no ambiguous matches at prior");
        CHECK(wrong == 0, "coverage: no wrong-plane/outlier matches at prior");
    }

    // 4. 渲染参考图（x=0）与当前图（真值 x=0.5）。
    const Eigen::Isometry3d T_W_I_ref = poseX(kRefX);
    const Eigen::Isometry3d T_W_I_truth = poseX(kTruthX);
    const Eigen::Isometry3d T_W_I_prior = poseX(kPriorX);
    const Eigen::Isometry3d T_C_W_ref = T_C_I * T_W_I_ref.inverse();
    const Eigen::Isometry3d T_C_W_truth = T_C_I * T_W_I_truth.inverse();
    const Eigen::Isometry3d T_C_W_prior = T_C_I * T_W_I_prior.inverse();
    const Eigen::Vector3d cam_ref = cameraCenterWorld(T_W_I_ref);
    const Eigen::Vector3d cam_prior = cameraCenterWorld(T_W_I_prior);
    const GrayImageView ref_gray = renderTexture(T_C_W_ref);
    const GrayImageView cur_gray = renderTexture(T_C_W_truth);
    CHECK(ref_gray.valid() && cur_gray.valid(), "rendered images valid");

    auto makeReference = [&](uint64_t kf, int64_t stamp) {
        auto ref = std::make_shared<ReferenceImage>();
        ref->camera_id = 0;
        ref->source_stamp_ns = static_cast<uint64_t>(stamp);
        ref->calibration_revision = 1;
        ref->T_C_I = T_C_I;
        ref->evidence.keyframe_id = kf;
        ref->evidence.stamp_ns = stamp;
        ref->evidence.T_C_W = T_C_W_ref;
        ref->evidence.pose_cov = Eigen::Matrix<double, 6, 6>::Identity() * 1e-6;
        ref->evidence.fx = kFx; ref->evidence.fy = kFy; ref->evidence.cx = kCx; ref->evidence.cy = kCy;
        ref->evidence.exposure_a = 1.0; ref->evidence.exposure_b = 0.0;
        ref->evidence.intensity_sigma = kIntensitySigma;
        ref->evidence.image = ref_gray;
        return ref;
    };

    // 5. 写入参考图 texel 历史（keyframe 4，位姿 x=0）：按读回默认 patch 几何逐纹素写。
    std::shared_ptr<ReferenceImage> ref_image = makeReference(4, kStamp4);
    struct PendingObs { uint64_t surface_id = 0, patch_id = 0; TexelObservation obs; };
    std::vector<PendingObs> history_obs;
    for (const SurfacePrimitiveView &s : view_prepop.tracking_surfaces) {
        const auto &f = s.tangent_frame;
        if (!f.has_valid_basis) continue;
        struct TargetPatch {
            uint64_t patch_id = 0;
            int grid_u = 0, grid_v = 0;
            Eigen::Vector2d center_uv = Eigen::Vector2d::Zero(), res = Eigen::Vector2d::Zero();
        };
        std::vector<TargetPatch> targets;
        if (s.texels.empty()) {
            const DefaultPatchShape sh = expectedDefaultShape(s, map.config());
            TargetPatch tp;
            tp.patch_id = 0; tp.grid_u = sh.grid; tp.grid_v = sh.grid;
            tp.center_uv = sh.center_uv; tp.res = Eigen::Vector2d(sh.res, sh.res);
            targets.push_back(tp);
        } else {
            for (const auto &p : s.texels) {
                TargetPatch tp;
                tp.patch_id = p->patch_id; tp.grid_u = p->grid_u; tp.grid_v = p->grid_v;
                tp.center_uv = p->local_uv_center_m; tp.res = p->resolution_uv_m;
                targets.push_back(tp);
            }
        }
        for (const TargetPatch &tp : targets) {
            for (int iv = 0; iv < tp.grid_v; ++iv) {
                for (int iu = 0; iu < tp.grid_u; ++iu) {
                    const Eigen::Vector2d uv =
                        tp.center_uv + Eigen::Vector2d((iu + 0.5 - 0.5 * tp.grid_u) * tp.res.x(),
                                                       (iv + 0.5 - 0.5 * tp.grid_v) * tp.res.y());
                    if (uv.x() < f.uv_min_m.x() - 1e-6 || uv.x() > f.uv_max_m.x() + 1e-6 ||
                        uv.y() < f.uv_min_m.y() - 1e-6 || uv.y() > f.uv_max_m.y() + 1e-6) continue;
                    const Eigen::Vector3d X_W = texelWorldPoint(s, uv);
                    double ur = 0., vr = 0., zr = 0., up = 0., vp = 0., zp = 0.;
                    if (!projectPoint(T_C_W_ref, X_W, ur, vr, zr) ||
                        !projectPoint(T_C_W_prior, X_W, up, vp, zp)) continue;
                    if (!insideMargin(ur, vr, 2.0) || !insideMargin(up, vp, 2.0)) continue;
                    if (!grazingOk(f.normal_W, X_W, cam_ref) || !grazingOk(f.normal_W, X_W, cam_prior)) continue;
                    double intensity = 0., gu = 0., gv = 0.;
                    if (!ref_gray.sample_bilinear(ur, vr, intensity, gu, gv)) continue;
                    if (intensity <= 4.0 || intensity >= 251.0) continue;
                    PendingObs po;
                    po.surface_id = s.surface_id;
                    po.patch_id = tp.patch_id;
                    po.obs.source = ref_image;
                    po.obs.local_uv_m = uv;
                    po.obs.pixel_level_zero = Eigen::Vector2d(ur, vr);
                    po.obs.pyramid_level = 0;
                    po.obs.intensity = intensity;
                    po.obs.variance = kIntensityVariance;
                    history_obs.push_back(po);
                }
            }
        }
    }
    CHECK(history_obs.size() >= 64, "history: enough texel observations, got " +
                                        std::to_string(history_obs.size()));
    std::cerr << "[info] history observations=" << history_obs.size() << std::endl;

    FrozenFrontendMapView view_hist;
    {
        FrameMapCommitBatch batch = makeBaseBatch(view_prepop, CommitMode::Tracking, 4, kStamp4, T_W_I_ref);
        batch.visual_admitted = true;
        batch.reference_image = ref_image;
        addLidarPoints(batch, T_W_I_ref, support_pts, support_ids, /*candidate_list=*/false);
        batch.observed_texels.reserve(history_obs.size());
        for (const PendingObs &po : history_obs) {
            FrameMapCommitBatch::PatchSample ps;
            ps.surface_id = po.surface_id; ps.patch_id = po.patch_id;
            ps.candidate_index = 0; ps.observation = po.obs;
            batch.observed_texels.push_back(ps);
        }
        CHECK(map.commit_frame_observations(batch), "history: texel history commit accepted");
        view_hist = map.acquire_read_view();
        CHECK(view_hist.meta.snapshot_id > view_prepop.meta.snapshot_id, "history: metadata advanced");
    }

    // 校验默认 patch 几何与写入 texel 的 mean/history_precision/views。
    {
        size_t texels_with_history = 0;
        for (const auto &s : view_hist.tracking_surfaces) {
            CHECK(!s.texels.empty(), "history: surface " + std::to_string(s.surface_id) + " has default patch");
            const DefaultPatchShape sh = expectedDefaultShape(s, map.config());
            for (const auto &p : s.texels) {
                if (!p) continue;
                CHECK(p->surface_id == s.surface_id, "patch: surface_id matches owner");
                CHECK(p->grid_u == sh.grid && p->grid_v == sh.grid,
                      "patch: default grid matches formula, got " + std::to_string(p->grid_u) + "x" +
                          std::to_string(p->grid_v) + " expected " + std::to_string(sh.grid));
                CHECK(std::abs(p->resolution_uv_m.x() - sh.res) < 1e-6 &&
                          std::abs(p->resolution_uv_m.y() - sh.res) < 1e-6,
                      "patch: resolution matches default formula");
                CHECK((p->local_uv_center_m - sh.center_uv).norm() < 1e-6,
                      "patch: center_uv matches tangent-frame formula");
                CHECK(p->texels.size() == static_cast<size_t>(p->grid_u) * p->grid_v,
                      "patch: texels count = grid_u * grid_v");
                for (const auto &t : p->texels)
                    if (t.history_precision > 0.0 || !t.views.empty()) ++texels_with_history;
            }
        }
        CHECK(texels_with_history == history_obs.size(),
              "history: written texels with history == observations, got " +
                  std::to_string(texels_with_history) + " vs " + std::to_string(history_obs.size()));
        size_t verified_obs = 0;
        for (const PendingObs &po : history_obs) {
            const auto it = view_hist.id_to_index.find(po.surface_id);
            if (it == view_hist.id_to_index.end()) continue;
            const auto &s = view_hist.tracking_surfaces[it->second];
            uint64_t pid = po.patch_id;
            if (pid == 0) { if (s.texels.empty()) continue; pid = s.texels.front()->patch_id; }
            const auto p = findPatch(s, pid);
            if (!p) continue;
            const double x0 = p->local_uv_center_m.x() - 0.5 * p->grid_u * p->resolution_uv_m.x();
            const double y0 = p->local_uv_center_m.y() - 0.5 * p->grid_v * p->resolution_uv_m.y();
            const int iu = std::clamp(static_cast<int>(std::floor((po.obs.local_uv_m.x() - x0) / p->resolution_uv_m.x())), 0, p->grid_u - 1);
            const int iv = std::clamp(static_cast<int>(std::floor((po.obs.local_uv_m.y() - y0) / p->resolution_uv_m.y())), 0, p->grid_v - 1);
            const auto &t = p->texels[static_cast<size_t>(iv) * p->grid_u + iu];
            const bool ok = t.views.size() == 1 && t.views[0].source != nullptr &&
                            t.views[0].source->evidence.keyframe_id == 4 && t.views[0].pyramid_level == 0 &&
                            std::abs(t.mean - po.obs.intensity) < 1e-6 &&
                            std::abs(t.history_precision - 1.0 / po.obs.variance) < 1e-9 &&
                            std::abs(t.views[0].intensity - po.obs.intensity) < 1e-9 &&
                            (t.views[0].local_uv_m - po.obs.local_uv_m).norm() < 1e-9;
            if (ok) ++verified_obs;
        }
        CHECK(verified_obs == history_obs.size(),
              "history: observations land in intended texel with exact mean/precision, got " +
                  std::to_string(verified_obs) + "/" + std::to_string(history_obs.size()));
    }
    const PatchStats patch_stats_before = collectPatchStats(view_hist);
    std::cerr << "[info] patches=" << patch_stats_before.patches << " texels=" << patch_stats_before.texels
              << " views=" << patch_stats_before.views << " precision_sum=" << patch_stats_before.precision_sum
              << std::endl;

    // 6. 当前帧输入：真值点在真值位姿转 IMU 系；回波给真实起止点；先验 +0.18 m。
    const StatesGroup prior_state = makePrior(kPriorX);
    const StatesGroup prior_snapshot = prior_state;
    LidarFrameInput frame;
    frame.keyframe_id = 5;
    frame.stamp_ns = kStamp5;
    frame.calibration_revision = view_hist.meta.calibration_revision;
    frame.reset_generation = view_hist.meta.reset_generation;
    frame.prior = prior_state;
    frame.control_allows_stationary = false;
    frame.points_body.reserve(cur.size());
    frame.measured_returns.reserve(cur.size());
    for (const CurrentPoint &cp : cur) {
        pointWithVar pw;
        pw.point_i = T_W_I_truth.linear().transpose() * (cp.world - T_W_I_truth.translation());
        pw.point_b = pw.point_i;
        pw.point_w = pw.point_i + Eigen::Vector3d(kPriorX, 0.0, 0.0);
        pw.body_var = Eigen::Matrix3d::Identity() * 1e-4;
        pw.cov_I = Eigen::Matrix3d::Identity() * 1e-4;
        frame.points_body.push_back(pw);
        DeskewedReturn ret;
        ret.scan_stamp_ns = static_cast<uint64_t>(kStamp5);
        ret.stamp_ns = kStamp5;
        ret.origin_I = Eigen::Vector3d::Zero();
        ret.hit_I = pw.point_i;
        ret.valid = true;
        frame.measured_returns.push_back(ret);
    }
    CurrentImage current_image;
    current_image.camera_id = 0;
    current_image.source_stamp_ns = static_cast<uint64_t>(kStamp5);
    current_image.stamp_ns = kStamp5;
    current_image.T_C_I = T_C_I;
    current_image.fx = kFx; current_image.fy = kFy; current_image.cx = kCx; current_image.cy = kCy;
    current_image.rectified_gray = grayToCv8U(cur_gray);
    LiveSurfaceFrame live_frame;
    live_frame.prepare(nullptr, frame.stamp_ns);

    UnifiedFrontendEstimatorConfig est_cfg;
    est_cfg.max_iterations = 12;
    est_cfg.rot_converge_deg = 0.01;
    est_cfg.trans_converge_cm = 0.015;
    est_cfg.scale_l0_m = 2.0;
    est_cfg.chi2_gate = 9.0;
    est_cfg.info_threshold = 20.0;
    est_cfg.huber_delta_lidar_sigma = 3.0;
    est_cfg.huber_delta_visual_sigma = 3.0;
    est_cfg.exposure_estimate_en = true;
    est_cfg.zupt_enabled = false;
    est_cfg.selection_enabled = true;
    est_cfg.dynamic_split_enabled = true;
    est_cfg.visual.img_point_cov = kIntensityVariance;
    est_cfg.visual_selection.scale_l0_m = 2.0;
    est_cfg.visual_selection.min_grad_norm = 2.0;
    est_cfg.visual_selection.min_weak_score = 1e-2;
    est_cfg.visual_selection.base_budget = 8;
    est_cfg.visual_selection.degeneracy_extra_budget = 24;
    est_cfg.visual_selection.grid_cell_px = 64;
    est_cfg.visual_selection.max_per_surface = 4;
    UnifiedFrontendEstimator estimator(est_cfg);

    // 先验切点下的阶段 3 选点计数（公开 API）：确认弱子空间纹理选点非平凡且未被稀疏遮挡误杀。
    {
        const auto vis = UnifiedFrontendMap::query_unoccluded_texel_candidates(
            view_hist, frame.measured_returns, T_C_I, T_C_W_prior, kImgW, kImgH, kFx, kFy, kCx, kCy);
        size_t n_vis = 0;
        for (const auto &v : vis) n_vis += v.indices.size();
        FrameEstimationResult dummy;
        const auto groups =
            estimator.verify_and_associate_geometry(view_hist, frame, frame.prior, live_frame, dummy);
        const auto sel = estimator.compress_moments_and_select_lidar(view_hist, frame, groups, frame.prior);
        const auto sel_tex = estimator.select_weak_subspace_texels(
            view_hist, frame, current_image, frame.prior, live_frame, sel.diag);
        std::cerr << "[info] prior visible_groups=" << vis.size() << " visible_texels=" << n_vis
                  << " stage3_selected=" << sel_tex.size() << std::endl;
        CHECK(n_vis > 0 && sel_tex.size() >= 16,
              "prior: weak-subspace stage3 selection >= 16 texels, got " +
                  std::to_string(sel_tex.size()));
    }

    // 7. 纯激光求解（image=nullptr）：只读冻结 view，不写图。
    FrameEstimationResult res_lidar = estimator.estimate_frame(view_hist, frame, nullptr, live_frame);
    const RunMetrics m_lidar = extractMetrics(res_lidar);
    std::cerr << "[info] L: conv=" << res_lidar.converged << " valid=" << res_lidar.state_valid
              << " x_err=" << m_lidar.x_error << " cov_x=" << m_lidar.cov_x
              << " weak_cols=" << m_lidar.weak_cols << " weak_x_proj=" << m_lidar.weak_x_proj
              << " status=" << m_lidar.diag_status << " verdict=" << m_lidar.verified_points << "/"
              << m_lidar.candidate_points << " sel_lidar=" << m_lidar.selected_lidar_points
              << " y_err=" << m_lidar.y_error << " z_err=" << m_lidar.z_error
              << " rot_err=" << m_lidar.rot_error << std::endl;

    CHECK(res_lidar.converged && res_lidar.state_valid, "L: converged and state_valid");
    CHECK(res_lidar.commit_batch.mode == CommitMode::Tracking, "L: commit mode Tracking");
    CHECK(m_lidar.verified_points == m_lidar.candidate_points, "L: all current points associated");
    CHECK(m_lidar.rejected_ambiguous == 0, "L: no ambiguous association");
    CHECK(m_lidar.rejected_extrapolation == 0, "L: no support extrapolation rejection");
    CHECK(m_lidar.rejected_spectral == 0, "L: no spectral gap rejection");
    CHECK(m_lidar.rejected_mahalanobis == 0, "L: no mahalanobis rejection");
    CHECK(m_lidar.selected_lidar_points > 0, "L: selected lidar points > 0");
    CHECK(m_lidar.weak_cols > 0, "L: weak_direction_count (U_w.cols()) > 0");
    CHECK(m_lidar.diag_status == static_cast<int>(ObservabilityStatus::TrueGeometricDegeneracy),
          "L: status TrueGeometricDegeneracy, got " + std::to_string(m_lidar.diag_status));
    CHECK(m_lidar.weak_x_proj > 0.9, "L: weak subspace is X translation, proj=" + std::to_string(m_lidar.weak_x_proj));
    CHECK(m_lidar.x_error >= 0.10, "L: X error >=0.10 m, got " + std::to_string(m_lidar.x_error));
    CHECK(m_lidar.x_error >= 0.5 * kPriorOffsetX, "L: X error retains prior offset");
    CHECK(m_lidar.cov_x > 0.03, "L: X covariance >0.03, got " + std::to_string(m_lidar.cov_x));
    CHECK(m_lidar.cov_x > 0.8 * 0.09, "L: X covariance near prior 0.09, got " + std::to_string(m_lidar.cov_x));
    CHECK(m_lidar.y_error < 0.05 && m_lidar.z_error < 0.05, "L: Y/Z bounded (<0.05 m)");
    CHECK(m_lidar.rot_error < 0.02, "L: rotation small (<0.02 rad), got " + std::to_string(m_lidar.rot_error));
    CHECK(covarianceIsSpd6(res_lidar.final_state.cov.topLeftCorner<6, 6>()), "L: 6x6 cov SPD finite");
    CHECK(res_lidar.final_state.cov.allFinite(), "L: 19x19 cov finite");
    CHECK(!res_lidar.used_visual, "L: used_visual false without image");

    // 8. L+V 求解（同一冻结 view / 同一先验 / 当前真值图）。
    FrameEstimationResult res_visual = estimator.estimate_frame(view_hist, frame, &current_image, live_frame);
    const RunMetrics m_visual = extractMetrics(res_visual);
    std::cerr << "[info] LV: conv=" << res_visual.converged << " valid=" << res_visual.state_valid
              << " x_err=" << m_visual.x_error << " cov_x=" << m_visual.cov_x
              << " weak_cols=" << m_visual.weak_cols << " weak_x_proj=" << m_visual.weak_x_proj
              << " status=" << m_visual.diag_status << " selected_texels=" << m_visual.selected_texels
              << " occ=" << m_visual.rejected_occluded
              << " used_visual=" << m_visual.used_visual
              << " sel_lidar=" << m_visual.selected_lidar_points
              << " y_err=" << m_visual.y_error << " z_err=" << m_visual.z_error
              << " rot_err=" << m_visual.rot_error << std::endl;

    CHECK(res_visual.converged && res_visual.state_valid, "L+V: converged and state_valid");
    CHECK(res_visual.commit_batch.mode == CommitMode::Tracking, "L+V: commit mode Tracking");
    CHECK(m_visual.used_visual, "L+V: used_visual true");
    CHECK(m_visual.selected_texels > 0, "L+V: selected_texels > 0, got " + std::to_string(m_visual.selected_texels));
    CHECK(m_visual.weak_cols > 0, "L+V: weak_direction_count > 0");
    CHECK(m_visual.diag_status == static_cast<int>(ObservabilityStatus::TrueGeometricDegeneracy),
          "L+V: status TrueGeometricDegeneracy, got " + std::to_string(m_visual.diag_status));
    CHECK(m_visual.weak_x_proj > 0.9, "L+V: weak subspace still X, proj=" + std::to_string(m_visual.weak_x_proj));
    CHECK(m_visual.verified_points == m_visual.candidate_points, "L+V: all current points associated");
    CHECK(m_visual.selected_texels >= 16,
          "L+V: selected_texels >= 16, got " + std::to_string(m_visual.selected_texels));
    CHECK(m_visual.x_error < 0.03, "L+V: X error <0.03 m, got " + std::to_string(m_visual.x_error));
    CHECK(m_visual.x_error < 0.01,
          "L+V: strong convergence X error <0.01 m, got " + std::to_string(m_visual.x_error));
    CHECK(m_visual.x_error < 0.25 * m_lidar.x_error,
          "L+V: X error <25% of pure-L, got " + std::to_string(m_visual.x_error) + " vs " +
              std::to_string(m_lidar.x_error));
    CHECK(m_visual.cov_x < 0.40 * m_lidar.cov_x,
          "L+V: X variance <40% of pure-L, got " + std::to_string(m_visual.cov_x) + " vs " +
              std::to_string(m_lidar.cov_x));
    CHECK(m_visual.y_error < 0.05 && m_visual.z_error < 0.05,
          "L+V: Y/Z do not diverge (<0.05 m), got y=" + std::to_string(m_visual.y_error) +
              " z=" + std::to_string(m_visual.z_error));
    CHECK(m_visual.rot_error < 0.02, "L+V: rotation small (<0.02 rad), got " + std::to_string(m_visual.rot_error));
    CHECK(covarianceIsSpd6(res_visual.final_state.cov.topLeftCorner<6, 6>()), "L+V: 6x6 cov SPD finite");
    CHECK(res_visual.final_state.cov.allFinite(), "L+V: 19x19 cov finite");
    CHECK((frame.prior.pos_end - prior_snapshot.pos_end).norm() < 1e-15 &&
              (frame.prior.rot_end - prior_snapshot.rot_end).norm() < 1e-15 &&
              (frame.prior.cov - prior_snapshot.cov).norm() < 1e-15,
          "estimator: frame.prior untouched by L / L+V");
    {
        const FrozenFrontendMapView after_est = map.acquire_read_view();
        CHECK(after_est.meta.snapshot_id == view_hist.meta.snapshot_id,
              "estimator: map not mutated during estimate_frame");
    }

    // 9. L+V commit_batch 字段完整性（契约 §3.4）。
    const FrameMapCommitBatch &batch = res_visual.commit_batch;
    Eigen::Isometry3d T_W_I_final = Eigen::Isometry3d::Identity();
    T_W_I_final.linear() = res_visual.final_state.rot_end;
    T_W_I_final.translation() = res_visual.final_state.pos_end;
    const Eigen::Matrix<double, 6, 6> cov6 = res_visual.final_state.cov.topLeftCorner<6, 6>();
    CHECK(batch.mode == CommitMode::Tracking, "batch: mode Tracking");
    CHECK(batch.base.snapshot_id == view_hist.meta.snapshot_id &&
              batch.base.reset_generation == view_hist.meta.reset_generation &&
              batch.base.calibration_revision == view_hist.meta.calibration_revision &&
              batch.base.pose_revision == view_hist.meta.pose_revision &&
              batch.base.observation_watermark == view_hist.meta.observation_watermark,
          "batch: base metadata equals frozen view meta");
    CHECK(batch.keyframe_id == frame.keyframe_id && batch.stamp_ns == frame.stamp_ns,
          "batch: keyframe id and stamp match input frame");
    CHECK(batch.pose_valid && batch.extrinsic_valid && batch.lidar_admitted && batch.visual_admitted,
          "batch: pose/extrinsic/lidar/visual validity flags set");
    CHECK((batch.T_W_I.matrix() - T_W_I_final.matrix()).norm() < 1e-9, "batch: T_W_I equals final_state pose");
    CHECK((batch.pose_cov - cov6).norm() < 1e-9, "batch: pose_cov equals P_final top-left 6x6");
    CHECK(covarianceIsSpd6(batch.pose_cov), "batch: pose_cov SPD finite");
    CHECK(!batch.static_lidar_points.empty() &&
              batch.static_lidar_points.size() == res_visual.verified_points,
          "batch: static_lidar_points equals terminal verified points, got " +
              std::to_string(batch.static_lidar_points.size()) + " vs " +
              std::to_string(res_visual.verified_points));
    {
        size_t with_surface = 0;
        for (const auto &p : batch.static_lidar_points)
            if (p.surface_id != 0 && p.point_I.allFinite() && p.cov_I.allFinite()) ++with_surface;
        CHECK(with_surface == batch.static_lidar_points.size(), "batch: static points carry surface_id");
    }
    CHECK(batch.measured_returns.size() == frame.measured_returns.size(), "batch: measured_returns copied");
    CHECK(batch.rays.size() <= 512, "batch: rays <=512, got " + std::to_string(batch.rays.size()));
    CHECK(!batch.observed_texels.empty() && batch.observed_texels.size() >= res_visual.selected_texels,
          "batch: observed_texels covers selected texels, got " +
              std::to_string(batch.observed_texels.size()) + " vs selected " +
              std::to_string(res_visual.selected_texels));
    CHECK(batch.reference_image != nullptr, "batch: reference_image present");
    if (batch.reference_image) {
        const ReferenceImage &ri = *batch.reference_image;
        const Eigen::Isometry3d expected_T_C_W = T_C_I * T_W_I_final.inverse();
        CHECK(ri.evidence.keyframe_id == batch.keyframe_id && ri.evidence.stamp_ns == batch.stamp_ns &&
                  ri.source_stamp_ns == static_cast<uint64_t>(batch.stamp_ns) &&
                  ri.calibration_revision == batch.base.calibration_revision,
              "batch: reference_image identity fields consistent");
        CHECK((ri.T_C_I.matrix() - T_C_I.matrix()).norm() < 1e-12, "batch: reference_image T_C_I matches extrinsic");
        CHECK((ri.evidence.T_C_W.matrix() - expected_T_C_W.matrix()).norm() < 1e-9,
              "batch: reference_image evidence.T_C_W = T_C_I * T_W_I^{-1}");
        CHECK(std::abs(ri.evidence.fx - kFx) < 1e-12 && std::abs(ri.evidence.fy - kFy) < 1e-12 &&
                  std::abs(ri.evidence.cx - kCx) < 1e-12 && std::abs(ri.evidence.cy - kCy) < 1e-12,
              "batch: reference_image intrinsics match current image");
        CHECK(ri.evidence.image.valid() && ri.evidence.image.width == kImgW && ri.evidence.image.height == kImgH,
              "batch: reference_image holds valid current GrayImageView");
        CHECK(ri.evidence.exposure_a > 0.0 && std::isfinite(ri.evidence.exposure_a),
              "batch: reference_image exposure_a finite positive");
    }
    {
        const double a_final = res_visual.final_state.inv_expo_time;
        const double sigma_I = batch.reference_image ? batch.reference_image->evidence.intensity_sigma : 0.0;
        const double expected_var = a_final * a_final * sigma_I * sigma_I;
        size_t bad = 0;
        for (const auto &ps : batch.observed_texels) {
            const auto &ob = ps.observation;
            const bool ok = ps.surface_id != 0 && ps.patch_id != 0 && ps.candidate_index == 0 &&
                            ob.source != nullptr && ob.source->evidence.keyframe_id == batch.keyframe_id &&
                            ob.source->evidence.intensity_sigma > 0.0 && ob.variance > 0.0 &&
                            std::isfinite(ob.variance) &&
                            std::abs(ob.variance - expected_var) <= 1e-3 * std::max(1.0, expected_var) &&
                            std::isfinite(ob.intensity) && ob.local_uv_m.allFinite() &&
                            ob.pixel_level_zero.allFinite() && ob.pyramid_level >= 0 && ob.pyramid_level <= 2;
            if (!ok) ++bad;
        }
        CHECK(bad == 0, "batch: observed_texels fields valid (surface/patch/source/variance), bad=" +
                            std::to_string(bad) + "/" + std::to_string(batch.observed_texels.size()));
    }

    // 10. 全链路写图：L+V commit_batch 交 map.commit_frame_observations 成功。
    PatchStats patch_stats_after;
    {
        CHECK(map.commit_frame_observations(batch), "chain: L+V commit_batch accepted by map");
        const FrozenFrontendMapView view_final = map.acquire_read_view();
        CHECK(view_final.meta.snapshot_id > view_hist.meta.snapshot_id, "chain: metadata advanced after L+V commit");
        CHECK(view_final.tracking_surfaces.size() == view_hist.tracking_surfaces.size(),
              "chain: tracking surface count stable, got " +
                  std::to_string(view_final.tracking_surfaces.size()) + " vs " +
                  std::to_string(view_hist.tracking_surfaces.size()));
        size_t verified_final = 0;
        for (const auto &s : view_final.tracking_surfaces) verified_final += (s.state == LifecycleState::Verified) ? 1 : 0;
        CHECK(verified_final == view_final.tracking_surfaces.size(), "chain: all tracking surfaces remain Verified");
        patch_stats_after = collectPatchStats(view_final);
        std::cerr << "[info] after L+V commit: patches=" << patch_stats_after.patches
                  << " views=" << patch_stats_after.views
                  << " precision_sum=" << patch_stats_after.precision_sum
                  << " keyframes=" << map.lifecycle_summary().keyframes << std::endl;
        CHECK(patch_stats_after.views > patch_stats_before.views, "chain: total texel views increased");
        CHECK(patch_stats_after.views <= patch_stats_before.views + batch.observed_texels.size(),
              "chain: view growth bounded by observed_texels");
        CHECK(patch_stats_after.precision_sum > patch_stats_before.precision_sum,
              "chain: total history precision increased");
        CHECK(map.lifecycle_summary().keyframes >= 5, "chain: keyframe ledger includes prepop+history+current, got " +
                                                          std::to_string(map.lifecycle_summary().keyframes));
        size_t landed = 0;
        for (const auto &ps : batch.observed_texels) {
            const auto it = view_final.id_to_index.find(ps.surface_id);
            if (it == view_final.id_to_index.end()) continue;
            const auto &s = view_final.tracking_surfaces[it->second];
            const auto p = findPatch(s, ps.patch_id);
            if (!p) continue;
            const double x0 = p->local_uv_center_m.x() - 0.5 * p->grid_u * p->resolution_uv_m.x();
            const double y0 = p->local_uv_center_m.y() - 0.5 * p->grid_v * p->resolution_uv_m.y();
            const int iu = std::clamp(static_cast<int>(std::floor((ps.observation.local_uv_m.x() - x0) / p->resolution_uv_m.x())), 0, p->grid_u - 1);
            const int iv = std::clamp(static_cast<int>(std::floor((ps.observation.local_uv_m.y() - y0) / p->resolution_uv_m.y())), 0, p->grid_v - 1);
            const auto &t = p->texels[static_cast<size_t>(iv) * p->grid_u + iu];
            bool has_current = false;
            for (const auto &view : t.views)
                if (view.source && view.source->evidence.keyframe_id == batch.keyframe_id) has_current = true;
            if (has_current && t.views.size() >= 2 && t.history_precision > 0.0 && std::isfinite(t.mean)) ++landed;
        }
        CHECK(landed == batch.observed_texels.size(),
              "chain: all observed_texels landed with current-frame view, got " + std::to_string(landed) +
                  "/" + std::to_string(batch.observed_texels.size()));
    }

    // 11. 输出 PASS/FAIL JSON 与关键数值。
    const bool pass = checks.failures == 0;
    std::cout << std::fixed << std::setprecision(6);
    auto emit = [](const char *name, const RunMetrics &m) {
        std::cout << "\"" << name << "\":{\"x_error_m\":" << m.x_error << ",\"cov_x_m2\":" << m.cov_x
                  << ",\"y_error_m\":" << m.y_error << ",\"z_error_m\":" << m.z_error
                  << ",\"rot_error_rad\":" << m.rot_error
                  << ",\"weak_direction_count\":" << m.weak_cols << ",\"weak_x_proj\":" << m.weak_x_proj
                  << ",\"status\":" << m.diag_status
                  << ",\"selected_lidar_points\":" << m.selected_lidar_points
                  << ",\"selected_texels\":" << m.selected_texels
                  << ",\"converged\":" << (m.converged ? "true" : "false")
                  << ",\"state_valid\":" << (m.state_valid ? "true" : "false")
                  << ",\"used_visual\":" << (m.used_visual ? "true" : "false") << "}";
    };
    std::cout << "{\"result\":\"" << (pass ? "PASS" : "FAIL") << "\""
              << ",\"failures\":" << checks.failures << ",";
    emit("lidar", m_lidar);
    std::cout << ",";
    emit("lidar_visual", m_visual);
    std::cout << ",\"observed_texels\":" << batch.observed_texels.size()
              << ",\"ratios\":{\"x_error_ratio\":"
              << (m_lidar.x_error > 0.0 ? m_visual.x_error / m_lidar.x_error : 0.0)
              << ",\"cov_x_ratio\":" << (m_lidar.cov_x > 0.0 ? m_visual.cov_x / m_lidar.cov_x : 0.0) << "}"
              << ",\"map\":{\"tracking_surfaces\":" << view_prepop.tracking_surfaces.size()
              << ",\"history_patches\":" << patch_stats_before.patches
              << ",\"history_views\":" << patch_stats_before.views
              << ",\"final_views\":" << patch_stats_after.views
              << ",\"history_observations\":" << history_obs.size() << "}}" << std::endl;
    return pass ? 0 : 1;
}
