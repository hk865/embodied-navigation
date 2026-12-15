// Stage 4 统一前端返工反例回归：覆盖任务书 §2.11 的 P0-1..P0-4 与 P1-1..P1-6 反例。
// 独立 main、确定性输入；失败逐条打印并返回非零，全部通过输出 PASS JSON。
#include "unified_frontend_corridor_support.hpp"
#include "unified_frontend_estimator_internal.hpp"

#include <array>
#include <functional>
#include <memory>
#include <optional>

using namespace embodied_navigation::live_frontend; using namespace embodied_navigation::unified_map; using namespace estimator_internal;

namespace {

const Eigen::Vector3d Ex(1.0, 0.0, 0.0), Ey(0.0, 1.0, 0.0), Ez(0.0, 0.0, 1.0); using Pts = std::vector<Eigen::Vector3d>;

struct Report { int checks = 0, failures = 0; void expect(bool ok, const std::string &what, double a = 0.0, double b = 0.0) { ++checks; if (ok) return; ++failures;
        std::cerr << "[FAIL] " << what; if (a != 0.0 || b != 0.0) std::cerr << " [" << a << ", " << b << "]"; std::cerr << std::endl; }
};

Pts gridPts(const Eigen::Vector3d &c, const Eigen::Vector3d &u, const Eigen::Vector3d &v, int nu, int nv, double su, double sv) { Pts out;
    for (int i = 0; i < nu; ++i) for (int j = 0; j < nv; ++j)
        out.push_back(c + u * (su * (i - 0.5 * (nu - 1))) + v * (sv * (j - 0.5 * (nv - 1)))); return out; }

Eigen::Vector3d centroidOf(const Pts &p) { Eigen::Vector3d c = Eigen::Vector3d::Zero(); for (const auto &x : p) c += x; return c / static_cast<double>(p.size()); }

Eigen::Isometry3d mkPose(const Eigen::Vector3d &t = Eigen::Vector3d::Zero(),
                         const Eigen::Vector3d &axis = Eigen::Vector3d::UnitZ(), double ang = 0.0) { Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    if (ang != 0.0) T.linear() = Eigen::AngleAxisd(ang, axis.normalized()).toRotationMatrix(); T.translation() = t; return T; }

StatesGroup priorAt(const Eigen::Isometry3d &T, const Eigen::Vector3d &vel = Eigen::Vector3d::Zero()) { StatesGroup p;
    p.rot_end = T.linear(); p.pos_end = T.translation(); p.vel_end = vel; p.inv_expo_time = 1.0; p.cov = Mat19::Zero();
    p.cov.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * 1e-5; p.cov.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * 1e-4; p.cov(6, 6) = 1e-5;
    p.cov.block<3, 3>(7, 7) = Eigen::Matrix3d::Identity() * 1e-4;
        for (int i : {10, 13, 16}) p.cov.block<3, 3>(i, i) = Eigen::Matrix3d::Identity() * 1e-6; return p; }

UnifiedFrontendMapConfig wallCfg() { UnifiedFrontendMapConfig c; c.voxel_size_m = 0.5; c.max_active_surfaces = 8000; c.max_slots_per_voxel = 8;
    c.min_plane_points = 5; c.max_plane_thickness_m = 0.08; c.min_second_span_m = 0.05; c.min_spectral_gap = 1e-4; c.freeze_min_points = 100000;
        c.support_margin_m = 0.05;
    c.active_min_hits = 2; c.verify_min_hits = 3; c.verify_span_ns = 500'000'000LL; c.active_cov_inflation = 4.0; c.ray_max_range_m = 0.0;
        c.ray_angular_resolution_rad = 0.0;
    return c; }

UnifiedFrontendMapConfig rayCfg() { UnifiedFrontendMapConfig c = wallCfg(); c.ray_max_range_m = 20.0; c.ray_angular_resolution_rad = 0.01;
        c.occlusion_margin_m = 0.25;
    c.min_pass_cos = 0.20; c.min_clear_range_m = 0.30; c.dispute_passes = 1; c.archive_passes = 2; return c; }

FrameMapCommitBatch mkBatch(const SnapshotMetadata &meta, CommitMode mode, uint64_t kf, int64_t stamp,
                            const Eigen::Isometry3d &T_W_I) { FrameMapCommitBatch b; b.mode = mode; b.base = meta; b.keyframe_id = kf;
        b.stamp_ns = stamp; b.T_W_I = T_W_I;
    b.pose_cov = Eigen::Matrix<double, 6, 6>::Identity() * 1e-4; b.pose_valid = b.extrinsic_valid = b.lidar_admitted = true; return b; }

void addPts(FrameMapCommitBatch &b, const Eigen::Isometry3d &T_W_I, const Pts &pts, uint64_t sid, bool cand,
            int64_t scan = 0) { const Eigen::Isometry3d T_I_W = T_W_I.inverse(); for (const auto &p : pts) { FrameMapCommitBatch::PointSampleI s;
        s.point_index = b.static_lidar_points.size() + b.candidate_lidar_points.size();
        s.surface_id = sid; s.point_I = T_I_W * p; s.cov_I = Eigen::Matrix3d::Identity() * 1e-4; s.scan_stamp_ns = scan;
        (cand ? b.candidate_lidar_points : b.static_lidar_points).push_back(s); }
}

std::optional<SurfacePrimitiveView> findSurf(const FrozenFrontendMapView &v, const Eigen::Vector3d &c, double tol = 0.05) {
    for (const auto &s : v.tracking_surfaces) if ((s.center_W - c).norm() <= tol) return s;
    for (const auto &s : v.pending_surfaces) if ((s.center_W - c).norm() <= tol) return s;
    return std::nullopt;
}

std::optional<SurfacePrimitiveView> findSurfById(const FrozenFrontendMapView &v, uint64_t sid) {
    const auto it = v.id_to_index.find(sid);
    if (it == v.id_to_index.end() || it->second >= v.tracking_surfaces.size()) return std::nullopt;
    const auto &s = v.tracking_surfaces[it->second];
    return s.surface_id == sid ? std::optional<SurfacePrimitiveView>(s) : std::nullopt; }

bool sameMeta(const SnapshotMetadata &a, const SnapshotMetadata &b) { return a.snapshot_id == b.snapshot_id && a.base_snapshot_id == b.base_snapshot_id &&
           a.reset_generation == b.reset_generation && a.pose_revision == b.pose_revision &&
           a.observation_watermark == b.observation_watermark && a.geometry_dependencies_hash == b.geometry_dependencies_hash &&
           a.correction_reference_keyframe_id == b.correction_reference_keyframe_id && a.calibration_revision == b.calibration_revision; }

bool spd3(const Eigen::Matrix3d &m) { if (!m.allFinite() || (m - m.transpose()).cwiseAbs().maxCoeff() > 1e-12) return false;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(m); return es.info() == Eigen::Success && es.eigenvalues().minCoeff() > 0.0; }

size_t texelIndexFor(const SurfaceTexelPatch &p, const Eigen::Vector2d &uv) { const double ou = p.local_uv_center_m.x() - 0.5 * p.grid_u * p.resolution_uv_m.x();
    const double ov = p.local_uv_center_m.y() - 0.5 * p.grid_v * p.resolution_uv_m.y();
    const int iu = std::clamp(static_cast<int>(std::floor((uv.x() - ou) / p.resolution_uv_m.x())), 0, p.grid_u - 1);
    const int iv = std::clamp(static_cast<int>(std::floor((uv.y() - ov) / p.resolution_uv_m.y())), 0, p.grid_v - 1);
    return static_cast<size_t>(iv) * static_cast<size_t>(p.grid_u) + static_cast<size_t>(iu); }

Eigen::Vector2d texelUV(const SurfaceTexelPatch &p, size_t idx) { const int iu = static_cast<int>(idx % static_cast<size_t>(p.grid_u));
    const int iv = static_cast<int>(idx / static_cast<size_t>(p.grid_u));
        return p.local_uv_center_m + Eigen::Vector2d((iu + 0.5 - 0.5 * p.grid_u) * p.resolution_uv_m.x(),
                                                 (iv + 0.5 - 0.5 * p.grid_v) * p.resolution_uv_m.y()); }

bool seedVerified(UnifiedFrontendMap &map, const std::vector<Pts> &planes, int64_t t0,
                  const std::array<Eigen::Isometry3d, 3> &poses) { for (int f = 0; f < 3; ++f) { const auto before = map.acquire_read_view();
        const CommitMode mode = before.tracking_surfaces.empty() ? CommitMode::Bootstrap : CommitMode::Tracking;
        auto b = mkBatch(before.meta, mode, static_cast<uint64_t>(f + 1), t0 + f * 300'000'000LL, poses[f]);
        for (const auto &p : planes) addPts(b, poses[f], p, 0, f < 2);
        if (!map.commit_frame_observations(b)) return false; }
    return true; }

void addReadyImu(live_control::StationaryWindow &w, int64_t stamp_ns) { const double t = static_cast<double>(stamp_ns) * 1e-9;
    for (int i = 3; i >= 0; --i) w.add(t - 0.01 * i, Eigen::Vector3d(0.0, 0.0, 9.81), Eigen::Vector3d::Zero()); }

UnifiedFrontendEstimatorConfig estCfg(int max_iterations) { UnifiedFrontendEstimatorConfig c;
    c.max_iterations = max_iterations; c.rot_converge_deg = 0.01; c.trans_converge_cm = 0.015; c.scale_l0_m = 2.0; c.chi2_gate = 9.0; c.info_threshold = 20.0;
    c.huber_delta_lidar_sigma = 3.0; c.huber_delta_visual_sigma = 3.0;
    c.exposure_estimate_en = true; c.zupt_enabled = false; c.selection_enabled = true; c.dynamic_split_enabled = true; c.visual.img_point_cov = kIntensityVariance;
    c.visual_selection.scale_l0_m = 2.0; c.visual_selection.min_grad_norm = 2.0; c.visual_selection.min_weak_score = 1e-2;
    c.visual_selection.base_budget = 8; c.visual_selection.degeneracy_extra_budget = 24; c.visual_selection.grid_cell_px = 64;
        c.visual_selection.max_per_surface = 4;
    return c; }

struct CorridorFixture { std::unique_ptr<UnifiedFrontendMap> map; FrozenFrontendMapView view; LidarFrameInput frame; CurrentImage image; };

CorridorFixture makeCorridor() { CorridorFixture f; f.map = std::make_unique<UnifiedFrontendMap>(wallCfg()); const Eigen::Isometry3d T_C_I = cameraExtrinsic();
    const Pts support = makeSupportWorldPoints(); const auto cur = makeCurrentWorldPoints(); Pts world_cur; for (const auto &cp : cur) world_cur.push_back(cp.world);
    std::vector<uint64_t> support_ids; FrozenFrontendMapView prepop; for (int fi = 0; fi < 3; ++fi) { const auto before = f.map->acquire_read_view();
        const auto T = poseX(0.2 * fi); const CommitMode mode = before.tracking_surfaces.empty() ? CommitMode::Bootstrap : CommitMode::Tracking;
        auto b = makeBaseBatch(before, mode, static_cast<uint64_t>(fi + 1), kStamp1 + fi * 1'000'000'000LL, T); if (fi == 0) addLidarPoints(b, T, support, {}, true);
        else addLidarPoints(b, T, support, support_ids, false); (void)f.map->commit_frame_observations(b); const auto after = f.map->acquire_read_view();
        if (fi == 0) support_ids = assignSupportSurfaceIds(after, support); prepop = after; }
    const auto T_W_I_ref = poseX(kRefX); const auto T_C_W_ref = T_C_I * T_W_I_ref.inverse(); const auto T_C_W_prior = T_C_I * poseX(kPriorX).inverse();
    const GrayImageView ref_gray = renderTexture(T_C_W_ref); const Eigen::Vector3d cam_ref = cameraCenterWorld(T_W_I_ref);
    const Eigen::Vector3d cam_prior = cameraCenterWorld(poseX(kPriorX)); auto ref_image = std::make_shared<ReferenceImage>();
    ref_image->camera_id = 0; ref_image->source_stamp_ns = static_cast<uint64_t>(kStamp4); ref_image->calibration_revision = 1; ref_image->T_C_I = T_C_I;
    auto &ev = ref_image->evidence; ev.keyframe_id = 4; ev.stamp_ns = kStamp4; ev.T_C_W = T_C_W_ref; ev.pose_cov = Eigen::Matrix<double, 6, 6>::Identity() * 1e-6;
    ev.fx = kFx; ev.fy = kFy; ev.cx = kCx; ev.cy = kCy; ev.exposure_a = 1.0; ev.exposure_b = 0.0; ev.intensity_sigma = kIntensitySigma; ev.image = ref_gray;
    struct PendingObs { uint64_t sid = 0, pid = 0; TexelObservation obs; }; std::vector<PendingObs> hist; for (const auto &s : prepop.tracking_surfaces) {
        const auto &tf = s.tangent_frame; if (!tf.has_valid_basis) continue;
        // +Y 墙 X∈[2.5,3.5) 两排 patch 不写历史，保留可见 h==0 首见纹素（梯度≈2–6 灰/px、投影位移≈10–14px）。
        if (s.normal_W.y() < -0.9 && s.center_W.x() > 2.6 && s.center_W.x() < 3.4) continue;
        struct TP { uint64_t pid; int gu, gv; Eigen::Vector2d cu, res; }; std::vector<TP> tps;
        if (s.texels.empty()) { const auto sh = expectedDefaultShape(s, f.map->config());
        tps.push_back({0, sh.grid, sh.grid, sh.center_uv, Eigen::Vector2d(sh.res, sh.res)});
        } else for (const auto &p : s.texels)
            tps.push_back({p->patch_id, p->grid_u, p->grid_v, p->local_uv_center_m, p->resolution_uv_m});
        for (const auto &tp : tps) for (int iv = 0; iv < tp.gv; ++iv) for (int iu = 0; iu < tp.gu; ++iu) {
            const Eigen::Vector2d uv = tp.cu + Eigen::Vector2d((iu + 0.5 - 0.5 * tp.gu) * tp.res.x(),
                                                                (iv + 0.5 - 0.5 * tp.gv) * tp.res.y());
            if (uv.x() < tf.uv_min_m.x() - 1e-6 || uv.x() > tf.uv_max_m.x() + 1e-6 || uv.y() < tf.uv_min_m.y() - 1e-6 ||
                uv.y() > tf.uv_max_m.y() + 1e-6) continue; const Eigen::Vector3d X = texelWorldPoint(s, uv); double ur = 0, vr = 0, zr = 0, up = 0, vp = 0, zp = 0;
            if (!projectPoint(T_C_W_ref, X, ur, vr, zr) || !projectPoint(T_C_W_prior, X, up, vp, zp)) continue;
            if (!insideMargin(ur, vr, 2.0) || !insideMargin(up, vp, 2.0)) continue;
        if (!grazingOk(tf.normal_W, X, cam_ref) || !grazingOk(tf.normal_W, X, cam_prior)) continue;
            double I = 0, gu = 0, gv = 0; if (!ref_gray.sample_bilinear(ur, vr, I, gu, gv) || I <= 4.0 || I >= 251.0) continue; PendingObs po;
            po.sid = s.surface_id; po.pid = tp.pid; po.obs.source = ref_image; po.obs.local_uv_m = uv; po.obs.pixel_level_zero = Eigen::Vector2d(ur, vr);
            po.obs.pyramid_level = 0; po.obs.intensity = I; po.obs.variance = kIntensityVariance; hist.push_back(po); }
    }
    auto hb = makeBaseBatch(prepop, CommitMode::Tracking, 4, kStamp4, T_W_I_ref); hb.visual_admitted = true; hb.reference_image = ref_image;
    addLidarPoints(hb, T_W_I_ref, support, support_ids, false); for (const PendingObs &po : hist) { FrameMapCommitBatch::PatchSample ps;
        ps.surface_id = po.sid; ps.patch_id = po.pid; ps.candidate_index = 0; ps.observation = po.obs; hb.observed_texels.push_back(ps); }
    (void)f.map->commit_frame_observations(hb); f.view = f.map->acquire_read_view(); const auto T_W_I_truth = poseX(kTruthX); f.frame.keyframe_id = 5;
        f.frame.stamp_ns = kStamp5;
    f.frame.calibration_revision = f.view.meta.calibration_revision; f.frame.reset_generation = f.view.meta.reset_generation; f.frame.prior = makePrior(kPriorX);
    f.frame.points_body.reserve(world_cur.size()); f.frame.measured_returns.reserve(world_cur.size()); for (const Eigen::Vector3d &pW : world_cur) { pointWithVar pw;
        pw.point_i = T_W_I_truth.linear().transpose() * (pW - T_W_I_truth.translation());
        pw.point_b = pw.point_i; pw.point_w = pw.point_i + Eigen::Vector3d(kPriorX, 0.0, 0.0); pw.cov_I = Eigen::Matrix3d::Identity() * 1e-4;
        f.frame.points_body.push_back(pw); DeskewedReturn ret; ret.scan_stamp_ns = static_cast<uint64_t>(kStamp5); ret.stamp_ns = kStamp5;
        ret.origin_I = Eigen::Vector3d::Zero(); ret.hit_I = pw.point_i; ret.valid = true; f.frame.measured_returns.push_back(ret); }
    f.image.camera_id = 0; f.image.source_stamp_ns = static_cast<uint64_t>(kStamp5); f.image.stamp_ns = kStamp5; f.image.T_C_I = T_C_I;
    f.image.fx = kFx; f.image.fy = kFy; f.image.cx = kCx; f.image.cy = kCy;
        f.image.rectified_gray = grayToCv8U(renderTexture(T_C_I * T_W_I_truth.inverse())); return f; }

struct RoomFixture { std::unique_ptr<UnifiedFrontendMap> map; FrozenFrontendMapView view; LidarFrameInput frame; Eigen::Isometry3d truth; };

RoomFixture makeRoom() { RoomFixture f; UnifiedFrontendMapConfig cfg = wallCfg(); cfg.voxel_size_m = 1.0; f.map = std::make_unique<UnifiedFrontendMap>(cfg);
    const Pts floor = gridPts({0.5, 0.5, 0.0}, Ex, Ey, 7, 7, 0.12, 0.12); const Pts wall_y = gridPts({0.5, -0.9, 0.5}, Ex, Ez, 7, 7, 0.12, 0.12);
    const Pts wall_x = gridPts({-0.9, 0.5, 0.5}, Ey, Ez, 7, 7, 0.12, 0.12); const std::vector<Pts> planes = {floor, wall_y, wall_x};
    const std::array<Eigen::Isometry3d, 3> poses = {mkPose(), mkPose({0.08, 0.0, 0.0}), mkPose({0.16, 0.0, 0.0})};
        seedVerified(*f.map, planes, 1'000'000'000LL, poses);
    f.view = f.map->acquire_read_view(); f.truth = poses[2]; f.frame.keyframe_id = 10; f.frame.stamp_ns = 4'000'000'000LL;
    f.frame.calibration_revision = f.view.meta.calibration_revision; f.frame.reset_generation = f.view.meta.reset_generation; f.frame.prior = priorAt(f.truth);
    f.frame.control_allows_stationary = false; const Eigen::Isometry3d T_I_W = f.truth.inverse(); for (const auto &plane : planes) for (const auto &pW : plane) {
        pointWithVar pw; pw.point_i = T_I_W * pW; pw.point_b = pw.point_i; pw.point_w = pW; pw.cov_I = Eigen::Matrix3d::Identity() * 1e-4;
        f.frame.points_body.push_back(pw); }
    return f; }
// 单点共享截距有闭式解，可区分名义尾区、偏移后内区和偏移后仍在尾区三种情况。
void test_profiled_huber(Report &rep) {
    const auto cfg = estCfg(8);
    FrozenFrontendMapView view;
    view.tracking_surfaces.resize(1);
    auto &plane = view.tracking_surfaces.front();
    plane.surface_id = 17;
    plane.normal_W = Ez;
    plane.center_W = 2.0 * Ez;
    plane.state = LifecycleState::Active;
    plane.tracking_variance_scale = 4.0;
    plane.sigma_pi.setZero();
    plane.sigma_pi(2, 2) = 4e-4;
    view.id_to_index.emplace(17, 0);
    LidarFrameInput frame;
    frame.prior = priorAt(mkPose());
    frame.points_body.resize(1);
    auto &pt = frame.points_body.front();
    pt.cov_I.setZero();
    VerifiedSurfaceLidarGroup group;
    group.surface_id = 17;
    group.point_indices = {0};
    for (const double r : {0.08, -0.6}) {
        pt.point_i = (2.0 + r) * Ez;
        const auto inputs = build_joint_surfaces(nullptr, view, frame, {group}, {}, frame.prior, cfg);
        const auto sys = assemble_joint_system(frame.prior, frame.prior, inputs);
        const double cost = evaluate_joint_nonlinear_cost(frame.prior, frame.prior, frame.points_body,
                                                          inputs, nullptr, nullptr, cfg, false, 0.02);
        const double grad = std::clamp(r / 0.0017, -300.0, 300.0);
        const double expected = grad * r - 0.5 * 0.0017 * grad * grad;
        rep.expect(sys.valid && std::abs(sys.g(5) - grad) < 1e-10, "共享截距解析梯度", sys.g(5), grad);
        rep.expect(std::abs(cost - expected) < 1e-11, "共享截距解析代价", cost, expected);
    }

    // 各向异性激光、共享视觉、曝光和先验同时变化，固定一次切点后对完整状态做中心差分。
    const StatesGroup x = priorAt(mkPose({0.01, -0.02, 0.015}, Ey, 0.03));
    frame.prior.cov.setIdentity();
    frame.points_body.resize(4);
    group.point_indices = {0, 1, 2, 3};
    for (size_t k = 0; k < 4; ++k) {
        auto &point = frame.points_body[k];
        point.point_i = Eigen::Vector3d(0.25 * k, k % 2 ? -0.2 : 0.3, k == 1 ? 1.8 : 2.09);
        point.cov_I = Eigen::Vector3d(0.05, 0.002, 0.0001).asDiagonal();
    }
    CurrentImage image;
    image.fx = image.fy = 40.0;
    image.cx = 24.4;
    image.cy = 23.2;
    cv::Mat gray(48, 48, CV_8UC1);
    for (int y = 0; y < gray.rows; ++y)
        for (int u = 0; u < gray.cols; ++u) gray.at<uchar>(y, u) = 10 + 2 * u + y;
    const auto pyramid = build_image_pyramid(gray);
    for (int rank = 0; rank <= 3; ++rank) {
        plane.sigma_pi = Eigen::Vector3d(rank >= 3 ? 1e-3 : 0.0, rank >= 2 ? 2e-3 : 0.0,
                                          rank >= 1 ? 4e-4 : 0.0).asDiagonal();
        VisualRowContext ctx;
        ctx.plane = make_surface_plane(plane);
        ctx.point_W = {0.39, 0.24, 2.0};
        ctx.fx = image.fx;
        ctx.fy = image.fy;
        ctx.cx = image.cx;
        ctx.cy = image.cy;
        ctx.pyramid = &pyramid;
        ctx.c_mean = 84.0;
        const auto v = evaluate_visual_row(x, ctx);
        VisualRowBlock row;
        row.has_context = true;
        row.surface_id = plane.surface_id;
        row.point_W = ctx.point_W;
        row.c_mean = ctx.c_mean;
        row.h = 0.5;
        row.weight = row.w_eff = effective_visual_weight(row.h, x.inv_expo_time, row.sigma_I).w_eff;
        row.residual = v.residual;
        row.J_state = v.J_state;
        row.J_plane = v.J_plane;
        const auto inputs = build_joint_surfaces(nullptr, view, frame, {group}, {row}, x, cfg);
        const auto sys = assemble_joint_system(x, frame.prior, inputs, true);
        rep.expect(v.valid && sys.valid && sys.surfaces.size() == 1 && sys.surfaces[0].has_visual &&
                   sys.surfaces[0].has_lidar, "共面激光与视觉必须合并");
        const auto cost = [&](const Vec19 &d) {
            return evaluate_joint_nonlinear_cost(apply_state_delta(x, d), frame.prior, frame.points_body,
                                                  inputs, &image, &pyramid, cfg, true, 0.02);
        };
        Vec19 numeric;
        for (int col = 0; col < 19; ++col) {
            const Vec19 d = 1e-6 * Vec19::Unit(col);
            numeric(col) = (cost(d) - cost(-d)) / 2e-6;
        }
        const double err = (numeric - sys.g).cwiseAbs().maxCoeff();
        rep.expect(numeric.allFinite() && err < 1e-6, "固定切点的边缘化梯度与中心差分一致", err, 1e-6);
    }
}

// 固定点面子集在终态只可剔除，不可用新过门的点补位。候选、定位与写图分开对拍。
void test_final_associations(Report &rep) {
    RoomFixture f = makeRoom();
    f.frame.prior.pos_end += Eigen::Vector3d(0.003, -0.002, 0.004);
    const auto cfg = estCfg(8);
    UnifiedFrontendEstimator estimator(cfg);
    LiveSurfaceFrame live;
    live.prepare(nullptr, f.frame.stamp_ns);
    const auto result = estimator.estimate_frame(f.view, f.frame, nullptr, live);
    rep.expect(result.converged && result.selected_lidar_points > 0, "三面房间必须收敛");
    FrameEstimationResult diag;
    const auto &x = result.final_state;
    const auto groups = estimator.verify_and_associate_geometry(f.view, f.frame, x, live, diag);
    const auto all = estimator.compress_moments_and_select_lidar(f.view, f.frame, groups, x);
    rep.expect((result.lidar_diag.H_candidate - all.diag.H_candidate).norm() < 1e-9 &&
               std::abs(diag.mean_nis - result.mean_nis) < 1e-13, "终态候选谱和创新一致");
    const Mat19 posterior = x.cov.llt().solve(Mat19::Identity());
    const Mat19 prior = prior_normal_equations(f.frame.prior, x).Lambda0;
    rep.expect(((posterior - prior).topLeftCorner<6, 6>() - result.lidar_diag.H_selected).norm() < 1e-7,
               "终态纯激光选中信息与后验一致");
    std::vector<uint64_t> owners(f.frame.points_body.size(), 0);
    for (const auto &g : groups) {
        for (size_t i : g.point_indices) owners[i] = g.surface_id;
    }
    bool same = result.commit_batch.static_lidar_points.size() == diag.verified_points;
    for (const auto &pt : result.commit_batch.static_lidar_points) {
        same = same && pt.surface_id != 0 && owners[pt.point_index] == pt.surface_id;
    }
    rep.expect(same, "写图所有静态点均须通过终态门控且归属一致");
    rep.expect(groups.size() >= 2 && groups[0].point_indices.size() >= 3, "点集收缩夹具有效");
    if (groups.size() < 2 || groups[0].point_indices.size() < 3) return;
    auto active = std::vector<VerifiedSurfaceLidarGroup>{groups[0]};
    active[0].point_indices.pop_back();
    const auto kept = active[0].point_indices;
    const auto expected = assemble_joint_system(
        x, f.frame.prior, build_joint_surfaces(nullptr, f.view, f.frame, active, {}, x, cfg));
    active[0].point_indices.push_back(groups[1].point_indices.front());
    std::sort(active[0].point_indices.begin(), active[0].point_indices.end());
    const auto sel = select_associated_lidar(nullptr, f.view, f.frame, groups, x, cfg, active, true);
    rep.expect(active.size() == 1 && active[0].point_indices == kept &&
               sel.diag.selected_indices == std::vector<size_t>{0}, "错面点被剔除且新入围点不补位");
    rep.expect(expected.valid && (sel.diag.H_candidate - all.diag.H_candidate).norm() < 1e-9 &&
               ((expected.H - prior).topLeftCorner<6, 6>() - sel.diag.H_selected).norm() < 1e-8,
               "候选用全量门控点，定位用求交后重算的矩");
    active.clear();
    const auto empty = select_associated_lidar(nullptr, f.view, f.frame, groups, x, cfg, active, true);
    rep.expect(active.empty() && empty.diag.H_selected.isZero() &&
               (empty.diag.H_candidate - all.diag.H_candidate).norm() < 1e-9,
               "抛光时原子集全部失效也不能重启贪心补位");
}

void test_p0_1(Report &rep) { CorridorFixture f = makeCorridor(); LiveSurfaceFrame live; live.prepare(nullptr, f.frame.stamp_ns);
    const FrameEstimationResult r4 = UnifiedFrontendEstimator(estCfg(4)).estimate_frame(f.view, f.frame, &f.image, live);
    rep.expect(!r4.converged && !r4.state_valid && r4.commit_batch.mode == CommitMode::Reject, "P0-1 max_iterations=4 必须 Reject/未收敛");
    rep.expect((r4.final_state.pos_end - f.frame.prior.pos_end).norm() < 1e-12 && !r4.commit_batch.pose_valid,
               "P0-1 拒绝时 final_state=prior 且 pose_valid=false");
    const FrameEstimationResult r12 = UnifiedFrontendEstimator(estCfg(12)).estimate_frame(f.view, f.frame, &f.image, live);
    rep.expect(r12.converged && r12.state_valid && r12.commit_batch.mode == CommitMode::Tracking, "P0-1 max_iterations=12 仍严格收敛");
    rep.expect(std::abs(r12.final_state.pos_end.x() - kTruthX) < 0.03, "P0-1 正常收敛 X 误差<0.03m", r12.final_state.pos_end.x(), kTruthX);
        const StatesGroup x0 = makePrior(0.0);
    const Mat19 A = Mat19::Identity(); Vec19 g = Vec19::Zero(), d = Vec19::Zero(); double lam = 1e-4, alpha = 0.0; g(3) = -0.1;
    const NonlinearCostFunctor c_rej = [](const StatesGroup &s) { return 1e6 * s.pos_end.squaredNorm(); };
    rep.expect(!compute_lm_step_with_cost(A, g, x0, c_rej, lam, d, alpha) && lam > 1e-4, "P0-1 真实代价上升步必须拒绝并放大 lambda", lam, 1e-4);
    const NonlinearCostFunctor c_norm = [](const StatesGroup &s) { const double p = s.pos_end.x(); return 0.5 * (p - 1.0) * (p - 1.0); };
    g(3) = -1.0; lam = 1e-4; alpha = 0.0; d.setZero(); const bool ok1 = compute_lm_step_with_cost(A, g, x0, c_norm, lam, d, alpha);
    rep.expect(ok1 && c_norm(apply_state_delta(x0, d)) <= c_norm(x0) + 1e-12 && d(3) > 0.5, "P0-1 正常下降步被接受且代价不升", d(3), 0.5);
    const NonlinearCostFunctor c_back = [](const StatesGroup &s) { const double p = s.pos_end.x(); return 0.5 * (p - 1.0) * (p - 1.0) + 500.0 * p * p * p * p; };
    const double e0 = c_back(x0); lam = 1e-4; alpha = 0.0; d.setZero(); const bool ok2 = compute_lm_step_with_cost(A, g, x0, c_back, lam, d, alpha);
    rep.expect(ok2 && c_back(apply_state_delta(x0, d)) < e0 && alpha < 1.0 && alpha >= 1.0 / 4096.0, "P0-1 回溯后接受且代价下降", alpha, 1.0);
    { std::vector<pointWithVar> pts(1); pts[0].point_i = {2.5, 0.0, 0.0}; pts[0].point_b = pts[0].point_i;
      pts[0].cov_I = Eigen::Matrix3d::Identity() * 1e-4; NonlinearCostSurface surf; surf.plane.surface_id = 1;
      surf.plane.anchor = {2.0, 0.0, 0.0}; surf.plane.center = {2.0, 0.0, 0.0}; surf.plane.normal = Ex;
      surf.plane.e1 = Ey; surf.plane.e2 = Ez; surf.plane.sigma_pi_eff = Eigen::Matrix3d::Identity() * 1e-4;
      surf.point_indices = {0}; const UnifiedFrontendEstimatorConfig ecfg = estCfg(12);
      const double ch0 = estimator_internal::evaluate_joint_nonlinear_cost(x0, x0, pts, {surf}, nullptr, nullptr, ecfg, false, 0.02);
      const StatesGroup x1 = apply_state_delta(x0, []() { Vec19 s = Vec19::Zero(); s(3) = -0.02; return s; }());
      const double ch1 = estimator_internal::evaluate_joint_nonlinear_cost(x1, x0, pts, {surf}, nullptr, nullptr, ecfg, false, 0.02);
      rep.expect(std::isfinite(ch0) && std::isfinite(ch1) && ch1 < ch0, "P0-1 外点 C1 Huber 代价沿下降步严格减小", ch1, ch0); } }

void test_p0_2(Report &rep) { CorridorFixture f = makeCorridor(); LidarFrameInput fr = f.frame; fr.prior.vel_end = Eigen::Vector3d(0.5, 0.0, 0.0);
    fr.control_allows_stationary = true; live_control::Command cmd; cmd.stamp_s = 5.0; cmd.receipt_s = 5.0; cmd.body = Eigen::Vector3d::Zero();
        cmd.zero_since_s = 4.8;
    fr.command = cmd; addReadyImu(fr.imu_window, kStamp5); CurrentImage blank = f.image; blank.rectified_gray = cv::Mat(kImgH, kImgW, CV_8UC1, cv::Scalar(128));
    LiveSurfaceFrame live; live.prepare(nullptr, fr.stamp_ns); UnifiedFrontendEstimatorConfig zcfg = estCfg(12); zcfg.zupt_enabled = true;
        UnifiedFrontendEstimator zc(zcfg);
    FrameEstimationResult rc; for (int i = 0; i < 3; ++i) { rc = zc.estimate_frame(f.view, fr, &blank, live);
        rep.expect(!rc.used_zupt && rc.velocity_uncertain, "P0-2 匀速走廊+纯灰图不得触发 ZUPT 且须 velocity_uncertain"); }
    rep.expect(rc.converged && rc.state_valid && !rc.used_visual, "P0-2 纯灰退化帧可收敛且无有效视觉行");
    rep.expect(std::abs(rc.final_state.vel_end.x() - 0.5) < 1e-6, "P0-2 匀速 0.5 m/s 必须保持", rc.final_state.vel_end.x(), 0.5); RoomFixture room = makeRoom();
    rep.expect(room.view.tracking_surfaces.size() >= 3, "P0-2 房间夹具建成");
        auto roomFrame = [&](int64_t stamp, bool ready, bool partial) { LidarFrameInput fr2 = room.frame;
        fr2.stamp_ns = stamp; fr2.prior = priorAt(room.truth, Eigen::Vector3d(0.5, 0.0, 0.0)); fr2.control_allows_stationary = true; live_control::Command c2;
        c2.stamp_s = static_cast<double>(stamp) * 1e-9; c2.receipt_s = c2.stamp_s; c2.body = Eigen::Vector3d::Zero();
        c2.zero_since_s = c2.stamp_s - 0.2; fr2.command = c2;
        if (ready) addReadyImu(fr2.imu_window, stamp);
        else if (partial) { const double t = static_cast<double>(stamp) * 1e-9;
        fr2.imu_window.add(t - 0.01, Eigen::Vector3d(0.0, 0.0, 9.81), Eigen::Vector3d::Zero());
            fr2.imu_window.add(t, Eigen::Vector3d(0.0, 0.0, 9.81), Eigen::Vector3d::Zero()); }
        return fr2; };
    LiveSurfaceFrame rlive; rlive.prepare(nullptr, 4'000'000'000LL); for (int mode = 0; mode < 2; ++mode) { UnifiedFrontendEstimator z(zcfg);
        const auto rf = roomFrame(4'000'000'000LL, false, mode == 1); const auto res = z.estimate_frame(room.view, rf, nullptr, rlive);
        rep.expect(res.converged && res.state_valid, "P0-2 IMU 未就绪帧仍可完成估计");
        rep.expect(!res.used_zupt && res.velocity_uncertain, "P0-2 IMU 未 ready/空窗口必须阻止 ZUPT 并标记 uncertain");
        rep.expect(std::abs(res.final_state.vel_end.x() - 0.5) < 1e-6, "P0-2 未 ready 时速度保持先验 0.5", res.final_state.vel_end.x(), 0.5); }
    { UnifiedFrontendEstimator z(zcfg); const auto rf = roomFrame(4'000'000'000LL, true, false); FrameEstimationResult rr;
        for (int i = 0; i < 3; ++i) rr = z.estimate_frame(room.view, rf, nullptr, rlive); rep.expect(rr.used_zupt, "P0-2 就绪窗口第 3 帧应触发 ZUPT（对照）");
        rep.expect(rr.final_state.vel_end.x() < 0.48, "P0-2 ZUPT 触发后速度被拉向零", rr.final_state.vel_end.x(), 0.5); }
    for (int mode = 0; mode < 6; ++mode) {
        auto cfg = zcfg;
        if (mode == 2) cfg.max_selected_surfaces = 1;
        UnifiedFrontendEstimator z(cfg);
        for (int k = 0; k < (mode == 0 ? 3 : 4); ++k) {
            auto rf = roomFrame(4'000'000'000LL + 100'000'000LL * k, mode != 1 || k != 2, false);
            if (mode == 0 && k < 2) rf.control_allows_stationary = false;
            if (k == 2 && mode == 3) rf.command.reset();
            if (k == 2 && mode == 4) rf.command->body.x() = 0.001;
            if (k == 2 && mode == 5) rf.command->stamp_s -= 0.3;
            const auto r = z.estimate_frame(room.view, rf, nullptr, rlive);
            rep.expect(r.converged && !r.used_zupt && std::abs(r.final_state.vel_end.x() - 0.5) < 1e-6,
                       "P0-2 证据中断不得沿用旧滞回 #" + std::to_string(mode));
            if (mode == 2) rep.expect(r.velocity_uncertain && r.lidar_diag.weak_basis_U_w.cols() == 3 &&
                r.lidar_diag.status == ObservabilityStatus::SelectionCoverageDeficit, "P0-2 单面覆盖不足不可锁零速");
        }
    }
    { UnifiedFrontendEstimatorConfig acfg = zcfg; acfg.max_selected_surfaces = 0; acfg.max_selected_lidar_pts = 0; UnifiedFrontendEstimator z(acfg);
        auto rf = roomFrame(4'000'000'000LL, true, false); rf.prior.vel_end = Eigen::Vector3d::Zero(); for (int i = 0; i < 4; ++i) {
            const auto res = z.estimate_frame(room.view, rf, nullptr, rlive);
            rep.expect(!res.converged && !res.state_valid && res.commit_batch.mode == CommitMode::Reject && res.selected_lidar_points == 0,
                       "P0-2 0 LiDAR+0 Visual 不得靠 ZUPT 通过有效观测"); }
    }
}

void test_p0_3(Report &rep) { const Pts wall = gridPts({2.25, 0.25, 0.25}, Ey, Ez, 5, 5, 0.1, 0.1); const Eigen::Vector3d wc(2.25, 0.25, 0.25);
    const Eigen::Isometry3d kf1_rev = mkPose({0.09, 0.0, 0.0}); auto makeDelta = [&](const SnapshotMetadata &m) { BackendDeltaProposal d;
        d.base_snapshot_id = m.snapshot_id; d.reset_generation = m.reset_generation; d.base_observation_watermark = m.observation_watermark;
        d.correction_reference_keyframe_id = 1; d.calibration_revision = m.calibration_revision; d.updated_keyframe_poses[1] = kf1_rev; return d; };
    UnifiedFrontendMap map(wallCfg()); std::vector<FrameMapCommitBatch> frames; uint64_t wall_id = 0; for (int i = 0; i < 9; ++i) {
        const auto before = map.acquire_read_view(); const auto T = mkPose({0.1 * i, 0.0, 0.0});
        auto b = mkBatch(before.meta, i < 2 ? CommitMode::Bootstrap : CommitMode::Tracking,
                         static_cast<uint64_t>(i + 1), 1'000'000'000LL + i * 300'000'000LL, T); addPts(b, T, wall, i == 0 ? 0 : wall_id, i == 0, b.stamp_ns);
        rep.expect(map.commit_frame_observations(b), "P0-3 9 帧墙提交 #" + std::to_string(i + 1)); if (i == 0) { const auto s = findSurf(map.acquire_read_view(), wc);
            rep.expect(s.has_value(), "P0-3 首帧建面"); if (s) wall_id = s->surface_id; }
        frames.push_back(std::move(b)); }
    const FrozenFrontendMapView v0 = map.acquire_read_view(); const SnapshotMetadata v0_meta = v0.meta; const auto w0 = findSurf(v0, wc);
    rep.expect(w0 && w0->state == LifecycleState::Verified && w0->capture_count == 9 && w0->point_count == 225 &&
                   std::abs(w0->center_W.x() - 2.25) < 1e-9,
               "P0-3 9 帧后墙 Verified/capture=9/point=225/质心=2.25", w0 ? w0->center_W.x() : 0.0, 2.25);
        const SurfacePrimitiveView v0_wall = w0 ? *w0 : SurfacePrimitiveView{};
    for (int mode = 0; mode < 2; ++mode) { auto d = makeDelta(v0.meta); if (mode == 0) d.base_observation_watermark = 999999;
        else d.correction_reference_keyframe_id = 98765;
        const auto res = map.apply_backend_delta(d); const auto v = map.acquire_read_view(); const auto s = findSurf(v, wc);
        rep.expect(!res.committed && sameMeta(v.meta, v0_meta) && map.lifecycle_summary().keyframes == 9 && s &&
                       std::abs(s->center_W.x() - 2.25) < 1e-9 && s->capture_count == 9 && s->point_count == 225,
                   mode == 0 ? "P0-3c watermark=999999 原子拒绝且状态不变" : "P0-3c 未知参考帧 98765 原子拒绝且状态不变"); }
    const auto rd = map.apply_backend_delta(makeDelta(v0.meta));
        rep.expect(rd.committed && rd.new_snapshot_id == v0_meta.snapshot_id + 1, "P0-3a 合法 delta 提交且快照号+1");
    const FrozenFrontendMapView vd = map.acquire_read_view();
        rep.expect(vd.meta.base_snapshot_id == v0_meta.snapshot_id && vd.meta.correction_reference_keyframe_id == 1 &&
                   vd.meta.pose_revision == v0_meta.pose_revision + 1,
               "P0-3a delta 元数据来源正确"); const auto wd = findSurf(vd, {2.26, 0.25, 0.25}, 0.05);
    rep.expect(wd && std::abs(wd->center_W.x() - 2.26) < 1e-9, "P0-3a KF#1 +0.09m 后面质心=2.26", wd ? wd->center_W.x() : 0.0, 2.26);
        UnifiedFrontendMap fresh(wallCfg());
    for (size_t k = 0; k < frames.size(); ++k) { auto fb = frames[k]; fb.base = fresh.current_metadata(); if (k == 0) fb.T_W_I = kf1_rev;
        rep.expect(fresh.commit_frame_observations(fb), "P0-3a 从头重建提交 #" + std::to_string(k + 1)); }
    const auto wf = findSurf(fresh.acquire_read_view(), {2.26, 0.25, 0.25}, 0.05);
    rep.expect(wf && wd && (wf->center_W - wd->center_W).norm() < 1e-9, "P0-3a delta 质心与从头重建一致(<1e-9)");
    rep.expect(wf && wd && (wf->sigma_pi - wd->sigma_pi).cwiseAbs().maxCoeff() < 1e-12 && std::abs(wf->normal_W.x() - wd->normal_W.x()) < 1e-9 &&
                   wf->point_count == wd->point_count && wf->capture_count == wd->capture_count,
               "P0-3a delta 后协方差/法向/计数与从头重建一致");
    rep.expect(sameMeta(v0.meta, v0_meta) && (v0_wall.center_W - wc).norm() < 1e-12 && v0_wall.capture_count == 9 && v0_wall.point_count == 225,
               "P0-3e COW 旧视图 meta/几何在 delta 后不变"); map.trigger_reset(); const SnapshotMetadata mr = map.current_metadata(); const auto vr = map.acquire_read_view();
    rep.expect(mr.correction_reference_keyframe_id == 0 && mr.reset_generation == v0_meta.reset_generation + 1 && mr.base_snapshot_id == 0 &&
                   mr.observation_watermark == 0 && vr.tracking_surfaces.empty() && vr.pending_surfaces.empty() && map.lifecycle_summary().keyframes == 0,
               "P0-3d reset 清 correction_reference_keyframe_id/元数据/视图/关键帧");
        rep.expect(!map.apply_backend_delta(makeDelta(v0.meta)).committed, "P0-3d reset 后旧代 delta 被拒");
    auto bnew = mkBatch(mr, CommitMode::Bootstrap, 1, 10'000'000'000LL, mkPose()); addPts(bnew, mkPose(), wall, 0, true, bnew.stamp_ns);
    rep.expect(map.commit_frame_observations(bnew), "P0-3d reset 后新代提交成功"); const SnapshotMetadata mnew = map.current_metadata(); BackendDeltaProposal dn;
    dn.base_snapshot_id = mnew.snapshot_id; dn.reset_generation = mnew.reset_generation; dn.base_observation_watermark = mnew.observation_watermark;
    dn.correction_reference_keyframe_id = 1; dn.calibration_revision = mnew.calibration_revision; dn.updated_keyframe_poses[1] = mkPose({0.05, 0.0, 0.0});
    rep.expect(map.apply_backend_delta(dn).committed, "P0-3d reset 后新代 delta 正常提交"); const auto wn = findSurf(map.acquire_read_view(), {2.30, 0.25, 0.25}, 0.05);
    rep.expect(wn && std::abs(wn->center_W.x() - 2.30) < 1e-9 && sameMeta(v0.meta, v0_meta) && (v0_wall.center_W - wc).norm() < 1e-12,
               "P0-3d 新代 delta 生效且 COW 旧视图跨 reset 不变", wn ? wn->center_W.x() : 0.0, 2.30);
    // (b) 截断 log-odds 重放：5 次命中截断 3.5，再两次独立穿空 -> 1.10 并归档。
    UnifiedFrontendMap rmap(rayCfg()); const Pts w1 = gridPts({2.25, 0.25, 0.25}, Ey, Ez, 5, 5, 0.1, 0.1);
        const Pts w2 = gridPts({4.25, 0.25, 0.25}, Ey, Ez, 5, 5, 0.1, 0.1);
    std::vector<FrameMapCommitBatch> rframes; for (int i = 0; i < 5; ++i) { const auto T = mkPose({0.08 * i, 0.0, 0.0});
        auto b = mkBatch(rmap.current_metadata(), i < 2 ? CommitMode::Bootstrap : CommitMode::Tracking,
                         static_cast<uint64_t>(i + 1), 1'000'060'000LL + i * 300'000'000LL, T);
        addPts(b, T, w1, 0, i == 0, b.stamp_ns); addPts(b, T, w2, 0, i == 0, b.stamp_ns);
        rep.expect(rmap.commit_frame_observations(b), "P0-3b 命中帧提交 #" + std::to_string(i + 1)); rframes.push_back(std::move(b)); }
    const auto s1v = findSurf(rmap.acquire_read_view(), {2.25, 0.25, 0.25}); const uint64_t sid1 = s1v ? s1v->surface_id : 0;
    rep.expect(sid1 != 0 && s1v && std::abs(s1v->occupancy_log_odds - 3.5) < 1e-12, "P0-3b 5 次命中后 log_odds 截断 3.5"); for (int k = 0; k < 2; ++k) {
        const int64_t st = 3'000'060'000LL + k * 300'000'000LL; const auto T = mkPose({0.2 * k, 0.25, 0.25});
        auto b = mkBatch(rmap.current_metadata(), CommitMode::Tracking, static_cast<uint64_t>(6 + k), st, T); addPts(b, T, w2, 0, false, st); DeskewedReturn ret;
        ret.scan_stamp_ns = static_cast<uint64_t>(st); ret.stamp_ns = st; ret.origin_I = Eigen::Vector3d::Zero();
        ret.hit_I = T.inverse() * Eigen::Vector3d(8.0, 0.25, 0.25); ret.valid = true; b.measured_returns.push_back(ret);
        FrameMapCommitBatch::RayAssociation ra; ra.return_index = 0; ra.surface_id = sid1; ra.is_hit = false; b.rays.push_back(ra);
        rep.expect(rmap.commit_frame_observations(b), "P0-3b 穿空帧提交 #" + std::to_string(k + 1)); rframes.push_back(std::move(b)); }
    const auto s1b = findSurf(rmap.acquire_read_view(), {2.25, 0.25, 0.25});
        rep.expect(s1b && s1b->state == LifecycleState::Archived && s1b->independent_passes == 2 &&
                   std::abs(s1b->occupancy_log_odds - 1.10) < 1e-9,
               "P0-3b 截断并两次穿空后 log_odds=1.10 且归档", s1b ? s1b->occupancy_log_odds : 0.0, 1.10); const auto mpre = rmap.current_metadata(); BackendDeltaProposal rd2;
    rd2.base_snapshot_id = mpre.snapshot_id; rd2.reset_generation = mpre.reset_generation; rd2.base_observation_watermark = mpre.observation_watermark;
    rd2.correction_reference_keyframe_id = 1; rd2.calibration_revision = mpre.calibration_revision; rd2.updated_keyframe_poses[1] = mkPose({0.05, 0.0, 0.0});
    rep.expect(rmap.apply_backend_delta(rd2).committed, "P0-3b delta 提交成功"); const auto s1d = findSurf(rmap.acquire_read_view(), {2.26, 0.25, 0.25}, 0.05);
    rep.expect(s1d && s1d->state == LifecycleState::Archived && s1d->independent_passes == 2 && std::abs(s1d->occupancy_log_odds - 1.10) < 1e-9,
               "P0-3b delta 重放 log_odds 保持 1.10 且仍归档", s1d ? s1d->occupancy_log_odds : 0.0, 1.10); UnifiedFrontendMap rfresh(rayCfg());
    for (size_t k = 0; k < rframes.size(); ++k) { auto fb = rframes[k]; fb.base = rfresh.current_metadata(); if (k == 0) fb.T_W_I = mkPose({0.05, 0.0, 0.0});
        rep.expect(rfresh.commit_frame_observations(fb), "P0-3b 重建提交 #" + std::to_string(k + 1)); }
    const auto s1f = findSurf(rfresh.acquire_read_view(), {2.26, 0.25, 0.25}, 0.05);
    rep.expect(s1f && s1d && std::abs(s1f->occupancy_log_odds - s1d->occupancy_log_odds) < 1e-12 && s1f->state == s1d->state &&
                   s1f->independent_passes == s1d->independent_passes && (s1f->center_W - s1d->center_W).norm() < 1e-9,
               "P0-3b delta 重放与从头重建等价"); }

// P0-3e：参考图 T_C_W 随 KF 修订重算，纹素补丁 COW 使旧视图不变。
void test_p0_3e(Report &rep) { const Eigen::Isometry3d T_C_I = cameraExtrinsic();
    const Eigen::Isometry3d T1 = mkPose(), T2 = mkPose({0.08, 0.0, 0.0}), T3 = mkPose({0.16, 0.0, 0.0});
        const Pts wall = gridPts({2.0, 0.25, 0.25}, Ey, Ez, 5, 5, 0.1, 0.1);
    auto makeRef = [&](uint64_t kf, int64_t stamp, const Eigen::Isometry3d &T) { auto img = std::make_shared<ReferenceImage>();
        img->camera_id = 0; img->source_stamp_ns = static_cast<uint64_t>(stamp); img->calibration_revision = 1; img->T_C_I = T_C_I; auto &e = img->evidence;
        e.keyframe_id = kf; e.stamp_ns = stamp; e.T_C_W = T_C_I * T.inverse(); e.pose_cov = Eigen::Matrix<double, 6, 6>::Identity() * 1e-6;
        e.fx = kFx; e.fy = kFy; e.cx = kCx; e.cy = kCy; e.exposure_a = 1.0; e.exposure_b = 0.0; e.intensity_sigma = kIntensitySigma;
        e.image.width = 8; e.image.height = 8; e.image.intensities.assign(64, 128.0f); return img; };
    auto makePs = [](uint64_t sid, uint64_t pid, const std::shared_ptr<const ReferenceImage> &ref, double I) { FrameMapCommitBatch::PatchSample ps;
        ps.surface_id = sid; ps.patch_id = pid; ps.observation.source = ref;
        ps.observation.local_uv_m = Eigen::Vector2d::Zero(); ps.observation.pixel_level_zero = Eigen::Vector2d(320.0, 240.0);
        ps.observation.pyramid_level = 0; ps.observation.intensity = I; ps.observation.variance = 100.0; return ps; };
    UnifiedFrontendMap map(wallCfg()); auto ref1 = makeRef(1, 1'000'000'000LL, T1);
        auto b1 = mkBatch(map.current_metadata(), CommitMode::Bootstrap, 1, 1'000'000'000LL, T1);
    addPts(b1, T1, wall, 0, true, b1.stamp_ns); b1.reference_image = ref1; rep.expect(map.commit_frame_observations(b1), "P0-3e KF1 提交");
    const auto s1 = findSurf(map.acquire_read_view(), {2.0, 0.25, 0.25}); rep.expect(s1.has_value(), "P0-3e KF1 建面"); const uint64_t sid = s1 ? s1->surface_id : 0;
    auto ref2 = makeRef(2, 1'300'000'000LL, T2); auto b2 = mkBatch(map.current_metadata(), CommitMode::Bootstrap, 2, 1'300'000'000LL, T2);
    addPts(b2, T2, wall, sid, false, b2.stamp_ns); b2.visual_admitted = true; b2.reference_image = ref2; b2.observed_texels.push_back(makePs(sid, 0, ref2, 100.0));
    rep.expect(map.commit_frame_observations(b2), "P0-3e KF2 提交"); const FrozenFrontendMapView v2 = map.acquire_read_view(); const auto s2 = findSurfById(v2, sid);
    rep.expect(s2 && !s2->texels.empty(), "P0-3e KF2 建默认 patch"); if (!s2 || s2->texels.empty()) return; const uint64_t pid = s2->texels.front()->patch_id;
    size_t tidx = s2->texels.front()->texels.size(); for (size_t i = 0; i < tidx; ++i) if (!s2->texels.front()->texels[i].views.empty()) { tidx = i; break; }
    rep.expect(tidx < s2->texels.front()->texels.size(), "P0-3e 找到已写纹素"); if (tidx >= s2->texels.front()->texels.size()) return;
        const auto old_cw = T_C_I * T2.inverse();
    auto texelOf = [&](const FrozenFrontendMapView &v) -> std::optional<SurfaceTexelPatch::Texel> {
        const auto s = findSurfById(v, sid);
        if (!s) return std::nullopt;
        const auto p = findPatch(*s, pid);
        return (p && tidx < p->texels.size()) ? std::optional<SurfaceTexelPatch::Texel>(p->texels[tidx]) : std::nullopt; };
    const auto t2 = texelOf(v2); rep.expect(t2 && t2->views.size() == 1 && t2->views[0].source && t2->views[0].source->evidence.keyframe_id == 2 &&
                   (t2->views[0].source->evidence.T_C_W.matrix() - old_cw.matrix()).cwiseAbs().maxCoeff() < 1e-9,
               "P0-3e KF2 参考图 T_C_W 与观测落纹素"); auto ref3 = makeRef(3, 1'600'000'000LL, T3);
    auto b3 = mkBatch(map.current_metadata(), CommitMode::Tracking, 3, 1'600'000'000LL, T3);
    addPts(b3, T3, wall, sid, false, b3.stamp_ns); b3.visual_admitted = true; b3.reference_image = ref3; b3.observed_texels.push_back(makePs(sid, pid, ref3, 110.0));
    rep.expect(map.commit_frame_observations(b3), "P0-3e KF3 提交"); const FrozenFrontendMapView v3 = map.acquire_read_view(); const auto t3 = texelOf(v3);
    rep.expect(t3 && t3->views.size() == 2 && texelOf(v2)->views.size() == 1, "P0-3e 新视图加视图且 COW 旧视图纹素不变"); const auto T2n = mkPose({0.11, 0.0, 0.0});
    const auto expect_cw = T_C_I * T2n.inverse(); BackendDeltaProposal ed; const auto v3m = v3.meta;
    ed.base_snapshot_id = v3m.snapshot_id; ed.reset_generation = v3m.reset_generation; ed.base_observation_watermark = v3m.observation_watermark;
    ed.correction_reference_keyframe_id = 2; ed.calibration_revision = v3m.calibration_revision; ed.updated_keyframe_poses[2] = T2n;
    rep.expect(map.apply_backend_delta(ed).committed, "P0-3e KF2 位姿修订提交"); const auto td = texelOf(map.acquire_read_view());
        bool new_cw_ok = false, old_view_kept = false;
    if (td) for (const auto &vw : td->views)
        if (vw.source && vw.source->evidence.keyframe_id == 2 && (vw.source->evidence.T_C_W.matrix() - expect_cw.matrix()).cwiseAbs().maxCoeff() < 1e-9) new_cw_ok = true;
    if (t3) for (const auto &vw : t3->views)
        if (vw.source && vw.source->evidence.keyframe_id == 2 && (vw.source->evidence.T_C_W.matrix() - old_cw.matrix()).cwiseAbs().maxCoeff() < 1e-9) old_view_kept = true;
    rep.expect(new_cw_ok, "P0-3e KF2 修订后视图 T_C_W 反映新位姿"); rep.expect(old_view_kept, "P0-3e COW 旧视图参考图 T_C_W 仍为旧位姿"); map.trigger_reset();
    const auto vr = map.acquire_read_view(); const auto t2r = texelOf(v2);
    rep.expect(vr.tracking_surfaces.empty() && vr.pending_surfaces.empty() && t2r && t2r->views.size() == 1 &&
                   (t2r->views[0].source->evidence.T_C_W.matrix() - old_cw.matrix()).cwiseAbs().maxCoeff() < 1e-9,
               "P0-3e reset 后新视图为空且 COW 旧视图跨 reset 不变"); }

void test_p0_4(Report &rep) { const Pts wX = gridPts({0.25, 0.25, 0.25}, Ex, Ez, 5, 2, 0.10, 0.05);
        const Pts wZ = gridPts({1.25, 0.25, 0.25}, Ez, Ex, 5, 2, 0.10, 0.05);
    const Pts wD = gridPts({2.25, 0.25, 0.25}, (Ex + Ez).normalized(), (Ex - Ez).normalized(), 5, 2, 0.10, 0.05); UnifiedFrontendMap map(wallCfg());
    auto b = mkBatch(map.current_metadata(), CommitMode::Bootstrap, 1, 1'000'000'000LL, mkPose());
    addPts(b, mkPose(), wX, 0, true, b.stamp_ns); addPts(b, mkPose(), wZ, 0, true, b.stamp_ns); addPts(b, mkPose(), wD, 0, true, b.stamp_ns);
    rep.expect(map.commit_frame_observations(b), "P0-4 三墙初始提交"); const auto v = map.acquire_read_view();
    const auto sX = findSurf(v, {0.25, 0.25, 0.25}, 0.02), sZ = findSurf(v, {1.25, 0.25, 0.25}, 0.02), sD = findSurf(v, {2.25, 0.25, 0.25}, 0.02);
    rep.expect(v.pending_surfaces.size() == 3 && sX && sZ && sD, "P0-4 三墙各自成面"); if (!sX || !sZ || !sD) return; for (const auto &s : {*sX, *sZ, *sD}) {
        rep.expect(std::abs(s.tangent_frame.e1_W.z()) > 0.999 && std::abs(s.normal_W.y()) > 0.999, "P0-4 稳定切基 e1≈Z 且法向≈Y");
        rep.expect(spd3(s.sigma_pi), "P0-4 sigma_pi SPD"); }
    auto vars = [](const SurfacePrimitiveView &s, double &v1, double &v2, double &vh) {
        const double l0 = std::max(0.0, s.eigenvalues_asc.x()), l1 = std::max(0.0, s.eigenvalues_asc.y()), l2 = std::max(0.0, s.eigenvalues_asc.z());
        const double s2 = std::max(l0, 0.005 * 0.005), n = std::max(1.0, static_cast<double>(s.point_count));
        v1 = s2 / (n * std::max(l1, 0.02 * 0.02)) + 1e-6; v2 = s2 / (n * std::max(l2, 0.02 * 0.02)) + 1e-6; vh = s2 / n + 1e-4; };
    double x1, x2, xh, z1, z2, zh, d1, d2, dh; vars(*sX, x1, x2, xh); vars(*sZ, z1, z2, zh); vars(*sD, d1, d2, dh);
    rep.expect(std::abs(sX->sigma_pi(0, 0) - x1) < 2e-9 && std::abs(sX->sigma_pi(1, 1) - x2) < 2e-9 && sX->sigma_pi(0, 0) > 2.0 * sX->sigma_pi(1, 1),
               "P0-4 X 拉长墙：Z 方差大、X 方差小", sX->sigma_pi(0, 0), sX->sigma_pi(1, 1));
    rep.expect(std::abs(sZ->sigma_pi(0, 0) - z2) < 2e-9 && std::abs(sZ->sigma_pi(1, 1) - z1) < 2e-9 && sZ->sigma_pi(1, 1) > 2.0 * sZ->sigma_pi(0, 0),
               "P0-4 Z 拉长墙对角方差互换", sZ->sigma_pi(0, 0), sZ->sigma_pi(1, 1));
    rep.expect(std::abs(sX->sigma_pi(0, 0) - sZ->sigma_pi(1, 1)) < 1e-9 && std::abs(sX->sigma_pi(1, 1) - sZ->sigma_pi(0, 0)) < 1e-9,
               "P0-4 两墙对角方差精确互换"); rep.expect(std::abs(sD->sigma_pi(0, 1)) > 1e-7 && std::abs(sD->sigma_pi(0, 0) - sD->sigma_pi(1, 1)) < 1e-9 &&
                   std::abs(sD->sigma_pi(0, 0) - 0.5 * (d1 + d2)) < 2e-9,
               "P0-4 斜向长轴非零交叉项且对角均衡", sD->sigma_pi(0, 1), 0.0);
    rep.expect(std::abs(sX->sigma_pi(2, 2) - xh) < 1e-9 && std::abs(sZ->sigma_pi(2, 2) - zh) < 1e-9, "P0-4 法向方差 var_h 正确"); }

void test_p1_1(Report &rep) { const Pts wall = gridPts({2.0, 0.25, 0.25}, Ey, Ez, 9, 9, 0.05, 0.05);
    const std::array<Eigen::Isometry3d, 3> sp = {mkPose(), mkPose({0.08, 0.0, 0.0}), mkPose({0.16, 0.0, 0.0})}; UnifiedFrontendMap map(wallCfg());
    rep.expect(seedVerified(map, {wall}, 1'000'000'000LL, sp), "P1-1 验证墙种子"); const auto v = map.acquire_read_view(); const auto w = findSurf(v, {2.0, 0.25, 0.25});
    rep.expect(w && w->state == LifecycleState::Verified && w->capture_count == 3 && std::abs(w->occupancy_log_odds - 2.55) < 1e-12,
               "P1-1 墙 Verified/capture=3/log_odds=2.55"); if (!w) return; const uint64_t sid = w->surface_id;
        const uint32_t pc0 = w->point_count, cc0 = w->capture_count;
    const double lo0 = w->occupancy_log_odds; const Eigen::Vector3d pA(2.0 - 0.11, 0.25, 0.25), pB(2.0 + 0.11, 0.25, 0.25);
    rep.expect(!UnifiedFrontendMap::query_surface_correspondence(v, pA, Eigen::Matrix3d::Identity() * 1e-4).found &&
                   !UnifiedFrontendMap::query_surface_correspondence(v, pB, Eigen::Matrix3d::Identity() * 1e-4).found,
               "P1-1 距墙 11cm 候选点查询 found=false"); auto b = mkBatch(v.meta, CommitMode::Tracking, 4, 2'300'000'000LL, mkPose());
    addPts(b, mkPose(), {pA}, 0, true, b.stamp_ns); addPts(b, mkPose(), {pB}, sid, true, b.stamp_ns); rep.expect(map.commit_frame_observations(b), "P1-1 候选点批次提交");
    const auto va = map.acquire_read_view(); const auto wa = findSurf(va, {2.0, 0.25, 0.25});
    rep.expect(va.tracking_surfaces.size() == 1 && wa && wa->surface_id == sid && wa->state == LifecycleState::Verified &&
                   wa->point_count == pc0 && wa->capture_count == cc0 && std::abs(wa->occupancy_log_odds - lo0) < 1e-12,
               "P1-1 候选点不增加 Verified 面 point_count/capture_count/log_odds", wa ? wa->point_count : 0.0, pc0); }

void test_p1_2(Report &rep) { const Pts wall = gridPts({2.0, 0.25, 0.25}, Ey, Ez, 9, 9, 0.05, 0.05);
    {
        UnifiedFrontendMap m(rayCfg());
        auto b = mkBatch(m.current_metadata(), CommitMode::Bootstrap, 1, kStamp5, mkPose());
        addPts(b, b.T_W_I, wall, 0, true);
        for (size_t i = 0; i < wall.size(); ++i) {
            DeskewedReturn r; r.valid = true; r.scan_stamp_ns = i < 40 ? kStamp4 : kStamp5;
            r.origin_I.setZero(); r.hit_I = wall[i]; b.measured_returns.push_back(r);
        }
        rep.expect(m.commit_frame_observations(b), "P1-2 同面两扫描头提交");
        for (int k = 0; k < 2; ++k) {
            const auto w = findSurf(m.acquire_read_view(), {2., .25, .25});
            rep.expect(w && w->state == LifecycleState::Candidate && w->capture_count == 1 &&
                       std::abs(w->occupancy_log_odds - .85) < 1e-12, "P1-2 同帧双扫描与次帧续片共一票");
            if (!k) {
                b.base = m.current_metadata(); ++b.keyframe_id; ++b.stamp_ns;
                b.measured_returns.erase(b.measured_returns.begin(), b.measured_returns.begin() + 40);
                rep.expect(m.commit_frame_observations(b), "P1-2 第二扫描续片提交");
            }
        }
    }
    const int64_t A = 1'000'000'000LL, B = 2'000'000'000LL, C = 3'000'000'000LL; { UnifiedFrontendMap map(wallCfg());
        auto b1 = mkBatch(map.current_metadata(), CommitMode::Bootstrap, 1, B, mkPose()); addPts(b1, mkPose(), wall, 0, true, B); for (int i = 0; i < 2; ++i) {
            DeskewedReturn r; r.scan_stamp_ns = static_cast<uint64_t>(A); r.stamp_ns = A; r.origin_I = Eigen::Vector3d::Zero();
            r.hit_I = Eigen::Vector3d(5.0 + i, 0.2, 0.2); r.valid = true; b1.measured_returns.push_back(r); }
        rep.expect(map.commit_frame_observations(b1), "P1-2 A+B 混合批提交"); const auto s1 = findSurf(map.acquire_read_view(), {2.0, 0.25, 0.25});
        rep.expect(s1 && s1->state == LifecycleState::Candidate && s1->capture_count == 1 && s1->first_hit_ns == B && s1->last_hit_ns == B,
                   "P1-2 A+B 批墙面仅按扫描 B 计 1 次", s1 ? s1->capture_count : 0.0, 1.0); const uint64_t sid = s1 ? s1->surface_id : 0;
        auto b2 = mkBatch(map.current_metadata(), CommitMode::Bootstrap, 2, B + 300'000'000LL, mkPose()); addPts(b2, mkPose(), wall, sid, false, B);
        for (const auto &p : wall) {
            DeskewedReturn r; r.scan_stamp_ns = static_cast<uint64_t>(B); r.stamp_ns = B; r.origin_I = Eigen::Vector3d::Zero(); r.hit_I = p; r.valid = true;
            b2.measured_returns.push_back(r); }
        rep.expect(map.commit_frame_observations(b2), "P1-2 B 剩余切片提交"); const auto s2 = findSurf(map.acquire_read_view(), {2.0, 0.25, 0.25});
        rep.expect(s2 && s2->state == LifecycleState::Candidate && s2->capture_count == 1 && s2->first_hit_ns == B && s2->last_hit_ns == B,
                   "P1-2 B 续批不得误晋升 Active", s2 ? s2->capture_count : 0.0, 1.0); auto b3 = mkBatch(map.current_metadata(), CommitMode::Bootstrap, 3, C, mkPose());
        addPts(b3, mkPose(), wall, sid, false, C); rep.expect(map.commit_frame_observations(b3), "P1-2 第三扫描 C 提交");
        const auto s3 = findSurf(map.acquire_read_view(), {2.0, 0.25, 0.25});
        rep.expect(s3 && s3->state == LifecycleState::Active && s3->capture_count == 2 && s3->first_hit_ns == B && s3->last_hit_ns == C,
                   "P1-2 两次独立扫描 B/C 后 Active", s3 ? s3->capture_count : 0.0, 2.0); }
    { UnifiedFrontendMap map(wallCfg()); auto b1 = mkBatch(map.current_metadata(), CommitMode::Bootstrap, 1, A, mkPose()); addPts(b1, mkPose(), wall, 0, true, A);
        rep.expect(map.commit_frame_observations(b1), "P1-2 点命中扫描 1 提交"); const auto s1 = findSurf(map.acquire_read_view(), {2.0, 0.25, 0.25});
        rep.expect(s1 && std::abs(s1->occupancy_log_odds - 0.85) < 1e-12, "P1-2 单次点命中 log_odds=0.85"); const uint64_t sid = s1 ? s1->surface_id : 0;
        auto b2 = mkBatch(map.current_metadata(), CommitMode::Bootstrap, 2, B, mkPose()); addPts(b2, mkPose(), wall, sid, false, B);
        DeskewedReturn r; r.scan_stamp_ns = static_cast<uint64_t>(B); r.stamp_ns = B; r.origin_I = Eigen::Vector3d::Zero();
        r.hit_I = Eigen::Vector3d(2.0, 0.25, 0.25); r.valid = true; b2.measured_returns.push_back(r);
        FrameMapCommitBatch::RayAssociation ra; ra.return_index = 0; ra.surface_id = sid; ra.is_hit = true; b2.rays.push_back(ra);
        rep.expect(map.commit_frame_observations(b2), "P1-2 同扫描点+射线提交"); const auto s2 = findSurf(map.acquire_read_view(), {2.0, 0.25, 0.25});
        rep.expect(s2 && std::abs(s2->occupancy_log_odds - 1.70) < 1e-12, "P1-2 两次独立扫描 log_odds=1.70（非 2.55）",
                   s2 ? s2->occupancy_log_odds : 0.0, 1.70);
        rep.expect(s2 && s2->capture_count == 2 && s2->state == LifecycleState::Active, "P1-2 点命中计数=2 且 Active"); }
}

void test_p1_3_archive(Report &rep) { const Pts w1 = gridPts({3.0, 0.25, 0.25}, Ey, Ez, 9, 9, 0.05, 0.05);
        const Pts w2 = gridPts({5.0, 0.25, 0.25}, Ey, Ez, 9, 9, 0.05, 0.05);
    const std::array<Eigen::Isometry3d, 3> sp = {mkPose({0.0, 0.25, 0.25}), mkPose({0.08, 0.25, 0.25}), mkPose({0.16, 0.25, 0.25})};
    struct Out { bool conv = false, first_disputed = false, archived = false, disputed = false; double passes = 0.0; }; auto run = [&](bool same_pose) { Out o;
        UnifiedFrontendMap m(rayCfg()); if (!seedVerified(m, {w1, w2}, 1'000'000'000LL, sp)) return o; auto v = m.acquire_read_view();
        const auto ts = findSurf(v, {3.0, 0.25, 0.25}); const uint64_t tid = ts ? ts->surface_id : 0; UnifiedFrontendEstimator est(estCfg(8));
        const Eigen::Isometry3d T4 = mkPose({0.0, 0.25, 0.25}), T5 = same_pose ? T4 : mkPose({0.2, 0.25, 0.25}); bool ok = tid != 0; for (int k = 0;
        k < 2 && ok; ++k) {
            v = m.acquire_read_view(); const auto T = k == 0 ? T4 : T5; const int64_t st = 4'000'000'000LL + k * 300'000'000LL; LidarFrameInput fr;
            fr.keyframe_id = static_cast<uint64_t>(4 + k); fr.stamp_ns = st;
            fr.calibration_revision = v.meta.calibration_revision; fr.reset_generation = v.meta.reset_generation; fr.prior = priorAt(T);
            const Eigen::Isometry3d T_I_W = T.inverse(); for (const auto &pW : w2) {
                pointWithVar pw; pw.point_i = T_I_W * pW; pw.point_b = pw.point_i; pw.point_w = pW; pw.cov_I = Eigen::Matrix3d::Identity() * 1e-4;
                fr.points_body.push_back(pw); DeskewedReturn ret; ret.scan_stamp_ns = static_cast<uint64_t>(st); ret.stamp_ns = st;
                ret.origin_I = Eigen::Vector3d::Zero(); ret.hit_I = pw.point_i; ret.valid = true; fr.measured_returns.push_back(ret); }
            LiveSurfaceFrame live; live.prepare(nullptr, st); const auto res = est.estimate_frame(v, fr, nullptr, live);
            ok = res.converged && res.state_valid && res.commit_batch.mode == CommitMode::Tracking && m.commit_frame_observations(res.commit_batch); if (!ok) break;
            const auto s = findSurf(m.acquire_read_view(), {3.0, 0.25, 0.25});
            if (k == 0) o.first_disputed = s && s->state == LifecycleState::Disputed && s->independent_passes == 1;
            else if (s) { o.archived = s->state == LifecycleState::Archived; o.disputed = s->state == LifecycleState::Disputed; o.passes = s->independent_passes; }
        }
        o.conv = ok; return o; };
    const Out a = run(false), s = run(true);
        rep.expect(a.conv && a.first_disputed && a.archived && a.passes == 2.0, "P1-3 正常估计链路不同视角两次穿空 Disputed→Archived", a.passes, 2.0);
    rep.expect(s.conv && s.first_disputed && s.disputed && !s.archived && s.passes == 2.0, "P1-3 同姿态重复穿空不归档（仍 Disputed）", s.passes, 2.0); }

void test_p1_3_occlusion(Report &rep) { UnifiedFrontendMapConfig cfg = wallCfg(); cfg.voxel_size_m = 2.0; const Eigen::Isometry3d T_C_I = cameraExtrinsic();
    const Pts front = gridPts({2.25, 0.55, 0.55}, Ey, Ez, 21, 21, 0.05, 0.05); const Pts back = gridPts({4.25, 0.55, 0.55}, Ey, Ez, 15, 15, 0.05, 0.05);
    const std::array<Eigen::Isometry3d, 3> sp = {mkPose(), mkPose({0.08, 0.0, 0.0}), mkPose({0.16, 0.0, 0.0})}; UnifiedFrontendMap map(cfg);
    rep.expect(seedVerified(map, {front, back}, 1'000'000'000LL, sp), "P1-5 双墙种子"); const auto v = map.acquire_read_view();
    const auto sf = findSurf(v, {2.25, 0.55, 0.55}), sb = findSurf(v, {4.25, 0.55, 0.55});
    rep.expect(sf && sb && sf->state == LifecycleState::Verified && sb->state == LifecycleState::Verified && !sf->texels.empty() && !sb->texels.empty(),
               "P1-5 前后墙 Verified 且有默认 patch"); if (!sf || !sb) return; const uint64_t fid = sf->surface_id, bid = sb->surface_id; size_t fv = 0, bv = 0;
    for (const auto &vt : UnifiedFrontendMap::query_unoccluded_texel_candidates(v, {}, T_C_I, T_C_I, kImgW, kImgH, kFx, kFy, kCx, kCy)) { if (!vt.patch) continue;
        if (vt.patch->surface_id == fid) fv += vt.indices.size(); if (vt.patch->surface_id == bid) bv += vt.indices.size(); }
    rep.expect(fv > 0 && bv == 0, "P1-5 2.25m 历史前墙遮挡 4.25m 后墙：后墙 0 可见纹素", static_cast<double>(bv), 0.0);
    const auto depth = UnifiedFrontendMap::build_shared_foreground_depth_grid(v, {}, T_C_I, T_C_I, kImgW, kImgH, kFx, kFy, kCx, kCy);
    const Eigen::Vector3d Xb = texelWorldPoint(*sb, sb->texels.front()->local_uv_center_m); double u = 0, vv = 0, z = 0;
    if (depth.valid() && projectPoint(T_C_I, Xb, u, vv, z)) {
        const size_t ci = static_cast<size_t>(std::min(depth.cells_y - 1, static_cast<int>(std::floor(vv / depth.cell_px)))) * depth.cells_x +
                          static_cast<size_t>(std::min(depth.cells_x - 1, static_cast<int>(std::floor(u / depth.cell_px))));
        rep.expect(std::abs(depth.min_depth[ci] - 2.25) < 0.25 && depth.min_owner_id[ci] == fid, "P1-5 共享深度网记录 2.25m 历史前墙", depth.min_depth[ci], 2.25);
    } else rep.expect(false, "P1-5 共享深度网/后墙中心投影失败"); LidarFrameInput fr; fr.keyframe_id = 10; fr.stamp_ns = 4'000'000'000LL;
    fr.calibration_revision = v.meta.calibration_revision; fr.reset_generation = v.meta.reset_generation; fr.prior = priorAt(mkPose());
    CurrentImage img; img.camera_id = 0; img.stamp_ns = fr.stamp_ns; img.source_stamp_ns = static_cast<uint64_t>(fr.stamp_ns);
    img.T_C_I = T_C_I; img.fx = kFx; img.fy = kFy; img.cx = kCx; img.cy = kCy; img.rectified_gray = cv::Mat(kImgH, kImgW, CV_8UC1);
    for (int y = 0; y < kImgH; ++y) for (int x = 0; x < kImgW; ++x) {
        const double I = 128.0 + 50.0 * std::sin(0.08 * x) + 40.0 * std::cos(0.07 * y) + 20.0 * std::sin(0.13 * (x + y));
        img.rectified_gray.at<uchar>(y, x) = static_cast<uchar>(std::clamp(std::lround(I), 10L, 245L)); }
    LiveSurfaceFrame live; live.prepare(nullptr, fr.stamp_ns);
    const auto sel = UnifiedFrontendEstimator(estCfg(8)).select_weak_subspace_texels(v, fr, img, fr.prior, live, LidarDiagnosisResult{});
        size_t sf_sel = 0, sb_sel = 0;
    for (const auto &it : sel) { if (it.patch && it.patch->surface_id == fid) ++sf_sel; if (it.patch && it.patch->surface_id == bid) ++sb_sel; }
    rep.expect(sf_sel > 0 && sb_sel == 0, "P1-5 估计选点对前墙可见、对后墙 0 可见纹素", static_cast<double>(sf_sel), static_cast<double>(sb_sel)); }

void test_p1_3_sat(Report &rep) { CorridorFixture f = makeCorridor(); LiveSurfaceFrame live; live.prepare(nullptr, f.frame.stamp_ns);
    const Eigen::Isometry3d T_C_I = f.image.T_C_I;
        const Eigen::Isometry3d T_C_W_truth = T_C_I * poseX(kTruthX).inverse(), T_C_W_prior = T_C_I * poseX(kPriorX).inverse();
    const FrameEstimationResult probe = UnifiedFrontendEstimator(estCfg(12)).estimate_frame(f.view, f.frame, &f.image, live);
    rep.expect(probe.converged && probe.commit_batch.mode == CommitMode::Tracking, "P1-5 饱和 h==0 探针帧收敛"); std::vector<Eigen::Vector2d> hpos;
    for (const auto &s : f.view.tracking_surfaces) for (const auto &p : s.texels) if (p) for (size_t i = 0; i < p->texels.size(); ++i) { double u = 0, v = 0, z = 0;
        if (p->texels[i].history_precision > 0.0 && projectPoint(T_C_W_truth, texelWorldPoint(s, texelUV(*p, i)), u, v, z)) hpos.emplace_back(u, v); }
    struct Cand { uint64_t sid = 0, pid = 0; size_t idx = 0; double u = 0, v = 0, clr = 0; }; std::vector<Cand> cands;
    for (const auto &ps : probe.commit_batch.observed_texels) { const auto s = findSurfById(f.view, ps.surface_id); if (!s) continue;
        const auto p = findPatch(*s, ps.patch_id); if (!p) continue; const size_t idx = texelIndexFor(*p, ps.observation.local_uv_m);
        const Eigen::Vector3d X = texelWorldPoint(*s, texelUV(*p, idx)); double ut = 0, vt = 0, zt = 0, up = 0, vp = 0, zp = 0;
        if (p->texels[idx].history_precision > 0.0 || !projectPoint(T_C_W_truth, X, ut, vt, zt) || !projectPoint(T_C_W_prior, X, up, vp, zp)) continue;
        if (ut < 12.0 || ut > kImgW - 12.0 || vt < 12.0 || vt > kImgH - 12.0 || std::hypot(ut - up, vt - vp) < 9.0) continue; double clr = 1e9;
        for (const auto &hp : hpos) clr = std::min(clr, std::hypot(ut - hp.x(), vt - hp.y())); cands.push_back({ps.surface_id, p->patch_id, idx, ut, vt, clr}); }
    const Cand *best = nullptr; for (const auto &c : cands) if (!best || c.clr > best->clr) best = &c;
    rep.expect(best != nullptr && best->clr >= 10.0, "P1-5 找到距 h>0 投影足够远的 h==0 纹素"); if (!best) return; CurrentImage sat = f.image;
    sat.rectified_gray = f.image.rectified_gray.clone(); const int cx = static_cast<int>(std::lround(best->u)), cy = static_cast<int>(std::lround(best->v));
    for (int dy = -3; dy <= 3; ++dy) for (int dx = -3; dx <= 3; ++dx)
        if (cx + dx >= 0 && cx + dx < kImgW && cy + dy >= 0 && cy + dy < kImgH) sat.rectified_gray.at<uchar>(cy + dy, cx + dx) = 255;
    const FrameEstimationResult rs = UnifiedFrontendEstimator(estCfg(12)).estimate_frame(f.view, f.frame, &sat, live);
    rep.expect(rs.converged && rs.state_valid && rs.commit_batch.mode == CommitMode::Tracking, "P1-5 饱和图仍正常收敛");
    rep.expect(rs.rejected_occluded > probe.rejected_occluded && rs.commit_batch.observed_texels.size() < probe.commit_batch.observed_texels.size(),
               "P1-5 饱和 h==0 终态被拒且不进入 observed_texels"); rep.expect(f.map->commit_frame_observations(rs.commit_batch), "P1-5 饱和帧提交");
    const auto vnew = f.map->acquire_read_view(); const auto sn = findSurfById(vnew, best->sid); const auto pn = sn ? findPatch(*sn, best->pid) : nullptr;
    rep.expect(pn && best->idx < pn->texels.size() && pn->texels[best->idx].history_precision == 0.0 && pn->texels[best->idx].views.empty(),
               "P1-5 饱和 h==0 首见证据未写入纹素"); }

// 两块 Active 面分处 1-ring 相邻 voxel (0,0,0) 与 (0,1,0)，各自体素内单一平面避免局部法向混淆。
void test_p1_4(Report &rep) { const Pts floor = gridPts({0.22, 0.22, 0.25}, Ex, Ey, 5, 5, 0.08, 0.08);
        const Pts wall = gridPts({0.25, 0.72, 0.22}, Ey, Ez, 5, 5, 0.08, 0.08);
    UnifiedFrontendMap map(wallCfg()); for (int f = 0; f < 2; ++f) {
        auto b = mkBatch(map.current_metadata(), CommitMode::Bootstrap, static_cast<uint64_t>(f + 1), 1'000'000'000LL + f * 300'000'000LL, mkPose());
        addPts(b, mkPose(), floor, 0, f == 0); addPts(b, mkPose(), wall, 0, f == 0);
        rep.expect(map.commit_frame_observations(b), "P1-4 相邻面种子提交 #" + std::to_string(f + 1)); }
    const auto v = map.acquire_read_view(); rep.expect(v.tracking_surfaces.size() == 2, "P1-4 两相邻面均 Active", static_cast<double>(v.tracking_surfaces.size()), 2.0);
    if (v.tracking_surfaces.size() != 2) return; const uint64_t g0 = v.tracking_surfaces[0].source_group_id, g1 = v.tracking_surfaces[1].source_group_id;
    rep.expect(g0 != 0 && g0 == g1 && v.tracking_surfaces[0].state == LifecycleState::Active && v.tracking_surfaces[1].state == LifecycleState::Active,
               "P1-4 1-ring 接触的非 Verified 面 source_group_id 相同", static_cast<double>(g0), static_cast<double>(g1)); Pts all = floor;
    all.insert(all.end(), wall.begin(), wall.end()); LidarFrameInput fr; fr.keyframe_id = 5; fr.stamp_ns = 3'000'000'000LL;
    fr.calibration_revision = v.meta.calibration_revision; fr.reset_generation = v.meta.reset_generation; fr.prior = priorAt(mkPose()); for (const auto &pW : all) {
        pointWithVar pw; pw.point_i = pW; pw.point_b = pW; pw.point_w = pW; pw.cov_I = Eigen::Matrix3d::Identity() * 1e-4; fr.points_body.push_back(pw); }
    LiveSurfaceFrame live; live.prepare(nullptr, fr.stamp_ns);
        const FrameEstimationResult res = UnifiedFrontendEstimator(estCfg(8)).estimate_frame(v, fr, nullptr, live);
    rep.expect(res.verified_points == all.size() && res.rejected_ambiguous == 0, "P1-4 全部点唯一关联", static_cast<double>(res.verified_points), static_cast<double>(all.size()));
    rep.expect(res.rejected_single_source == 2 && res.selected_lidar_points == 0, "P1-4 同 1 个 source_group 的 2 个组条目整组剔除且不进入选点", static_cast<double>(res.rejected_single_source), 2.0);
    rep.expect(res.lidar_diag.H_candidate.norm() < 1e-9 && res.lidar_diag.gated_in_count == 0 && !res.converged && res.commit_batch.mode == CommitMode::Reject,
               "P1-4 诊断/法方程不含被剔除组且整帧 Reject"); }

void test_p1_6(Report &rep) { { UnifiedFrontendMapConfig cfg = wallCfg(); cfg.max_active_surfaces = 8; cfg.local_window_radius_m = 0.0; UnifiedFrontendMap map(cfg);
        bool bound_ok = true; size_t max_seen = 0; for (int k = 0; k < 20; ++k) { const int64_t st = 1'000'000'000LL + k * 10'000'000LL;
            auto b = mkBatch(map.current_metadata(), CommitMode::Bootstrap, static_cast<uint64_t>(k + 1), st, mkPose());
            addPts(b, mkPose(), gridPts({2.25 + 1.0 * k, 0.25, 0.25}, Ey, Ez, 5, 5, 0.1, 0.1), 0, true, st);
            if (!map.commit_frame_observations(b)) { bound_ok = false; break; }
            const auto v = map.acquire_read_view(); max_seen = std::max(max_seen, v.tracking_surfaces.size() + v.pending_surfaces.size()); }
        rep.expect(bound_ok && max_seen <= 8 && max_seen == 8, "P1-6 max_active_surfaces 上界生效", static_cast<double>(max_seen), 8.0);
        const auto vend = map.acquire_read_view();
        rep.expect(vend.tracking_surfaces.size() + vend.pending_surfaces.size() == 8 && map.lifecycle_summary().candidate == vend.pending_surfaces.size(),
                   "P1-6 提交 20 面后总面数=8 且摘要一致"); }
    { UnifiedFrontendMap map(wallCfg()); const Pts wall = gridPts({2.0, 0.25, 0.25}, Ey, Ez, 9, 9, 0.05, 0.05); bool ok = true, mono = true; double last_lo = 0.0;
        for (int k = 0; k < 70; ++k) { const int64_t st = 1'000'000'000LL + k * 10'000'000LL; const auto T = mkPose({0.08 * (k % 3), 0.0, 0.0});
            const auto before = map.acquire_read_view();
            auto b = mkBatch(before.meta, before.tracking_surfaces.empty() ? CommitMode::Bootstrap : CommitMode::Tracking, static_cast<uint64_t>(k + 1), st, T);
            addPts(b, T, wall, 0, false, st); if (!map.commit_frame_observations(b)) { ok = false; break; }
            const auto s = findSurf(map.acquire_read_view(), {2.0, 0.25, 0.25});
            if (!s || s->capture_count != static_cast<uint32_t>(k + 1) || s->occupancy_log_odds + 1e-12 < last_lo) mono = false;
        if (s) last_lo = s->occupancy_log_odds; }
        rep.expect(ok && mono, "P1-6 成熟面 70 次独立扫描 capture 单调增长且 log_odds 不降"); const auto s = findSurf(map.acquire_read_view(), {2.0, 0.25, 0.25});
        rep.expect(s && s->capture_count == 70 && s->state == LifecycleState::Verified && s->first_hit_ns == 1'000'000'000LL &&
                       s->last_hit_ns == 1'000'000'000LL + 69 * 10'000'000LL && s->point_count == 70 * 81,
                   "P1-6 capture=70/首末命中/点数正确（去重账本有界不回归）", s ? static_cast<double>(s->capture_count) : 0.0, 70.0); }
}

BackendDeltaProposal revision(const SnapshotMetadata &meta, uint64_t kf, const Eigen::Isometry3d &pose) {
    BackendDeltaProposal d;
    d.base_snapshot_id = meta.snapshot_id; d.base_observation_watermark = meta.observation_watermark;
    d.geometry_dependencies_hash = meta.geometry_dependencies_hash; d.reset_generation = meta.reset_generation;
    d.calibration_revision = meta.calibration_revision; d.correction_reference_keyframe_id = kf;
    d.updated_keyframe_poses[kf] = pose;
    return d;
}

void test_replay_and_views(Report &rep) {
    const Eigen::Vector3d center(2.25, .25, .25);
    const auto wall = gridPts(center, Ey, Ez, 9, 9, .05, .05);
    const auto far = gridPts({4.25, .25, .25}, Ey, Ez, 9, 9, .05, .05);
    const auto pose = [](double x) { return mkPose({x, .25, .25}); };
    const auto seed = [&](UnifiedFrontendMap &m) {
        rep.expect(seedVerified(m, {wall, far}, 1000000000LL, {pose(0), pose(.08), pose(.16)}), "双墙建图");
    };
    const auto beam = [&](UnifiedFrontendMap &m, int k, double x, const Eigen::Vector3d &hit) {
        auto b = mkBatch(m.current_metadata(), CommitMode::Tracking, k, kStamp4 + k, pose(x));
        DeskewedReturn r; r.valid = true; r.origin_I.setZero(); r.hit_I = hit; r.scan_stamp_ns = b.stamp_ns;
        b.measured_returns.push_back(r);
        b.rays = build_rays(m.acquire_read_view(), b.measured_returns, b.T_W_I, b.pose_cov);
        return b;
    };
    UnifiedFrontendMap m(rayCfg()), fresh(rayCfg()), views(rayCfg());
    seed(m); seed(fresh); seed(views);
    const auto meta = m.current_metadata();
    auto b = beam(m, 4, 0., {2.75,0,0});
    b.base.geometry_dependencies_hash ^= 42;
    rep.expect(meta.geometry_dependencies_hash && !m.commit_frame_observations(b) && sameMeta(meta,m.current_metadata()),
               "P0-3 篡改提交摘要原子拒绝");
    b.base = meta;
    rep.expect(b.rays.size() == 1 && !b.rays.front().is_hit && m.commit_frame_observations(b), "P0-3 原位穿空");
    const auto old = m.acquire_read_view();
    auto d = revision(old.meta, 4, pose(-.5));
    for (int k = 0; k < 3; ++k) {
        auto bad = d;
        if (k == 0) *bad.geometry_dependencies_hash ^= 42;
        if (k == 1) ++bad.base_observation_watermark;
        if (k == 2) bad.correction_reference_keyframe_id = 999;
        const auto res = m.apply_backend_delta(bad);
        const auto rejected = findSurf(m.acquire_read_view(),center);
        rep.expect(!res.committed && sameMeta(old.meta,m.current_metadata()) && rejected &&
                   rejected->state == LifecycleState::Disputed, "P0-3 依赖冲突不得写图");
    }
    rep.expect(m.apply_backend_delta(d).committed && fresh.commit_frame_observations(beam(fresh,4,-.5,{2.75,0,0})),
               "P0-3 位姿修订与独立重建");
    const auto after = m.acquire_read_view(); const auto w = findSurf(after,center), rebuilt = findSurf(fresh.acquire_read_view(),center);
    rep.expect(w && rebuilt && w->state == rebuilt->state && w->independent_passes == 0 &&
               std::abs(w->occupancy_log_odds-3.40) < 1e-12 && w->occupancy_log_odds == rebuilt->occupancy_log_odds &&
               after.meta.geometry_dependencies_hash == fresh.current_metadata().geometry_dependencies_hash &&
               after.meta.geometry_dependencies_hash != old.meta.geometry_dependencies_hash, "P0-3 穿空反转为命中且摘要等价");
    auto first = revision(meta,3,pose(.19)), second = revision(meta,3,pose(.14));
    rep.expect(views.apply_backend_delta(first).committed, "P0-3 同基版首次修订");
    const auto once = views.current_metadata(); second.geometry_dependencies_hash.reset();
    rep.expect(!views.apply_backend_delta(second).committed && sameMeta(once,views.current_metadata()) &&
               (views.acquire_read_view().last_tracking_T_W_I.translation()-pose(.19).translation()).norm() < 1e-12,
               "P0-3 同基版第二次修订不得覆盖");
    for (int k = 4; k <= 5; ++k) {
        auto ray = beam(views,k,0.,{4.5,k == 4 ? .22 : -.22,0});
        rep.expect(ray.rays.size() == 1 && !ray.rays[0].is_hit && views.commit_frame_observations(ray), "P1-3 夹角穿空");
    }
    const auto v = findSurf(views.acquire_read_view(),center);
    rep.expect(v && v->independent_view_count == 1 && v->state == LifecycleState::Disputed, "P1-3 同原点夹角 5.6 度只有一视角");
    auto shifted = beam(views,6,0.,{4.5,0,0});
    shifted.measured_returns.front().origin_I.x() = .2;
    shifted.rays = build_rays(views.acquire_read_view(),shifted.measured_returns,shifted.T_W_I,shifted.pose_cov);
    const bool shifted_ok = views.commit_frame_observations(shifted);
    const auto archived = findSurf(views.acquire_read_view(),center);
    rep.expect(shifted_ok && archived && archived->state == LifecycleState::Archived &&
               archived->independent_view_count == 2, "P1-3 机位不动但发射原点移动构成新视角");
    auto uncertain = beam(m,5,0.,{2.75,.10,0});
    uncertain.pose_cov(2,2) = 1.;
    const auto rays = build_rays(after,uncertain.measured_returns,uncertain.T_W_I,uncertain.pose_cov);
    rep.expect(uncertain.rays.size() == 1 && !uncertain.rays[0].is_hit && rays.size() == 1 && rays[0].is_hit,
               "P1-3 杠杆臂旋转方差扩大判交裕量");
    rep.expect(m.commit_frame_observations(uncertain) && m.lifecycle_summary().disputed == 0,
               "P1-3 提交时复核旋转不确定度");
    auto grazing = beam(m,6,0.,{2.65,0,0});
    auto &ret = grazing.measured_returns.front(); ret.range_sigma_m = .04;
    const Eigen::Vector3d dir(.5,std::sqrt(.75),0);
    ret.origin_I = Eigen::Vector3d(2.25,0,0) - dir;
    ret.hit_I = ret.origin_I + 1.45 * dir;
    const auto angled = build_rays(m.acquire_read_view(),grazing.measured_returns,grazing.T_W_I,grazing.pose_cov);
    rep.expect(angled.size() == 1 && angled[0].is_hit, "P1-3 入射余弦 0.5 放大视线不确定度");
    rep.expect(m.commit_frame_observations(grazing) && m.lifecycle_summary().disputed == 0,
               "P1-3 提交复核同一掠射裕量");
}

void test_sources_and_patches(Report &rep) {
    auto f = makeCorridor(); auto &v = f.view;
    auto s = v.tracking_surfaces.at(v.id_to_index.at(65));
    s.state = LifecycleState::Active; s.capture_count = 2; s.tracking_variance_scale = 4.;
    v.tracking_surfaces = {s}; v.id_to_index = {{65,0}}; v.voxel_to_indices.clear();
    for (const auto &key : s.occupied_voxels) v.voxel_to_indices[key] = {0};
    const auto rows = select_weak_subspace_texels_impl(estCfg(12),v,f.frame,f.image,
        build_image_pyramid(f.image.rectified_gray),f.frame.prior,{},{});
    rep.expect(!rows.rows.empty(), "P1-4 未屏蔽时第 65 面确有可用视觉行");
    const auto r = UnifiedFrontendEstimator(estCfg(12)).estimate_frame(v,f.frame,&f.image,{});
    rep.expect(r.rejected_single_source == 1 && r.selected_lidar_points == 0 && r.selected_texels == 0 &&
               !r.used_visual && !r.converged && r.commit_batch.observed_texels.empty(), "P1-4 同源纹素不能绕过单源拒绝");
    auto room = makeRoom(); auto &map = *room.map; const auto &face = room.view.tracking_surfaces.front();
    const auto sid = face.surface_id; uint64_t kf = 3;
    for (int sign : {1,0,-1,1,1}) {
        ++kf; auto b = mkBatch(map.current_metadata(),CommitMode::Tracking,kf,kStamp4+kf,room.truth);
        if (sign) { auto &mm = b.motion_matches.emplace_back(); mm.surface_id = sid; mm.residual_sign = sign; }
        else addPts(b,room.truth,{face.center_W},sid,false);
        rep.expect(map.commit_frame_observations(b), "P1-4 运动反证提交");
        const auto cur = findSurf(map.acquire_read_view(),face.center_W);
        rep.expect(cur && cur->consistent_motion_frames == (kf == 8 ? 2u : sign ? 1u : 0u) &&
                   (cur->state == LifecycleState::Disputed) == (kf == 8), "P1-4 只累计连续同号异常");
    }
    const auto &other = room.view.tracking_surfaces.back(); bool ok = true;
    for (int i = 0; i < 300; ++i) {
        ++kf; auto b = mkBatch(map.current_metadata(),CommitMode::Tracking,kf,kStamp5+kf,room.truth);
        auto ref = std::make_shared<ReferenceImage>(); ref->evidence.keyframe_id = kf;
        ref->evidence.T_C_W = room.truth.inverse(); b.reference_image = ref; b.visual_admitted = true;
        auto &ps = b.observed_texels.emplace_back(); ps.surface_id = other.surface_id; ps.patch_id = 1000+i;
        ps.observation.source = ref; ps.observation.variance = 1.; ps.observation.intensity = 120.;
        ok = ok && map.commit_frame_observations(b);
        const auto cur = findSurfById(map.acquire_read_view(),other.surface_id);
        ok = ok && cur && cur->texels.size() <= 16 && cur->texels.front() == other.texels.front() &&
             cur->texels.back()->patch_id == ps.patch_id;
    }
    rep.expect(ok, "P1-6 三百批保留默认补丁与最近补丁且数量有界");
    const auto meta = map.current_metadata();
    for (uint64_t stale : {9u,100u}) rep.expect(!map.apply_backend_delta(revision(meta,stale,mkPose())).committed &&
        sameMeta(meta,map.current_metadata()), "P1-6 超出重放或补丁水位原子拒绝");
    const bool replayed = map.apply_backend_delta(revision(meta,kf,room.truth)).committed;
    const auto current = findSurfById(map.acquire_read_view(),other.surface_id);
    rep.expect(replayed && current && current->texels.size() == 16, "P1-6 窗内重放仍有界");
}

}  // 匿名命名空间结束

int main() { Report rep; test_replay_and_views(rep); test_sources_and_patches(rep);
    test_profiled_huber(rep); test_final_associations(rep); test_p0_1(rep); test_p0_2(rep); test_p0_3(rep); test_p0_3e(rep); test_p0_4(rep);
    test_p1_1(rep); test_p1_2(rep); test_p1_3_archive(rep); test_p1_3_occlusion(rep); test_p1_3_sat(rep); test_p1_4(rep); test_p1_6(rep); if (rep.failures == 0) {
        std::cout << "{\"suite\":\"unified_frontend_remediation\",\"result\":\"PASS\",\"checks\":" << rep.checks << "}" << std::endl; return 0; }
    std::cerr << "[FAIL] unified_frontend_remediation: " << rep.failures << "/" << rep.checks << " checks failed" << std::endl; return 1; }
