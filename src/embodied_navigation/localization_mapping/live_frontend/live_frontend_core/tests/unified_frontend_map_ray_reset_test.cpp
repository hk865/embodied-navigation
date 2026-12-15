// 统一前端地图自由穿空、reset 代际围栏与并发只读冒烟测试。
// 只通过 UnifiedFrontendMap 公开 API 与契约 §2 约定的内部语义断言；Release 下禁用 assert。
#include "fast_livo2_core/core/unified_frontend_map.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

using namespace embodied_navigation::live_frontend;
namespace umap = embodied_navigation::unified_map;

namespace {

constexpr double kDeg = 3.14159265358979323846 / 180.0;

struct TestReport {
    int checks = 0;
    int failures = 0;
    void expect(bool ok, const std::string &msg) {
        ++checks;
        if (!ok) {
            ++failures;
            std::cerr << "[FAIL] " << msg << "\n";
        }
    }
};

bool near(double a, double b, double tol) { return std::abs(a - b) <= tol; }

Eigen::Isometry3d make_pose(const Eigen::Vector3d &t = Eigen::Vector3d::Zero(),
                            const Eigen::Vector3d &axis = Eigen::Vector3d::UnitZ(),
                            double angle_rad = 0.0) {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    if (angle_rad != 0.0) T.linear() = Eigen::AngleAxisd(angle_rad, axis.normalized()).toRotationMatrix();
    T.translation() = t;
    return T;
}

using PointList = std::vector<Eigen::Vector3d>;

Eigen::Vector3d wall_center(const PointList &pts) {
    Eigen::Vector3d c = Eigen::Vector3d::Zero();
    for (const auto &p : pts) c += p;
    return c / static_cast<double>(pts.size());
}

// y=y0 平面内的实体方墙：x,z∈[0.05,0.45] 步长 0.05，共 81 点，全部落在 0.5m 体素 (0,4,0)。
PointList wall_plane_y(double y0) {
    PointList pts;
    for (int i = 0; i < 9; ++i) {
        for (int j = 0; j < 9; ++j) pts.emplace_back(0.05 + 0.05 * i, y0, 0.05 + 0.05 * j);
    }
    return pts;
}

// x=x0 平面内的实体方墙：y,z∈[0.05,0.45] 步长 0.05，共 81 点，全部落在 0.5m 体素 (4,0,0)。
PointList wall_plane_x(double x0) {
    PointList pts;
    for (int i = 0; i < 9; ++i) {
        for (int j = 0; j < 9; ++j) pts.emplace_back(x0, 0.05 + 0.05 * i, 0.05 + 0.05 * j);
    }
    return pts;
}

// y=y0 平面内的“门洞墙”：x∈[0.04,0.12]∪[0.38,0.46] 步长 0.02，z∈[0.04,0.46] 步长 0.03，共 150 点；
// 中间 x∈(0.12,0.38) 为约 0.26m 宽无支撑门洞。点不落在支撑格边界上，
// 经 3x3 膨胀 1 后仍保证门洞内存在整行空格（v≈0 处），用于检验 mask/footprint 拒穿。
PointList hole_wall_plane_y(double y0) {
    std::vector<double> xs;
    for (int i = 0; i < 5; ++i) xs.push_back(0.04 + 0.02 * i);
    for (int i = 0; i < 5; ++i) xs.push_back(0.38 + 0.02 * i);
    PointList pts;
    for (double x : xs) {
        for (int j = 0; j < 15; ++j) pts.emplace_back(x, y0, 0.04 + 0.03 * j);
    }
    return pts;
}

UnifiedFrontendMapConfig make_ray_config() {
    UnifiedFrontendMapConfig cfg;
    cfg.voxel_size_m = 0.5;
    cfg.active_min_hits = 2;
    cfg.verify_min_hits = 3;
    cfg.verify_span_ns = 500'000'000;
    cfg.active_cov_inflation = 4.0;
    cfg.occlusion_margin_m = 0.25;
    cfg.min_pass_cos = 0.20;
    cfg.min_clear_range_m = 0.30;
    cfg.ray_max_range_m = 20.0;
    cfg.ray_angular_resolution_rad = 0.01;
    cfg.dispute_passes = 1;
    cfg.archive_passes = 2;
    cfg.support_margin_m = 0.05;
    cfg.freeze_min_points = 100000; // 隔离几何冻结，专注穿空/恢复/重置流程。
    return cfg;
}

void add_world_points(FrameMapCommitBatch &batch, const PointList &pts_W,
                      const Eigen::Isometry3d &T_W_I, bool candidate,
                      uint64_t surface_id, size_t &next_index) {
    const Eigen::Isometry3d T_I_W = T_W_I.inverse();
    for (const auto &p_W : pts_W) {
        FrameMapCommitBatch::PointSampleI s;
        s.point_index = next_index++;
        s.surface_id = surface_id;
        s.point_I = T_I_W * p_W;
        s.cov_I = Eigen::Matrix3d::Identity() * 1e-4;
        s.static_prior = 0.5;
        (candidate ? batch.candidate_lidar_points : batch.static_lidar_points).push_back(s);
    }
}

FrameMapCommitBatch make_batch(const UnifiedFrontendMap &map, CommitMode mode,
                               uint64_t keyframe_id, int64_t stamp_ns,
                               const Eigen::Isometry3d &T_W_I) {
    FrameMapCommitBatch b;
    b.mode = mode;
    b.base = map.current_metadata();
    b.keyframe_id = keyframe_id;
    b.stamp_ns = stamp_ns;
    b.T_W_I = T_W_I;
    b.pose_cov = Eigen::Matrix<double, 6, 6>::Identity() * 1e-4;
    b.pose_valid = true;
    b.extrinsic_valid = true;
    b.lidar_admitted = true;
    b.visual_admitted = false;
    return b;
}

// 追加一条“实测穿空”射线：measured_returns 提供 valid 的真实起点/终点，rays 标记 is_hit=false。
void add_free_ray(FrameMapCommitBatch &b, const Eigen::Isometry3d &T_W_I, uint64_t surface_id,
                  uint64_t scan_stamp_ns, const Eigen::Vector3d &origin_W,
                  const Eigen::Vector3d &hit_W, bool valid = true) {
    const Eigen::Isometry3d T_I_W = T_W_I.inverse();
    DeskewedReturn r;
    r.scan_stamp_ns = scan_stamp_ns;
    r.stamp_ns = b.stamp_ns;
    r.origin_I = T_I_W * origin_W;
    r.hit_I = T_I_W * hit_W;
    r.valid = valid;
    const size_t idx = b.measured_returns.size();
    b.measured_returns.push_back(r);
    FrameMapCommitBatch::RayAssociation a;
    a.return_index = idx;
    a.surface_id = surface_id;
    a.is_hit = false;
    b.rays.push_back(a);
}

bool same_meta(const umap::SnapshotMetadata &a, const umap::SnapshotMetadata &b) {
    return a.snapshot_id == b.snapshot_id && a.base_snapshot_id == b.base_snapshot_id &&
           a.reset_generation == b.reset_generation && a.pose_revision == b.pose_revision &&
           a.observation_watermark == b.observation_watermark &&
           a.geometry_dependencies_hash == b.geometry_dependencies_hash &&
           a.correction_reference_keyframe_id == b.correction_reference_keyframe_id &&
           a.calibration_revision == b.calibration_revision;
}

umap::VoxelKey voxel_of(const Eigen::Vector3d &p_W, double voxel_size) {
    const double inv = 1.0 / voxel_size;
    return umap::VoxelKey{static_cast<int64_t>(std::floor(p_W.x() * inv)),
                          static_cast<int64_t>(std::floor(p_W.y() * inv)),
                          static_cast<int64_t>(std::floor(p_W.z() * inv))};
}

const SurfacePrimitiveView *find_surface_any(const FrozenFrontendMapView &view,
                                             const Eigen::Vector3d &center, double tol = 0.1) {
    for (const auto &s : view.tracking_surfaces) {
        if ((s.center_W - center).norm() <= tol) return &s;
    }
    for (const auto &s : view.pending_surfaces) {
        if ((s.center_W - center).norm() <= tol) return &s;
    }
    return nullptr;
}

// 校验视图与生命周期摘要一致、索引自洽。
void expect_view_consistent(TestReport &t, const UnifiedFrontendMap &map,
                            const FrozenFrontendMapView &view, size_t expected_keyframes,
                            const std::string &tag) {
    const auto summary = map.lifecycle_summary();
    t.expect(same_meta(view.meta, map.current_metadata()), tag + ": view.meta==current_metadata");
    size_t cand = 0, act = 0, ver = 0, dis = 0, arc = 0;
    bool seen_active = false;
    for (const auto &s : view.tracking_surfaces) {
        t.expect(s.surface_id != 0 && s.center_W.allFinite() && s.normal_W.allFinite() &&
                     s.tangent_frame.has_valid_basis && s.occupied_voxels.size() <= 128,
                 tag + ": tracking 面字段合法");
        if (s.state == umap::LifecycleState::Verified) {
            t.expect(!seen_active, tag + ": tracking 中 Verified 排在 Active 之前");
            ++ver;
            t.expect(near(s.tracking_variance_scale, 1.0, 1e-9), tag + ": Verified 缩放=1");
        } else if (s.state == umap::LifecycleState::Active) {
            seen_active = true;
            ++act;
            t.expect(near(s.tracking_variance_scale, map.config().active_cov_inflation, 1e-9),
                     tag + ": Active 缩放=active_cov_inflation");
        } else {
            t.expect(false, tag + ": tracking 面状态必须为 Active/Verified");
        }
    }
    for (const auto &s : view.pending_surfaces) {
        t.expect(s.surface_id != 0 && s.center_W.allFinite() && s.normal_W.allFinite() &&
                     s.tangent_frame.has_valid_basis && s.occupied_voxels.size() <= 128,
                 tag + ": pending 面字段合法");
        if (s.state == umap::LifecycleState::Candidate) ++cand;
        else if (s.state == umap::LifecycleState::Disputed) ++dis;
        else if (s.state == umap::LifecycleState::Archived) ++arc;
        else t.expect(false, tag + ": pending 面状态必须为 Candidate/Disputed/Archived");
        t.expect(view.id_to_index.find(s.surface_id) == view.id_to_index.end(),
                 tag + ": pending 面不在 id_to_index");
    }
    t.expect(summary.candidate == cand && summary.active == act && summary.verified == ver &&
                 summary.disputed == dis && summary.archived == arc,
             tag + ": lifecycle_summary 各状态计数与 view 一致");
    t.expect(summary.keyframes == expected_keyframes, tag + ": lifecycle_summary.keyframes 与提交数一致");
    t.expect(view.id_to_index.size() == view.tracking_surfaces.size(), tag + ": id_to_index 仅含 tracking");
    for (size_t i = 0; i < view.tracking_surfaces.size(); ++i) {
        const auto &s = view.tracking_surfaces[i];
        const auto it = view.id_to_index.find(s.surface_id);
        t.expect(it != view.id_to_index.end() && it->second == i, tag + ": id_to_index 映射正确");
    }
    for (const auto &entry : view.voxel_to_indices) {
        for (size_t idx : entry.second) {
            t.expect(idx < view.tracking_surfaces.size(), tag + ": voxel_to_indices 下标不越界");
        }
    }
    for (size_t i = 0; i < view.tracking_surfaces.size(); ++i) {
        const auto &s = view.tracking_surfaces[i];
        const auto key = voxel_of(s.center_W, view.config.voxel_size_m);
        const auto it = view.voxel_to_indices.find(key);
        t.expect(it != view.voxel_to_indices.end() &&
                     std::find(it->second.begin(), it->second.end(), i) != it->second.end(),
                 tag + ": voxel_to_indices 覆盖 tracking 面中心体素");
    }
}

// 用 3 次独立扫描（1.0s/1.2s/1.6s、跨视角）把单墙建成 Verified，返回面编号；失败返回 0。
uint64_t seed_verified_wall(TestReport &t, UnifiedFrontendMap &map, const PointList &wall,
                            int64_t t0, const std::string &tag) {
    const Eigen::Vector3d center = wall_center(wall);
    const Eigen::Isometry3d poses[3] = {
        make_pose(),
        make_pose(Eigen::Vector3d(0.08, -0.03, 0.02), Eigen::Vector3d::UnitZ(), 1.0 * kDeg),
        make_pose(Eigen::Vector3d(0.16, 0.02, -0.01), Eigen::Vector3d::UnitY(), -1.5 * kDeg)};
    uint64_t sid = 0;
    for (int i = 0; i < 3; ++i) {
        const CommitMode mode = i == 2 ? CommitMode::Tracking : CommitMode::Bootstrap;
        auto b = make_batch(map, mode, static_cast<uint64_t>(i + 1), t0 + i * 300'000'000LL, poses[i]);
        size_t idx = 0;
        add_world_points(b, wall, poses[i], i < 2, i < 2 ? 0ULL : sid, idx);
        t.expect(map.commit_frame_observations(b), tag + ": 种子扫描" + std::to_string(i + 1) + " 提交成功");
        const auto v = map.acquire_read_view();
        const auto *s = find_surface_any(v, center);
        if (s == nullptr) {
            t.expect(false, tag + ": 种子后找不到物理面");
            return 0;
        }
        sid = s->surface_id;
    }
    const auto v = map.acquire_read_view();
    t.expect(v.tracking_surfaces.size() == 1 && v.pending_surfaces.empty() &&
                 v.tracking_surfaces[0].state == umap::LifecycleState::Verified &&
                 v.tracking_surfaces[0].capture_count == 3 && v.tracking_surfaces[0].first_hit_ns == t0 &&
                 v.tracking_surfaces[0].last_hit_ns == t0 + 600'000'000,
             tag + ": 种子应建成 Verified（3 次独立命中/600ms/跨视角）");
    return sid;
}

// 同图两墙分别位于体素 (0,4,0) 与 (4,0,0)，3 次独立扫描后两面均 Verified。
bool seed_two_verified_walls(TestReport &t, UnifiedFrontendMap &map, const PointList &wall1,
                             const PointList &wall2, int64_t t0, uint64_t &id1, uint64_t &id2) {
    const Eigen::Vector3d c1 = wall_center(wall1), c2 = wall_center(wall2);
    const Eigen::Isometry3d poses[3] = {
        make_pose(),
        make_pose(Eigen::Vector3d(0.08, -0.03, 0.02), Eigen::Vector3d::UnitZ(), 1.0 * kDeg),
        make_pose(Eigen::Vector3d(0.16, 0.02, -0.01), Eigen::Vector3d::UnitY(), -1.5 * kDeg)};
    uint64_t ids[2] = {0, 0};
    for (int i = 0; i < 3; ++i) {
        const CommitMode mode = i == 2 ? CommitMode::Tracking : CommitMode::Bootstrap;
        auto b = make_batch(map, mode, static_cast<uint64_t>(i + 1), t0 + i * 300'000'000LL, poses[i]);
        size_t idx = 0;
        if (i < 2) {
            add_world_points(b, wall1, poses[i], true, 0, idx);
            add_world_points(b, wall2, poses[i], true, 0, idx);
        } else {
            add_world_points(b, wall1, poses[i], false, ids[0], idx);
            add_world_points(b, wall2, poses[i], false, ids[1], idx);
        }
        t.expect(map.commit_frame_observations(b), "双墙种子/" + std::to_string(i + 1) + ": 提交成功");
        const auto v = map.acquire_read_view();
        const auto *s1 = find_surface_any(v, c1);
        const auto *s2 = find_surface_any(v, c2);
        if (s1 == nullptr || s2 == nullptr) {
            t.expect(false, "双墙种子: 两面墙均存在");
            return false;
        }
        ids[0] = s1->surface_id;
        ids[1] = s2->surface_id;
    }
    const auto v = map.acquire_read_view();
    t.expect(v.tracking_surfaces.size() == 2 && v.pending_surfaces.empty() &&
                 v.tracking_surfaces[0].state == umap::LifecycleState::Verified &&
                 v.tracking_surfaces[1].state == umap::LifecycleState::Verified,
             "双墙种子: 两面均 Verified");
    id1 = ids[0];
    id2 = ids[1];
    return true;
}

// 场景 1：ray 参数保持默认 0 时，合法穿空射线也必须被完全忽略，永不 Disputed/Archived。
void test_zero_ray_config_never_evicts(TestReport &t) {
    UnifiedFrontendMapConfig cfg = make_ray_config();
    cfg.ray_max_range_m = 0.0;
    cfg.ray_angular_resolution_rad = 0.0;
    UnifiedFrontendMap map(cfg);
    const uint64_t sid = seed_verified_wall(t, map, wall_plane_y(2.25), 1'000'000'000, "零参数穿空");
    if (sid == 0) return;
    const double log_before = map.acquire_read_view().tracking_surfaces[0].occupancy_log_odds;
    t.expect(near(log_before, 3.0 * 0.85, 1e-9), "零参数穿空: 三帧命中 log_odds=2.55");
    for (int i = 0; i < 3; ++i) {
        const Eigen::Isometry3d pose = make_pose(Eigen::Vector3d(0.03 * i, 0.0, 0.0));
        auto b = make_batch(map, CommitMode::Tracking, static_cast<uint64_t>(10 + i),
                            2'000'000'000LL + i * 100'000'000LL, pose);
        add_free_ray(b, pose, sid, 2'000'000'000ULL + i * 100'000'000ULL,
                     Eigen::Vector3d(0.25, 0.0, 0.25), Eigen::Vector3d(0.25, 5.0, 0.25));
        const std::string tag = "零参数穿空/" + std::to_string(i);
        t.expect(map.commit_frame_observations(b), tag + ": 穿空 batch 提交成功");
        const auto v = map.acquire_read_view();
        expect_view_consistent(t, map, v, static_cast<size_t>(3 + i + 1), tag);
        t.expect(v.tracking_surfaces.size() == 1 && v.pending_surfaces.empty(), tag + ": 面仍在 tracking");
        if (v.tracking_surfaces.size() == 1) {
            const auto &s = v.tracking_surfaces[0];
            t.expect(s.surface_id == sid && s.state == umap::LifecycleState::Verified,
                     tag + ": 保持 Verified，未进入 Disputed/Archived");
            t.expect(s.independent_passes == 0, tag + ": independent_passes 不增");
            t.expect(near(s.occupancy_log_odds, log_before, 1e-9), tag + ": log_odds 不变");
        }
    }
}

// 场景 2：近景遮挡、掠射、超量程、支撑边界/门洞与足迹越界射线一律忽略。
void test_free_ray_guards_ignore(TestReport &t) {
    const UnifiedFrontendMapConfig cfg = make_ray_config();
    UnifiedFrontendMap map(cfg);
    const PointList wall = hole_wall_plane_y(2.25); // 中心 (0.25,2.25,0.25)；门洞在 x∈(0.15,0.35)
    const uint64_t sid = seed_verified_wall(t, map, wall, 1'000'000'000, "穿空保护");
    if (sid == 0) return;
    const auto v0 = map.acquire_read_view();
    t.expect(v0.tracking_surfaces.size() == 1, "穿空保护: 种子后有 1 个 tracking 面");
    if (v0.tracking_surfaces.size() != 1) return;
    const auto &s0 = v0.tracking_surfaces[0];
    const double log_before = s0.occupancy_log_odds;
    const Eigen::Vector3d anchor = s0.tangent_frame.anchor_W;
    const Eigen::Vector3d e2 = s0.tangent_frame.e2_W; // 沿墙面水平方向（可能 ±X）
    const Eigen::Vector3d e2h(e2.x(), 0.0, e2.z());
    auto at_v = [&](double v) { return anchor + v * e2h; }; // 墙面上切向 v 对应的世界点（y=2.25）
    auto ray_at = [&](const Eigen::Vector3d &xs) {
        return std::make_pair(Eigen::Vector3d(xs.x(), 0.0, xs.z()), Eigen::Vector3d(xs.x(), 5.0, xs.z()));
    };
    const double sin_g = std::sqrt(1.0 - 0.15 * 0.15);
    struct GuardCase { std::string name; Eigen::Vector3d origin; Eigen::Vector3d hit; };
    std::vector<GuardCase> cases;
    { const auto p = at_v(0.0); cases.push_back({"近景遮挡 r_hit<r_s", Eigen::Vector3d(p.x(), 0.0, p.z()), Eigen::Vector3d(p.x(), 1.0, p.z())}); }
    cases.push_back({"掠射 |u·n|<min_pass_cos", Eigen::Vector3d(0.25, 0.0, 0.25),
                     Eigen::Vector3d(0.25 + 18.0 * sin_g, 18.0 * 0.15, 0.25)});
    { auto rg = ray_at(at_v(0.0)); cases.push_back({"超量程 r_hit>ray_max_range", Eigen::Vector3d(rg.first.x(), 0.0, rg.first.z()), Eigen::Vector3d(rg.first.x(), 25.0, rg.first.z())}); }
    { auto rg = ray_at(at_v(0.0)); cases.push_back({"过短 r_hit<=min_clear_range", Eigen::Vector3d(rg.first.x(), 0.0, rg.first.z()), Eigen::Vector3d(rg.first.x(), 0.20, rg.first.z())}); }
    cases.push_back({"表面后方 r_s<=min_clear_range", Eigen::Vector3d(0.25, 3.0, 0.25), Eigen::Vector3d(0.25, 5.0, 0.25)});
    { auto rg = ray_at(at_v(0.40)); cases.push_back({"支撑边界外 uv 超 bbox", rg.first, rg.second}); }
    { auto rg = ray_at(at_v(0.0)); cases.push_back({"支撑门洞中心 mask 未命中", rg.first, rg.second}); }
    // v=-0.10 的中心格在 mask 内，但 +fp=0.0725 落到 v=-0.0275 的门洞空格（row 3 未命中）。
    { auto rg = ray_at(at_v(-0.10)); cases.push_back({"足迹越界 中心命中但四正方向进洞", rg.first, rg.second}); }
    for (size_t i = 0; i < cases.size(); ++i) {
        const std::string tag = "穿空保护/" + cases[i].name;
        const int64_t stamp = 2'000'000'000LL + static_cast<int64_t>(i) * 50'000'000LL;
        auto b = make_batch(map, CommitMode::Tracking, static_cast<uint64_t>(10 + i), stamp, make_pose());
        add_free_ray(b, make_pose(), sid, static_cast<uint64_t>(stamp), cases[i].origin, cases[i].hit);
        t.expect(map.commit_frame_observations(b), tag + ": batch 提交成功");
        const auto v = map.acquire_read_view();
        expect_view_consistent(t, map, v, 3 + i + 1, tag);
        t.expect(v.tracking_surfaces.size() == 1 && v.pending_surfaces.empty(), tag + ": 面仍在 tracking");
        if (v.tracking_surfaces.size() == 1) {
            const auto &s = v.tracking_surfaces[0];
            t.expect(s.surface_id == sid && s.state == umap::LifecycleState::Verified,
                     tag + ": 保持 Verified");
            t.expect(s.independent_passes == 0 && near(s.occupancy_log_odds, log_before, 1e-9),
                     tag + ": 未计穿空且 log_odds 不变");
        }
    }
}

// 场景 3：正参数无遮挡正交穿空：Verified -> Disputed（tracking 移除）-> 不同视角/扫描 -> Archived。
// 同图保留第二面 Verified 墙作为 tracking 锚面：S1 进入 Disputed/Archived 后 Tracking 提交仍合法。
void test_free_ray_eviction_and_archive(TestReport &t) {
    const UnifiedFrontendMapConfig cfg = make_ray_config();
    UnifiedFrontendMap map(cfg);
    const PointList wall1 = wall_plane_y(2.25);
    const PointList wall2 = wall_plane_x(2.25);
    uint64_t id1 = 0, id2 = 0;
    if (!seed_two_verified_walls(t, map, wall1, wall2, 1'000'000'000, id1, id2)) return;
    const Eigen::Vector3d c1 = wall_center(wall1);
    auto v0 = map.acquire_read_view();
    const auto *s1_0 = find_surface_any(v0, c1);
    if (s1_0 == nullptr) { t.expect(false, "穿空归档: 种子后找不到 S1"); return; }
    const double log0 = s1_0->occupancy_log_odds;
    const uint64_t ver0 = s1_0->version;
    t.expect(v0.tracking_surfaces.size() == 2 && near(log0, 3.0 * 0.85, 1e-9),
             "穿空归档: 两面 tracking 且 S1 log_odds=2.55");
    // 第一次穿空：同一扫描头 3 条切片射线（Ouster 3 切片），每面只计一次穿空。
    {
        auto b = make_batch(map, CommitMode::Tracking, 10, 2'000'000'000, make_pose());
        for (double x : {0.25, 0.20, 0.30}) {
            add_free_ray(b, make_pose(), id1, 2'000'000'000ULL, Eigen::Vector3d(x, 0.0, 0.25),
                         Eigen::Vector3d(x, 5.0, 0.25));
        }
        t.expect(map.commit_frame_observations(b), "穿空归档/首次: 提交成功");
    }
    auto v1 = map.acquire_read_view();
    expect_view_consistent(t, map, v1, 4, "穿空归档/Disputed");
    const auto *p1 = find_surface_any(v1, c1);
    t.expect(v1.tracking_surfaces.size() == 1 && v1.pending_surfaces.size() == 1 &&
                 v1.tracking_surfaces[0].surface_id == id2 && p1 != nullptr,
             "穿空归档/首次: S1 移出 tracking，S2 保留 tracking");
    if (p1 == nullptr) return;
    t.expect(p1->surface_id == id1 && p1->state == umap::LifecycleState::Disputed &&
                 p1->independent_passes == 1 && p1->capture_count == 0 && p1->first_hit_ns == 0 &&
                 p1->last_hit_ns == 0,
             "穿空归档/首次: Disputed、同 scan 3 切片只计 1 次穿空、命中计数与首末时间清零");
    t.expect(near(p1->occupancy_log_odds, log0 - 1.20, 1e-9) && p1->version > ver0,
             "穿空归档/首次: log_odds -= 1.20 且 version 递增");
    t.expect(v1.id_to_index.size() == 1 && v1.id_to_index.count(id1) == 0, "穿空归档/首次: 索引仅含 S2");
    // 第二次穿空：真正不同视角（位姿平移 0.20 m 且绕 Z 旋转 6°，射线起点与方向随之改变，
    // 仍穿过 S1 中心以保证支撑/足迹合法）-> Archived；S2 仍提供 tracking。
    {
        const double rot = 6.0 * kDeg;
        const Eigen::Isometry3d pose =
            make_pose(Eigen::Vector3d(0.20, 0.0, 0.0), Eigen::Vector3d::UnitZ(), rot);
        const Eigen::Vector3d dir(-std::sin(rot), std::cos(rot), 0.0);
        const Eigen::Vector3d c1_W(0.25, 2.25, 0.25);
        const Eigen::Vector3d origin = c1_W - (2.25 / std::cos(rot)) * dir;
        const Eigen::Vector3d hit = c1_W + (2.75 / std::cos(rot)) * dir;
        auto b = make_batch(map, CommitMode::Tracking, 11, 2'100'000'000, pose);
        add_free_ray(b, pose, id1, 2'100'000'000ULL, origin, hit);
        t.expect(map.commit_frame_observations(b), "穿空归档/二次: 提交成功");
    }
    auto v2 = map.acquire_read_view();
    expect_view_consistent(t, map, v2, 5, "穿空归档/Archived");
    const auto *p2 = find_surface_any(v2, c1);
    t.expect(v2.tracking_surfaces.size() == 1 && v2.pending_surfaces.size() == 1 && p2 != nullptr,
             "穿空归档/二次: S1 在 pending，S2 仍在 tracking");
    if (p2 == nullptr) return;
    t.expect(p2->surface_id == id1 && p2->state == umap::LifecycleState::Archived &&
                 p2->independent_passes == 2,
             "穿空归档/二次: 状态 Archived、independent_passes==2");
    t.expect(near(p2->occupancy_log_odds, log0 - 2.40, 1e-9) && p2->version > p1->version,
             "穿空归档/二次: log_odds 再 -= 1.20 且 version 递增");
}

// 场景 4：Disputed 被新独立命中恢复为 Active（显式附着 + pending 隐式匹配两条路径）。
void test_disputed_recovery_active(TestReport &t) {
    const UnifiedFrontendMapConfig cfg = make_ray_config();
    UnifiedFrontendMap map(cfg);
    const PointList wall1 = wall_plane_y(2.25); // 中心 (0.25,2.25,0.25)
    const PointList wall2 = wall_plane_x(2.25); // 中心 (2.25,0.25,0.25)，始终保留为 tracking 锚面
    const Eigen::Vector3d c1 = wall_center(wall1), c2 = wall_center(wall2);
    uint64_t id1 = 0, id2 = 0;
    if (!seed_two_verified_walls(t, map, wall1, wall2, 1'000'000'000, id1, id2)) return;
    // 只对 S1 发射正交穿空 -> S1 Disputed，S2 仍 Verified。
    {
        auto b = make_batch(map, CommitMode::Tracking, 4, 2'000'000'000, make_pose());
        add_free_ray(b, make_pose(), id1, 2'000'000'000ULL, Eigen::Vector3d(0.25, 0.0, 0.25),
                     Eigen::Vector3d(0.25, 5.0, 0.25));
        t.expect(map.commit_frame_observations(b), "恢复/Disputed: 穿空提交成功");
    }
    auto v1 = map.acquire_read_view();
    expect_view_consistent(t, map, v1, 4, "恢复/Disputed");
    const auto *p1 = find_surface_any(v1, c1);
    t.expect(p1 != nullptr && p1->state == umap::LifecycleState::Disputed && p1->capture_count == 0 &&
                 p1->first_hit_ns == 0 && p1->last_hit_ns == 0 && p1->independent_passes == 1,
             "恢复/Disputed: S1 进入 Disputed 且命中清零、穿空计 1");
    t.expect(v1.tracking_surfaces.size() == 1 && v1.tracking_surfaces[0].surface_id == id2 &&
                 v1.tracking_surfaces[0].state == umap::LifecycleState::Verified,
             "恢复/Disputed: S2 仍在 tracking 且 Verified");
    const uint64_t disputed_version = p1 != nullptr ? p1->version : 0;
    auto recovery_batch = [&](uint64_t kf, int64_t stamp, const Eigen::Isometry3d &pose,
                              bool explicit_id_for_s1) {
        auto b = make_batch(map, CommitMode::Tracking, kf, stamp, pose);
        size_t idx = 0;
        add_world_points(b, wall2, pose, false, id2, idx);
        if (explicit_id_for_s1) add_world_points(b, wall1, pose, false, id1, idx);
        else add_world_points(b, wall1, pose, true, 0, idx);
        return b;
    };
    // 恢复命中 1：static + surface_id=id1 显式附着 Disputed 面；capture=1 仍 Disputed。
    {
        auto b = recovery_batch(5, 2'200'000'000,
                                make_pose(Eigen::Vector3d(0.08, -0.03, 0.02), Eigen::Vector3d::UnitZ(), 1.0 * kDeg), true);
        t.expect(map.commit_frame_observations(b), "恢复/命中1: 显式附着提交成功");
    }
    auto v2 = map.acquire_read_view();
    expect_view_consistent(t, map, v2, 5, "恢复/命中1");
    const auto *p2 = find_surface_any(v2, c1);
    t.expect(p2 != nullptr && p2->state == umap::LifecycleState::Disputed && p2->capture_count == 1 &&
                 p2->first_hit_ns == 2'200'000'000 && p2->last_hit_ns == 2'200'000'000,
             "恢复/命中1: 新独立命中重新累计（capture=1，仍 Disputed，first/last 重置）");
    t.expect(v2.tracking_surfaces.size() == 1 && v2.tracking_surfaces[0].surface_id == id2,
             "恢复/命中1: S1 仍不在 tracking");
    // 恢复命中 2：surface_id=0 走 pending 隐式匹配；capture=2 且几何合格 -> Active 恢复。
    {
        auto b = recovery_batch(6, 2'400'000'000,
                                make_pose(Eigen::Vector3d(0.16, 0.02, -0.01), Eigen::Vector3d::UnitY(), -1.5 * kDeg), false);
        t.expect(map.commit_frame_observations(b), "恢复/命中2: 隐式 pending 匹配提交成功");
    }
    auto v3 = map.acquire_read_view();
    expect_view_consistent(t, map, v3, 6, "恢复/Active");
    const auto *p3 = find_surface_any(v3, c1);
    t.expect(p3 != nullptr && p3->state == umap::LifecycleState::Active && p3->capture_count == 2 &&
                 p3->independent_passes == 0 && p3->first_hit_ns == 2'200'000'000 &&
                 p3->last_hit_ns == 2'400'000'000 && p3->version > disputed_version &&
                 near(p3->tracking_variance_scale, 4.0, 1e-9),
             "恢复/命中2: 恢复 Active（清 free 计数、version 递增、方差放大）");
    t.expect(v3.tracking_surfaces.size() == 2 && v3.pending_surfaces.empty() &&
                 v3.tracking_surfaces[0].surface_id == id2 &&
                 v3.tracking_surfaces[0].state == umap::LifecycleState::Verified &&
                 v3.tracking_surfaces[1].surface_id == id1 &&
                 v3.tracking_surfaces[1].state == umap::LifecycleState::Active,
             "恢复/命中2: tracking 顺序 Verified(S2) 在前、Active(S1) 在后");
}

// 场景 5：reset 代际围栏（旧 view/旧 base、bootstrap 重开、surface_id 复位、旧视图不可变）。
void test_reset_generation_fence(TestReport &t) {
    const UnifiedFrontendMapConfig cfg = make_ray_config();
    UnifiedFrontendMap map(cfg);
    const PointList wall = wall_plane_y(2.25);
    const uint64_t sid = seed_verified_wall(t, map, wall, 1'000'000'000, "reset围栏");
    if (sid == 0) return;
    const auto old_view = map.acquire_read_view();
    const auto old_meta = map.current_metadata();
    t.expect(old_view.tracking_surfaces.size() == 1 && old_view.tracking_surfaces[0].surface_id == sid,
             "reset围栏: reset 前 1 个 Verified 面");
    auto make_old_base_batch = [&](uint64_t kf, int64_t stamp) {
        auto b = make_batch(map, CommitMode::Tracking, kf, stamp, make_pose());
        b.base = old_view.meta; // 旧代视图元数据
        size_t idx = 0;
        add_world_points(b, wall, make_pose(), false, sid, idx);
        return b;
    };
    map.trigger_reset();
    const auto reset_view = map.acquire_read_view();
    const auto reset_meta = map.current_metadata();
    const auto reset_summary = map.lifecycle_summary();
    t.expect(reset_meta.reset_generation == old_meta.reset_generation + 1, "reset围栏: reset_generation+1");
    t.expect(reset_meta.snapshot_id > old_meta.snapshot_id, "reset围栏: snapshot_id 递增");
    t.expect(reset_summary.keyframes == 0 && reset_summary.candidate == 0 && reset_summary.active == 0 &&
                 reset_summary.verified == 0 && reset_summary.disputed == 0 && reset_summary.archived == 0,
             "reset围栏: 空图（keyframes 与各状态计数归零）");
    t.expect(reset_view.bootstrap_allowed, "reset围栏: reset 后 bootstrap_allowed=true");
    t.expect(reset_view.meta.reset_generation == reset_meta.reset_generation &&
                 reset_view.tracking_surfaces.empty() && reset_view.pending_surfaces.empty() &&
                 reset_view.id_to_index.empty() && reset_view.voxel_to_indices.empty(),
             "reset围栏: 发布空 view 且 meta 为新一代");
    t.expect(same_meta(old_view.meta, old_meta) && old_view.tracking_surfaces.size() == 1,
             "reset围栏: 旧视图 meta 与内容仍旧");
    const auto old_hit = UnifiedFrontendMap::query_surface_correspondence(
        old_view, old_view.tracking_surfaces[0].center_W, Eigen::Matrix3d::Identity() * 1e-4);
    t.expect(old_hit.found, "reset围栏: 旧视图冻结内容仍可查询");
    // 旧 view base 提交必须被拒且整图不变。
    t.expect(!map.commit_frame_observations(make_old_base_batch(50, 3'000'000'000)),
             "reset围栏: 旧 base 提交返回 false");
    t.expect(same_meta(reset_meta, map.current_metadata()), "reset围栏: 旧 base 被拒不改 meta");
    auto after_reject = map.acquire_read_view();
    t.expect(after_reject.tracking_surfaces.empty() && after_reject.pending_surfaces.empty() &&
                 map.lifecycle_summary().keyframes == 0,
             "reset围栏: 旧 base 被拒不改运行时/空图");
    // 新代 base 用 Bootstrap 成功，surface_id 重新从 1 起。
    {
        auto b = make_batch(map, CommitMode::Bootstrap, 1, 3'100'000'000, make_pose());
        size_t idx = 0;
        add_world_points(b, wall, make_pose(), true, 0, idx);
        t.expect(map.commit_frame_observations(b), "reset围栏: 新 base Bootstrap 提交成功");
    }
    auto new_view = map.acquire_read_view();
    expect_view_consistent(t, map, new_view, 1, "reset围栏/新代");
    t.expect(new_view.meta.reset_generation == reset_meta.reset_generation, "reset围栏: 新代保持 reset_generation");
    t.expect(new_view.meta.snapshot_id > reset_meta.snapshot_id, "reset围栏: 新代提交推进 snapshot_id");
    t.expect(new_view.pending_surfaces.size() == 1 && new_view.pending_surfaces[0].surface_id == 1 &&
                 new_view.pending_surfaces[0].state == umap::LifecycleState::Candidate,
             "reset围栏: surface_id 重新从 1 起分配");
    t.expect(new_view.bootstrap_allowed, "reset围栏: 新代首帧仍允许 bootstrap");
    t.expect(same_meta(old_view.meta, old_meta), "reset围栏: 新代建立后旧视图 meta 仍旧");
    // 同代旧 snapshot_id base 也必须被拒且不变。
    const auto before_stale_snap = map.current_metadata();
    {
        auto b = make_batch(map, CommitMode::Bootstrap, 2, 3'200'000'000, make_pose());
        b.base = reset_view.meta; // 同 reset_generation 但旧 snapshot_id
        size_t idx = 0;
        add_world_points(b, wall, make_pose(), true, 0, idx);
        t.expect(!map.commit_frame_observations(b), "reset围栏: 同代旧 snapshot_id base 提交被拒");
        t.expect(same_meta(before_stale_snap, map.current_metadata()),
                 "reset围栏: 同代旧 snapshot base 被拒不改 meta");
    }
    // 新代建立后再用旧代 base 提交仍旧被拒且不改图。
    const auto before_old2 = map.current_metadata();
    t.expect(!map.commit_frame_observations(make_old_base_batch(51, 3'300'000'000)),
             "reset围栏: 新代建立后旧代 base 仍被拒");
    t.expect(same_meta(before_old2, map.current_metadata()) &&
                 map.acquire_read_view().pending_surfaces.size() == 1,
             "reset围栏: 旧代 base 被拒不改新代图");
}

// 场景 6：1 写线程反复提交/穿空/reset，2 读线程并发遍历视图与索引，数百轮无崩溃/死锁/越界。
void test_concurrent_read_write_smoke(TestReport &t) {
    const UnifiedFrontendMapConfig cfg = make_ray_config();
    UnifiedFrontendMap map(cfg);
    const PointList wall1 = wall_plane_y(2.25);
    const PointList wall2 = wall_plane_x(2.25);
    const Eigen::Vector3d c1 = wall_center(wall1), c2 = wall_center(wall2);
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<bool> writer_done{false};
    std::atomic<int> writer_failures{0};
    std::atomic<int> writer_successes{0};
    std::atomic<int> reader_errors{0};
    std::atomic<int> reader_iterations{0};
    std::atomic<int> writer_final_successes{0};
    std::atomic<uint64_t> writer_final_generation{0};
    constexpr int kWriterRounds = 120;
    constexpr int kResetEvery = 30;
    constexpr int64_t kBaseStamp = 10'000'000'000LL;
    auto writer_fn = [&]() {
        ready.fetch_add(1);
        while (!go.load()) std::this_thread::yield();
        uint64_t kf = 0;
        int64_t stamp = kBaseStamp;
        int successes_since_reset = 0;
        for (int round = 0; round < kWriterRounds; ++round) {
            if (round > 0 && round % kResetEvery == 0) {
                map.trigger_reset();
                successes_since_reset = 0;
                ++kf;
                stamp += 20'000'000;
                continue;
            }
            ++kf;
            stamp += 50'000'000;
            const double ph = 0.37 * round;
            const Eigen::Isometry3d pose = make_pose(
                Eigen::Vector3d(0.05 * std::sin(ph), 0.03 * std::cos(ph), 0.0),
                Eigen::Vector3d::UnitZ(), 0.01 * std::sin(ph));
            const auto view = map.acquire_read_view();
            FrameMapCommitBatch b;
            b.base = view.meta;
            b.keyframe_id = kf;
            b.stamp_ns = stamp;
            b.T_W_I = pose;
            b.pose_cov = Eigen::Matrix<double, 6, 6>::Identity() * 1e-4;
            b.pose_valid = true;
            b.extrinsic_valid = true;
            b.lidar_admitted = true;
            b.visual_admitted = false;
            const auto *s1 = find_surface_any(view, c1);
            const auto *s2 = find_surface_any(view, c2);
            const bool free_window = (round % 12 == 5 || round % 12 == 6);
            const bool can_free = s1 != nullptr &&
                (s1->state == umap::LifecycleState::Active || s1->state == umap::LifecycleState::Verified ||
                 s1->state == umap::LifecycleState::Disputed);
            size_t idx = 0;
            bool ok = false;
            if (free_window && can_free) {
                // 纯自由穿空 batch（无点，仅射线）：S1 Active/Verified->Disputed；
                // 后续窗口位姿差小于 0.10 m/5°，不构成独立视角，保持 Disputed 而不归档。
                b.mode = CommitMode::Tracking;
                add_free_ray(b, pose, s1->surface_id, static_cast<uint64_t>(stamp),
                             Eigen::Vector3d(0.25, 0.0, 0.25), Eigen::Vector3d(0.25, 5.0, 0.25));
                ok = map.commit_frame_observations(b);
            } else {
                const bool has_tracking = !view.tracking_surfaces.empty();
                if (!has_tracking && !view.bootstrap_allowed) {
                    ++writer_failures;
                    continue;
                }
                b.mode = has_tracking ? CommitMode::Tracking : CommitMode::Bootstrap;
                auto add_wall = [&](const PointList &wall, const SurfacePrimitiveView *found) {
                    if (found != nullptr && has_tracking) {
                        add_world_points(b, wall, pose, false, found->surface_id, idx);
                    } else {
                        add_world_points(b, wall, pose, true, 0, idx);
                    }
                };
                add_wall(wall1, s1);
                add_wall(wall2, s2);
                ok = map.commit_frame_observations(b);
            }
            if (ok) {
                ++writer_successes;
                ++successes_since_reset;
            } else {
                ++writer_failures;
            }
            if (round % 10 == 0) std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        writer_final_successes.store(successes_since_reset);
        writer_final_generation.store(map.current_metadata().reset_generation);
        writer_done.store(true);
    };
    auto reader_fn = [&]() {
        ready.fetch_add(1);
        while (!go.load()) std::this_thread::yield();
        int errors = 0;
        int iters = 0;
        const Eigen::Matrix3d cov_W = Eigen::Matrix3d::Identity() * 1e-4;
        while ((!writer_done.load() || iters < 20) && iters < 200000) {
            const auto view = map.acquire_read_view();
            for (const auto &s : view.tracking_surfaces) {
                if (s.surface_id == 0 || !s.center_W.allFinite() || !s.normal_W.allFinite()) ++errors;
                if (!s.tangent_frame.has_valid_basis || s.occupied_voxels.size() > 128) ++errors;
                if (s.state != umap::LifecycleState::Active && s.state != umap::LifecycleState::Verified) ++errors;
                if (s.state == umap::LifecycleState::Verified && !near(s.tracking_variance_scale, 1.0, 1e-9)) ++errors;
                if (s.state == umap::LifecycleState::Active &&
                    !near(s.tracking_variance_scale, map.config().active_cov_inflation, 1e-9)) ++errors;
                (void)UnifiedFrontendMap::query_surface_correspondence(view, s.center_W, cov_W);
            }
            for (const auto &s : view.pending_surfaces) {
                if (s.surface_id == 0 || !s.center_W.allFinite() || !s.normal_W.allFinite()) ++errors;
                if (s.occupied_voxels.size() > 128) ++errors;
                const auto st = s.state;
                if (st != umap::LifecycleState::Candidate && st != umap::LifecycleState::Disputed &&
                    st != umap::LifecycleState::Archived) ++errors;
            }
            if (view.id_to_index.size() != view.tracking_surfaces.size()) ++errors;
            for (const auto &e : view.id_to_index) {
                if (e.second >= view.tracking_surfaces.size() ||
                    view.tracking_surfaces[e.second].surface_id != e.first) ++errors;
            }
            for (const auto &e : view.voxel_to_indices) {
                for (size_t idx : e.second) {
                    if (idx >= view.tracking_surfaces.size()) ++errors;
                }
            }
            (void)UnifiedFrontendMap::query_surface_correspondence(view, c1, cov_W);
            (void)map.current_metadata();
            (void)map.lifecycle_summary();
            ++iters;
            std::this_thread::yield();
        }
        reader_iterations.fetch_add(iters);
        reader_errors.fetch_add(errors);
    };
    std::thread writer(writer_fn);
    std::thread reader_a(reader_fn);
    std::thread reader_b(reader_fn);
    while (ready.load() < 3) std::this_thread::yield();
    go.store(true);
    writer.join();
    reader_a.join();
    reader_b.join();
    t.expect(writer_failures.load() == 0,
             "并发冒烟: 写线程无失败提交（实际 " + std::to_string(writer_failures.load()) + "）");
    t.expect(writer_successes.load() >= 100,
             "并发冒烟: 写线程成功提交足够轮次（实际 " + std::to_string(writer_successes.load()) + "）");
    t.expect(reader_errors.load() == 0,
             "并发冒烟: 读线程无崩溃/越界/字段不一致（实际错误 " + std::to_string(reader_errors.load()) + "）");
    t.expect(reader_iterations.load() >= 2,
             "并发冒烟: 读线程确实与写线程并发遍历视图（实际迭代 " + std::to_string(reader_iterations.load()) + "）");
    const auto final_view = map.acquire_read_view();
    t.expect(map.current_metadata().reset_generation == writer_final_generation.load(),
             "并发冒烟: 结束 reset_generation 与写者代际一致");
    expect_view_consistent(t, map, final_view, static_cast<size_t>(writer_final_successes.load()),
                           "并发冒烟/结束");
    // 结束后再做一次确定性提交，验证状态机仍可继续推进且结束态自洽。
    {
        const auto view = map.acquire_read_view();
        auto b = make_batch(map, CommitMode::Tracking, 10000, kBaseStamp + 10'000'000'000LL, make_pose());
        size_t idx = 0;
        if (!view.tracking_surfaces.empty()) {
            b.mode = CommitMode::Tracking;
            for (const auto &s : view.tracking_surfaces) {
                if ((s.center_W - c1).norm() < 0.1) add_world_points(b, wall1, b.T_W_I, false, s.surface_id, idx);
                else if ((s.center_W - c2).norm() < 0.1) add_world_points(b, wall2, b.T_W_I, false, s.surface_id, idx);
            }
        } else if (view.bootstrap_allowed) {
            b.mode = CommitMode::Bootstrap;
            add_world_points(b, wall1, b.T_W_I, true, 0, idx);
            add_world_points(b, wall2, b.T_W_I, true, 0, idx);
        } else {
            t.expect(false, "并发冒烟: 结束后既无 tracking 又禁止 bootstrap（状态机不应到达）");
            return;
        }
        t.expect(map.commit_frame_observations(b), "并发冒烟: 结束后确定性提交成功");
        const auto v_after = map.acquire_read_view();
        expect_view_consistent(t, map, v_after, static_cast<size_t>(writer_final_successes.load()) + 1,
                               "并发冒烟/收尾");
    }
}

} // namespace

int main() {
    TestReport t;
    test_zero_ray_config_never_evicts(t);
    test_free_ray_guards_ignore(t);
    test_free_ray_eviction_and_archive(t);
    test_disputed_recovery_active(t);
    test_reset_generation_fence(t);
    test_concurrent_read_write_smoke(t);
    if (t.failures == 0) {
        std::cout << "{\"suite\":\"unified_frontend_map_ray_reset\",\"result\":\"PASS\",\"checks\":"
                  << t.checks << "}\n";
        return 0;
    }
    std::cout << "{\"suite\":\"unified_frontend_map_ray_reset\",\"result\":\"FAIL\",\"checks\":"
              << t.checks << ",\"failures\":" << t.failures << "}\n";
    return 1;
}
