// 统一前端地图结构不变量测试：同格多槽、切面平行输运与冷启动状态机。
// 只通过 UnifiedFrontendMap 公开 API 与契约约定的内部语义断言；Release 下禁用 assert，改用显式 check。
#include "fast_livo2_core/core/unified_frontend_map.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace embodied_navigation::live_frontend;
namespace umap = embodied_navigation::unified_map;

namespace {

constexpr double kDeg = 3.14159265358979323846 / 180.0;

// 轻量显式断言：不依赖 assert（Release 下 NDEBUG 会关闭），汇总全部失败后以非零退出。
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

double angle_deg(const Eigen::Vector3d &a, const Eigen::Vector3d &b) {
    return std::acos(std::clamp(a.normalized().dot(b.normalized()), -1.0, 1.0)) / kDeg;
}

Eigen::Isometry3d make_pose(const Eigen::Vector3d &t = Eigen::Vector3d::Zero(),
                            const Eigen::Vector3d &axis = Eigen::Vector3d::UnitZ(),
                            double angle_rad = 0.0) {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    if (angle_rad != 0.0) T.linear() = Eigen::AngleAxisd(angle_rad, axis.normalized()).toRotationMatrix();
    T.translation() = t;
    return T;
}

Eigen::Vector3d rotate_about(const Eigen::Vector3d &p, const Eigen::Vector3d &pivot,
                             const Eigen::Vector3d &axis, double angle_rad) {
    return pivot + Eigen::AngleAxisd(angle_rad, axis.normalized()).toRotationMatrix() * (p - pivot);
}

using PointList = std::vector<Eigen::Vector3d>;

// 在 center 处、由 axis_u/axis_v 张成的矩形网格点。
PointList make_grid_wall(const Eigen::Vector3d &center, const Eigen::Vector3d &axis_u,
                         const Eigen::Vector3d &axis_v, double half_u, double half_v,
                         int n_u, int n_v) {
    PointList pts;
    for (int i = 0; i < n_u; ++i) {
        const double u = -half_u + 2.0 * half_u * i / (n_u - 1);
        for (int j = 0; j < n_v; ++j) {
            const double v = -half_v + 2.0 * half_v * j / (n_v - 1);
            pts.push_back(center + u * axis_u + v * axis_v);
        }
    }
    return pts;
}

// 世界点按当前位姿写入 IMU 系点样本；point_index 批内唯一。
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

void append_return(FrameMapCommitBatch &batch, const Eigen::Isometry3d &T_W_I,
                   uint64_t scan_stamp_ns, const Eigen::Vector3d &origin_W,
                   const Eigen::Vector3d &hit_W, bool valid = true) {
    const Eigen::Isometry3d T_I_W = T_W_I.inverse();
    DeskewedReturn r;
    r.scan_stamp_ns = scan_stamp_ns;
    r.stamp_ns = batch.stamp_ns;
    r.origin_I = T_I_W * origin_W;
    r.hit_I = T_I_W * hit_W;
    r.valid = valid;
    batch.measured_returns.push_back(r);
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

bool same_meta(const umap::SnapshotMetadata &a, const umap::SnapshotMetadata &b) {
    return a.snapshot_id == b.snapshot_id && a.base_snapshot_id == b.base_snapshot_id &&
           a.reset_generation == b.reset_generation && a.pose_revision == b.pose_revision &&
           a.observation_watermark == b.observation_watermark &&
           a.geometry_dependencies_hash == b.geometry_dependencies_hash &&
           a.correction_reference_keyframe_id == b.correction_reference_keyframe_id &&
           a.calibration_revision == b.calibration_revision;
}

bool same_summary(const umap::UnifiedReversibleMap::LifecycleSummary &a,
                  const umap::UnifiedReversibleMap::LifecycleSummary &b) {
    return a.keyframes == b.keyframes && a.candidate == b.candidate && a.active == b.active &&
           a.verified == b.verified && a.disputed == b.disputed && a.archived == b.archived;
}

umap::VoxelKey voxel_of(const Eigen::Vector3d &p_W, double voxel_size) {
    const double inv = 1.0 / voxel_size;
    return umap::VoxelKey{static_cast<int64_t>(std::floor(p_W.x() * inv)),
                          static_cast<int64_t>(std::floor(p_W.y() * inv)),
                          static_cast<int64_t>(std::floor(p_W.z() * inv))};
}

bool contains_voxel(const std::vector<umap::VoxelKey> &voxels, const umap::VoxelKey &k) {
    return std::find(voxels.begin(), voxels.end(), k) != voxels.end();
}

Eigen::Vector2d tangent_uv(const SurfaceTangentFrame &f, const Eigen::Vector3d &p_W) {
    return Eigen::Vector2d(f.e1_W.dot(p_W - f.anchor_W), f.e2_W.dot(p_W - f.anchor_W));
}

void expect_basis_orthonormal(TestReport &t, const SurfaceTangentFrame &f, const std::string &tag) {
    t.expect(f.has_valid_basis, tag + ": tangent_frame.has_valid_basis");
    t.expect(near(f.e1_W.norm(), 1.0, 1e-6) && near(f.e2_W.norm(), 1.0, 1e-6) &&
                 near(f.normal_W.norm(), 1.0, 1e-6),
             tag + ": 切基与法向均为单位向量");
    t.expect(std::abs(f.e1_W.dot(f.e2_W)) < 1e-6 && std::abs(f.e1_W.dot(f.normal_W)) < 1e-6 &&
                 std::abs(f.e2_W.dot(f.normal_W)) < 1e-6,
             tag + ": e1⊥e2、e1⊥n、e2⊥n");
    t.expect((f.e1_W.cross(f.e2_W) - f.normal_W).norm() < 1e-6, tag + ": e1×e2≈n");
}

// 聚合点簇 PCA 期望（与契约 §2.2 的 10 标量矩等价）。
struct PcaExpectation {
    Eigen::Vector3d center;
    Eigen::Vector3d normal;
    Eigen::Vector3d eigenvalues;
    double gap;
};

PcaExpectation compute_pca(const PointList &pts, const Eigen::Vector3d &history_normal,
                           bool use_sensor_hint, const Eigen::Vector3d &sensor) {
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (const auto &p : pts) mean += p;
    mean /= static_cast<double>(pts.size());
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (const auto &p : pts) {
        const Eigen::Vector3d d = p - mean;
        cov += d * d.transpose();
    }
    cov /= static_cast<double>(pts.size());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov);
    const Eigen::Vector3d evals = solver.eigenvalues().cwiseMax(0.0);
    Eigen::Vector3d n = solver.eigenvectors().col(0).normalized();
    if (use_sensor_hint) {
        // 新建面法向朝向传感器：要求 n·(sensor - mean) >= 0，否则翻转。
        if (n.dot(sensor - mean) < 0.0) n = -n;
    } else if (n.dot(history_normal) < 0.0) {
        n = -n; // 历史定向
    }
    return {mean, n, evals, evals(1) - evals(0)};
}

// 契约 §2.2 的切基更新：最小旋转输运 + 重正交 + anchor 投影。
void transport_expected(const SurfaceTangentFrame &prev, const Eigen::Vector3d &n_new,
                        const Eigen::Vector3d &center_new, Eigen::Vector3d &e1_new,
                        Eigen::Vector3d &e2_new, Eigen::Vector3d &anchor_new) {
    const Eigen::Vector3d axis = prev.normal_W.cross(n_new);
    const double sin_a = axis.norm();
    const double angle = std::atan2(sin_a, std::clamp(prev.normal_W.dot(n_new), -1.0, 1.0));
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    if (angle > 1e-12 && sin_a > 1e-12) R = Eigen::AngleAxisd(angle, axis / sin_a).toRotationMatrix();
    e1_new = R * prev.e1_W;
    e2_new = R * prev.e2_W;
    e1_new -= e1_new.dot(n_new) * n_new;
    e1_new.normalize();
    e2_new -= e2_new.dot(n_new) * n_new;
    e2_new -= e2_new.dot(e1_new) * e1_new;
    e2_new.normalize();
    anchor_new = prev.anchor_W + n_new * n_new.dot(center_new - prev.anchor_W);
}

// 对任意物理面都成立的字段自洽性检查。
void expect_surface_invariants(TestReport &t, const SurfacePrimitiveView &s,
                               double voxel_size, const std::string &tag) {
    const std::string p = tag + " sid=" + std::to_string(s.surface_id);
    // P1-4 契约：Verified 面独立成组；非 Verified 面按 occupied_voxels 连通取分量最小 surface_id。
    const bool group_ok = s.state == umap::LifecycleState::Verified
                              ? (s.source_group_id == s.surface_id)
                              : (s.source_group_id != 0 && s.source_group_id <= s.surface_id);
    t.expect(s.surface_id != 0 && group_ok, p + ": surface_id 非零且 source_group_id 符合分组契约");
    t.expect(s.center_W.allFinite() && s.normal_W.allFinite() && near(s.normal_W.norm(), 1.0, 1e-6),
             p + ": center/normal 有限且单位化");
    t.expect(near(s.offset_W + s.normal_W.dot(s.center_W), 0.0, 1e-8), p + ": offset=-n·center");
    t.expect(s.version >= 1 && s.tracking_variance_scale > 0.0, p + ": version/scale 合法");
    t.expect(s.eigenvalues_asc.allFinite() && s.eigenvalues_asc(0) >= -1e-12 &&
                 s.eigenvalues_asc(0) <= s.eigenvalues_asc(1) + 1e-12 &&
                 s.eigenvalues_asc(1) <= s.eigenvalues_asc(2) + 1e-12,
             p + ": 特征值升序非负");
    t.expect(near(s.spectral_gap, s.eigenvalues_asc(1) - s.eigenvalues_asc(0), 1e-9) && s.spectral_gap >= 0.0,
             p + ": spectral_gap=λ1-λ0");
    t.expect((s.sigma_pi - s.sigma_pi.transpose()).norm() < 1e-12 && s.sigma_pi(0, 0) > 0.0 &&
                 s.sigma_pi(1, 1) > 0.0 && s.sigma_pi(2, 2) > 0.0 && s.sigma_pi.determinant() > 0.0,
             p + ": sigma_pi 对称 SPD");
    expect_basis_orthonormal(t, s.tangent_frame, p);
    t.expect((s.tangent_frame.normal_W - s.normal_W).norm() < 1e-9, p + ": tangent_frame.normal_W==normal_W");
    t.expect(std::abs(s.normal_W.dot(s.tangent_frame.anchor_W - s.center_W)) < 1e-5, p + ": anchor 位于当前平面");
    t.expect(s.tangent_frame.uv_min_m.allFinite() && s.tangent_frame.uv_max_m.allFinite() &&
                 s.tangent_frame.uv_min_m.x() <= s.tangent_frame.uv_max_m.x() + 1e-12 &&
                 s.tangent_frame.uv_min_m.y() <= s.tangent_frame.uv_max_m.y() + 1e-12,
             p + ": uv_min<=uv_max");
    t.expect(s.tangent_frame.support_cell_m > 0.0 && !s.tangent_frame.support_mask.empty(), p + ": 支持掩码非空");
    t.expect(!s.occupied_voxels.empty() && s.occupied_voxels.size() <= 128 &&
                 contains_voxel(s.occupied_voxels, voxel_of(s.center_W, voxel_size)),
             p + ": occupied_voxels 在 [1,128] 且含中心体素");
    if (s.capture_count > 0) t.expect(s.first_hit_ns > 0 && s.last_hit_ns >= s.first_hit_ns, p + ": 命中时间戳单调");
    if (s.state == umap::LifecycleState::Candidate) t.expect(s.capture_count >= 1, p + ": Candidate capture>=1");
    if (s.state == umap::LifecycleState::Active) t.expect(s.capture_count >= 2, p + ": Active capture>=2");
    if (s.state == umap::LifecycleState::Verified) t.expect(s.capture_count >= 3, p + ": Verified capture>=3");
}

// 校验视图内部一致、索引与生命周期摘要一致。
void expect_view_consistent(TestReport &t, const UnifiedFrontendMap &map,
                            const FrozenFrontendMapView &view, size_t expected_keyframes,
                            const std::string &tag) {
    const auto summary = map.lifecycle_summary();
    t.expect(same_meta(view.meta, map.current_metadata()), tag + ": view.meta==current_metadata");
    t.expect(view.config.voxel_size_m == map.config().voxel_size_m, tag + ": view.config 与 map 一致");
    size_t n_cand = 0, n_act = 0, n_ver = 0, n_dis = 0, n_arc = 0;
    bool seen_active = false;
    uint64_t last_verified_id = 0, last_active_id = 0;
    for (const auto &s : view.tracking_surfaces) {
        expect_surface_invariants(t, s, view.config.voxel_size_m, tag + "/tracking");
        if (s.state == umap::LifecycleState::Verified) {
            t.expect(!seen_active, tag + ": tracking 中 Verified 排在 Active 之前");
            t.expect(s.surface_id > last_verified_id, tag + ": 同态 Verified surface_id 升序");
            last_verified_id = s.surface_id;
            ++n_ver;
            t.expect(near(s.tracking_variance_scale, 1.0, 1e-9), tag + ": Verified 缩放=1");
        } else if (s.state == umap::LifecycleState::Active) {
            seen_active = true;
            t.expect(s.surface_id > last_active_id, tag + ": 同态 Active surface_id 升序");
            last_active_id = s.surface_id;
            ++n_act;
            t.expect(near(s.tracking_variance_scale, map.config().active_cov_inflation, 1e-9),
                     tag + ": Active 缩放=active_cov_inflation");
        } else {
            t.expect(false, tag + ": tracking 面状态必须为 Active/Verified");
        }
    }
    uint64_t last_pending_id = 0;
    for (const auto &s : view.pending_surfaces) {
        expect_surface_invariants(t, s, view.config.voxel_size_m, tag + "/pending");
        t.expect(s.surface_id > last_pending_id, tag + ": pending surface_id 升序");
        last_pending_id = s.surface_id;
        if (s.state == umap::LifecycleState::Candidate) ++n_cand;
        else if (s.state == umap::LifecycleState::Disputed) ++n_dis;
        else if (s.state == umap::LifecycleState::Archived) ++n_arc;
        else t.expect(false, tag + ": pending 面状态必须为 Candidate/Disputed/Archived");
    }
    t.expect(summary.candidate == n_cand && summary.active == n_act && summary.verified == n_ver &&
                 summary.disputed == n_dis && summary.archived == n_arc,
             tag + ": summary 各状态计数与 view 一致");
    t.expect(summary.keyframes == expected_keyframes, tag + ": summary.keyframes 与提交数一致");
    t.expect(view.id_to_index.size() == view.tracking_surfaces.size(), tag + ": id_to_index 仅含 tracking");
    for (size_t i = 0; i < view.tracking_surfaces.size(); ++i) {
        const auto &s = view.tracking_surfaces[i];
        const auto it = view.id_to_index.find(s.surface_id);
        t.expect(it != view.id_to_index.end() && it->second == i, tag + ": id_to_index 映射正确");
    }
    for (const auto &s : view.pending_surfaces) {
        t.expect(view.id_to_index.find(s.surface_id) == view.id_to_index.end(), tag + ": pending 面不在 id_to_index");
    }
    for (const auto &entry : view.voxel_to_indices) {
        for (size_t idx : entry.second) {
            t.expect(idx < view.tracking_surfaces.size(), tag + ": voxel_to_indices 下标不越界");
            if (idx < view.tracking_surfaces.size()) {
                const auto &s = view.tracking_surfaces[idx];
                t.expect(contains_voxel(s.occupied_voxels, entry.first) ||
                             voxel_of(s.center_W, view.config.voxel_size_m) == entry.first,
                         tag + ": voxel_to_indices 只引用 tracking 面体素");
            }
        }
    }
    for (size_t i = 0; i < view.tracking_surfaces.size(); ++i) {
        const auto &s = view.tracking_surfaces[i];
        auto expect_indexed = [&](const umap::VoxelKey &key) {
            const auto it = view.voxel_to_indices.find(key);
            const bool has = it != view.voxel_to_indices.end() &&
                             std::find(it->second.begin(), it->second.end(), i) != it->second.end();
            t.expect(has, tag + ": voxel_to_indices 覆盖 tracking 面体素");
        };
        for (const auto &key : s.occupied_voxels) expect_indexed(key);
        expect_indexed(voxel_of(s.center_W, view.config.voxel_size_m));
    }
}

const SurfacePrimitiveView *find_surface(const FrozenFrontendMapView &view,
                                         umap::LifecycleState state,
                                         const Eigen::Vector3d &center, double tol = 1e-5) {
    auto scan = [&](const std::vector<SurfacePrimitiveView> &list) -> const SurfacePrimitiveView * {
        for (const auto &s : list) {
            if (s.state == state && (s.center_W - center).norm() <= tol) return &s;
        }
        return nullptr;
    };
    if (const auto *p = scan(view.tracking_surfaces)) return p;
    return scan(view.pending_surfaces);
}

const SurfacePrimitiveView *only_surface(TestReport &t, const FrozenFrontendMapView &view,
                                         const std::string &tag) {
    const size_t total = view.tracking_surfaces.size() + view.pending_surfaces.size();
    t.expect(total == 1, tag + ": 地图应恰好有 1 个物理面，实际 " + std::to_string(total));
    if (total != 1) return nullptr;
    return view.tracking_surfaces.empty() ? &view.pending_surfaces[0] : &view.tracking_surfaces[0];
}

void expect_planar_geometry(TestReport &t, const SurfacePrimitiveView &s,
                            const Eigen::Vector3d &expect_center, const Eigen::Vector3d &expect_axis,
                            uint32_t expect_points, const std::string &tag) {
    t.expect((s.center_W - expect_center).norm() < 1e-5, tag + ": 质心正确");
    t.expect(std::abs(s.normal_W.dot(expect_axis)) > 0.999, tag + ": 法向沿预期轴（未合并成斜法向）");
    t.expect((expect_axis - expect_axis.dot(s.normal_W) * s.normal_W).norm() < 5e-2, tag + ": 法向与预期轴夹角小");
    t.expect(s.point_count == expect_points,
             tag + ": point_count==" + std::to_string(expect_points) + "，实际 " + std::to_string(s.point_count));
    t.expect(std::sqrt(std::max(0.0, s.eigenvalues_asc(0))) <= 0.08 + 1e-9, tag + ": sqrt(λ0)<=max_plane_thickness_m");
    t.expect(std::sqrt(std::max(0.0, s.eigenvalues_asc(1))) >= 0.05 - 1e-9, tag + ": sqrt(λ1)>=min_second_span_m");
    t.expect(s.spectral_gap >= 1e-4, tag + ": 谱间隔>=min_spectral_gap");
    // 契约 §2.1：sigma_h^2 = max(λ0, 0.005^2)/N + 1e-4，视图存未放大基线。
    const double sigma2 = std::max(s.eigenvalues_asc(0), 0.005 * 0.005);
    t.expect(near(s.sigma_pi(2, 2), sigma2 / static_cast<double>(s.point_count) + 1e-4, 1e-9),
             tag + ": σ_h² 符合契约公式");
}

// 场景 1：同一 0.5m 体素内两面正交墙必须分裂为两个独立 Candidate，不得合成斜法向。
void test_same_voxel_two_orthogonal_walls(TestReport &t) {
    UnifiedFrontendMapConfig cfg;
    cfg.voxel_size_m = 0.5;
    UnifiedFrontendMap map(cfg);
    const Eigen::Vector3d center_a(0.06, 0.14, 0.24);
    const Eigen::Vector3d center_b(0.36, 0.44, 0.24);
    const PointList wall_a = make_grid_wall(center_a, Eigen::Vector3d::UnitY(),
                                            Eigen::Vector3d::UnitZ(), 0.10, 0.20, 3, 5);
    const PointList wall_b = make_grid_wall(center_b, Eigen::Vector3d::UnitX(),
                                            Eigen::Vector3d::UnitZ(), 0.10, 0.20, 3, 5);
    PointList both = wall_a;
    both.insert(both.end(), wall_b.begin(), wall_b.end());
    const Eigen::Isometry3d pose = make_pose();
    auto b = make_batch(map, CommitMode::Bootstrap, 1, 1'000'000'000, pose);
    size_t idx = 0;
    add_world_points(b, both, pose, true, 0, idx);
    t.expect(map.commit_frame_observations(b), "同格多槽: 首次 Bootstrap 提交成功");
    const auto view = map.acquire_read_view();
    expect_view_consistent(t, map, view, 1, "同格多槽/首次");
    t.expect(view.tracking_surfaces.empty(), "同格多槽: 新面不进入 tracking");
    t.expect(view.pending_surfaces.size() == 2,
             "同格多槽: 同格两面墙分裂为 2 个 Candidate（实际 " + std::to_string(view.pending_surfaces.size()) + "）");
    t.expect(view.id_to_index.empty() && view.voxel_to_indices.empty(), "同格多槽: Candidate 阶段索引为空");
    const auto *sa = find_surface(view, umap::LifecycleState::Candidate, center_a);
    const auto *sb = find_surface(view, umap::LifecycleState::Candidate, center_b);
    t.expect(sa != nullptr && sb != nullptr, "同格多槽: 两面墙各自存在 Candidate");
    if (sa != nullptr) {
        expect_planar_geometry(t, *sa, center_a, Eigen::Vector3d::UnitX(), 15, "同格多槽/wallA");
        t.expect(sa->capture_count == 1 && sa->first_hit_ns == 1'000'000'000 &&
                     sa->last_hit_ns == 1'000'000'000, "同格多槽/wallA: 首次命中计数与时间戳");
        const umap::VoxelKey voxel{0, 0, 0};
        t.expect(sa->occupied_voxels.size() == 1 && contains_voxel(sa->occupied_voxels, voxel),
                 "同格多槽/wallA: 只占据 (0,0,0) 体素");
    }
    if (sb != nullptr) {
        expect_planar_geometry(t, *sb, center_b, Eigen::Vector3d::UnitY(), 15, "同格多槽/wallB");
        t.expect(sb->capture_count == 1, "同格多槽/wallB: capture_count==1");
    }
    if (sa != nullptr && sb != nullptr) {
        t.expect(sa->surface_id != sb->surface_id, "同格多槽: 两面 surface_id 不同");
        t.expect(std::abs(sa->normal_W.dot(sb->normal_W)) < 0.05,
                 "同格多槽: 两正交墙法向近似正交，而非合并后的斜法向");
        t.expect((sa->surface_id == 1 && sb->surface_id == 2) || (sa->surface_id == 2 && sb->surface_id == 1),
                 "同格多槽: 槽号从 1 起连续分配");
        t.expect(sa->source_group_id == sb->source_group_id && sa->source_group_id == std::min(sa->surface_id, sb->surface_id), "同格多槽: 同体素接触的两 Candidate 共享最小 surface_id 来源组");
    }
}

// 场景 2：同格槽数达到 max_slots_per_voxel 后不得继续建槽。
void test_voxel_slot_limit(TestReport &t) {
    UnifiedFrontendMapConfig cfg;
    cfg.voxel_size_m = 0.5;
    cfg.max_slots_per_voxel = 2;
    cfg.freeze_min_points = 1000;
    UnifiedFrontendMap map(cfg);
    const Eigen::Vector3d c1(0.05, 0.13, 0.13), c2(0.37, 0.45, 0.13), c3(0.13, 0.37, 0.45);
    // 每面 4x4=16 点（局部 8 近邻不被远面污染），三面两两最小距离 >=0.261m。
    PointList pts = make_grid_wall(c1, Eigen::Vector3d::UnitY(), Eigen::Vector3d::UnitZ(), 0.075, 0.075, 4, 4);
    const auto p2 = make_grid_wall(c2, Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitZ(), 0.075, 0.075, 4, 4);
    const auto p3 = make_grid_wall(c3, Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitY(), 0.075, 0.075, 4, 4);
    pts.insert(pts.end(), p2.begin(), p2.end());
    pts.insert(pts.end(), p3.begin(), p3.end());
    const Eigen::Isometry3d pose_a = make_pose();
    const Eigen::Isometry3d pose_b = make_pose(Eigen::Vector3d(0.06, -0.03, 0.02),
                                               Eigen::Vector3d::UnitZ(), 0.8 * kDeg);
    auto b1 = make_batch(map, CommitMode::Bootstrap, 1, 1'000'000'000, pose_a);
    size_t idx = 0;
    add_world_points(b1, pts, pose_a, true, 0, idx);
    t.expect(map.commit_frame_observations(b1), "槽上限: 首次提交成功");
    const auto v1 = map.acquire_read_view();
    expect_view_consistent(t, map, v1, 1, "槽上限/首次");
    t.expect(v1.pending_surfaces.size() == 2,
             "槽上限: 同格 3 个正交面在 max_slots=2 下只建 2 槽（实际 " +
                 std::to_string(v1.pending_surfaces.size()) + "）");
    // 两个槽必须分别对应输入三个平面中的两个（中心/法向一一匹配且不重复）。
    struct Expect { Eigen::Vector3d center; Eigen::Vector3d axis; };
    const Expect expects[3] = {{c1, Eigen::Vector3d::UnitX()},
                               {c2, Eigen::Vector3d::UnitY()},
                               {c3, Eigen::Vector3d::UnitZ()}};
    std::vector<int> matched(v1.pending_surfaces.size(), -1);
    for (size_t i = 0; i < v1.pending_surfaces.size(); ++i) {
        const auto &s = v1.pending_surfaces[i];
        for (int e = 0; e < 3; ++e) {
            if ((s.center_W - expects[e].center).norm() < 1e-5 &&
                std::abs(s.normal_W.dot(expects[e].axis)) > 0.999) {
                matched[i] = e;
                break;
            }
        }
        if (matched[i] < 0) {
            t.expect(false, "槽上限: 槽中心/法向精确对应某个输入平面；实际 center=(" +
                                std::to_string(s.center_W.x()) + "," + std::to_string(s.center_W.y()) + "," +
                                std::to_string(s.center_W.z()) + ") normal=(" + std::to_string(s.normal_W.x()) + "," +
                                std::to_string(s.normal_W.y()) + "," + std::to_string(s.normal_W.z()) + ")");
        }
    }
    if (matched.size() == 2 && matched[0] >= 0 && matched[1] >= 0) {
        t.expect(matched[0] != matched[1], "槽上限: 两槽对应不同平面");
    }
    // 第二独立扫描：两槽晋升 Active，第 3 个平面点不得突破槽上限。
    auto b2 = make_batch(map, CommitMode::Bootstrap, 2, 1'200'000'000, pose_b);
    size_t idx2 = 0;
    add_world_points(b2, pts, pose_b, true, 0, idx2);
    t.expect(map.commit_frame_observations(b2), "槽上限: 第二独立扫描提交成功");
    const auto v2 = map.acquire_read_view();
    expect_view_consistent(t, map, v2, 2, "槽上限/二次");
    t.expect(v2.tracking_surfaces.size() == 2 && v2.pending_surfaces.empty(),
             "槽上限: 两槽均晋升 Active，未新增第 3 槽");
    for (const auto &s : v2.tracking_surfaces) {
        t.expect(s.state == umap::LifecycleState::Active && s.capture_count == 2 && s.point_count == 32,
                 "槽上限: 第二独立命中后 Active、capture=2、两帧点均并入原槽（32 点）");
    }
}

// 场景 3：小角度扰动下切基平行输运、uv 连续与历史定向不翻转。
void test_tangent_parallel_transport(TestReport &t) {
    UnifiedFrontendMapConfig cfg;
    cfg.voxel_size_m = 0.5;
    cfg.freeze_min_points = 1000; // 禁止冻结，确保后续帧继续重算几何与切基。
    UnifiedFrontendMap map(cfg);
    const Eigen::Vector3d center(0.25, 0.25, 0.25);
    const Eigen::Vector3d axis = Eigen::Vector3d(1.0, 0.0, 1.0).normalized(); // 斜轴：区别于重力投影重建
    const PointList base_pts = make_grid_wall(center, Eigen::Vector3d::UnitX(),
                                              Eigen::Vector3d::UnitZ(), 0.20, 0.20, 5, 5);
    const PointList refs = {center, center + Eigen::Vector3d(-0.20, 0.0, 0.20),
                            center + Eigen::Vector3d(0.20, 0.0, -0.20),
                            center + Eigen::Vector3d(0.20, 0.0, 0.20)};
    auto world_at = [&](double angle) {
        PointList pts;
        for (const auto &p : base_pts) pts.push_back(rotate_about(p, center, axis, angle));
        return pts;
    };
    const double angles[5] = {0.0, 2.0 * kDeg, 7.0 * kDeg, 7.0 * kDeg, -5.0 * kDeg};
    const int orders[5] = {0, 1, 2, 1, 2}; // 0 原序；1 反序；2 固定置换
    const Eigen::Isometry3d poses[5] = {
        make_pose(),
        make_pose(Eigen::Vector3d(0.10, -0.04, 0.02), Eigen::Vector3d::UnitZ(), 1.0 * kDeg),
        make_pose(Eigen::Vector3d(0.18, 0.03, -0.02), Eigen::Vector3d::UnitY(), -1.2 * kDeg),
        make_pose(Eigen::Vector3d(0.12, 0.08, 0.05), Eigen::Vector3d::UnitX(), 0.7 * kDeg),
        make_pose(Eigen::Vector3d(0.04, 0.12, -0.06), Eigen::Vector3d::UnitY(), 1.5 * kDeg)};
    PointList accumulated;
    SurfaceTangentFrame prev_frame;
    Eigen::Vector3d prev_normal = Eigen::Vector3d::Zero();
    uint64_t sid = 0;
    for (int k = 0; k < 5; ++k) {
        const std::string tag = "平行输运/step" + std::to_string(k);
        PointList pts = world_at(angles[k]);
        if (orders[k] == 1) std::reverse(pts.begin(), pts.end());
        if (orders[k] == 2) {
            PointList perm;
            for (size_t i = 0; i < pts.size(); ++i) perm.push_back(pts[(i * 7 + 3) % pts.size()]);
            pts.swap(perm);
        }
        accumulated.insert(accumulated.end(), pts.begin(), pts.end());
        const bool cand = (k < 2); // 前两帧尚无 tracking 面，第三帧起显式附着
        auto b = make_batch(map, cand ? CommitMode::Bootstrap : CommitMode::Tracking,
                            static_cast<uint64_t>(k + 1), 1'000'000'000LL + k * 100'000'000LL, poses[k]);
        size_t idx = 0;
        add_world_points(b, pts, poses[k], cand, cand ? 0ULL : sid, idx);
        t.expect(map.commit_frame_observations(b), tag + ": 提交成功");
        const auto v = map.acquire_read_view();
        expect_view_consistent(t, map, v, static_cast<size_t>(k + 1), tag);
        const auto *s = only_surface(t, v, tag);
        if (s == nullptr) return;
        sid = s->surface_id;
        // 期望几何：全部历史支持点在世界系聚合后的 PCA（旧面加入本帧点后重算）。
        const auto exp = compute_pca(accumulated, prev_normal, k == 0, poses[k].translation());
        t.expect((s->center_W - exp.center).norm() < 1e-6, tag + ": 中心为聚合簇质心");
        t.expect((s->eigenvalues_asc - exp.eigenvalues).norm() < 1e-6, tag + ": 特征值与聚合簇一致");
        t.expect(near(s->spectral_gap, exp.gap, 1e-6), tag + ": spectral_gap 与聚合簇一致");
        t.expect((s->normal_W - exp.normal).norm() < 1e-5, tag + ": 法向为聚合簇最小特征向量且沿用历史定向");
        expect_basis_orthonormal(t, s->tangent_frame, tag);
        if (k == 0) {
            t.expect(s->tangent_frame.e1_W.dot(Eigen::Vector3d::UnitZ()) > 0.999, tag + ": 首帧 e1 取重力上方向投影（Z）");
            // 首帧法向朝向位于原点的传感器（n≈-Y），故 e2=n×e1≈-X。
            t.expect(s->tangent_frame.e2_W.dot(Eigen::Vector3d::UnitX()) < -0.999, tag + ": 首帧 e2=n×e1（-X）");
            t.expect(s->state == umap::LifecycleState::Candidate, tag + ": 首帧 Candidate");
        } else {
            t.expect(angle_deg(s->normal_W, prev_normal) < 6.0, tag + ": 小扰动下法向仅小幅变化（<6°）");
            t.expect(s->normal_W.dot(prev_normal) > 0.99, tag + ": 历史法向无翻转");
            t.expect(s->tangent_frame.e1_W.dot(prev_frame.e1_W) > 0.99, tag + ": e1·e1_prev>0.99");
            t.expect((s->tangent_frame.e2_W - s->normal_W.cross(s->tangent_frame.e1_W)).norm() < 1e-6,
                     tag + ": e2=n×e1（右手系）");
            // 输运期望 + uv 连续性检查。
            Eigen::Vector3d e1_t, e2_t, anchor_t;
            transport_expected(prev_frame, s->normal_W, s->center_W, e1_t, e2_t, anchor_t);
            double err_transport = 0.0, err_prev = 0.0;
            for (const auto &r : refs) {
                const Eigen::Vector2d uv_now = tangent_uv(s->tangent_frame, r);
                const Eigen::Vector2d uv_t(e1_t.dot(r - anchor_t), e2_t.dot(r - anchor_t));
                const Eigen::Vector2d uv_prev = tangent_uv(prev_frame, r);
                err_transport = std::max(err_transport, (uv_now - uv_t).norm());
                err_prev = std::max(err_prev, (uv_now - uv_prev).norm());
            }
            t.expect((s->tangent_frame.e1_W - e1_t).norm() < 1e-5 && (s->tangent_frame.e2_W - e2_t).norm() < 1e-5,
                     tag + ": 切基为最小旋转输运+重正交（非重力/坐标轴重建）");
            t.expect((s->tangent_frame.anchor_W - anchor_t).norm() < 1e-6, tag + ": anchor 按契约投影更新");
            t.expect(err_transport < 1e-5, tag + ": uv 与输运期望一致");
            t.expect(err_prev < 5e-3, tag + ": 固定物理点 uv 连续（无翻转/跳变）");
            t.expect(s->state == umap::LifecycleState::Active, tag + ": 第二次独立命中后为 Active");
        }
        prev_frame = s->tangent_frame;
        prev_normal = s->normal_W;
    }
}

// 场景 4：冷启动状态机（Ouster 三切片去重、第二扫描 Active、第三命中+跨度+跨视角 Verified）。
void test_cold_start_state_machine(TestReport &t) {
    UnifiedFrontendMapConfig cfg;
    cfg.voxel_size_m = 0.5;
    cfg.active_min_hits = 2;
    cfg.verify_min_hits = 3;
    cfg.verify_span_ns = 500'000'000;
    cfg.active_cov_inflation = 4.0;
    UnifiedFrontendMap map(cfg);
    const Eigen::Vector3d center(0.25, 1.25, 0.25);
    const PointList wall = make_grid_wall(center, Eigen::Vector3d::UnitX(),
                                          Eigen::Vector3d::UnitZ(), 0.20, 0.20, 5, 5);
    const Eigen::Vector3d origin_W(0.25, 0.0, 0.25);
    const Eigen::Isometry3d pose_a = make_pose();
    const Eigen::Isometry3d pose_b = make_pose(Eigen::Vector3d(0.12, -0.05, 0.03),
                                               Eigen::Vector3d::UnitZ(), 1.0 * kDeg);
    const Eigen::Isometry3d pose_c = make_pose(Eigen::Vector3d(0.20, 0.04, -0.02),
                                               Eigen::Vector3d::UnitY(), -2.0 * kDeg);
    const Eigen::Isometry3d pose_d = make_pose(Eigen::Vector3d(0.30, 0.0, 0.0),
                                               Eigen::Vector3d::UnitX(), 1.5 * kDeg);
    const uint64_t ouster_scan = 1'000'000'000ULL;
    // 第 1 切片：两个有效回波共享扫描头，另有一个 scan_stamp=0 应被忽略。
    {
        auto b = make_batch(map, CommitMode::Bootstrap, 1, static_cast<int64_t>(ouster_scan), pose_a);
        size_t idx = 0;
        add_world_points(b, wall, pose_a, true, 0, idx);
        append_return(b, pose_a, ouster_scan, origin_W, center);
        append_return(b, pose_a, ouster_scan, origin_W, center);
        append_return(b, pose_a, 0ULL, origin_W, center);
        t.expect(map.commit_frame_observations(b), "冷启动/切片1: 提交成功");
    }
    auto v1 = map.acquire_read_view();
    expect_view_consistent(t, map, v1, 1, "冷启动/切片1");
    t.expect(v1.bootstrap_allowed, "冷启动/切片1: bootstrap_allowed 仍为 true");
    t.expect(v1.tracking_surfaces.empty() && v1.pending_surfaces.size() == 1,
             "冷启动/切片1: 仅 1 个 Candidate 且不进入 tracking");
    if (v1.pending_surfaces.size() == 1) {
        const auto &s = v1.pending_surfaces[0];
        t.expect(s.state == umap::LifecycleState::Candidate && s.capture_count == 1 &&
                     s.point_count == 25 && s.surface_id == 1,
                 "冷启动/切片1: Candidate、capture=1、25 点、surface_id 从 1 起");
        t.expect(s.first_hit_ns == static_cast<int64_t>(ouster_scan) &&
                     s.last_hit_ns == static_cast<int64_t>(ouster_scan),
                 "冷启动/切片1: 扫描头取有效回波 scan_stamp_ns（忽略 0）");
    }
    const uint64_t sid = v1.pending_surfaces.empty() ? 0 : v1.pending_surfaces[0].surface_id;
    // 第 2、3 切片：同扫描头、不同 keyframe/位姿，均不得增加独立命中。
    for (int slice = 2; slice <= 3; ++slice) {
        const Eigen::Isometry3d pose = slice == 2 ? pose_b : pose_c;
        auto b = make_batch(map, CommitMode::Bootstrap, static_cast<uint64_t>(slice),
                            static_cast<int64_t>(ouster_scan) + (slice - 1) * 100LL, pose);
        size_t idx = 0;
        add_world_points(b, wall, pose, true, 0, idx);
        append_return(b, pose, ouster_scan, origin_W, center);
        append_return(b, pose, ouster_scan, origin_W, center);
        t.expect(map.commit_frame_observations(b), "冷启动/切片" + std::to_string(slice) + ": 提交成功");
        const auto v = map.acquire_read_view();
        const std::string tag = "冷启动/切片" + std::to_string(slice);
        expect_view_consistent(t, map, v, static_cast<size_t>(slice), tag);
        t.expect(v.pending_surfaces.size() == 1 && v.tracking_surfaces.empty(),
                 tag + ": 仍为单一 Candidate");
        if (!v.pending_surfaces.empty()) {
            const auto &s = v.pending_surfaces[0];
            t.expect(s.surface_id == sid && s.state == umap::LifecycleState::Candidate,
                     tag + ": 面编号不变且跨切片不提前晋升");
            t.expect(s.capture_count == 1 && s.first_hit_ns == static_cast<int64_t>(ouster_scan) &&
                         s.last_hit_ns == static_cast<int64_t>(ouster_scan),
                     tag + ": capture 不因同扫描切片增加，首末命中仍为扫描头");
            t.expect(s.point_count == static_cast<uint32_t>(25 * slice), tag + ": 支持点继续累加");
        }
    }
    // 第二独立扫描：新扫描头 1.2s -> 晋升 Active，并关闭 bootstrap。
    {
        auto b = make_batch(map, CommitMode::Bootstrap, 4, 1'200'000'000, pose_b);
        size_t idx = 0;
        add_world_points(b, wall, pose_b, true, 0, idx);
        append_return(b, pose_b, 1'200'000'000ULL, origin_W, center);
        t.expect(map.commit_frame_observations(b), "冷启动/独立扫描2: 提交成功");
    }
    auto v_active = map.acquire_read_view();
    expect_view_consistent(t, map, v_active, 4, "冷启动/Active");
    t.expect(!v_active.bootstrap_allowed, "冷启动/Active: 首次晋升后 bootstrap_allowed=false");
    t.expect(v_active.pending_surfaces.empty() && v_active.tracking_surfaces.size() == 1,
             "冷启动/Active: 晋升后下一帧视图进入 tracking_surfaces 并离开 pending");
    if (v_active.tracking_surfaces.size() != 1) return;
    const SurfacePrimitiveView s_active = v_active.tracking_surfaces[0];
    t.expect(s_active.surface_id == sid && s_active.state == umap::LifecycleState::Active,
             "冷启动/Active: surface_id 保持、状态 Active");
    t.expect(s_active.capture_count == 2 && s_active.point_count == 100 && s_active.version >= 2,
             "冷启动/Active: capture=2、100 点、version 递增");
    t.expect(s_active.first_hit_ns == static_cast<int64_t>(ouster_scan) && s_active.last_hit_ns == 1'200'000'000,
             "冷启动/Active: first/last_hit_ns 记录独立命中首末扫描头");
    t.expect(near(s_active.tracking_variance_scale, 4.0, 1e-9),
             "冷启动/Active: tracking_variance_scale=active_cov_inflation");
    const Eigen::Matrix3d cov_W = Eigen::Matrix3d::Identity() * 1e-4;
    const Eigen::Vector3d q_point = s_active.center_W;
    auto expected_var = [&](const SurfacePrimitiveView &s, const Eigen::Vector3d &p) {
        const Eigen::Vector3d diff = p - s.center_W;
        const Eigen::Vector3d A(diff.dot(s.tangent_frame.e1_W), diff.dot(s.tangent_frame.e2_W), -1.0);
        return s.normal_W.dot(cov_W * s.normal_W) + A.dot(s.sigma_pi * s.tracking_variance_scale * A) + 1e-8;
    };
    const auto hit_active = UnifiedFrontendMap::query_surface_correspondence(v_active, q_point, cov_W);
    t.expect(hit_active.found && !hit_active.rejected_infinite_extrapolation &&
                 !hit_active.rejected_spectral_gap && !hit_active.ambiguous,
             "冷启动/Active: 中心点查询命中且未触发拒绝/歧义");
    t.expect(hit_active.surface_id == sid && hit_active.surface_index == 0 &&
                 std::abs(hit_active.signed_distance_m) < 1e-9,
             "冷启动/Active: 查询返回正确面号/索引且中心距离为 0");
    t.expect(near(hit_active.total_meas_var_m2, expected_var(s_active, q_point), 1e-9),
             "冷启动/Active: total_meas_var_m2 符合契约公式（含 scale）");
    const double var_active = hit_active.total_meas_var_m2;
    // 首次 Active 后 Bootstrap 必须被拒且整批不变。
    {
        const auto meta_before = map.current_metadata();
        const auto summary_before = map.lifecycle_summary();
        auto b_bad = make_batch(map, CommitMode::Bootstrap, 101, 1'250'000'000, pose_a);
        size_t idx = 0;
        add_world_points(b_bad, wall, pose_a, true, 0, idx);
        t.expect(!map.commit_frame_observations(b_bad),
                 "冷启动/Active: bootstrap_allowed=false 后 Bootstrap 提交被拒");
        t.expect(same_meta(meta_before, map.current_metadata()) &&
                     same_summary(summary_before, map.lifecycle_summary()),
                 "冷启动/Active: 被拒提交不改变 meta 与生命周期摘要");
        const auto v_after = map.acquire_read_view();
        t.expect(v_after.tracking_surfaces.size() == 1 &&
                     v_after.tracking_surfaces[0].version == s_active.version,
                 "冷启动/Active: 被拒提交不改变运行时面记录");
    }
    // 第 3 独立命中但跨度仅 400ms（<500ms）：保持 Active。
    {
        auto b = make_batch(map, CommitMode::Tracking, 5, 1'400'000'000, pose_c);
        size_t idx = 0;
        add_world_points(b, wall, pose_c, false, sid, idx);
        append_return(b, pose_c, 1'400'000'000ULL, origin_W, center);
        t.expect(map.commit_frame_observations(b), "冷启动/短跨度: Tracking 提交成功");
    }
    auto v_short = map.acquire_read_view();
    expect_view_consistent(t, map, v_short, 5, "冷启动/短跨度");
    t.expect(v_short.tracking_surfaces.size() == 1, "冷启动/短跨度: 仍有 1 个 tracking 面");
    if (v_short.tracking_surfaces.size() == 1) {
        const auto &s = v_short.tracking_surfaces[0];
        t.expect(s.state == umap::LifecycleState::Active && s.capture_count == 3 &&
                     s.last_hit_ns == 1'400'000'000 && near(s.tracking_variance_scale, 4.0, 1e-9),
                 "冷启动/短跨度: 400ms 跨度不晋升 Verified，仍 Active 且方差放大");
    }
    // 第 4 次独立命中（1.6s，跨度 600ms>=500ms，跨视角>=2）-> Verified。
    {
        auto b = make_batch(map, CommitMode::Tracking, 6, 1'600'000'000, pose_d);
        size_t idx = 0;
        add_world_points(b, wall, pose_d, false, sid, idx);
        append_return(b, pose_d, 1'600'000'000ULL, origin_W, center);
        t.expect(map.commit_frame_observations(b), "冷启动/Verified: Tracking 提交成功");
    }
    auto v_verified = map.acquire_read_view();
    expect_view_consistent(t, map, v_verified, 6, "冷启动/Verified");
    t.expect(v_verified.tracking_surfaces.size() == 1 && v_verified.pending_surfaces.empty(),
             "冷启动/Verified: 面保留在 tracking");
    if (v_verified.tracking_surfaces.size() != 1) return;
    const SurfacePrimitiveView s_verified = v_verified.tracking_surfaces[0];
    t.expect(s_verified.state == umap::LifecycleState::Verified && s_verified.capture_count == 4,
             "冷启动/Verified: 状态 Verified、capture=4");
    t.expect(s_verified.first_hit_ns == static_cast<int64_t>(ouster_scan) && s_verified.last_hit_ns == 1'600'000'000,
             "冷启动/Verified: first/last_hit_ns 正确");
    t.expect(near(s_verified.tracking_variance_scale, 1.0, 1e-9) && s_verified.version > s_active.version,
             "冷启动/Verified: 缩放=1 且 version 递增");
    const auto hit_verified = UnifiedFrontendMap::query_surface_correspondence(v_verified, q_point, cov_W);
    t.expect(hit_verified.found && hit_verified.surface_id == sid, "冷启动/Verified: 同点查询命中");
    t.expect(near(hit_verified.total_meas_var_m2, expected_var(s_verified, q_point), 1e-9),
             "冷启动/Verified: total_meas_var_m2 符合契约公式（scale=1）");
    t.expect(var_active > hit_verified.total_meas_var_m2 * 1.5,
             "冷启动: Active 查询 total_meas_var_m2 明显大于 Verified");
    t.expect(!v_verified.bootstrap_allowed, "冷启动/Verified: bootstrap_allowed 保持 false");
}

// 场景 5：跨度满足但全部关键帧位姿相同不得晋升 Verified；换视角后才晋升。
void test_cross_view_required_for_verified(TestReport &t) {
    UnifiedFrontendMapConfig cfg;
    cfg.voxel_size_m = 0.5;
    UnifiedFrontendMap map(cfg);
    const Eigen::Vector3d center(0.25, 1.25, 0.25);
    const PointList wall = make_grid_wall(center, Eigen::Vector3d::UnitX(),
                                          Eigen::Vector3d::UnitZ(), 0.20, 0.20, 5, 5);
    const Eigen::Isometry3d pose_same = make_pose();
    const Eigen::Isometry3d pose_diff = make_pose(Eigen::Vector3d(0.05, 0.0, 0.0));
    for (uint64_t kf = 1; kf <= 2; ++kf) {
        auto b = make_batch(map, CommitMode::Bootstrap, kf,
                            1'000'000'000LL + static_cast<int64_t>(kf - 1) * 200'000'000LL, pose_same);
        size_t idx = 0;
        add_world_points(b, wall, pose_same, true, 0, idx);
        t.expect(map.commit_frame_observations(b), "跨视角/前两帧: kf=" + std::to_string(kf) + " 提交成功");
    }
    auto v2 = map.acquire_read_view();
    expect_view_consistent(t, map, v2, 2, "跨视角/Active");
    t.expect(v2.tracking_surfaces.size() == 1 && v2.tracking_surfaces[0].state == umap::LifecycleState::Active,
             "跨视角: 两帧同视角后为 Active");
    if (v2.tracking_surfaces.size() != 1) return;
    const uint64_t sid = v2.tracking_surfaces[0].surface_id;
    // 第 3 帧 1.6s：跨度 600ms 足够，但全部位姿相同 -> 仍 Active。
    {
        auto b = make_batch(map, CommitMode::Tracking, 3, 1'600'000'000, pose_same);
        size_t idx = 0;
        add_world_points(b, wall, pose_same, false, sid, idx);
        t.expect(map.commit_frame_observations(b), "跨视角/第3帧: 提交成功");
    }
    auto v3 = map.acquire_read_view();
    expect_view_consistent(t, map, v3, 3, "跨视角/同视角");
    t.expect(v3.tracking_surfaces.size() == 1 && v3.tracking_surfaces[0].state == umap::LifecycleState::Active &&
                 v3.tracking_surfaces[0].capture_count == 3,
             "跨视角: 跨度足够但无跨视角仍为 Active，capture=3");
    // 第 4 帧 1.7s：出现第二个不同关键帧位姿 -> Verified。
    {
        auto b = make_batch(map, CommitMode::Tracking, 4, 1'700'000'000, pose_diff);
        size_t idx = 0;
        add_world_points(b, wall, pose_diff, false, sid, idx);
        t.expect(map.commit_frame_observations(b), "跨视角/第4帧: 提交成功");
    }
    auto v4 = map.acquire_read_view();
    expect_view_consistent(t, map, v4, 4, "跨视角/Verified");
    t.expect(v4.tracking_surfaces.size() == 1 && v4.tracking_surfaces[0].state == umap::LifecycleState::Verified &&
                 near(v4.tracking_surfaces[0].tracking_variance_scale, 1.0, 1e-9),
             "跨视角: 出现不同关键帧位姿后晋升 Verified 且缩放=1");
}

// 场景 6：逐点扫描头归属与统一去重（显式逐点 stamp、混合回波空间归属、同扫描剩余切片不重复计票）。
void test_scan_stamp_attribution_and_dedup(TestReport &t) {
    UnifiedFrontendMapConfig cfg;
    cfg.voxel_size_m = 0.5;
    cfg.freeze_min_points = 1000;
    UnifiedFrontendMap map(cfg);
    const Eigen::Vector3d center(0.25, 2.25, 0.25);
    const PointList wall =
        make_grid_wall(center, Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitZ(), 0.20, 0.20, 9, 9);
    const Eigen::Isometry3d pose = make_pose(); const Eigen::Vector3d origin_W(0.25, 0.0, 0.25);
    const Eigen::Vector3d far_W(8.25, 5.0, 0.25); // 扫描 A 回波远离墙面，不参与墙点归属。
    // 第 1 批：81 点显式标记扫描 2.5s；measured_returns 混入 2.1s/0/invalid，不得按最小 2.1s 折叠。
    auto b1 = make_batch(map, CommitMode::Bootstrap, 1, 2'600'000'000, pose); size_t idx = 0;
    add_world_points(b1, wall, pose, true, 0, idx);
    for (auto &s : b1.candidate_lidar_points) s.scan_stamp_ns = 2'500'000'000LL;
    append_return(b1, pose, 2'500'000'000ULL, origin_W, center);
    append_return(b1, pose, 2'100'000'000ULL, origin_W, center);
    append_return(b1, pose, 0ULL, origin_W, center);
    append_return(b1, pose, 3'000'000'000ULL, origin_W, center, false); // 无效回波不参与
    t.expect(map.commit_frame_observations(b1), "扫描头归属: 批1提交成功");
    auto v1 = map.acquire_read_view();
    expect_view_consistent(t, map, v1, 1, "扫描头归属/批1");
    if (v1.pending_surfaces.size() != 1) { t.expect(false, "扫描头归属: 仅建 1 个 Candidate"); return; }
    const auto &c1 = v1.pending_surfaces[0]; const uint64_t sid = c1.surface_id;
    t.expect(c1.capture_count == 1 && c1.first_hit_ns == 2'500'000'000 &&
                 c1.last_hit_ns == 2'500'000'000 && c1.point_count == 81 && near(c1.occupancy_log_odds, 0.85, 1e-9),
             "扫描头归属: 显式逐点 stamp 生效（非 2.1s 最小值）、单批多切片仅 1 次命中、81 点");
    // 第 2 批：点不自带 stamp；混合回波 A=2.7s（远）与 B=2.9s（墙心）须逐点归 B，并晋升 Active。
    auto b2 = make_batch(map, CommitMode::Bootstrap, 2, 2'950'000'000, pose);
    add_world_points(b2, wall, pose, false, sid, idx);
    append_return(b2, pose, 2'700'000'000ULL, origin_W, far_W);
    append_return(b2, pose, 2'900'000'000ULL, origin_W, center);
    t.expect(map.commit_frame_observations(b2), "扫描头归属: 批2提交成功");
    auto v2 = map.acquire_read_view();
    expect_view_consistent(t, map, v2, 2, "扫描头归属/批2");
    t.expect(v2.tracking_surfaces.size() == 1 && v2.pending_surfaces.empty(), "扫描头归属: 独立扫描 2.9s 后晋升 Active");
    if (v2.tracking_surfaces.size() != 1) return;
    const auto s2 = v2.tracking_surfaces[0];
    t.expect(s2.state == umap::LifecycleState::Active && s2.capture_count == 2 &&
                 s2.first_hit_ns == 2'500'000'000 && s2.last_hit_ns == 2'900'000'000 && near(s2.occupancy_log_odds, 1.70, 1e-9),
             "扫描头归属: 混合回波按墙点空间归属 2.9s（非最小 2.7s）");
    // 第 3 批：同扫描 B 的剩余切片 + 远场 A 回波；不得重复计 capture/占据，也不得误晋升。
    auto b3 = make_batch(map, CommitMode::Tracking, 3, 3'000'000'000, pose);
    add_world_points(b3, wall, pose, false, sid, idx);
    append_return(b3, pose, 2'700'000'000ULL, origin_W, far_W);
    append_return(b3, pose, 2'900'000'000ULL, origin_W, center);
    t.expect(map.commit_frame_observations(b3), "扫描头归属: 批3提交成功");
    auto v3 = map.acquire_read_view();
    expect_view_consistent(t, map, v3, 3, "扫描头归属/批3");
    t.expect(v3.tracking_surfaces.size() == 1 && v3.pending_surfaces.empty(), "扫描头归属: 仍为单一 tracking 面");
    if (v3.tracking_surfaces.size() == 1) {
        const auto &s3 = v3.tracking_surfaces[0];
        t.expect(s3.state == umap::LifecycleState::Active && s3.capture_count == 2 &&
                     s3.last_hit_ns == 2'900'000'000 && s3.point_count == 243 && near(s3.occupancy_log_odds, 1.70, 1e-9),
                 "扫描头归属: B 剩余切片不重复计 capture/占据、不误晋升（仍 Active）");
    }
}

} // namespace

int main() {
    TestReport t;
    test_same_voxel_two_orthogonal_walls(t);
    test_voxel_slot_limit(t);
    test_tangent_parallel_transport(t);
    test_cold_start_state_machine(t);
    test_cross_view_required_for_verified(t);
    test_scan_stamp_attribution_and_dedup(t);
    if (t.failures == 0) {
        std::cout << "{\"suite\":\"unified_frontend_map_structure\",\"result\":\"PASS\",\"checks\":"
                  << t.checks << "}\n";
        return 0;
    }
    std::cout << "{\"suite\":\"unified_frontend_map_structure\",\"result\":\"FAIL\",\"checks\":"
              << t.checks << ",\"failures\":" << t.failures << "}\n";
    return 1;
}
