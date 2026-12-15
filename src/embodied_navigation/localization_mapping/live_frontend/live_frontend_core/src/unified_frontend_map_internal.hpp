// UnifiedFrontendMap 内部状态与跨翻译单元辅助函数声明（仅实现侧使用）。
#pragma once

#include "unified_frontend_map.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace embodied_navigation::live_frontend::detail {

// 资源上界：每面折叠关键帧簇数、每纹素历史视图数、参考图像池容量、占据体素数。
constexpr size_t kMaxKeyframeClusters = 8;
constexpr size_t kMaxPatchesPerSurface = 16;
constexpr size_t kMaxTexelViews = 8;
constexpr size_t kMaxReferenceImages = 16;
constexpr size_t kMaxOccupiedVoxels = 128;
constexpr size_t kMaxRecentKeyframes = 256;
// 去重账本每面仅保留最近 64 条，总计由单调计数维护；穿空视角最多 8 个。
constexpr size_t kMaxDedupLedger = 64;
constexpr size_t kMaxFreeViews = 8;
// 可重放帧窗口与快照元数据史上限（与核心 1024 对齐）。
constexpr size_t kMaxReplayFrames = 256;
constexpr size_t kMaxSnapshotHistory = 1024;
constexpr double kPi = 3.14159265358979323846;
constexpr double kMinRayDeltaM = 0.05;
// 占据对数几率单票增量：与既有契约/配置保持一致（每 (surface, scan) 至多一次命中票与一次穿空票）。
constexpr double kLogOddsHit = 0.85;
constexpr double kLogOddsFree = 1.20;
constexpr double kDefaultSupportCellM = 0.05;
constexpr double kFixedCellMaxSpanM = 3.2;
constexpr int kForegroundCellPx = 8;
// 独立穿空视角多样性门槛：平移 >=0.10 m 或方向夹角 >=5°。
constexpr double kFreeViewMinShiftM = 0.10;
constexpr double kFreeViewMinAngleRad = 5.0 * kPi / 180.0;

struct VoxelKeyLess {
    bool operator()(const unified_map::VoxelKey &a, const unified_map::VoxelKey &b) const noexcept {
        if (a.x != b.x) return a.x < b.x;
        if (a.y != b.y) return a.y < b.y;
        return a.z < b.z;
    }
};

// 单次自由穿空的真实视角记录：发射原点与指向表面中心的世界方向，用于区分独立复核视角。
struct FreeViewRecord {
    Eigen::Vector3d origin_W = Eigen::Vector3d::Zero();
    Eigen::Vector3d dir_W = Eigen::Vector3d::UnitX();
};

// 运行时权威表面记录：几何、生命周期、原始证据与纹理补丁均由唯一写者维护。
struct RuntimeSurface {
    uint64_t surface_id = 0;
    uint64_t source_group_id = 0;
    std::vector<unified_map::VoxelKey> occupied_voxels;
    unified_map::VoxelKey center_voxel{};
    uint64_t anchor_keyframe_id = 0;
    uint64_t version = 1;
    unified_map::LifecycleState state = unified_map::LifecycleState::Candidate;
    bool is_converged = false;
    double static_prior = 0.5;
    double occupancy_log_odds = 0.0;
    double tracking_variance_scale = 1.0;
    uint32_t point_count = 0;
    // 单调计数：独立点命中扫描数与独立穿空扫描数；不随去重账本截断而回退。
    uint32_t capture_count = 0;
    uint32_t independent_passes = 0;
    uint32_t consistent_motion_frames = 0;
    int motion_sign = 0;
    uint64_t patch_eviction_watermark = 0;
    int64_t first_hit_ns = 0;
    int64_t last_hit_ns = 0;
    Eigen::Vector3d center_W = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal_W = Eigen::Vector3d::UnitZ();
    double offset_W = 0.0;
    Eigen::Vector3d eigenvalues_asc = Eigen::Vector3d::Zero();
    double spectral_gap = 0.0;
    Eigen::Matrix3d sigma_pi = Eigen::Matrix3d::Identity() * 0.01;
    Eigen::Matrix<double, 6, 6> sigma_6d = Eigen::Matrix<double, 6, 6>::Zero();
    // PCA 切向主轴（世界系单位正交向量），用于将角度方差旋转到稳定切基 E。
    Eigen::Vector3d pca_v1_W = Eigen::Vector3d::UnitX();
    Eigen::Vector3d pca_v2_W = Eigen::Vector3d::UnitY();
    SurfaceTangentFrame tangent_frame{};
    std::vector<std::shared_ptr<const SurfaceTexelPatch>> patches;
    // 原始证据：IMU 局部系关键帧簇与支持点，用于后端修订重聚合与支撑重建。
    std::map<uint64_t, unified_map::Cluster10d> kf_clusters_I;
    std::map<uint64_t, std::vector<Eigen::Vector3d>> kf_points_I;
    // 独立扫描去重账本（仅保留最近 64 条用于去重）：点与射线共享命中记录，自由穿空另记。
    std::set<int64_t> hit_scan_ids;
    std::set<uint64_t> hit_keyframe_ids;
    std::set<int64_t> free_scan_ids;
    uint64_t last_occupied_kf = 0;
    std::set<int64_t> candidate_free_seen;
    // 真实不同视角的自由穿空记录（上限 8），Disputed -> Archived 的独立视角依据。
    std::vector<FreeViewRecord> free_views;
    int64_t last_hit_stamp_ns = 0;
    // 内部标志：谱分解是否有效（不直接发布，用于几何合格性与 sigma_pi 回退）。
    bool eigen_valid = false;
};

// 一次提交内纹理补丁的写时复制工作表：键为 patch_id，值为本批可修改副本。
struct PatchWorkSet {
    std::unordered_map<uint64_t, std::shared_ptr<SurfaceTexelPatch>> patches;
};

// 新候选分簇输入点（保留 IMU 系坐标与候选点下标映射）。
struct ClusterInputPoint {
    Eigen::Vector3d point_I = Eigen::Vector3d::Zero();
    Eigen::Vector3d point_W = Eigen::Vector3d::Zero();
    int candidate_index = -1;
    int64_t scan_stamp_ns = 0;
};

// 可重放的纯数据地图状态（无互斥量，可拷贝用于后端修订的 shadow 重放）。
struct RuntimeMapState {
    std::unordered_map<uint64_t, RuntimeSurface> surfaces;
    // 中心体素索引：隐式 pending/tracking 匹配按中心体素 + 1-ring 查询。
    std::unordered_map<unified_map::VoxelKey, std::vector<uint64_t>, unified_map::VoxelKeyHash> center_index;
    // 占据体素索引：槽上限计数与支持覆盖查询。
    std::unordered_map<unified_map::VoxelKey, std::vector<uint64_t>, unified_map::VoxelKeyHash> occupied_index;
    std::map<uint64_t, Eigen::Isometry3d> keyframe_poses;
    std::deque<std::shared_ptr<const ReferenceImage>> reference_pool;
    // 参考图像指针 -> 引用它的表面集合；池逐出时仅清理受影响面，避免每帧全图遍历。
    std::unordered_map<const ReferenceImage *, std::unordered_set<uint64_t>> image_surface_refs;
    uint64_t next_surface_id = 1;
    uint64_t next_patch_id = 1;
    uint64_t last_committed_keyframe_id = 0;
    int64_t last_committed_stamp_ns = 0;
    uint64_t last_tracking_id = 0;
    int64_t last_tracking_stamp_ns = 0;
    Eigen::Isometry3d last_tracking_T_W_I = Eigen::Isometry3d::Identity();
    uint32_t commits_since_kf_prune = 0;
    // 首个可跟踪面出现后关闭，仅重置时重开；不能按观测水位是否为零判断第二帧。
    bool bootstrap_allowed = true;
    // 仅 < earliest_replayable_kf_id 的旧关键帧允许折叠簇；窗内关键帧保留原始归属供精确重放。
    uint64_t earliest_replayable_kf_id = 0;
    std::shared_ptr<const FrozenFrontendMapView> published_view;
};

// 保留已提交帧的原始证据与当前修订位姿。
struct CommittedFrameRecord {
    uint64_t keyframe_id = 0;
    Eigen::Isometry3d T_W_I = Eigen::Isometry3d::Identity();
    FrameMapCommitBatch batch;
};

// 地图唯一运行时权威状态（可重放状态 + 互斥量 + 后端修订账本）。
struct RuntimeState : RuntimeMapState {
    mutable std::mutex mutex;
    std::deque<CommittedFrameRecord> replay_ledger;
    // 已淘汰前缀的滚动基态；其中关键帧均早于 earliest_replayable_kf_id，不可再被修订。
    RuntimeMapState checkpoint;
    Eigen::Isometry3d T_map_odom = Eigen::Isometry3d::Identity();
    std::deque<unified_map::SnapshotMetadata> snapshot_history;
};

inline double clamp_value(double v, double lo, double hi) noexcept {
    return std::max(lo, std::min(hi, v));
}

inline unified_map::VoxelKey voxel_key_of(const Eigen::Vector3d &p_W, double voxel_size_m) noexcept {
    const double inv = 1.0 / std::max(1e-3, voxel_size_m);
    return unified_map::VoxelKey{static_cast<int64_t>(std::floor(p_W.x() * inv)),
                                 static_cast<int64_t>(std::floor(p_W.y() * inv)),
                                 static_cast<int64_t>(std::floor(p_W.z() * inv))};
}

inline Eigen::Vector3d voxel_center_W(const unified_map::VoxelKey &key, double voxel_size_m) noexcept {
    return Eigen::Vector3d{(static_cast<double>(key.x) + 0.5) * voxel_size_m,
                           (static_cast<double>(key.y) + 0.5) * voxel_size_m,
                           (static_cast<double>(key.z) + 0.5) * voxel_size_m};
}

inline bool finite_isometry(const Eigen::Isometry3d &T) noexcept {
    if (!T.matrix().allFinite()) return false;
    const Eigen::Matrix3d R = T.linear();
    const Eigen::Matrix3d ortho_err = R.transpose() * R - Eigen::Matrix3d::Identity();
    return ortho_err.cwiseAbs().maxCoeff() <= 1e-6 && R.determinant() > 0.5;
}

inline double rotation_angle_rad(const Eigen::Matrix3d &a, const Eigen::Matrix3d &b) noexcept {
    const Eigen::Matrix3d rel = a.transpose() * b;
    const double cos_angle = clamp_value(0.5 * (rel.trace() - 1.0), -1.0, 1.0);
    return std::acos(cos_angle);
}

template <typename Fn>
inline void for_each_neighbor_voxel(const unified_map::VoxelKey &center, Fn &&fn) {
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                fn(unified_map::VoxelKey{center.x + dx, center.y + dy, center.z + dz});
            }
        }
    }
}

// 有界去重账本插入：集合仅保留最近 cap 条（按值升序淘汰最旧），返回是否为新插入。
template <typename T>
inline bool insert_bounded_ledger(std::set<T> &ledger, const T &value, size_t cap = kMaxDedupLedger) {
    // 水位以外的旧扫描无法证明独立，重发时不能重新获得票数。
    if ((ledger.size() >= cap && value <= *ledger.begin()) || ledger.count(value)) return false;
    ledger.insert(value);
    while (ledger.size() > cap) ledger.erase(ledger.begin());
    return true;
}

// 右扰动旋转在机体系，平移在世界系。以真实回波为杠杆臂，保留两块间的交叉协方差。
inline double ray_margin(const UnifiedFrontendMapConfig &cfg, const DeskewedReturn &ret,
                         const Eigen::Isometry3d &pose, const Eigen::Matrix<double, 6, 6> &cov,
                         const Eigen::Vector3d &normal, double plane_var, double range, double incidence) {
    const Eigen::Vector3d lever = pose.linear() * ret.hit_I;
    Eigen::Matrix<double, 6, 1> J;
    J.head<3>() = pose.linear().transpose() * lever.cross(normal);
    J.tail<3>() = normal;
    const double sigma = ret.range_sigma_m > 0 && std::isfinite(ret.range_sigma_m) ? ret.range_sigma_m : 0.02;
    const double variance = J.dot(cov * J) + plane_var + sigma * sigma;
    if (!std::isfinite(variance)) return std::numeric_limits<double>::quiet_NaN();
    const double uncertainty = range * cfg.ray_angular_resolution_rad + 3.0 * std::sqrt(std::max(0., variance));
    return std::max(kMinRayDeltaM, cfg.occlusion_margin_m + uncertainty / std::max(cfg.min_pass_cos, incidence));
}

// ---------- 支撑域、切基与匹配（query.cpp） ----------
Eigen::Vector2d point_tangent_uv(const SurfaceTangentFrame &frame, const Eigen::Vector3d &p_W) noexcept;
bool mask_cell_direct(const SurfaceTangentFrame &frame, double u, double v) noexcept;
bool mask_cell_with_neighbors(const SurfaceTangentFrame &frame, double u, double v) noexcept;
bool support_contains_uv(const SurfaceTangentFrame &frame, double u, double v, double margin_m,
                         bool allow_neighbor) noexcept;
bool point_in_support(const RuntimeSurface &s, const Eigen::Vector3d &p_W, double margin_m,
                      bool require_mask, bool allow_neighbor) noexcept;
bool explicit_attach_valid(const RuntimeSurface &s, const Eigen::Vector3d &p_W,
                           const UnifiedFrontendMapConfig &cfg) noexcept;
bool implicit_match_ok(const RuntimeSurface &s, const Eigen::Vector3d &p_W,
                       const UnifiedFrontendMapConfig &cfg, double &plane_dist,
                       double &center_dist) noexcept;

// ---------- 几何、切基、协方差与索引（map.cpp） ----------
void build_tangent_frame_first(RuntimeSurface &s, const std::vector<Eigen::Vector3d> &support_points_W,
                               const UnifiedFrontendMapConfig &cfg);
void update_tangent_frame_parallel_transport(RuntimeSurface &s, const Eigen::Vector3d &old_normal,
                                             const std::vector<Eigen::Vector3d> &support_points_W,
                                             const UnifiedFrontendMapConfig &cfg);
void build_initial_geometry(RuntimeSurface &s, const Eigen::Vector3d &sensor_W,
                            const std::vector<Eigen::Vector3d> &support_points_W,
                            const UnifiedFrontendMapConfig &cfg);
void rebuild_geometry_from_kf(RuntimeSurface &s, const RuntimeMapState &st,
                              const UnifiedFrontendMapConfig &cfg, bool force_recompute);
void recompute_occupied_voxels(RuntimeSurface &s, const std::vector<Eigen::Vector3d> &support_points_W,
                               double voxel_size_m);
void compute_sigma_pi(RuntimeSurface &s, const UnifiedFrontendMapConfig &cfg);
bool spectral_geometry_ok(const RuntimeSurface &s, const UnifiedFrontendMapConfig &cfg) noexcept;
bool geometry_qualified(const RuntimeSurface &s, const UnifiedFrontendMapConfig &cfg) noexcept;
void index_add_surface(RuntimeMapState &st, const RuntimeSurface &s);
void index_remove_surface(RuntimeMapState &st, const RuntimeSurface &s);
void index_update_surface(RuntimeMapState &st, RuntimeSurface &s,
                          const std::vector<Eigen::Vector3d> &support_points_W, double voxel_size_m);
void index_rebuild_all(RuntimeMapState &st, double voxel_size_m);
void remove_surface_locked(RuntimeMapState &st, uint64_t surface_id);
void append_keyframe_points(RuntimeSurface &s, uint64_t keyframe_id, const Eigen::Isometry3d &T_W_new,
                            const std::vector<Eigen::Vector3d> &points_I, const RuntimeMapState &st);

// ---------- 新 Candidate 分簇（query.cpp） ----------
// 平面 PCA 拟合与并查集：供体素内局部法向分裂、RANSAC 与共面碎片合并使用。
struct PcaPlane {
    bool valid = false;
    Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    Eigen::Vector3d eigenvalues_asc = Eigen::Vector3d::Zero();
};

inline PcaPlane fit_plane_pca(const std::vector<Eigen::Vector3d> &points_in,
                              const std::vector<size_t> &indices) {
    PcaPlane out;
    if (indices.empty()) return out;
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    for (size_t idx : indices) sum += points_in[idx];
    const Eigen::Vector3d mean = sum / static_cast<double>(indices.size());
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (size_t idx : indices) {
        const Eigen::Vector3d d = points_in[idx] - mean;
        cov.noalias() += d * d.transpose();
    }
    cov /= static_cast<double>(indices.size());
    cov = 0.5 * (cov + cov.transpose());
    if (!cov.allFinite()) return out;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov);
    if (solver.info() != Eigen::Success) return out;
    out.valid = true;
    out.centroid = mean;
    out.normal = solver.eigenvectors().col(0).normalized();
    out.eigenvalues_asc = solver.eigenvalues().cwiseMax(0.0);
    return out;
}

struct DisjointSet {
    std::vector<size_t> parent;
    explicit DisjointSet(size_t n) : parent(n) {
        for (size_t i = 0; i < n; ++i) parent[i] = i;
    }
    size_t find(size_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    void unite(size_t a, size_t b) {
        a = find(a);
        b = find(b);
        if (a != b) parent[b] = a;
    }
};

inline double normal_angle_deg(const Eigen::Vector3d &a, const Eigen::Vector3d &b) {
    const double cos_a = clamp_value(std::abs(a.dot(b)), 0.0, 1.0);
    return std::acos(cos_a) * 180.0 / kPi;
}

std::vector<std::vector<size_t>> cluster_voxel_points(const std::vector<Eigen::Vector3d> &points_W,
                                                      const UnifiedFrontendMapConfig &cfg);

// ---------- 参考图像池与纹素补丁（map.cpp） ----------
uint64_t reference_image_key(const std::shared_ptr<const ReferenceImage> &image) noexcept;
std::shared_ptr<SurfaceTexelPatch> create_default_patch(RuntimeSurface &s, RuntimeMapState &st,
                                                        const UnifiedFrontendMapConfig &cfg,
                                                        uint64_t requested_patch_id);
SurfaceTexelPatch *mutable_patch(RuntimeSurface &s, size_t patch_index, PatchWorkSet &work);
void recompute_texel_stat(SurfaceTexelPatch::Texel &texel);
void add_reference_to_pool(RuntimeMapState &st, const std::shared_ptr<const ReferenceImage> &image,
                           const UnifiedFrontendMapConfig &cfg, PatchWorkSet &work);
void insert_texel_view(SurfaceTexelPatch::Texel &texel, const TexelObservation &obs, uint64_t source_key);

// ---------- 发布视图、裁剪与来源分组（map.cpp / commit.cpp） ----------
SurfacePrimitiveView make_surface_primitive_view(const RuntimeSurface &s);
void rebuild_published_view(RuntimeMapState &st, const UnifiedFrontendMapConfig &cfg,
                            const unified_map::SnapshotMetadata &meta);
void prune_surfaces_if_needed(RuntimeMapState &st, const UnifiedFrontendMapConfig &cfg,
                              const Eigen::Vector3d &robot_W, int64_t now_ns);
void prune_keyframe_poses(RuntimeMapState &st);

// ---------- 提交主体与来源分组（commit.cpp） ----------
// 将一批已校验的帧观测写入 RuntimeMapState；在线提交与后端修订 shadow 重放共用。
// effective_T_W_I 为重放修订后的地图位姿，batch.T_W_I 使用该值；不访问核心与互斥量。
void apply_commit_batch_to_state(RuntimeMapState &st, const UnifiedFrontendMapConfig &config,
                                 const FrameMapCommitBatch &batch,
                                 const Eigen::Isometry3d &effective_T_W_I);
// 重算 source_group_id：Verified 独立（=surface_id），其余按占据体素 1-ring 连通分量取最小面号。
void recompute_source_groups(RuntimeMapState &st);

} // 命名空间 embodied_navigation::live_frontend::detail
