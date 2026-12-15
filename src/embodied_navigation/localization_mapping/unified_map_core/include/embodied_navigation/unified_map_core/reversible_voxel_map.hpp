#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace embodied_navigation::unified_map {

// 三轴体素生命周期状态（配合截断对数几率与静态先验正交维护）。
enum class LifecycleState : uint8_t {
    Candidate = 0, // 新观测待验，仅建档，不参与静态跟踪与长期建图
    Active = 1,    // 短期可信活跃几何，以保守方差支撑新区域冷启动跟踪
    Verified = 2,  // 满足时间跨度与多帧一致性，供长期定位与回环使用
    Disputed = 3,  // 遭高置信未遮挡穿空，立即撤除静态权重待复核
    Archived = 4,  // 确认迁出并封闭当前 4D 观测阶段，从静态 SLAM 移除
};

// 空间体素整数索引键。
struct VoxelKey {
    int64_t x = 0;
    int64_t y = 0;
    int64_t z = 0;

    bool operator==(const VoxelKey &other) const noexcept {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct VoxelKeyHash {
    size_t operator()(const VoxelKey &k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.x) * 73856093ULL;
        h ^= static_cast<uint64_t>(k.y) * 19349663ULL;
        h ^= static_cast<uint64_t>(k.z) * 83492791ULL;
        return static_cast<size_t>(h);
    }
};

// 十标量齐次二阶充分统计点簇，支持 O(1) 加点、合并与 SE(3) 共轭重算。
struct Cluster10d {
    double weight_sum = 0.0;
    Eigen::Vector3d first_moment = Eigen::Vector3d::Zero();
    Eigen::Matrix3d second_moment = Eigen::Matrix3d::Zero();
    uint32_t point_count = 0;

    // 常数时间累加单个局部系点（仅接受有限正权重）。
    void add_point(const Eigen::Vector3d &point, double weight = 1.0) noexcept;

    // 常数时间合并同坐标系下的两个点簇。
    void merge(const Cluster10d &other) noexcept;

    // 常数时间按 T_target_source 对 4x4 齐次二阶矩作合同变换 T * M * T^T。
    [[nodiscard]] Cluster10d transformed(const Eigen::Isometry3d &T_target_source) const noexcept;

    // 常数时间恢复质心、主平面法向与升序特征值谱。
    struct GeometrySummary {
        bool valid = false;
        Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
        Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
        Eigen::Vector3d eigenvalues_asc = Eigen::Vector3d::Zero();
        double spectral_gap = 0.0;
        // PCA 切向主轴：分别对应中间特征值 lambda_1 与最大特征值 lambda_2 的单位特征向量。
        // 用于把切向角度方差从 PCA 主轴系旋转到稳定切基 E，避免直接按特征值顺序错配方向。
        Eigen::Vector3d tangent_v1 = Eigen::Vector3d::UnitX();
        Eigen::Vector3d tangent_v2 = Eigen::Vector3d::UnitY();
    };

    [[nodiscard]] GeometrySummary eigen_geometry(uint32_t min_points = 5) const noexcept;
};

// 轻量二维灰度视图，供无 OpenCV 依赖的多视角光度残差双线性采样与求导。
struct GrayImageView {
    int width = 0;
    int height = 0;
    std::vector<float> intensities; // 行优先 [y * width + x]

    [[nodiscard]] bool valid() const noexcept {
        return width >= 4 && height >= 4 &&
               intensities.size() == static_cast<size_t>(width) * static_cast<size_t>(height);
    }

    // 双线性插值采样及像面梯度 (dI/du, dI/dv)；边界外或近边缘返回 false。
    bool sample_bilinear(double u, double v, double &intensity, double &grad_u,
                         double &grad_v, double border = 1.5) const noexcept;
};

// 视觉原始观测证据：绑定关键帧相机状态与参考局部纹素采样，绝不烘焙替代激光统计。
struct VisualPatchEvidence {
    uint64_t keyframe_id = 0;
    int64_t stamp_ns = 0;
    Eigen::Isometry3d T_C_W = Eigen::Isometry3d::Identity();
    Eigen::Matrix<double, 6, 6> pose_cov = Eigen::Matrix<double, 6, 6>::Identity() * 1e-4;
    double fx = 500.0;
    double fy = 500.0;
    double cx = 320.0;
    double cy = 240.0;
    double exposure_a = 1.0;
    double exposure_b = 0.0;
    double intensity_sigma = 2.0;
    GrayImageView image;
    std::vector<Eigen::Vector2d> sample_uv;
    std::vector<double> sample_intensities;
};

// 融合后的共享表面几何估计（可由多视角 V+I 精化并发布新版本号）。
struct FusedSurfaceEstimate {
    uint64_t surface_id = 0;
    VoxelKey voxel_key{};
    uint64_t anchor_keyframe_id = 0;
    Eigen::Vector3d center_W = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal_W = Eigen::Vector3d::UnitZ();
    double offset_W = 0.0;
    Eigen::Matrix3d cov_3x3 = Eigen::Matrix3d::Identity() * 0.01;
    uint64_t version = 1;
    bool needs_split = false;
    LifecycleState state = LifecycleState::Candidate;
    double static_prior = 0.5;
    double occupancy_log_odds = 0.0;
    double tracking_variance_scale = 1.0;
};

// 4D 半静态时间存在阶段：严格区分“最后确认在场”与“首次可靠穿空确认离开”。
struct PresenceEpisode {
    int64_t t_first_seen_ns = 0;
    int64_t t_last_confirmed_present_ns = 0;
    std::optional<int64_t> t_first_confirmed_cleared_ns;
    bool is_open = true;
    uint64_t evidence_version = 1;
};

// 单条原始射线观测证据（用于无截断减法误差的跨位姿修订重放）。
struct RawRayEvidence {
    uint64_t keyframe_id = 0;
    uint64_t surface_id = 0;
    int64_t stamp_ns = 0;
    Eigen::Vector3d origin_I = Eigen::Vector3d::Zero();
    Eigen::Vector3d hit_point_I = Eigen::Vector3d::Zero();
    bool is_hit = true; // true: 命中支持表面; false: 穿空自由射线
    bool pose_valid = true;
    bool extrinsic_valid = true;
    bool in_fov = true;
    uint64_t calibration_revision = 1;
};

// 逐项混合数值位模式，避免对象填充、指针地址及哈希表遍历顺序影响几何摘要。
struct GeometryDigest {
    uint64_t value = 14695981039346656037ULL;
    void mix(uint64_t word) noexcept {
        value = (value ^ word) * 1099511628211ULL;
        value ^= value >> 32;
    }
    void scalar(double x) noexcept {
        uint64_t bits;
        std::memcpy(&bits, &x, sizeof(bits));
        mix(bits);
    }
    template <class Surfaces>
    static uint64_t surfaces(const Surfaces &items) {
        uint64_t sum = 0;
        for (const auto &[id, s] : items) {
            GeometryDigest d;
            d.mix(id);
            d.mix(s.version);
            d.mix(static_cast<uint64_t>(s.state));
            d.scalar(s.occupancy_log_odds);
            d.scalar(s.static_prior);
            for (int i = 0; i < 3; ++i) {
                d.scalar(s.center_W[i]);
                d.scalar(s.normal_W[i]);
            }
            sum += d.value;
        }
        return sum;
    }
};

// 不可变快照元数据：防止跨代、旧会话与 Reset 前陈旧后端结果污染活地图。
struct SnapshotMetadata {
    uint64_t snapshot_id = 1;
    uint64_t base_snapshot_id = 0;
    uint64_t reset_generation = 0;
    uint64_t pose_revision = 0;
    uint64_t observation_watermark = 0;
    uint64_t geometry_dependencies_hash = 0;
    uint64_t correction_reference_keyframe_id = 0;
    uint64_t calibration_revision = 1;
};

// 只读地图快照：前端单帧求解与规划器消费同一不可变视图。
struct MapSnapshot {
    SnapshotMetadata meta;
    std::map<uint64_t, Eigen::Isometry3d> keyframe_poses;
    std::vector<FusedSurfaceEstimate> surfaces;
};

// 关键帧入库观测批次（先经前端测量质量校验后再投递给活地图）。
struct KeyframeObservationBatch {
    uint64_t keyframe_id = 0;
    int64_t stamp_ns = 0;
    Eigen::Isometry3d T_W_I = Eigen::Isometry3d::Identity();
    bool pose_valid = true;
    bool extrinsic_valid = true;
    uint64_t calibration_revision = 1;

    struct SurfacePointsI {
        uint64_t surface_id = 0;
        std::vector<Eigen::Vector3d> points_I;
        double static_prior = 0.5;
    };
    std::vector<SurfacePointsI> lidar_clusters;
    std::vector<RawRayEvidence> rays;
    std::vector<std::pair<uint64_t, VisualPatchEvidence>> visual_patches;
};

// 后端优化产出的位姿增量提案，需通过依赖与 reset_generation 校验才可原子提交。
struct BackendDeltaProposal {
    uint64_t base_snapshot_id = 0;
    uint64_t reset_generation = 0;
    uint64_t base_observation_watermark = 0;
    uint64_t correction_reference_keyframe_id = 0;
    uint64_t calibration_revision = 1;
    std::map<uint64_t, Eigen::Isometry3d> updated_keyframe_poses;
    // 旧提案通过快照号回查摘要，显式携带时须与基版一致。
    std::optional<uint64_t> geometry_dependencies_hash;
};

// 统一地图核心配置参数。
struct UnifiedMapConfig {
    double voxel_size_m = 0.5;
    double log_odds_min = -3.5;
    double log_odds_max = 3.5;
    double log_odds_hit = 0.85;
    double log_odds_free = 1.20;

    // 生命周期与冷启动门限
    uint32_t active_min_hits = 2;
    uint32_t verify_min_hits = 3;
    int64_t verify_span_ns = 500'000'000; // 0.5s 时间跨度门槛
    double active_cov_inflation = 4.0;     // Active 面用于跟踪时的保守方差放大因子
    double max_plane_thickness_m = 0.08;
    double min_spectral_gap = 1e-4;

    // 严格穿空退权门限（防遮挡误删）
    double occlusion_margin_m = 0.25;
    double min_pass_cos = 0.20;
    double min_clear_range_m = 0.30;
    uint32_t dispute_passes = 1;
    uint32_t archive_passes = 2;

    // 多视角视觉+IMU 表面法向精化参数
    double min_parallax_ratio = 0.04;
    double min_grad_energy = 20.0;
    double refine_max_lidar_rms_m = 0.06;
    int refine_max_iterations = 8;

    // 实时前端滑窗与内存上界：<=0 或 true 时保持全量保留（兼容单测与离线后端）。
    size_t max_surfaces = 0;
    double retain_radius_m = 0.0;
    bool store_raw_points = true;
};

// 统一可逆四态体素-纹素地图核心（同一枢纽服务前端实时查询、多视角精化与后端重投影）。
class UnifiedReversibleMap {
  public:
    explicit UnifiedReversibleMap(UnifiedMapConfig config = {});

    // 在保留已入库统计与状态前提下更新配置（供实时前端启用局部滑窗上界）。
    void set_config(UnifiedMapConfig config) {
        std::lock_guard<std::mutex> lock(mutex_);
        config_ = config;
    }

    // 无碰撞 21-bit 坐标打包：在 +/-524 km 范围内将网格坐标双射映射到唯一非零 uint64 surface_id。
    [[nodiscard]] static uint64_t pack_grid_surface_id(const Eigen::Vector3d &p_W,
                                                         double voxel_size_m = 0.5) noexcept {
        const double inv_vs = 1.0 / std::max(1e-3, voxel_size_m);
        constexpr int64_t bias = (1LL << 20);
        constexpr int64_t mask = (1LL << 21) - 1LL;
        const int64_t vx = static_cast<int64_t>(std::floor(p_W.x() * inv_vs)) + bias;
        const int64_t vy = static_cast<int64_t>(std::floor(p_W.y() * inv_vs)) + bias;
        const int64_t vz = static_cast<int64_t>(std::floor(p_W.z() * inv_vs)) + bias;
        return (1ULL << 63) |
               (static_cast<uint64_t>(vx & mask) << 42) |
               (static_cast<uint64_t>(vy & mask) << 21) |
               static_cast<uint64_t>(vz & mask);
    }

    // 写入关键帧 LiDAR 点簇、原始射线与视觉证据，驱动四态机与 4D 存在阶段转移。
    void ingest_keyframe(const KeyframeObservationBatch &batch, uint64_t frontend_surfaces = 0);

    // 供前端跟踪查询兼容表面：Verified 优先 + 近期可信 Active（带保守方差），排除 Candidate/Disputed/Archived。
    [[nodiscard]] std::vector<FusedSurfaceEstimate>
    query_tracking_surfaces(const SnapshotMetadata &expected_meta) const;

    // 利用多视角视觉纹理与相机位姿不确定度边缘化精化共享表面法向（2-DoF），绝不篡改 LiDAR 原始点簇。
    struct NormalRefineResult {
        bool updated = false;
        bool needs_split = false;
        double residual_before = 0.0;
        double residual_after = 0.0;
        Eigen::Vector3d refined_normal_W = Eigen::Vector3d::UnitZ();
        std::string reason;
    };
    NormalRefineResult refine_surface_normal_multiview(uint64_t surface_id);

    // 校验依赖与 reset_generation 后原子提交后端位姿修订，合并新帧、O(1) 重算或重分桶并重放原始射线。
    struct CommitResult {
        bool committed = false;
        uint64_t new_snapshot_id = 0;
        uint32_t rebucketed_surfaces = 0;
        std::string rejection_reason;
    };
    CommitResult commit_backend_delta(const BackendDeltaProposal &delta, uint64_t frontend_surfaces = 0);

    // 触发系统重置：递增 reset_generation 并清空活跃状态，阻断旧异步后台结果回灌。
    void trigger_reset();

    // 获取只读原子快照供前端当帧或规划器消费。
    [[nodiscard]] SnapshotMetadata current_metadata() const;
    [[nodiscard]] std::optional<FusedSurfaceEstimate> get_surface(uint64_t surface_id) const;
    [[nodiscard]] std::optional<Cluster10d>
    get_raw_cluster(uint64_t surface_id, uint64_t keyframe_id) const;
    [[nodiscard]] std::vector<PresenceEpisode> get_presence_episodes(uint64_t surface_id) const;

    // 统计四态生命周期各类别数量（用于在线遥测与单元检验）。
    struct LifecycleSummary {
        size_t keyframes = 0;
        size_t candidate = 0;
        size_t active = 0;
        size_t verified = 0;
        size_t disputed = 0;
        size_t archived = 0;
    };
    [[nodiscard]] LifecycleSummary lifecycle_summary() const;

  private:
    // 有界快照元数据史：保留最近 1024 个快照，供后端修订核验基版水位与依赖。
    static constexpr size_t kMaxSnapshotHistory = 1024;
    static constexpr size_t kMaxRecentKeyframePoses = 256;

    struct InternalSurface {
        uint64_t surface_id = 0;
        VoxelKey voxel_key{};
        uint64_t anchor_keyframe_id = 0;
        LifecycleState state = LifecycleState::Candidate;
        double static_prior = 0.5;
        double occupancy_log_odds = 0.0;
        uint32_t hit_count = 0;
        uint32_t unoccluded_free_passes = 0;
        int64_t first_hit_ns = 0;
        int64_t last_hit_ns = 0;
        int64_t last_free_pass_ns = -1;
        uint64_t version = 1;
        bool needs_split = false;
        bool has_visual_normal_override = false;

        Eigen::Vector3d center_W = Eigen::Vector3d::Zero();
        Eigen::Vector3d normal_W = Eigen::Vector3d::UnitZ();
        double offset_W = 0.0;
        Eigen::Matrix3d cov_3x3 = Eigen::Matrix3d::Identity() * 0.01;

        // LiDAR 证据归属：SurfaceID x KeyframeID -> 10 标量点簇 + 局部支持点（跨体素重分桶用）
        std::map<uint64_t, Cluster10d> kf_clusters_I;
        std::map<uint64_t, std::vector<Eigen::Vector3d>> kf_points_I;

        // 视觉证据池与 4D 观测阶段账本
        std::vector<VisualPatchEvidence> visual_patches;
        std::vector<PresenceEpisode> episodes;
    };

    VoxelKey voxel_of(const Eigen::Vector3d &point_W) const noexcept;
    void recompute_lidar_geometry_locked(InternalSurface &surf);
    void apply_ray_pass_locked(InternalSurface &surf, const RawRayEvidence &ray,
                               const Eigen::Isometry3d &T_W_I, bool is_replay);
    void push_snapshot_history_locked(uint64_t frontend_surfaces = 0);
    [[nodiscard]] const SnapshotMetadata *find_snapshot_metadata_locked(uint64_t snapshot_id) const noexcept;
    static double clamp_val(double v, double lo, double hi) noexcept;

    UnifiedMapConfig config_;
    mutable std::mutex mutex_;
    SnapshotMetadata meta_;
    std::map<uint64_t, Eigen::Isometry3d> keyframe_poses_;
    std::unordered_map<uint64_t, InternalSurface> surfaces_;
    std::vector<RawRayEvidence> ray_history_;
    std::deque<SnapshotMetadata> snapshot_history_;
};

// 实时 10 Hz 前端体素动静分流与轻量射线穿空清理配置。
struct RealtimeDynamicFilterConfig {
    double voxel_size_m = 0.25;
    size_t warmup_scans = 5;
    uint32_t min_free_passes = 3;
    uint32_t verify_static_hits = 4;
    double ray_min_range_m = 0.8;
    double ray_max_range_m = 16.0;
    double ray_surface_margin_m = 0.45;
    double prune_radius_m = 22.0;
    size_t max_sampled_rays = 256;
    size_t min_cluster_points = 3;
    size_t max_voxels = 140000;
    size_t stale_scans = 60;
};

// 单条刚触发争议或归档的实测穿透射线证据（保留原始扫描时刻、外参及质量标识以驱动可逆地图生命周期）。
struct ClearedRayEvidence {
    uint64_t scan_id = 0;
    int64_t stamp_ns = 0;
    bool pose_valid = true;
    bool extrinsic_valid = true;
    uint64_t calibration_revision = 1;
    Eigen::Vector3d origin_W = Eigen::Vector3d::Zero();
    Eigen::Vector3d voxel_center_W = Eigen::Vector3d::Zero();
    Eigen::Vector3d ray_hit_W = Eigen::Vector3d::Zero();
};

// 单帧动静点分流结果与需要从前端八叉树逐出的幽灵平面中心。
struct ScanSplitResult {
    std::vector<uint8_t> is_dynamic;
    size_t box_excluded_count = 0;
    size_t nis_outlier_count = 0;
    size_t free_space_dynamic_count = 0;
    size_t static_kept_count = 0;
    std::vector<Eigen::Vector3d> newly_evicted_centers_W;
    std::vector<ClearedRayEvidence> newly_evicted_rays;
};

// 前端实时 10 Hz 射线穿空 + 三态邻域保护动静分流器。
class RealtimeDynamicFilter {
  public:
    explicit RealtimeDynamicFilter(RealtimeDynamicFilterConfig config = {});

    // 因果查询点是否处于已知动态/已穿空域，同时受 1-ring Verified 静态邻域保护。
    [[nodiscard]] bool is_known_dynamic_voxel(const Eigen::Vector3d &p_W) const noexcept;

    // 基于上帧状态分类当前点云（防泄漏），随后用静态点更新命中并沿实测射线穿空更新状态。
    ScanSplitResult classify_and_update(const Eigen::Vector3d &origin_W,
                                        const std::vector<Eigen::Vector3d> &points_W,
                                        const std::vector<uint8_t> &box_excluded,
                                        const std::vector<uint8_t> &nis_outlier,
                                        int64_t stamp_ns = 0,
                                        bool pose_valid = true,
                                        bool extrinsic_valid = true,
                                        uint64_t calibration_revision = 1);

    [[nodiscard]] size_t scan_count() const noexcept { return scan_count_; }
    [[nodiscard]] size_t voxel_count() const noexcept { return voxels_.size(); }

  private:
    struct VoxelCell {
        Eigen::Vector3d center_W = Eigen::Vector3d::Zero();
        LifecycleState state = LifecycleState::Candidate;
        uint32_t static_hits = 0;
        uint32_t free_passes = 0;
        uint32_t consecutive_free = 0;
        uint32_t recovery_static_hits = 0;
        uint32_t reoccupy_static_scans = 0;
        size_t last_seen_scan = 0;
    };

    [[nodiscard]] VoxelKey voxel_of(const Eigen::Vector3d &p_W) const noexcept;
    [[nodiscard]] Eigen::Vector3d voxel_center(const VoxelKey &key) const noexcept;
    [[nodiscard]] bool has_verified_neighbor(const VoxelKey &key) const noexcept;
    [[nodiscard]] bool voxel_is_verified(const VoxelKey &key) const noexcept;
    void prune_far_voxels(const Eigen::Vector3d &origin_W);

    RealtimeDynamicFilterConfig config_;
    size_t scan_count_ = 0;
    size_t next_prune_scan_ = 0;
    std::unordered_map<VoxelKey, VoxelCell, VoxelKeyHash> voxels_;
};

} // namespace embodied_navigation::unified_map
