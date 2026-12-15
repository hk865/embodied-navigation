#pragma once

#include "common_lib.h"
#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace embodied_navigation::live_frontend {

namespace detail {
struct RuntimeState;
} // namespace detail

// 统一前端地图配置（体素只作 O(1) 空间索引，格内支持多槽独立物理表面与几何-纹理解耦表征）。
struct UnifiedFrontendMapConfig {
    double voxel_size_m = 0.5;
    uint32_t max_slots_per_voxel = 8; // 槽号为 0 到 7，与物理面编号无关
    size_t max_active_surfaces = 8000;
    double local_window_radius_m = 45.0;

    // 谱间隔、曲率分裂与收敛冻结门槛（防单线/混面法向乱转与掠射角噪点污染成熟墙体）。
    uint32_t min_plane_points = 5;
    double max_plane_thickness_m = 0.08; // sqrt(lambda_0) 上限
    double min_second_span_m = 0.05;     // sqrt(lambda_1) 下限，区分薄片与单条扫描线
    double min_spectral_gap = 1e-4;      // lambda_1 - lambda_0 下限
    double curvature_eps_m = 0.01;       // 曲率分裂允许偏差 l <= sqrt(2 * eps / kappa)
    uint32_t freeze_min_points = 50;     // 收敛冻结最小累积点数

    // 有限支撑域与外推保护（拒绝越过门洞/边缘的无限平面误匹配）。
    double support_margin_m = 0.05;
    uint32_t active_min_hits = 2;
    uint32_t verify_min_hits = 3;
    int64_t verify_span_ns = 500'000'000;
    double active_cov_inflation = 4.0;   // 冷启动 Active 表面的保守方差放大倍数

    // 穿空清理与遮挡保护门槛（近景遮挡冻结保护背景墙，多视角穿空转 Disputed/Archived）。
    double occlusion_margin_m = 0.25;
    double min_pass_cos = 0.20;
    double min_clear_range_m = 0.30;
    // 实测方向已知，但波束覆盖和量程来自传感器标定。未知时不得凭默认值退役历史面。
    double ray_max_range_m = 0.0;
    double ray_angular_resolution_rad = 0.0;
    uint32_t dispute_passes = 1;
    uint32_t archive_passes = 2;

    // 解耦纹素层级与各向异性调度边界（单位：m^-1 与像素）。
    double max_texel_footprint_px = 4.0;
    int min_texel_grid = 8;
    int max_texel_grid = 64;
};

// 物理表面上的稳定切平面局部坐标系与有限二维支撑域：
// X_m(xi) = q_0 + B_0 * xi + n_0 * d，xi 为二维米制坐标，d 为相对锚点的高度。
// 重算主平面时按重力投影（斜墙）或上一切基投影保持 (e1, e2) 连续，避免特征向量翻转导致纹理跳动。
struct SurfaceTangentFrame {
    Eigen::Vector3d anchor_W = Eigen::Vector3d::Zero(); // 稳定锚点 q_0
    Eigen::Vector3d e1_W = Eigen::Vector3d::UnitX();     // 稳定切基列 e_1
    Eigen::Vector3d e2_W = Eigen::Vector3d::UnitY();     // 稳定切基列 e_2
    Eigen::Vector3d normal_W = Eigen::Vector3d::UnitZ(); // 单位法向 n
    Eigen::Vector2d uv_min_m = Eigen::Vector2d::Zero();  // 有限支撑域下界 [u_min, v_min]
    Eigen::Vector2d uv_max_m = Eigen::Vector2d::Zero();  // 有限支撑域上界 [u_max, v_max]
    // 包围盒只用于粗筛。细筛须命中实测覆盖格，门洞和断开区域没有支撑。
    double support_cell_m = 0.0;
    size_t support_cols = 0;
    std::vector<uint8_t> support_mask;
    double span_radius_m = 0.0;                          // 有效物理半径 l
    bool has_valid_basis = false;
};

// 一帧只拥有一份不可变的去畸变灰图。复用核心图像、内参、位姿及曝光证据，按需重建金字塔。
struct ReferenceImage {
    uint32_t camera_id = 0;
    uint64_t source_stamp_ns = 0; // 原消息时间，独立于 evidence.stamp_ns 的校准目标时间
    uint64_t calibration_revision = 1;
    Eigen::Isometry3d T_C_I = Eigen::Isometry3d::Identity();
    unified_map::VisualPatchEvidence evidence{};
};

// 关键帧共视关系。每个有效采样保留物理位置、源像素与层级，改姿后可重投影和撤回。
struct TexelObservation {
    std::shared_ptr<const ReferenceImage> source;
    Eigen::Vector2d local_uv_m = Eigen::Vector2d::Zero();
    Eigen::Vector2d pixel_level_zero = Eigen::Vector2d::Zero();
    int pyramid_level = 0;
    double intensity = 0.0;
    double variance = 0.0; // 曝光校正后的独立光度方差
};

struct SurfaceTexelPatch {
    uint64_t patch_id = 0;
    uint64_t surface_id = 0;
    uint64_t last_observed_keyframe_id = 0;
    Eigen::Vector2d local_uv_center_m = Eigen::Vector2d::Zero();
    Eigen::Vector2d resolution_uv_m = Eigen::Vector2d(0.02, 0.02);
    int grid_u = 8;
    int grid_v = 8;

    // 行优先索引 v * grid_u + u。遮挡后各纹素的有效历史和精度可以不同。
    struct Texel {
        double mean = 0.0;
        double history_precision = 0.0;
        std::vector<TexelObservation> views; // 仅含有效独立历史，同一帧同一像素只算一次
    };
    std::vector<Texel> texels;
};

// 前端可查询的物理表面只读记录（面向几何匹配、共享误差 Woodbury 消元与动态屏蔽）。
struct SurfacePrimitiveView {
    uint64_t surface_id = 0;
    // 同一面可以跨桶。同一物体的不同面在单一来源诊断中合组。
    uint64_t source_group_id = 0;
    std::vector<unified_map::VoxelKey> occupied_voxels;
    uint64_t anchor_keyframe_id = 0;
    uint64_t version = 1;

    unified_map::LifecycleState state = unified_map::LifecycleState::Candidate;
    bool is_converged = false; // 成熟后冻结几何更新，保留重访、冲突及修订证据
    double static_prior = 0.5;
    double occupancy_log_odds = 0.0;
    double tracking_variance_scale = 1.0; // Active 面采用保守放大倍率，Verified 为 1.0

    uint32_t point_count = 0;
    uint32_t capture_count = 0;
    uint32_t independent_passes = 0; // 去重的有效穿空次数，不能把遮挡记为穿空
    uint32_t independent_view_count = 0; // 按真实发射位置和面中心去重的穿空视角数
    uint32_t consistent_motion_frames = 0; // 经位姿、曝光和遮挡复核后的同向异常帧数
    int64_t first_hit_ns = 0;
    int64_t last_hit_ns = 0;
    // 几何锚点 q 为质心。sigma_pi 在 q 处、沿稳定切基定义，不以纹理原点代替。
    Eigen::Vector3d center_W = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal_W = Eigen::Vector3d::UnitZ();
    double offset_W = 0.0;                                 // -normal_W.dot(center_W)
    Eigen::Vector3d eigenvalues_asc = Eigen::Vector3d::Zero(); // (lambda_0 <= lambda_1 <= lambda_2)
    double spectral_gap = 0.0;                                 // lambda_1 - lambda_0
    Eigen::Matrix3d sigma_pi = Eigen::Matrix3d::Identity() * 0.01; // 最小 3-DoF 平面参数协方差 (d_nu1, d_nu2, d_h)
    Eigen::Matrix<double, 6, 6> sigma_6d = Eigen::Matrix<double, 6, 6>::Zero(); // 诊断与 RViz 兼容协方差

    SurfaceTangentFrame tangent_frame{};
    std::vector<std::shared_ptr<const SurfaceTexelPatch>> texels;
};

// 同一块可能部分被挡。只返回当前切点仍可见的纹素下标。
struct VisibleTexels {
    std::shared_ptr<const SurfaceTexelPatch> patch;
    std::vector<size_t> indices;
};

// 共享前景深度网格：统一栅格化本帧实测回波与历史/争论表面，供选点、终态重投影与遮挡复核共用。
// 每个像素单元记录最小正深度及最近来源归属（0 表示本帧实测回波，非零为历史表面 surface_id）。
struct ForegroundDepthGrid {
    int img_width = 0;
    int img_height = 0;
    int cells_x = 0;
    int cells_y = 0;
    int cell_px = 8;
    std::vector<double> min_depth;
    std::vector<uint64_t> min_owner_id; // 0=本帧实测回波；非零=历史表面 surface_id
    bool valid() const noexcept {
        return img_width > 0 && img_height > 0 && cells_x > 0 && cells_y > 0 &&
               min_depth.size() == static_cast<size_t>(cells_x) * static_cast<size_t>(cells_y) &&
               min_owner_id.size() == min_depth.size();
    }
};

// 点到统一物理表面的候选几何关联结果。
struct SurfaceGeometryQueryHit {
    bool found = false;
    bool ambiguous = false;
    bool rejected_infinite_extrapolation = false; // 超出有限支撑域或门洞边界时置 true
    bool rejected_spectral_gap = false;           // 谱间隔不足（疑似单扫描线/折边混面）
    uint64_t surface_id = 0;
    size_t surface_index = 0; // 指向当前视图，避免按点复制全部纹素
    Eigen::Vector3d point_world = Eigen::Vector3d::Zero();
    double signed_distance_m = 0.0;
    double total_meas_var_m2 = 0.0; // 点与面投影方差之和，仅供门控，不含模型和位姿
};

// 当前帧求解期间持有的不可变地图读视图（整个帧求解周期内表面列表与版本号冻结不变）。
struct FrozenFrontendMapView {
    unified_map::SnapshotMetadata meta{};
    UnifiedFrontendMapConfig config{};
    bool bootstrap_allowed = false; // 仅新建或显式重置后的初始化期，丢跟踪不重开
    // 同版最近一次成功跟踪的时间与位姿，用于核验静态参照相对位移。零编号表示不可用。
    uint64_t last_tracking_id = 0;
    int64_t last_tracking_stamp_ns = 0;
    Eigen::Isometry3d last_tracking_T_W_I = Eigen::Isometry3d::Identity();
    // 仅跟踪集合可出残差。其他活面只做跨帧确认、遮挡和争议复核。
    std::vector<SurfacePrimitiveView> tracking_surfaces;
    std::vector<SurfacePrimitiveView> pending_surfaces;
    std::unordered_map<uint64_t, size_t> id_to_index;
    std::unordered_map<unified_map::VoxelKey, std::vector<size_t>, unified_map::VoxelKeyHash>
        voxel_to_indices;
    // 待确认/争议/归档面按占据体素（空则中心体素）建立的索引，指向 pending_surfaces。
    // 供估计器在生成射线与遮挡查询时快速定位 Disputed 面，无需线性遍历全部 pending 面。
    std::unordered_map<unified_map::VoxelKey, std::vector<size_t>, unified_map::VoxelKeyHash>
        pending_voxel_to_indices;
};

// 初始化只积累待验证证据。正式跟踪须有可信收敛后验。默认拒绝。
enum class CommitMode { Reject, Bootstrap, Tracking };

// 同一批同时提交原始证据和归属，写者先检查基版，拒绝时不改变任何状态。
struct FrameMapCommitBatch {
    CommitMode mode = CommitMode::Reject;
    unified_map::SnapshotMetadata base{};
    uint64_t keyframe_id = 0;
    int64_t stamp_ns = 0;
    Eigen::Isometry3d T_W_I = Eigen::Isometry3d::Identity();
    Eigen::Matrix<double, 6, 6> pose_cov = Eigen::Matrix<double, 6, 6>::Identity() * 1e-4;
    bool pose_valid = false;
    bool lidar_admitted = false;
    bool visual_admitted = false;
    bool extrinsic_valid = false;

    struct PointSampleI {
        size_t point_index = 0; // 指向本帧降采样点，后端快照沿用同一静态子集
        uint64_t surface_id = 0; // 若已有精确关联则沿用，否则按体素槽位分配/新建
        Eigen::Vector3d point_I = Eigen::Vector3d::Zero();
        Eigen::Matrix3d cov_I = Eigen::Matrix3d::Identity() * 1e-4;
        double static_prior = 0.5;
        // 该点对应实测回波的原始扫描头；0 表示未知，由地图按 measured_returns 解析。
        int64_t scan_stamp_ns = 0;
    };
    std::vector<PointSampleI> static_lidar_points;
    std::vector<PointSampleI> candidate_lidar_points;
    // 实测回波按帧内序号寻址。重投影要重新判交，不能直接沿用旧的穿空结论。
    std::vector<DeskewedReturn> measured_returns;
    struct RayAssociation {
        size_t return_index = 0;
        uint64_t surface_id = 0;
        bool is_hit = true; // 假值仅表示已验证穿空
    };
    std::vector<RayAssociation> rays;
    // 尚无足够支持点建面时也可保留通过质量检查的共视来源，供后续重投影。
    std::shared_ptr<const ReferenceImage> reference_image;
    // 首见表面尚未分配编号时，以本批候选点下标关联，建槽后再绑定纹素。
    struct PatchSample {
        uint64_t surface_id = 0;
        uint64_t patch_id = 0;
        size_t candidate_index = 0;
        TexelObservation observation{};
    };
    std::vector<PatchSample> observed_texels;
    // 异常运动可作为反证，不能混入静态纹素均值。重放时按新位姿重新计算预测像素。
    struct MotionMatch {
        uint64_t surface_id = 0;
        uint64_t patch_id = 0;
        size_t texel_index = 0;
        uint64_t reference_keyframe_id = 0;
        Eigen::Vector2d observed_pixel = Eigen::Vector2d::Zero(); // 当前零层独立匹配位置
        int residual_sign = 0; // 曝光校正后光度残差方向，零表示缺少方向证据
        Eigen::Matrix2d match_cov = Eigen::Matrix2d::Zero(); // 仅匹配误差，像素平方
    };
    std::vector<MotionMatch> motion_matches;
};

// 统一前端可逆地图枢轴（完全替代旧版双容器 voxel_map_ 与 feat_map）：
// 1. 同一张活地图同时服务高频前端只读查询、深度遮挡 Z-buffer 与后端可逆重合成；
// 2. 分开存储关键帧局部 10 标量原始证据 M_k^(I)、原始射线、视觉参考块与当前融合后验；
// 3. 严格执行“先冻结查询 -> 终态单次原子写图”，消灭串联半途写图导致的锚点撕裂。
class UnifiedFrontendMap {
  public:
    explicit UnifiedFrontendMap(UnifiedFrontendMapConfig config = {});

    // 获取本帧求解期间只读且内部自洽的冻结地图视图（整个帧优化期内不被修改）。
    [[nodiscard]] FrozenFrontendMapView acquire_read_view() const;

    // 依据预测世界点查询有限支撑域与谱间隔合格的候选静态物理表面（同格多槽择优）。
    [[nodiscard]] static SurfaceGeometryQueryHit query_surface_correspondence(
        const FrozenFrontendMapView &view,
        const Eigen::Vector3d &point_W,
        const Eigen::Matrix3d &point_cov_W);

    // 针对候选表面列表做 Z-buffer 深度遮挡判定，返回可见且未被前景遮挡的可逆纹素候选。
    [[nodiscard]] static std::vector<VisibleTexels>
    query_unoccluded_texel_candidates(
        const FrozenFrontendMapView &view,
        const std::vector<DeskewedReturn> &measured_returns,
        const Eigen::Isometry3d &T_C_I,
        const Eigen::Isometry3d &T_C_W,
        int img_width,
        int img_height,
        double fx,
        double fy,
        double cx,
        double cy);

    // 构建共享前景深度网格：本帧实测回波（owner=0）+ tracking 面及 Disputed 待复核面的历史支撑栅格化。
    [[nodiscard]] static ForegroundDepthGrid build_shared_foreground_depth_grid(
        const FrozenFrontendMapView &view,
        const std::vector<DeskewedReturn> &measured_returns,
        const Eigen::Isometry3d &T_C_I,
        const Eigen::Isometry3d &T_C_W,
        int img_width,
        int img_height,
        double fx,
        double fy,
        double cx,
        double cy);

    // 共享单纹素可见性判定：正深度、2px 边距、实测支撑、掠射角与共享深度遮挡统一在此实现。
    [[nodiscard]] static bool texel_visible_in_shared_depth(
        const FrozenFrontendMapView &view,
        const ForegroundDepthGrid &depth,
        const SurfacePrimitiveView &surface,
        const SurfaceTexelPatch &patch,
        size_t texel_index,
        const Eigen::Isometry3d &T_C_W,
        int img_width,
        int img_height,
        double fx,
        double fy,
        double cx,
        double cy);

    // 每帧最多一次原子提交，含裁剪和所有派生索引的同步换版。
    [[nodiscard]] bool commit_frame_observations(const FrameMapCommitBatch &batch);

    // 接收后端位姿修订增量：校验 reset_generation 后按关键帧归属执行 T_k M_k^(I) T_k^T 重合成。
    [[nodiscard]] unified_map::UnifiedReversibleMap::CommitResult
    apply_backend_delta(const unified_map::BackendDeltaProposal &delta);

    // 清空地图并递增 reset_generation，阻止旧线程回灌。
    void trigger_reset();

    [[nodiscard]] unified_map::SnapshotMetadata current_metadata() const;
    [[nodiscard]] unified_map::UnifiedReversibleMap::LifecycleSummary lifecycle_summary() const;
    [[nodiscard]] const UnifiedFrontendMapConfig &config() const noexcept { return config_; }

  private:
    UnifiedFrontendMapConfig config_;
    // 唯一写者维护核心账本。查询视图由同版账本派生。
    std::unique_ptr<unified_map::UnifiedReversibleMap> reversible_core_;
    // 运行时权威状态（多槽表面、切基、纹理池、生命周期与已发布视图），定义在实现侧内部头。
    std::shared_ptr<detail::RuntimeState> runtime_;
};

} // 命名空间 embodied_navigation::live_frontend
