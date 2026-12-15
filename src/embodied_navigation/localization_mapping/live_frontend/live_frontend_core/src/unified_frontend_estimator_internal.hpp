#pragma once

// 统一前端估计器内部共享结构、阶段算法入口与数值对拍接口。
// 仅供 src 实现翻译单元与 C++ 单元测试包含，不属于 ROS 公共 ABI。

#include "unified_frontend_estimator.hpp"
#include "unified_frontend_estimator_math.hpp"

#include <array>
#include <functional>
#include <memory>
#include <unordered_map>
#include <vector>

namespace embodied_navigation::live_frontend::estimator_internal {

// LVFT 外部弱先验面的虚拟几何缓存：由 verify_and_associate_geometry 清空并写入，
// compress_moments_and_select_lidar 与联合组装只读使用。每次 verify 都从头重填。
struct LvftPlaneCache {
    std::unordered_map<uint64_t, SurfacePlane> planes;
};

// 由表面视图构造求解平面：E 取稳定切基（必要时由法向构造确定基），Sigma_pi_eff 已乘 scale。
SurfacePlane make_surface_plane(const SurfacePrimitiveView &view);

// 由法向构造确定性切基（与 map 首次建基规则一致：斜墙用重力上方向投影，否则取最不平行轴）。
Eigen::Vector3d fallback_tangent_e1(const Eigen::Vector3d &normal);

// 解析激光组对应的平面：map 面按 surface_index 取；LVFT 虚拟面按 surface_id 查缓存。
bool resolve_group_plane(const LvftPlaneCache *cache, const FrozenFrontendMapView &map_view,
                         const VerifiedSurfaceLidarGroup &group, SurfacePlane &plane);

// 单源关键组剔除掩码（按 source_group_id 整组聚合，与 groups 等长）：
// 组内任一成员被判定为单源关键且整组未获独立静态佐证时，整组剔除；
// dynamic_split_enabled=false 时全为 0（不做单源剔除）。
// 计数口径：result.rejected_single_source = 本掩码非零条目数（被整组剔除的组条目数，
// 不是 distinct source_group 数、也不是点数），与 compress_moments_and_select_lidar 实际
// 排除出法方程的组及 gated_in_count（仅统计未被剔除组）严格一致。
// 独立静态佐证条件：整组全部成员均为非 LVFT 地图面，且 state==Verified、
// static_prior>=0.70、capture_count>=map_view.config.verify_min_hits。
std::vector<unsigned char> single_source_rejection_mask(
    const LvftPlaneCache *cache, const FrozenFrontendMapView &map_view,
    const std::vector<VerifiedSurfaceLidarGroup> &groups,
    const UnifiedFrontendEstimatorConfig &config);

// 当前图像光度噪声标准差：sqrt(visual.img_point_cov)（无效时回退 2.0）。
double frame_intensity_sigma(const UnifiedFrontendEstimatorConfig &config);

// 终态射线关联：沿每条实测回波同时判交 tracking 面与 pending 中 Disputed 面，取全局最近面；
// delta_m 纳入测距/位姿/面不确定度与角分辨率足迹，近景遮挡不输出，仅远于 r_s+delta_m 才记穿空。
std::vector<FrameMapCommitBatch::RayAssociation> build_rays(
    const FrozenFrontendMapView &map_view, const std::vector<DeskewedReturn> &returns,
    const Eigen::Isometry3d &T_W_I, const Mat6 &pose_cov);
inline std::vector<FrameMapCommitBatch::RayAssociation> build_rays(
    const FrozenFrontendMapView &view, const LidarFrameInput &frame, const Eigen::Isometry3d &pose) {
    return build_rays(view, frame.measured_returns, pose, frame.prior.cov.topLeftCorner<6, 6>());
}

// 逐点扫描头归属解析：把 PointSampleI::point_I 解析到对应实测回波的原始 scan_stamp_ns。
// 有效回波仅有 1 个 distinct 非零扫描头时 O(1) 广播；多个扫描头时用 0.25m 体素哈希 +
// 27 邻域最近 ret.hit_I（0.5m 内）匹配；无匹配回退 frame.stamp_ns。点与回波同在 IMU 系。
class PointScanStampResolver {
  public:
    explicit PointScanStampResolver(const LidarFrameInput &frame);
    [[nodiscard]] int64_t resolve(const Eigen::Vector3d &point_I) const;

  private:
    enum class Mode : uint8_t { kFallback, kSingle, kSpatial };
    struct CellKey {
        int64_t x = 0, y = 0, z = 0;
        bool operator==(const CellKey &o) const noexcept { return x == o.x && y == o.y && z == o.z; }
    };
    struct CellHash {
        size_t operator()(const CellKey &k) const noexcept {
            uint64_t h = 1469598103934665603ULL;
            for (const int64_t v : {k.x, k.y, k.z}) {
                h ^= static_cast<uint64_t>(v);
                h *= 1099511628211ULL;
            }
            return static_cast<size_t>(h);
        }
    };
    struct IndexedReturn {
        Eigen::Vector3d hit_I = Eigen::Vector3d::Zero();
        int64_t scan_stamp_ns = 0;
    };
    Mode mode_ = Mode::kFallback;
    int64_t fallback_stamp_ns_ = 0;
    int64_t single_stamp_ns_ = 0;
    std::vector<IndexedReturn> returns_;
    std::unordered_map<CellKey, std::vector<size_t>, CellHash> cells_;
};

// 灰度金字塔（0..2 层）：层 l 尺寸 floor(w/2^l) x floor(h/2^l)，2x2 均值下采样。
struct ImagePyramid {
    static constexpr int kMaxLevels = 3;
    std::array<unified_map::GrayImageView, kMaxLevels> levels;
    int num_levels = 0;
    bool valid() const noexcept { return num_levels > 0 && levels[0].valid(); }
};
ImagePyramid build_image_pyramid(const cv::Mat &gray);

// 纹素中心几何：X_W=anchor+e1*u+e2*v+n*(n.(center-anchor))，u/v 相对 anchor。
struct TexelWorldGeometry {
    Eigen::Vector3d point_W = Eigen::Vector3d::Zero();
    Eigen::Vector2d local_uv_from_patch_center = Eigen::Vector2d::Zero(); // 写入 TexelObservation::local_uv_m
    Eigen::Vector2d tangent_uv_from_anchor = Eigen::Vector2d::Zero();
};
TexelWorldGeometry texel_world_geometry(const SurfacePlane &plane,
                                        const SurfaceTexelPatch &patch, size_t texel_index);
TexelWorldGeometry texel_world_geometry(const SurfacePrimitiveView &surface,
                                        const SurfaceTexelPatch &patch, size_t texel_index);

// 面扰动非线性延拓：X'(eta)=X+n*([-(X-q)^T E, 1] eta)，仅供中心差分对拍。
Eigen::Vector3d perturb_world_point_by_plane(const SurfacePlane &plane,
                                             const Eigen::Vector3d &point_W,
                                             const Eigen::Vector3d &eta);

// 单纹素视觉行求值上下文与结果（J_state 列序 0-2 δφ、3-5 δt、6 δa；J_plane 3 列）。
struct VisualRowContext {
    SurfacePlane plane;
    Eigen::Vector3d point_W = Eigen::Vector3d::Zero(); // 名义世界点 X
    Eigen::Isometry3d T_C_I = Eigen::Isometry3d::Identity();
    double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
    const ImagePyramid *pyramid = nullptr;
    int level = 0;
    double c_mean = 0.0;
    bool exposure_estimate_en = true;
};

struct VisualRowResult {
    bool valid = false;
    Eigen::Vector2d pixel_level_zero = Eigen::Vector2d::Zero();
    Eigen::Vector2d grad0 = Eigen::Vector2d::Zero(); // 2^{-l} grad I_l
    double intensity = 0.0;                          // I_l(u_l,v_l)
    double residual = 0.0;                           // r_V = a I_l - c_mean
    Eigen::Matrix<double, 1, 7> J_state = Eigen::Matrix<double, 1, 7>::Zero();
    Eigen::RowVector3d J_plane = Eigen::RowVector3d::Zero();
};

// 在给定状态与可选面扰动下求残差、梯度与解析雅可比；plane_eta 为空表示名义面。
VisualRowResult evaluate_visual_row(const StatesGroup &state, const VisualRowContext &ctx,
                                    const Eigen::Vector3d *plane_eta = nullptr);

// 联合求解的视觉行块：weight=w_eff*huber_w，J_state 1x7，J_plane 1x3（未白化）。
// has_context=true 时携带非线性代价复核所需上下文（由纹素评估路径填充），
// evaluate_joint_nonlinear_cost 据此在候选状态重算残差与 Huber 权重；
// 测试直接构造的裸行 has_context=false，代价复核退化为冻结残差。
struct VisualRowBlock {
    uint64_t surface_id = 0;
    Eigen::Matrix<double, 1, 7> J_state = Eigen::Matrix<double, 1, 7>::Zero();
    Eigen::RowVector3d J_plane = Eigen::RowVector3d::Zero();
    double residual = 0.0;
    double weight = 0.0;
    bool has_context = false;
    double w_eff = 0.0;
    double h = 0.0;
    double sigma_I = 2.0;
    double c_mean = 0.0;
    int pyramid_level = 0;
    Eigen::Vector3d point_W = Eigen::Vector3d::Zero();
    bool exposure_estimate_en = true;
};

// 单纹素完整评估结果：选点与终态打包共用同一采样/门控公式。
struct EvaluatedTexel {
    SelectedVisualTexel selected;
    SurfacePlane plane;
    uint64_t surface_id = 0;
    Eigen::Vector2d local_uv_m = Eigen::Vector2d::Zero();
    Eigen::Vector2d pixel_level_zero = Eigen::Vector2d::Zero();
    Eigen::Vector2d grad0 = Eigen::Vector2d::Zero();
    int pyramid_level = 0;
    double intensity = 0.0;    // I_l
    double intensity_sigma = 2.0;
    double h = 0.0;
    double w_c = 0.0;
    double w_eff = 0.0;
    double residual = 0.0;
    double residual_gate_sq = 0.0; // r_V^2 * w_eff
    double score = 0.0;
    bool has_row = false;
    VisualRowBlock row;
};

// 视觉选点输出：selected 顺序为 h>0 行（分数降序）后接 h==0 证据纹素（确定序）。
struct VisualSelectionOutput {
    std::vector<SelectedVisualTexel> selected;
    std::vector<VisualRowBlock> rows;
    std::vector<EvaluatedTexel> evaluated;
};

VisualSelectionOutput select_weak_subspace_texels_impl(
    const UnifiedFrontendEstimatorConfig &config, const FrozenFrontendMapView &map_view,
    const LidarFrameInput &frame, const CurrentImage &image, const ImagePyramid &pyramid,
    const StatesGroup &trial_state, const LiveSurfaceFrame &live_frame,
    const unified_map::LidarDiagnosisResult &lidar_diag,
    const std::unordered_set<uint64_t> &rejected_sources = {});

// 后续轮/终态对已选纹素集重投影、重采样并核验可见性与遮挡。
struct SelectedTexelEvaluationOutput {
    std::vector<VisualRowBlock> rows;
    std::vector<EvaluatedTexel> evaluated;
    size_t rejected_occluded = 0;
};

SelectedTexelEvaluationOutput evaluate_selected_texels_impl(
    const UnifiedFrontendEstimatorConfig &config, const FrozenFrontendMapView &map_view,
    const LidarFrameInput &frame, const CurrentImage &image, const ImagePyramid &pyramid,
    const StatesGroup &state, const LiveSurfaceFrame &live_frame,
    const std::vector<SelectedVisualTexel> &selected, bool recheck_visibility,
    const std::unordered_set<uint64_t> &rejected_sources = {});

// 终态视觉运动反证：在最终位姿下重采样全部可见 h>0 纹素，统计同面同号超 3σ 异常
//（同面同号 >=2 个，或单个 >=6σ 极强异常），生成 MotionMatch 供 map 降权/争议判定。
std::vector<FrameMapCommitBatch::MotionMatch> collect_visual_motion_matches(
    const UnifiedFrontendEstimatorConfig &config, const FrozenFrontendMapView &map_view,
    const LidarFrameInput &frame, const CurrentImage &image, const ImagePyramid &pyramid,
    const StatesGroup &state, const LiveSurfaceFrame &live_frame,
    const std::unordered_set<uint64_t> &rejected_sources = {});

// 面扰动的白化行：u + d^T beta，d = S^T A^T / sigma，秩亏时末尾补零。
struct PlaneHuberRow {
    Eigen::Vector3d d = Eigen::Vector3d::Zero();
    double u = 0.0;
    double inv_sigma = 0.0;
    double delta = 0.0;
};

// 纯激光诊断与联合求解共用同一面扰动最优解及其偏移后的鲁棒权。
Eigen::Matrix4d robust_lidar_moment(
    const SurfacePlane &plane, const PlaneLinearization &lin, const std::vector<size_t> &indices,
    const std::vector<pointWithVar> &points, const UnifiedFrontendEstimatorConfig &config);

// 每次位姿更新后立即剔除已失去归属、动态或创新超限的定位点。
void recheck_active_points(const FrozenFrontendMapView &map_view, const LidarFrameInput &frame,
                           const StatesGroup &state, const LiveSurfaceFrame &live_frame,
                           const UnifiedFrontendEstimatorConfig &config,
                           std::vector<VerifiedSurfaceLidarGroup> &active);

// 全量候选仅由本次核验产生；抛光时与给定的定位子集求交。
CompressedLidarSelection select_associated_lidar(
    const LvftPlaneCache *cache, const FrozenFrontendMapView &map_view,
    const LidarFrameInput &frame, const std::vector<VerifiedSurfaceLidarGroup> &groups,
    const StatesGroup &state, const UnifiedFrontendEstimatorConfig &config,
    std::vector<VerifiedSurfaceLidarGroup> &active, bool keep_subset);

// 联合系统输入：每面一条记录，含可选未消元激光矩与视觉行；共享 L+V 面只消元一次。
struct JointSurfaceInput {
    SurfacePlane plane;
    bool has_lidar = false;
    Eigen::Matrix4d M = Eigen::Matrix4d::Zero(); // 未消元 10 标量矩
    std::vector<VisualRowBlock> visual_rows;
    std::vector<size_t> point_indices;
    std::vector<PlaneHuberRow> frozen_rows; // 先激光后视觉，回溯时仅替换名义残差
    double linear_exposure = 1.0;
    bool valid = true;
};

using NonlinearCostSurface = JointSurfaceInput;

struct JointSurfaceContribution {
    uint64_t surface_id = 0;
    bool has_lidar = false;
    bool has_visual = false;
    Mat19 H = Mat19::Zero();
    Vec19 g = Vec19::Zero();
    double cost = 0.0;
};

struct JointSystem {
    bool valid = false;
    Mat19 H = Mat19::Zero();        // A = Lambda0 + sum H_j + H_Z（不含阻尼）
    Vec19 g = Vec19::Zero();        // g = g0 + sum g_j + g_Z
    Mat19 prior_H = Mat19::Zero();  // Lambda0
    Vec19 prior_g = Vec19::Zero();  // g0
    Mat19 zupt_H = Mat19::Zero();
    Vec19 zupt_g = Vec19::Zero();
    std::vector<JointSurfaceContribution> surfaces;
};

// 单次 3x3 Schur 消元（S 参数化，与 C=H_ee+Sigma^{-1} 满秩等价；Sigma 秩亏/为零时同样成立）。
bool schur_eliminate_plane(const Mat19 &H_xx, const Eigen::Matrix<double, 19, 3> &H_xe,
                           const Eigen::Matrix3d &H_ee, const Vec19 &g_x,
                           const Eigen::Vector3d &g_e, const Eigen::Matrix3d &sigma_pi_eff,
                           Mat19 &H_out, Vec19 &g_out, double *cost_correction = nullptr);

// 组装 19 维联合法方程：纯 L 走 Woodbury；纯 V 与共享 L+V 用未消元块单次 Schur；ZUPT 可选。
JointSystem assemble_joint_system(const StatesGroup &linear_state, const StatesGroup &prior,
                                  const std::vector<JointSurfaceInput> &surfaces,
                                  bool include_zupt = false, double zupt_sigma_v = 0.02);

// 由当前切点的激光组与视觉行构造联合输入（重算权重/M，不得跨轮复用）。
std::vector<JointSurfaceInput> build_joint_surfaces(
    const LvftPlaneCache *cache, const FrozenFrontendMapView &map_view,
    const LidarFrameInput &frame, const std::vector<VerifiedSurfaceLidarGroup> &groups,
    const std::vector<VisualRowBlock> &visual_rows, const StatesGroup &linear_state,
    const UnifiedFrontendEstimatorConfig &config,
    const std::unordered_set<uint64_t> &rejected_sources = {});

// LM 阻尼线搜索：求解 (A+lambda*diag(A)) raw=-g，并要求 Q(alpha*raw)<0 且有限。
bool compute_lm_step(const Mat19 &A, const Vec19 &g, double &lambda, Vec19 &delta, double &alpha);

// 固定活跃集真实非线性代价函数（a_cand -> E(x_cand)）。
using NonlinearCostFunctor = std::function<double(const StatesGroup &)>;

// 带真实非线性代价核验的 LM 线搜索：在模型下降 Q(cand)<0 基础上，要求
// E(apply_state_delta(x, cand)) <= E(x)。代价上升则 alpha 减半至 2^-12；仍不降则
// lambda*=10 重新求解。接受时 delta=cand 并返回 true；24 次尝试均失败返回 false。
bool compute_lm_step_with_cost(const Mat19 &A, const Vec19 &g, const StatesGroup &x,
                               const NonlinearCostFunctor &nonlinear_cost, double &lambda,
                               Vec19 &delta, double &alpha, double *accepted_lambda = nullptr);

// 固定切点的独立噪声与面雅可比，候选位姿重投影后每面重新求
// min_beta [0.5 ||beta||^2 + sum_i Huber(u_i(x_cand) + d_i^T beta)]。
// 原始先验与可选静止项各计入一次。
// 任一行在 x_cand 失效或代价非有限时返回 +infinity，供线搜索拒绝该步。
double evaluate_joint_nonlinear_cost(const StatesGroup &x_cand, const StatesGroup &prior,
                                     const std::vector<pointWithVar> &points_body,
                                     const std::vector<NonlinearCostSurface> &surfaces,
                                     const CurrentImage *image, const ImagePyramid *pyramid,
                                     const UnifiedFrontendEstimatorConfig &config,
                                     bool include_zupt, double zupt_sigma_v);

} // namespace embodied_navigation::live_frontend::estimator_internal
