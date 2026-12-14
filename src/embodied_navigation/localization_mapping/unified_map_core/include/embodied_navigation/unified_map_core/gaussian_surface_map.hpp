#pragma once

#include "embodied_navigation/unified_map_core/surface_observation.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace embodied_navigation::unified_map {

// 规范切平面纹理边长与像素数：8x8 规范纹素网格，按双线性插值采样。
inline constexpr int kGaussianTextureSide = 8;
inline constexpr int kGaussianTexturePixels = kGaussianTextureSide * kGaussianTextureSide;
// 每个高斯跨视角语义对数似然保留的类别上限。
inline constexpr size_t kMaxGaussianSemanticClasses = 8;
// 软 Alpha-Compositing 射线命中所需的最小不透明度质量（低于该值视为未命中）。
inline constexpr double kGaussianMinHitCoverage = 0.12;

// 六档渐进对照方法：0 步硬边界 Surfel、0 步几何初始化高斯、1/5/20 步局部优化与 120 步全局批优化基准。
enum class ReconMethod : uint8_t {
    SurfelDirect0 = 0, GaussianInit0 = 1, GaussianOpt1 = 2,
    GaussianOpt5 = 3, GaussianOpt20 = 4, OfflineGlobal2DGS = 5,
};
inline constexpr size_t kReconMethodCount = 6;
[[nodiscard]] const char *recon_method_name(ReconMethod method) noexcept;
[[nodiscard]] std::vector<ReconMethod> all_recon_methods();

// 高斯表面地图配置：二阶矩初始化门限、扁平性约束与渲染截断。
struct GaussianMapConfig {
    uint32_t min_support_points = 5;
    double s_min_m = 0.02, s_max_m = 0.40, epsilon_min_m = 0.001;
    double epsilon_flatness_ratio = 0.05; // 法向厚度不超过 min(s1, s2) 的该比例，保证扁平 2D 高斯
    double texture_extent_sigma = 2.2;    // 规范纹理半覆盖范围（以切向主半轴 sigma 为单位）
    double kernel_cutoff = 0.05;          // 高斯核截断权重，低于该值不参与渲染
    double min_cos_incidence = 0.08, max_depth_m = 25.0;
    double alpha_min = 0.02, alpha_max = 0.98;
    double surfel_extent_sigma = 2.5;     // 硬边界 Surfel 椭圆半轴（高斯软核另按权重阈值截断）
    double default_intensity = 128.0;
};

// 单条各向异性 2D 高斯表面：几何来自 Cluster10d 二阶矩，纹理来自曝光归一化视觉块。
struct GaussianSurface {
    uint64_t surface_id = 0;
    Eigen::Vector3d center_W = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal_W = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d axis_u_W = Eigen::Vector3d::UnitX();
    Eigen::Vector3d axis_v_W = Eigen::Vector3d::UnitY();
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();   // 右手正交基 R=[u,v,n]，行列式为 +1
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Identity(); // 扁平协方差 Σ=R·diag(s1²,s2²,ε²)·Rᵀ
    double s1 = 0.0, s2 = 0.0, epsilon = 0.0;
    double alpha = 0.5;    // 不透明度 α_j = σ(ℓ_occ)
    double offset_m = 0.0; // 沿法向的 1-DoF 平面偏移（优化变量）
    double base_color = 128.0;
    bool has_texture = false, semantic_valid = false;
    uint32_t patch_count = 0, revisit_coverage = 0;
    uint64_t semantic_hits = 0;
    float unknown_logit = 0.0f;
    uint8_t observed_classes = 0;
    std::array<float, kGaussianTexturePixels> texture{};
    std::array<float, kMaxGaussianSemanticClasses> semantic_logits{};
    // 沿法向偏移后的实际平面中心。
    [[nodiscard]] Eigen::Vector3d plane_center() const noexcept { return center_W + offset_m * normal_W; }
};

// 渲染配置：hard_surfel=true 时输出硬边界平面纹理 Surfel 直接投影。
struct GaussianRenderConfig {
    bool hard_surfel = false;
    double kernel_cutoff = 0.05, min_cos_incidence = 0.08, max_depth_m = 25.0;
    double surfel_extent_sigma = 2.5, texture_extent_sigma = 2.2;
    size_t num_semantic_classes = 0; // 0 表示不渲染语义
};

// 单视角渲染结果：曝光归一化灰度、透射率加权预期深度、覆盖率与逐像素语义分布。
struct GaussianRenderResult {
    int width = 0, height = 0;
    std::vector<float> intensity; // 行优先 width*height，曝光归一化灰度
    std::vector<float> depth;     // 预期深度（相机 z，米）；未命中为 0
    std::vector<float> coverage;  // 1 - 最终透射率
    std::vector<uint16_t> semantic_top1; // 逐像素 Top-1 类别；无证据时为 0xFFFF
    std::vector<float> semantic_prob;    // 布局 [pixel * num_semantic_classes + class]
    size_t hit_pixels = 0;
};

// 局部/全局优化超参数；局部优化固定常数步长，保证 1/5/20 步为同一轨迹前缀。
struct GaussianOptimizeConfig {
    double texture_lr = 0.90, alpha_lr = 0.0002, scale_lr = 0.02;
    double offset_lr = 0.005, normal_lr = 0.002;
    double photo_weight = 1.0, depth_weight = 0.80, normal_weight = 0.50;
    double offset_prior = 0.50, scale_prior = 0.50, normal_smoothness = 0.04;
    double alpha_prior = 2.0, alpha_delta_limit = 0.10; // α 相对初值的信任域与先验，防覆盖率塌缩
    double texture_tv = 0.0015;
    size_t probes_per_view = 512, max_training_views = 16;
    double global_lr_decay = 0.985; // 全局 120 步逐步衰减
    bool optimize_normals = false;  // 仅全局基准开启 2-DoF 法向更新
};

// 六档对照配置：局部检查点固定为 1/5/20 步，全局基准 120 步。
struct GaussianBenchmarkConfig {
    GaussianMapConfig map_config{};
    GaussianOptimizeConfig optimize_config{};
    double voxel_size_m = 0.5; // 与观测表面编号编码一致的体素步长
    size_t global_steps = 120, heldout_lidar_stride = 4, revisit_lidar_stride = 4;
};

// 留出评估视角：由完整观测帧（灰度图、位姿、静态 LiDAR 点）与可选逐像素语义 GT 组成。
struct GaussianEvalView {
    ObservationFrameRecord frame;
    std::vector<uint16_t> gt_semantic; // width*height，0xFFFF 表示无 GT；合成基准使用
};

// 合成基准导出的单表面多视角语义观测，供 Python semantic_posterior 复算。
struct GaussianSemanticObservation {
    uint64_t surface_id = 0;
    uint16_t gt_class = 0;
    struct ViewObs {
        uint32_t capture = 0;
        std::vector<std::pair<uint16_t, double>> probabilities;
        double beta = 1.0;
    };
    std::vector<ViewObs> views;
    std::vector<double> cpp_posterior; // 按已知类别编号导出，供逐表面复算
};

// 基准输入：真实窗口由 build_real_benchmark_input 切分，合成场景由 make_synthetic_semantic_benchmark 生成。
struct GaussianBenchmarkInput {
    std::string name = "online_pose";
    bool synthetic = false;
    std::vector<ObservationFrameRecord> base_frames, revisit_frames;
    std::vector<GaussianEvalView> heldout_views;
    size_t semantic_classes = 0;
    std::vector<GaussianSemanticObservation> semantic_observations;
};

// 几何精度与完整度（mm / %）。
struct GeometryMetrics {
    size_t evaluated_points = 0, covered_points = 0;
    double coverage_pct = 0.0, surface_mae_mm = 0.0, surface_rmse_mm = 0.0;
    size_t depth_pixels = 0, depth_covered_pixels = 0;
    double depth_coverage_pct = 0.0, depth_mae_mm = 0.0, depth_rmse_mm = 0.0;
};

// 留出视角图像质量（曝光对齐后的 PSNR/SSIM 为主指标）。
struct ImageQualityMetrics {
    size_t views = 0, eval_pixels = 0;
    double coverage_pct = 0.0, psnr_db = 0.0, ssim = 0.0, psnr_raw_db = 0.0;
    std::string mask_policy; // 评估掩码策略：common_final_intersection 或 common_final_union_fallback
};

// 重访前 / 仅入图 / 重访后渲染质量增量。
struct RevisitMetrics {
    size_t views = 0, eval_pixels = 0;
    double before_psnr_db = 0.0, before_ssim = 0.0;
    double ingest_only_psnr_db = 0.0, ingest_only_ssim = 0.0;
    double after_psnr_db = 0.0, after_ssim = 0.0, delta_psnr_db = 0.0, delta_ssim = 0.0;
};

// 耗时统计（ms）：0 步方法 opt_ms_total=0；全局基准标记 offline_batch。
struct TimingMetrics {
    double init_ms = 0.0, revisit_ingest_ms = 0.0;
    double opt_ms_total = 0.0, opt_ms_per_step = 0.0, revisit_update_ms_per_frame = 0.0;
    size_t opt_steps = 0, revisit_frames = 0;
    bool offline_batch = false;
};

// 高斯表内存估算（不含底图原始点簇、视觉块池与渲染缓冲）。
struct MemoryMetrics {
    size_t gaussian_count = 0, bytes_per_gaussian = 0, gaussian_table_bytes = 0;
    double gaussian_table_mb = 0.0;
};

// 跨视角语义融合与投影一致性。
struct SemanticMetrics {
    bool available = false;
    std::string reason;
    size_t surfaces_with_evidence = 0, surfaces_evaluated = 0;
    double surface_top1_agreement_pct = 0.0, surface_cross_entropy = 0.0;
    size_t pixel_count = 0;
    double pixel_top1_agreement_pct = 0.0, pixel_cross_entropy = 0.0;
};

// 单档方法完整指标。
struct MethodMetrics {
    ReconMethod method = ReconMethod::SurfelDirect0;
    size_t opt_steps = 0;
    GeometryMetrics geometry;
    ImageQualityMetrics heldout;
    RevisitMetrics revisit;
    TimingMetrics timing;
    MemoryMetrics memory;
    SemanticMetrics semantic;
};

// 单个数据集/位姿分支的六档对照结果。
struct GaussianBenchmarkOutput {
    std::string name;
    bool synthetic = false;
    size_t frames_read = 0, base_frames = 0, revisit_frames = 0, heldout_views = 0;
    std::vector<uint64_t> heldout_frame_indices, revisit_frame_indices;
    uint64_t training_max_scan_seq = 0, heldout_min_scan_seq = 0;
    int64_t training_max_stamp_ns = 0, heldout_min_stamp_ns = 0;
    size_t gaussian_count = 0, keyframes = 0;
    UnifiedReversibleMap::LifecycleSummary lifecycle{};
    size_t semantic_classes = 0;
    std::vector<GaussianSemanticObservation> semantic_observations;
    std::vector<MethodMetrics> methods; // 按 all_recon_methods() 顺序
};

// 各向异性 2D 高斯表面地图：二阶矩几何初始化、前向可微 Alpha-Compositing 渲染与少迭代解析梯度优化。
class GaussianSurfaceMap {
  public:
    explicit GaussianSurfaceMap(GaussianMapConfig config = {});
    // 从统一表面台账与关键帧位姿构建高斯表：聚合每个有效表面的 Cluster10d 二阶矩并导出切向主轴与协方差。
    [[nodiscard]] size_t build_from_ledger(
        const UnifiedSurfaceLedger &ledger,
        const std::unordered_map<uint64_t, Eigen::Isometry3d> &keyframe_poses_W_I);
    // 标记受重访视角覆盖的高斯（局部优化仅更新这些表面）。
    size_t mark_revisit_coverage(const std::vector<ObservationFrameRecord> &revisit_frames);
    // 前向渲染：Alpha-Compositing、由近到远深度排序与透射率加权几何/语义分布；hard_surfel 走硬边界投影。
    [[nodiscard]] GaussianRenderResult render(const GaussianRenderConfig &render_config,
                                              const Eigen::Isometry3d &T_C_W, double fx, double fy,
                                              double cx, double cy, int width, int height) const;
    // 局部解析梯度下降：仅更新 revisit_coverage>0 的高斯（纹理、α、s1/s2 与 1-DoF 法向偏移）。
    using Checkpoint = std::function<void(size_t, const GaussianSurfaceMap &)>;
    size_t optimize_local(const std::vector<ObservationFrameRecord> &revisit_frames, size_t steps,
                          const GaussianOptimizeConfig &config, const Checkpoint &checkpoint = {});
    // 全局批优化：联合光度、稀疏 LiDAR 深度与法向一致性（可同时做 2-DoF 法向更新）。
    size_t optimize_global(const std::vector<ObservationFrameRecord> &training_frames, size_t steps,
                           const GaussianOptimizeConfig &config);
    // 按帧融合 SemanticEvidence 类别对数概率，累积跨视角语义对数似然并重算后验。
    void apply_frame_semantics(const std::vector<std::pair<uint64_t, SemanticEvidence>> &updates);
    [[nodiscard]] std::array<float, kMaxGaussianSemanticClasses> semantic_posterior(uint64_t surface_id) const;
    [[nodiscard]] const std::vector<GaussianSurface> &gaussians() const noexcept { return gaussians_; }
    [[nodiscard]] std::vector<GaussianSurface> &mutable_gaussians() noexcept { return gaussians_; }
    [[nodiscard]] size_t size() const noexcept { return gaussians_.size(); }
    [[nodiscard]] size_t memory_bytes() const noexcept;
    [[nodiscard]] const GaussianMapConfig &config() const noexcept { return config_; }

  private:
    GaussianMapConfig config_;
    std::vector<GaussianSurface> gaussians_;
    std::unordered_map<uint64_t, size_t> index_by_surface_id_;
};

// 从真实观测窗口切分建图前缀、局部重访帧与留出评估视角（留出帧不进入地图）。
[[nodiscard]] GaussianBenchmarkInput build_real_benchmark_input(
    const std::vector<ObservationFrameRecord> &window_frames, size_t base_frame_count,
    size_t heldout_view_count, size_t revisit_frame_count, double voxel_size_m,
    const std::string &name);
// 把单帧位姿与全部世界系证据重基到参考轨迹位姿（保持视觉块与表面编号随参考世界一致）。
[[nodiscard]] ObservationFrameRecord rebase_frame_pose(const ObservationFrameRecord &frame,
                                                       const Eigen::Isometry3d &T_W_I_ref,
                                                       double voxel_size_m);
// 构造确定性多视角带语义合成基准（墙面/地面、纹理、LiDAR 点、视觉块与噪声语义观测）。
[[nodiscard]] GaussianBenchmarkInput make_synthetic_semantic_benchmark(size_t semantic_classes = 3);
// 在给定基准输入上运行六档对照并返回指标。
[[nodiscard]] GaussianBenchmarkOutput run_gaussian_benchmark(const GaussianBenchmarkInput &input,
                                                             const GaussianBenchmarkConfig &config);

} // 命名空间 embodied_navigation::unified_map
