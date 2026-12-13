#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstdint>
#include <vector>

namespace embodied_navigation::unified_map {

// 双矩阵退化诊断分类：严格区分“选择覆盖不足”与“环境真实几何缺失”。
enum class ObservabilityStatus : uint8_t {
    WellConditioned = 0,         // Candidate 与 Selected 均满秩
    SelectionCoverageDeficit = 1,// Candidate 满秩，但 Selected 因预算或策略不足偏弱 -> 优先补 L 覆盖
    TrueGeometricDegeneracy = 2, // Candidate 与 Selected 均弱 -> 按 J_V D U_w 补强视觉约束
    JointObservabilityDeficit = 3// L/V 联合后仍弱 -> 保留弱向不确定度
};

// LiDAR 候选点到面残差观测描述。
struct LidarCandidate {
    uint64_t surface_id = 0;
    Eigen::Matrix<double, 1, 6> jacobian = Eigen::Matrix<double, 1, 6>::Zero();
    double residual_m = 0.0;
    double point_var_m2 = 0.0;
    double surface_proj_var_m2 = 0.0;
    double model_var_m2 = 0.0;
};

struct LidarSelectionConfig {
    double scale_l0_m = 2.0;          // 旋转/平移白化尺度 l_0
    double chi2_gate = 9.0;           // 创新门限 r^2 / S_i
    double info_threshold = 20.0;     // 归一化最小特征值门槛 epsilon_d
    double min_marginal_gain = 1e-4;  // 可终止停止门限：log-det 增量下限
    size_t max_selected = 400;        // 最大计算预算
};

// 双矩阵诊断与隔离选点输出（输入 P_minus 只读不被覆盖）。
struct LidarDiagnosisResult {
    ObservabilityStatus status = ObservabilityStatus::WellConditioned;
    size_t gated_in_count = 0;
    std::vector<size_t> selected_indices;
    Eigen::Matrix<double, 6, 6> H_candidate = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 6> H_selected = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> evals_candidate = Eigen::Matrix<double, 6, 1>::Zero();
    Eigen::Matrix<double, 6, 1> evals_selected = Eigen::Matrix<double, 6, 1>::Zero();
    Eigen::MatrixXd weak_basis_U_w; // 6 x k 归一化弱特征向量（k <= 6）
    double max_marginal_gain_left = 0.0;
    bool stopped_by_gain_floor = false;
};

// 执行创新门控 S_i、累计候选与已选信息矩阵、并在隔离工作协方差 P_S 上贪心选点。
[[nodiscard]] LidarDiagnosisResult
select_lidar_and_diagnose(const std::vector<LidarCandidate> &candidates,
                          const Eigen::Matrix<double, 6, 6> &P_minus,
                          const LidarSelectionConfig &cfg = {});

// 视觉候选 Patch（携带像面二维梯度与外参/深度，用于构造完整 6-DoF 雅可比）。
struct VisualPatchCandidate {
    uint64_t patch_id = 0;
    uint64_t surface_id = 0;
    Eigen::Vector3d point_world = Eigen::Vector3d::Zero();
    Eigen::Vector2d pixel_uv = Eigen::Vector2d::Zero();
    Eigen::Vector2d image_grad = Eigen::Vector2d::Zero(); // [dI/du, dI/dv]
    double fx = 500.0;
    double fy = 500.0;
    double intensity_sigma = 2.0; // 统计光度观测噪声，与预算调度权重分离
    bool quality_ok = true;
};

struct VisualSelectionConfig {
    double scale_l0_m = 2.0;
    double min_grad_norm = 2.0;       // 无纹理或弱梯度拒绝门限
    double min_weak_score = 1e-2;     // 投影到弱子空间最小得分门槛
    size_t base_budget = 8;           // LiDAR 良态时保留的基础少量视觉预算
    size_t degeneracy_extra_budget = 24;
    int grid_cell_px = 64;            // 像面网格去重单元
    size_t max_per_surface = 4;       // 同一物理面来源上限
};

struct ScoredVisualPatch {
    size_t candidate_index = 0;
    double weak_subspace_score = 0.0;
    Eigen::Matrix<double, 1, 6> J_v = Eigen::Matrix<double, 1, 6>::Zero();
};

// 按完整 6-DoF 视觉雅可比 J_V = grad_I * du/dxi 评分，仅在质量合格且能补弱向时分配预算。
[[nodiscard]] std::vector<ScoredVisualPatch>
score_and_select_visual_patches(const std::vector<VisualPatchCandidate> &candidates,
                                const Eigen::Isometry3d &T_W_B,
                                const Eigen::Isometry3d &T_C_B,
                                const LidarDiagnosisResult &lidar_diag,
                                const VisualSelectionConfig &cfg = {});

// 防匀速直线运动误触发的静止假设检验器（ZUPT）。
struct StationaryObservation {
    Eigen::Vector3d gyro_debiased_rads = Eigen::Vector3d::Zero();
    Eigen::Vector3d specific_force_debiased_mps2 = Eigen::Vector3d(0.0, 0.0, 9.81);
    Eigen::Vector3d cmd_vel_mps = Eigen::Vector3d::Zero();
    bool has_cmd_vel = false;
    bool lv_observable = true;       // 当前 L/V 沿潜在运动方向是否非退化可观
    double lv_rel_shift_m = 0.0;     // 可信静态参考测得的相对位移（m）
    double visual_parallax_px = 0.0; // 可信静态区域测得的像素视差（px）
};

struct StationaryConfig {
    double gravity_mps2 = 9.81;
    double max_gyro_norm_rads = 0.03;
    double max_gyro_std_rads = 0.02;
    double max_force_gravity_diff_mps2 = 0.35;
    double max_force_std_mps2 = 0.25;
    double max_cmd_vel_mps = 0.03;
    double max_lv_shift_m = 0.015;
    double max_visual_parallax_px = 0.5;
    int enter_hysteresis_frames = 3; // 连续达标多帧才进入 ZUPT
    int exit_hysteresis_frames = 1;  // 任一超限迅速退出
    size_t window_size = 5;
};

class StationaryHypothesisDetector {
  public:
    explicit StationaryHypothesisDetector(StationaryConfig cfg = {});

    struct Decision {
        bool is_stationary = false;
        bool velocity_uncertain = false; // L/V 退化无法排除匀速时置 true，禁止强锁零速
        std::string reason;
    };

    Decision update(const StationaryObservation &obs);

  private:
    StationaryConfig cfg_;
    std::vector<StationaryObservation> window_;
    bool active_ = false;
    int enter_streak_ = 0;
    int exit_streak_ = 0;
};

} // namespace embodied_navigation::unified_map
