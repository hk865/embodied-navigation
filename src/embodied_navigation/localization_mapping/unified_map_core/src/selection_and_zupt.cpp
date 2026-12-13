#include "embodied_navigation/unified_map_core/selection_and_zupt.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <queue>
#include <unordered_map>
#include <utility>

namespace embodied_navigation::unified_map {

namespace {

Eigen::Matrix<double, 6, 6> scale_matrix(double l0) noexcept {
    Eigen::Matrix<double, 6, 6> D = Eigen::Matrix<double, 6, 6>::Identity();
    const double inv_l0 = 1.0 / std::max(1e-3, l0);
    D(0, 0) = inv_l0;
    D(1, 1) = inv_l0;
    D(2, 2) = inv_l0;
    return D;
}

Eigen::Matrix3d skew(const Eigen::Vector3d &v) noexcept {
    Eigen::Matrix3d S;
    S << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
    return S;
}

} // namespace

LidarDiagnosisResult select_lidar_and_diagnose(const std::vector<LidarCandidate> &candidates,
                                               const Eigen::Matrix<double, 6, 6> &P_minus,
                                               const LidarSelectionConfig &cfg) {
    LidarDiagnosisResult out;
    const Eigen::Matrix<double, 6, 6> D = scale_matrix(cfg.scale_l0_m);

    struct ValidCand {
        size_t idx = 0;
        double R_i = 1.0;
        Eigen::Matrix<double, 1, 6> J;
    };
    std::vector<ValidCand> gated;
    gated.reserve(candidates.size());

    // 1. 严格区分测量总方差 R_i 与门控创新协方差 S_i，累计候选全局潜力矩阵 H_candidate。
    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto &c = candidates[i];
        const double R_i = std::max(1e-8, c.point_var_m2 + c.surface_proj_var_m2 + c.model_var_m2);
        const double S_i = (c.jacobian * P_minus * c.jacobian.transpose())(0, 0) + R_i;
        if (!(S_i > 0.0) || (c.residual_m * c.residual_m) / S_i > cfg.chi2_gate) {
            continue;
        }
        out.H_candidate.noalias() += (c.jacobian.transpose() * c.jacobian) / R_i;
        gated.push_back(ValidCand{i, R_i, c.jacobian});
    }

    // 2. 使用隔离工作协方差 P_S 进行 Minoux 惰性贪心 (Lazy Greedy) 秩一 log-det 选点，绝不污染 P_minus。
    out.gated_in_count = gated.size();
    Eigen::Matrix<double, 6, 6> P_work = P_minus;
    std::vector<unsigned char> used(gated.size(), 0);
    const size_t budget = std::min(cfg.max_selected, gated.size());

    std::priority_queue<std::pair<double, size_t>> pq;
    for (size_t pos = 0; pos < gated.size(); ++pos) {
        const double quad = (gated[pos].J * P_work * gated[pos].J.transpose())(0, 0);
        const double gain = 0.5 * std::log1p(std::max(0.0, quad / gated[pos].R_i));
        pq.emplace(gain, pos);
    }

    for (size_t step = 0; step < budget; ++step) {
        size_t best_pos = gated.size();
        double best_gain = -1.0;
        while (!pq.empty()) {
            const auto [ub, pos] = pq.top();
            pq.pop();
            if (used[pos]) {
                continue;
            }
            const double quad = (gated[pos].J * P_work * gated[pos].J.transpose())(0, 0);
            const double true_gain = 0.5 * std::log1p(std::max(0.0, quad / gated[pos].R_i));
            if (pq.empty() || true_gain >= pq.top().first - 1e-12) {
                best_pos = pos;
                best_gain = true_gain;
                break;
            }
            pq.emplace(true_gain, pos);
        }
        out.max_marginal_gain_left = std::max(0.0, best_gain);
        if (best_pos >= gated.size() || best_gain < cfg.min_marginal_gain) {
            out.stopped_by_gain_floor = true;
            break;
        }
        used[best_pos] = 1;
        const auto &pick = gated[best_pos];
        out.selected_indices.push_back(pick.idx);
        out.H_selected.noalias() += (pick.J.transpose() * pick.J) / pick.R_i;

        // Woodbury 秩一更新仅作用于工作矩阵 P_work
        const Eigen::Matrix<double, 6, 1> PJt = P_work * pick.J.transpose();
        const double denom = pick.R_i + (pick.J * PJt)(0, 0);
        if (denom > 1e-12) {
            P_work.noalias() -= (PJt * PJt.transpose()) / denom;
            P_work = 0.5 * (P_work + P_work.transpose());
        }
    }

    // 3. 在统一物理尺度 D 下同时分解 H_candidate 与 H_selected，分离选择覆盖不足与真退化。
    const Eigen::Matrix<double, 6, 6> Hc_norm = 0.5 * (D.transpose() * out.H_candidate * D +
                                                       (D.transpose() * out.H_candidate * D).transpose());
    const Eigen::Matrix<double, 6, 6> Hs_norm = 0.5 * (D.transpose() * out.H_selected * D +
                                                       (D.transpose() * out.H_selected * D).transpose());

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es_c(Hc_norm);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es_s(Hs_norm);
    out.evals_candidate = es_c.eigenvalues().cwiseMax(0.0);
    out.evals_selected = es_s.eigenvalues().cwiseMax(0.0);

    std::vector<int> weak_cols;
    for (int col = 0; col < 6; ++col) {
        if (out.evals_selected(col) < cfg.info_threshold) {
            weak_cols.push_back(col);
        }
    }
    if (weak_cols.empty()) {
        out.weak_basis_U_w.resize(6, 0);
        out.status = ObservabilityStatus::WellConditioned;
        return out;
    }

    out.weak_basis_U_w.resize(6, static_cast<Eigen::Index>(weak_cols.size()));
    for (size_t k = 0; k < weak_cols.size(); ++k) {
        out.weak_basis_U_w.col(static_cast<Eigen::Index>(k)) = es_s.eigenvectors().col(weak_cols[k]);
    }

    const bool cand_strong = (out.evals_candidate(0) >= cfg.info_threshold);
    out.status = cand_strong ? ObservabilityStatus::SelectionCoverageDeficit
                             : ObservabilityStatus::TrueGeometricDegeneracy;
    return out;
}

std::vector<ScoredVisualPatch>
score_and_select_visual_patches(const std::vector<VisualPatchCandidate> &candidates,
                                const Eigen::Isometry3d &T_W_B,
                                const Eigen::Isometry3d &T_C_B,
                                const LidarDiagnosisResult &lidar_diag,
                                const VisualSelectionConfig &cfg) {
    const Eigen::Matrix3d R_WB = T_W_B.linear();
    const Eigen::Vector3d p_WB = T_W_B.translation();
    const Eigen::Matrix3d R_CB = T_C_B.linear();
    const Eigen::Matrix<double, 6, 6> D = scale_matrix(cfg.scale_l0_m);

    const bool is_degenerate =
        (lidar_diag.status == ObservabilityStatus::TrueGeometricDegeneracy ||
         lidar_diag.status == ObservabilityStatus::JointObservabilityDeficit);
    const size_t total_budget =
        cfg.base_budget + (is_degenerate ? cfg.degeneracy_extra_budget : 0);
    if (total_budget == 0) {
        return {};
    }

    std::vector<ScoredVisualPatch> scored;
    scored.reserve(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto &cand = candidates[i];
        if (!cand.quality_ok || cand.image_grad.norm() < cfg.min_grad_norm) {
            continue;
        }
        const Eigen::Vector3d p_B = R_WB.transpose() * (cand.point_world - p_WB);
        const Eigen::Vector3d p_C = T_C_B * p_B;
        if (!(p_C.z() > 0.1)) {
            continue;
        }

        // 完整 6-DoF 视觉雅可比 J_V = grad_I^T * du/dP_C * R_CB * [skew(p_B), -R_WB^T]
        const double inv_z = 1.0 / p_C.z();
        const double inv_z2 = inv_z * inv_z;
        Eigen::Matrix<double, 2, 3> J_proj;
        J_proj << cand.fx * inv_z, 0.0, -cand.fx * p_C.x() * inv_z2, 0.0, cand.fy * inv_z,
            -cand.fy * p_C.y() * inv_z2;

        Eigen::Matrix<double, 3, 6> dPB_dxi;
        dPB_dxi.leftCols<3>() = skew(p_B);
        dPB_dxi.rightCols<3>() = -R_WB.transpose();

        const Eigen::Matrix<double, 1, 6> J_v =
            cand.image_grad.transpose() * J_proj * R_CB * dPB_dxi;

        const double sigma = std::max(0.5, cand.intensity_sigma);
        double score = 0.0;
        if (lidar_diag.weak_basis_U_w.cols() > 0) {
            // 定向弱子空间投影得分 || R_V^{-1/2} J_V D U_w ||_F^2
            const Eigen::RowVectorXd proj = (J_v * D * lidar_diag.weak_basis_U_w) / sigma;
            score = proj.squaredNorm();
        } else {
            // 良态时维持基础预算：按全六维归一化总信息排序
            const Eigen::Matrix<double, 1, 6> proj = (J_v * D) / sigma;
            score = proj.squaredNorm();
        }
        if (score >= cfg.min_weak_score) {
            scored.push_back(ScoredVisualPatch{i, score, J_v});
        }
    }

    std::sort(scored.begin(), scored.end(), [](const ScoredVisualPatch &a, const ScoredVisualPatch &b) {
        return a.weak_subspace_score > b.weak_subspace_score;
    });

    // 控制像面网格空间重复与同一物理面来源重复，避免所有预算堆在单块广告牌上。
    std::vector<ScoredVisualPatch> picked;
    std::unordered_map<int64_t, size_t> cell_counts;
    std::unordered_map<uint64_t, size_t> surf_counts;
    const int cell_px = std::max(8, cfg.grid_cell_px);

    for (const auto &item : scored) {
        if (picked.size() >= total_budget) {
            break;
        }
        const auto &cand = candidates[item.candidate_index];
        const int gx = static_cast<int>(std::floor(cand.pixel_uv.x() / cell_px));
        const int gy = static_cast<int>(std::floor(cand.pixel_uv.y() / cell_px));
        const int64_t cell_key = (static_cast<int64_t>(gx) << 32) ^ static_cast<uint32_t>(gy);
        if (cell_counts[cell_key] >= 1 || surf_counts[cand.surface_id] >= cfg.max_per_surface) {
            continue;
        }
        ++cell_counts[cell_key];
        ++surf_counts[cand.surface_id];
        picked.push_back(item);
    }
    return picked;
}

StationaryHypothesisDetector::StationaryHypothesisDetector(StationaryConfig cfg) : cfg_(cfg) {}

StationaryHypothesisDetector::Decision
StationaryHypothesisDetector::update(const StationaryObservation &obs) {
    Decision dec;
    window_.push_back(obs);
    if (window_.size() > std::max<size_t>(1, cfg_.window_size)) {
        window_.erase(window_.begin());
    }

    // 1. 若底盘明确存在运动指令或当前帧陀螺/比力方差异常，立即否决静止。
    if (obs.has_cmd_vel && obs.cmd_vel_mps.norm() > cfg_.max_cmd_vel_mps) {
        active_ = false;
        enter_streak_ = 0;
        dec.is_stationary = false;
        dec.reason = "nonzero_cmd_vel";
        return dec;
    }

    // 2. 检查可信静态区域 L/V 相对运动：L/V 退化时（如空白长廊匀速直行），绝不依据 IMU 零角速度+恒重比力误锁零速。
    if (!obs.lv_observable) {
        active_ = false;
        enter_streak_ = 0;
        dec.is_stationary = false;
        dec.velocity_uncertain = true;
        dec.reason = "lv_unobservable_reject_constant_velocity_trap";
        return dec;
    }
    if (obs.lv_rel_shift_m > cfg_.max_lv_shift_m ||
        obs.visual_parallax_px > cfg_.max_visual_parallax_px) {
        ++exit_streak_;
        enter_streak_ = 0;
        if (exit_streak_ >= cfg_.exit_hysteresis_frames) {
            active_ = false;
        }
        dec.is_stationary = active_;
        dec.reason = "lv_detected_motion";
        return dec;
    }

    // 3. 计算时间窗 IMU 稳定统计（去偏比力与 g 一致且角速度接近 0）。
    Eigen::Vector3d mean_gyro = Eigen::Vector3d::Zero();
    double mean_force_norm = 0.0;
    for (const auto &w : window_) {
        mean_gyro += w.gyro_debiased_rads;
        mean_force_norm += w.specific_force_debiased_mps2.norm();
    }
    const double n_win = static_cast<double>(window_.size());
    mean_gyro /= n_win;
    mean_force_norm /= n_win;

    double gyro_var = 0.0;
    double force_var = 0.0;
    for (const auto &w : window_) {
        gyro_var += (w.gyro_debiased_rads - mean_gyro).squaredNorm();
        const double df = w.specific_force_debiased_mps2.norm() - mean_force_norm;
        force_var += df * df;
    }
    gyro_var /= n_win;
    force_var /= n_win;

    const bool imu_ok =
        (mean_gyro.norm() <= cfg_.max_gyro_norm_rads) &&
        (std::sqrt(gyro_var) <= cfg_.max_gyro_std_rads) &&
        (std::abs(mean_force_norm - cfg_.gravity_mps2) <= cfg_.max_force_gravity_diff_mps2) &&
        (std::sqrt(force_var) <= cfg_.max_force_std_mps2);

    if (imu_ok) {
        exit_streak_ = 0;
        ++enter_streak_;
        if (enter_streak_ >= cfg_.enter_hysteresis_frames) {
            active_ = true;
        }
        dec.is_stationary = active_;
        dec.reason = active_ ? "stationary_confirmed" : "stationary_hysteresis_pending";
        return dec;
    }

    enter_streak_ = 0;
    ++exit_streak_;
    if (exit_streak_ >= cfg_.exit_hysteresis_frames) {
        active_ = false;
    }
    dec.is_stationary = active_;
    dec.reason = "imu_nonstationary";
    return dec;
}

} // namespace embodied_navigation::unified_map
