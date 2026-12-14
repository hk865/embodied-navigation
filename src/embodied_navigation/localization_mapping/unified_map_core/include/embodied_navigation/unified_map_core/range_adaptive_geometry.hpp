#pragma once

// 距离自适应地图的内部几何辅助：点簇拟合、多轴分裂、马氏一致性与视觉辅助分面。

#include "embodied_navigation/unified_map_core/range_adaptive_map.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace embodied_navigation::unified_map::range_adaptive_detail {

// 单条正几何支持点：保留世界坐标、观测方向与测距，供入射角与不确定性建模使用。
struct SupportPoint {
    Eigen::Vector3d p_W = Eigen::Vector3d::Zero();
    Eigen::Vector3f dir = Eigen::Vector3f(0.0f, 0.0f, 1.0f);
    float range_m = 0.0f;
    uint64_t keyframe_id = 0;
    int64_t stamp_ns = 0;
    uint8_t previous_slot = 8; // 新点尚无历史归属
};

// 平面拟合结果与传感器不确定性摘要。
struct PlaneFit {
    bool valid = false;
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
    double l1 = 0.0;
    double l2 = 0.0;
    double thickness = 0.0;
    double spectral_gap = 0.0;
    double mean_range_m = 0.0;
    double mean_cos_inc = 0.0;
    double sigma_normal_m = 0.0;
};

// 单个槽位的持久状态。
struct SlotData {
    uint64_t surface_id = 0;
    uint8_t slot = 0;
    LifecycleState state = LifecycleState::Candidate;
    bool plane_valid = false;
    bool needs_split = false;
    bool ever_verified = false;
    PlaneFit fit;
    Cluster10d cluster;
    std::vector<VisualPatchObservation> patches;
    uint32_t hits = 0;
    uint32_t free_passes = 0;
    int64_t episode_start_ns = std::numeric_limits<int64_t>::min();
    int64_t last_free_pass_ns = -1;
};

// 单个体素格：原始支持点、待分配视觉块与槽位列表。
struct CellData {
    VoxelKey key{};
    std::vector<SupportPoint> points;
    std::vector<VisualPatchObservation> patches;
    std::vector<SlotData> slots;
};

// 测距基础噪声随距离增长；斜入射 1/max(cos,0.2) 放大投影到法向后由 cos 项抵消。
[[nodiscard]] inline double sigma_range_base(double range_m, const RangeAdaptiveConfig &config) {
    const double floor = config.range_sigma_floor_m;
    const double relative = config.range_sigma_relative * range_m;
    return std::sqrt(floor * floor + relative * relative);
}

// 由点簇直接拟合，不重算逐点不确定性。
[[nodiscard]] inline PlaneFit fit_cluster(const Cluster10d &cluster, uint32_t min_points) {
    PlaneFit out;
    const auto summary = cluster.eigen_geometry(min_points);
    if (!summary.valid) return out;
    out.valid = true;
    out.center = summary.centroid;
    out.normal = summary.normal;
    out.l1 = std::max(0.0, summary.eigenvalues_asc(0));
    out.l2 = std::max(0.0, summary.eigenvalues_asc(1));
    out.thickness = std::sqrt(out.l1);
    out.spectral_gap = summary.spectral_gap;
    return out;
}

// 所有参与分面、合并或远距支撑的平面都须具有可确定的法向。
[[nodiscard]] inline bool plane_resolved(const PlaneFit &fit, const RangeAdaptiveConfig &config) {
    return fit.valid && fit.spectral_gap >= config.min_spectral_gap;
}

// 点簇平面拟合：按最小点数恢复质心/法向/特征值，并计算均值测距、入射余弦与法向不确定度。
[[nodiscard]] inline PlaneFit fit_points(const std::vector<SupportPoint> &points,
                                  const std::vector<size_t> &indices, uint32_t min_points,
                                  const RangeAdaptiveConfig &config, bool with_uncertainty) {
    Cluster10d cluster;
    for (size_t index : indices) cluster.add_point(points[index].p_W);
    PlaneFit out = fit_cluster(cluster, min_points);
    if (!out.valid || !with_uncertainty) return out;
    double variance_sum = 0.0, cos_sum = 0.0, range_sum = 0.0;
    for (size_t index : indices) {
        const SupportPoint &point = points[index];
        const Eigen::Vector3d dir = point.dir.cast<double>();
        const double cos_inc = std::min(1.0, std::abs(out.normal.dot(dir)));
        const double sigma_r = sigma_range_base(point.range_m, config) /
                               std::max(cos_inc, config.incidence_min_cos);
        const double cos_sq = cos_inc * cos_inc;
        const double lateral = point.range_m * config.angular_sigma_rad;
        // 直接计算 nᵀΣn，避免逐点构造 3×3 矩阵。
        variance_sum += sigma_r * sigma_r * cos_sq + lateral * lateral * (1.0 - cos_sq);
        cos_sum += cos_inc;
        range_sum += point.range_m;
    }
    const double count = static_cast<double>(indices.size());
    out.sigma_normal_m = std::sqrt(variance_sum / count);
    out.mean_cos_inc = cos_sum / count;
    out.mean_range_m = range_sum / count;
    return out;
}

// 递归分裂的双平面候选：多轴投影间隙/中位切分 + 交替分配精化，仅接受显著降低厚度者。
struct SplitCandidate {
    bool valid = false;
    std::vector<size_t> a;
    std::vector<size_t> b;
    PlaneFit fa;
    PlaneFit fb;
};

[[nodiscard]] inline SplitCandidate best_split(const std::vector<SupportPoint> &points,
                                        const std::vector<size_t> &indices,
                                        const PlaneFit &root,
                                        const RangeAdaptiveConfig &config) {
    SplitCandidate best;
    const size_t min_side = std::max<size_t>(2, config.min_slot_points);
    if (indices.size() < 2 * min_side || !root.valid || !(root.thickness > 0.0)) return best;
    double best_loss = std::numeric_limits<double>::infinity();
    std::vector<std::pair<double, size_t>> projected;
    projected.reserve(indices.size());
    const Eigen::Vector3d axes[10] = {root.normal, Eigen::Vector3d::UnitX(),
                                      Eigen::Vector3d::UnitY(), Eigen::Vector3d::UnitZ(),
                                      Eigen::Vector3d(1, 1, 0).normalized(),
                                      Eigen::Vector3d(1, -1, 0).normalized(),
                                      Eigen::Vector3d(1, 0, 1).normalized(),
                                      Eigen::Vector3d(1, 0, -1).normalized(),
                                      Eigen::Vector3d(0, 1, 1).normalized(),
                                      Eigen::Vector3d(0, 1, -1).normalized()};
    for (const Eigen::Vector3d &axis : axes) {
        projected.clear();
        for (size_t index : indices) {
            projected.emplace_back(axis.dot(points[index].p_W - root.center), index);
        }
        std::sort(projected.begin(), projected.end());
        size_t gap_cut = min_side;
        double gap_width = projected[gap_cut].first - projected[gap_cut - 1].first;
        for (size_t i = min_side + 1; i + min_side <= projected.size(); ++i) {
            const double width = projected[i].first - projected[i - 1].first;
            if (width > gap_width) { gap_width = width; gap_cut = i; }
        }
        const std::array<size_t, 2> cuts{gap_cut, projected.size() / 2};
        for (size_t cut : cuts) {
            if (cut < min_side || cut + min_side > projected.size() ||
                projected[cut].first - projected[cut - 1].first < 1e-5) {
                continue;
            }
            const auto make_split = [&](std::vector<size_t> &a, std::vector<size_t> &b) {
                a.clear(); b.clear();
                for (size_t i = 0; i < projected.size(); ++i) {
                    (i < cut ? a : b).push_back(projected[i].second);
                }
            };
            std::vector<size_t> a, b;
            make_split(a, b);
            bool converged = false;
            for (int iteration = 0; iteration < 5; ++iteration) {
                const PlaneFit fa = fit_points(points, a, 2, config, false);
                const PlaneFit fb = fit_points(points, b, 2, config, false);
                if (!fa.valid || !fb.valid) break;
                std::vector<size_t> next_a, next_b;
                bool changed = false;
                for (size_t index : a) {
                    const double own = std::abs(fa.normal.dot(points[index].p_W - fa.center));
                    const double other = std::abs(fb.normal.dot(points[index].p_W - fb.center));
                    if (other + 1e-4 < own) { next_b.push_back(index); changed = true; }
                    else next_a.push_back(index);
                }
                for (size_t index : b) {
                    const double own = std::abs(fb.normal.dot(points[index].p_W - fb.center));
                    const double other = std::abs(fa.normal.dot(points[index].p_W - fa.center));
                    if (other + 1e-4 < own) { next_a.push_back(index); changed = true; }
                    else next_b.push_back(index);
                }
                if (!changed) { converged = true; break; }
                if (next_a.size() < min_side || next_b.size() < min_side) break;
                a.swap(next_a);
                b.swap(next_b);
            }
            if (!converged) make_split(a, b);
            const PlaneFit fa = fit_points(points, a, config.min_slot_points, config, true);
            const PlaneFit fb = fit_points(points, b, config.min_slot_points, config, true);
            if (!plane_resolved(fa, config) || !plane_resolved(fb, config)) continue;
            if (fa.thickness > config.max_plane_thickness_m ||
                fb.thickness > config.max_plane_thickness_m) {
                continue;
            }
            if (std::max(fa.thickness, fb.thickness) >
                config.split_max_improvement_ratio * root.thickness) {
                continue;
            }
            const double loss = static_cast<double>(a.size()) * fa.l1 +
                                static_cast<double>(b.size()) * fb.l1;
            if (loss < best_loss) {
                best_loss = loss;
                best.valid = true;
                best.a = std::move(a);
                best.b = std::move(b);
                best.fa = fa;
                best.fb = fb;
            }
        }
    }
    return best;
}

// 两子面一致性：法向夹角、平面偏移与含传感器/采样不确定度下限的马氏距离。
struct PairConsistency {
    double angle_rad = 0.0;
    double offset_m = 0.0;
    double mahalanobis = 0.0;
    bool mergeable = false;
};

[[nodiscard]] inline PairConsistency pair_consistency(const PlaneFit &a, const PlaneFit &b,
                                               size_t count_a, size_t count_b,
                                               const RangeAdaptiveConfig &config,
                                               bool use_sensor_noise) {
    PairConsistency out;
    const double sign = a.normal.dot(b.normal) >= 0.0 ? 1.0 : -1.0;
    const Eigen::Vector3d normal_b = sign * b.normal;
    const Eigen::Vector3d mean_normal = (a.normal + normal_b).normalized();
    out.angle_rad = std::acos(std::clamp(a.normal.dot(normal_b), -1.0, 1.0));
    const double delta_d = mean_normal.dot(b.center - a.center);
    out.offset_m = std::abs(delta_d);
    const double n_a = static_cast<double>(std::max<size_t>(1, count_a));
    const double n_b = static_cast<double>(std::max<size_t>(1, count_b));
    const double offset_floor = config.merge_offset_floor_m;
    // 样本厚度已含测量噪声，完整模式取观测方差作下限，避免将同一项重复相加。
    const auto variance = [use_sensor_noise](const PlaneFit &fit) {
        return use_sensor_noise ? std::max(fit.l1, fit.sigma_normal_m * fit.sigma_normal_m)
                                : fit.l1;
    };
    const double var_a = variance(a) / n_a, var_b = variance(b) / n_b;
    const double offset_var = var_a + var_b + offset_floor * offset_floor;
    const double m_d = delta_d * delta_d / std::max(1e-12, offset_var);
    const double normal_floor = config.merge_normal_floor_rad;
    const double normal_var = var_a / a.spectral_gap +
                              var_b / b.spectral_gap + normal_floor * normal_floor;
    const Eigen::Vector3d delta_n = normal_b - a.normal;
    const Eigen::Vector3d tangent = delta_n - delta_n.dot(mean_normal) * mean_normal;
    out.mahalanobis = m_d + tangent.squaredNorm() / std::max(1e-12, normal_var);
    out.mergeable = out.angle_rad <= config.merge_max_angle_rad &&
                    out.offset_m <= config.merge_max_offset_m &&
                    out.mahalanobis <= config.merge_chi2_threshold;
    return out;
}

// 视觉块辅助分面：块物理尺度 h=Z*k/f、法向一致性与局部纹理对比共同校验弱几何分裂。
[[nodiscard]] inline bool visual_split_support(const std::vector<VisualPatchObservation> &patches,
                                        const PlaneFit &a, const PlaneFit &b,
                                        const RangeAdaptiveConfig &config) {
    std::vector<std::vector<double>> norm_a, norm_b;
    int count_a = 0, count_b = 0;
    double agree_a = 0.0, agree_b = 0.0, h_sum = 0.0;
    size_t patch_area = 0;
    for (const auto &patch : patches) {
        if (!patch.T_C_W.matrix().allFinite() || !patch.point_W.allFinite() ||
            patch.patch_side == 0) {
            continue;
        }
        const Eigen::Vector3d point_C = patch.T_C_W * patch.point_W;
        const double focal = 0.5 * (patch.fx + patch.fy);
        if (!(point_C.z() > 0.05) || !(focal > 1.0)) continue;
        const double da = std::abs(a.normal.dot(patch.point_W - a.center));
        const double db = std::abs(b.normal.dot(patch.point_W - b.center));
        if (std::min(da, db) > config.max_point_to_plane_m) continue;
        // 不同采样网格不能按像素下标直接做纹理对比。
        if (patch_area != 0 && patch.ref_patch.size() != patch_area) return false;
        patch_area = patch.ref_patch.size();
        const bool is_a = da <= db;
        const PlaneFit &fit = is_a ? a : b;
        const double normal_norm = patch.normal_W.norm();
        if (normal_norm > 0.5) {
            const double cos_n = std::abs(fit.normal.dot(patch.normal_W / normal_norm));
            if (cos_n < config.visual_min_normal_cos) return false;
            (is_a ? agree_a : agree_b) += cos_n;
        }
        ++(is_a ? count_a : count_b);
        h_sum += point_C.z() * patch.patch_side / focal;
        if (patch.ref_patch.empty()) continue;
        double mean = 0.0;
        for (float value : patch.ref_patch) mean += value;
        mean /= static_cast<double>(patch.ref_patch.size());
        double variance = 0.0;
        for (float value : patch.ref_patch) variance += (value - mean) * (value - mean);
        variance /= static_cast<double>(patch.ref_patch.size());
        if (!(variance > 1e-6)) continue;
        const double inv = 1.0 / std::sqrt(variance);
        std::vector<double> normalized;
        normalized.reserve(patch.ref_patch.size());
        for (float value : patch.ref_patch) normalized.push_back((value - mean) * inv);
        (is_a ? norm_a : norm_b).push_back(std::move(normalized));
    }
    if (count_a == 0 || count_b == 0) return false;
    const double offset = std::min(std::abs(a.normal.dot(b.center - a.center)),
                                   std::abs(b.normal.dot(a.center - b.center)));
    if (offset < config.visual_scale_ratio * (h_sum / (count_a + count_b))) return false;
    if (agree_a > 0.0 && agree_a / count_a < config.visual_min_normal_cos) return false;
    if (agree_b > 0.0 && agree_b / count_b < config.visual_min_normal_cos) return false;
    if (norm_a.empty() || norm_b.empty()) return false;
    const auto mean_vector = [](const std::vector<std::vector<double>> &group) {
        std::vector<double> mean(group[0].size(), 0.0);
        for (const auto &vec : group) {
            for (size_t i = 0; i < vec.size(); ++i) mean[i] += vec[i];
        }
        for (double &value : mean) value /= static_cast<double>(group.size());
        return mean;
    };
    const std::vector<double> mean_a = mean_vector(norm_a);
    const std::vector<double> mean_b = mean_vector(norm_b);
    double cross = 0.0;
    for (size_t i = 0; i < mean_a.size(); ++i) {
        const double diff = mean_a[i] - mean_b[i];
        cross += diff * diff;
    }
    cross = std::sqrt(cross / static_cast<double>(mean_a.size()));
    double within = 0.0;
    int within_count = 0;
    const auto add_within = [&](const std::vector<std::vector<double>> &group,
                                const std::vector<double> &mean) {
        if (group.size() < 2) return;
        for (const auto &vec : group) {
            double sum = 0.0;
            for (size_t i = 0; i < vec.size(); ++i) sum += (vec[i] - mean[i]) * (vec[i] - mean[i]);
            within += sum / static_cast<double>(vec.size());
            ++within_count;
        }
    };
    add_within(norm_a, mean_a);
    add_within(norm_b, mean_b);
    const double within_rmse =
        within_count > 0 ? std::sqrt(within / static_cast<double>(within_count)) : 0.0;
    return cross >= std::max(config.visual_min_contrast, 1.2 * within_rmse);
}

} // 命名空间 embodied_navigation::unified_map::range_adaptive_detail
