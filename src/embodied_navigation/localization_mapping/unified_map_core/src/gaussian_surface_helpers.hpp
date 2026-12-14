#pragma once

#include "embodied_navigation/unified_map_core/gaussian_surface_map.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace embodied_navigation::unified_map::gaussian_detail {

inline constexpr double kPi = 3.14159265358979323846;

// 数值夹取工具。
inline double clampd(double value, double lo, double hi) noexcept {
    return std::max(lo, std::min(hi, value));
}

// 初始化和每次几何更新共用同一扁平约束，避免法向厚度随切向收缩越界。
inline void update_covariance(GaussianSurface &g, const GaussianMapConfig &mc) {
    const double cap = mc.epsilon_flatness_ratio * std::min(g.s1, g.s2);
    g.epsilon = std::min(cap, std::max(mc.epsilon_min_m, g.epsilon));
    g.rotation.col(0) = g.axis_u_W;
    g.rotation.col(1) = g.axis_v_W;
    g.rotation.col(2) = g.normal_W;
    const Eigen::Vector3d variances(g.s1 * g.s1, g.s2 * g.s2, g.epsilon * g.epsilon);
    g.covariance = g.rotation * variances.asDiagonal() * g.rotation.transpose();
    g.covariance = (0.5 * (g.covariance + g.covariance.transpose())).eval();
}

// 纹理采样与反向散射共用四个邻接纹素和双线性权重。
struct TextureSample {
    std::array<size_t, 4> indices;
    std::array<double, 4> weights;
    double value(const GaussianSurface &g) const {
        double result = 0.0;
        for (size_t i = 0; i < 4; ++i) result += weights[i] * g.texture[indices[i]];
        return result;
    }
};

inline TextureSample sample_texture(const GaussianSurface &g, double u, double v, double extent) {
    constexpr int S = kGaussianTextureSide;
    const double x = clampd((0.5 * u / (g.s1 * extent) + 0.5) * (S - 1), 0.0, S - 1.0);
    const double y = clampd((0.5 * v / (g.s2 * extent) + 0.5) * (S - 1), 0.0, S - 1.0);
    const int x0 = std::min(S - 2, static_cast<int>(x));
    const int y0 = std::min(S - 2, static_cast<int>(y));
    const double dx = x - x0, dy = y - y0;
    const size_t k = static_cast<size_t>(y0 * S + x0);
    return {{k, k + 1, k + S, k + S + 1},
            {(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy}};
}

struct RayHit {
    size_t gi;
    double t, u, v, g, denom;
    bool operator<(const RayHit &other) const {
        return t < other.t || (t == other.t && gi < other.gi);
    }
};

// 统一前向与优化射线求交。相机射线的 z 分量为 1，故参数 t 即相机深度。
template <class Config>
inline void intersect(std::vector<RayHit> &hits, const GaussianSurface &g, size_t gi,
                      const Eigen::Vector3d &origin, const Eigen::Vector3d &dir, double norm,
                      const Config &cfg, bool hard) {
    const double denom = g.normal_W.dot(dir);
    if (std::abs(denom) < cfg.min_cos_incidence * norm) return;
    const Eigen::Vector3d delta = g.plane_center() - origin;
    const double t = g.normal_W.dot(delta) / denom;
    if (!(t > 0.05) || t > cfg.max_depth_m) return;
    const Eigen::Vector3d rel = t * dir - delta;
    const double u = rel.dot(g.axis_u_W), v = rel.dot(g.axis_v_W);
    const double q = (u * u) / (g.s1 * g.s1) + (v * v) / (g.s2 * g.s2);
    if (hard && q > cfg.surfel_extent_sigma * cfg.surfel_extent_sigma) return;
    const double kernel = hard ? 1.0 : std::exp(-0.5 * q);
    if (!hard && kernel < cfg.kernel_cutoff) return;
    hits.push_back({gi, t, u, v, kernel, denom});
}

// 两条路径使用同一由近到远的合成递推，训练端额外缓存各层前缀透射率供反传。
struct Composite {
    double transmittance = 1.0, coverage = 0.0, color = 0.0, depth = 0.0;

    double add(double opacity, double intensity, double z) {
        const double weight = transmittance * opacity;
        transmittance *= 1.0 - opacity;
        coverage += weight;
        color += weight * intensity;
        depth += weight * z;
        return weight;
    }
};

// 训练深度和评分深度共用静态点投影。最近点替换时同步替换表面编号，避免借用后层法向。
inline void project_lidar_depth(const ObservationFrameRecord &frame, std::vector<float> &depth,
                                std::vector<uint64_t> *surface_ids = nullptr) {
    const int width = frame.heldout_gray_image.width, height = frame.heldout_gray_image.height;
    for (const auto &p : frame.lidar_points) {
        if (!p.is_static || !p.point_I.allFinite()) continue;
        const Eigen::Vector3d pw = frame.T_W_I * p.point_I;
        const Eigen::Vector3d pc = frame.T_C_W * pw;
        if (!(pc.z() > 0.2) || !pc.allFinite()) continue;
        const double u = frame.fx * pc.x() / pc.z() + frame.cx;
        const double v = frame.fy * pc.y() / pc.z() + frame.cy;
        if (!(u > -0.5 && u < width - 0.5 && v > -0.5 && v < height - 0.5)) continue;
        const size_t idx = static_cast<size_t>(std::llround(v)) * width + std::llround(u);
        if (depth[idx] != 0.0f && pc.z() >= depth[idx]) continue;
        depth[idx] = static_cast<float>(pc.z());
        if (surface_ids) (*surface_ids)[idx] = p.surface_id;
    }
}

inline double support_radius(double cutoff) {
    return std::sqrt(-2.0 * std::log(cutoff));
}

inline constexpr double kGeometryStepLimit = 0.0002;

struct ProjectedGaussian {
    size_t gi = 0;
    double uc = 0.0;
    double vc = 0.0;
    double r2 = 0.0;
};

// 透视投影剔除：仅保留落在视锥扩展包围圆内的候选高斯，用于逐像素射线求交与优化探针加速。
inline std::vector<ProjectedGaussian> project_gaussians(
    const std::vector<GaussianSurface> &gs, const Eigen::Isometry3d &T_C_W, double fx, double fy,
    double cx, double cy, int width, int height, double support_sigma, double max_depth, size_t steps = 0) {
    std::vector<ProjectedGaussian> out;
    out.reserve(gs.size());
    const Eigen::Matrix3d R_cw = T_C_W.linear();
    const Eigen::Vector3d t_cw = T_C_W.translation();
    // 归一化像点 x,y 满足 Z·(x-X/Z)=δX-x·δZ，垂向同理。用四角射线范数给出透视上界。
    const double xmax = std::max(std::abs(cx), std::abs(width - 1 - cx)) / fx;
    const double ymax = std::max(std::abs(cy), std::abs(height - 1 - cy)) / fy;
    const double projection_bound = std::max(fx, fy) * std::sqrt(1 + xmax*xmax + ymax*ymax);
    // 缓存的训练候选还须覆盖每步半轴增长、偏移和法向微旋转带来的中心位移。
    const double margin = steps * kGeometryStepLimit * (support_sigma + 1.1);
    for (size_t i = 0; i < gs.size(); ++i) {
        const Eigen::Vector3d pc = R_cw * gs[i].plane_center() + t_cw;
        const double r_world = support_sigma * std::max(gs[i].s1, gs[i].s2) + margin;
        if (pc.z() + r_world <= 0.05 || pc.z() - r_world > max_depth) continue;
        if (pc.z() <= 0.0) {
            out.push_back({i, 0.0, 0.0, double(width) * width + double(height) * height});
            continue;
        }
        const double r_px = projection_bound * r_world / pc.z() + 1e-9;
        const double uc = fx * pc.x() / pc.z() + cx;
        const double vc = fy * pc.y() / pc.z() + cy;
        if (uc + r_px < 0.0 || uc - r_px > width - 1.0 || vc + r_px < 0.0 || vc - r_px > height - 1.0) {
            continue;
        }
        out.push_back(ProjectedGaussian{i, uc, vc, r_px * r_px});
    }
    return out;
}

} // 命名空间 embodied_navigation::unified_map::gaussian_detail
