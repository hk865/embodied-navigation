#include "embodied_navigation/unified_map_core/temporal_texture.hpp"

#include <algorithm>
#include <cmath>

namespace embodied_navigation::unified_map {
namespace {

constexpr int kRadius = 3;
constexpr int kCount = (2 * kRadius + 1) * (2 * kRadius + 1);
constexpr int kBorder = 6;
constexpr int kSide = 2 * kBorder + 1;
constexpr double kMinCos = 0.2;
constexpr double kMinContrast = 5.;
constexpr double kMinCorrelation = 0.80;

using Patch = Eigen::Matrix<double, kCount, 1>;
using Samples = std::array<Eigen::Vector3d, kCount>;

bool sample(const GrayImageView &image, double u, double v, double &intensity) {
    double du, dv;
    return std::isfinite(u) && std::isfinite(v) &&
           image.sample_bilinear(u, v, intensity, du, dv);
}

// 采用 0–255 灰度。低对比度块不归一化，避免把相机噪声放大成稳定纹理。
bool normalize_patch(Patch &values) {
    values.array() -= values.mean();
    const double contrast = values.norm();
    if (contrast < kMinContrast * std::sqrt(double(kCount))) return false;
    values /= contrast;
    return true;
}

std::optional<double> correlation(const VisualPatchEvidence &frame, const Eigen::Vector3d &point_W,
             const Eigen::Vector3d &normal_W, const Samples &points, const Patch &reference) {
    const Eigen::Vector3d center_C = frame.T_C_W * point_W;
    // 法向已朝向参考相机的观察射线，拒绝从平面另一侧及掠视方向得到的相似纹理。
    if (!(center_C.z() > 0.1) ||
        (frame.T_C_W.linear() * normal_W).dot(center_C) < kMinCos * center_C.norm()) {
        return std::nullopt;
    }
    Patch candidate;
    for (int k = 0; k < kCount; ++k) {
        const Eigen::Vector3d q = frame.T_C_W * points[k];
        if (!(q.z() > 0.1) ||
            !sample(frame.image, frame.fx * q.x() / q.z() + frame.cx,
                    frame.fy * q.y() / q.z() + frame.cy, candidate[k])) {
            return std::nullopt;
        }
    }
    if (!normalize_patch(candidate)) return std::nullopt;
    return std::clamp(reference.dot(candidate), -1., 1.);
}

// 只复制局部灰度和投影所需的元数据，避免按面复制原始图像。
VisualPatchEvidence crop(const VisualPatchEvidence &ref, const Eigen::Vector2d &uv,
                         int left, int top, const Patch &raw) {
    VisualPatchEvidence out;
    out.keyframe_id = ref.keyframe_id;
    out.stamp_ns = ref.stamp_ns;
    out.T_C_W = ref.T_C_W;
    out.pose_cov = ref.pose_cov;
    out.fx = ref.fx;
    out.fy = ref.fy;
    out.cx = ref.cx - left;
    out.cy = ref.cy - top;
    out.exposure_a = ref.exposure_a;
    out.exposure_b = ref.exposure_b;
    out.intensity_sigma = ref.intensity_sigma;
    out.image.width = out.image.height = kSide;
    out.image.intensities.reserve(kSide * kSide);
    for (int y = top; y < top + kSide; ++y) {
        const auto first = ref.image.intensities.begin() + size_t(y) * ref.image.width + left;
        out.image.intensities.insert(out.image.intensities.end(), first, first + kSide);
    }
    out.sample_uv.reserve(kCount);
    for (int y = -kRadius; y <= kRadius; ++y) {
        for (int x = -kRadius; x <= kRadius; ++x) {
            out.sample_uv.emplace_back(uv.x() - left + x, uv.y() - top + y);
        }
    }
    out.sample_intensities.assign(raw.data(), raw.data() + kCount);
    return out;
}

// 双侧验证和历史对比共用同一幅图上的反投影、裁边与标准化处理。
struct PlanePatch {
    Eigen::Vector2d uv;
    Eigen::Vector3d facing;
    Samples points;
    Patch raw, reference;
};

std::optional<PlanePatch> project_patch(
    const VisualPatchEvidence &ref, const Eigen::Vector3d &point_W,
    const Eigen::Vector3d &normal_W) {
    const Eigen::Vector3d point_C = ref.T_C_W * point_W;
    if (!(point_C.z() > 0.1) || !ref.image.valid()) return std::nullopt;
    const Eigen::Vector2d uv(ref.fx * point_C.x() / point_C.z() + ref.cx,
                             ref.fy * point_C.y() / point_C.z() + ref.cy);
    if (!uv.allFinite() || uv.x() < kBorder || uv.y() < kBorder ||
        uv.x() > ref.image.width - 1 - kBorder || uv.y() > ref.image.height - 1 - kBorder) {
        return std::nullopt;
    }

    Eigen::Vector3d n_C = ref.T_C_W.linear() * normal_W.normalized();
    if (n_C.dot(point_C) < 0.) n_C = -n_C;
    const double offset = n_C.dot(point_C);
    if (!(offset >= kMinCos * point_C.norm())) return std::nullopt;
    const Eigen::Isometry3d T_W_C = ref.T_C_W.inverse();
    Samples points;
    Patch raw;
    int k = 0;
    for (int y = -kRadius; y <= kRadius; ++y) {
        for (int x = -kRadius; x <= kRadius; ++x) {
            const double u = uv.x() + x, v = uv.y() + y;
            const Eigen::Vector3d ray((u - ref.cx) / ref.fx, (v - ref.cy) / ref.fy, 1.);
            const double cosine_scale = n_C.dot(ray);
            if (!(cosine_scale >= kMinCos * ray.norm()) || !sample(ref.image, u, v, raw[k])) {
                return std::nullopt;
            }
            points[k++] = T_W_C * (ray * (offset / cosine_scale));
        }
    }
    Patch reference = raw;
    if (!normalize_patch(reference)) return std::nullopt;

    const Eigen::Vector3d facing_W = T_W_C.linear() * n_C;
    return PlanePatch{uv, facing_W, points, raw, reference};
}

}

std::optional<double> past_texture_correlation(
    const VisualPatchEvidence &now, const VisualPatchEvidence &past,
    const Eigen::Vector3d &point_W, const Eigen::Vector3d &normal_W) {
    if (past.stamp_ns >= now.stamp_ns) return std::nullopt;
    const auto patch = project_patch(now, point_W, normal_W);
    if (!patch) return std::nullopt;
    return correlation(past, point_W, patch->facing, patch->points, patch->reference);
}

std::optional<VisualPatchEvidence> verify_texture(
    const std::array<const VisualPatchEvidence *, 7> &views, uint8_t hit_mask,
    const Eigen::Vector3d &point_W, const Eigen::Vector3d &normal_W) {
    constexpr int mid = 3;
    if (!views[mid] || !(hit_mask & 0b0000111) || !(hit_mask & 0b1110000)) return std::nullopt;
    const auto &ref = *views[mid];
    const auto patch = project_patch(ref, point_W, normal_W);
    if (!patch) return std::nullopt;
    const auto &[uv, facing_W, points, raw, reference] = *patch;
    for (int side : {-1, 1}) {
        bool supported = false;
        for (int gap = 1; gap <= mid; ++gap) {
            const int j = mid + side * gap;
            if (!(hit_mask & (1u << j)) || !views[j]) continue;
            const auto &other = *views[j];
            // 丢帧或异步取图可能重复使用图像，时间上必须独立且位于正确一侧。
            if (side < 0 ? other.stamp_ns >= ref.stamp_ns : other.stamp_ns <= ref.stamp_ns) {
                continue;
            }
            const auto score = correlation(other, point_W, facing_W, points, reference);
            if (score && *score >= kMinCorrelation) {
                supported = true;
                break;
            }
        }
        if (!supported) return std::nullopt;
    }
    return crop(ref, uv, int(std::lround(uv.x())) - kBorder, int(std::lround(uv.y())) - kBorder, raw);
}

}
