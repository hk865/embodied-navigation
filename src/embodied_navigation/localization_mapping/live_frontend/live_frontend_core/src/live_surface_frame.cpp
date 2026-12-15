#include "live_surface_frame.hpp"
#include <Eigen/Geometry>

namespace embodied_navigation::live_frontend {

void LiveSurfaceFrame::prepare(const Snapshot *snapshot, int64_t scan_ns) {
    boxes_ = nullptr;
    planes_.clear();
    scan_prior_count_ = 0;
    // 发布暂停、时间轴回退或未完成初始化时，不让旧坐标修正污染当前扫描。
    constexpr int64_t max_age_ns = 1'000'000'000;
    if (!snapshot || !snapshot->generation || snapshot->as_of_ns < 0 ||
        scan_ns < snapshot->as_of_ns || scan_ns - snapshot->as_of_ns > max_age_ns ||
        (snapshot->health_flags & live_map_shm::kHealthTransformInvalid))
        return;
    const Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>> transform(
        snapshot->T_world_odom.data());
    rotation_ = transform.topLeftCorner<3, 3>();
    translation_ = transform.topRightCorner<3, 1>();
    if (!transform.allFinite() || !transform.row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1), 1e-8) ||
        !(rotation_.transpose() * rotation_).isIdentity(1e-6) || rotation_.determinant() < 0)
        return;
    scan_ns_ = scan_ns;
    for (const auto &box : snapshot->dynamic_boxes) {
        // 动态框与降采样前的过滤共用 500 毫秒有效期，历史静态平面仍沿用原时限。
        if (scan_ns - snapshot->as_of_ns <= 500'000'000 &&
            (box.valid_until_ns == -1 || scan_ns <= box.valid_until_ns)) {
            boxes_ = snapshot;
            break;
        }
    }

    using namespace live_map_shm;
    if (!(snapshot->health_flags & kHealthCovarianceValid) ||
        (snapshot->health_flags & (kHealthDegradedVio | kHealthDegradedLidar)))
        return;
    planes_.reserve(snapshot->surfaces.size());
    for (const auto &surface : snapshot->surfaces) {
        const Eigen::Map<const Vec> normal(surface.normal_xyz), center(surface.center_xyz);
        const Eigen::Map<const Vec> low(surface.bounds_min), high(surface.bounds_max);
        const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> cov(surface.plane_cov);
        const double length = normal.norm();
        // 0.5 为无语义标注纯几何验证面的中性先验，仅过滤 < 0.5 的可动/动态先验面片。
        if (!(surface.static_prior >= 0.5 && surface.static_prior <= 1.0) ||
            !std::isfinite(length) || length < 1e-6 || !std::isfinite(surface.offset_W) ||
            !center.allFinite() || !low.allFinite() || !high.allFinite() ||
            (low.array() > high.array()).any() || (low.array() < high.array()).count() < 2 ||
            !cov.allFinite() || (cov.diagonal().array() < 0).any())
            continue;

        // n_Wᵀ (R p_O + t) + d_W = 0。切向基与后端 plane_tangent 同序，协方差按两角一距投影。
        const Vec unit = normal / length;
        Eigen::Index axis;
        unit.cwiseAbs().minCoeff(&axis);
        const Vec tangent_u = unit.cross(Vec::Unit(axis)).normalized();
        const auto inverse = rotation_.transpose();
        planes_.push_back({surface.physical_group_hash, inverse * unit, inverse * (center - translation_),
                           low, high, inverse * tangent_u, inverse * unit.cross(tangent_u),
                           surface.offset_W / length + unit.dot(translation_), surface.static_prior, cov});
    }
}

std::optional<LiveSurfaceFrame::Factor>
LiveSurfaceFrame::match(const Vec &point_odom) const {
    if (excluded(point_odom)) return std::nullopt;
    // 与后端面片一致性门相同的 6 cm 残差上限。投影到原始世界系边界，
    // 避免旋转 AABB 后再取轴对齐包围盒导致角部误命中，也允许零厚度面片。
    constexpr double max_residual_m = 0.06;
    double best = max_residual_m;
    const Plane *selected = nullptr;
    for (const auto &plane : planes_) {
        const double residual = plane.normal.dot(point_odom) + plane.offset;
        if (!(std::abs(residual) < std::abs(best))) continue;
        const Vec foot = rotation_ * (point_odom - residual * plane.normal) + translation_;
        if ((foot.array() < plane.low_world.array() - 1e-6).any() ||
            (foot.array() > plane.high_world.array() + 1e-6).any())
            continue;
        selected = &plane;
        best = residual;
    }
    if (!selected) return std::nullopt;
    const Vec delta = point_odom - selected->center;
    const Vec jacobian(delta.dot(selected->tangent_u), delta.dot(selected->tangent_v), -1);
    const double variance = jacobian.dot(selected->covariance * jacobian);
    if (!std::isfinite(variance) || variance < 0.0) return std::nullopt;
    // 即使上游未知协方差编码为零，也保留 6 cm 标准差下限，防止历史面压过当前测量。
    return Factor{selected->normal, selected->center, selected->offset, best,
                  (variance + max_residual_m * max_residual_m) / selected->confidence, selected->group};
}

}
