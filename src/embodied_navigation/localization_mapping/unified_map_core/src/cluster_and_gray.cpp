#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>

namespace embodied_navigation::unified_map {

void Cluster10d::add_point(const Eigen::Vector3d &point, double weight) noexcept {
    if (!(weight > 0.0) || !std::isfinite(weight) || !point.allFinite()) {
        return;
    }
    weight_sum += weight;
    first_moment += weight * point;
    second_moment.noalias() += weight * (point * point.transpose());
    ++point_count;
}

void Cluster10d::merge(const Cluster10d &other) noexcept {
    if (other.weight_sum <= 0.0) {
        return;
    }
    weight_sum += other.weight_sum;
    first_moment += other.first_moment;
    second_moment += other.second_moment;
    point_count += other.point_count;
}

Cluster10d Cluster10d::transformed(const Eigen::Isometry3d &T_target_source) const noexcept {
    if (weight_sum <= 0.0) {
        return {};
    }
    Eigen::Matrix4d M = Eigen::Matrix4d::Zero();
    M.topLeftCorner<3, 3>() = second_moment;
    M.topRightCorner<3, 1>() = first_moment;
    M.bottomLeftCorner<1, 3>() = first_moment.transpose();
    M(3, 3) = weight_sum;

    const Eigen::Matrix4d T = T_target_source.matrix();
    Eigen::Matrix4d M_out = T * M * T.transpose();
    M_out = 0.5 * (M_out + M_out.transpose());

    Cluster10d res;
    res.weight_sum = M_out(3, 3);
    res.first_moment = M_out.topRightCorner<3, 1>();
    res.second_moment = M_out.topLeftCorner<3, 3>();
    res.point_count = point_count;
    return res;
}

Cluster10d::GeometrySummary Cluster10d::eigen_geometry(uint32_t min_points) const noexcept {
    GeometrySummary out;
    if (point_count < min_points || weight_sum <= 1e-12) {
        return out;
    }
    const Eigen::Vector3d mu = first_moment / weight_sum;
    Eigen::Matrix3d cov = (second_moment / weight_sum) - (mu * mu.transpose());
    cov = (0.5 * (cov + cov.transpose())).eval();
    if (!cov.allFinite()) {
        return out;
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov);
    if (solver.info() != Eigen::Success) {
        return out;
    }
    // 退化拒绝必须读取原始特征值：第二特征值过小说明点簇重合或严格共线，无法确定唯一平面法向。
    const Eigen::Vector3d raw_evals = solver.eigenvalues();
    if (!(raw_evals(1) > 1e-6)) {
        return out;
    }
    // 通过非退化门控后再将数值负特征值夹零，填充质心、法向、升序谱与谱间隙。
    const Eigen::Vector3d evals = raw_evals.cwiseMax(0.0);
    out.valid = true;
    out.centroid = mu;
    out.normal = solver.eigenvectors().col(0).normalized();
    out.major_axis = solver.eigenvectors().col(2).normalized();
    out.eigenvalues_asc = evals;
    out.spectral_gap = std::max(0.0, evals(1) - evals(0));
    return out;
}

bool GrayImageView::sample_bilinear(double u, double v, double &intensity, double &grad_u,
                                    double &grad_v, double border) const noexcept {
    if (!valid()) {
        return false;
    }
    if (u < border || v < border || u > static_cast<double>(width - 1) - border ||
        v > static_cast<double>(height - 1) - border) {
        return false;
    }
    const int x0 = static_cast<int>(std::floor(u));
    const int y0 = static_cast<int>(std::floor(v));
    if (x0 < 0 || y0 < 0 || x0 + 1 >= width || y0 + 1 >= height) {
        return false;
    }
    const double dx = u - static_cast<double>(x0);
    const double dy = v - static_cast<double>(y0);

    const double i00 = intensities[static_cast<size_t>(y0) * width + x0];
    const double i10 = intensities[static_cast<size_t>(y0) * width + x0 + 1];
    const double i01 = intensities[static_cast<size_t>(y0 + 1) * width + x0];
    const double i11 = intensities[static_cast<size_t>(y0 + 1) * width + x0 + 1];

    intensity = (1.0 - dx) * (1.0 - dy) * i00 + dx * (1.0 - dy) * i10 +
                (1.0 - dx) * dy * i01 + dx * dy * i11;
    grad_u = (1.0 - dy) * (i10 - i00) + dy * (i11 - i01);
    grad_v = (1.0 - dx) * (i01 - i00) + dx * (i11 - i10);
    return std::isfinite(intensity) && std::isfinite(grad_u) && std::isfinite(grad_v);
}

} // 命名空间 embodied_navigation::unified_map
