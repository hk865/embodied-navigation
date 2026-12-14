#pragma once

#include <Eigen/Geometry>

namespace embodied_navigation::unified_map {

// 叉乘矩阵满足 skew(v) p = v × p。
inline Eigen::Matrix3d skew(const Eigen::Vector3d &v) noexcept {
    Eigen::Matrix3d S;
    S << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
    return S;
}

// 构造确定性右手法向正交切基 [t_u, t_v]，供 2-DoF 法向扰动使用。
inline Eigen::Matrix<double, 3, 2> tangent_basis(const Eigen::Vector3d &unit_normal) noexcept {
    Eigen::Index min_axis = 0;
    unit_normal.cwiseAbs().minCoeff(&min_axis);
    const Eigen::Vector3d t_u = unit_normal.cross(Eigen::Vector3d::Unit(min_axis)).normalized();
    const Eigen::Vector3d t_v = unit_normal.cross(t_u).normalized();
    Eigen::Matrix<double, 3, 2> basis;
    basis.col(0) = t_u;
    basis.col(1) = t_v;
    return basis;
}

} // 命名空间 embodied_navigation::unified_map
