#pragma once
#include <Eigen/Core>

namespace livo_photo {
using Matrix = Eigen::Matrix<double,7,7>;
using Vector = Eigen::Matrix<double,7,1>;

// 返回相对于一次更新前先验的最大信息量，原地变换测量正规方程。
double bound(const Matrix& prior, double variance, Matrix& normal, Vector& gradient);
}  // namespace livo_photo
