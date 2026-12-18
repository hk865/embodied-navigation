#include "information_bound.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <stdexcept>

namespace livo_photo {
double bound(const Matrix& prior, double variance, Matrix& normal, Vector& gradient) {
    // 先验协方差经连续滤波后可能不再对称，分解使用对称部分。
    const Eigen::LLT<Matrix> chol(.5 * (prior + prior.transpose()));
    if (chol.info() != Eigen::Success || !(variance > 0))
        throw std::runtime_error("invalid visual prior or variance");
    const Matrix lower = chol.matrixL();
    const Matrix info = (lower.transpose() * normal * lower) / variance;
    const Eigen::SelfAdjointEigenSolver<Matrix> modes(.5 * (info + info.transpose()));
    if (modes.info() != Eigen::Success)
        throw std::runtime_error("invalid normalized visual information");
    const double top = modes.eigenvalues().maxCoeff();
    if (top <= 1) return top;

    // 在先验白化坐标中限制过强的测量方向，正规方程两侧使用相同变换。
    const Vector weights = modes.eigenvalues().cwiseMax(1.).cwiseInverse();
    const Matrix small = modes.eigenvectors() * weights.asDiagonal() * modes.eigenvectors().transpose();
    const Matrix transform = chol.matrixU().solve(small * lower.transpose());
    const Matrix changed = transform * normal;
    normal = .5 * (changed + changed.transpose());
    gradient = transform * gradient;
    return top;
}
}  // namespace livo_photo
