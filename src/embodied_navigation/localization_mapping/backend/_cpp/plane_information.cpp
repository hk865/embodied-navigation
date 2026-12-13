#include "plane_information.hpp"
#include <Eigen/Dense>

int plane_measurement_information(const double* pose_rows, const double* plane_rows,
    const double* weights, const double* residuals, int count, const double* plane_precision,
    double* independent, double* effective, double* gradient) {
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const Eigen::Map<const Matrix> J(pose_rows, count, 6), A(plane_rows, count, 3);
    const Eigen::Map<const Eigen::VectorXd> w(weights, count), r(residuals, count);
    const Eigen::Map<const Matrix> prior(plane_precision, 3, 3);
    const Eigen::MatrixXd JtW = J.transpose() * w.asDiagonal();
    const Eigen::MatrixXd AtW = A.transpose() * w.asDiagonal();
    const Eigen::MatrixXd C = AtW * A + prior;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(C);
    if (eig.info() != Eigen::Success) return 0;
    const auto& values = eig.eigenvalues();
    const double tol = 1e-13 * values.cwiseAbs().maxCoeff();
    if (values.minCoeff() < -tol) return 0;
    Eigen::Vector3d inverse;
    for (int k = 0; k < 3; ++k) inverse[k] = values[k] > tol ? 1.0 / values[k] : 0;
    const Eigen::MatrixXd elimination = eig.eigenvectors() * inverse.asDiagonal() *
        eig.eigenvectors().transpose() * (AtW * J);
    // 以消元后残差及面先验两项平方重建，避免大量重复点下两个大信息块相消。
    const Eigen::MatrixXd reduced = J - A * elimination;
    const Eigen::MatrixXd reduced_t_w = reduced.transpose() * w.asDiagonal();
    Eigen::Map<Matrix> fixed(independent, 6, 6), H(effective, 6, 6);
    Eigen::Map<Eigen::VectorXd> g(gradient, 6);
    fixed = JtW * J;
    H = reduced_t_w * reduced + elimination.transpose() * prior * elimination;
    H = (0.5 * (H + H.transpose())).eval();
    g = reduced_t_w * r;
    return 1;
}
