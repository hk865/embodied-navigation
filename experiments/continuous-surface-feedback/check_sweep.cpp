// 用显式的十二维解检验生产回放所用的束时消元，另核对无扰动和错误时间的处理。
#include "frozen_association.hpp"
#include <Eigen/Cholesky>
#include <iostream>
#include <stdexcept>

int main() {
    using namespace surface_prior;
    using namespace Eigen;
    constexpr int n = 113;
    MatrixXd jac = MatrixXd::Random(n, 6);
    VectorXd z = VectorXd::Random(n), w = VectorXd::LinSpaced(n, 200., 1200.);
    VectorXd t = VectorXd::LinSpaced(n, -1., 0.);
    MatrixXd weighted = jac.transpose()*w.asDiagonal();
    configure("", "local");
    const MatrixXd copy = weighted;
    marginalize(jac, weighted);
    if (!(copy.array() == weighted.array()).all()) return 1;
    configure("", "drift");
    interval(.1);
    begin_rows();
    for (int i=0; i<n; ++i) row_time((1.+t[i])*100.);
    marginalize(jac, weighted);
    MatrixXd full(n, 12);
    full << jac, t.asDiagonal()*jac;
    MatrixXd dense = full.transpose()*w.asDiagonal()*full;
    dense.block(0, 0, 6, 6).diagonal().array() += 500.;
    dense.block(6, 6, 3, 3).diagonal().array() += 1./(.003*.003);
    dense.block(9, 9, 3, 3).diagonal().array() += 1./(.008*.008);
    VectorXd ref = dense.ldlt().solve(full.transpose()*w.asDiagonal()*z);
    MatrixXd info = weighted*jac;
    info.diagonal().array() += 500.;
    VectorXd step = info.ldlt().solve(weighted*z);
    MatrixXd reference_cov = dense.ldlt().solve(MatrixXd::Identity(12, 12));
    MatrixXd cov = info.ldlt().solve(MatrixXd::Identity(6, 6));
    double error = (step-ref.head(6)).norm();
    double variance = (cov-reference_cov.topLeftCorner(6, 6)).norm();
    std::cout << "位姿差 " << error << " 协方差差 " << variance << std::endl;
    if (!(error < 1.e-12 && variance < 1.e-14)) return 2;
    // 非零的速度先验差会检出把去畸变速度当作当前迭代速度的错误。
    configure("", "velocity_local");
    MatrixXd design = MatrixXd::Zero(n, 19);
    design.leftCols(6) = jac;
    design.middleCols(7, 3) = .1*t.asDiagonal()*jac.rightCols(3);
    MatrixXd blocks = MatrixXd::Zero(19, 19);
    blocks.topLeftCorner(6, 6) = copy*jac;
    Vector3d rate_rhs = velocity_block(jac, copy, z, blocks);
    MatrixXd dense_info = design.transpose()*w.asDiagonal()*design;
    if ((blocks-dense_info).norm() > 1.e-9) return 4;
    MatrixXd seed = MatrixXd::Random(19, 19);
    MatrixXd precision = (seed.transpose()*seed+MatrixXd::Identity(19, 19))*300.;
    MatrixXd posterior = (precision+blocks).ldlt().solve(MatrixXd::Identity(19, 19));
    VectorXd prior = VectorXd::Random(19);
    MatrixXd gain(19, 19);
    VectorXd update = velocity_solution(posterior, blocks, copy*z, rate_rhs, prior, gain);
    VectorXd innovation = z+design.middleCols(7, 3)*prior.segment(7, 3);
    VectorXd expected = (precision+dense_info).ldlt().solve(
        precision*prior+design.transpose()*w.asDiagonal()*innovation);
    MatrixXd P = precision.ldlt().solve(MatrixXd::Identity(19, 19));
    double state_error = (expected-update).norm();
    double cov_error = ((MatrixXd::Identity(19, 19)-gain)*P-posterior).norm();
    std::cout << "联合状态差 " << state_error << " 联合协方差差 " << cov_error << std::endl;
    if (!(state_error < 1.e-11 && cov_error < 1.e-13)) return 5;
    try { row_time(115.); }
    catch (const std::runtime_error &) { return 0; }
    return 3;
}
