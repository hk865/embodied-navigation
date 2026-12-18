// 以白化雅可比的左奇异向量加权，独立核对正规方程与梯度。
#include "information_bound.hpp"

#include <Eigen/Cholesky>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>

using namespace livo_photo;

int main() {
    std::mt19937 gen(479);
    std::normal_distribution<double> normal(0., 1.);
    int bounded = 0, retained = 0;
    double worst = 0;
    for (int k = 0; k < 240; ++k) {
        auto sample = [&]() { return normal(gen); };
        Matrix L = Matrix::NullaryExpr(sample).triangularView<Eigen::Lower>();
        L.diagonal().array() = L.diagonal().array().abs()+1.;
        L.row(2) *= .009;
        L.row(6) *= .05;
        const Matrix prior = L * L.transpose();
        const int n = 20 + k%60;
        Eigen::MatrixXd J = Eigen::MatrixXd::NullaryExpr(n,7,sample);
        J *= std::pow(10., (k%9)-4);
        if (k%2) J.rightCols(3).setZero();
        if (k%10 == 0) J.col(1) = J.col(0);
        if (k%16 == 0) J.setZero();
        const double variance = 100.;
        const Eigen::VectorXd z = Eigen::VectorXd::NullaryExpr(n,sample);
        Matrix N = J.transpose() * J;
        Vector b = J.transpose() * z;
        const Matrix was = N;
        const Vector old = b;
        const double m = bound(prior,variance,N,b);
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(J*L/std::sqrt(variance),Eigen::ComputeThinU);
        const auto& u = svd.matrixU();
        const Vector w = svd.singularValues().array().square().max(1.).inverse();
        // J 与 z 都只需保留列空间投影。
        const Eigen::MatrixXd A = u.transpose()*J;
        const Matrix ref = A.transpose()*w.asDiagonal()*A;
        const Vector g = A.transpose()*w.asDiagonal()*(u.transpose()*z);
        const double limit = std::pow(svd.singularValues()[0],2);
        const double e = std::max({(N-ref).norm()/(1+ref.norm()),
                                   (b-g).norm()/(1+g.norm()),std::abs(m-limit)/(1+limit)});
        if (!std::isfinite(e) || e > 2e-6) {
            std::cerr << "case " << k << " relative error " << e << std::endl;
            return 1;
        }
        worst = std::max(worst,e);
        if (m <= 1) {
            ++retained;
            if (N != was || b != old) return 2;
        } else ++bounded;
    }
    std::cout << "capped " << bounded << " untouched " << retained << " max_error " << worst << "\n";
    return bounded && retained ? 0 : 3;
}
