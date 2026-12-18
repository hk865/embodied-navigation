#include "bearing.hpp"
#include <Eigen/Eigenvalues>
#include <cassert>
#include <cmath>
#include <iostream>

using namespace livo_weak;

int main() {
    // 给定反向弱轴步长和带杠杆的速度残差，任何轴向符号约定都应修正到同一个世界系。
    for (double sign : {-1., 1.}) {
        const Vec w = sign * Vec::UnitX();
        const Vec initial(-.116, .5, -.01), velocity(-.197, 0., 0.);
        Vec p = initial, v = velocity;
        Cov cov = Cov::Identity() * .001;
        const RelativeStep step{sign * .074, sign * initial.x(), .0005};
        auto direct = correct(Policy::direct, w, sign * .738, .1, .1, p, v, cov, step);
        assert(direct.applied && direct.conflict && p.x() > .05 && v.x() > .65);
        assert(std::abs(p.x() - (initial.x() + direct.gain * (.074 - initial.x()))) < 1e-12);
        assert(p.y() == initial.y() && p.z() == initial.z() && v.y() == 0.);
        assert(cov(3, 7) > 0. && cov(4, 4) == .001);
        assert(Eigen::SelfAdjointEigenSolver<Cov>(cov).eigenvalues().minCoeff() > 0.);
        const double k = direct.gain;
        const double link = (1. - k) * (1. - k) * .35 * .35 * .1 + k * k * .1 * .1 * .1;
        assert(std::abs(cov(3, 7) - link) < 1e-12);
        const auto current = cov;
        Vec q = initial, u = velocity;
        cov = Cov::Identity() * .001;
        auto same = correct(Policy::opposed, w, sign * .738, .1, .1, q, u, cov,
                            {sign * .074, sign * .06, .0005});
        assert(!same.applied && same.conflict && q == initial && u == velocity);
        auto too_small = correct(Policy::opposed, w, sign * .11, .1, .1, q, u, cov,
                                 {sign * .011, sign * initial.x(), .0005});
        assert(!too_small.applied && too_small.conflict);
        auto opposing = correct(Policy::opposed, w, sign * .738, .1, .1, q, u, cov, step);
        assert(opposing.applied && q == p && u == v && current == cov);
    }
    std::cout << "相邻位移、弱轴反号、同号回退、相关噪声与正定性通过\n";
}
