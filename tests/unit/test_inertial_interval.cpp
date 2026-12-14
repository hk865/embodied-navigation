// 将本文件和 unified_map_core/src/inertial_interval.cpp 一起以 C++17 编译，依赖 Eigen3。
#include "embodied_navigation/unified_map_core/inertial_interval.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace embodied_navigation::unified_map;

namespace {

using V3 = Eigen::Vector3d;
const V3 gravity(0., 0., -9.81);

void require(bool passed, const char *reason) {
    if (!passed) throw std::runtime_error(reason);
}

void straight_and_spin() {
    InertialState start;
    start.R = Eigen::AngleAxisd(0.6, V3(1., -0.3, 0.4).normalized()).toRotationMatrix();
    start.p << 4., 1., -1.;
    start.v << -1., 0.2, 0.;
    start.bg << 0.02, 0.01, -0.05;
    start.ba << 0.2, 0.1, 0.08;
    for (const V3 &a : std::vector<V3>{V3::Zero(), V3(0.6, 1.1, -0.8)}) {
        const V3 measured = start.R.transpose() * (a - gravity) + start.ba;
        // 两端只有一个积分步，也必须能对白噪声下的位置与速度联合白化。
        const int64_t epoch = 1732437331000000000LL;
        const InertialInterval factor({{epoch, start.bg, measured},
                                       {epoch + 100000000, start.bg, measured}}, start);
        auto end = factor.predict(start, gravity);
        require((end.R - start.R).norm() < 1e-12, "抵消角速度零偏后仍产生旋转");
        require((end.v - start.v - 0.1 * a).norm() < 1e-12, "重力或速度传播错误");
        require((end.p - start.p - 0.1 * start.v - 0.005 * a).norm() < 1e-12, "位置传播错误");
        const auto rows = factor.linearize(start, end, gravity);
        require(rows.J.allFinite() && rows.residual.norm() < 1e-10, "单步白化或预测残差错误");
        end.bg.x() += 0.001;
        const auto shifted = factor.linearize(start, end, gravity);
        require(std::abs(shifted.residual.squaredNorm() - 20.) < 1e-9, "偏置随机游走白化错误");
    }
    // 以固定角速度旋转，体轴恒定比力在世界系中随时间变化，存在闭式解。
    InertialState spin;
    std::vector<ImuReading> samples;
    for (int i = 0; i <= 50; ++i)
        samples.push_back({i * 2000000LL, V3(0., 0., 2.), V3(1., 0., 0.)});
    const auto end = InertialInterval(samples, spin).predict(spin, V3::Zero());
    const V3 velocity(0.5 * std::sin(.2), 0.5 * (1. - std::cos(.2)), 0.);
    const V3 position(.25 * (1. - std::cos(.2)), .25 * (.2 - std::sin(.2)), 0.);
    require((end.R - Eigen::AngleAxisd(.2, V3::UnitZ()).toRotationMatrix()).norm() < 1e-12,
            "自转传播错误");
    require((end.v - velocity).norm() < 1e-7 && (end.p - position).norm() < 1e-7,
            "转动期间的比力传播错误");
}

void perturb(InertialState &state, int col, double value) {
    if (col < 3) state.R *= Eigen::AngleAxisd(value, V3::Unit(col)).toRotationMatrix();
    else if (col < 6) state.p[col - 3] += value;
    else if (col < 9) state.v[col - 6] += value;
    else if (col < 12) state.bg[col - 9] += value;
    else state.ba[col - 12] += value;
}

void bias_and_jacobian() {
    std::vector<ImuReading> samples;
    for (int i = 0; i <= 20; ++i)
        samples.push_back({i * 5000000LL + (i % 2) * 1000000LL,
                           V3(1. + 0.1 * i, 0.05 * i, -0.2), V3(.1 * i, -2., 9. + .03 * i)});
    InertialState start;
    start.R = Eigen::AngleAxisd(.4, V3::UnitY()).toRotationMatrix();
    start.p << 0.1, 1., -0.2;
    start.v << -1., 4., 0.2;
    const InertialInterval factor(samples, start);
    start.bg << 0.001, -0.0012, 0.0003;
    start.ba << -0.004, 0.006, 0.001;
    auto end = factor.predict(start, gravity);
    const auto integrated = InertialInterval(samples, start).predict(start, gravity);
    const double rotation_error = (end.R - integrated.R).norm();
    const double velocity_error = (end.v - integrated.v).norm();
    const double position_error = (end.p - integrated.p).norm();
    require(rotation_error < 1e-8 && velocity_error < 1e-7 && position_error < 1e-8,
            "偏置一阶修正与全量重积误差过大");

    // 特意保留非零残差，以暴露只在零旋转残差成立的近似雅可比。
    for (int k = 0; k < 15; ++k) perturb(end, k, 0.04 * std::cos(k + 1.));
    const auto check = factor.linearize(start, end, gravity);
    constexpr double eps = 1e-6;
    double worst = 0.;
    for (int col = 0; col < 30; ++col) {
        auto residual = [&](double step) {
            auto a = start, b = end;
            perturb(col < 15 ? a : b, col % 15, step);
            return factor.linearize(a, b, gravity).residual;
        };
        const auto numerical = ((residual(eps) - residual(-eps)) / (2. * eps)).eval();
        const double error = (numerical - check.J.col(col)).norm() / std::max(1., numerical.norm());
        require(error < 1e-7, "右扰动白化雅可比与中心差分不符");
        worst = std::max(worst, error);
    }
    std::cout << "旋转矩阵差范数=" << rotation_error << " 速度差=" << velocity_error
              << " 位置差=" << position_error << " 最大相对列误差=" << worst << '\n';
}

} // namespace

int main() {
    straight_and_spin();
    bias_and_jacobian();
    std::cout << "惯性区间传播、一次偏置修正和双端白化雅可比通过\n";
}
