#include "bearing.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace livo_weak {
void LocalGeometry::add(const Vec& offset, const Vec& normal, double weight) {
    if (offset.squaredNorm() > 36.) return;
    Eigen::Matrix<double, 6, 1> row;
    row << offset.cross(normal) / 4., normal;
    h.noalias() += (weight * row) * row.transpose();
    ++count;
}

Axis LocalGeometry::axis() const {
    Axis out;
    if (count < 100) return out;
    Eigen::SelfAdjointEigenSolver<Info> eig(h);
    if (eig.info() != Eigen::Success || eig.eigenvalues()(5) <= 0.) return out;
    for (int k = 0; k < 6; ++k) {
        const double ratio = eig.eigenvalues()(k) / eig.eigenvalues()(5);
        const Vec shift = eig.eigenvectors().col(k).tail<3>();
        if (k == 0 || (ratio <= .02 && shift.squaredNorm() >= .7)) {
            out.ratio = ratio;
            out.translation = shift.squaredNorm();
        }
        if (ratio > .02) break;
        if (shift.squaredNorm() >= .7) {
            out.w = shift.normalized();
            out.active = true;
            break;
        }
    }
    return out;
}

Vec Camera::ray(const cv::Point2f& u) const {
    return Vec((u.x - cx) / fx, (u.y - cy) / fy, 1.);
}

Vec Camera::imu_step(const Rot& before, const Rot& now, const Vec& step) const {
    const Vec lever = -camera_from_imu.transpose() * camera_offset;
    return before * camera_from_imu.transpose() * step - (now - before) * lever;
}

namespace {
struct Constraint {
    Eigen::Matrix<double, 2, 3> h;
    Eigen::Vector2d y;
    const Match* sample;
};
}

void estimate(const Camera& camera, const Vec& direction, double dt,
              const std::vector<Match>& matches, Estimate& result) {
    std::vector<Constraint> rows;
    rows.reserve(matches.size());
    for (const Match& m : matches) {
        Constraint row;
        row.h << 1., 0., -m.b.x(), 0., 1., -m.b.y();
        row.h.row(0) *= camera.fx / m.p.z();
        row.h.row(1) *= camera.fy / m.p.z();
        row.y = row.h * m.p;
        row.sample = &m;
        rows.push_back(row);
        result.checked += m.validation;
    }
    result.tracked = int(rows.size());
    result.status = Status::few;
    if (result.tracked - result.checked < 12 || result.checked < 4) return;

    // 位移以零启动。验证网格既不提供初值，也不进入正规方程。
    Vec x = Vec::Zero();
    for (int i = 0; i < 7; ++i) {
        Rot h = Rot::Zero();
        Vec g = Vec::Zero();
        for (const auto& row : rows) {
            if (row.sample->validation) continue;
            const double e = (row.h * x - row.y).norm();
            const double weight = i == 0 || e <= 1.5 ? 1. : 1.5 / e;
            h.noalias() += (weight * row.h.transpose()) * row.h;
            g.noalias() += (weight * row.h.transpose()) * row.y;
        }
        Eigen::LDLT<Rot> decomp(h);
        result.status = Status::singular;
        if (!decomp.isPositive() || decomp.vectorD().minCoeff() <= 0.) return;
        x = decomp.solve(g);
    }

    // 用真实的消旋后重投影误差复验，远点的代数残差不直接作判据。
    std::uint32_t cells = 0;
    Rot info = Rot::Zero();
    double train = 0, check = 0;
    for (const auto& row : rows) {
        const Match& m = *row.sample;
        const double depth = m.p.z() - x.z();
        if (depth <= .25) continue;
        const double err = (row.h * x - row.y).norm() * m.p.z() / depth;
        if (err > 3.) continue;
        if (m.validation) {
            ++result.passed;
            check += err * err;
            continue;
        }
        train += err * err;
        ++result.inliers;
        info.noalias() += row.h.transpose() * row.h;
        cells |= std::uint32_t(1) << m.cell;
    }
    result.cells = __builtin_popcount(cells);
    result.status = Status::inliers;
    if (result.inliers < 12 || result.inliers * 2 < result.tracked - result.checked ||
        result.cells < 4) return;
    result.rms = std::sqrt(train / result.inliers);
    result.status = Status::validation;
    if (result.passed < 4 || result.passed * 2 < result.checked) return;
    result.validation_rms = std::sqrt(check / result.passed);
    result.status = Status::singular;
    Eigen::SelfAdjointEigenSolver<Rot> eig(info, Eigen::EigenvaluesOnly);
    if (eig.info() != Eigen::Success || eig.eigenvalues()(0) <= 0.) return;
    result.condition = std::sqrt(eig.eigenvalues()(2) / eig.eigenvalues()(0));
    if (result.condition > 15.) return;

    // 相近图块可能共用同一纹理及面元，以两倍形式方差和模型误差下限折算。
    const double pixel = std::max({1., result.rms, result.validation_rms});
    const double variance = direction.dot(info.ldlt().solve(direction)) * pixel * pixel;
    result.movement = x;
    result.sigma = std::sqrt(.09 * .09 + 2. * variance / (dt * dt));
    result.status = Status::uncertainty;
    if (!(result.sigma <= .25)) return;
    result.status = Status::parallax;
    if (x.norm() < dt * result.sigma) return;
    result.status = Status::ready;
}

Update correct(Policy policy, const Vec& w, double speed, double sigma, double dt,
               Vec& position, Vec& velocity, Cov& covariance) {
    // 保留速度、位置以外的均值。观测只替换本帧光度滤波，不重复使用光度后验。
    Update out;
    out.residual = speed - w.dot(velocity);
    out.conflict = std::abs(out.residual) > std::max(.30, 2.5 * sigma);
    Eigen::Matrix<double, 19, 1> b = Eigen::Matrix<double, 19, 1>::Zero();
    Eigen::Matrix<double, 1, 19> h = Eigen::Matrix<double, 1, 19>::Zero();
    b.segment<3>(3) = dt * w;
    b.segment<3>(7) = w;
    h.segment<3>(7) = w.transpose();
    out.prior = out.after = (h * covariance * h.transpose())(0);
    if (policy == Policy::observe || (policy == Policy::conflict && !out.conflict)) return out;
    const double noise = out.conflict ? .35 : .04;
    const Cov inflated = covariance + (noise * noise * b) * b.transpose();
    const double pv = out.prior + noise * noise;
    out.gain = pv / (pv + sigma * sigma);
    const auto gain = (out.gain * b).eval();
    const Cov left = Cov::Identity() - gain * h;
    Cov joseph = left * inflated * left.transpose() + (sigma * sigma * gain) * gain.transpose();
    covariance = .5 * (joseph + joseph.transpose());
    position += gain.segment<3>(3) * out.residual;
    velocity += gain.segment<3>(7) * out.residual;
    out.after = (h * covariance * h.transpose())(0);
    out.applied = true;
    return out;
}
} // 命名空间 livo_weak
