#include "bearing.hpp"
#include <Eigen/Eigenvalues>
#include <opencv2/imgproc.hpp>
#include <cassert>
#include <cmath>
#include <iostream>

using namespace livo_weak;

namespace {
const Camera camera{600., 605., 320., 240., Rot::Identity(), Vec(.1, -.15, .2)};

void geometry() {
    LocalGeometry layout;
    assert(!layout.axis().active);
    for (int i = -8; i <= 8; ++i) {
        for (int j = -8; j <= 8; ++j) {
            layout.add(Vec(1., .2 * i, .3 * j), Vec::UnitX(), 1.);
            layout.add(Vec(.2 * i, 1., .3 * j), Vec::UnitY(), .25);
        }
    }
    layout.add(Vec(0., 0., 8.), Vec::UnitZ(), 1.);
    const auto axis = layout.axis();
    assert(axis.active && std::abs(axis.w.z()) > .9999);
    for (int i = -8; i <= 8; ++i)
        for (int j = -8; j <= 8; ++j)
            layout.add(Vec(.2 * i, .2 * j, 1.), Vec::UnitZ(), 1.);
    assert(!layout.axis().active);
}

void fit() {
    for (double sign : {-1., 1.}) {
        const Vec x(.01, -.006, sign * .09);
        std::vector<Match> tracks;
        for (int i = 0; i < 120; ++i) {
            const Vec p((i % 12 - 5.) * .18, (i / 12 - 5.) * .14, 3.);
            Vec q = p - x;
            if (i % 11 == 0) q.x() += .075;
            tracks.push_back({p, q / q.z(), i % 12, i % 5 == 0});
        }
        Estimate result;
        estimate(camera, Vec::UnitZ(), .1, tracks, result);
        assert(result.status == Status::ready && (result.movement - x).norm() < .004);
        assert(result.inliers < 96 && result.passed < 24);
        for (auto& track : tracks)
            if (track.validation) track.b.x() += .08;
        Estimate rejected;
        estimate(camera, Vec::UnitZ(), .1, tracks, rejected);
        assert(rejected.status == Status::validation);
    }
    std::vector<Match> rays(40, {Vec(0., 0., 3.), Vec::UnitZ(), 0, false});
    for (int i = 0; i < 10; ++i) rays[i].validation = true;
    Estimate singular;
    estimate(camera, Vec::UnitZ(), .1, rays, singular);
    assert(singular.status == Status::singular);
}

void lever_arm() {
    Camera rotated = camera;
    rotated.camera_from_imu = Eigen::AngleAxisd(.3, Vec::UnitX()).toRotationMatrix();
    const Rot a = Eigen::AngleAxisd(.1, Vec::UnitY()).toRotationMatrix();
    const Rot b = Eigen::AngleAxisd(.5, Vec::UnitZ()).toRotationMatrix() * a;
    const Vec lever = -rotated.camera_from_imu.transpose() * rotated.camera_offset;
    const Vec x = rotated.camera_from_imu * a.transpose() * (b - a) * lever;
    assert(rotated.imu_step(a, b, x).norm() < 1e-12);
}

void covariance() {
    for (double sign : {-1., 1.}) {
        Cov p = Cov::Identity() * .002;
        p(6, 8) = p(8, 6) = .0001;
        const Cov before = p;
        Vec v = Vec::UnitY(), x = Vec::Zero();
        auto check = correct(Policy::observe, sign * Vec::UnitY(), -sign, .1, .1, x, v, p);
        assert(check.conflict && !check.applied && p == before && v == Vec::UnitY());
        check = correct(Policy::conflict, sign * Vec::UnitY(), .95 * sign, .1, .1, x, v, p);
        assert(!check.applied && p == before);
        check = correct(Policy::conflict, sign * Vec::UnitY(), -sign, .1, .1, x, v, p);
        assert(check.applied && v.y() < -.8 && std::abs(x.y() - .1 * (v.y() - 1.)) < 1e-12);
        assert(x.x() == 0. && v.z() == 0. && (p - p.transpose()).norm() < 1e-12);
        assert(Eigen::SelfAdjointEigenSolver<Cov>(p).eigenvalues().minCoeff() > 0.);
    }
}

void texture() {
    cv::Mat a(480, 640, CV_8U), b;
    cv::RNG rng(91);
    rng.fill(a, cv::RNG::UNIFORM, 0, 255);
    cv::GaussianBlur(a, a, {5, 5}, 1.);
    std::vector<Surface> grid;
    for (int i = 8; i < 635; i += 12)
        for (int j = 8; j < 475; j += 12)
            grid.push_back({camera.ray(cv::Point2f(i, j)) * 3., Vec::UnitZ(), true});
    Axis z{Vec::UnitZ(), 0., 1., true};
    auto advance = [&](Tracker& t, const cv::Mat& frame) {
        return t.advance(frame, grid, camera, Rot::Identity(), Rot::Identity(), z, .1);
    };
    Tracker static_scene;
    assert(advance(static_scene, a).status == Status::no_pair);
    assert(advance(static_scene, a).status == Status::parallax);
    for (double step : {-.06, .06}) {
        Tracker t;
        advance(t, a);
        cv::warpAffine(a, b, cv::getRotationMatrix2D({320., 240.}, 0., 3. / (3. - step)), a.size());
        auto result = advance(t, b);
        assert(result.status == Status::ready && std::abs(result.movement.z() - step) < .006);
    }
    for (auto& s : grid) s.use = false;
    Tracker masked;
    advance(masked, a);
    assert(advance(masked, b).status == Status::few);
}
} // 匿名命名空间

int main() {
    cv::setNumThreads(1);
    geometry();
    fit();
    lever_arm();
    covariance();
    texture();
    std::cout << "弱轴、反号、离群、留出、杆臂、协方差与图像跟踪通过\n";
}
