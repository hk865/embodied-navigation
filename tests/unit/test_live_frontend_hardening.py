"""按实际 C++17 控制模块与 Python 写入的共享内存验证前端计算。"""

from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from embodied_navigation.localization_mapping.verified_map.live_shm import LiveFrontendFeaturesShm
from embodied_navigation.project import project_root


_PROBE = r"""
#include "dynamic_exclusion.h"
#include "live_control.h"
#include "visual_iteration.h"
#include "utils/so3_math.h"
#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <cassert>
#include <memory>

using namespace live_control;
using namespace embodied_navigation::live_map_shm;
using Eigen::Matrix3d;
using Eigen::Vector3d;

struct Cloud {
    struct Point { double x, y, z; };
    using Ptr = std::shared_ptr<Cloud>;
    std::vector<Point> points;
    int width = 0, height = 0;
    bool is_dense = true;
};

void verify_boxes(const char *path) {
    LiveFrontendFeaturesReader reader;
    LiveFrontendFeaturesSnapshot snap;
    assert(reader.open(path) && reader.read_latest(snap));
    auto cloud = std::make_shared<Cloud>();
    // 首点在雷达系，第二点仅在不做坐标变换时误中世界系盒。
    cloud->points = {{1., 0., 0.}, {5., -2., .5}};
    const Vector3d offset(0., 1., .5);
    auto filtered = [&](int64_t t) {
        return registration_cloud<Cloud>(cloud, snap, t, Matrix3d::Identity(), offset);
    };
    assert(filtered(999999999)->points.size() == 2);
    auto kept = filtered(1000000000);
    assert(kept->width == 1 && kept->height == 1 && kept->points.front().x == 5.);
    assert(cloud->points.size() == 2);
    assert(filtered(1200000000)->points.size() == 1);
    assert(filtered(1200000001)->points.size() == 2);
    snap.dynamic_boxes[0].valid_until_ns = 0;
    assert(filtered(1000000000)->points.size() == 2);
    snap.dynamic_boxes[0].valid_until_ns = -1;
    snap.dynamic_boxes[0].vel_xyz[0] = 1.;
    assert(filtered(1000000000)->points.size() == 1);
    assert(filtered(1150000000)->points.size() == 2);
    snap.dynamic_boxes[0].vel_xyz[0] = 0.;
    assert(filtered(1500000001)->points.size() == 2);
    cloud->points.pop_back();
    assert(filtered(1050000000)->points.empty());
    snap.health_flags |= kHealthTransformInvalid;
    assert(filtered(1050000000) == cloud);
    snap.health_flags = 0;
    snap.T_world_odom.fill(0.);
    assert(!world_from_odom(snap, 1050000000));
    for (int i = 0; i < 4; ++i) snap.T_world_odom[5*i] = 1.;
    assert(world_from_odom(snap, 1050000000)->isIdentity());
    snap.T_world_odom[0] = -1.;
    assert(!world_from_odom(snap, 1050000000));
    snap.T_world_odom[0] = 1.;
    snap.T_world_odom[3] = NAN;
    assert(!world_from_odom(snap, 1050000000));
}

void verify_clock() {
    CommandHistory history;
    const Vector3d zero = Vector3d::Zero();
    assert(!history.at(1., 10.));
    history.push({1., 10., zero}, false);
    assert(!history.at(1., 9.99));
    assert(history.at(1., 10.));
    assert(!history.at(1., 10.251));
    assert(!history.at(1.251, 10.1));
    history.push({1.3, 10.2, zero}, true);
    history.push({1.4, 10.3, Vector3d(0., 0., .0001)}, true);
    history.push({1.4, 10.3, zero}, false);
    assert(!history.at(1.29, 10.31));
    assert(history.at(1.35, 10.31)->body.isZero(0.));
    assert(history.at(1.4, 10.31)->zero_since_s == -1.);
    assert(!history.at(1.3, 10.31));
    history.push({1.5, 10.4, zero}, true);
    history.push({1.6, 10.5, Vector3d(NAN, 0., 0.)}, true);
    assert(!history.at(1.6, 10.5));
    history.push({1.7, 10.6, zero}, true);
    history.push({1.8, 10.7, zero}, true);
    history.push({1.9, 10.8, zero}, true);
    DivergenceGuard guard;
    auto check = [&](double t) {
        return guard.update(t, zero, zero, history.at(t, 10.9), 1.2, .30);
    };
    assert(!check(1.91).allow_stationary);
    assert(check(2.).allow_stationary);
    history.push({2.01, 10.92, Vector3d(.0001, 0., 0.)}, true);
    assert(!guard.update(2.02, zero, zero, history.at(2.02, 10.93), 1.2, .30).allow_stationary);
}

void verify_guard() {
    DivergenceGuard guard;
    const Vector3d zero = Vector3d::Zero();
    auto update = [&](double t, double vx, double cmd, double x = 0.) {
        return guard.update(t, Vector3d(x, 0., 0.), Vector3d(vx, 0., 0.),
                            Command{t, t, Vector3d(cmd, 0., 0.), cmd == 0. ? 0. : -1.}, 1.2, .30);
    };
    assert(!update(1., 2., 0.).allow_stationary);
    assert(!update(1.1, 2., 0.).degraded);
    assert(!update(1.2, 2., 0.).degraded);
    assert(update(1.3, 2., 0.).changed);
    auto continued = update(1.4, 1.1, 0.);
    assert(continued.degraded && !continued.changed);
    assert(guard.update(1.5, zero, zero, std::nullopt, 1.2, .30).degraded);
    assert(update(1.6, .3, 0.).degraded);
    assert(update(1.8, .3, 0.).degraded);
    auto recovered = update(1.9, .3, 0.);
    assert(!recovered.degraded && recovered.changed);
    assert(!update(2., 3., .6).degraded);
    assert(!update(2.1, 3., .6).degraded);
    assert(update(2.3, 3., .6).degraded);
    guard = DivergenceGuard{};
    assert(*update(1., .8, .8).residual_mps < 1e-10);
    assert(*update(1.1, -.8, .8).residual_mps > 1.2);
    assert(!update(1.6, -.8, .8).degraded);
    assert(!update(1.4, -.8, .8).degraded);
    guard.update(1.5, zero, zero, std::nullopt, 1.2, .30);
    assert(!update(1.7, -.8, .8).degraded);
    assert(update(1.8, 0., .8, 11.).degraded);
    guard = DivergenceGuard{};
    assert(update(1., 0., 0., 201.).degraded);
    guard = DivergenceGuard{};
    assert(update(1., NAN, 0.).degraded);
}

void verify_pair() {
    const Vector3d zero = Vector3d::Zero(), runaway(11., 0., 0.), fast(2., 0., 0.);
    ControlMonitor monitor;
    auto lio = [&](double t, const Vector3d &position, const Vector3d &velocity, bool expect = true) {
        return monitor.on_lio(t, position, velocity, Command{t, t, zero, 0.}, 1.2, .3, expect);
    };
    // 纯激光直接发布，跳过图像、不同戳或重复回调不能获得本帧健康回执。
    assert(!lio(1., zero, zero, false).degraded);
    assert(!monitor.on_vio(1., zero, zero));
    assert(!lio(1.1, zero, zero).degraded);
    assert(!monitor.on_vio(1.2, zero, zero));
    assert(!lio(1.2, zero, zero).degraded);
    assert(!monitor.on_vio(1.1, zero, zero));
    assert(!monitor.on_vio(1.2, zero, zero)->degraded);
    assert(!monitor.on_vio(1.2, zero, zero));
    // 图像后验单独飞点必须撤销。激光已撤销时不得由同一戳视觉覆盖。
    assert(!lio(1.3, zero, zero).degraded);
    assert(monitor.on_vio(1.3, runaway, zero)->degraded);
    assert(lio(1.4, runaway, zero).degraded);
    assert(!monitor.on_vio(1.4, zero, zero));
    monitor = ControlMonitor{};
    for (int i = 0; i < 3; ++i) {
        double t = 1. + .1 * i;
        assert(!lio(t, zero, zero).degraded);
        assert(!monitor.on_vio(t, zero, fast)->degraded);
    }
    assert(!lio(1.3, zero, zero).degraded);
    assert(monitor.on_vio(1.3, zero, fast)->degraded);
    monitor = ControlMonitor{};
    for (int i = 0; i < 3; ++i) {
        double t = 1. + .1 * i;
        assert(!lio(t, zero, fast).degraded);
        assert(!monitor.on_vio(t, zero, zero)->degraded);
    }
    assert(lio(1.3, zero, fast).degraded);
    assert(!monitor.on_vio(1.3, zero, zero));
}

void verify_visual() {
    using namespace live_visual;
    assert(complete_rgb(512, 512, 1536, 512*1536));
    assert(!complete_rgb(512, 512, 1535, 512*1536));
    assert(!complete_rgb(512, 512, 1536, 512*1536-1));
    assert(!complete_rgb(0xffffffffU, 2, 0xffffffffU, 0xffffffffU));
    assert(!inside_image(NAN, 100., 512, 512));
    assert(!inside_image(100., 1e100, 512, 512));
    // 8x8 图块，步长 32，左侧邻差分最小横坐标 160，右侧严格小于 512。
    assert(patch_fits(160., 160., 32, 8, 512, 512, true));
    assert(!patch_fits(159., 160., 32, 8, 512, 512, true));
    assert(patch_fits(159., 160., 32, 8, 512, 512, false));
    assert(!patch_fits(352., 160., 32, 8, 512, 512, true));
    assert(patch_fits(351., 160., 32, 8, 512, 512, true));
    assert(!patch_fits(351., 352., 32, 8, 512, 512, true));
    assert(!patch_fits(300., NAN, 1, 8, 512, 512, false));
    Vector3d state = Vector3d::Zero();
    Matrix3d gain = Matrix3d::Identity();
    Iteration first(state, gain);
    assert(first.advance(Vector3d::UnitX(), Matrix3d::Identity() * 2));
    first.rollback();
    assert(!first.retained && state.isZero() && gain.isIdentity());
    Iteration accepted(state, gain);
    assert(accepted.advance(Vector3d::UnitX(), Matrix3d::Identity() * 2));
    assert(accepted.advance(Vector3d::UnitY(), Matrix3d::Identity() * 3));
    accepted.rollback();
    assert(accepted.retained && state.isApprox(Vector3d::UnitX()));
    assert(gain.isApprox(Matrix3d::Identity() * 2));
    assert(!accepted.advance(Vector3d(NAN, 0., 0.), Matrix3d::Identity()));
    assert(!accepted.advance(Vector3d::UnitY(), Matrix3d::Constant(NAN)));
    assert(state.isApprox(Vector3d::UnitX()) && gain.isApprox(Matrix3d::Identity() * 2));
}

StationaryWindow make_window(Vector3d acceleration, Vector3d gyro = Vector3d::Zero()) {
    StationaryWindow result;
    for (int i = 0; i < 5; ++i) result.add(1. + .01*i, acceleration, gyro);
    return result;
}

void verify_window() {
    const Vector3d zero = Vector3d::Zero(), up(0., 0., 9.81);
    StationaryWindow short_window;
    assert(!short_window.ready(1.));
    short_window.add(1., up, zero);
    short_window.add(1.01, up, zero);
    assert(!short_window.ready(1.01));
    assert(!make_window(zero).ready(1.04));
    assert(!make_window(Vector3d(0., 0., 12.)).ready(1.04));
    assert(!make_window(up, Vector3d(.081, 0., 0.)).ready(1.04));
    assert(!make_window(up, Vector3d(NAN, 0., 0.)).ready(1.04));
    assert(!make_window(Vector3d(NAN, 0., 0.)).ready(1.04));
    auto calm = make_window(up);
    assert(calm.ready(1.04));
    assert(!calm.ready(1.03));
    assert(!calm.ready(1.08));
    calm.add(1.11, up, zero);
    assert(!calm.ready(1.11));
    StationaryWindow direction;
    for (int i = 0; i < 6; ++i)
        direction.add(1. + .01*i, Vector3d(i % 2 ? 1. : -1., 0., 9.76), zero);
    assert(!direction.ready(1.05));
}

void verify_filter() {
    const Vector3d up(0., 0., 9.81), velocity(.3, 0., 0.);
    Covariance prior = Covariance::Identity() * .01;
    prior(7, 3) = prior(3, 7) = .003;
    const auto calm = make_window(up, Vector3d(.01, 0., 0.));
    const Matrix3d yaw = Eigen::AngleAxisd(1.2, Vector3d::UnitZ()).toRotationMatrix();
    const Matrix3d tilted = yaw * Eigen::AngleAxisd(.12, Vector3d::UnitX()).toRotationMatrix();
    auto result = stationary_correction(calm.statistics(), velocity, tilted, -up, prior, false, false);
    assert(result);
    // 速度与相关位置共用同一增益，不允许硬冻结、改变固定偏置或改动不可观的偏航。
    assert(std::abs(result->delta(7) + .24) < 1e-10);
    assert(std::abs(result->delta(3) + .072) < 1e-10);
    assert(result->delta.tail<9>().isZero());
    const auto &P = result->covariance;
    assert(P.isApprox(P.transpose(), 1e-12) && Eigen::LLT<Covariance>(P).info() == Eigen::Success);
    assert(std::abs(P(7, 7) - .002) < 1e-10 && std::abs(P(3, 7) - .0006) < 1e-10);
    const auto &d = result->delta;
    const Matrix3d corrected = tilted * Exp(d[0], d[1], d[2]);
    assert((corrected * up - up).norm() < (tilted * up - up).norm());
    assert(corrected.col(0).isApprox(yaw.col(0)));
    auto level = stationary_correction(calm.statistics(), velocity, yaw, -up, prior, true, true);
    assert(level && level->delta.head<3>().norm() < 1e-10 && level->delta[10] > 0.);
    assert(std::abs(level->covariance(2, 2) - prior(2, 2)) < 1e-10);
    assert(!stationary_correction(calm.statistics(), velocity, yaw, up, prior, false, false));
    prior(7, 7) = -1.;
    assert(!stationary_correction(calm.statistics(), velocity, yaw, -up, prior, false, false));
}

int main(int argc, char **argv) {
    std::string test(argv[1]);
    if (test == "boxes") verify_boxes(argv[2]);
    else if (test == "clock") verify_clock();
    else if (test == "guard") verify_guard();
    else if (test == "pair") verify_pair();
    else if (test == "visual") verify_visual();
    else if (test == "window") verify_window();
    else if (test == "filter") verify_filter();
    else return 1;
}
"""


class LiveFrontendHardeningTests(unittest.TestCase):
    """直接编译前端使用的实现，避免以另写的 Python 公式替代原生验收。"""

    @classmethod
    def setUpClass(cls):
        location = project_root() / "src/embodied_navigation/localization_mapping"
        core = location / "live_frontend/live_frontend_core"
        include = core / "include/fast_livo2_core"
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        source = cls.root / "probe.cpp"
        source.write_text(_PROBE, encoding="utf-8")
        cls.probe = cls.root / "probe"
        subprocess.run([
            "g++", "-std=c++17", "-O2", "-fstrict-aliasing",
            "-I", location / "live_map_shm", "-I", include, "-I", include / "core",
            "-I", "/usr/include/eigen3", source, core / "src/live_control.cpp", "-o", cls.probe,
        ], check=True, cwd=cls.root)

    def run_probe(self, *args):
        subprocess.run([self.probe, *args], check=True, cwd=self.root)

    def test_odom_to_world_before_downsampling(self):
        path = self.root / "features.shm"
        writer = LiveFrontendFeaturesShm(path)
        try:
            writer.write_slot(
                pose_revision=3, as_of_ns=1_000_000_000,
                T_world_odom=np.array([[0, -1, 0, 6], [1, 0, 0, -3], [0, 0, 1, 0], [0, 0, 0, 1]]),
                center_xyz=(0., 0., 0.), radius_m=20.,
                dynamic_boxes=[dict(bounds_min=(4.9, -2.1, .4), bounds_max=(5.1, -1.9, .6),
                                    vel_xyz=(0., 0., 0.), valid_until_ns=1_200_000_000)],
            )
            self.run_probe("boxes", path)
        finally:
            writer.close()

    def test_causal_command_history(self):
        self.run_probe("clock")

    def test_control_divergence_and_recovery(self):
        self.run_probe("guard")

    def test_same_stamp_final_control_health(self):
        self.run_probe("pair")

    def test_visual_patch_bounds_and_rollback(self):
        self.run_probe("visual")

    def test_stationary_window_requires_calm_coverage(self):
        self.run_probe("window")

    def test_right_tangent_increment_and_covariance(self):
        self.run_probe("filter")
