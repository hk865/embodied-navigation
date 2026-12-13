#include "control_consistency.h"
#include <cassert>
#include <limits>

using Vec = Eigen::Vector3d;

struct State {
    Vec vel_end{.08, 0., 0.}, gravity{0., 0., -9.81}, bias_g = Vec::Zero();
    Eigen::Matrix3d rot_end = Eigen::AngleAxisd(.12, Vec::UnitX()).toRotationMatrix();
    Eigen::Matrix<double, 19, 19> cov = Eigen::Matrix<double, 19, 19>::Identity() * .01;
};

int main() {
    live_frontend::CommandHistory commands;
    Vec twist;
    assert(!commands.at(0, twist));
    commands.push({1000000000, Vec::Zero()});
    commands.push({1300000000, Vec::UnitX()});
    assert(commands.at(1200000000, twist) && twist.isZero());
    assert(commands.at(1300000000, twist) && twist.x() == 1.);
    assert(!commands.at(1600000001, twist));
    commands.push({1, Vec::Constant(std::numeric_limits<double>::quiet_NaN())});
    assert(!commands.at(2, twist));

    live_frontend::ControlConsistency guard;
    const auto yaw = Eigen::AngleAxisd(1.5707963267948966, Vec::UnitZ()).toRotationMatrix();
    assert(!guard.observe(0, Vec::UnitX(), yaw, Vec::Zero(), Vec::UnitY(), 1.2, 300000000));
    assert(guard.residual < 1e-12);
    for (int i = 0; i <= 3; ++i) {
        assert(!guard.observe(1000000000 + 100000000 * i, Vec::Zero(), yaw,
                              Vec::Zero(), 2. * Vec::UnitX(), 1.2, 300000000));
        assert(guard.degraded == (i == 3));
    }
    assert(guard.observe(1400000000, Vec::Zero(), yaw, Vec::Zero(), Vec::Zero(), 1.2, 300000000));
    assert(!guard.observe(1500000000, Vec::UnitZ(), yaw, Vec::Zero(), Vec::Zero(), 1.2, 300000000));
    assert(!guard.observe(1600000000, Vec::Zero(), yaw, 11. * Vec::UnitX(), Vec::Zero(), 1.2, 300000000));
    assert(guard.degraded);

    State state;
    state.cov(7, 4) = state.cov(4, 7) = .002;
    StationaryImuInitialization imu;
    for (int i = 0; i < 5; ++i)
        assert(imu.add(i * .005, -state.gravity, Vec(.01, 0, 0)));
    live_frontend::applyStationaryPrior(state, imu, true);
    assert(state.vel_end.x() > 0 && state.vel_end.x() < .08);
    assert(state.rot_end(2, 2) > std::cos(.12));
    assert(state.bias_g.x() > 0. && state.bias_g.x() < .01);
    assert(state.cov.isApprox(state.cov.transpose()));
    assert(state.cov(7, 7) > 0 && state.cov(7, 7) < .01 && state.cov(7, 4) < .002);
    assert(state.cov(2, 2) > .0099);
}
