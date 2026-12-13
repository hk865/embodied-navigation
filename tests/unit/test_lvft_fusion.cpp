#include "live_surface_frame.hpp"
#include <cassert>
#include <cmath>
#include <limits>

using namespace embodied_navigation::live_map_shm;
using Frame = embodied_navigation::live_frontend::LiveSurfaceFrame;
using Vec = Frame::Vec;
struct Point {
    Vec point_w;
};

int main(int argc, char **argv) {
    assert(argc == 2);
    LiveFrontendFeaturesReader reader;
    assert(reader.open(argv[1]));
    Frame::Snapshot snapshot;
    assert(reader.read_latest(snapshot));
    Frame frame;
    constexpr int64_t scan_ns = 1'500'000'000;
    frame.prepare(&snapshot, scan_ns);

    // 绕 z 轴旋转 90° 后平移，世界系 x=8 对应里程计系 y=2。
    const Vec candidate(1., 1.98, 0.5);
    const Vec moving(1.75, 1.98, 0.5);
    assert(!frame.excluded(candidate));
    assert(frame.excluded(moving));
    assert(!frame.excluded(Vec(8.02, 21.75, 1.5)));
    const auto priors = [&](std::vector<Point> points, std::vector<unsigned char> matched) {
        std::vector<Frame::Factor> rows;
        frame.addPriors(points, matched, [&](size_t i, const auto &factor) {
            assert(!matched[i]);
            rows.push_back(factor);
        });
        return rows;
    };
    const auto empty = [&] { return priors({{candidate}}, {0}).empty(); };
    const auto rows = priors({{candidate}, {candidate}, {moving}}, {0, 0, 0});
    assert(rows.size() == 1);
    const auto &prior = rows.front();
    assert(prior.normal.isApprox(Vec(0., -1., 0.)));
    assert(prior.center.isApprox(Vec(1., 2., 0.5)));
    assert(std::abs(prior.offset - 2.) < 1e-10);
    assert(std::abs(prior.residual - .02) < 1e-10);
    assert(std::abs(prior.variance - (.06 * .06 + .002) / .8) < 1e-10);

    // 已有局部配准、盒内点、超出有限面片或法向距离过大的点均不能追加先验。
    assert(priors({{candidate}, {moving}, {{2.1, 2., .5}}, {{1., 2.1, .5}}}, {1, 0, 0, 0}).empty());
    frame.prepare(&snapshot, scan_ns + 1);
    assert(!frame.excluded(moving));
    assert(priors({{moving}}, {0}).size() == 1);

    for (uint32_t health : {0U, kHealthCovarianceValid | kHealthDegradedVio,
                            kHealthCovarianceValid | kHealthDegradedLidar}) {
        snapshot.health_flags = health;
        frame.prepare(&snapshot, scan_ns);
        assert(empty() && frame.excluded(moving));
    }
    snapshot.health_flags = kHealthCovarianceValid;
    for (int64_t stamp : {snapshot.as_of_ns - 1, snapshot.as_of_ns + 1'000'000'001}) {
        frame.prepare(&snapshot, stamp);
        assert(empty() && !frame.hasBoxes());
    }

    auto invalid = snapshot;
    invalid.T_world_odom[0] = 2.;
    frame.prepare(&invalid, scan_ns);
    assert(empty() && !frame.excluded(moving));
    invalid = snapshot;
    invalid.surfaces[0].static_prior = .5;
    frame.prepare(&invalid, scan_ns);
    const auto neutral = priors({{candidate}}, {0});
    assert(neutral.size() == 1);
    assert(std::abs(neutral.front().variance - (.06 * .06 + .002) / .5) < 1e-10);
    invalid = snapshot;
    invalid.surfaces[0].static_prior = .4;
    frame.prepare(&invalid, scan_ns);
    assert(empty());
    invalid = snapshot;
    invalid.surfaces[0].normal_xyz[0] = 0;
    frame.prepare(&invalid, scan_ns);
    assert(empty());
    invalid = snapshot;
    invalid.surfaces[0].bounds_max[2] = std::numeric_limits<double>::quiet_NaN();
    frame.prepare(&invalid, scan_ns);
    assert(empty());

    // 空代和读失败不能沿用上一帧掩码或约束。
    frame.prepare(&snapshot, scan_ns);
    assert(!empty() && frame.hasBoxes());
    snapshot.surfaces.clear();
    snapshot.dynamic_boxes.clear();
    frame.prepare(&snapshot, scan_ns);
    assert(empty() && !frame.hasBoxes());
    frame.prepare(nullptr, scan_ns);
    assert(empty() && !frame.excluded(moving));
}
