"""用构建期补丁生成的 C++17 头验证面元生存期，无需 ROS 运行时。"""

from pathlib import Path
import subprocess
import tempfile
import unittest

from embodied_navigation.localization_mapping.fast_livo2_source import stage_fast_livo2_source

REPO_ROOT = Path(__file__).resolve().parents[2]


class NativeSurfaceLifecycleTest(unittest.TestCase):
    def test_rebuilt_plane_gets_fresh_evidence_and_does_not_evict_neighbors(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = stage_fast_livo2_source(REPO_ROOT / "third_party/fast_livo2", root / "stage")
            driver = root / "lifecycle.cpp"
            binary = root / "lifecycle"
            driver.write_text(DRIVER, encoding="utf-8")
            compiled = subprocess.run(
                ["g++", "-std=c++17", "-pthread", "-I", str(source / "fast_livo2_core/include"),
                 str(driver), "-o", str(binary)],
                capture_output=True, text=True,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            ran = subprocess.run([str(binary)], cwd=root, capture_output=True, text=True)
            self.assertEqual(ran.returncode, 0, ran.stderr)


DRIVER = r"""
#include "fast_livo2_core/core/surface_lifecycle.h"
#include "fast_livo2_core/backend/spherical_occupancy_core.hpp"
#include "fast_livo2_core/backend/midterm_hot_swap.hpp"
#include <cassert>
#include <thread>
#include <set>

struct Point { int64_t host_surface_id_ = -1; };
struct Bucket {
    std::vector<Point *> voxel_points;
    int count = 0;
    ~Bucket() { for (auto *p : voxel_points) delete p; }
};

int main() {
    using fastlivo_surface::next_surface_id;
    const auto old = next_surface_id();
    const auto rebuilt = next_surface_id();
    assert(old == 0 && old != rebuilt);
    std::array<std::thread, 4> workers;
    std::array<std::array<int64_t, 256>, 4> allocated;
    for (size_t i = 0; i < workers.size(); ++i)
        workers[i] = std::thread([&, i] { for (auto &id : allocated[i]) id = next_surface_id(); });
    std::set<int64_t> seen{old, rebuilt};
    for (size_t i = 0; i < workers.size(); ++i) {
        workers[i].join();
        for (auto id : allocated[i]) assert(seen.insert(id).second);
    }

    // 同一坐标重复观测旧面三次，再换新面。默认四帧门限只应撤掉旧面。
    midterm_occ::SphericalOccupancyCore core(midterm_occ::Config{});
    midterm_occ::BackwardResult result;
    midterm_occ::SurfaceInput surface;
    surface.cx = 4.;
    surface.nx = 1.;
    surface.nz = 0.;
    surface.frozen = true;
    const double R[] = {1,0,0,0,1,0,0,0,1}, t[] = {0,0,0};
    const float cloud[] = {8,-0.04f,0, 8,0,0, 8,0.04f,0};
    uint8_t dynamic[3] = {};
    auto observe = [&](int frame, int64_t id) {
        surface.surface_id = id;
        core.process_frame(frame, frame * 100000000LL, R, t, cloud, 3, nullptr,
                           &surface, 1, dynamic, &result);
    };
    for (int frame = 1; frame <= 3; ++frame) {
        observe(frame, old);
        assert(result.evicted_ids.empty());
    }
    assert(result.disputed_ids == std::vector<int64_t>{old});
    observe(4, rebuilt);
    assert(result.disputed_ids.empty() && result.evicted_ids.empty());
    observe(5, old);
    assert(result.evicted_ids == std::vector<int64_t>{old});

    fastlivo_backend::HotSwapChannel<int, int *> channel;
    fastlivo_backend::HotSwapDelta<int, int *> sent, taken;
    sent.retired_keys = {21};
    sent.retired_surface_ids = result.evicted_ids;
    channel.publish_delta(std::move(sent));
    assert(channel.try_take_delta(taken));
    assert(taken.retired_surface_ids == result.evicted_ids);
    assert(core.forget_surfaces(taken.retired_surface_ids) == 1);
    assert(core.forget_surfaces(taken.retired_surface_ids) == 0);
    observe(6, rebuilt);
    assert(result.disputed_ids == std::vector<int64_t>{rebuilt});
    assert(core.forget_surfaces({rebuilt}) == 1);

    // 同一激光支撑跨视觉格；同格中其他支撑、未知支撑与改绑点必须保留。
    fastlivo_surface::VisualSurfaceIndex<int> index;
    std::unordered_map<int, Bucket *> cells;
    auto add = [&](int key, int64_t id) {
        auto *point = new Point;
        auto &cell = cells[key];
        if (!cell) cell = new Bucket;
        cell->voxel_points.push_back(point);
        ++cell->count;
        index.bind(point->host_surface_id_, key, id);
        return point;
    };
    auto *a = add(7, old);
    auto *b = add(7, rebuilt);
    auto *c = add(7, -1);
    auto *d = add(7, old);
    index.bind(a->host_surface_id_, 7, -1);
    index.bind(d->host_surface_id_, 7, rebuilt);
    add(8, old);
    int resets = 0;
    auto before_delete = [&](Point *, bool first) { resets += first; };
    assert(index.invalidate(taken.retired_surface_ids, cells, before_delete) == 2);
    assert(resets == 1 && cells.size() == 1 && cells.at(7)->count == 3);
    assert((cells.at(7)->voxel_points == std::vector<Point *>{b, c, d}));
    assert(index.invalidate({old, -1}, cells, before_delete) == 0 && resets == 1);
    assert(index.invalidate({rebuilt, rebuilt}, cells, before_delete) == 2);
    assert(resets == 2 && cells.at(7)->count == 1 && cells.at(7)->voxel_points[0] == c);
    delete cells.at(7);
}
"""
