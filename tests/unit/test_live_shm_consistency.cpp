#include "live_map_shm.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <iostream>

using namespace embodied_navigation::live_map_shm;

int main(int argc, char **argv) {
    assert(argc == 4);
    const uint64_t last = std::stoull(argv[3]);
    LivePlannerShmReader planner;
    LiveFrontendFeaturesReader frontend;
    LivePlannerSnapshot p;
    LiveFrontendFeaturesSnapshot f;
    if (!last) {
        // 错误的槽跨度、计数或发布中断不能覆盖调用者的已知良好快照。
        p.generation = f.generation = 17;
        assert(!planner.open(argv[1]) || !planner.read_latest(p));
        assert(!frontend.open(argv[2]) || !frontend.read_latest(f));
        assert(p.generation == 17 && f.generation == 17);
        return 0;
    }
    assert(planner.open(argv[1]) && frontend.open(argv[2]));
    if (last == 1) {
        std::cout << "ready" << std::endl;
        std::cin.get();
        assert(!planner.read_latest(p) && !frontend.read_latest(f));
        return 0;
    }
    bool ready = false;
    while (p.generation < last || f.generation < last) {
        if (planner.read_latest(p, p.generation)) {
            const uint64_t g = p.generation;
            assert(p.pose_revision == g && p.as_of_ns == int64_t(g));
            char token[65];
            std::snprintf(token, sizeof(token), "%064llu", static_cast<unsigned long long>(g));
            assert(p.map_token_hex() == token);
            assert(p.raw.size() == 4096 && p.inflated.size() == 4096 && p.esdf.size() == 4096);
            assert(std::all_of(p.raw.begin(), p.raw.end(), [g](int v) { return v == int(g % 2); }));
            assert(std::all_of(p.inflated.begin(), p.inflated.end(), [g](int v) { return v != int(g % 2); }));
            assert(std::all_of(p.esdf.begin(), p.esdf.end(), [g](float v) { return v == float(g); }));
            assert(p.tracks.size() == 1 && p.tracks[0].forecast_xyz[12] == g);
        }
        if (frontend.read_latest(f, f.generation)) {
            const uint64_t g = f.generation;
            assert(f.pose_revision == g && f.as_of_ns == int64_t(g));
            assert(f.surfaces.size() == 1 && f.surfaces.front().capture_watermark == g);
            assert(f.dynamic_boxes.size() == 1);
            // 世界盒以 2 m/s 运动，半秒后刚好到期。
            assert(f.point_in_dynamic_exclusion(g, 0, 0, f.as_of_ns));
            assert(!f.point_in_dynamic_exclusion(g, 0, 0, f.as_of_ns + 500000000));
            assert(f.point_in_dynamic_exclusion(g + 1, 0, 0, f.as_of_ns + 500000000));
            assert(!f.point_in_dynamic_exclusion(g + 1, 0, 0, f.as_of_ns + 500000001));
        }
        if (!ready && p.generation && f.generation) {
            ready = true;
            std::cout << "ready" << std::endl;
        }
    }
    assert(!planner.read_latest(p, last) && !frontend.read_latest(f, last));
    assert(p.generation == last && f.generation == last);

    // 旧接口重新接管时必须清除上一代切片摘要。
    LivePlannerShmWriter writer;
    assert(writer.open(argv[1], 4096, 1));
    assert(writer.write(last + 1, 0, {}, 1, p.shape, 0, p.raw.data(), p.inflated.data(),
                        p.esdf.data(), nullptr, 0));
}
