#include "embodied_navigation/unified_map_core/surface_observation.hpp"

#include <iostream>
#include <map>
#include <set>

using namespace embodied_navigation::unified_map;

// 按观测帧序号模拟每帧一次滑动。退役事件来自按序重放的台账，绝不推定该表面是动态真值。
int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "usage: audit_retirement_delays STREAM\n";
        return 2;
    }
    ObservationStreamReader reader(argv[1]);
    ObservationFrameRecord frame;
    UnifiedSurfaceLedger ledger;
    struct Hit {
        int frame;
        int64_t stamp;
        int lidar = 0, patch = 0;
    };
    std::map<uint64_t, std::vector<Hit>> history;
    std::set<uint64_t> unique;
    std::vector<int64_t> stamps;
    size_t retirements = 0, explicit_count = 0;
    std::cout << "event,frame,surface,delay_frames,delay_ns,lidar,patch\n";
    while (reader.read_next(frame)) {
        const int t = static_cast<int>(stamps.size());
        if (t && frame.stamp_ns <= stamps.back()) return 3;
        stamps.push_back(frame.stamp_ns);
        explicit_count += frame.retired_surface_ids.size();
        if (!ledger.ingest_observation_frame(frame)) return 4;
        // 先结算该编号上一次退役之后、本帧之前的全部正证据，再登记本帧。
        for (auto id : ledger.drain_retired_surface_ids()) {
            unique.insert(id);
            ++retirements;
            auto &hits = history[id];
            const auto emit = [&](int dt, int64_t delay_ns, int lidar, int patch) {
                std::cout << retirements << ',' << t << ',' << id << ',' << dt << ','
                          << delay_ns << ',' << lidar << ',' << patch << '\n';
            };
            if (hits.empty()) emit(-1, -1, 0, 0);
            for (const auto &h : hits) emit(t - h.frame, frame.stamp_ns - h.stamp, h.lidar, h.patch);
            history.erase(id);
        }
        const auto record = [&](uint64_t id) -> Hit & {
            auto &hits = history[id];
            if (hits.empty() || hits.back().frame != t) hits.push_back({t, frame.stamp_ns});
            return hits.back();
        };
        if (frame.keyframe_id && frame.map_lidar_admitted) {
            for (const auto &p : frame.lidar_points)
                if (p.surface_id && p.is_static) ++record(p.surface_id).lidar;
        }
        for (const auto &p : frame.visual_patches)
            if (p.surface_id) ++record(p.surface_id).patch;
    }
    std::cerr << "frames=" << stamps.size() << " explicit=" << explicit_count
              << " retired=" << retirements << " distinct=" << unique.size() << '\n';
    return 0;
}
