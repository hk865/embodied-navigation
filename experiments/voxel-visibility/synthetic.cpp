#include "ray_scene.hpp"

namespace {
using namespace ray_scene;
struct Replay {
    RealtimeDynamicFilter filter;
    int step = 0;
    ScanSplitResult scan(const Cloud &points, const Vec &origin = sensor) {
        return filter.classify_and_update(origin, points, {}, {}, 100000000LL * (++step));
    }
};

// 与前次独立邻格探针共用输入。负证据按实际输出计，不把清退请求当成地图已删除。
void minimal() {
    const Vec a(panel_x, 0.125, 0.125), b(panel_x, 0.375, 0.125);
    const Cloud front{a, a+Vec(0,0,0.02), a-Vec(0,0,0.02)}, back{Vec(5.125,0.125,0.125)};
    for (int nearby : {0,1}) {
        Replay disappearance, arrival;
        for (int i=0; i<6; ++i) {
            disappearance.scan(front);
            arrival.scan(back);
        }
        Cloud rays = back;
        if (nearby) rays.push_back(b);
        int evicted = 0, first = 0, negative = 0;
        for (int i=1; i<=20; ++i) {
            auto split = disappearance.scan(rays);
            for (const auto &p : split.newly_evicted_centers_W) {
                if (key(p) == key(a) && ++evicted == 1) first = i;
            }
            for (const auto &ray : split.newly_evicted_rays)
                negative += key(ray.voxel_center_W) == key(a);
        }
        for (int i=0; i<4; ++i) arrival.scan({nearby ? b : Vec(panel_x,0.875,0.125)});
        auto result = arrival.scan(front);
        std::cerr << "neighbor=" << nearby << " evict=" << evicted << " first=" << first
                  << " negative=" << negative << " rejected=" << result.free_space_dynamic_count
                  << " kept=" << result.static_kept_count << '\n';
    }
}

struct Stats {
    int foreground = 0, admitted = 0, background = 0, rejected = 0;
    int vacated = 0, initially_left = 0, left5 = 0, left20 = 0;
    int stable = 0, evicted = 0, ever = 0;
    int wall = 0, floor = 0, post = 0, mixed = 0;
    std::vector<int> latency;
    void write(const char *scene) {
        std::sort(latency.begin(), latency.end());
        auto quantile = [&](double q) {
            return latency.empty() ? -1 : latency[std::ceil(q*latency.size())-1];
        };
        std::cout << scene << ',' << foreground << ',' << admitted << ',' << background << ','
                  << rejected << ',' << vacated << ',' << initially_left << ',' << left5 << ','
                  << left20 << ',' << latency.size() << ',' << quantile(0.5) << ',' << quantile(0.95)
                  << ',' << stable << ',' << evicted << ',' << ever << ',' << wall << ',' << floor
                  << ',' << post << ',' << mixed << '\n';
    }
};

struct Exposure {
    int start = -1;
    bool left = false;
};

void simulate(const Scene &scene, const Sample &sample, int seed, Stats &stats) {
    Replay replay;
    std::unordered_map<VoxelKey,Exposure,VoxelKeyHash> seen;
    Cells live, ever, retired;
    std::unordered_map<VoxelKey,int,VoxelKeyHash> stationary;
    generate(scene, sample, seed, [&](int k, double y, const Vec &origin, const Cloud &points,
                                      const std::vector<int> &truth, const Cells &visible) {
        for (size_t i=0; i<points.size(); ++i)
            if (truth[i]==0) seen.try_emplace(key(points[i]));
        // 旧格已完全离开真值平板且至少一束光穿过该格原深度时启动计时。
        for (auto &[cell,e] : seen) {
            if (e.start<0 && y-sample.half_width >= (cell.y+1)*side && visible.count(cell)) {
                e.start = k;
                e.left = live.count(cell);
                ++stats.vacated;
                stats.initially_left += e.left;
            }
        }
        auto split = replay.scan(points, origin);
        for (size_t i=0; i<points.size(); ++i) {
            const auto cell = key(points[i]);
            if (truth[i]==0) {
                ++stats.foreground;
                if (!split.is_dynamic[i]) {
                    ++stats.admitted;
                    live.insert(cell);
                    ever.insert(cell);
                }
            } else {
                ++stats.background;
                stats.rejected += split.is_dynamic[i];
                if (!split.is_dynamic[i]) stationary[cell] |= truth[i];
            }
        }
        for (const auto &p : split.newly_evicted_centers_W) {
            const auto cell = key(p);
            if (stationary.count(cell)) retired.insert(cell);
            live.erase(cell);
        }
        for (auto &[cell,e] : seen) {
            if (e.start<0 || !e.left) continue;
            const int age = k-e.start;
            if (!live.count(cell)) {
                if (age<=20) stats.latency.push_back(age);
                e.left = false;
            }
            if (age==5) stats.left5 += e.left;
            if (age==20) stats.left20 += e.left;
        }
    });
    for (auto &[cell,e] : seen) {
        if (e.start<0 || replay.step-e.start<=20 || stationary.count(cell))
            throw std::logic_error("incomplete or mixed target cell");
    }
    stats.ever += ever.size();
    for (const auto &cell : retired) {
        switch (stationary.at(cell)) {
            case 1: ++stats.wall; break;
            case 2: ++stats.floor; break;
            case 4: ++stats.post; break;
            default: ++stats.mixed; break;
        }
    }
    stats.stable += stationary.size();
    stats.evicted += retired.size();
}
} // 匿名命名空间

int main(int argc, char **argv) {
    using namespace ray_scene;
    if (argc>2 || (argc==2 && std::string(argv[1])!="holdout")) {
        std::cerr << "usage: synthetic [holdout]\n";
        return 2;
    }
    const Sample sample = argc==2 ? holdout : Sample{{17,42,87}, 0.27, 0.0};
    if (argc==1) minimal();
    std::cout << "scene,front,kept,static,rejected,vacated,initial,left5,left20,cleared20,"
                 "median_frames,p95_frames,static_cells,static_evictions,ever,"
                 "wall_evictions,floor_evictions,post_evictions,mixed_evictions\n";
    for (const auto &scene : scenes) {
        Stats stats;
        for (int seed : sample.seeds) simulate(scene,sample,seed,stats);
        if (stats.initially_left != stats.left20 + int(stats.latency.size()))
            throw std::logic_error("censored counts do not balance");
        stats.write(scene.name);
    }
}
