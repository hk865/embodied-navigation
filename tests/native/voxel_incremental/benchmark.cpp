#include "voxel_snapshot.hpp"
#include <sys/resource.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <thread>

using namespace voxel_snapshot;
using Clock = std::chrono::steady_clock;
struct Arm {
    bool buckets, dirty;
    int threads;
};
constexpr Arm arms[] = {
    {false, false, 1}, {true, false, 1}, {true, false, 4},
    {false, true, 1}, {true, true, 1}, {true, true, 4}
};
constexpr int window = 16;
constexpr int probes = 192;

int slot_for(int id, bool sparse) {
    return sparse ? std::min(id, window - 1) : id % window;
}

void require(bool ok) {
    if (!ok) throw std::runtime_error("voxel invariant failed");
}

std::vector<Scan> input(const std::string &file) {
    std::vector<Scan> frames;
    if (file == "hot") {
        for (int i = 0; i < 160; ++i) {
            auto &scan = frames.emplace_back();
            for (int j = 0; j < 10000; ++j)
                scan.emplace_back(.002 + .004 * (j % 100), .002 + .004 * (j / 100), .125 + .0001 * (i % 3));
        }
        return frames;
    }
    std::ifstream in(file, std::ios::binary);
    std::uint32_t count;
    while (in.read(reinterpret_cast<char *>(&count), sizeof(count))) {
        require(count > 0 && count < 1000000);
        auto &scan = frames.emplace_back(count);
        for (auto &p : scan) require(bool(in.read(reinterpret_cast<char *>(p.data()), sizeof(double) * 3)));
    }
    require(frames.size() == 160 && in.eof() && in.gcount() == 0);
    return frames;
}

using Queries = std::array<Match, probes>;
Queries query(const View &view, const Scan &scan) {
    Queries out;
    for (int i = 0; i < probes; ++i) out[i] = view.nearest(scan[i * scan.size() / probes]);
    return out;
}

void apply_scan(Store &store, int slot, const Scan &scan) {
    store.stage(scan);
    store.update(slot, scan);
    store.publish();
}

void edge_cases() {
    // 负边界、零、共线、点数不足、跨邻格关联、覆盖写、删除、旧视图与拒收。
    require(key_of({-.5, 0, 0}) == key_of({-.25, 0, 0}));
    require(key_of({-.5000001, 0, 0}) != key_of({-.5, 0, 0}));
    require(key_of({-.00001, 0, 0}) != key_of({0, 0, 0}));
    Scan plane, moved, line;
    for (int i = 0; i < 16; ++i) {
        plane.emplace_back(-.2 + (i % 4) * .05, .05 + (i / 4) * .05, .125);
        moved.push_back(plane.back() + Point(.5, 0, 0));
        line.emplace_back(.01 * i, .01, .01);
    }
    const Point probe(.01, .08, .25);
    for (auto a : arms) {
        Store store(a.buckets, a.dirty, a.threads);
        // 解析平面上先加两个不同关键帧，再移除其中一帧。
        Store multiple(a.buckets, a.dirty, a.threads);
        auto shifted = plane;
        for (auto &p : shifted) p.z() += .001;
        apply_scan(multiple, 2, plane);
        apply_scan(multiple, 8, shifted);
        const auto pair = multiple.snapshot();
        const auto k = key_of(plane.front());
        const auto &surface = pair->tables[owner(k)]->at(k);
        require(surface.count == 32 && std::abs(surface.mean.z() - .1255) < 1e-13);
        require(surface.valid && std::abs(surface.normal.z()) > 1.0 - 1e-12);
        apply_scan(multiple, 2, {});
        auto single = multiple.snapshot();
        const auto &remaining = single->tables[owner(k)]->at(k);
        require(remaining.count == 16 && std::abs(remaining.mean.z() - .126) < 1e-13);
        if (a.dirty) require(single->tables[(owner(k)+1)%shards] == pair->tables[(owner(k)+1)%shards]);
        apply_scan(store, 3, line);
        require(!store.snapshot()->nearest(probe).key);
        apply_scan(store, 3, Scan(plane.begin(), plane.begin() + 5));
        require(!store.snapshot()->nearest(probe).key);
        apply_scan(store, 3, plane);
        auto old = store.snapshot();
        auto match = old->nearest(probe);
        require(match.key == key_of(plane.front()) && std::abs(match.distance - .125) < 1e-13);
        apply_scan(store, 3, plane);
        require(store.snapshot()->tables[owner(match.key)]->at(match.key).count == 16);
        apply_scan(store, 3, moved);
        require(store.snapshot()->nearest(probe).key == key_of(moved.front()));
        apply_scan(store, 3, {});
        require(!store.snapshot()->nearest(probe).key && old->nearest(probe).key == match.key);
        auto before = store.snapshot();
        bool rejected = false;
        try { apply_scan(store, 4, {{0, 0, 0}, {0, 0, 1e8}}); }
        catch (const std::out_of_range &) { rejected = true; }
        require(rejected && store.snapshot() == before);
        apply_scan(store, 3, plane);
        require(store.snapshot()->version == 7);
        std::atomic<bool> done{false};
        std::atomic<unsigned> reads{0};
        std::thread reader([&] {
            while (!done.load()) {
                auto view = store.snapshot();
                Key expected = view->version % 2 == 1 ? match.key : key_of(moved.front());
                require(view->nearest(probe).key == expected);
                ++reads;
            }
        });
        while (!reads.load()) std::this_thread::yield();
        for (int i = 0; i < 300; ++i) apply_scan(store, 3, i % 2 ? plane : moved);
        done = true;
        reader.join();
        require(reads > 0);
    }
}

void verify(const std::vector<Scan> &frames, bool sparse) {
    edge_cases();
    std::vector<std::unique_ptr<Store>> stores;
    for (auto a : arms) stores.push_back(std::make_unique<Store>(a.buckets, a.dirty, a.threads));
    long cells = 0, planes = 0, queries = 0, hits = 0;
    int id = 0;
    for (const auto &scan : frames) {
        auto expected = query(*stores[0]->snapshot(), scan);
        for (const auto &m : expected) hits += (m.key != 0);
        for (std::size_t i = 0; i < stores.size(); ++i) {
            auto &store = *stores[i];
            if (i) {
                const auto actual = query(*store.snapshot(), scan);
                for (int j = 0; j < probes; ++j) {
                    require(expected[j].key == actual[j].key && expected[j].distance == actual[j].distance);
                    ++queries;
                }
            }
            apply_scan(store, slot_for(id, sparse), scan);
            if (!i) continue;
            auto ref = stores[0]->snapshot();
            auto candidate = store.snapshot();
            require(candidate->version == ref->version);
            for (int j = 0; j < shards; ++j) {
                const auto &table = *candidate->tables[j];
                require(table.size() == ref->tables[j]->size());
                for (auto &[k, plane] : *ref->tables[j]) {
                    const auto &other = table.at(k);
                    require(plane.count == other.count && plane.mean == other.mean &&
                            plane.normal == other.normal && plane.valid == other.valid);
                    ++cells;
                    planes += plane.valid;
                }
            }
        }
        ++id;
    }
    std::cout << "PASS," << id << "," << cells << "," << planes << "," << queries << "," << hits << "\n";
}

double us(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

void run(Arm a, const std::vector<Scan> &frames, bool sparse) {
    std::cout << "frame,points,query_us,stage_us,write_us,view_us,total_us,rss_kib,hits,distance_sum\n";
    Store store(a.buckets, a.dirty, a.threads);
    int id = 0;
    for (const auto &scan : frames) {
        auto t0 = Clock::now();
        auto matches = query(*store.snapshot(), scan);
        auto t1 = Clock::now();
        store.stage(scan);
        auto t2 = Clock::now();
        store.update(slot_for(id, sparse), scan);
        auto t3 = Clock::now();
        store.publish();
        auto t4 = Clock::now();
        int hits = 0;
        double distance = 0;
        for (const auto &m : matches) {
            hits += m.key != 0;
            distance += m.distance;
        }
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        std::cout << id << ',' << scan.size() << ',' << us(t0,t1) << ',' << us(t1,t2) << ','
                  << us(t2,t3) << ',' << us(t3,t4) << ',' << us(t0,t4) << ',' << usage.ru_maxrss
                  << ',' << hits << ',' << std::setprecision(17) << distance << '\n';
        ++id;
    }
}

int main(int argc, char **argv) {
    require(argc == 4);
    auto frames = input(argv[1]);
    bool sparse = std::string(argv[3]) == "sparse";
    require(sparse || std::string(argv[3]) == "normal");
    if (sparse) {
        for (std::size_t i = window - 1; i < frames.size(); ++i) {
            Scan slice;
            for (std::size_t j = 0; j < frames[i].size(); j += 32)
                slice.push_back(frames[i][j]);
            frames[i].swap(slice);
        }
    }
    if (std::string(argv[2]) == "check") verify(frames, sparse);
    else {
        std::size_t arm = std::stoul(argv[2]);
        require(arm < std::size(arms));
        run(arms[arm], frames, sparse);
    }
}
