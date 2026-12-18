#include "embodied_navigation/unified_map_core/surface_observation.hpp"
#include "embodied_navigation/unified_map_core/temporal_visibility.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace um = embodied_navigation::unified_map;
namespace {
using Scan = um::VisibilityScan;
using Label = um::VisibilityLabel;
struct Arm { const char *name; um::CausalVisibility::AgesMs ages; };
constexpr std::array<Arm, 6> arms{{
    {"near", {100,200,300}}, {"half", {500,600,700}}, {"one", {1000,1100,1200}},
    {"two", {2000,2100,2200}}, {"five", {5000,5100,5200}}, {"mixed", {100,1000,5000}}
}};

struct Counts {
    int n = 0, dyn = 0, admitted = 0, occ = 0, free = 0, hit = 0, missing = 0;
    void add(const um::VisibilityVotes &v) {
        ++n;
        dyn += v.label() == Label::Dynamic;
        admitted += v.label() == Label::Static;
        occ += v.occluded;
        hit += v.hits;
        free += v.free;
        missing += v.missing;
    }
    void write(const std::string &scene, int seed, int sensor_moves, int64_t t, const Arm &a,
               const char *part) const {
        std::cout << scene << ',' << seed << ',' << sensor_moves << ',' << t << ',' << a.name
                  << ',' << part << ',' << n << ',' << dyn << ',' << admitted << ','
                  << n-dyn-admitted << ',' << hit << ',' << free << ',' << occ << ',' << missing << '\n';
    }
};

struct Motion { const char *name; double vx, vz; };
constexpr Motion motions[] = {{"still",0,0}, {"lateral",.1,0}, {"approach",0,-.1},
                              {"retreat",0,.1}, {"fast",1.5,0}};

void simulate(const Motion &m, double wall, int sensor_moves, int seed) {
    const std::string name = std::string(m.name) + (wall < 4 ? "_close" : "_far");
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> phase(-.5,.5);
    std::normal_distribution<double> noise(0.,.01);
    const double dx = phase(rng), dy = phase(rng);
    um::CausalVisibility history(5200);
    // 起步前用静止板预热六秒，运动开始后的四秒才计入分母。每次固定角发射，点不随板移动。
    for (int f = 0; f <= 100; ++f) {
        Scan scan;
        scan.stamp_ns = (1LL + f) * 100'000'000;
        scan.origin_W.x() = sensor_moves * .04 * (f * .1 - 5.);
        const double t = std::max(0., (f-60)*.1);
        const double z = 3. + m.vz*t, cx = m.vx*(t-2.);
        std::vector<bool> board;
        for (int y = -6; y <= 6; ++y) {
            for (int x = -59; x <= 59; ++x) {
                const Eigen::Vector3d ray((x+dx)*.02, (y+dy)*.025, 1.);
                const Eigen::Vector3d p = scan.origin_W + z*ray;
                const bool foreground = std::abs(p.x()-cx) <= .30 && std::abs(p.y()) <= .36;
                const double depth = foreground ? z : wall;
                scan.points_W.push_back(scan.origin_W + depth*ray + noise(rng)*ray.normalized());
                board.push_back(foreground);
            }
        }
        if (f > 60) {
            for (const auto &a : arms) {
                const auto votes = history.evaluate(scan, a.ages);
                Counts fg, bg;
                for (size_t k = 0; k < votes.size(); ++k)
                    (board[k] ? fg : bg).add(votes[k]);
                fg.write(name, seed, sensor_moves, (f-60)*100, a, "board");
                bg.write(name, seed, sensor_moves, (f-60)*100, a, "wall");
                // 在原本静止的板后独立检查隐藏墙面。仅作反事实查询，不把不可见点写回。
                if (m.vx == 0 && m.vz == 0) {
                    Scan hidden;
                    hidden.stamp_ns = scan.stamp_ns;
                    hidden.points_W.emplace_back(0.,0.,wall);
                    Counts blocked;
                    blocked.add(history.evaluate(hidden, a.ages).front());
                    blocked.write(name, seed, sensor_moves, (f-60)*100, a, "hidden");
                }
            }
        }
        history.append(std::move(scan));
    }
}

void observed(const char *path, const char *dataset, const Eigen::Vector3d &lever, int seed) {
    std::mt19937 rng(seed);
    size_t scored = 0, tail = 0, tail_mid = 0;
    double tail_expected = 0;
    um::ObservationStreamReader reader(path);
    um::ObservationFrameRecord frame;
    um::CausalVisibility history(5200);
    uint64_t revision = 0;
    int64_t first = 0, last = 0;
    size_t frames = 0, points = 0;
    while (reader.read_next(frame)) {
        if (!frames || frame.calibration_revision != revision || frame.stamp_ns-last > 500'000'000) {
            history.reset();
            first = frame.stamp_ns;
            revision = frame.calibration_revision;
        }
        if (frames && frame.stamp_ns <= last) throw std::runtime_error("扫描时戳非单调");
        last = frame.stamp_ns;
        ++frames;
        Scan scan;
        scan.stamp_ns = last;
        scan.origin_W = frame.T_W_I*lever;
        // 全部端点按同一个已给定位姿转回世界系，忽略旧标签、面号、准入与预计算射线。
        for (const auto &point : frame.lidar_points)
            scan.points_W.push_back(frame.T_W_I*point.point_I);
        points += scan.points_W.size();
        if (last-first >= 5'200'000'000LL) {
            Scan probes;
            probes.stamp_ns = last;
            // 每帧一个均匀随机相位，保证同帧不重复，每个位置边际入样概率均为 n/total。
            // 缺省种子 0 沿用原中点采样。六个历史跨度共享本帧同一组下标。
            const size_t total = scan.points_W.size();
            const size_t n = std::min<size_t>(128, total);
            if (n) {
                const size_t phase = seed ? std::uniform_int_distribution<size_t>(0, total-1)(rng)
                                          : total/2;
                for (size_t i = 0; i < n; ++i)
                    probes.points_W.push_back(scan.points_W[(i*total + phase)/n]);
                // 固定观察末尾 16 个索引是否被覆盖，不读取任何动静标签。
                ++scored;
                const size_t width = std::min<size_t>(16, total);
                tail += ((n-1)*total + phase)/n >= total-width;
                tail_mid += ((n-1)*total + total/2)/n >= total-width;
                tail_expected += std::min(1., double(n*width)/total);
            }
            for (const auto &a : arms) {
                Counts count;
                for (const auto &vote : history.evaluate(probes, a.ages)) count.add(vote);
                count.write(dataset, seed, -1, last, a, "observed");
            }
        }
        history.append(std::move(scan));
    }
    std::cerr << "seed=" << seed << " scored=" << scored << " tail16=" << tail
              << " midpoint_tail16=" << tail_mid << " expected_tail16=" << tail_expected << '\n';
    std::cerr << dataset << " frames=" << frames << " points=" << points << '\n';
}
}

#include "texture.hpp"

int main(int argc, char **argv) {
    const bool optical = argc == 2 && std::string(argv[1]) == "texture";
    std::cout << "scenario,seed,sensor_moves,time,arm,part,n,"
              << (optical ? "mismatch,supported,unknown,matched,rejected,missing"
                          : "dynamic,admitted,unknown,hit,free,occluded,missing") << '\n';
    if (optical) {
        for (int seed = 11; seed <= 15; ++seed)
            for (int moves : {0,1})
                for (double speed : {0.,.1})
                    for (const auto *pattern : {"rich","flat","repeat"})
                        texture_probe(seed,moves,speed,pattern);
    } else if (argc == 1) {
        for (int seed = 11; seed <= 15; ++seed)
            for (int moves : {0,1})
                for (const auto &m : motions)
                    for (double wall : {3.18,5.}) {
                        // 远离时会穿过近墙，不生成这个非物理组合。
                        if (m.vz > 0 && wall < 4.) continue;
                        simulate(m,wall,moves,seed);
                    }
    } else if (argc == 6 || argc == 7) {
        const Eigen::Vector3d lever(std::stod(argv[3]),std::stod(argv[4]),std::stod(argv[5]));
        observed(argv[1],argv[2],lever,argc == 7 ? std::stoi(argv[6]) : 0);
    } else {
        std::cerr << "用法：benchmark [texture | stream.umcobs dataset tx ty tz [phase_seed]]\n";
        return 2;
    }
}
