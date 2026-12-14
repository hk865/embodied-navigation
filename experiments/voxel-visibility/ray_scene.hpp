#pragma once

#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>


namespace ray_scene {
using namespace embodied_navigation::unified_map;
using Vec = Eigen::Vector3d;
using Cloud = std::vector<Vec>;
using Cells = std::unordered_set<VoxelKey, VoxelKeyHash>;
constexpr double side = 0.25, panel_x = 2.125;
const Vec sensor(0.125, 0.125, 0.125);

// 评分另按公开的 25 厘米世界格约定计算索引，不读取过滤器内部状态。
inline VoxelKey key(const Vec &p) {
    auto k = [](double x) { return static_cast<int64_t>(std::floor(x / side)); };
    return {k(p.x()), k(p.y()), k(p.z())};
}

struct Scene {
    const char *name;
    double speed;
    double wall_x = 6.125;
    bool cold = false, pose_error = false, post = false;
};

struct Sample {
    std::array<int,3> seeds;
    double half_width, phase;
};

inline const auto scenes = std::vector<Scene>{
             {"fast",1.6}, {"slow",0.5}, {"creep",0.1}, {"cold",0.5,6.125,true},
             {"near",0.5,2.425}, {"drift",0.5,2.5,false,true},
             {"post",0.5,6.125,false,false,true}};
inline const Sample holdout = Sample{{23,68,101}, 0.23, 0.042};

// 观测先由解析模型产生，标签仅传给离线计数，运行时不读取。
template <class Consume>
void generate(const Scene &scene, const Sample &sample, int seed, Consume consume) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> jitter(-0.012, 0.012), error(-0.009, 0.009);
    const double initial = (scene.cold ? 0.0 : -2.25) + sample.phase;
    const int pre = scene.cold ? 0 : 8;
    const int steps = pre + int(std::ceil((2.25-initial)*10/scene.speed)) + 22;
    for (int k=0; k<steps; ++k) {
        const double y = initial + scene.speed * std::max(0,k-pre) * 0.1;
        const Vec offset = scene.pose_error ? Vec(0.035*std::sin(k*0.9),0.012*std::cos(k),0)
                                            : Vec::Zero();
        Cloud points;
        // 真值 0 为平板，1 为背墙，2 为地面，4 为立柱。多种背景在同格时保留全部类别。
        std::vector<int> truth;
        Cells visible;
        // 每格四束，按投影到前景深度的截面发射。取地面、墙面和移动平板中最近的交点。
        for (int i=-14; i<14; ++i) for (int j=-11; j<9; ++j) {
            const Vec q(panel_x, (i+0.5)*side/2+jitter(rng), (j+0.5)*side/2+jitter(rng));
            const Vec d = q-sensor;
            const double floor_t = d.z()<0 ? (-1.125-sensor.z())/d.z() : 1000.;
            double t = std::min(floor_t, (scene.wall_x-sensor.x())/d.x());
            int source = floor_t == t ? 2 : 1;
            if (scene.post) {
                const double scale = (3.125-sensor.x())/d.x();
                const Vec hit = sensor + d*scale;
                if (hit.y()>=0.216 && hit.y()<0.296 && hit.z()<0.75 && scale<t) {
                    t = scale;
                    source = 4;
                }
            }
            const bool front = t>1 && std::abs(q.y()-y)<sample.half_width && q.z()>=-1. && q.z()<0.75;
            Vec p = sensor + d*(front ? 1.0 : t) + error(rng)*d.normalized() + offset;
            points.push_back(p);
            truth.push_back(front ? 0 : source);
            if (front) {
                if (!(key(p)==key(q))) throw std::logic_error("foreground crossed reference cell");
            } else if (t>1) visible.insert(key(q));
        }
        consume(k, y, sensor + offset, points, truth, visible);
    }
}
} // namespace ray_scene
