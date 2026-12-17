#pragma once
// 静止真值激光原点，输入为世界方向与逐扫实测量程。算法进程不接收标签或反事实地图。
#include "surface_retirement.hpp"
#include <iostream>
#include <type_traits>

namespace {
using retirement::V;

// 共用历史实验的匿名空间叶面提取器，由构建脚本从本支源码原样取出。
#include "map_collect.inc"

extern "C" int render_leaves(const float*, int, double, const double*, const double*,
                             int, double, double, float*);

template<class History>
void evaluate(const History& history, bool final, const VoxelMapManager& map, const std::vector<double>& origins,
              const std::vector<double>& directions, std::vector<float>& depth,
              std::ofstream& stats, double stamp) {
    const double edge = map.config_setting_.max_voxel_size_;
    const V center = (map.state_.pos_end / edge).array().floor();
    const int n = std::ceil(9. / edge);
    std::vector<Plane> planes;
    for (const auto& item : map.voxel_map_) {
        const auto& key = item.first;
        if (std::abs(key.x - center.x()) <= n && std::abs(key.y - center.y()) <= n &&
            std::abs(key.z - center.z()) <= n)
            collect(*item.second, planes, map.config_setting_.max_layer_);
    }
    if constexpr (!std::is_same_v<History, retirement::History>) history.append(planes);
    // 精确重复点可产生零半径或非有限几何。只记录并排除无法渲染的非有限叶，原树不动。
    const size_t total = planes.size();
    planes.erase(std::remove_if(planes.begin(), planes.end(), [](const auto& p) {
        return !std::all_of(p.begin(), p.end(), [](float x) { return std::isfinite(x); });
    }), planes.end());
    if (render_leaves(planes.empty() ? nullptr : planes[0].data(), planes.size(), edge,
                      origins.data(), directions.data(), depth.size(), .4, 8., depth.data()))
        throw std::runtime_error("leaf extent");
    const int tiny = std::count_if(planes.begin(), planes.end(),
                                   [](const auto& p) { return p[10] < 1e-5f; });
    stats << stamp << ',' << map.pv_list_.size() << ',' << map.voxel_map_.size() << ','
          << total << ',' << total - planes.size() << ',' << tiny << '\n';
    if constexpr (!std::is_same_v<History, retirement::History>)
        if (final) history.inspect(map, origins, directions, planes, depth);
    std::cout.write(reinterpret_cast<const char*>(depth.data()), depth.size() * sizeof(float));
}

template<class T>
void receive(T* ptr, size_t count) {
    std::cin.read(reinterpret_cast<char*>(ptr), count * sizeof(T));
}

template<class History>
void replay(int mode, int count, int scans) {
    VoxelMapManager map{};
    // 与历史清退组相同的原树几何。回波已在世界坐标轴下，无外参偏移或状态误差。
    auto& config = map.config_setting_;
    config.max_voxel_size_ = .5;
    config.max_layer_ = 2;
    config.max_points_num_ = 50;
    config.layer_init_num_ = {5, 5, 5, 5, 5};
    config.planner_threshold_ = .0025;
    config.dept_err_ = .02;
    config.beam_err_ = .05;
    map.extT_.setZero();
    map.extR_.setIdentity();
    map.state_.rot_end.setIdentity();
    map.state_.cov.setZero();
    receive(map.state_.pos_end.data(), 3);
    std::vector<double> directions(3 * count), origins(3 * count);
    std::vector<float> measured(3 * count), range(count), depth(count);
    receive(directions.data(), directions.size());
    for (int i = 0; i < count; ++i)
        Eigen::Map<V>(origins.data() + 3 * i) = map.state_.pos_end;
    History history;
    history.init(mode);
    std::ofstream stats;
    stats.exceptions(std::ios::badbit | std::ios::failbit);
    stats.open("updates.csv");
    stats << "stamp,returns,roots,near_planes,nonfinite,tiny\n" << std::setprecision(17);
    for (int frame = 0; frame < scans; ++frame) {
        double stamp;
        receive(&stamp, 1);
        receive(range.data(), count);
        receive(measured.data(), measured.size());
        map.pv_list_.clear();
        for (int i = 0; i < count; ++i) {
            if (!std::isfinite(range[i]) || range[i] <= 0.) continue;
            auto& pv = map.pv_list_.emplace_back();
            pv.point_b = Eigen::Map<const Eigen::Vector3f>(measured.data() + 3 * i).cast<double>() * range[i];
            pv.point_w = map.state_.pos_end + pv.point_b;
            // 原函数对水平束可能调整传入的 z，仅对副本计算协方差。
            V copy = pv.point_b;
            calcBodyCov(copy, config.dept_err_, config.beam_err_, pv.var);
        }
        if constexpr (std::is_same_v<History, retirement::History>) history.commit(map, stamp);
        else history.commit(map, stamp, range);
        map.UpdateVoxelMap(map.pv_list_);
        evaluate(history, frame + 1 == scans, map, origins, directions, depth, stats, stamp);
    }
    for (const auto& item : map.voxel_map_) delete item.second;
}
}

template<class History>
int map_driver(int argc, char** argv) {
    try {
        if (argc != 4) throw std::invalid_argument("mode rays scans");
        std::cin.exceptions(std::ios::badbit | std::ios::failbit);
        std::cout.exceptions(std::ios::badbit | std::ios::failbit);
        replay<History>(std::stoi(argv[1]), std::stoi(argv[2]), std::stoi(argv[3]));
        std::cout.flush();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
