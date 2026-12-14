// 使用真实八叉树拟合已有叶面，在固定点列上单独比较各版分流及叶面清退。
#include "voxel_map.h"
#include <cassert>
#include <iostream>

namespace {
struct Scene {
    const char *name;
    bool frozen;
    double range_after;
    double wall_y;
    bool must_clear;
};

void run(const Scene &s) {
    VoxelMapManager map;
    map.config_setting_.max_voxel_size_ = 0.5;
    map.config_setting_.sigma_num_ = 3;
    map.config_setting_.dept_err_ = 0.02;
    const V3D origin(0.125, 0.125, 0.125);
    VoxelOctoTree leaf(2, 0, 5, 50, 0.0025);
    leaf.quater_length_ = 0.125;
    leaf.layer_init_num_ = {5, 5, 5};
    Eigen::Map<V3D>(leaf.voxel_center_) = V3D(2.25, 0.25, 0.25);
    map.voxel_map_.emplace(VOXEL_LOCATION(4, 0, 0), &leaf);

    // 前景与墙端部可共处同一八叉树根格。两种静态墙只占 y >= 0.15 的部分。
    const int rows = s.frozen ? 13 : 3;
    const double center = s.wall_y > 0 ? s.wall_y : 0.125;
    const double half = s.wall_y == 0.22 ? 0.07 : 0.035;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < 5; ++j) {
            pointWithVar p;
            p.point_w = {2.125, center + half * (2. * j / 4 - 1),
                         0.125 + 0.018 * (2. * i / (rows - 1) - 1)};
            p.var = M3D::Identity() * 0.0004;
            leaf.temp_points_.push_back(p);
        }
    }
    leaf.init_octo_tree();
    assert(leaf.plane_ptr_->is_plane_ && leaf.update_enable_ != s.frozen);
    const int support = leaf.plane_ptr_->points_size_;

    // 六次命中建立旧体素，此后连续二十帧观测。保持预置叶的支撑数不变。
    int first_cell = 0, first_leaf = 0;
    for (int t = -5; t <= 20; ++t) {
        map.pv_list_.clear();
        const auto patch = [&](double x, double y) {
            for (int i = 0; i < 24; ++i) {
                auto &p = map.pv_list_.emplace_back();
                p.point_w = {x, y + 0.004 * (i % 6 - 2.5), 0.125 + 0.004 * (i / 6 - 1.5)};
            }
        };
        patch(t <= 0 ? 2.125 : s.range_after, 0.125);
        if (s.wall_y > 0) patch(2.125, 0.278);
        map.SeparateDynamicAndStaticPoints(origin, 100000000LL * (t + 6));
        if (t <= 0) assert(leaf.plane_ptr_->is_plane_);
        if (!first_cell && map.retired_cells_) first_cell = t;
        if (!first_leaf && !leaf.plane_ptr_->is_plane_) first_leaf = t;
    }
    std::cout << s.name << ',' << support << ',' << s.must_clear << ',' << first_cell << ','
              << first_leaf << ',' << (s.must_clear == (first_leaf != 0)) << '\n';
}
} // namespace

int main() {
    std::cout << "scene,support,should_clear,first_cell,first_leaf,correct\n";
    run({"distant_sparse", false, 5.125, 0., true});
    run({"distant_frozen", true, 5.125, 0., true});
    run({"close_sparse", false, 2.375, 0., true});
    run({"close_frozen", true, 2.375, 0., true});
    run({"adjacent_wall", false, 5.125, 0.29, false});
    run({"supported_edge", false, 5.125, 0.22, false});
    run({"occluded", false, 1.125, 0., false});
}
