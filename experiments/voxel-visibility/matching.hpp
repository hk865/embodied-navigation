#pragma once
#include "voxel_map.h"
#include "ray_scene.hpp"

// 固定传感器位姿，仅运行真实前端的关联、分流与八叉树更新。
// 前景标签只在关联结果返回后按输入下标计数。
namespace plane_probe {
using namespace ray_scene;
struct Counts {
    size_t moving = 0, background = 0, moving_matches = 0, static_matches = 0;
    size_t ghosts = 0, other_planes = 0;
};

template<class Visit>
void inspect(const VoxelOctoTree &node, Counts &stats, Visit &visit) {
    const auto &plane = *node.plane_ptr_;
    if (plane.is_plane_) {
        // 平板扫过的空间远离地面、立柱和背墙，包含注入的 3.5 厘米位姿偏差。
        const Vec &p = plane.center_;
        const bool ghost = std::abs(p.x() - panel_x) < 0.05 &&
                           p.z() > -1. && p.z() < 0.75 && std::abs(plane.normal_.x()) > 0.9;
        if (ghost) ++stats.ghosts;
        else ++stats.other_planes;
        visit(node, ghost);
        return;
    }
    for (auto *child : node.leaves_) if (child) inspect(*child, stats, visit);
}

template<class Visit>
void test(const Scene &scene, int seed, Counts &stats, Visit visit) {
    VoxelMapManager map;
    auto &cfg = map.config_setting_;
    cfg.max_voxel_size_ = 0.5;
    cfg.sigma_num_ = 3;
    cfg.dept_err_ = 0.02;
    cfg.planner_threshold_ = 0.0025;
    cfg.max_layer_ = 2;
    cfg.max_points_num_ = 50;
    cfg.layer_init_num_ = {5,5,5,5,5};
    generate(scene, holdout, seed, [&](int k, double, const Vec &origin, const Cloud &points,
                                       const std::vector<int> &labels, const Cells &) {
        auto &scan = map.pv_list_;
        scan.resize(points.size());
        for (size_t i=0; i<scan.size(); ++i) {
            auto &p = scan[i];
            p.point_w = points[i];
            p.point_b = p.point_i = points[i] - origin;
            p.body_var = p.var = M3D::Identity() * 0.0004;
        }
        map.BuildResidualListOMP(scan, map.ptpl_list_);
        for (const auto &r : map.ptpl_list_) {
            if (labels.at(r.diag_source_index_) == 0) ++stats.moving_matches;
            else ++stats.static_matches;
        }
        for (const int label : labels) {
            if (label == 0) ++stats.moving;
            else ++stats.background;
        }
        map.SeparateDynamicAndStaticPoints(origin, 100000000LL * (k+1));
        if (map.static_pv_list_.size() >= 20) map.UpdateVoxelMap(map.static_pv_list_);
        map.pending_cleared_rays_.clear();
    });
    for (const auto &[id,node] : map.voxel_map_) {
        inspect(*node, stats, visit);
        delete node;
    }
}
} // namespace plane_probe
