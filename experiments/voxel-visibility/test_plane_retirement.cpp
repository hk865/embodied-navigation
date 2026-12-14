#include "plane_retirement.hpp"
#include <cassert>
#include <iostream>

using namespace embodied_navigation::live_frontend::plane_retirement;

namespace {
const V3D center(2.125, 0.125, 0.125);

void plane(VoxelOctoTree &node, const V3D &position) {
    node.init_octo_ = true;
    node.update_enable_ = false;
    node.temp_points_.resize(2);
    node.new_points_ = 2;
    node.layer_init_num_ = {5, 5};
    auto &p = *node.plane_ptr_;
    p.center_ = position;
    p.normal_ = V3D::UnitX();
    p.x_normal_ = V3D::UnitY();
    p.y_normal_ = V3D::UnitZ();
    p.max_eigen_value_ = 0.0025;
    p.mid_eigen_value_ = 0.0004;
    p.min_eigen_value_ = 0.0001;
    p.points_size_ = 70;
    p.is_plane_ = p.is_init_ = true;
}

RetiredSurfaceEvidence event() {
    ClearedRayEvidence ray;
    ray.scan_id = 10;
    ray.origin_W = {0.125, 0.125, 0.125};
    ray.ray_hit_W = {5.125, 0.125, 0.125};
    ray.voxel_center_W = center;
    RetiredSurfaceEvidence e;
    e.first = ray;
    e.last = ray;
    e.last.scan_id = 12;
    e.voxel_size_m = 0.25;
    return e;
}
} // namespace

int main() {
    VoxelMapManager map;
    map.config_setting_.max_voxel_size_ = 0.5;
    map.config_setting_.sigma_num_ = 3;
    map.config_setting_.dept_err_ = 0.02;
    VoxelOctoTree node(1, 0, 5, 50, 0.01);
    node.quater_length_ = 0.125;
    Eigen::Map<V3D>(node.voxel_center_) = V3D(2.25, 0.25, 0.25);
    map.voxel_map_.emplace(VOXEL_LOCATION(4, 0, 0), &node);
    plane(node, center);
    auto same = event();
    same.last.scan_id = same.first.scan_id;
    auto stale = event();
    ++stale.last.calibration_revision;
    auto invalid = event();
    invalid.first.pose_valid = false;
    auto blocked = event();
    blocked.first.ray_hit_W.x() = 2.;
    auto beyond = event();
    beyond.first.ray_hit_W.z() += 0.25;
    auto near = event();
    near.last.ray_hit_W.x() = 2.15;
    for (const auto &e : {same, stale, invalid, blocked, beyond, near}) {
        assert(retire(map, {e}, {}) == 0);
    }
    // 同一根格的邻接动态格仍有同面命中，保留整面。
    assert(retire(map, {event()}, {{2.13, 0.255, 0.125}}) == 0);
    assert(node.plane_ptr_->is_plane_ && node.temp_points_.size() == 2);
    // 同根格后方的另一块平面不应阻止清理。重启后的叶仅接受新样本。
    auto *pointer = node.plane_ptr_;
    assert(retire(map, {event()}, {{2.4, 0.125, 0.125}}) == 1);
    assert(pointer == node.plane_ptr_ && !pointer->is_plane_ && !pointer->is_init_);
    assert(node.temp_points_.empty() && !node.init_octo_ && node.update_enable_);
    for (int i = 0; i < 6; ++i) {
        pointWithVar point;
        point.point_w = {2.4, 0.05 + (i % 3) * 0.05, 0.05 + (i / 3) * 0.06};
        point.var = M3D::Identity() * 0.0004;
        node.UpdateOctoTree(point);
    }
    assert(pointer->is_plane_ && pointer->points_size_ == 6);
    assert(std::abs(pointer->center_.x() - 2.4) < 1e-9);
    assert(retire(map, {event()}, {}) == 0);
    // 走完整前端分流路径，穿空第二帧处于争议期，第三帧方可清退已验证面。
    // 同一根格上另一块被持续观测的静态面必须保留。
    pointer->is_plane_ = false;
    node.octo_state_ = 1;
    for (int child : {0, 4}) {
        auto *leaf = node.leaves_[child] = new VoxelOctoTree(1, 1, 5, 50, 0.01);
        leaf->quater_length_ = 0.0625;
        const V3D position = center + V3D(child ? 0.25 : 0, 0, 0);
        Eigen::Map<V3D>(leaf->voxel_center_) = position;
        plane(*leaf, position);
    }
    map.pv_list_.resize(24);
    for (int frame = 1; frame <= 9; ++frame) {
        for (int i = 0; i < 24; ++i) {
            auto &point = map.pv_list_[i].point_w;
            point = center + V3D(frame <= 6 ? 0 : 0.25, 0.005 * (i % 6 - 3), 0.005 * (i / 6 - 2));
        }
        map.SeparateDynamicAndStaticPoints(event().last.origin_W, 100000000LL * frame);
        assert(map.ghost_planes_evicted_ == size_t(frame == 9));
        assert(node.leaves_[0]->plane_ptr_->is_plane_ == (frame < 9));
        assert(node.leaves_[4]->plane_ptr_->is_plane_);
    }
    std::cout << "已验证跨帧、标定、遮挡、支撑、近距、邻格命中、冻结叶清退、重新建面和前端分流\n";
}
