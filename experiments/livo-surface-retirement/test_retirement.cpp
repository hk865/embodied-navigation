#include "surface_retirement.hpp"
#include <cassert>
#include <initializer_list>

using retirement::V;

void exercise(int mode) {
    retirement::History history;
    history.init(mode);
    VoxelMapManager map;
    map.config_setting_.max_voxel_size_ = 1.;
    map.state_.rot_end.setIdentity();
    map.state_.pos_end = V(.25, .25, .25);
    map.extT_.setZero();
    VoxelOctoTree root(1, 0, 5, 50, .001), far(1, 0, 5, 50, .001);
    root.leaves_[0] = new VoxelOctoTree(1, 1, 5, 50, .001);
    root.leaves_[1] = new VoxelOctoTree(1, 1, 5, 50, .001);
    auto& leaf = *root.leaves_[0];
    auto attach = [](VoxelOctoTree& node, int id, double x, double z, float quarter) {
        node.voxel_center_[0] = x;
        node.voxel_center_[1] = .25;
        node.voxel_center_[2] = z;
        node.quater_length_ = quarter;
        node.init_octo_ = true;
        node.update_enable_ = false;
        auto& p = *node.plane_ptr_;
        p.id_ = id;
        p.is_init_ = p.is_plane_ = true;
        p.points_size_ = 50;
        p.radius_ = .10;
        p.normal_ = V::UnitX();
        p.center_ = V(x,.25,z);
    };
    attach(leaf, 4, 1.25, .25, .125);
    attach(*root.leaves_[1], 5, 1.25, .75, .125);
    attach(far, 6, 3.50, .25, .25);
    map.voxel_map_[{1,0,0}] = &root;
    map.voxel_map_[{3,0,0}] = &far;
    auto commit = [&](double stamp, std::initializer_list<double> ends) {
        map.pv_list_.clear();
        for (double x : ends) map.pv_list_.emplace_back().point_w = V(x, .25, .25);
        return history.commit(map, stamp);
    };
    // 首帧自建不算。同帧重复束、重复时间戳不能累加，遮挡和不明间隔不投票。
    assert(commit(0., {3.50}).empty());
    assert(commit(.25, {3.50, 3.50, 3.50}).empty());
    assert(commit(.25, {3.50}).empty());
    assert(commit(.5, {.75, 1.45}).empty());
    assert(commit(.75, {3.50}).empty());
    // 计票后遇命中、先命中后遇穿空均保护。同号重拟合及断证都需重新计票。
    assert(commit(1., {3.50, 1.25}).empty());
    assert(commit(1.25, {3.50}).empty());
    assert(commit(1.50, {3.50}).empty());
    assert(commit(1.75, {1.25, 3.50}).empty());
    assert(commit(2., {3.50}).empty());
    assert(commit(2.25, {3.50}).empty());
    leaf.plane_ptr_->points_size_ += 6;
    assert(commit(2.50, {3.50}).empty());
    assert(commit(2.75, {3.50}).empty());
    assert(commit(4., {2.80}).empty());
    assert(commit(4.25, {2.80}).empty());
    auto* address = leaf.plane_ptr_;
    auto old = commit(4.5, {2.80});
    if (mode == 0) {
        assert(old.empty() && leaf.plane_ptr_->is_plane_);
        return;
    }
    if (mode == 2) {
        assert(old.empty());
        assert(commit(4.75, {3.50}).empty());
        assert(commit(5., {2.80}).empty());
        old = commit(5.25, {3.50});
    }
    assert(old.size() == 1 && old[0].id == 4 && old[0].layer == 1 && old[0].fit == 56);
    assert(old[0].node == &leaf && old[0].half == .25 && leaf.plane_ptr_ == address);
    assert(root.leaves_[1]->plane_ptr_->is_plane_ && far.plane_ptr_->is_plane_);
    assert(!leaf.init_octo_ && leaf.update_enable_ && !address->is_plane_ && !address->is_init_);
    // 原生插入接口重新拟合，验证新代能被原树调用方重新查询。
    for (int i = 0; i < 6; ++i) {
        pointWithVar point;
        point.point_w = V(1.25, .2 + .05 * (i % 3), .2 + .1 * (i / 3));
        leaf.UpdateOctoTree(point);
    }
    assert(leaf.plane_ptr_->is_plane_ && leaf.plane_ptr_->id_ != old[0].id);
    assert(commit(5.5, {3.50}).empty());
}

int main() {
    for (int mode : {0, 1, 2}) exercise(mode);
}
