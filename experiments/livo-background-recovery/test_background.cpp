#include "background_recovery.hpp"
#include <cassert>
#include <iostream>

int main() {
    using namespace background;
    VoxelMapManager map;
    map.config_setting_.max_voxel_size_ = .5;
    map.extT_.setZero();
    map.state_.pos_end = V(0, .25, .25);
    map.state_.rot_end.setIdentity();
    VoxelOctoTree node(2, 0, 5, 50, .0025);
    node.quater_length_ = .125;
    node.layer_init_num_ = {5,5,5};
    const V box(1.25,.25,.25);
    for (int i=0; i<3; ++i) node.voxel_center_[i] = box[i];
    map.voxel_map_[key(box,.5)] = &node;
    Surface old{7, 0, 50, V(1.1,.25,.25), V::UnitX(), box, .25, .1, &node};
    const V end(1.4,.25,.25);
    assert(behind(old, map.state_.pos_end, end));
    assert(!behind(old, V(2,.25,.25), end));
    assert(!behind(old, map.state_.pos_end, V(1.2,.25,.25)));
    assert(!behind(old, V(0,4,.25), end));
    assert(!behind(old, V(1.4,.25,.25), end));
    Archive archive;
    for (int i = 0; i < 3; ++i) {
        pointWithVar pv;
        pv.point_w = V(1.4, .18 + .07*i, .2);
        pv.var = .0004 * Eigen::Matrix3d::Identity();
        map.pv_list_.push_back(pv);
    }
    // 多点只有一帧；邻根格和前景样本均不产生可用证据。
    map.pv_list_.emplace_back().point_w = V(1.6,.25,.25);
    map.pv_list_.emplace_back().point_w = V(1.15,.25,.25);
    archive.remember(map, 1.);
    assert(archive.restore(map, old, true).candidates == 3);
    assert(node.temp_points_.empty());
    for (auto& p : map.pv_list_) p.point_w.z() = .3;
    archive.remember(map, 2.);
    auto control = archive.restore(map, old, false);
    assert(control.frames == 2 && control.candidates == 6 && control.replayed == 0);
    assert(fitted(map, end) == -1);
    auto restored = archive.restore(map, old, true);
    assert(restored.replayed == 6 && fitted(map, restored.probe) >= 0);
    assert(fitted(map, V(1.3,.25,.25)) == -1);
    assert(node.temp_points_.size() == 6 && node.plane_ptr_->plane_var_.allFinite());
    assert(archive.restore(map, old, true).candidates == 0);
    archive.remember(map, 3.);
    archive.expire(5.01);
    assert(archive.restore(map, old, true).candidates == 0);
    std::cout << "背景回填单测通过\n";
}
