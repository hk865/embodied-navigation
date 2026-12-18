#include "LIVMapper.h"
#include "retirement.hpp"
#include <algorithm>
#include <cmath>

namespace joint_frontend {
namespace {
using Vector = Eigen::Vector3d;
using Nodes = std::vector<VoxelOctoTree*>;

void visit(VoxelOctoTree& node, const Vector& origin, Nodes& visible) {
    const auto& plane = *node.plane_ptr_;
    if (!plane.is_plane_) {
        for (auto* child: node.leaves_)
            if (child) visit(*child,origin,visible);
        return;
    }
    const Vector v = plane.center_-origin;
    const double d = v.norm();
    if (d>.5 && d<=6. && std::abs(v.dot(plane.normal_))>.25*d) visible.push_back(&node);
}

void invalidate(VoxelOctoTree& node) {
    // 仅终端平面叶可触发。保留节点、尺寸与阈值，让下批观测走原初始化。
    VoxelPlane fresh;
    fresh.x_normal_.setZero();
    fresh.y_normal_.setZero();
    *node.plane_ptr_ = fresh;
    node.temp_points_.clear();
    node.init_octo_ = false;
    node.update_enable_ = true;
    node.new_points_ = 0;
    node.octo_state_ = 0;
}
} // namespace

RetirementStats Retirement::sweep(VoxelMapManager& map, const Vector& origin, double stamp,
                                  const std::vector<Vector>& returns) {
    RetirementStats stats;
    Nodes nodes;
    const double h = map.config_setting_.max_voxel_size_;
    const auto g = (origin/h).array().floor().cast<int>().eval();
    const int n = int(std::ceil(6./h));
    for (int x=g[0]-n; x<=g[0]+n; ++x)
        for (int y=g[1]-n; y<=g[1]+n; ++y)
            for (int z=g[2]-n; z<=g[2]+n; ++z) {
                auto it = map.voxel_map_.find(VOXEL_LOCATION(x,y,z));
                if (it!=map.voxel_map_.end()) visit(*it->second,origin,nodes);
            }
    std::vector<Vector> probes;
    probes.reserve(nodes.size()*3);
    for (const auto* node: nodes) {
        const auto& p = *node->plane_ptr_;
        // 对称探针限定在本叶盒内，防止用邻面反证当前面。
        double half = p.radius_;
        for (int k=0; k<3; ++k) {
            const double room = 2*node->quater_length_-std::abs(p.center_[k]-node->voxel_center_[k]);
            if (std::abs(p.x_normal_[k])>1e-8)
                half = std::min(half,std::max(0.,room)/std::abs(p.x_normal_[k]));
        }
        probes.push_back(p.center_);
        probes.push_back(p.center_+.9*half*p.x_normal_);
        probes.push_back(p.center_-.9*half*p.x_normal_);
    }
    // 只让本次测量进入验证器。不同帧单独投票，不能重复累计历史缓冲。
    livo_revisit::Gate latest;
    latest.commit(stamp,origin,returns);
    const auto evidence = latest.classify(origin,probes);
    stats.probed = int(nodes.size());
    for (size_t i=0; i<nodes.size(); ++i) {
        auto& node = *nodes[i];
        const auto& p = *node.plane_ptr_;
        const auto* q = node.voxel_center_;
        std::array<double,3> location{q[0],q[1],q[2]};
        stats.rebuilt += cleared_.erase(location);
        const int id = p.id_;
        auto& votes = ledger_[id];
        if (!votes.update(p.center_,stamp,&evidence[3*i])) continue;
        ++stats.changed;
        stats.frozen += !node.update_enable_;
        invalidate(node);
        ledger_.erase(id);
        cleared_[location] = stamp;
    }
    for (auto it=ledger_.begin(); it!=ledger_.end();) {
        if (!it->second.votes || stamp-it->second.first>2.) it=ledger_.erase(it);
        else ++it;
    }
    for (auto it=cleared_.begin(); it!=cleared_.end();) {
        if (stamp-it->second>10.) it=cleared_.erase(it);
        else ++it;
    }
    return stats;
}
} // namespace joint_frontend
