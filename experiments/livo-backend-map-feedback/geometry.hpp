#pragma once
#include "LIVMapper.h"
#include "value_trace.hpp"
#include <unordered_set>

// 只缓存首个建图输入和实际写入的坐标、协方差。在到达的事件处调用原生建树和更新。
namespace feedback {
using livo_value::Digest;
using Root = VoxelOctoTree;
using Index = decltype(VoxelMapManager::voxel_map_);
using Keys = std::unordered_set<VOXEL_LOCATION>;

struct Tree : VoxelMapManager {
    ~Tree() {
        for (auto& entry : voxel_map_) delete entry.second;
    }
};

struct Write {
    V3D x;
    M3D cov;
};

struct History {
    StatesGroup seed;
    PointCloudXYZI::Ptr body, world;
    std::vector<std::vector<Write>> batches;

    void remember(LIVMapper& mapper, const StatesGroup& initial) {
        if (batches.empty()) {
            seed = initial;
            body = mapper.feats_down_body->makeShared();
            world = mapper.feats_down_world->makeShared();
        }
        auto& batch = batches.emplace_back();
        batch.reserve(mapper._pv_list.size());
        for (const auto& p : mapper._pv_list) batch.push_back({p.point_w, p.var});
    }

    // 首帧同时有建树和普通写入，不能漏掉其中任何一项。最后一帧保留原坐标。
    void rebuild(Tree& out, const VoxelMapManager& src, double shift) const {
        out.config_setting_ = src.config_setting_;
        out.extR_ = src.extR_;
        out.extT_ = src.extT_;
        out.state_ = seed;
        out.feats_down_body_ = body;
        out.feats_down_world_ = world->makeShared();
        for (auto& p : *out.feats_down_world_) p.y += shift;
        out.BuildVoxelMap();
        for (const auto& batch : batches) {
            std::vector<pointWithVar> raw(batch.size());
            for (size_t i=0; i<batch.size(); ++i) {
                raw[i].point_w = batch[i].x;
                if (&batch != &batches.back()) raw[i].point_w.y() += shift;
                raw[i].var = batch[i].cov;
            }
            out.UpdateVoxelMap(raw);
        }
    }
};

// 对照查询几何、层级、冻结状态和未来更新所依赖的有序支撑。分配流水号不作为物理身份。
inline void describe(Digest& d, const Root* tree) {
    d.add(tree != nullptr);
    if (!tree) return;
    const auto& plane = *tree->plane_ptr_;
    for (double value : tree->voxel_center_) d.add(value);
    d.add(tree->layer_); d.add(tree->quater_length_); d.add(tree->new_points_);
    d.add(tree->init_octo_); d.add(tree->update_enable_); d.add(tree->octo_state_);
    d.add(plane.is_plane_); d.add(plane.points_size_);
    d.matrix(plane.center_); d.matrix(plane.normal_); d.matrix(plane.plane_var_);
    d.add(plane.radius_); d.add(plane.d_);
    d.add(tree->temp_points_.size());
    for (const auto& p : tree->temp_points_) { d.matrix(p.point_w); d.matrix(p.var); }
    for (auto* child : tree->leaves_) describe(d, child);
}

inline Keys differences(const Index& a, const Index& b) {
    Keys result;
    for (const auto& [k, item] : a) {
        auto it = b.find(k);
        if (it == b.end()) { result.insert(k); continue; }
        Digest left, right;
        describe(left,item);
        describe(right,it->second);
        if (left.hash != right.hash) result.insert(k);
    }
    for (const auto& item : b) if (!a.count(item.first)) result.insert(item.first);
    return result;
}

// 单线程停在帧间，暂存完整索引后替换，旧树交给临时对象析构。
inline void publish(Index& live, Index& next, const Keys& changed) {
    for (const auto& key : changed) {
        if (live.count(key) && next.count(key)) std::swap(live.at(key), next.at(key));
        else if (live.count(key)) next.insert(live.extract(key));
        else live.insert(next.extract(key));
    }
}

#include "snapshot.inc"
}
