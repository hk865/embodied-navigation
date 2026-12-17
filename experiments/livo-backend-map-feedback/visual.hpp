#pragma once
#include "geometry.hpp"
#include "feature.h"
#include <map>

namespace feedback {
using Coord = std::array<double,3>;
inline Coord xyz(const V3D& p) { return {p.x(), p.y(), p.z()}; }

struct VisualOrigin {
    int frame, index;
};

struct References {
    std::unordered_map<VisualPoint*,VisualOrigin> birth;
    std::vector<std::unique_ptr<VisualPoint>> held;
    int moved = 0, transformed = 0, invalid = 0, unseen = 0;
    double reprojection = 0;

    void observe(VIOManager& v, const std::vector<pointWithVar>& writes) {
        // 原配置关闭光线补点。对每个新点追溯同一帧的唯一写入行，重复坐标保留为歧义。
        std::map<Coord,int> index;
        for (int i=0; i<int(writes.size()); ++i) {
            auto inserted = index.emplace(xyz(writes[i].point_w),i);
            if (!inserted.second) inserted.first->second = -1;
        }
        for (auto& slot : v.feat_map)
            for (auto* p : slot.second->voxel_points) if (!birth.count(p)) {
                auto row = index.find(xyz(p->pos_));
                int i = row == index.end() ? -1 : row->second;
                if (i < 0) ++unseen;
                birth[p] = {v.new_frame_->id_,i};
            }
    }

    void synchronize(VIOManager& v, const V3D& offset) {
        const int current = v.new_frame_->id_;
        std::vector<VisualPoint*> keep;
        for (auto& slot : v.feat_map) {
            for (auto* p : slot.second->voxel_points) {
                auto src = birth.at(p);
                if (src.index < 0) { held.emplace_back(p); continue; }
                if (!p->has_ref_patch_) p->ref_patch = nullptr;
                const bool shift = src.frame < current;
                if (shift) ++moved;
                for (auto it = p->obs_.begin(); it != p->obs_.end();) {
                    auto* f = *it++;
                    // 关联了不同修订的来源不能继续沿用原像素。清掉借用引用，保留同源原图块。
                    if ((f->id_ < current) != shift) {
                        p->deleteFeatureRef(f);
                        ++invalid;
                    } else if (shift) {
                        const V3D old = f->T_f_w_ * p->pos_;
                        f->T_f_w_.translation() -= f->T_f_w_.rotationMatrix() * offset;
                        const V3D updated = f->T_f_w_ * V3D(p->pos_ + offset);
                        reprojection = std::max(reprojection, (updated-old).norm());
                        ++transformed;
                    }
                }
                if (shift) p->pos_ += offset;
                if (p->obs_.empty()) held.emplace_back(p);
                else keep.push_back(p);
            }
            slot.second->voxel_points.clear();
            delete slot.second;
        }
        v.feat_map.clear();
        for (auto* p : keep) v.insertPointIntoVoxelMap(p);
        v.has_ref_patch_cache = false;
    }
};
}
