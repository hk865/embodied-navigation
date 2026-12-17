#pragma once

#include "voxel_map.h"
#include "revisit_votes.hpp"
#include <iomanip>
#include <new>

namespace retirement {
using V = Eigen::Vector3d;

struct Surface {
    int id, layer, fit;
    V center, normal, box;
    double half, radius;
    // 仅在原树本帧写入前使用。历史表不持有该地址。
    VoxelOctoTree* node;
};

class History {
    struct Frame {
        VoxelOctoTree* node = nullptr;
        revisit::Counts votes;
        bool witnessed = false;
    };
    struct Run {
        int fit = 0, passes = 0, witnessed = 0;
        double first = 0., last = 0.;
    };
    int mode_ = 0, frame_ = 0;
    std::unordered_map<int, Run> history_;
    std::ofstream log_, events_;
    using Observations = std::unordered_map<int, Frame>;

    // 一条射线可穿过多个旧面。支持必须来自该射线的有限叶面交点。
    void observe(VoxelOctoTree& node, const V& o, const V& d, double range,
                 Observations& seen, std::vector<int>& crossed, bool& supported) const {
        const auto& p = *node.plane_ptr_;
        if (!p.is_plane_) {
            for (auto* child : node.leaves_)
                if (child) observe(*child, o, d, range, seen, crossed, supported);
            return;
        }
        const double a = p.normal_.dot(d);
        if (std::abs(a) < .2) return;
        const double t = p.normal_.dot(p.center_ - o) / a;
        if (!(t >= .4 && t <= 12.)) return;
        const bool hit = std::abs(range - t) <= .10;
        if (!hit && (t > 6. || range - t <= .30)) return;
        const V x = o + t * d;
        for (int j = 0; j < 3; ++j)
            if (std::abs(x[j] - node.voxel_center_[j]) > 2. * node.quater_length_) return;
        if ((x - p.center_).squaredNorm() > 9. * p.radius_ * p.radius_) return;
        if (hit) supported = true;
        else crossed.push_back(p.id_);
        if (t > 6.) return;
        auto& f = seen[p.id_];
        f.node = &node;
        f.votes.vote(frame_, hit);
    }

    void scan(VoxelMapManager& map, Observations& seen) const {
        const double edge = map.config_setting_.max_voxel_size_;
        const V o = map.state_.rot_end * map.extT_ + map.state_.pos_end;
        std::vector<int> crossed;
        for (const auto& pv : map.pv_list_) {
            const V delta = pv.point_w - o;
            const double range = delta.norm();
            if (!(range > 0.) || !std::isfinite(range)) continue;
            const V d = delta / range;
            bool supported = false;
            crossed.clear();
            // 延伸 10 厘米以覆盖恰在返回点后方、跨格的同面支持。
            const double horizon = range > 12.10 ? 6. : std::min(12., range + .10);
            revisit::intervals(o, d, horizon, edge, [&](const auto& k, double, double) {
                auto it = map.voxel_map_.find(VOXEL_LOCATION(k[0], k[1], k[2]));
                if (it != map.voxel_map_.end())
                    observe(*it->second, o, d, range, seen, crossed, supported);
            });
            if (supported)
                for (int id : crossed) seen.at(id).witnessed = true;
        }
    }

    static Surface reset(VoxelOctoTree& node) {
        auto& p = *node.plane_ptr_;
        Surface old{p.id_, node.layer_, p.points_size_, p.center_, p.normal_,
                    Eigen::Map<const V>(node.voxel_center_), 2. * node.quater_length_, p.radius_, &node};
        // 只有真实平面叶可达。原位构造保留两级地址，新支撑由原接口分配新面号。
        p.~VoxelPlane();
        new (node.plane_ptr_) VoxelPlane();
        node.temp_points_.clear();
        node.new_points_ = 0;
        node.octo_state_ = 0;
        node.init_octo_ = false;
        node.update_enable_ = true;
        return old;
    }

public:
    void init(int mode) {
        if (mode < 0 || mode > 2) throw std::invalid_argument("retirement");
        mode_ = mode;
        for (auto* f : {&log_, &events_}) f->exceptions(std::ios::badbit | std::ios::failbit);
        log_.open("retirement.csv");
        log_ << "frame,stamp,mode,hits,mixed,passes,witnessed,eligible,retired,frozen,refit,tracked,ms\n"
             << std::setprecision(17);
        events_.open("retired.csv");
        events_ << "frame,stamp,id,layer,fit,x,y,z,passes,witnessed,delay_s,frozen\n"
                << std::setprecision(17);
    }

    std::vector<Surface> commit(VoxelMapManager& map, double stamp) {
        const double start = omp_get_wtime();
        ++frame_;
        Observations seen;
        if (mode_ && frame_ > 1) scan(map, seen);
        // 超时、滑出局部图的对象不保留长期记录，更不引用旧树地址。
        for (auto it = history_.begin(); it != history_.end();) {
            if (stamp - it->second.last > 1.) it = history_.erase(it);
            else ++it;
        }
        int hits = 0, mixed = 0, passes = 0, witnessed = 0, eligible = 0, frozen = 0, refit = 0;
        std::vector<Surface> retired;
        for (const auto& item : seen) {
            const int id = item.first;
            const auto& f = item.second;
            if (f.votes.hits) {
                ++hits;
                mixed += f.votes.mixed;
                history_.erase(id);
                continue;
            }
            ++passes;
            witnessed += f.witnessed;
            auto& run = history_[id];
            auto& node = *f.node;
            // 原树每次重拟合都增加拟合点数，冻结后此计数不再变化。
            const int fit = node.plane_ptr_->points_size_;
            if (run.fit != fit) {
                refit += run.passes != 0;
                run = Run{fit, 0, 0, stamp, stamp};
            }
            if (run.passes && stamp <= run.last) continue;
            run.last = stamp;
            ++run.passes;
            run.witnessed += f.witnessed;
            if (run.passes < 3 || stamp - run.first < .2) continue;
            ++eligible;
            if (mode_ == 2 && (!f.witnessed || run.witnessed < 2)) continue;
            const bool was_frozen = !node.update_enable_;
            frozen += was_frozen;
            retired.push_back(reset(node));
            const auto& s = retired.back();
            events_ << frame_ << ',' << stamp << ',' << id << ',' << s.layer << ',' << fit << ','
                    << s.center.x() << ',' << s.center.y() << ',' << s.center.z() << ','
                    << run.passes << ',' << run.witnessed << ',' << stamp - run.first << ','
                    << was_frozen << '\n';
            history_.erase(id);
        }
        const double ms = (omp_get_wtime() - start) * 1000.;
        log_ << frame_ << ',' << stamp << ',' << mode_ << ',' << hits << ',' << mixed << ','
             << passes << ',' << witnessed << ',' << eligible << ',' << retired.size() << ','
             << frozen << ',' << refit << ',' << history_.size() << ',' << ms << '\n';
        return retired;
    }
};
}
