#pragma once

#include "voxel_map.h"
#include "revisit_votes.hpp"
#include <fstream>
#include <iomanip>

namespace revisit {
using V = Eigen::Vector3d;
struct Face {
    Counts votes;
    VOXEL_LOCATION root{0,0,0};
    int layer = 0;
};

class History {
    int mode_ = 0, frame_ = 0;
    std::unordered_map<VOXEL_LOCATION, Counts> cells_;
    std::unordered_map<int, Face> faces_;
    std::ofstream log_;
    // 直接保留末轮匹配行在参与求解时看到的历史直方图，事后按 N 分箱。
    std::array<std::unordered_map<uint64_t,uint64_t>, 2> frequency_;
    void sample(int source, const Counts& c) {
        ++frequency_[source][(uint64_t(c.hits) << 32) | uint32_t(c.passes)];
    }
    using Match = PointToPlane;

    static VOXEL_LOCATION key(const Match& p) {
        return {p.match_root_[0], p.match_root_[1], p.match_root_[2]};
    }

    // 平面所在叶的有限足迹。遮挡、掠射、无交点和未决间隔均不投票。
    void observe(const VoxelOctoTree& node, const VOXEL_LOCATION& root, const V& o,
                 const V& d, double range) {
        const auto& p = *node.plane_ptr_;
        if (!p.is_plane_) {
            for (auto* child : node.leaves_)
                if (child) observe(*child, root, o, d, range);
            return;
        }
        const double cosine = p.normal_.dot(d);
        if (std::abs(cosine) < .2) return;
        const double t = p.normal_.dot(p.center_ - o) / cosine;
        if (t <= 0) return;
        const int kind = outcome(range - t);
        if (kind == 0) return;
        const V cross = o + t * d;
        for (int j = 0; j < 3; ++j)
            if (std::abs(cross[j] - node.voxel_center_[j]) > 2. * node.quater_length_) return;
        if ((cross - p.center_).squaredNorm() > 9. * p.radius_ * p.radius_) return;
        auto& f = faces_[p.id_];
        f.root = root;
        f.layer = node.layer_;
        f.votes.vote(frame_, kind == 1);
    }

    void scan(const VoxelMapManager& map) {
        const double h = map.config_setting_.max_voxel_size_;
        const V origin = map.state_.rot_end * map.extT_ + map.state_.pos_end;
        for (const auto& pv : map.pv_list_) {
            const V& end = pv.point_w;
            const V offset = end - origin;
            const double z = offset.norm();
            if (!(z > 0.) || !std::isfinite(z)) continue;
            const V direction = offset / z;
            const VOXEL_LOCATION dest(root_index(end.x(),h),root_index(end.y(),h),
                                      root_index(end.z(),h));
            cells_[dest].vote(frame_, true);
            intervals(origin, direction, z, h, [&](const auto& k, double start, double finish) {
                const VOXEL_LOCATION cell(k[0], k[1], k[2]);
                if (finish - start >= .05 && z - finish > .15)
                    cells_[cell].vote(frame_, false);
                if (frame_ == 1) return;
                const auto it = map.voxel_map_.find(cell);
                if (it != map.voxel_map_.end()) observe(*it->second, cell, origin, direction, z);
            });
        }
    }

public:
    template<class Node>
    void init(Node& node) {
        mode_ = node.template declare_parameter<int>("experiment.revisit_weight", 0);
        if (mode_ < 0 || mode_ > 4) throw std::invalid_argument("experiment.revisit_weight");
        log_.exceptions(std::ios::badbit | std::ios::failbit);
        log_.open("revisit.csv");
        log_ << "frame,stamp,mode,rows,cell_seen,plane_seen,cell_down,plane_down,"
                "used_down,weight_sum,cell_wsum,plane_wsum,cells,planes,scan_ms\n";
        log_ << std::setprecision(17);
    }

    // 求解期间包含所有重关联迭代，始终只读上一帧的统计。
    double lookup(const Match& p, int mode) const {
        if (mode == 1 || mode == 3) {
            const auto it = cells_.find(key(p));
            if (it == cells_.end()) return mode == 3 ? .75 : 1.;
            return mode == 3 ? it->second.joint() : it->second.weight();
        }
        if (mode == 2 || mode == 4) {
            const auto it = faces_.find(p.match_plane_);
            if (it == faces_.end()) return mode == 4 ? .75 : 1.;
            return mode == 4 ? it->second.votes.joint() : it->second.votes.weight();
        }
        return 1.;
    }
    double scale(const Match& p) const { return lookup(p, mode_); }

    // 此时原有激光更新已经结束，当前测量尚未写入八叉树。
    void commit(const VoxelMapManager& map, double stamp) {
        ++frame_;
        int cs = 0, ps = 0, cd = 0, pd = 0, used = 0;
        double sum = 0., cells = 0., planes = 0.;
        for (const auto& p : map.ptpl_list_) {
            if (p.match_plane_ < 0) throw std::runtime_error("missing plane identity");
            auto& c = cells_[key(p)];
            auto& f = faces_[p.match_plane_];
            f.layer = p.layer_;
            f.root = key(p);
            cs += c.last != 0;
            ps += f.votes.last != 0;
            cd += c.passes != 0;
            pd += f.votes.passes != 0;
            const double w = scale(p);
            used += w < 1.;
            sum += w;
            cells += c.weight();
            planes += f.votes.weight();
            sample(0, c);
            sample(1, f.votes);
            c.match(frame_);
            f.votes.match(frame_);
        }
        const double start = omp_get_wtime();
        scan(map);
        const double ms = (omp_get_wtime() - start) * 1000;
        log_ << frame_ << ',' << stamp << ',' << mode_ << ',' << map.ptpl_list_.size()
             << ',' << cs << ',' << ps << ',' << cd << ',' << pd << ',' << used << ','
             << sum << ',' << cells << ',' << planes << ',' << cells_.size() << ','
             << faces_.size() << ',' << ms << '\n';
    }

    void save() const {
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open("frequencies.csv");
        out << "source,hits,passes,rows\n";
        for (int i = 0; i < 2; ++i)
            for (const auto& item : frequency_[i])
                out << i << ',' << (item.first >> 32) << ',' << uint32_t(item.first)
                    << ',' << item.second << '\n';
        out.close();
        out.open("objects.csv");
        out << "x,y,z,plane,layer,hits,passes,mixed,match_frames,match_rows,last_vote,last_match\n";
        auto write = [&](const VOXEL_LOCATION& k, int id, int layer, const Counts& c) {
            out << k.x << ',' << k.y << ',' << k.z << ',' << id << ',' << layer << ','
                << c.hits << ',' << c.passes << ',' << c.mixed << ',' << c.matched << ','
                << c.rows << ',' << c.last << ',' << c.last_match << '\n';
        };
        for (const auto& item : cells_) write(item.first, -1, -1, item.second);
        for (const auto& item : faces_)
            write(item.second.root, item.first, item.second.layer, item.second.votes);
    }
};

// 实验驱动每进程一次串行回放。
inline History& history() {
    static History h;
    return h;
}
}
