#pragma once

#include "surface_retirement.hpp"
#include <deque>

namespace background {
using V = Eigen::Vector3d;
using retirement::Surface;

inline VOXEL_LOCATION key(const V& x, double h) {
    return {revisit::root_index(x.x(), h), revisit::root_index(x.y(), h),
            revisit::root_index(x.z(), h)};
}

// 相对旧面的后方候选。按该点自己被采集时的雷达原点判定，不用当前位姿。
inline bool behind(const Surface& old, const V& origin, const V& end) {
    const V ray = end - origin;
    const double length = ray.norm();
    if (!(length > 0.)) return false;
    const V d = ray / length;
    const double a = old.normal.dot(d);
    if (std::abs(a) < .2) return false;
    const double t = old.normal.dot(old.center - origin) / a;
    if (!(t >= .4 && t <= 6. && length - t > .15 && std::abs((length - t) * a) > .06))
        return false;
    return (origin + t * d - old.box).cwiseAbs().maxCoeff() <= old.half;
}

// 重新按实际树寻址，覆盖清退后新发生的分裂。拟合自检不能代替独立留出评估。
inline int fitted(const VoxelMapManager& map, const V& x) {
    auto it = map.voxel_map_.find(key(x, map.config_setting_.max_voxel_size_));
    if (it == map.voxel_map_.end()) return -1;
    const auto& p = *it->second->find_correspond(x)->plane_ptr_;
    if (!p.is_plane_) return -1;
    const V delta = x - p.center_;
    const double h = p.normal_.dot(delta);
    return std::abs(h) <= .05 && delta.squaredNorm() - h*h <= 9.*p.radius_*p.radius_
        ? p.id_ : -1;
}

struct Selection {
    int candidates = 0, frames = 0, replayed = 0;
    V probe = V::Zero();
    double latest = 0.;
};

class Archive {
    struct Item {
        pointWithVar sample;
        bool replayed = false;
    };
    struct Scan {
        double stamp;
        V origin;
        std::unordered_map<VOXEL_LOCATION, std::vector<Item>> cells;
    };
    std::deque<Scan> scans_;

public:
    void expire(double stamp) {
        while (!scans_.empty() && stamp - scans_.front().stamp > 2.) scans_.pop_front();
    }

    // 仅收录原始写图列表，回填样本从未进入该列表。
    void remember(const VoxelMapManager& map, double stamp) {
        const V o = map.state_.rot_end * map.extT_ + map.state_.pos_end;
        scans_.push_back({stamp, o, {}});
        auto& scan = scans_.back();
        for (const auto& pv : map.pv_list_) {
            if ((pv.point_w - o).squaredNorm() <= 49.) {
                auto& cell = scan.cells[key(pv.point_w, map.config_setting_.max_voxel_size_)];
                cell.push_back({pv, false});
            }
        }
    }

    Selection restore(const VoxelMapManager& map, const Surface& old, bool write) {
        const auto root = key(old.box, map.config_setting_.max_voxel_size_);
        auto* tree = map.voxel_map_.at(root);
        std::vector<Item*> rows;
        Selection s;
        for (auto& scan : scans_) {
            auto it = scan.cells.find(root);
            if (it == scan.cells.end()) continue;
            const size_t start = rows.size();
            for (auto& item : it->second) {
                const V& end = item.sample.point_w;
                if (!item.replayed && tree->find_correspond(end) == old.node &&
                    behind(old, scan.origin, end)) rows.push_back(&item);
            }
            if (rows.size() > start) {
                ++s.frames;
                s.candidates += rows.size() - start;
                s.latest = scan.stamp;
                // 最近一帧过密时也保留此前一帧的一点。
                if (rows.size() - start >= 24 && start)
                    rows.erase(rows.begin() + start, rows.end() - 23);
            }
        }
        if (s.frames < 2) return s;
        s.probe = rows.back()->sample.point_w;
        if (write) {
            const size_t begin = rows.size() > 24 ? rows.size() - 24 : 0;
            for (size_t i = begin; i < rows.size(); ++i) {
                old.node->UpdateOctoTree(rows[i]->sample);
                rows[i]->replayed = true;
                ++s.replayed;
            }
        }
        return s;
    }
};

class History {
    struct Probe { int frame, id; double stamp; V x; };
    std::deque<Probe> probes_;
    retirement::History retirement_;
    Archive archive_;
    int mode_, frame_ = 0, retired_, eligible_, replayed_, formed_;
    double stamp_, elapsed_;
    std::ofstream log_, event_, audit_;

public:
    template<class Node> explicit History(Node& node)
        : mode_(node.template declare_parameter<int>("experiment.recovery", 0)) {
        if (mode_ < 0 || mode_ > 2) throw std::invalid_argument("experiment.recovery");
        retirement_.init(mode_ ? 1 : 0);
        for (auto* f : {&log_, &event_, &audit_}) {
            f->exceptions(std::ios::badbit | std::ios::failbit);
            *f << std::setprecision(17);
        }
        log_.open("maintenance.csv");
        event_.open("background.csv");
        audit_.open("probes.csv");
        log_ << "frame,stamp,mode,retired,eligible,replayed,formed,active,ms\n";
        event_ << "frame,stamp,id,candidates,frames,latest,replayed,plane,x,y,z\n";
        audit_ << "frame,id,dt,plane\n";
    }

    void before(VoxelMapManager& map, double stamp) {
        const double start = omp_get_wtime();
        stamp_ = stamp;
        ++frame_;
        const auto removed = retirement_.commit(map, stamp);
        retired_ = removed.size();
        eligible_ = replayed_ = formed_ = 0;
        archive_.expire(stamp);
        for (const auto& old : removed) {
            const auto s = archive_.restore(map, old, mode_ == 2);
            int plane = -1;
            if (s.frames >= 2) {
                ++eligible_;
                replayed_ += s.replayed;
                plane = fitted(map, s.probe);
                formed_ += plane >= 0;
                probes_.push_back({frame_, old.id, stamp, s.probe});
            }
            event_ << frame_ << ',' << stamp << ',' << old.id << ',' << s.candidates << ','
                   << s.frames << ',' << s.latest << ',' << s.replayed << ',' << plane << ','
                   << s.probe.x() << ',' << s.probe.y() << ',' << s.probe.z() << '\n';
        }
        if (mode_) archive_.remember(map, stamp);
        elapsed_ = omp_get_wtime() - start;
    }

    void after(const VoxelMapManager& map) {
        const double start = omp_get_wtime();
        while (!probes_.empty() && stamp_ - probes_.front().stamp > 1.) probes_.pop_front();
        for (const auto& p : probes_)
            audit_ << p.frame << ',' << p.id << ',' << stamp_ - p.stamp << ','
                   << fitted(map, p.x) << '\n';
        log_ << frame_ << ',' << stamp_ << ',' << mode_ << ',' << retired_ << ',' << eligible_
             << ',' << replayed_ << ',' << formed_ << ',' << probes_.size() << ','
             << 1000. * (elapsed_ + omp_get_wtime() - start) << '\n';
    }
};
}
