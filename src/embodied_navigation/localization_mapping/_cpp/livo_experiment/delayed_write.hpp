#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace delayed_write {

// 取直径为格宽，查询球的包围盒每轴仅跨两格。哈希冲突仅多做距离检查。
template<class Point>
class Neighbors {
    static constexpr double radius = .12;
    std::unordered_multimap<uint32_t, const Point*> bins_;
    static int cell(double v) { return static_cast<int>(std::floor(v/(2*radius))); }
    static uint32_t hash(int x, int y, int z) {
        return (x*73856093u) ^ (y*19349663u) ^ (z*83492791u);
    }

public:
    explicit Neighbors(const std::vector<Point>& frame) {
        bins_.reserve(frame.size());
        for (const auto& p : frame) {
            const auto& q = p.point_w;
            bins_.emplace(hash(cell(q[0]), cell(q[1]), cell(q[2])), &p);
        }
    }
    bool supports(const Point& p) const {
        const auto& q = p.point_w;
        const int x = cell(q[0]-radius), y = cell(q[1]-radius), z = cell(q[2]-radius);
        for (int i = x; i <= x+1; ++i)
            for (int j = y; j <= y+1; ++j)
                for (int k = z; k <= z+1; ++k) {
                    const auto bounds = bins_.equal_range(hash(i,j,k));
                    for (auto it = bounds.first; it != bounds.second; ++it)
                        if ((q-it->second->point_w).squaredNorm() <= radius*radius) return true;
                }
        return false;
    }
};

struct Counts {
    size_t far = 0, stable = 0, queued = 0, expired = 0, released = 0, pending = 0;
    size_t no_support = 0, one_support = 0, early_only = 0;
    std::array<size_t, 11> hit{}, release{};
};

template<class Point>
class Queue {
    struct Candidate {
        Point source;
        int origin, hits;
    };
    std::vector<Candidate> wait_;
    std::vector<Point> commit_;

public:
    template<class Rows>
    const std::vector<Point>& select(int mode, int frame, const std::vector<Point>& points,
                                     const Rows& rows, Counts& c) {
        if (!mode || frame <= 10) return points;
        commit_.clear();
        commit_.reserve(points.size());
        // 先处理此前帧候选。保留来源次序，每次命中至多累加一票。
        if (!wait_.empty()) {
            std::vector<Point> empty;
            const Neighbors<Point> index(mode == 2 ? points : empty);
            size_t kept = 0;
            for (auto& candidate : wait_) {
                const int age = frame - candidate.origin;
                const bool hit = mode == 2 && index.supports(candidate.source);
                if (hit) {
                    ++candidate.hits;
                    ++c.hit[age];
                }
                if (age >= 5 && (mode == 1 || (hit && candidate.hits >= 2))) {
                    commit_.push_back(candidate.source);
                    ++c.release[age];
                } else if (age == 10) {
                    ++c.expired;
                    if (candidate.hits == 0) ++c.no_support;
                    else if (candidate.hits == 1) ++c.one_support;
                    else ++c.early_only;
                } else {
                    if (&wait_[kept] != &candidate) wait_[kept] = candidate;
                    ++kept;
                }
            }
            wait_.resize(kept);
        }
        c.released = commit_.size();
        // 最后一次求解的实际匹配面，按写入时刻的世界坐标复算距离。
        std::vector<bool> stable(points.size(), false);
        for (const auto& row : rows) {
            const size_t i = row.return_index_;
            stable[i] = std::abs(row.normal_.dot(points[i].point_w) + row.d_) <= .03;
        }
        for (size_t i = 0; i < points.size(); ++i) {
            const auto& p = points[i];
            if (p.point_b.squaredNorm() > 36.) ++c.far;
            else if (stable[i]) ++c.stable;
            else {
                wait_.push_back({p,frame,0});
                ++c.queued;
                continue;
            }
            commit_.push_back(p);
        }
        c.pending = wait_.size();
        return commit_;
    }
};

// 仅数实际走到原树追加点的调用，冻结面未接收的点不会计入。
struct Inserts {
    size_t delayed_end = 0, accepted = 0, accepted_delayed = 0;
};
inline thread_local Inserts inserts;

template<class Point>
class Writer {
    using Clock = std::chrono::steady_clock;
    int mode_, frame_ = 0;
    Queue<Point> queue_;
    std::ofstream log_;

public:
    explicit Writer(int mode) : mode_(mode) {
        if (mode < 0 || mode > 2) throw std::invalid_argument("experiment.delayed_write");
        log_.exceptions(std::ios::badbit | std::ios::failbit);
        log_.open("maintenance.csv");
        log_ << "frame,mode,input,matched,far,stable,queued,released,expired,pending,none,once,early,"
             << "submitted,accepted,accepted_delayed,select_ms,tree_ms";
        for (int i = 1; i <= 10; ++i) log_ << ",hit_" << i;
        for (int i = 5; i <= 10; ++i) log_ << ",release_" << i;
        log_ << '\n';
    }
    template<class Manager>
    void update(Manager& manager) {
        const auto begin = Clock::now();
        Counts c;
        const auto& send = queue_.select(mode_, ++frame_, manager.pv_list_, manager.ptpl_list_, c);
        inserts = {c.released,0,0};
        const auto selected = Clock::now();
        manager.UpdateVoxelMap(send);
        const auto end = Clock::now();
        using Ms = std::chrono::duration<double, std::milli>;
        log_ << frame_ << ',' << mode_ << ',' << manager.pv_list_.size() << ','
             << manager.ptpl_list_.size() << ',' << c.far << ',' << c.stable << ',' << c.queued
             << ',' << c.released << ',' << c.expired << ',' << c.pending << ',' << c.no_support
             << ',' << c.one_support << ',' << c.early_only << ',' << send.size() << ','
             << inserts.accepted << ',' << inserts.accepted_delayed << ','
             << Ms(selected-begin).count() << ',' << Ms(end-selected).count();
        for (int i = 1; i <= 10; ++i) log_ << ',' << c.hit[i];
        for (int i = 5; i <= 10; ++i) log_ << ',' << c.release[i];
        log_ << '\n';
    }
};

}  // namespace delayed_write
