#pragma once
// 固定原点的面内撤销与来源重算。每扫只读当前和已到达的真实点。
#include <surface_retirement.hpp>
#include <deque>
#include <sys/resource.h>

namespace local_retirement {
using retirement::Surface;
using retirement::V;
using Leaf = std::array<float, 12>;
using Samples = std::vector<pointWithVar>;

// 同叶寻址沿用 exp/livo-background-recovery 的 key 及原树下钻规则。
inline VOXEL_LOCATION key(const V& x, double h) {
    return {revisit::root_index(x.x(), h), revisit::root_index(x.y(), h),
            revisit::root_index(x.z(), h)};
}

inline int part(const Surface& s, const V& x) {
    return 4 * (x.x() > s.box.x()) + 2 * (x.y() > s.box.y()) + (x.z() > s.box.z());
}

// 与清退相同的几何门。命中或穿空对应交点所在分区，未知、遮挡和无返回均弃权。
inline int evidence(const Surface& s, const V& o, const V& delta, int& cell) {
    double r = delta.norm();
    const V d = delta / r;
    const double a = s.normal.dot(d);
    if (std::abs(a) < .2) return 0;
    const double t = s.normal.dot(s.center - o) / a;
    if (!(t >= .4 && t <= 6.)) return 0;
    const V x = o + t * d;
    if ((x - s.box).cwiseAbs().maxCoeff() > s.half ||
        (x - s.center).squaredNorm() > 9. * s.radius * s.radius) return 0;
    cell = part(s, x);
    if (std::abs(r - t) <= .10) return 1;
    return r - t > .30 ? -1 : 0;
}

struct Sample {
    V delta;
    int slot;
    bool consumed = false;
};
struct Scan {
    int frame;
    double stamp;
    std::vector<Sample> samples;
};
struct Patch {
    Surface old;
    int cell;
    int passes = 0;
    double first = 0., last = 0.;

    bool expire(const V& o, const Samples& points, double stamp) {
        bool pass = false;
        for (const auto& p : points) {
            int which = -1;
            const int state = evidence(old, o, p.point_b, which);
            if (which != cell) continue;
            if (state == 1) {
                passes = 0;
                return false;
            }
            if (state < 0) pass = true;
        }
        if (!pass) return false;
        if (stamp - last > 1.) passes = 0;
        if (!passes) first = stamp;
        ++passes;
        last = stamp;
        return passes >= 3 && stamp - first >= .2;
    }

    Leaf clip() const {
        Leaf p{};
        for (int j = 0; j < 3; ++j) {
            p[j] = old.center[j];
            p[j+3] = old.normal[j];
            p[j+6] = old.box[j] + ((cell & (4 >> j)) ? .5 : -.5) * old.half;
        }
        p[9] = old.half / 2;
        p[10] = old.radius;
        p[11] = old.fit;
        return p;
    }
};

class Maintenance {
    int mode_ = 0, frame_ = 0;
    retirement::History history_;
    std::deque<Scan> scans_;
    std::vector<Patch> patches_;
    std::ofstream retired_, sources_, cost_;

    // 旧面最后三扫的穿空落点只作局部屏蔽。整叶的同代三票条件已经由原算法判定。
    void localize(VoxelMapManager& map, const Surface& s) {
        const V o = map.state_.pos_end;
        auto* root = map.voxel_map_.at(key(s.box, map.config_setting_.max_voxel_size_));
        int crossed = 0, kept = 0;
        for (const auto& scan : scans_) {
            if (scan.frame < frame_ - 2) continue;
            for (const auto& p : scan.samples) {
                int cell;
                if (evidence(s, o, p.delta, cell) < 0) crossed |= 1 << cell;
            }
        }
        std::vector<Sample*> selected;
        for (auto& scan : scans_) {
            if (scan.frame == frame_) break;
            for (auto& p : scan.samples) {
                if (p.consumed) continue;
                const V x = o + p.delta;
                if ((x - s.box).cwiseAbs().maxCoeff() > s.half ||
                    !(key(x, map.config_setting_.max_voxel_size_) == key(s.box, map.config_setting_.max_voxel_size_)) ||
                    root->find_correspond(x) != s.node) continue;
                int cell;
                if (evidence(s, o, p.delta, cell) != 1 || (crossed & (1 << cell)) ||
                    part(s, x) != cell) continue;
                kept |= 1 << cell;
                selected.push_back(&p);
                p.consumed = true;
                sources_ << frame_ << ',' << s.id << ',' << cell << ',' << scan.frame << ',' << p.slot << '\n';
            }
        }
        if (mode_ == 2) {
            for (int cell = 0; cell < 8; ++cell) {
                if (!(kept & (1 << cell))) continue;
                Patch patch{s, cell};
                patch.old.node = nullptr;
                patches_.push_back(patch);
            }
        } else {
            for (const Sample* p : selected) {
                pointWithVar pv;
                pv.point_b = p->delta;
                pv.point_w = o + p->delta;
                V copy = pv.point_b;
                const auto& config = map.config_setting_;
                calcBodyCov(copy, config.dept_err_, config.beam_err_, pv.var);
                s.node->UpdateOctoTree(pv);
            }
        }
        retired_ << ',' << crossed << ',' << kept << ',' << selected.size() << ','
                 << int(s.node->plane_ptr_->is_plane_);
    }

protected:
    std::vector<V> recent_;
    std::vector<int> last_;

public:
    void init(int mode) {
        if (mode < 0 || mode > 3) throw std::invalid_argument("local mode");
        mode_ = mode;
        history_.init(mode ? 1 : 0);
        for (auto* f : {&retired_, &sources_, &cost_}) {
            f->exceptions(std::ios::badbit | std::ios::failbit);
            *f << std::setprecision(17);
        }
        retired_.open("planes.csv");
        retired_ << "frame,id,fit,x,y,z,nx,ny,nz,bx,by,bz,half,radius,crossed,kept,count,refit\n";
        sources_.open("sources.csv");
        sources_ << "frame,id,cell,source_frame,slot\n";
        cost_.open("cost.csv");
        cost_ << "frame,patches,expired,ms,rss_kib\n";
    }

    void commit(VoxelMapManager& map, double stamp, const std::vector<float>& range) {
        ++frame_;
        const auto& samples = map.pv_list_;
        // 留出末扫前的最后一次有效返回只供末态诊断。
        recent_.resize(range.size(), V::Zero());
        last_.resize(range.size());
        const double start = omp_get_wtime();
        const auto removed = history_.commit(map, stamp);
        int expired = 0;
        if (mode_ >= 2) {
            while (!scans_.empty() && stamp - scans_.front().stamp > 2.) scans_.pop_front();
            scans_.push_back({frame_, stamp, {}});
            scans_.back().samples.reserve(samples.size());
            int k = 0;
            for (int i = 0; i < int(range.size()); ++i) {
                if (!std::isfinite(range[i]) || range[i] <= 0.) continue;
                scans_.back().samples.push_back({samples[k++].point_b, i});
            }
            auto end = std::remove_if(patches_.begin(), patches_.end(), [&](Patch& p) {
                return p.expire(map.state_.pos_end, samples, stamp);
            });
            expired = patches_.end() - end;
            patches_.erase(end, patches_.end());
        }
        for (const auto& s : removed) {
            retired_ << frame_ << ',' << s.id << ',' << s.fit;
            for (const auto& v : {s.center, s.normal, s.box})
                retired_ << ',' << v.x() << ',' << v.y() << ',' << v.z();
            retired_ << ',' << s.half << ',' << s.radius;
            if (mode_ >= 2) localize(map, s);
            else retired_ << ",0,0,0,0";
            retired_ << '\n';
        }
        const double ms = 1000. * (omp_get_wtime() - start);
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        cost_ << frame_ << ',' << patches_.size() << ',' << expired << ',' << ms << ',' << usage.ru_maxrss << '\n';
        int k = 0;
        for (int i = 0; i < int(range.size()); ++i) {
            if (!std::isfinite(range[i]) || range[i] <= 0.) continue;
            recent_[i] = samples[k++].point_b;
            last_[i] = frame_;
        }
    }

    void append(std::vector<Leaf>& planes) const {
        for (const auto& p : patches_) planes.push_back(p.clip());
    }
};
}
