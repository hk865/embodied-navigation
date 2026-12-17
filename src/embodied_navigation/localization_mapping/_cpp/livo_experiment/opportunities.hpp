#pragma once
#include <deque>
#include <fstream>
#include <cmath>
#include <algorithm>

// 仅用于单进程串行重放。每个视点每个角格保留最近量程。
namespace opportunity {
using V = Eigen::Vector3d;
struct View {
    V origin;
    double time;
    static constexpr int n = 192;
    std::vector<float> z;
    View(const V& p, double t):origin(p),time(t),z(6*n*n,0.f) {}
    int index(const V& v) const {
        int a = std::abs(v.x()) > std::abs(v.y()) ? 0 : 1;
        if (std::abs(v.z()) > std::abs(v[a])) a = 2;
        const double scale = (.5*n)/std::abs(v[a]);
        auto slot = [&](int i){return std::min(n-1,std::max(0,int(v[i%3]*scale+.5*n)));};
        return ((2*a+(v[a]<0))*n+slot(a+1))*n+slot(a+2);
    }
    int vote(const V& point) const {
        const V v = point-origin;
        const double r = v.norm();
        if (r < .5 || r > 6.) return 0;
        const float d = z[index(v)];
        if (d == 0.f) return 0;
        return std::abs(d-r) <= .10 ? 1 : (d-r > .30 ? -1 : 0);
    }
};

struct Gate {
    bool match=false, write=false, trial=false;
    double stamp=0., delta=0.;
    int prior=0, last=0, used=0, anchors=0;
    std::deque<View> history;
    std::vector<int> labels;
    std::ofstream log;
    template<class Node> void init(Node& node) {
        match = node.template declare_parameter<bool>("experiment.match",false);
        write = node.template declare_parameter<bool>("experiment.write",false);
        trial = node.template declare_parameter<bool>("experiment.trial",false);
        log.exceptions(std::ios::badbit | std::ios::failbit);
        log.open("decisions.csv");
        log << "time,history,points,initial_free,final_free,anchors,shift_m,candidates,selected,writes\n";
        log.precision(17);
    }
    int label(const V& point) const {
        int score = 0;
        for (auto it=history.rbegin(); it!=history.rend(); ++it) {
            score += it->vote(point);
            if (std::abs(score)==3) return score;
        }
        return 0;
    }
    template<class Scan, class Rows> void select(int iteration,const Scan& scan,Rows& rows) {
        if (iteration==0) {
            while (!history.empty() && stamp-history.front().time > 3.) history.pop_front();
            labels.resize(scan.size());
            for(size_t i=0;i<scan.size();++i) labels[i]=label(scan[i].point_w);
            prior=std::count(labels.begin(),labels.end(),-3);
            anchors=0;
            delta=0.;
            if (trial) {
                // 仅估计辅助分类的平移。偶数行拟合，奇数行检查，正式求解器未被改写。
                Eigen::Matrix3d h = 10.*Eigen::Matrix3d::Identity();
                V b = V::Zero();
                auto valid = [&](const auto& q) {
                    return labels[q.diag_source_index_]==3 && std::abs(q.dis_to_plane_) < .08;
                };
                for (const auto& q:rows) if (valid(q) && q.diag_source_index_%2==0) {
                    h += q.normal_*q.normal_.transpose();
                    b -= q.normal_*q.dis_to_plane_;
                    ++anchors;
                }
                V step = h.ldlt().solve(b);
                if (anchors >= 20 && step.norm() < .08) {
                    double loss=0.;
                    int held=0;
                    for (const auto& q:rows) if (valid(q) && q.diag_source_index_%2) {
                        loss += std::abs(q.dis_to_plane_ + q.normal_.dot(step))-std::abs(q.dis_to_plane_);
                        ++held;
                    }
                    if (held>=20 && loss < 0.) {
                        delta=step.norm();
                        for(size_t i=0;i<scan.size();++i) labels[i]=label(scan[i].point_w+step);
                    }
                }
            }
        }
        last=rows.size();
        if(match) rows.erase(std::remove_if(rows.begin(),rows.end(),
            [&](const auto& q){return labels[q.diag_source_index_]==-3;}),rows.end());
        used=rows.size();
    }
    template<class Manager> void commit(Manager& m) {
        const auto& scan=m.pv_list_;
        if (history.empty() || stamp-history.back().time>=.29) {
            history.emplace_back(m.state_.rot_end*m.extT_+m.state_.pos_end,stamp);
            auto& view=history.back();
            for(const auto& p:scan) {
                const V v=p.point_w-view.origin;
                const double r=v.norm();
                if (r < .5 || r > 12.) continue;
                float& z=view.z[view.index(v)];
                if(z==0.f || z>r) z=r;
            }
        }
        const auto blocked=std::count(labels.begin(),labels.end(),-3);
        if (!write) m.UpdateVoxelMap(scan);
        else {
            std::vector<pointWithVar> allowed;
            allowed.reserve(scan.size());
            for(size_t i=0;i<scan.size();++i) if(labels[i]!=-3) allowed.push_back(scan[i]);
            m.UpdateVoxelMap(allowed);
        }
        log << stamp << ',' << history.size() << ',' << scan.size() << ',' << prior << ','
            << blocked << ',' << anchors << ',' << delta << ',' << last << ',' << used << ','
            << scan.size()-(write ? blocked : 0) << '\n';
    }
};
inline Gate& gate(){static Gate value;return value;}
}
