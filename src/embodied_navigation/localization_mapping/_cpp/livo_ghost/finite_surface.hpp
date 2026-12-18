#pragma once
#include "ghost_graph.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <map>

namespace livo_ghost {
// 三个探针各不超过三条光束，跨探针重复的同方向回波只能计一次。
struct Footprint {
    Vec origin, center, normal, box;
    double half, radius, margin;
    int distinct = 0;
    bool contested = false;
    std::array<Vec,9> rays;

    void add(const Vec& u, double range) {
        const double incidence = normal.dot(u);
        if (std::abs(incidence)<.25) return;
        const double d = normal.dot(center-origin)/incidence;
        if (d<.4 || d>6.) return;
        const Vec point = origin+d*u;
        if ((point-box).cwiseAbs().maxCoeff()>half ||
            (point-center).squaredNorm()>9.*radius*radius) return;
        const double from_center = std::abs(normal.dot((center-origin).normalized()));
        const double m = std::max(.30,margin*from_center/std::abs(incidence));
        // 近回波、同面支持或余量不足都让本次穿空不能生效。
        if (range-d<=m) { contested = true; return; }
        for (int i=0; i<distinct; ++i)
            if ((rays[i]-u).squaredNorm()<=1.e-10) return;
        rays[distinct++] = u;
    }
    bool passed() const { return !contested && distinct>=3; }
};

// 世界格、实际叶半宽和版本信息共同描述一次退役。过期以退役时刻为准，
// 只读重访不会续期。法向符号翻转与切向小位移都允许。
struct Reentry {
    using Key = std::array<double,4>;
    struct Surface { Vec center, normal; double stamp; };
    std::map<Key,Surface> entries;
    std::deque<std::pair<double,Key>> expiry;

    void retire(const Key& box, const Vec& center, const Vec& normal, double stamp) {
        entries[box]={center,normal,stamp};
        expiry.emplace_back(stamp,box);
    }
    bool same(const Key& box, const Vec& center, const Vec& normal) const {
        const auto it=entries.find(box);
        if (it==entries.end()) return false;
        const Vec d=it->second.center-center;
        return d.squaredNorm()<box[3]*box[3] &&
               std::abs(d.dot(normal))<=.10 && std::abs(it->second.normal.dot(normal))>=.90;
    }
    void expire(double time) {
        while (!expiry.empty() && time-expiry.front().first>90.) {
            const auto& item=expiry.front();
            const auto it=entries.find(item.second);
            if (it!=entries.end() && it->second.stamp==item.first) entries.erase(it);
            expiry.pop_front();
        }
    }
};
}  // namespace livo_ghost
