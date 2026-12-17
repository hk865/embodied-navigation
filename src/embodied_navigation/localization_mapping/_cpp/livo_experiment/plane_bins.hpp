#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace plane_quality {

constexpr int size = 7 * 4 * 4 * 4 * 4;
struct Bin {
    int s, n, p, v, t;

    int index() const { return (((s*4 + n)*4 + p)*4 + v)*4 + t; }
    static Bin decode(int i) { return {i/256, i/64%4, i/16%4, i/4%4, i%4}; }

    // 模式 6 是只按原预测标准差分层的对照。
    Bin project(int mode) const {
        return {s, mode==2 || mode==6 ? 0:n, mode==1 || mode==6 ? 0:p,
                mode==4 || mode==5 ? v:0, mode==5 ? t:0};
    }
};

inline int shape(double lo, double mid, double hi) {
    const double gap = std::max(0., mid - std::max(0., lo));
    if (gap / (hi + 1e-12) < .10) return 0;
    const double flat = gap / (mid + 1e-12);
    return 1 + (flat >= .75) + (flat >= .95);
}

inline int uncertainty(double s2) {
    const double mm = std::sqrt(s2) * 1000;
    return (mm >= 33)+(mm >= 36)+(mm >= 40)+(mm >= 50)+(mm >= 65)+(mm >= 100);
}

struct History {
    int version = 0, visits = 0, layer = 0, count = 0;
    double sum = 0, squares = 0;
    int pending = 0, seen = 0;
    double total = 0;
    bool frozen = false;

    void bind(int next, int depth, int support, bool fixed) {
        if (version != next) {
            *this = History{};
            version = next;
            count = support;
            layer = depth;
        }
        frozen = fixed;
    }

    Bin select(int s, int p) const {
        const int n = (count >= 10)+(count >= 20)+(count >= 40);
        const int v = (visits >= 1)+(visits >= 3)+(visits >= 10);
        const double u = squares / std::max(1, visits);
        const int t = visits < 3 ? 0 : 1 + (u >= .25) + (u >= 1.);
        return {s,n,p,v,t};
    }

    bool add(int s, double z) {
        total += z;
        ++pending;
        const bool fresh = !(seen & (1<<s));
        seen |= 1<<s;
        return fresh;
    }

    void publish() {
        const double mean = total / pending;
        ++visits;
        sum += mean;
        squares += mean * mean;
        pending = seen = 0;
        total = 0.;
    }
};
}
