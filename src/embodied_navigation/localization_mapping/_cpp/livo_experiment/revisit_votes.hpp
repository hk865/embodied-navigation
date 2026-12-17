#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace revisit {

struct Counts {
    int hits = 0, passes = 0, mixed = 0, last = 0, mask = 0;
    int matched = 0, rows = 0, last_match = 0;

    // 一帧只记一次。先遇到穿空、后遇到命中时，撤回本帧的穿空。
    void vote(int frame, bool hit) {
        if (frame != last) {
            last = frame;
            mask = 0;
        }
        const int bit = hit ? 1 : 2;
        if (mask & bit) return;
        if (mask) ++mixed;
        if (hit) {
            ++hits;
            if (mask == 2) --passes;
        } else if (!mask) ++passes;
        mask |= bit;
    }
    void match(int frame) {
        if (last_match != frame) ++matched;
        last_match = frame;
        ++rows;
    }
    double joint() const {
        const int n = hits + passes;
        if (n == 0) return .75;
        const double c = -std::expm1(-n / 3.);
        return std::max(.25, .75 * (1. - c) + c * (double(hits) / n));
    }
    double weight() const { return 1. - .75 * passes / (hits + passes + 3.); }
};

// 与原树负轴边界的取整保持一致，特别是恰落在负整格的端点。
inline int64_t root_index(double p, double edge) {
    const float coord = p / edge;
    return static_cast<int64_t>(coord < 0 ? coord - 1.f : coord);
}

// 以米为单位遍历正长度格段，角点相交时一次推进所有相交轴。
// 规划器的格号射线接口不返回进出距离，不能直接用来判定穿空。
template<class Vector, class Visit>
void intervals(const Vector& o, const Vector& d, double range, double edge, Visit visit) {
    std::array<int64_t, 3> key;
    double crossing[3], step[3];
    for (int j = 0; j < 3; ++j) {
        key[j] = static_cast<int64_t>(std::floor(o[j] / edge));
        if (d[j] == 0.) {
            crossing[j] = step[j] = std::numeric_limits<double>::infinity();
        } else {
            step[j] = edge / std::abs(d[j]);
            crossing[j] = ((key[j] + (d[j] > 0)) * edge - o[j]) / d[j];
        }
    }
    double start = 0.;
    while (start < range) {
        const double end = std::min({crossing[0], crossing[1], crossing[2], range});
        if (end > start) visit(key, start, end);
        if (end >= range) break;
        for (int j = 0; j < 3; ++j) {
            if (crossing[j] <= end) {
                key[j] += d[j] > 0 ? 1 : -1;
                crossing[j] += step[j];
            }
        }
        start = end;
    }
}

inline int outcome(double difference) {
    if (std::abs(difference) <= .10) return 1;
    return difference > .15 ? -1 : 0;
}
}
