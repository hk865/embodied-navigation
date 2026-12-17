#include "plane_bins.hpp"
#include <cassert>
#include <set>

int main() {
    using namespace plane_quality;
    // 每个维度都应能往返，投影后的键数与标定表一致。
    int keys = 0;
    const int counts[] = {0, 28, 28, 112, 448, 1792, 7};
    for (int m = 1; m <= 6; ++m) {
        std::set<int> seen;
        for (int i = 0; i < size; ++i) {
            const Bin b = Bin::decode(i);
            assert(b.index() == i);
            const Bin k = b.project(m);
            assert(k.project(m).index() == k.index());
            seen.insert(k.index());
        }
        assert(int(seen.size()) == counts[m]);
        keys += int(seen.size());
    }
    assert(keys == 2415);
    assert(shape(0., .0001, .02) == 0);
    assert(shape(.005, .01, .02) == 1);
    assert(shape(.001, .01, .02) == 2);
    assert(shape(.0001, .01, .02) == 3);
    assert(uncertainty(.001) == 0 && uncertainty(.0025) == 4 && uncertainty(.011) == 6);
    History h;
    h.bind(1, 0, 9, false);
    assert(h.select(2, 3).n == 0 && h.select(2, 3).v == 0);
    // 同一面帧在两个不确定度层中各计一组，但只提交一次有符号均值。
    assert(h.add(1, 1.) && !h.add(1, -1.) && h.add(2, 0.));
    h.bind(1, 0, 9, true);
    assert(h.frozen && !h.visits && h.select(1, 2).t == 0);
    h.publish();
    assert(h.sum == 0 && h.squares == 0 && h.visits == 1);
    for (int v = 1; v < 10; ++v) {
        assert(h.add(1, .75));
        h.publish();
    }
    assert(h.select(1, 2).t == 2 && h.select(1, 2).v == 3);
    h.bind(2, 0, 40, true);
    assert(h.select(1, 2).n == 3 && !h.visits && !h.squares && !h.sum);
    for (int v = 0; v < 3; ++v) {
        assert(h.add(2, v % 2 ? -1. : 1.));
        h.publish();
    }
    assert(h.select(2, 2).t == 3 && h.select(2, 2).v == 2);
}
