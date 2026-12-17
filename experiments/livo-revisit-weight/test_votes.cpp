#include "revisit_votes.hpp"
#include <cassert>
#include <cmath>
#include <vector>

int main() {
    using namespace revisit;
    Counts c, swapped;
    Counts zero, one, many, empty;
    assert(zero.joint() == .75);
    one.vote(1, true);
    for (int i = 1; i <= 30; ++i) { many.vote(i,true); empty.vote(i,false); }
    assert(one.weight() == many.weight() && one.joint() < many.joint());
    assert(std::abs(one.joint() - (1. - .25 * std::exp(-1./3.))) < 1e-12);
    assert(empty.joint() == .25);
    assert(c.weight() == 1.);
    c.vote(1,false);
    c.vote(1,false);
    assert(c.passes == 1 && c.weight() == .8125);
    c.vote(1,true);
    swapped.vote(1,true);
    swapped.vote(1,false);
    assert(c.hits == 1 && c.passes == 0 && c.mixed == 1);
    assert(swapped.hits == c.hits && swapped.passes == c.passes && swapped.mixed == c.mixed);
    c.vote(2,false);
    c.match(2);
    c.match(2);
    assert(c.matched == 1 && c.rows == 2 && c.weight() == .85);
    assert(outcome(.08) == 1 && outcome(-.07) == 1 && outcome(.17) == -1);
    assert(outcome(-.3) == 0 && outcome(.12) == 0);
    assert(root_index(-.5, .5) == -2 && root_index(.5, .5) == 1);
    using V = std::array<double,3>;
    using Key = std::array<int64_t,3>;
    double total = 0;
    std::vector<Key> cells;
    auto visit = [&](Key key, double start, double end) {
        assert(start == total && end > start);
        total = end;
        cells.push_back(key);
    };
    intervals(V{0.,.3,.2}, V{-1.,0.,0.}, 1.1, .5, visit);
    assert(total == 1.1 && cells.size() == 3 && cells[0][0] == -1 && cells[2][0] == -3);
    const double a = std::sqrt(.5);
    cells.clear();
    total = 0;
    intervals(V{0,0,0}, V{a,a,0}, 1., .5, visit);
    assert(total == 1. && cells.size() == 2 && cells[1][0] == 1 && cells[1][1] == 1);
}
