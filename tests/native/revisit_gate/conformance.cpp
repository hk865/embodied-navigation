// 源码自检与独立盲算。盲算遍历所有方向，不使用实现中的分桶或近邻列表。
#include "revisit_gate.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using Point = Eigen::Vector3d;
using Cloud = std::vector<Point>;
using livo_revisit::Evidence;
using livo_revisit::Gate;

void check(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

Cloud returns(double x) {
    return {{x, 0., 0.}, {x, 0.008*x, 0.001*x}, {x, -0.004*x, 0.01*x}};
}

void verify_semantics() {
    const Point o = Point::Zero();
    const Cloud wall = returns(4.);
    const Cloud query{{4., 0., 0.}, {2., 0., 0.}, {5., 0., 0.}, {0., 2., 0.}};
    Gate gate;
    check(gate.classify(o, {}).empty(), "empty input");
    check(!gate.classify(o, query)[0].stable, "unseen area");
    gate.commit(1., o, wall);
    for (int i = 0; i < 7; ++i)
        gate.commit(1., o, returns(2.));
    gate.commit(0.9, o, returns(2.));
    const auto once = gate.classify(o, query);
    check(once[0].support == 1 && !once[0].stable, "duplicate or stale history");
    check(once[1].free == 1 && !once[1].dynamic, "single free vote");
    gate.commit(1.1, o, wall);
    check(!gate.classify(o, query)[1].dynamic, "too little separation");
    gate.commit(1.205, o, wall);
    const auto twice = gate.classify(o, query);
    check(twice[0].stable && twice[0].support == 2, "stable");
    check(twice[1].dynamic && twice[1].free == 2, "foreground");
    check(twice[2].occluded == 2 && !twice[2].dynamic, "newly uncovered");
    check(twice[3].occluded + twice[3].support + twice[3].free == 0, "missing direction");
    check(gate.classify(o, {{3.93,0.,0.}})[0].stable, "within tolerance");
    check(!gate.classify(o, {{3.8,0.,0.}})[0].stable, "outside tolerance");
    gate.commit(1.505, o, returns(2.));
    gate.commit(1.705, o, returns(4.));
    gate.commit(1.805, o, returns(2.));
    gate.commit(2.005, o, returns(4.));
    gate.commit(2.305, o, returns(2.));
    check(!gate.classify(o, query)[1].stable, "conflicting viewpoints");
    gate.commit(12., o, wall);
    check(gate.classify(o, query)[0].support == 1, "old history expired");
    gate.commit(13.5, o, {});
    check(gate.classify(o, query)[1].free == 0, "no return is unknown");

    Gate sparse;
    sparse.commit(1., o, Cloud(200, Point(7.,0.,0.)));
    check(sparse.classify(o, query)[1].free == 0, "same ray counted repeatedly");
    sparse.commit(2., o, {{3.,0.,0.}, {3.,0.025,0.}, {1.,0.01,0.}});
    check(sparse.classify(o, query)[1].free == 0, "depth discontinuity");
    sparse.commit(3., o, {{8.,0.,0.}, {8.,0.13,0.}, {8.,-0.13,0.}, {4.,0.,0.}});
    check(sparse.classify(o, query)[0].support == 1, "multiple returns, nearest expected");
    sparse.commit(4., o, {{20.,0.,0.}, {20.,0.6,0.}, {20.,-0.6,0.}});
    check(sparse.classify(o, {{12.,0.,0.}})[0].free == 0, "angular footprint");
    sparse.commit(5., o, {{-3.,0.04,0.}, {-3.,0.01,0.}, {-3.,-0.04,0.}});
    check(sparse.classify(o, {{-2.,-0.001,0.}})[0].free == 1, "azimuth seam");
    sparse.commit(6., o, {{0.01,0.,3.}, {0.,0.03,3.}, {-0.02,0.,3.}});
    check(sparse.classify(o, {{0.,0.,2.}})[0].free == 1, "polar cap");
    sparse.commit(7., o, {{0.,0.,0.}, {NAN,0.,1.}, {0.,INFINITY,2.}});
    check(sparse.classify(o, {{0.,0.,0.}, {0.,NAN,0.}})[1].free == 0, "invalid returns");

    Gate moving;
    for (int i = 0; i < 12; ++i) {
        Point pose(0.12*i, 0., 0.);
        moving.commit(1.+.1*i, pose, wall);
    }
    check(moving.classify(Point(1.4,0.,0.), query)[0].support == 4, "translation compensation");
    check(moving.classify(Point(1.4,0.,0.), query)[1].free == 4, "translating foreground");
}

// 对固定历史时刻执行全表检索。阈值在真实尺度上使用双精度计算。
Evidence brute(const Point &query, const Point &origin, const Cloud &history) {
    const Point u = (query - origin).normalized();
    const double d = (query - origin).norm();
    std::vector<std::pair<double, double>> matches;
    matches.reserve(history.size());
    for (const auto &point : history)
        matches.emplace_back((u - (point-origin).normalized()).norm(), (point-origin).norm());
    std::partial_sort(matches.begin(), matches.begin()+3, matches.end());
    if (matches[0].first >= .026)
        return {};
    const double margin = .045 + .012*d;
    Evidence out;
    if (std::abs(matches[0].second - d) <= margin)
        out.support = 1;
    else if (matches[2].first < .045 && matches[2].first * d < .16) {
        out.free = std::all_of(matches.begin(), matches.begin()+3,
                               [&](auto m){return m.second > d + margin;});
        out.occluded = std::all_of(matches.begin(), matches.begin()+3,
                                   [&](auto m){return m.second < d - margin;});
    }
    return out;
}

void verify_neighborhood() {
    const Point origin(-45., 71., 3.);
    Cloud cloud, queries;
    std::mt19937 generator(42);
    std::normal_distribution<double> rand(0., 1.);
    auto unit = [&](){
        const Point v(rand(generator), rand(generator), rand(generator));
        return v.normalized();
    };
    for (int i = 0; i < 17000; ++i)
        cloud.emplace_back(origin + 4. * unit());
    for (int i = 0; i < 5000; ++i) {
        Point dir = unit();
        if (i % 4 == 0)
            dir = Point(.01 * rand(generator), .01 * rand(generator), i % 8 ? 1 : -1).normalized();
        if (i % 4 == 1)
            dir = Point(-1., .005 * rand(generator), rand(generator)).normalized();
        const double ranges[] = {2., 4., 5.5, 14.};
        queries.emplace_back(origin + ranges[(i/4)%4] * dir);
    }
    Gate gate;
    gate.commit(0., origin, cloud);
    const auto found = gate.classify(origin, queries);
    int support = 0, free = 0, occluded = 0;
    for (std::size_t i=0; i<queries.size(); ++i) {
        const auto expected = brute(queries[i], origin, cloud);
        const auto &actual = found[i];
        check(actual.free == expected.free && actual.support == expected.support &&
              actual.occluded == expected.occluded, "directional oracle mismatch");
        support += actual.support;
        free += actual.free;
        occluded += actual.occluded;
    }
    std::cout << "brute force queries " << queries.size() << ", support " << support
              << ", free " << free << ", occluded " << occluded << '\n';
}
}

int main() {
    verify_semantics();
    verify_neighborhood();
    std::cout << "PASS\n";
}
