// 构造本地连通反例。原始射线种子以外的点不能二次传播。
#include "foreground_expansion.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using livo_revisit::Evidence;
using livo_revisit::expand_foreground;
using Cloud = std::vector<Eigen::Vector3d>;
using Votes = std::vector<Evidence>;
const Eigen::Vector3d origin = Eigen::Vector3d::Zero();
const Evidence seed{0, 2, 0, false, true};
const Evidence supported{2, 0, 0, true, false};

void check(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

bool between(const Evidence &candidate, double z1, double z2, double distance, bool wall) {
    Cloud points{{2., 0., z1}, {2., 0., z2}, {distance, 0., 0.}};
    Votes votes{seed, seed, candidate};
    if (wall) {
        points.emplace_back(distance, 0.08, 0.);
        votes.push_back(supported);
    }
    const auto before = votes;
    auto added = expand_foreground(origin, points, votes);
    check(added == static_cast<std::size_t>(votes[2].dynamic), "count");
    for (std::size_t i = 0; i < votes.size(); ++i) {
        const auto &a = before[i], &b = votes[i];
        check(a.support == b.support && a.occluded == b.occluded && a.free == b.free &&
              a.stable == b.stable && (i == 2 || a.dynamic == b.dynamic), "modified history");
    }
    check(expand_foreground(origin, points, votes) == 0, "repeated propagation");
    return votes[2].dynamic;
}

void check_vote_semantics(bool conflict) {
    check(between({}, -.10, .09, 2., false), "bracket");
    check(!between({}, .01, .03, 2., false), "ground");
    check(!between({}, -.09, .12, 2.15, false), "depth discontinuity");
    check(!between({}, -.09, .10, 2., true), "wall");
    check(!between(supported, -.09, .10, 2., false), "historical support");
    check(!between({0, 0, 3}, -.09, .10, 2., false), "old occluder");
    check(!between({1, 0, 0}, -.09, .10, 2., false), "weak support");
    check(between({2, 2, 0}, -.09, .10, 2., false) == conflict, "conflict");
    check(between({0, 1, 3}, -.09, .10, 2., false) == conflict, "old occlusion plus free");
}

void check_chain() {
    Cloud points{{-2., 0., -.095}, {-2., 0., .095}, {-2., .10, .055},
                 {-2., .10, -.055}, {-2., .24, 0.}};
    Votes votes{seed, seed, {}, {}, {}};
    for (int i = 0; i < 1500; ++i) {
        points.emplace_back(10.+i, 100., 0.);
        votes.push_back(i % 2 ? seed : supported);
    }
    check(expand_foreground(origin, points, votes) == 2, "bridge");
    check(votes[2].dynamic && votes[3].dynamic && !votes[4].dynamic, "one hop");
    check(expand_foreground(origin, points, votes) == 0 && !votes[4].dynamic, "multi-hop");
    votes[2] = votes[3] = {};
    std::reverse(points.begin(), points.end());
    std::reverse(votes.begin(), votes.end());
    check(expand_foreground(origin, points, votes) == 2 && !votes[votes.size()-5].dynamic, "order");
}
}

int main(int argc, char **) {
    check_vote_semantics(argc > 1);
    check_chain();
    std::cout << "expansion check pass\n";
}
