#include "ghost_graph.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <unordered_map>

namespace livo_ghost {
void Track::observe(double t, const Vec& c, const Vec& n, const Vec& view, Vote vote, bool behind) {
    if (t <= seen) return;
    // 防止格内面元已被重新拟合后沿用旧票。法向符号本身不构成版本变化。
    if (seen < 0 || (center-c).squaredNorm() > .025*.025 || std::abs(normal.dot(n)) < .98) {
        const int next = version+1;
        *this = Track{};
        version = next;
        center = c;
        normal = n;
    }
    seen = t;
    if (vote == Vote::supported || t-last_free > 1.05 || t-first_free > 3.) {
        votes = backgrounds = 0;
        first_free = last_free = -1;
        view_change = 0;
    }
    if (vote == Vote::supported) {
        ++hits;
        if (first_hit < 0) first_hit = t;
        last_hit = t;
    }
    if (vote != Vote::free) return;
    if (!votes) {
        first_free = t;
        first_view = view;
    }
    last_free = t;
    view_change = std::max(view_change,(view-first_view).norm());
    ++votes;
    backgrounds += behind;
}

bool Track::suspect(double t) const {
    return votes >= 2 && last_free-first_free >= .25 && t-last_free < .65;
}
bool Track::mature(double t) const {
    return votes >= 3 && last_free-first_free >= .55 && t == last_free;
}

namespace {
using Key = std::array<int,3>;
struct Hash {
    std::size_t operator()(const Key& k) const {
        return std::uint32_t(k[0])*73856093u ^ std::uint32_t(k[1])*19349663u ^
               std::uint32_t(k[2])*83492791u;
    }
};

bool adjacent(const Seed& a, const Seed& b) {
    const Vec d = a.center-b.center;
    const double limit = std::clamp(a.half+b.half+.09, .18, .45);
    if (d.squaredNorm() > limit*limit || std::abs(a.first_free-b.first_free) > 1.25)
        return false;
    // 不同深度的近平行表面不相连，拐角允许轮廓有局部折转。
    if (std::abs(a.normal.dot(b.normal)) > .88) {
        const double gap = std::min(.09,.025+.25*(a.radius+b.radius));
        if (std::max(std::abs(d.dot(a.normal)),std::abs(d.dot(b.normal))) > gap) return false;
    }
    return true;
}

bool travelling(const std::vector<int>& ids, const std::vector<Seed>& seeds) {
    // 缺少真实命中的快照没有运动时戳，禁止拿窗口左边界代替真实观测。
    std::map<double,std::vector<int>> bins;
    for (int i: ids)
        if (seeds[i].last_hit >= 0) bins[seeds[i].last_hit].push_back(i);
    if (bins.size() < 3 || bins.rbegin()->first-bins.begin()->first < .55) return false;
    // 允许变速，检验扫掠路径是否有连贯进展，不将运动模型作为删面充分条件。
    Vec start = Vec::Zero(), prev = Vec::Zero();
    double length = 0;
    for (const auto& [stamp,group]: bins) {
        Vec mean = Vec::Zero();
        for (int i: group) mean += seeds[i].center;
        mean /= double(group.size());
        if (stamp == bins.begin()->first) start = mean;
        else length += (mean-prev).norm();
        prev = mean;
    }
    return (prev-start).norm() >= std::max(.12,.63*length);
}
}  // namespace

void link(std::vector<Seed>& s) {
    std::vector<int> parent(s.size());
    std::iota(parent.begin(),parent.end(),0);
    auto root = [&](int v) {
        while (v != parent[v]) {
            parent[v] = parent[parent[v]];
            v = parent[v];
        }
        return v;
    };
    std::unordered_map<Key,std::vector<int>,Hash> cells;
    cells.reserve(s.size());
    for (int i=0; i<int(s.size()); ++i) {
        const Eigen::Vector3i k = (s[i].center/.45).array().floor().cast<int>();
        for (int x=k.x()-1; x<=k.x()+1; ++x)
            for (int y=k.y()-1; y<=k.y()+1; ++y)
                for (int z=k.z()-1; z<=k.z()+1; ++z) {
                    auto it = cells.find({x,y,z});
                    if (it == cells.end()) continue;
                    for (int j: it->second) {
                        if (!adjacent(s[i],s[j])) continue;
                        const int a = root(i), b = root(j);
                        parent[std::max(a,b)] = std::min(a,b);
                    }
                }
        cells[{k.x(),k.y(),k.z()}].push_back(i);
    }
    std::vector<std::vector<int>> groups(s.size());
    for (int i=0; i<int(s.size()); ++i) groups[root(i)].push_back(i);
    for (const auto& ids: groups) {
        if (ids.empty()) continue;
        const bool movement = ids.size() >= 3 && travelling(ids,s);
        for (int i: ids) {
            s[i].component = ids.front();
            s[i].count = int(ids.size());
            s[i].moving = movement;
        }
    }
}

AnchorFit common_pose(const std::vector<Anchor>& anchors) {
    using V6 = Eigen::Matrix<double,6,1>;
    using M6 = Eigen::Matrix<double,6,6>;
    auto jacobian = [](const Anchor& a) {
        V6 j;
        j << a.offset.cross(a.normal)/4., a.normal;
        return j;
    };
    AnchorFit result;
    V6 step = V6::Zero();
    for (int pass=0; pass<3; ++pass) {
        M6 H = M6::Zero();
        V6 g = V6::Zero();
        for (const auto& a: anchors) {
            if (!a.partition) continue;
            if (!pass) ++result.support;
            const V6 j = jacobian(a);
            const double r = a.residual+j.dot(step);
            const double weight = .03/std::max(.03,std::abs(r));
            H += weight*j*j.transpose();
            g += weight*j*r;
        }
        Eigen::SelfAdjointEigenSolver<M6> eig(H);
        if (result.support < 12 || eig.info()!=Eigen::Success || eig.eigenvalues()[5]<=0.) {
            result.weak = true;
            return result;
        }
        result.ratio = eig.eigenvalues()[0]/eig.eigenvalues()[5];
        if (result.ratio < 1.e-4) {
            result.weak = true;
            return result;
        }
        step -= eig.eigenvectors()*eig.eigenvalues().cwiseInverse().asDiagonal()*
                eig.eigenvectors().transpose()*g;
    }
    result.translation = step.tail<3>().norm();
    result.angle = step.head<3>().norm()/4.;
    double before = 0, after = 0;
    for (const auto& a: anchors) {
        if (a.partition) continue;
        ++result.held;
        before += std::min(.15,std::abs(a.residual));
        after += std::min(.15,std::abs(a.residual+jacobian(a).dot(step)));
    }
    result.reduction = before > 0 ? (before-after)/before : 0.;
    result.weak = result.held < 5;
    result.common = result.reduction > .30 && (result.translation > .04 || result.angle > .012);
    return result;
}
}  // namespace livo_ghost
