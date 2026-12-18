#pragma once
#include <Eigen/Core>
#include <cstdint>
#include <vector>

namespace livo_ghost {
using Vec = Eigen::Vector3d;

enum class Vote { unknown, occluded, supported, free };

// 此表只累加一个物理面的一个版本。重新定面不能继承上一版的反证。
struct Track {
    Vec center = Vec::Zero(), normal = Vec::Zero();
    double seen = -1, first_hit = -1, last_hit = -1, first_free = -1, last_free = -1;
    Vec first_view = Vec::Zero();
    double view_change = 0;
    int version = 0, hits = 0, votes = 0, backgrounds = 0;
    void observe(double t, const Vec& c, const Vec& n, const Vec& view, Vote vote, bool behind);
    bool suspect(double t) const;
    bool mature(double t) const;
};

struct Seed {
    Vec center, normal;
    double half, radius, last_hit, first_free;
    int component = -1, count = 0;
    bool moving = false;
};

// 每个候选只与相邻空间桶中证据相容的种子连接，未知和静态面不参与扩展。
void link(std::vector<Seed>& seeds);

struct AnchorFit {
    int support = 0, held = 0;
    double ratio = 0, translation = 0, angle = 0, reduction = 0;
    bool weak = false, common = false;
};
struct Anchor {
    Vec offset, normal;
    double residual;
    int partition;
};

// 使用与当前待处理区分离的可靠匹配，按空间片留出一部分检查刚体解释。
AnchorFit common_pose(const std::vector<Anchor>& anchors);
}  // namespace livo_ghost
