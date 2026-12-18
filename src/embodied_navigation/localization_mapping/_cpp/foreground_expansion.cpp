#include "foreground_expansion.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace livo_revisit {
namespace {

constexpr double cell_width = 0.27;
constexpr double depth_step = 0.12;
constexpr double protect_distance = 0.10;
constexpr double bracket = 0.025;
constexpr double vertical_span = 0.10;

struct Cell {
    std::uint64_t x, y, z;

    std::size_t hash(std::size_t mask) const {
        return ((x * 73856093u) ^ (y * 19349663u) ^ (z * 83492791u)) & mask;
    }
};

Cell voxel(const Eigen::Vector3d &p) {
    const auto index = [](double x) {
        return static_cast<std::uint64_t>(static_cast<std::int64_t>(std::floor(x / cell_width)));
    };
    return {index(p.x()), index(p.y()), index(p.z())};
}

struct Node {
    double range;
    int next;
};

} // namespace

std::size_t expand_foreground(const Eigen::Vector3d &origin,
                              const std::vector<Eigen::Vector3d> &points,
                              std::vector<Evidence> &evidence) {
    // 先冻结原始前景和稳定点。邻接判据只取极值，不累计可能碰撞的桶票数。
    std::size_t buckets = 1;
    while (buckets < points.size() * 2)
        buckets *= 2;
    std::vector<int> head(buckets, -1);
    std::vector<Node> nodes(points.size());
    int seeds = 0;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto &e = evidence[i];
        auto &node = nodes[i];
        node.range = (points[i] - origin).norm();
        if (!std::isfinite(node.range) || node.range <= 0.)
            continue;
        const bool seed = e.dynamic && e.free >= 2 && e.support < 2;
        if (!seed && !e.stable)
            continue;
        seeds += seed;
        auto &first = head[voxel(points[i]).hash(buckets - 1)];
        node.next = first;
        first = static_cast<int>(i);
    }
    if (seeds < 2)
        return 0;

    std::size_t added = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : added) if(points.size() >= 1024)
#endif
    for (std::size_t i = 0; i < points.size(); ++i) {
        auto &e = evidence[i];
        if (e.stable || e.dynamic || (!e.free && (e.support || e.occluded >= 2)))
            continue;
        const double d = nodes[i].range;
        if (!std::isfinite(d) || d <= 0.)
            continue;
        const auto &p = points[i];
        const Cell center = voxel(p);
        const double radius = std::min(cell_width, 0.15 + 0.025 * d);
        bool protected_neighbor = false;
        double low = 0., high = 0.;
        for (int x = -1; x <= 1 && !protected_neighbor; ++x)
            for (int y = -1; y <= 1 && !protected_neighbor; ++y)
                for (int z = -1; z <= 1 && !protected_neighbor; ++z) {
                    const Cell cell{center.x + x, center.y + y, center.z + z};
                    for (int j = head[cell.hash(buckets - 1)]; j != -1; j = nodes[j].next) {
                        if (std::abs(nodes[j].range - d) > depth_step)
                            continue;
                        const double distance = (points[j] - p).squaredNorm();
                        if (evidence[j].stable) {
                            if (distance < protect_distance * protect_distance) {
                                protected_neighbor = true;
                                break;
                            }
                        } else if (distance <= radius * radius) {
                            const double dz = points[j].z() - p.z();
                            low = std::min(low, dz);
                            high = std::max(high, dz);
                        }
                    }
                }
        if (!protected_neighbor && low <= -bracket && high >= bracket &&
            high - low >= vertical_span) {
            e.dynamic = true;
            ++added;
        }
    }
    return added;
}

} // namespace livo_revisit
