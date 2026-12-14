#include "embodied_navigation/unified_map_core/adaptive_surface.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace embodied_navigation::unified_map {
namespace {

using Vec = Eigen::Vector3d;
using Points = std::vector<Vec>;
using Plane = Cluster10d::GeometrySummary;
using Pair = std::array<SurfacePart, 2>;

constexpr size_t min_support = 5;

void fit(SurfacePart &part, const Points &points) {
    Cluster10d stats;
    for (size_t i : part.indices) stats.add_point(points[i]);
    part.geometry = stats.eigen_geometry(min_support);
}

double distance(const Vec &p, const Plane &plane) {
    return std::abs(plane.normal.dot(p - plane.centroid));
}

void verify(SurfacePart &part, const Points &points, const SurfaceViews &views,
             const std::vector<uint8_t> &masks, PartitionCounts *counts) {
    const auto &plane = part.geometry;
    if (part.indices.empty() || masks.empty() || !views[3] || !plane.valid || plane.spectral_gap < 1e-4 ||
        plane.eigenvalues_asc[0] > 0.08 * 0.08) return;
    const auto dist = [&](size_t i) { return (points[i] - plane.centroid).squaredNorm(); };
    const auto best = *std::min_element(part.indices.begin(), part.indices.end(),
        [&](size_t a, size_t b) { return dist(a) < dist(b); });
    // 短掩码表示该点缺少可见性证据，只跳过纹理验证，保留已成立的几何。
    if (best >= masks.size()) return;
    if (counts) ++counts->trials;
    part.patch = verify_texture(views, masks[best], points[best], plane.normal);
}

// 投影只用于生成两面初值。交替拟合和平面距离分配，不在交线上重复投票。
bool refine(Pair &parts, const Points &points) {
    for (int iteration = 0; iteration < 5; ++iteration) {
        for (auto &part : parts) {
            if (part.indices.size() < min_support) return false;
            fit(part, points);
        }
        std::array<std::vector<size_t>, 2> next;
        bool changed = false;
        for (int j : {0, 1}) {
            for (size_t i : parts[j].indices) {
                const double own = distance(points[i], parts[j].geometry);
                const double other = distance(points[i], parts[1-j].geometry);
                const bool move = other + 0.001 < own;
                next[move ? 1-j : j].push_back(i);
                changed |= move;
            }
        }
        if (!changed) return true;
        for (int j : {0, 1}) parts[j].indices.swap(next[j]);
    }
    return false;
}

// 每侧都要具有二维支撑。用对方质心到本面的距离和法向夹角排除共面碎片。
double separation(const Pair &parts) {
    const auto &a = parts[0].geometry;
    const auto &b = parts[1].geometry;
    return std::min(distance(a.centroid,b),distance(b.centroid,a));
}

bool valid_pair(const Pair &parts, const Points &points) {
    for (const auto &part : parts) {
        const auto &g = part.geometry;
        if (!g.valid || g.spectral_gap < 0.025 * 0.025 ||
            g.eigenvalues_asc[0] > 0.020 * 0.020) return false;
    }
    // 交线附近的共用支持不能让一两个杂散回波借用墙面点拟合出第二个面。
    for (int j : {0,1}) {
        size_t distinct = 0;
        for (size_t i : parts[j].indices) {
            const double own = distance(points[i],parts[j].geometry);
            const double other = distance(points[i],parts[1-j].geometry);
            if (own < 0.03 && other > 0.03 && other > own+0.02) ++distinct;
        }
        if (distinct < min_support) return false;
    }
    return separation(parts) >= 0.04;
}

double loss(const SurfacePart &p) {
    return p.indices.size() * p.geometry.eigenvalues_asc[0];
}

// 比较轴向、对角线以及整体法向投影。用最大的内部间隙和质心两种确定性切口，
// 前者保留少数点构成的薄层，后者覆盖没有明显空隙的墙角。
Pair propose(const Points &points, const SurfacePart &root) {
    Pair best;
    double best_error = 0.35 * loss(root);
    std::vector<std::pair<double,size_t>> sorted;
    sorted.reserve(root.indices.size());
    const auto &g = root.geometry;
    const Vec x = Vec::UnitX(), y = Vec::UnitY(), z = Vec::UnitZ();
    const std::array<Vec,10> axes{{g.normal,x,y,z,x+y,x-y,x+z,x-z,y+z,y-z}};
    for (const auto &axis : axes) {
        sorted.clear();
        size_t half = 0;
        for (size_t i : root.indices) {
            const double value = axis.dot(points[i]-g.centroid);
            sorted.emplace_back(value,i);
            half += value < 0.;
        }
        std::sort(sorted.begin(),sorted.end());
        size_t gap = min_support;
        for (size_t i=min_support+1; i+min_support<=sorted.size(); ++i) {
            if (sorted[i].first - sorted[i-1].first >
                sorted[gap].first - sorted[gap-1].first) gap = i;
        }
        for (size_t cut : {gap, half==gap ? size_t(0) : half}) {
            if (cut<min_support || cut+min_support>sorted.size() ||
                sorted[cut].first - sorted[cut-1].first < 1e-6) continue;
            Pair trial;
            for (size_t i=0; i<sorted.size(); ++i)
                trial[i>=cut].indices.push_back(sorted[i].second);
            if (!refine(trial,points) || !valid_pair(trial,points)) continue;
            const double error = loss(trial[0])+loss(trial[1]);
            if (error + 1e-12 < best_error) {
                best_error = error;
                best = std::move(trial);
            }
        }
    }
    return best;
}

} // 匿名命名空间

std::vector<SurfacePart> partition_surfaces(
    const Points &points, const std::vector<size_t> &indices, const SurfaceViews &views,
    const std::vector<uint8_t> &masks, PartitionCounts *counts,
    const AdaptiveSurfaceOptions &options) {
    // 所有下游拟合与采样都按原始点索引寻址，先拒绝越界输入。
    for (size_t index : indices) {
        if (index >= points.size()) {
            throw std::invalid_argument("surface point index out of range");
        }
    }
    if (indices.empty()) return {};
    SurfacePart root;
    root.indices = indices;
    fit(root, points);
    // 同一个平面即使有高对比边界也不拆。只在厚度明显且两侧可能各自成面时搜索。
    if (indices.size() >= 2*min_support && root.geometry.valid &&
        root.geometry.eigenvalues_asc[0] > 0.010 * 0.010) {
        auto pair = propose(points,root);
        if (!pair[0].indices.empty()) {
            const double cos_angle = std::abs(pair[0].geometry.normal.dot(pair[1].geometry.normal));
            const bool strong = separation(pair) >= 0.08 || cos_angle <= 0.85;
            for (auto &part : pair) verify(part, points, views, masks, counts);
            // 间距不足时要求显式开启纹理分裂，两块分别通过前、后共视验证且在参考图上不重叠。
            bool supported = false;
            if (options.allow_texture_split && !strong && pair[0].patch && pair[1].patch) {
                // 两个裁剪的主点不同。用同一相机主点为原点恢复实际采样中心。
                const auto pixel = [](const VisualPatchEvidence &patch) -> Eigen::Vector2d {
                    return patch.sample_uv[patch.sample_uv.size()/2] -
                           Eigen::Vector2d(patch.cx,patch.cy);
                };
                const double side = std::sqrt(double(pair[0].patch->sample_uv.size()));
                supported = (pixel(*pair[0].patch)-pixel(*pair[1].patch))
                                .cwiseAbs().maxCoeff() >= side;
            }
            if (strong || supported) {
                if (counts) {
                    if (strong) ++counts->geometry_splits;
                    else ++counts->texture_splits;
                }
                std::vector<SurfacePart> result;
                for (auto &part : pair) result.push_back(std::move(part));
                return result;
            }
            // 几何存在候选两面但验收不足时，交回完整单面回退，并记录一次待调用方复核。
            if (counts) ++counts->deferred;
        }
    }
    verify(root, points, views, masks, counts);
    std::vector<SurfacePart> result;
    result.push_back(std::move(root));
    return result;
}

} // 命名空间 embodied_navigation::unified_map
