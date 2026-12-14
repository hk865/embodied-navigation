// 单体素分面实验。几何标签只用于评分，七帧命中为给定条件，不测可见性检测本身。
#include "embodied_navigation/unified_map_core/adaptive_surface.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace um = embodied_navigation::unified_map;
using Vec = Eigen::Vector3d;
using Images = std::array<um::VisualPatchEvidence, 7>;
constexpr int samples = 64;
constexpr double depth = 2.25;
constexpr int side = 128;
constexpr double focal = 400.;

struct Scene {
    std::string shape;
    int gap_cm = 0;
    int minority = 0;
};

// 相机朝 +Z，光心沿 X 移动。以体素中心为横向原点，每个半面满足 Z = b + a X。
// 阶梯的左侧为前景，右侧可看到背墙。直角墙两边相交于 X = 0。
std::pair<double, double> plane(const Scene &s, bool left) {
    if (s.shape == "step") return {depth + (left ? -1 : 1) * s.gap_cm / 200., 0.};
    if (s.shape == "corner") return {2.37, left ? 1. : -1.};
    return {depth, s.shape == "slope" ? .6 : 0.};
}

Images render(const Scene &s, const std::string &appearance) {
    Images images;
    for (int t = 0; t < 7; ++t) {
        auto &v = images[t];
        const double offset = .008 * (t - 3);
        v.keyframe_id = t + 1;
        v.stamp_ns = (t + 1) * 100000000LL;
        v.T_C_W = Eigen::Isometry3d::Identity();
        v.T_C_W.translation() = Vec(-.25 - offset, -.25, 0.);
        v.fx = v.fy = focal;
        v.cx = v.cy = (side - 1) / 2.;
        v.image.width = v.image.height = side;
        for (int j = 0; j < side; ++j) {
            for (int i = 0; i < side; ++i) {
                const double u = (i - v.cx) / focal;
                auto intersect = [&](bool left) {
                    const auto [b, a] = plane(s, left);
                    return (b + a * offset) / (1. - a * u);
                };
                const double near_z = intersect(true);
                const double z = offset + u * near_z < 0. ? near_z : intersect(false);
                const double x = offset + u * z, y = (j - v.cy) * z / focal;
                double shade = s.shape == "edge" ? (x < 0. ? -120. : 120.)
                    : 65. * std::sin(105. * x + 19. * y) + 48. * std::cos(91. * y - 31. * x);
                if (appearance == "flat") shade = 0.;
                if (appearance == "inverted" && t > 3) shade = -shade;
                v.image.intensities.push_back(static_cast<float>(127.5 + shade));
            }
        }
    }
    return images;
}

struct Cloud {
    std::vector<Vec> points;
    std::vector<size_t> indices;
    std::vector<int> labels;
    std::array<int, 2> supported{};
};

Cloud sample(const Scene &s, int sigma_mm, int seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> uv(-.21, .21);
    std::normal_distribution<double> noise(0., sigma_mm * .001);
    Cloud c;
    for (int i = 0; i < samples; ++i) {
        const bool front = i < s.minority;
        double x = uv(rng);
        const double y = uv(rng);
        // 两面均只取各自暴露的点；距接缝 3 厘米以上，七个视点都可见。
        if (s.minority) x = (front ? -1. : 1.) * (.12 + x * (3. / 7.));
        const auto [b, a] = plane(s, x < 0.);
        c.points.emplace_back(.25 + x, .25 + y, b + a * x + noise(rng));
        c.labels.push_back(front ? 1 : 0);
    }
    // 模拟两个杂散回波，不要求它们单独成面，也不计入真值点对。
    if (s.shape == "outliers") {
        for (int i = 0; i < 2; ++i) {
            c.points.emplace_back(.25 + uv(rng), .25 + uv(rng), depth - .14);
            c.labels.push_back(-1);
        }
    }
    for (const auto &p : c.points)
        if (um::UnifiedReversibleMap::pack_grid_surface_id(p) !=
            um::UnifiedReversibleMap::pack_grid_surface_id(c.points.front()))
            throw std::runtime_error("样本越过半米体素边界");
    c.indices.resize(c.points.size());
    std::iota(c.indices.begin(), c.indices.end(), 0);
    std::shuffle(c.indices.begin(), c.indices.end(), rng);
    return c;
}

// 真值面编号与输出顺序无关。异面点对误合并、同面点对误拆分开统计，缺失单列。
void score(const Scene &s, int sigma, int seed, const std::string &appearance, const char *arm,
           const Cloud &cloud, const std::vector<um::SurfacePart> &parts,
           const um::PartitionCounts &events = {}) {
    std::vector<int> group(cloud.points.size(), -1);
    int patches = 0, duplicates = 0, clutter = 0, mixed = 0;
    for (size_t k = 0; k < parts.size(); ++k) {
        patches += parts[k].patch.has_value();
        std::array<bool, 2> present{};
        for (size_t i : parts[k].indices) {
            if (group.at(i) >= 0) ++duplicates;
            group[i] = static_cast<int>(k);
            const int label = cloud.labels[i];
            if (label < 0) ++clutter;
            else present[label] = true;
        }
        mixed += present[0] && present[1];
    }
    int missing = 0, missing_minor = 0, merged = 0, split = 0;
    for (int i = 0; i < samples; ++i) {
        if (group[i] < 0) {
            ++missing;
            missing_minor += cloud.labels[i];
            continue;
        }
        for (int j = 0; j < i; ++j) {
            if (group[j] < 0) continue;
            if (cloud.labels[i] == cloud.labels[j]) split += group[i] != group[j];
            else merged += group[i] == group[j];
        }
    }
    const int cross = s.minority * (samples - s.minority);
    const bool exact = !missing && !duplicates && !merged && !split &&
                       parts.size() == (s.minority ? 2u : 1u);
    std::cout << s.shape << ',' << s.gap_cm << ',' << s.minority << ',' << sigma << ','
              << appearance << ',' << seed << ',' << arm << ',' << parts.size() << ',' << patches
              << ',' << mixed << ',' << merged << ',' << cross << ',' << split << ','
              << samples * (samples - 1) / 2 - cross << ',' << missing << ',' << missing_minor
              << ',' << duplicates << ',' << clutter << ',' << exact << ',' << cloud.supported[0]
              << ',' << cloud.supported[1] << ',' << events.geometry_splits << ','
              << events.texture_splits << ',' << events.deferred << '\n';
}
}  // 匿名命名空间

int main(int argc, char **argv) {
    int start = 0;
    if (argc > 1) {
        const std::string arg = argv[1];
        const auto end = arg.data() + arg.size();
        const auto parsed = std::from_chars(arg.data(), end, start);
        if (argc != 2 || parsed.ec != std::errc{} || parsed.ptr != end || start < 0 ||
            start > std::numeric_limits<int>::max() - 30) {
            std::cerr << "只接受一个非负整数作为连续 30 个随机种子的起点\n";
            return 2;
        }
    }
    std::vector<Scene> scenes{{"edge"}, {"slope"}, {"outliers"}, {"corner", 0, 32}};
    for (int gap : {4, 6, 8, 12, 18})
        for (int count : {32, 8, 4}) scenes.push_back({"step", gap, count});
    std::cout << "scene,gap_cm,minority,sigma_mm,appearance,seed,arm,parts,patches,mixed_parts,"
                 "merged_pairs,cross_pairs,split_pairs,same_pairs,missing,missing_minor,"
                 "duplicates,clutter_retained,exact,support_major,support_minor,"
                 "geometry_splits,texture_splits,deferred\n";
    for (const auto &s : scenes) {
        for (const std::string appearance : {"stable", "flat", "inverted"}) {
            const auto images = render(s, appearance);
            std::array<const um::VisualPatchEvidence *, 7> views{};
            for (size_t i = 0; i < views.size(); ++i) views[i] = &images[i];
            for (int sigma : {3, 10}) {
                for (int seed = start; seed < start + 30; ++seed) {
                    auto c = sample(s, sigma, seed);
                    const std::vector<uint8_t> masks(c.points.size(), 0x7f);
                    // 只对照给定真值面的可见纹理支持，验证通过数不送入分面器。
                    for (int i = 0; i < samples; ++i) {
                        const auto &p = c.points[i];
                        const double a = plane(s, p.x() < .25).second;
                        c.supported[c.labels[i]] +=
                            um::verify_texture(views, masks[i], p, Vec(-a, 0., 1.)).has_value();
                    }
                    um::SurfacePart fixed;
                    fixed.indices = c.indices;
                    score(s, sigma, seed, appearance, "fixed", c, {fixed});
                    um::PartitionCounts lidar, joint;
                    const auto geometry = um::partition_surfaces(c.points, c.indices, {}, masks, &lidar);
                    const auto both = um::partition_surfaces(c.points, c.indices, views, masks, &joint);
                    score(s, sigma, seed, appearance, "lidar", c, geometry, lidar);
                    score(s, sigma, seed, appearance, "joint", c, both, joint);
                }
            }
        }
    }
}
