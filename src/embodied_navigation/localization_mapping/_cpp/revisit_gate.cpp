#include "revisit_gate.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace livo_revisit {
namespace {

// 经纬方向按方位角与单位球 z 分桶，z 分桶避免反复求俯仰角。
constexpr int columns = 136;
constexpr int rows = 44;
constexpr float azimuth_scale = columns / 6.2831853071795864769f;
constexpr float near_chord = 0.026f;
constexpr float far_chord = 0.045f;
constexpr float footprint_m = 0.16f;
constexpr double time_offsets[] = {0., 0.2, 0.5, 1.1};
constexpr double tolerance_s = 0.055;

float azimuth(float x, float y) {
    return std::atan2(y, x) * azimuth_scale + columns * 0.5f;
}

int latitude(float z) {
    return std::clamp(static_cast<int>((1.f + z) * (rows * 0.5f)), 0, rows - 1);
}

} // namespace

float Gate::Ray::squared_chord(const Ray &other) const {
    const float dx = x - other.x, dy = y - other.y, dz = z - other.z;
    return dx * dx + dy * dy + dz * dz;
}

Gate::Scan::Scan(double time, const Eigen::Vector3d &sensor,
                 const std::vector<Eigen::Vector3d> &points)
    : stamp(time), origin(sensor), offsets(rows * columns + 1) {
    // 计数分桶，按单元连续存放历史方向，查询时无需分配近邻列表。
    struct Entry {
        int bin;
        Ray ray;
    };
    std::vector<Entry> entries;
    entries.reserve(points.size());
    for (const auto &point : points) {
        const Eigen::Vector3f v = (point - origin).cast<float>();
        const float d = v.norm();
        if (!(d > 0.f) || !std::isfinite(d))
            continue;
        const Eigen::Vector3f u = v / d;
        const int col = std::clamp(static_cast<int>(azimuth(u.x(), u.y())), 0, columns - 1);
        const int index = latitude(u.z()) * columns + col;
        entries.push_back({index, {u.x(), u.y(), u.z(), d}});
        ++offsets[index + 1];
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto cursor = offsets;
    rays.resize(entries.size());
    for (const auto &e : entries)
        rays[cursor[e.bin]++] = e.ray;
}

void Gate::Scan::vote(const Eigen::Vector3d &point, Evidence &result) const {
    const Eigen::Vector3f v = (point - origin).cast<float>();
    const float d = v.norm();
    if (!(d > 0.f) || !std::isfinite(d))
        return;
    const Ray u{v.x() / d, v.y() / d, v.z() / d, d};
    const float spread = std::min(far_chord, footprint_m / d);
    const float radius = std::max(near_chord, spread);
    const int top = latitude(u.z + radius);
    int left = 0, right = columns - 1;
    // 角邻域若覆盖极点，必须检索全部方位。否则利用球冠外接方位界。
    const float horizontal = std::sqrt(u.x * u.x + u.y * u.y);
    if (horizontal > radius) {
        const float center = azimuth(u.x, u.y);
        const float delta = std::asin(radius / horizontal) * azimuth_scale;
        left = static_cast<int>(std::floor(center - delta));
        right = static_cast<int>(std::floor(center + delta));
    }
    const Ray *nearest[3]{};
    float best[3] = {radius * radius, radius * radius, radius * radius};
    for (int row = latitude(u.z - radius); row <= top; ++row) {
        for (int col = left; col <= right; ++col) {
            const int bin = row * columns + (col + columns) % columns;
            for (std::size_t j = offsets[bin]; j < offsets[bin + 1]; ++j) {
                const Ray &ray = rays[j];
                const float chord = ray.squared_chord(u);
                if (chord > best[2])
                    continue;
                // 同向多回波采用近处首回波，重复采样不增加覆盖。
                int k = 0;
                while (k < 3 && nearest[k] && ray.squared_chord(*nearest[k]) > 1e-10f)
                    ++k;
                if (k < 3 && nearest[k]) {
                    if (ray.range < nearest[k]->range)
                        nearest[k] = &ray;
                    continue;
                }
                k = 2;
                while (k > 0 && chord < best[k - 1]) {
                    nearest[k] = nearest[k - 1];
                    best[k] = best[k - 1];
                    --k;
                }
                nearest[k] = &ray;
                best[k] = chord;
            }
        }
    }
    if (!nearest[0] || best[0] >= near_chord * near_chord)
        return;
    const float margin = 0.045f + d * 0.012f;
    if (std::abs(nearest[0]->range - d) <= margin) {
        ++result.support;
    } else if (nearest[2] && best[2] < spread * spread) {
        if (nearest[0]->range > d + margin && nearest[1]->range > d + margin &&
            nearest[2]->range > d + margin)
            ++result.free;
        if (nearest[0]->range < d - margin && nearest[1]->range < d - margin &&
            nearest[2]->range < d - margin)
            ++result.occluded;
    }
}

std::vector<Evidence> Gate::classify(const Eigen::Vector3d &origin,
                                      const std::vector<Eigen::Vector3d> &points) const {
    std::vector<Evidence> out(points.size());
    if (history_.empty())
        return out;
    std::array<const Scan *, std::size(time_offsets)> scans{};
    for (std::size_t i = 0; i < scans.size(); ++i) {
        const double target = history_.back().stamp - time_offsets[i];
        double best = tolerance_s;
        for (const Scan &scan : history_) {
            const double delta = std::abs(scan.stamp - target);
            if (delta < best) {
                scans[i] = &scan;
                best = delta;
            }
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(points.size() >= 512)
#endif
    for (std::size_t i = 0; i < points.size(); ++i) {
        if ((points[i] - origin).squaredNorm() <= 0.)
            continue;
        Evidence &entry = out[i];
        for (const Scan *scan : scans)
            if (scan)
                scan->vote(points[i], entry);
        entry.stable = entry.support >= 2 && entry.free == 0;
        entry.dynamic = entry.free >= 2 && entry.support < 2;
    }
    return out;
}

void Gate::commit(double stamp, const Eigen::Vector3d &origin,
                  const std::vector<Eigen::Vector3d> &points) {
    if (!history_.empty() && stamp <= history_.back().stamp)
        return;
    const double cutoff = stamp - time_offsets[std::size(time_offsets) - 1] - tolerance_s;
    while (!history_.empty() && history_.front().stamp < cutoff)
        history_.pop_front();
    history_.emplace_back(stamp, origin, points);
}

} // namespace livo_revisit
