#include "embodied_navigation/unified_map_core/temporal_visibility.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace embodied_navigation::unified_map {
namespace {

// 单位方向向量分桶。边长大于最大角门的弦长，查相邻桶即可覆盖接缝和极轴。
// 两侧各留一格空桶，方向分量为 ±1 时也可按固定偏移检查邻域。
constexpr int kScale = 30;
constexpr int kSide = 2 * kScale + 3;
constexpr int kPlane = kSide * kSide;
constexpr double kHitChord = 0.033;
constexpr double kFreeChord = 0.022;

int bucket(const Eigen::Vector3d &d) {
    const auto cell = [](double x) { return 1 + static_cast<int>((x + 1.) * kScale); };
    return cell(d.x()) + kSide * cell(d.y()) + kPlane * cell(d.z());
}

}

TemporalVisibility::IndexedScan TemporalVisibility::index_scan(VisibilityScan scan) {
    IndexedScan idx;
    idx.heads.assign(kSide * kPlane, -1);
    idx.rays.reserve(scan.points_W.size());
    for (const auto &p : scan.points_W) {
        const Eigen::Vector3d v = p - scan.origin_W;
        const double r = v.norm();
        if (!std::isfinite(r) || r <= 0.) continue;
        const Eigen::Vector3d dir = v / r;
        int &head = idx.heads[bucket(dir)];
        idx.rays.push_back({dir, r, head});
        head = static_cast<int>(idx.rays.size()) - 1;
    }
    idx.scan = std::move(scan);
    return idx;
}

TemporalVisibility::Evidence TemporalVisibility::observe(
    const IndexedScan &frame, const Eigen::Vector3d &point_W, double tolerance_m) {
    const Eigen::Vector3d v = point_W - frame.scan.origin_W;
    const double r2 = v.squaredNorm();
    if (!std::isfinite(r2) || r2 <= 0.) return Evidence::Unknown;
    const double r = std::sqrt(r2);
    const Eigen::Vector3d dir = v / r;
    const int center = bucket(dir);
    const double hit_radius2 = std::min(0.25 * 0.25, r2 * kHitChord * kHitChord);
    const double free_radius2 = std::min(0.08 * 0.08, r2 * kFreeChord * kFreeChord);
    double hit = std::numeric_limits<double>::infinity();
    double blocked = std::numeric_limits<double>::infinity();
    bool passed = false;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            const int row = center + dz * kPlane + dy * kSide;
            for (int dx = -1; dx <= 1; ++dx) {
                for (int i = frame.heads[row + dx]; i >= 0; i = frame.rays[i].next) {
                    const auto &beam = frame.rays[i];
                    const double chord2 = r2 * (beam.direction - dir).squaredNorm();
                    if (chord2 > hit_radius2) continue;
                    const double lateral = std::sqrt(chord2);
                    const double residual = beam.range_m - r;
                    // 斜面上非重复采样会带来距离差。穿空证据需更紧的角门及更大的余量。
                    if (std::abs(residual) <= tolerance_m + std::min(0.07, lateral)) {
                        hit = std::min(hit, chord2);
                    } else if (residual < 0.) {
                        blocked = std::min(blocked, chord2);
                    } else if (chord2 <= free_radius2 && residual > tolerance_m + 2. * lateral) {
                        passed = true;
                    }
                }
            }
        }
    }
    // 前景遮挡或邻近表面均阻止沿边缘的远回波投穿空票。每个对照帧至多一票。
    if (hit < blocked) return Evidence::Hit;
    if (std::isfinite(blocked)) return Evidence::Occluded;
    return passed ? Evidence::Free : Evidence::Unknown;
}

double TemporalVisibility::tolerance(double first_sigma, double second_sigma) {
    return 0.02 + 3. * std::hypot(first_sigma, second_sigma);
}

std::optional<VisibilityResult> TemporalVisibility::push(VisibilityScan scan) {
    if (!frames_.empty()) {
        const auto last = frames_.back().scan.stamp_ns;
        // 断流和循环回放时切断时间窗，避免跨轮或跨长盲区比较。
        if (scan.stamp_ns <= last || static_cast<uint64_t>(scan.stamp_ns) -
                                         static_cast<uint64_t>(last) > 500'000'000) {
            reset();
        }
    }
    frames_.push_back(index_scan(std::move(scan)));
    constexpr size_t half = 3;
    if (frames_.size() < 2 * half + 1) return std::nullopt;

    const auto &target = frames_[half].scan;
    VisibilityResult result{target.stamp_ns, {}, {}};
    result.hit_masks.resize(target.points_W.size(), 0);
    result.labels.resize(target.points_W.size(), VisibilityLabel::Unknown);
    struct Votes {
        int hits = 0;
        int past_free = 0;
        int future_free = 0;
    };
    std::vector<Votes> votes(target.points_W.size());
    for (size_t t = 0; t < frames_.size(); ++t) {
        if (t == half) continue;
        const auto &frame = frames_[t];
        const double tolerance = TemporalVisibility::tolerance(target.sigma_m, frame.scan.sigma_m);
        // 不确定度已经接近贴墙间距时，放弃该帧的比较，防止阈值变宽造成伪静态。
        if (!std::isfinite(tolerance) || tolerance > 0.24) continue;
        for (size_t i = 0; i < target.points_W.size(); ++i) {
            const auto observation = observe(frame, target.points_W[i], tolerance);
            auto &v = votes[i];
            if (observation == Evidence::Hit) {
                ++v.hits;
                result.hit_masks[i] |= static_cast<uint8_t>(1u << t);
            }
            if (observation == Evidence::Free) ++(t < half ? v.past_free : v.future_free);
        }
    }
    for (size_t i = 0; i < votes.size(); ++i) {
        const auto &v = votes[i];
        const int passes = v.past_free + v.future_free;
        if (passes >= 2 && ((v.past_free && v.future_free) || passes >= v.hits)) {
            result.labels[i] = VisibilityLabel::Dynamic;
        } else if (v.hits >= 3 && passes == 0) {
            result.labels[i] = VisibilityLabel::Static;
        }
    }
    frames_.pop_front();
    return result;
}

void TemporalVisibility::reset() {
    frames_.clear();
}

VisibilityLabel VisibilityVotes::label() const {
    if (free >= 2) return VisibilityLabel::Dynamic;
    if (hits >= 2 && !free) return VisibilityLabel::Static;
    return VisibilityLabel::Unknown;
}

namespace {
// 10 Hz 下不跨半个周期借帧。用真实时间戳处理丢帧，禁止按下标错移锚点。
constexpr int64_t kAnchorToleranceNs = 45'000'000;
constexpr int64_t kStreamGapNs = 500'000'000;
}

CausalVisibility::CausalVisibility(int max_age_ms)
    : horizon_ns_(static_cast<int64_t>(max_age_ms) * 1'000'000 + kAnchorToleranceNs) {}

void CausalVisibility::reset() { history_.clear(); }

void CausalVisibility::append(VisibilityScan scan) {
    const int64_t t = scan.stamp_ns;
    if (!history_.empty() && (t <= history_.back().scan.stamp_ns ||
                              t - history_.back().scan.stamp_ns > kStreamGapNs))
        reset();
    while (!history_.empty() && t - history_.front().scan.stamp_ns > horizon_ns_)
        history_.pop_front();
    history_.push_back(TemporalVisibility::index_scan(std::move(scan)));
}

std::vector<VisibilityVotes> CausalVisibility::evaluate(
    const VisibilityScan &probes, const AgesMs &ages_ms) const {
    using Evidence = TemporalVisibility::Evidence;
    std::vector<VisibilityVotes> result(probes.points_W.size());
    for (auto &row : result) row.missing = 3;
    if (history_.empty() || probes.stamp_ns <= history_.back().scan.stamp_ns ||
        probes.stamp_ns - history_.back().scan.stamp_ns > kStreamGapNs)
        return result;
    std::array<const TemporalVisibility::IndexedScan *, 3> used{};
    size_t count = 0;
    for (int age : ages_ms) {
        const int64_t wanted = probes.stamp_ns - static_cast<int64_t>(age) * 1'000'000;
        const TemporalVisibility::IndexedScan *best = nullptr;
        int64_t distance = kAnchorToleranceNs + 1;
        for (const auto &frame : history_) {
            const auto diff = std::abs(frame.scan.stamp_ns - wanted);
            if (diff < distance) {
                best = &frame;
                distance = diff;
            }
        }
        // 短间隔设置可能重复选中同一扫描，同一历史帧最多一票。
        if (!best || std::find(used.begin(), used.end(), best) != used.end()) continue;
        used[count++] = best;
        const double tol = TemporalVisibility::tolerance(probes.sigma_m, best->scan.sigma_m);
        if (!std::isfinite(tol) || tol > 0.24) continue;
        for (size_t i = 0; i < result.size(); ++i) {
            auto &row = result[i];
            const auto ev = TemporalVisibility::observe(*best, probes.points_W[i], tol);
            if (ev == Evidence::Unknown) continue;
            --row.missing;
            row.hits += ev == Evidence::Hit;
            row.free += ev == Evidence::Free;
            row.occluded += ev == Evidence::Occluded;
        }
    }
    return result;
}

}
