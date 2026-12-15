#pragma once

#include "live_map_shm.hpp"
#include <Eigen/Core>
#include <optional>
#include <unordered_set>

namespace embodied_navigation::live_frontend {

// 每次扫描固定一份只读 LVFT 快照。前端历史命名中的 point_w 实际在 camera_init 系。
class LiveSurfaceFrame {
  public:
    using Vec = Eigen::Vector3d;
    using Snapshot = live_map_shm::LiveFrontendFeaturesSnapshot;
    struct Factor {
        Vec normal, center;
        double offset, residual, variance;
        uint64_t physical_group_hash; // 跨来源去重使用，与本地图编号分开
    };

    void prepare(const Snapshot *snapshot, int64_t scan_ns);
    bool hasPriors() const { return !planes_.empty(); }
    bool hasBoxes() const { return boxes_ != nullptr; }
    size_t lastScanPriorCount() const { return scan_prior_count_; }
    bool excluded(const Vec &point_odom) const {
        if (!boxes_) return false;
        const Vec world = rotation_ * point_odom + translation_;
        return boxes_->point_in_dynamic_exclusion(world.x(), world.y(), world.z(), scan_ns_);
    }

    // 每轮只给未匹配点补约束，限制查询次数、总行数和单个物理面的贡献。
    template <class Points, class Emit>
    void addPriors(const Points &points, const std::vector<unsigned char> &matched, Emit emit) const {
        // 兼容已提供里程计系点的独立调用者。
        addPriors(points, matched, [](const auto &p) { return p.point_w; },
                  [&](size_t i, const Factor &f) { emit(i, f); return true; });
    }

    template <class Points, class Project, class Emit>
    void addPriors(const Points &points, const std::vector<unsigned char> &matched,
                   Project project, Emit emit) const {
        if (!hasPriors()) return;
        constexpr size_t max_queries = 256, max_rows = 32;
        const size_t stride = (points.size() + max_queries - 1) / max_queries;
        std::unordered_set<uint64_t> groups;
        for (size_t i = 0; i < points.size() && groups.size() < max_rows; i += stride) {
            if (matched[i]) continue;
            const auto factor = match(project(points[i]));
            if (factor && !groups.count(factor->physical_group_hash) && emit(i, *factor)) {
                groups.insert(factor->physical_group_hash);
                ++scan_prior_count_;
            }
        }
    }

  private:
    struct Plane {
        uint64_t group;
        Vec normal, center, low_world, high_world, tangent_u, tangent_v;
        double offset, confidence;
        Eigen::Matrix3d covariance;
    };
    std::optional<Factor> match(const Vec &point_odom) const;

    const Snapshot *boxes_ = nullptr;
    int64_t scan_ns_ = 0;
    mutable size_t scan_prior_count_ = 0;
    Eigen::Matrix3d rotation_;
    Vec translation_;
    std::vector<Plane> planes_;
};

}
