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
    };

    void prepare(const Snapshot *snapshot, int64_t scan_ns);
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
        if (planes_.empty()) return;
        constexpr size_t max_queries = 256, max_rows = 32;
        const size_t stride = (points.size() + max_queries - 1) / max_queries;
        std::unordered_set<uint64_t> groups;
        for (size_t i = 0; i < points.size() && groups.size() < max_rows; i += stride) {
            if (matched[i]) continue;
            if (auto factor = match(points[i].point_w, groups)) {
                ++scan_prior_count_;
                emit(i, *factor);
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
    std::optional<Factor> match(const Vec &point_odom, std::unordered_set<uint64_t> &groups) const;

    const Snapshot *boxes_ = nullptr;
    int64_t scan_ns_ = 0;
    mutable size_t scan_prior_count_ = 0;
    Eigen::Matrix3d rotation_;
    Vec translation_;
    std::vector<Plane> planes_;
};

}
