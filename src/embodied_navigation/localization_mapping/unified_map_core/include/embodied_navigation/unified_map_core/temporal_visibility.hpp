#pragma once

#include <Eigen/Core>
#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

namespace embodied_navigation::unified_map {

// 已去畸变且在同一局部坐标系表达的完整观测。sigma_m 为该帧的距离标准差，单位米。
struct VisibilityScan {
    int64_t stamp_ns = 0;
    Eigen::Vector3d origin_W = Eigen::Vector3d::Zero();
    std::vector<Eigen::Vector3d> points_W;
    double sigma_m = 0.02;
};

enum class VisibilityLabel : uint8_t { Unknown, Static, Dynamic };

// 时间戳及索引均对应中心帧，每个原始观测保留一个标签。
struct VisibilityResult {
    int64_t stamp_ns = 0;
    std::vector<VisibilityLabel> labels;
    // 低七位对应窗口从早到晚的命中帧，中心位恒为零。
    std::vector<uint8_t> hit_masks;
};

// 只交付有三帧历史和三帧后续观测的中心帧，首尾不补帧。
class TemporalVisibility {
  public:
    std::optional<VisibilityResult> push(VisibilityScan scan);
    void reset();

  private:
    friend class CausalVisibility;
    struct Ray {
        Eigen::Vector3d direction;
        double range_m;
        int next;
    };
    struct IndexedScan {
        VisibilityScan scan;
        std::vector<int> heads;
        std::vector<Ray> rays;
    };
    enum class Evidence { Unknown, Hit, Free, Occluded };
    static double tolerance(double first_sigma, double second_sigma);
    static IndexedScan index_scan(VisibilityScan scan);
    static Evidence observe(const IndexedScan &frame, const Eigen::Vector3d &point_W,
                            double tolerance_m);
    std::deque<IndexedScan> frames_;
};

// 三个过去参照共同判断当前点。遮挡和缺测均不给穿空票，保留各自计数供审计。
struct VisibilityVotes {
    unsigned hits = 0, free = 0, occluded = 0, missing = 0;
    VisibilityLabel label() const;
};

// 使用同一方向索引和距离门，按传感器时间取过去三帧，独立于双侧延迟验证。
class CausalVisibility {
  public:
    using AgesMs = std::array<int, 3>;
    explicit CausalVisibility(int max_age_ms);
    // 只比较历史；所有跨度完成后再一次性追加当前帧。
    std::vector<VisibilityVotes> evaluate(const VisibilityScan &probes, const AgesMs &ages_ms) const;
    void append(VisibilityScan scan);
    void reset();

  private:
    int64_t horizon_ns_;
    std::deque<TemporalVisibility::IndexedScan> history_;
};

}
