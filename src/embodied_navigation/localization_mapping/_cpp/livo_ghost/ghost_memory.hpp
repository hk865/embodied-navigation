#pragma once
#include "ghost_graph.hpp"
#include <array>
#include <fstream>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>

class VoxelMapManager;

namespace livo_ghost {
struct Sweep {
    AnchorFit fit;
    int tested = 0, supported = 0, free = 0, occluded = 0, backed = 0;
    int visible = 0, validated = 0;
    int seeds = 0, largest = 0, moving = 0, paused = 0, recovered = 0, retired = 0;
    int rebuilt = 0, same = 0, frozen = 0, veto = 0;
    double query_ms = 0, graph_ms = 0;
};

class Memory {
  public:
    void configure(const std::string& mode, int workers, bool traces);
    bool active() const { return policy_ != Policy::off; }
    bool blocked(int id) const;
    void examine(VoxelMapManager& map, const Vec& origin, double stamp,
                 const std::vector<Vec>& returns);
    void record(double stamp, int softened, int visual_old, int visual_new);
  private:
    enum class Policy { off, observe, weight, backed, linked, guarded, temporal, views, groups, retire };
    Policy policy_ = Policy::off;
    int workers_ = 1;
    Sweep cycle_;
    struct Replaced { double time; Vec center, normal; };
    std::map<std::array<double,3>,Replaced> places_;
    // 只有短时活动面占用状态表，永久历史只需每个曾分配的 ID 一位。
    std::unordered_map<int,Track> tracks_;
    std::unordered_set<int> held_;
    // 最近三秒的有效见证光心，只按有反证的面分配。
    std::unordered_map<int,std::vector<Vec>> origins_;
    std::vector<std::uint64_t> removed_;
    std::ofstream log_, events_;
    void invalidate(int id);
};
}  // namespace livo_ghost
