#pragma once

#include "diagnostics.h"
#include "value_trace.hpp"
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <unordered_map>
#include <vector>

namespace livo_visual {

// 单相机串行回放专用。地址仅作进程内索引，跨运行摘要只使用创建顺序和输入行号。
class Trace {
    using Id = std::uint64_t;
    struct Used { Id point; int reference; };
    struct Step {
        int level, iteration;
        bool valid, rolled_back;
        std::vector<int> counts;
    };

    static constexpr Id basis = 14695981039346656037ULL;
    static Id mix(Id h, Id word) { return (h ^ word) * 1099511628211ULL; }
    static void open(std::ofstream& stream, const char* path, const char* header) {
        stream.exceptions(std::ios::badbit | std::ios::failbit);
        stream.open(path);
        stream << std::setprecision(17) << header << '\n';
    }
    void event(std::initializer_list<Id> words) {
        for (const auto word : words) order_ = mix(order_, word);
    }

    std::ofstream digest_, sources_, candidates_, uses_;
    std::unordered_map<const void*, Id> ids_;
    std::vector<int> origins_;
    std::vector<Used> selected_;
    std::vector<Step> steps_;
    Id lidar_ = 0, next_ = 0, order_ = basis;
    int frame_ = 0, created_ = 0, candidates_count_ = 0;
    double relative_ = 0;
    bool active_ = false, detail_ = false;

  public:
    void begin(int frame, double relative, int grids, bool measurement_only) {
        active_ = !measurement_only;
        if (!active_) return;
        if (!digest_.is_open()) {
            detail_ = livo_value::detail();
            open(digest_, "visual_digest.csv",
                 "frame,lidar_frame,relative_s,updated,candidates,accepted,created,solves,patch_uses,pixels,"
                 "rolled_back,retained_uses,order_hash,state_hash,cov_hash");
            if (detail_) {
                open(sources_, "visual_sources.csv", "frame,lidar_frame,point,grid,pv_row");
                open(candidates_, "visual_candidates.csv",
                     "frame,grid,point,ref_frame,status,solver_row,search_level");
                open(uses_, "visual_uses.csv",
                     "frame,level,iteration,valid,rolled_back,patch_uses,pixels,solver_mask");
            }
        }
        frame_ = frame;
        lidar_ = livo_value::frame();
        relative_ = relative;
        order_ = basis;
        created_ = candidates_count_ = 0;
        selected_.clear();
        steps_.clear();
        origins_.assign(grids, -1);
    }

    // 按实际胜出的图像格写入来源。射线从平面补查时没有本帧激光输入行。
    void source(int grid, int row) {
        if (active_) origins_[grid] = row;
    }
    void create(const void* pt, int grid) {
        if (!active_) return;
        const Id id = ++next_;
        ids_[pt] = id;
        ++created_;
        const int row = origins_[grid];
        event({1, id, Id(grid), Id(row)});
        if (detail_) sources_ << frame_ << ',' << lidar_ << ',' << id << ',' << grid << ',' << row << '\n';
    }

    // 候选以图像格的胜出点为单位。入选行与视觉子图顺序一致；未入选不分配求解行。
    // 0 入选，1 深度不连续，2 无法向，3 视角不符，4 相关性过低，5 光度误差超限。
    void candidate(const void* pt, int grid, int reference, int status, int row = -1, int level = -1) {
        if (!active_) return;
        const Id id = ids_.at(pt);
        ++candidates_count_;
        if (row >= 0) selected_.push_back({id, reference});
        event({2, id, Id(grid), Id(reference), Id(status), Id(row), Id(level)});
        if (detail_) candidates_ << frame_ << ',' << grid << ',' << id << ',' << reference
                                 << ',' << status << ',' << row << ',' << level << '\n';
    }

    // 记录真正执行了状态加法的步骤。原程序在误差上升时恢复上一步的线性化点。
    void solve(int level, int iteration, bool valid, const std::vector<int>& counts) {
        if (!active_) return;
        steps_.push_back({level, iteration, valid, false, counts});
        event({3, Id(level), Id(iteration), Id(valid)});
        for (std::size_t i = 0; i < counts.size(); ++i) {
            if (!counts[i]) continue;
            const auto& item = selected_[i];
            event({4, Id(i), item.point, Id(item.reference), Id(counts[i])});
        }
    }
    void rollback(int level) {
        if (active_ && !steps_.empty() && steps_.back().level == level) {
            steps_.back().rolled_back = true;
            event({5, Id(level), Id(steps_.back().iteration)});
        }
    }

    template <class State>
    void finish(const State& state, bool updated) {
        if (!active_) return;
        int rolled = 0, patches = 0, pixels = 0, retained = 0;
        for (const auto& step : steps_) {
            int n = 0, m = 0;
            for (int count : step.counts) {
                n += count > 0;
                m += count;
            }
            patches += n;
            pixels += m;
            rolled += step.rolled_back;
            if (step.valid && !step.rolled_back) retained += n;
            if (detail_) {
                uses_ << frame_ << ',' << step.level << ',' << step.iteration << ',' << step.valid
                      << ',' << step.rolled_back << ',' << n << ',' << m << ',';
                // 首位固定为字母，避免表格工具把含前导零的掩码误作整数。
                uses_ << 'b';
                for (int count : step.counts) uses_ << (count ? '1' : '0');
                uses_ << '\n';
            }
        }
        livo_value::Digest cov;
        cov.matrix(state.cov);
        const Id state_hash = livo_value::trace().state_hash(state);
        digest_ << frame_ << ',' << lidar_ << ',' << relative_ << ',' << updated << ','
                << candidates_count_ << ',' << selected_.size() << ',' << created_ << ','
                << steps_.size() << ',' << patches << ',' << pixels << ',' << rolled << ','
                << retained << ',' << order_ << ',' << state_hash << ',' << cov.hash << '\n';
        active_ = false;
    }
};

inline Trace& trace() {
    static Trace instance;
    return instance;
}
}  // namespace livo_visual
