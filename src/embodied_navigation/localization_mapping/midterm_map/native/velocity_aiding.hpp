#pragma once

#include <fast_livo2_core/core/voxel_map.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace fastlivo_backend {
// 仅消费上次已发布激光帧以后、当前帧时刻及以前的最近观测，不复用陈旧速度。
class AidingStream {
    using Observation = VoxelMapManager::VelocityObservation;
    struct Row { double stamp; Observation observation; };
    std::vector<Row> rows;
    size_t next = 0;
  public:
    AidingStream(const std::filesystem::path &directory, bool enabled, bool wheel) {
        if (!enabled)
            return;
        std::ifstream input(directory / (wheel ? "proprio.txt" : "visual.txt"));
        Row row{};
        if (wheel) {
            std::ifstream axis(directory / "forward.txt");
            auto &a = row.observation.axis_body;
            if (!(axis >> a.x() >> a.y() >> a.z()) || std::abs(a.norm()-1) > 1e-6)
                throw std::runtime_error("invalid wheel axis");
        }
        auto &v = row.observation.velocity_body;
        while (input >> row.stamp) {
            if (!(input >> v.x() >> v.y() >> v.z() >> row.observation.sigma) ||
                !(row.observation.sigma > 0) || !v.allFinite() ||
                (!rows.empty() && row.stamp <= rows.back().stamp))
                throw std::runtime_error("invalid velocity");
            rows.push_back(row);
        }
        if (!input.eof() || rows.empty())
            throw std::runtime_error("invalid aiding stream");
    }

    Observation take(double previous, double now) {
        Observation out{};
        while (next < rows.size() && rows[next].stamp <= now) {
            if (previous > 0 && rows[next].stamp > previous)
                out = rows[next].observation;
            ++next;
        }
        return out;
    }
};

} // 命名空间 fastlivo_backend
