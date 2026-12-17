#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace livo_origin {
// 仅供单进程、串行回放的 OUST64 普通点模式。包号与行号从零开始。
// 时间采用原消息的整数时间戳和原始 t，不能从经过切包的浮点偏移反推。
class Trace {
    struct Packet {
        std::uint64_t stamp;
        std::vector<std::uint32_t> offsets;
        std::vector<unsigned char> consumed;
    };
    using Link = std::pair<std::uint32_t, std::uint32_t>;
    std::vector<Packet> packets_;
    std::vector<Link> links_;
    std::ofstream out_;
    bool tagging_ = false;

public:
    void begin(std::uint64_t header, std::size_t count) {
        tagging_ = packets_.empty() || header < packets_.front().stamp + 12000000000ULL;
        if (!tagging_) return;
        // 两个临时字段仅承载可精确表示的小整数，超过范围后不能静默别名。
        if (count > (1u << 24) || packets_.size() >= (1u << 24))
            throw std::runtime_error("origin tag overflow");
        packets_.push_back({header, std::vector<std::uint32_t>(count),
                            std::vector<unsigned char>(count)});
    }

    template<class Point>
    void tag(Point& point, std::uint32_t index, std::uint32_t offset) {
        if (!tagging_) return;
        packets_.back().offsets[index] = offset;
        // 预处理在该路径显式置零。随实际点一起排序和切包，去畸变仅改坐标。
        point.normal_x = static_cast<float>(packets_.size());
        point.normal_y = static_cast<float>(index);
    }

    template<class Cloud>
    void restore(Cloud& input) {
        links_.clear();
        if (packets_.empty()) return;
        links_.reserve(input.size());
        for (auto& point : input.points) {
            const auto slot = static_cast<std::uint32_t>(point.normal_x);
            const auto index = static_cast<std::uint32_t>(point.normal_y);
            point.normal_x = point.normal_y = 0.0f;
            links_.emplace_back(slot, index);
        }
    }

    template<class Filter, class Cloud>
    void record(std::uint64_t stamp, const Filter& filter, const Cloud& input, const Cloud& output) {
        if (packets_.empty() || stamp >= packets_.front().stamp + 12000000000ULL) return;
        // PCL 按叶线性键升序写出重心。直接使用本次滤波器的格坐标和乘子，
        // 无须为整个包围盒分配稠密叶表，也不对重心做易越界的逆向取整。
        const auto base = filter.getMinBoxCoordinates();
        const auto mul = filter.getDivisionMultiplier();
        std::vector<Link> sorted;
        sorted.reserve(input.size());
        for (std::uint32_t i = 0; i < input.size(); ++i) {
            const auto& p = input.points[i];
            const auto cell = filter.getGridCoordinates(p.x, p.y, p.z);
            sorted.emplace_back(static_cast<std::uint32_t>((cell - base).dot(mul)), i);
        }
        std::sort(sorted.begin(), sorted.end());
        if (!out_.is_open()) {
            out_.exceptions(std::ios::failbit | std::ios::badbit);
            out_.open("raw_links.csv");
            out_ << "stamp_ns,scan_index,packet,index,time_ns,packet_ns\n";
        }
        std::size_t row = 0;
        for (std::size_t a = 0, b; a < sorted.size(); a = b) {
            b = a + 1;
            while (b < sorted.size() && sorted[b].first == sorted[a].first) ++b;
            if (b-a < filter.getMinimumPointsNumberPerVoxel()) continue;
            if (row >= output.size()) throw std::runtime_error("origin row overflow");
            for (auto j = a; j < b; ++j) {
                const auto [slot, index] = links_.at(sorted[j].second);
                if (!slot) throw std::runtime_error("missing origin tag");
                auto& packet = packets_.at(slot-1);
                if (packet.consumed.at(index)) throw std::runtime_error("duplicate origin");
                packet.consumed[index] = 1;
                out_ << stamp << ',' << row << ',' << slot-1 << ',' << index << ','
                     << packet.stamp + packet.offsets[index] << ',' << packet.stamp << '\n';
            }
            ++row;
        }
        if (row != output.size()) throw std::runtime_error("origin coverage mismatch");
        out_.flush();
    }
};

inline Trace& trace() {
    static Trace trace;
    return trace;
}
}  // namespace livo_origin
