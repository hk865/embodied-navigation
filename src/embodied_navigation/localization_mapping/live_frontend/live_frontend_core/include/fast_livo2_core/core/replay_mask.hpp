#pragma once

#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fastlivo_replay {

// 文件只包含首遍在对应采集时刻的激光局部坐标，不向第二遍提供世界系位置或位姿。
class ReplayMask {
    struct Point { double x, y, z; };
    struct Frame { int64_t stamp; std::vector<Point> labels; };
    std::vector<Frame> frames_;
    size_t next_ = 0;

  public:
    size_t total = 0, removed = 0, misses = 0, affected = 0;
    double squared_distance = 0.;
    size_t used() const { return next_; }
    size_t frames() const { return frames_.size(); }

    void load(const std::string &path) {
        std::ifstream file(path);
        std::string magic;
        size_t nframes, nlabels;
        if (!(file >> magic >> nframes >> nlabels) || magic != "LIDAR_LOCAL_METERS" || !nframes)
            throw std::runtime_error("invalid_replay_label_header");
        for (size_t i = 0; i < nframes; ++i) {
            int64_t stamp;
            size_t count;
            if (!(file >> stamp >> count) || stamp <= 0 ||
                (!frames_.empty() && frames_.back().stamp >= stamp))
                throw std::runtime_error("invalid_replay_label_stamp");
            frames_.push_back({stamp, {}});
            for (size_t j = 0; j < count; ++j) {
                Point p;
                if (!(file >> p.x >> p.y >> p.z) || !std::isfinite(p.x) ||
                    !std::isfinite(p.y) || !std::isfinite(p.z))
                    throw std::runtime_error("invalid_replay_label_point");
                frames_.back().labels.push_back(p);
            }
            total += count;
        }
        if (total != nlabels || file >> magic) throw std::runtime_error("invalid_replay_label_size");
    }

    template <typename Cloud>
    void filter(int64_t stamp, Cloud &scan) {
        if (frames_.empty() || stamp < frames_.front().stamp || stamp > frames_.back().stamp) return;
        if (next_ == frames_.size() || stamp != frames_[next_].stamp)
            throw std::runtime_error("replay_label_time_mismatch");
        const auto &labels = frames_[next_++].labels;
        if (labels.empty()) return;
        // 二次传播会改变去畸变和采样格边界。仅当两个方向各有唯一候选才允许移除。
        constexpr double gate2 = 0.02 * 0.02;
        std::vector<size_t> claims(scan.size());
        std::vector<double> distance(scan.size(), -1.);
        for (const auto &label : labels) {
            size_t hits = 0, index = 0;
            double match = 0.;
            for (size_t i = 0; i < scan.size(); ++i) {
                const auto &p = scan[i];
                const double x = p.x - label.x, y = p.y - label.y, z = p.z - label.z;
                const double d2 = x * x + y * y + z * z;
                if (d2 <= gate2) {
                    ++hits;
                    ++claims[i];
                    index = i;
                    match = d2;
                }
            }
            if (hits == 0) ++misses;
            else if (hits == 1) distance[index] = match;
        }
        size_t keep = 0;
        for (size_t i = 0; i < scan.size(); ++i) {
            if (claims[i] == 1 && distance[i] >= 0.) {
                ++removed;
                squared_distance += distance[i];
            } else {
                if (keep != i) scan[keep] = scan[i];
                ++keep;
            }
        }
        if (keep == 0 && !scan.empty()) throw std::runtime_error("replay_removed_entire_scan");
        if (keep < scan.size()) {
            scan.resize(keep);
            ++affected;
        }
    }
};

}
