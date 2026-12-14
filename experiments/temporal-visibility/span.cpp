#include "benchmark.hpp"

namespace {
constexpr int kFirst = 9, kLast = 11;

void compare(const Scene &scene, int seed, const std::deque<Frame> &frames, int stride,
             std::array<Metrics, 3> &joint, std::ostream &spectrum) {
    // 轮流推进不同相位的窗口。每个原始时刻只入队一次，热身后每 100 毫秒交付一帧。
    std::vector<TemporalVisibility> phases(stride);
    auto &stats = joint.at(stride - 1);
    for (int k = 0; k < int(frames.size()); ++k) {
        const auto start = Clock::now();
        const auto result = phases[k % stride].push(frames[k].scan);
        const int center = k - 3 * stride;
        if (center < kFirst || center > kLast) continue;
        const auto &f = frames.at(center);
        if (!result || result->stamp_ns != f.scan.stamp_ns ||
            result->labels.size() != f.labels[Causal].size())
            throw std::runtime_error("中心帧错位");
        auto labels = joint_labels(f.labels[Causal], result->labels);
        stats.runtime.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        if (stride == 1 && labels != f.labels[Joint]) throw std::runtime_error("与原交集结果不一致");
        stats.score(f, labels, nullptr);
        if (center == 10) {
            const auto arm = "joint_" + std::to_string(stride);
            corridor(scene, f, labels, arm.c_str(), seed, spectrum);
        }
    }
}
}

int main() {
    std::ofstream out("span.csv"), diag("spectrum.csv");
    out.exceptions(std::ios::badbit | std::ios::failbit);
    diag.exceptions(std::ios::badbit | std::ios::failbit);
    out << "scene,arm,centers,ss,sd,su,ds,dd,du,p50_ms\n";
    diag << "scene,seed,arm,static_candidates,min_candidate,min_selected,x_weak_projection,status\n";
    for (const auto &scene : scenes) {
        Results original;
        Metrics causal;
        std::array<Metrics, 3> joint;
        for (int seed : {17, 42, 87}) {
            std::mt19937 rng(seed);
            Trial baseline(original);
            for (int k = 0; k < 21; ++k) baseline.push(simulate(scene, k, rng));
            const auto &frames = baseline.history;
            for (int k = kFirst; k <= kLast; ++k) causal.score(frames[k], frames[k].labels[Causal], nullptr);
            corridor(scene, frames[10], frames[10].labels[Causal], "causal", seed, diag);
            for (int stride = 1; stride <= 3; ++stride)
                compare(scene, seed, frames, stride, joint, diag);
        }
        auto write = [&](Metrics &metrics, const std::string &arm) {
            if (metrics.centers != 9) throw std::runtime_error("中心帧数量不匹配");
            out << scene.name << ',' << arm << ',' << metrics.centers;
            for (int row : {0, 1}) for (auto n : metrics.matrix[row]) out << ',' << n;
            out << ',';
            if (!metrics.runtime.empty()) {
                std::sort(metrics.runtime.begin(), metrics.runtime.end());
                out << metrics.runtime.at(4);
            }
            out << '\n';
        };
        write(causal, "causal");
        for (int stride = 1; stride <= 3; ++stride)
            write(joint[stride - 1], "joint_" + std::to_string(stride));
    }
    out.close();
    diag.close();
}
