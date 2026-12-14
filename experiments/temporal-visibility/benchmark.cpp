#include "benchmark.hpp"

namespace {
template <class T> void read_exact(std::istream &in, T *dest, size_t count = 1) {
    if (!in.read(reinterpret_cast<char *>(dest), sizeof(T) * count))
        throw std::runtime_error("truncated scan");
}

// 预录格式为小端有符号纳秒、三个双精度原点坐标、无符号 32 位点数，随后是连续单精度三元组。
void replay(const char *path, std::ostream &out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open input");
    const std::streamoff end = std::filesystem::file_size(path);
    Results stats;
    Trial trial(stats);
    while (in.peek() != std::char_traits<char>::eof()) {
        Frame frame;
        auto &s = frame.scan;
        read_exact(in, &s.stamp_ns);
        read_exact(in, s.origin_W.data(), 3);
        uint32_t n;
        read_exact(in, &n);
        // 预先核查外部录包帧长，避免截断、错位输入触发异常内存分配。
        if (!s.origin_W.allFinite() || n == 0 || int64_t(n) * 12 > end - std::streamoff(in.tellg()))
            throw std::runtime_error("bad scan");
        std::vector<float> xyz(3ULL * n);
        read_exact(in, xyz.data(), xyz.size());
        s.points_W.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            Vec p = Eigen::Map<Eigen::Vector3f>(xyz.data() + 3ULL * i).cast<double>();
            if (!p.allFinite()) throw std::runtime_error("nonfinite scan");
            s.points_W.push_back(p);
        }
        auto &h = trial.history;
        if (!h.empty()) {
            const auto gap = s.stamp_ns - h.back().scan.stamp_ns;
            if (gap <= 0) throw std::runtime_error("unordered scan");
            if (gap > 500000000LL) {
                while (!h.empty()) trial.pop(false);
                trial.window.reset();
            }
        }
        trial.push(std::move(frame));
        while (h.size() > 7 && h.back().scan.stamp_ns - h.front().scan.stamp_ns >= 1500000000LL)
            trial.pop(true);
    }
    while (!trial.history.empty()) trial.pop(false);
    for (size_t i = 0; i < arms.size(); ++i) stats[i].write(out, "replay", arms[i]);
}
} // 匿名命名空间

int main(int argc, char **argv) try {
    std::ofstream out("geometry.csv"), diag("spectrum.csv");
    out.exceptions(std::ios::badbit | std::ios::failbit);
    diag.exceptions(std::ios::badbit | std::ios::failbit);
    out << "scene,arm,input,centers,holdout,ss,sd,su,ds,dd,du,raw_s,raw_d,raw_u,"
           "tested_s,tested_d,tested_u,repeat_s,repeat_d,repeat_u,p50_ms,p95_ms\n";
    diag << "scene,seed,arm,static_candidates,min_candidate,min_selected,x_weak_projection,status\n";
    for (const auto &scene : scenes) {
        Results stats;
        for (int seed : {17, 42, 87}) {
            std::mt19937 rng(seed);
            Trial trial(stats);
            for (int k = 0; k < 21; ++k) trial.push(simulate(scene, k, rng));
            const Frame &center = trial.history[10];
            for (size_t i = 0; i < arms.size(); ++i)
                corridor(scene, center, center.labels[i], arms[i], seed, diag);
            while (!trial.history.empty()) trial.pop(false);
        }
        for (size_t i = 0; i < arms.size(); ++i) {
            if (stats[i].centers != 45) throw std::runtime_error("missing center scans");
            stats[i].write(out, scene.name, arms[i]);
        }
    }
    if (argc > 1) replay(argv[1], out);
    out.close();
    diag.close();
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
