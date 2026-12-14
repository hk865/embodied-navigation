// 固定相对位姿、同一份首回波，比较既有体素分流与延迟窗口。真值只用于评分。
#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"
#include "embodied_navigation/unified_map_core/selection_and_zupt.hpp"
#include "embodied_navigation/unified_map_core/temporal_visibility.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

using namespace embodied_navigation::unified_map;
using Label = VisibilityLabel;
using Vec = Eigen::Vector3d;
using Clock = std::chrono::steady_clock;

namespace {
constexpr std::array<const char *, 4> arms{"causal", "window", "joint", "endpoints"};
enum Arm { Causal, Window, Joint, Endpoints };
struct Frame {
    VisibilityScan scan;
    // 射线命中面的类别供合成评分使用。0 为可移动前景，1 为横断面门框或后墙，2/3 为侧墙或地面。
    std::vector<int> truth;
    std::array<std::vector<Label>, arms.size()> labels;
};

struct Scene {
    std::string name;
    bool motion = false, crossing = true;
    double wall_x = 1e6;
    bool cold = false, stopped = false, jamb = false, perturb_pose = false;
    double speed = 1.6;
};

// 在首帧坐标系中追踪每一条光束，只保留最近的有效交点。传感器与前景的运动彼此独立。
Frame simulate(const Scene &scene, int k, std::mt19937 &rng) {
    Frame frame;
    auto &scan = frame.scan;
    scan.stamp_ns = (k + 1) * 100000000LL;
    const double time = (k - 10) * 0.1;
    const double y = scene.stopped ? 0.0 : scene.speed * (scene.cold ? k * 0.1 : time);
    const double yaw = scene.motion ? 0.10 * std::sin(2 * time) : 0.0;
    const Vec origin = scene.motion ? Vec(0.40 * time, 0.15 * time, 0) : Vec::Zero();
    scan.origin_W = origin;
    if (scene.perturb_pose) scan.origin_W += Vec(0.024 * std::sin(k), 0.015 * std::cos(k), 0);
    std::uniform_real_distribution<double> jitter(-0.45, 0.45);
    std::normal_distribution<double> noise(0.0, 0.01);
    const double rad = std::acos(-1.0) / 180.0;
    for (int az = -60; az <= 60; ++az) {
        for (int el = -24; el <= 24; ++el) {
            const double a = (az + jitter(rng)) * rad + yaw, b = (el + jitter(rng)) * rad;
            const Vec d(std::cos(a) * std::cos(b), std::sin(a) * std::cos(b), std::sin(b));
            double range = 16.0;
            int hit = -1;
            auto nearer = [&](double r, int id) {
                if (r > 0 && r < range) { range = r; hit = id; }
            };
            nearer((std::copysign(1.60, d.y()) - origin.y()) / d.y(), 2);
            nearer(1.45 / std::abs(d.z()), 3);
            nearer((scene.wall_x - origin.x()) / d.x(), 1);
            const double door = (4.0 - origin.x()) / d.x();
            if (scene.jamb && (origin + door * d).y() > 1.35) nearer(door, 1);
            const double front = (3.10 - origin.x()) / d.x();
            const Vec p = origin + front * d;
            if (scene.crossing && std::abs(p.y() - y) < 0.27 && std::abs(p.z()) < 0.75)
                nearer(front, 0);
            if (hit < 0) continue;
            frame.truth.push_back(hit);
            scan.points_W.push_back(scan.origin_W + (range + noise(rng)) * d);
        }
    }
    return frame;
}

// 只在合成走廊第 11 帧检查纵向退化。向既有选点器提供已知法向，测隔离掩码的作用。
void corridor(const Scene &scene, const Frame &f, const std::vector<Label> &labels,
              const char *arm, int seed, std::ostream &out) {
    std::vector<LidarCandidate> rows;
    for (size_t i = 0; i < labels.size(); ++i) {
        if (labels[i] != Label::Static) continue;
        LidarCandidate row;
        const int hit = f.truth[i];
        const Vec normal = Vec::Unit(std::max(0, hit - 1));
        const Vec point = f.scan.points_W[i] - f.scan.origin_W;
        row.jacobian << point.cross(normal).transpose(), normal.transpose();
        row.residual_m = hit == 0 ? 0.04 : 0.0;
        row.point_var_m2 = 0.0025;
        rows.push_back(row);
    }
    LidarSelectionConfig cfg;
    cfg.max_selected = 320;
    cfg.chi2_gate = 16;
    auto r = select_lidar_and_diagnose(rows, 0.01 * Eigen::Matrix<double, 6, 6>::Identity(), cfg);
    out << scene.name << ',' << seed << ',' << arm << ',' << rows.size() << ','
        << r.evals_candidate(0) << ',' << r.evals_selected(0) << ','
        << r.weak_basis_U_w.row(3).squaredNorm() << ',' << int(r.status) << '\n';
}

using Support = std::unordered_set<VoxelKey, VoxelKeyHash>;
VoxelKey bin(const Vec &p) {
    return {int64_t(std::floor(p.x() / 0.15)), int64_t(std::floor(p.y() / 0.15)),
            int64_t(std::floor(p.z() / 0.15))};
}

struct Metrics {
    // 按静态、动态、无真值分行，按静态、动态、未知分列。
    uint64_t matrix[3][3]{}, tested[3]{}, repeat[3]{};
    std::vector<double> runtime;
    size_t centers = 0, holdouts = 0;
    void score(const Frame &f, const std::vector<Label> &labels, const Support *future) {
        ++centers;
        if (future) ++holdouts;
        for (size_t i = 0; i < labels.size(); ++i) {
            const int row = f.truth.empty() ? 2 : (f.truth[i] == 0);
            const int col = labels[i] == Label::Static ? 0 : (labels[i] == Label::Dynamic ? 1 : 2);
            ++matrix[row][col];
            if (future) {
                ++tested[col];
                repeat[col] += future->count(bin(f.scan.points_W[i]));
            }
        }
    }
    void write(std::ostream &out, const std::string &name, const char *arm) {
        if (!centers) throw std::runtime_error("no complete window: " + name);
        std::sort(runtime.begin(), runtime.end());
        out << name << ',' << arm << ',' << runtime.size() << ',' << centers << ',' << holdouts;
        for (auto &row : matrix) for (auto n : row) out << ',' << n;
        for (auto n : tested) out << ',' << n;
        for (auto n : repeat) out << ',' << n;
        for (double q : {0.5, 0.95})
            out << ',' << runtime[static_cast<size_t>(std::ceil(runtime.size() * q)) - 1];
        out << '\n';
    }
};

// 每个样本独立重建因果历史。旧方法参与相同的中心帧评分，计时则两者均覆盖所有输入。
using Results = std::array<Metrics, arms.size()>;
struct Trial {
    RealtimeDynamicFilter baseline;
    TemporalVisibility window;
    Results &stats;
    std::deque<Frame> history;
    explicit Trial(Results &scores) : stats(scores) {}

    void push(Frame frame) {
        const auto &s = frame.scan;
        const auto t0 = Clock::now();
        const auto split = baseline.classify_and_update(s.origin_W, s.points_W, {}, {}, s.stamp_ns);
        const auto t1 = Clock::now();
        const auto result = window.push(s);
        const auto t2 = Clock::now();
        auto elapsed = [](auto end, auto start) {
            return std::chrono::duration<double, std::milli>(end-start).count();
        };
        stats[Causal].runtime.push_back(elapsed(t1, t0));
        stats[Window].runtime.push_back(elapsed(t2, t1));
        for (auto bit : split.is_dynamic)
            frame.labels[Causal].push_back(bit ? Label::Dynamic : Label::Static);
        history.push_back(std::move(frame));
        if (result) {
            auto &f = history.at(history.size() - 4);
            if (result->stamp_ns != f.scan.stamp_ns || result->labels.size() != f.scan.points_W.size())
                throw std::runtime_error("center index mismatch");
            auto &labels = f.labels;
            labels[Window] = result->labels;
            labels[Joint] = labels[Window];
            for (size_t i = 0; i < labels[Causal].size(); ++i)
                if (labels[Causal][i] == Label::Dynamic) labels[Joint][i] = Label::Dynamic;
        }
        stats[Joint].runtime.push_back(elapsed(Clock::now(), t0));
        if (result) {
            // 探索性附加诊断。只有两端都复现才让已通过交集判定的点参与长期静态谱。
            auto &labels = history.at(history.size() - 4).labels;
            labels[Endpoints] = labels[Joint];
            for (size_t i = 0; i < labels[Endpoints].size(); ++i) {
                auto &label = labels[Endpoints][i];
                if (label == Label::Static && (result->hit_masks.at(i) & 0x41) != 0x41)
                    label = Label::Unknown;
            }
        }
        stats[Endpoints].runtime.push_back(elapsed(Clock::now(), t0));
    }

    // 优先使用中心帧后 1.50 秒的独立观测作为位置重复性检查，只在同一短间隔连续片段内使用。
    void pop(bool permit_holdout) {
        const auto &f = history.front();
        if (!f.labels[Window].empty()) {
            Support occupied;
            const auto dt = history.back().scan.stamp_ns - f.scan.stamp_ns;
            bool check = permit_holdout && dt >= 1500000000LL && dt <= 1700000000LL;
            if (check) {
                for (const Vec &p : history.back().scan.points_W) occupied.insert(bin(p));
            }
            for (size_t arm = 0; arm < arms.size(); ++arm)
                stats[arm].score(f, f.labels[arm], check ? &occupied : nullptr);
        }
        history.pop_front();
    }
};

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
    std::vector<Scene> scenes{
        {"clear", true, false}, {"cross"}, {"cross_move", true},
        {"near_wall", true, true, 3.40}, {"far_wall", true, true, 6.20},
        {"cold", true, true, 1e6, true},
        {"slow", true, true, 1e6, false, false, false, false, 0.5},
        {"stopped", true, true, 1e6, false, true},
        {"jamb", true, true, 1e6, false, false, true},
        {"jamb_clear", true, false, 1e6, false, false, true},
        {"pose_error", true, true, 1e6, false, false, false, true}
    };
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
