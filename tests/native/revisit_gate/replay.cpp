// 读取冻结的世界系回波。这个程序只认识采样时刻、激光原点和激光回波，不读标签。
#include "revisit_gate.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Point = Eigen::Vector3d;

template<typename T>
T read(std::istream &in) {
    T value;
    if (!in.read(reinterpret_cast<char *>(&value), sizeof(value)))
        throw std::runtime_error("unexpected EOF");
    return value;
}

struct Scan {
    double stamp;
    Point origin;
    std::vector<Point> points;
    std::vector<Point> candidates;
};

std::vector<Scan> load(const char *path, int stride) {
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw std::runtime_error("input");
    std::vector<Scan> scans;
    while (input.peek() != EOF) {
        auto &s = scans.emplace_back();
        s.stamp = read<double>(input);
        for (int k = 0; k < 3; ++k)
            s.origin[k] = read<double>(input);
        const auto count = read<std::uint32_t>(input);
        s.points.resize(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            for (int k = 0; k < 3; ++k)
                s.points[i][k] = read<double>(input);
            if (i % stride == 0)
                s.candidates.push_back(s.points[i]);
        }
    }
    return scans;
}

double ms(Clock::time_point t, Clock::time_point u) {
    return std::chrono::duration<double, std::milli>(u-t).count();
}

void replay(const std::vector<Scan> &scans, std::ostream &events, int rounds) {
    std::cout << "round,frame,stamp,input,queries,stable,dynamic,occluded,first_ms,second_ms,commit_ms,total_ms\n";
    std::cout << std::setprecision(16);
    for (int k = 0; k < rounds; ++k) {
        livo_revisit::Gate gate;
        int f = 0;
        for (const auto &s : scans) {
            const auto t = Clock::now();
            auto before = gate.classify(s.origin, s.candidates);
            const auto u = Clock::now();
            auto after = gate.classify(s.origin, s.candidates);
            const auto v = Clock::now();
            gate.commit(s.stamp, s.origin, s.points);
            const auto w = Clock::now();
            int stable = 0, dynamic = 0, occluded = 0;
            for (std::size_t i = 0; i < after.size(); ++i) {
                const auto &a = after[i], &b = before[i];
                if (a.dynamic != b.dynamic || a.stable != b.stable || a.free != b.free ||
                    a.support != b.support || a.occluded != b.occluded)
                    throw std::runtime_error("vote mismatch between silent queries");
                stable += a.stable;
                dynamic += a.dynamic;
                occluded += a.occluded >= 2;
                if (k == 0) {
                    events.put(static_cast<char>(a.support));
                    events.put(static_cast<char>(a.free));
                    events.put(static_cast<char>(a.occluded));
                    events.put(static_cast<char>(a.stable));
                    events.put(static_cast<char>(a.dynamic));
                }
            }
            std::cout << k << ',' << f++ << ',' << s.stamp << ',' << s.points.size() << ','
                      << after.size() << ',' << stable << ',' << dynamic << ',' << occluded << ','
                      << ms(t,u) << ',' << ms(u,v) << ',' << ms(v,w) << ',' << ms(t,w) << '\n';
        }
    }
}
}

int main(int argc, char **argv) {
    if (argc != 5)
        return 2;
    const int stride = std::stoi(argv[3]), rounds = std::stoi(argv[4]);
    if (stride < 1 || rounds < 1)
        return 2;
    auto scans = load(argv[1], stride);
    std::ofstream out(argv[2], std::ios::binary);
    replay(scans, out, rounds);
    out.close();
    return out ? 0 : 1;
}
