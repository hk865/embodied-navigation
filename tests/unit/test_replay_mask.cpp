#include "replay_mask.hpp"

#include <fstream>
#include <stdexcept>
#include <vector>

namespace {
struct P { double x, y, z; };
using Cloud = std::vector<P>;
using Mask = fastlivo_replay::ReplayMask;
void require(bool ok) {
    if (!ok) throw std::logic_error("掩码检查失败");
}

template <typename Action>
void rejected(Action action) {
    try { action(); } catch (const std::runtime_error &) { return; }
    throw std::logic_error("未拒绝错误的文件或时间序列");
}
}

int main(int argc, char **argv) {
    require(argc == 2);
    const auto load = [&](const char *body) {
        std::ofstream(argv[1]) << "LIDAR_LOCAL_METERS " << body;
        Mask mask;
        mask.load(argv[1]);
        return mask;
    };
    rejected([&] { load("2 0 10 0 10 0"); });
    rejected([&] { load("1 1 10 1 0 0"); });
    rejected([&] { load("1 1 10 1 0 0 0 99"); });
    rejected([&] { load("1 0 10 1 0 0 0"); });
    auto mask = load("2 5 10 5 0 0 0 1 0 0 2 0 0 2.001 0 0 3 0 0 20 0");
    Cloud original{{.01,0,0}, {.99,0,0}, {1.01,0,0}, {2,0,0}, {3.021,0,0}};
    Cloud scan = original;
    mask.filter(9, scan);
    require(scan.size() == 5 && mask.used() == 0);
    mask.filter(10, scan);
    // 仅首条可剔除。第二条对应两点、第三四条对应同一点、末条超出门限。
    require(mask.removed == 1 && mask.affected == 1 && mask.misses == 1);
    require(scan.size() == 4 && original.size() == 5);
    for (size_t i = 0; i < scan.size(); ++i) require(scan[i].x == original[i + 1].x);
    require(std::abs(mask.squared_distance - 1e-4) < 1e-12);
    rejected([&] { mask.filter(11, scan); });
    mask.filter(20, scan);
    mask.filter(21, scan);
    require(mask.used() == 2 && scan.size() == 4);
    Cloud one{{0, 0, 0}};
    rejected([&] { load("1 1 10 1 0 0 0").filter(10, one); });
}
