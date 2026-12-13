#include <plan_env/planner_voxel_block.h>
#include <cassert>
#include <cmath>
#include <string>

using namespace embodied_navigation::live_map_shm;

int main(int argc, char **argv) {
    assert(argc == 4);
    const int64_t start = 2000000000;
    PlannerVoxelBlock block;
    block.configureLive(argv[1], .19, .10, .15);
    assert(block.refresh(start));
    assert(block.generation() == 1 && block.poseRevision() == 7 && block.token == argv[3]);
    assert(block.query({-1.875, 1.125, -.875}, false) == -1);
    assert(block.query({-1.875, 1.125, -.875}, true) == 1);
    assert(block.query({-2.001, 1.125, -.875}, true) == -1);

    // 距离场在 x 方向斜率为 1，插值距离为 0.125 米。
    Eigen::MatrixXd grad = Eigen::MatrixXd::Zero(3, 1);
    double cost = 0.;
    block.addEsdfCost({-1.75, 1.25, .125}, .2, cost, grad.col(0));
    assert(std::abs(cost - std::pow(.075, 3)) < 1e-10);
    assert(std::abs(grad(0, 0) + 3 * .075 * .075) < 1e-10);
    assert(grad(1, 0) == 0 && grad(2, 0) == 0);

    // 动态占据只影响带机身包络的检查。按半秒和一秒间隔分别插值，并保留高度层。
    const Eigen::Vector3d initial(-1., 1.75, .125);
    assert(block.query(initial, false) == 0 && block.query(initial, true) == 1);
    assert(block.query({-.72, 1.75, .125}, true) == 1);
    assert(block.query({-.70, 1.75, .125}, true) == 0);
    assert(block.query({-.5, 1.75, .125}, true, .25) == 1);
    assert(block.query({-.5, 1.75, .625}, true, .25) == 0);
    assert(block.query({2.25, 1.75, .125}, true, 2.5) == 1);
    assert(block.query({2.5, 1.75, .125}, true, 3.) == 1);
    assert(block.query({2.5, 1.75, .125}, true, 3.01) == 0);
    assert(!block.refresh(start + 500000000));
    assert(block.query(initial, true) == 0 && block.query({0., 1.75, .125}, true) == 1);

    // 同一读端连续接收重投影请求和下一帧恢复，切换分辨率、窗口与数据后不保留旧摘要。
    LivePlannerShmWriter writer;
    assert(writer.open(argv[1], 2048, 2));
    std::vector<int8_t> labels(8, 0);
    labels[7] = 1;
    const std::vector<float> distances(8, 1.f);
    for (const uint32_t flags : {kFlagReprojectRequired, 0U}) {
        assert(writer.write(8, start + 500000000, {5., 5., 5.}, .1, {2, 2, 2}, flags,
                            labels.data(), labels.data(), distances.data(), nullptr, 0));
        const bool changed = block.refresh(start + 500000000);
        if (flags) {
            assert(!changed && block.generation() == 1 && block.token == argv[3]);
            assert(block.query({0., 1.75, .125}, true) == 1);
        } else {
            assert(changed && block.generation() == 3 && block.poseRevision() == 8);
            assert(block.token.empty() && block.resolution() == .1);
            assert(block.query(initial, false) == -1);
            assert(block.query({5.15, 5.15, 5.15}, false) == 1);
            assert(block.query({5.05, 5.05, 5.05}, true) == 0);
            cost = 0;
            block.addEsdfCost({5.08, 5.08, 5.05}, .2, cost, grad.col(0));
            assert(cost == 0);
        }
    }

    PlannerVoxelBlock fallback;
    fallback.load(argv[2]);
    assert(!fallback.refresh(start) && fallback.generation() == 0);
    assert(fallback.token == std::string(64, 'f'));
    assert(fallback.query({.5, .5, .5}, false) == 0);
    assert(fallback.query({.5, .5, .5}, true) == 1);
}
