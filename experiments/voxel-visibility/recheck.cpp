#include "matching.hpp"
#include "plane_retirement.hpp"
#include <deque>

// 诊断反事实：固定末帧残留平面，检查最后二十个没有前景的时刻中，
// 有多少帧的实际射线按 D 的几何门仍能穿空。不给地图补票或改变匹配。
int main() {
    using namespace plane_probe;
    using namespace embodied_navigation::live_frontend::plane_retirement;
    std::cout << "scene,ghosts,three_or_more,one_or_two,no_pass\n";
    for (const auto &scene : ray_scene::scenes) {
        Counts stats;
        size_t frequent = 0, rare = 0, absent = 0;
        for (int seed : holdout.seeds) {
            std::deque<std::pair<Vec,Cloud>> tail;
            generate(scene, holdout, seed, [&](int, double, const Vec &o, const Cloud &cloud,
                                               const std::vector<int> &truth, const Cells &) {
                if (std::count(truth.begin(), truth.end(), 0)) tail.clear();
                else tail.emplace_back(o,cloud);
                if (tail.size()>20) tail.pop_front();
            });
            if (tail.size()!=20) throw std::logic_error("missing clear tail");
            test(scene,seed,stats,[&](const VoxelOctoTree &node, bool ghost) {
                if (!ghost) return;
                const auto &p = *node.plane_ptr_;
                const auto k = key(p.center_);
                ClearedRayEvidence ray;
                ray.voxel_center_W = side * Vec(k.x+0.5,k.y+0.5,k.z+0.5);
                VoxelMapConfig cfg{};
                cfg.dept_err_ = 0.02;
                cfg.sigma_num_ = 3.;
                const double margin = normal_margin(p,cfg);
                int frames = 0;
                for (const auto &[origin, points] : tail) {
                    ray.origin_W = origin;
                    for (const auto &hit : points) {
                        ray.ray_hit_W = hit;
                        if (crosses(node,ray,0.5*side,margin)) {
                            ++frames;
                            break;
                        }
                    }
                }
                if (frames>=3) ++frequent;
                else if (frames>0) ++rare;
                else ++absent;
            });
        }
        std::cout << scene.name << ',' << stats.ghosts << ',' << frequent << ','
                  << rare << ',' << absent << '\n';
    }
}
