#include "matching.hpp"

int main() {
    using namespace plane_probe;
    std::cout << "scene,front,background,front_matches,background_matches,ghost_planes,other_planes\n";
    for (const auto &scene : ray_scene::scenes) {
        Counts stats;
        for (int seed : ray_scene::holdout.seeds) test(scene,seed,stats,[](const VoxelOctoTree &) {});
        std::cout << scene.name << ',' << stats.moving << ',' << stats.background << ','
                  << stats.moving_matches << ',' << stats.static_matches << ','
                  << stats.ghosts << ',' << stats.other_planes << '\n';
    }
}
