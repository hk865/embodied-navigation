#include "scene.hpp"

// 用同一组输入比较最小安全补丁和完整视觉补丁。
int main() {
    Scene sc;
    sc.prepare();
    auto &m = sc.manager;
    auto *pt = m.visual_submap->voxel_points.at(0);
    const auto previous = sc.state;
    m.total_points = 1;
    m.visual_submap->search_levels.at(0) = 2;
    m.updateState(sc.image, 3);
    verify(!m.last_frame_ekf_updated && (sc.state - previous).norm() == 0, "unsafe patch accepted");
    m.G.setIdentity();
    pt->pos_.z() = -1;
    m.computeJacobianAndUpdateEKF(sc.image);
    verify(!m.last_frame_ekf_updated && sc.state.cov == previous.cov &&
           (sc.state - previous).norm() == 0, "stale gain");
    std::cout << "PASS\n";
}
