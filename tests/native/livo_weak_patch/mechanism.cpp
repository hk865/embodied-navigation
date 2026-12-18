#include "scene.hpp"
#include <algorithm>

namespace {

void set_axis(VIOManager &m, int axis) {
    // 单独设置一个弱方向，旋转的物理尺度应被折回 1/4。
    m.weak_policy = 2;
    m.lidar_information.diagonal() << 1600.,1600.,1600.,100.,100.,100.;
    m.lidar_information(axis,axis) *= 0.001;
}

void direction_and_exposure() {
    for (int axis : {0, 3, 4}) {
        Scene sc;
        auto &m = sc.manager;
        set_axis(m, axis);
        m.weak_fraction = 0.5;
        m.total_points = m.weak_candidates = m.weak_selected = 20;
        const int rows = m.patch_size_total;
        Eigen::MatrixXd j = Eigen::MatrixXd::Zero(rows*20, 7);
        for (int i = 0; i < 20; ++i) {
            // 前十块是曝光等价梯度，另一组横纵方向相反。
            for (int k = 0; k < rows; ++k) {
                j(i*rows+k, 6) = 42.;
                j(i*rows+k, axis) = i<10 ? 100. : 2.*(k%2)-1.;
            }
        }
        m.chooseWeakPatches(j);
        verify(m.weak_indices.size() == 10 && m.weak_indices.front() == 10, "brightness rejected");
        verify(std::abs(m.weak_lambda_min-0.1)<1e-9, "bad rotation normalization");
        verify(std::abs(m.weak_info_used - (axis == 0 ? 0.4 : 6.4)) < 1e-8, "wrong information");
    }
}

void finite_difference() {
    Scene sc;
    sc.prepare();
    auto &m = sc.manager;
    // 用已知的相机、雷达杆臂与非平凡 IMU 姿态重新表达同一批可见点。
    const M3D rci = Eigen::AngleAxisd(0.23, V3D(1., -2., 1.).normalized()).toRotationMatrix();
    const V3D pci(0.13, -0.25, -0.11);
    m.Rci = rci;
    m.Pci = pci;
    m.Jdphi_dR = rci;
    const V3D pic = -rci.transpose() * pci;
    M3D t;
    t << SKEW_SYM_MATRX(pic);
    m.Jdp_dR = -rci*t;
    sc.state.rot_end = Eigen::AngleAxisd(0.4, V3D::UnitY()).toRotationMatrix();
    sc.state.pos_end = V3D(2., -1., 0.7);
    sc.state.inv_expo_time = 1.12;
    sc.prior = sc.state;
    for (auto *p : m.visual_submap->voxel_points)
        p->pos_ = sc.state.rot_end * (rci.transpose() * (p->pos_ - pci)) + sc.state.pos_end;
    m.exposure_estimate_en = false;
    const auto position_before = sc.state.pos_end;
    // 父实现标量 Exp 在 1e-5 rad 内直接返回单位阵。缩放后应大于其死区。
    const double h = 1e-4;
    for (int axis = 0; axis < 6; ++axis) {
        set_axis(m, axis);
        m.weak_indices.clear();
        m.weak_info_used = m.weak_info_all = 0;
        m.updateState(sc.image, 0, true);
        const double score = m.weak_info_all;
        verify(m.weak_indices.size() == 52 && sc.state.pos_end == position_before &&
               sc.state.cov == sc.prior.cov, "probe must not commit a state");
        Eigen::Matrix<double, DIM_STATE, 1> delta = Eigen::Matrix<double, DIM_STATE, 1>::Zero();
        delta(axis) = h * (axis < 3 ? .25 : 1.);
        const auto plus = sc.state + delta;
        const auto minus = sc.state + (-delta);
        double expected = 0;
        for (auto *pt : m.visual_submap->voxel_points) {
            auto uv = [&](const StatesGroup &s) {
                const V3D q = rci*(s.rot_end.transpose()*(pt->pos_ - s.pos_end)) + pci;
                return sc.camera.world2cam(q);
            };
            const V2D image_motion = (uv(plus) - uv(minus)) / (2*h);
            const V2D center = uv(sc.state);
            for (int dy = -4; dy < 4; ++dy)
                for (int dx = -4; dx < 4; ++dx) {
                    const int x = std::lround(center.x()) + dx;
                    const int y = std::lround(center.y()) + dy;
                    auto I = [&](int du, int dv) {return int(sc.image.at<unsigned char>(y+dv, x+du));};
                    const V2D gradient((I(1,0)-I(-1,0))*.5, (I(0,1)-I(0,-1))*.5);
                    const double g = gradient.dot(image_motion)*sc.state.inv_expo_time;
                    expected += g*g/m.img_point_cov;
                }
        }
        const double diff = std::abs(expected-score)/expected;
        std::cout << "DIRECTION " << axis << " " << expected << " " << score << " " << diff << std::endl;
        verify(diff < 1e-6, "photometric projection incompatible with right perturbation");
    }
}

void compare_to_compacted(Scene &weak) {
    Scene full;
    full.prepare();
    auto &m = full.manager;
    const auto &indices = weak.manager.weak_indices;
    const auto copy = *m.visual_submap;
    m.visual_submap->reset();
    for (int i : indices) {
        auto &selected = *m.visual_submap;
        selected.voxel_points.push_back(copy.voxel_points[i]);
        selected.propa_errors.push_back(copy.propa_errors[i]);
        selected.errors.push_back(copy.errors[i]);
        selected.inv_expo_list.push_back(copy.inv_expo_list[i]);
        selected.warp_patch.push_back(copy.warp_patch[i]);
        selected.search_levels.push_back(copy.search_levels[i]);
    }
    m.total_points = static_cast<int>(indices.size());
    m.computeJacobianAndUpdateEKF(full.image);
    verify((full.state - weak.state).norm() < 1e-12, "indexing changed posterior");
    verify(full.state.cov.isApprox(weak.state.cov, 1e-12), "indexing changed posterior covariance");
    verify(m.H_T_H.isApprox(weak.manager.H_T_H, 1e-12), "indexing changed information");
}

void budget_and_history() {
    Scene grid, weak, vertical;
    for (Scene *sc : {&grid,&weak,&vertical}) {
        sc->prepare();
        auto &m = sc->manager;
        set_axis(m, sc == &vertical ? 4 : 3);
        if (sc == &grid)
            m.weak_policy = 1;
        m.computeJacobianAndUpdateEKF(sc->image);
        verify(m.last_frame_ekf_updated, "ineffective selection");
        verify(m.weak_candidates == 80 && m.weak_selected == 52, "different budgets");
        verify(m.weak_rows == 52 * 64, "incorrect photometric rows");
        verify(m.weak_indices.size() == 52 && std::is_sorted(m.weak_indices.begin(), m.weak_indices.end()),
               "unordered candidate mapping");
        verify(m.weak_fallback == 0 && m.weak_unsafe == 0, "unexpected fallback");
        verify(m.visual_submap->voxel_points.size() == 80 && m.total_points == 80, "lost history");
    }
    verify(weak.manager.weak_info_used > grid.manager.weak_info_used, "ranking ignored axis");
    verify(weak.manager.weak_indices != vertical.manager.weak_indices, "axis invariant");
    verify((weak.state - grid.state).norm() > 1e-8, "selection ignored by solve");
    compare_to_compacted(weak);
    auto &m = weak.manager;
    // 模拟此前的观测已与当前投影相距足够远，强制触发历史追加条件。
    for (auto *p : m.visual_submap->voxel_points)
        p->obs_.back()->px_.x() += 60.;
    m.updateVisualMapPoints(weak.image);
    for (auto *p : m.visual_submap->voxel_points)
        verify(p->obs_.size() == 2, "history admission depends on spatial budget");
    std::cout << "BUDGET " << m.weak_candidates << " " << m.weak_selected << " " << m.weak_rows
              << " " << m.weak_info_all << " " << m.weak_info_used << " " << grid.manager.weak_info_used
              << " " << (weak.state - grid.state).norm() << "\n";
}

void visibility() {
    Scene sc;
    sc.seed();
    auto &m = sc.manager;
    m.reject_world = [](const V3D &p) { return p.x() < 0; };
    for (auto &bucket : m.feat_map)
        for (auto *p : bucket.second->voxel_points)
            p->obs_.back()->px_.x() += 60.;
    sc.advance();
    // 变更参考像素会改变旧点的光度门。动态侧必须在此之前已被排除。
    verify(m.weak_rejected == 40 && m.weak_rejected_new == 40, "dynamic mask incomplete");
    for (auto *p : m.visual_submap->voxel_points)
        verify(p->pos_.x() >= 0, "dynamic point in solve");
    int old = 0;
    for (const auto &bucket : m.feat_map)
        for (const auto *p : bucket.second->voxel_points)
            if (p->pos_.x() < 0) {
                ++old;
                verify(p->obs_.size()==1, "dynamic history appended");
            }
    verify(old == 40, "dynamic geometry was reinserted");
    Scene all;
    all.seed();
    all.manager.reject_world = [](const V3D &) { return true; };
    all.advance();
    verify(all.manager.weak_rows == 0 && all.manager.weak_candidates == 0 &&
           !all.manager.last_frame_ekf_updated, "all rejected but solved");
    verify((all.state - all.prior).norm() == 0, "all rejected changed prior");
}

void safety_and_fallback() {
    Scene sc;
    sc.prepare();
    auto &m = sc.manager;
    m.weak_policy = 2;
    m.computeJacobianAndUpdateEKF(sc.image);
    verify(m.weak_fallback == 2 && m.weak_selected == 52, "missing LiDAR fallback");
    Scene sparse;
    sparse.scan.resize(12);
    sparse.prepare();
    set_axis(sparse.manager, 4);
    sparse.manager.computeJacobianAndUpdateEKF(sparse.image);
    verify(sparse.manager.weak_selected == 12 && sparse.manager.weak_fallback == 1, "sparse fallback");
    Scene border;
    border.prepare();
    auto &b = border.manager;
    const auto before = border.state;
    b.total_points = 1;
    b.visual_submap->search_levels[0] = 2;
    b.updateState(border.image, 3);
    verify(!b.last_frame_ekf_updated && b.weak_unsafe == 1, "out-of-bounds read");
    verify((border.state - before).norm() == 0 && border.state.cov == before.cov, "all unsafe changed state");
}

} // 匿名命名空间

int main() {
    direction_and_exposure();
    finite_difference();
    budget_and_history();
    visibility();
    safety_and_fallback();
    std::cout << "PASS\n";
}
