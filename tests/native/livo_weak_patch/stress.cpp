#include "scene.hpp"
#include <iomanip>
#include <array>

namespace {
void choose_axis(VIOManager &m, int mode) {
    m.weak_policy = mode;
    m.lidar_information.diagonal() << 1600.,1600.,1600.,0.1,100.,100.;
}

struct Case {
    const char *label;
    double x;
    double gain;
    bool compensated;
    bool exposure;
    bool masked;
};

// 同一帧合成图像对应 x = -0.65 * 4/500 米。改变先验和曝光认知，不调门限。
double marginal_cost(Scene &sc, std::array<int, 12> &counts) {
    auto &m = sc.manager;
    const auto all = m.weak_indices;
    const Eigen::MatrixXd prior = sc.prior.cov.topLeftCorner(7,7);
    Eigen::MatrixXd info = prior.inverse();
    for (int i : all) {
        const auto *p = m.visual_submap->voxel_points[i];
        const V3D projected = p->pos_ - sc.prior.pos_end;
        const V2D px = sc.camera.world2cam(projected);
        counts[int(px.x()/160) + 4*int(px.y()/160)]++;
        // 用实际测量模式逐块重建代价，交叉验证选择算法的紧凑行号与可靠度。
        m.weak_indices = {i};
        m.updateState(sc.image, 0);
        const double mse = m.visual_submap->propa_errors[i] / 64.;
        info += m.measurement_information / (1.+mse/m.img_point_cov);
    }
    m.weak_indices = all;
    return info.inverse()(3,3);
}

void run_case(const Case &c, bool marginal) {
    int common = -1, budget = -1;
    std::vector<V3D> candidates;
    std::array<int, 12> grid{};
    double score = 0;
    for (int mode=0; mode <= (marginal ? 3 : 2); ++mode) {
        Scene sc;
        auto &m = sc.manager;
        choose_axis(m, mode);
        m.exposure_estimate_en = c.exposure;
        sc.seed();
        if (c.gain != 1.)
            sc.image.convertTo(sc.image, -1, c.gain);
        if (c.masked)
            m.reject_world = [](const V3D &p) { return p.x() < 0; };
        sc.state.pos_end.x() = c.x;
        sc.state.inv_expo_time = c.compensated ? 1./c.gain : 1.;
        sc.prior = sc.state;
        sc.advance();
        verify(sc.state.cov.allFinite() && (sc.state - sc.prior).allFinite(), "non-finite state");
        verify(m.weak_rows <= 64*m.weak_selected && m.weak_selected <= m.weak_candidates &&
               m.total_points == m.weak_candidates, "bad count");
        const auto &points = m.visual_submap->voxel_points;
        if (mode == 0) {
            common = m.weak_candidates;
            for (const auto *p : points) candidates.push_back(p->pos_);
        } else {
            verify(m.weak_candidates == common, "different candidate counts");
            for (int i = 0; i < common; ++i)
                verify(candidates[i] == points[i]->pos_, "different candidate identities");
            if (mode == 1) budget = m.weak_selected;
            if (mode >= 2) verify(budget == m.weak_selected, "different budget");
        }
        if (m.weak_selected == 0)
            verify(!m.last_frame_ekf_updated && (sc.state - sc.prior).norm() == 0 &&
                   sc.state.cov == sc.prior.cov, "empty visual update changed prior");
        if (c.masked) {
            verify(common == 40 && m.weak_rejected == 40 && m.weak_rejected_new == 40, "mask failure");
            for (auto *p : points) verify(p->pos_.x() >= 0., "masked point survived");
            for (const auto &kv : m.feat_map)
                for (const auto *p : kv.second->voxel_points)
                    if (p->pos_.x() < 0.) verify(!p->has_ref_patch_, "masked reference changed");
        }
        const double error_mm = (sc.state.pos_end + V3D(.0052,0.,0.)).norm()*1000.;
        std::cout << "STRESS " << c.label << " " << mode << " " << common << " " << m.weak_selected
                  << " " << m.weak_rows << " " << m.weak_unsafe << " " << m.weak_fallback << " "
                  << m.weak_info_used << " " << error_mm << " " << sc.state.inv_expo_time << std::endl;
        if (m.weak_selected) {
            // 完成正式记录后，用同一组块在共同先验处只读线性化。
            sc.state = sc.prior;
            m.measurement_only = true;
            m.updateState(sc.image, 0);
            verify(m.measurement_pixels == 64*m.weak_selected, "unexpected information rows");
            const Eigen::MatrixXd prior = sc.prior.cov.topLeftCorner(7,7);
            const Eigen::MatrixXd cov = (prior.inverse() + m.measurement_information).inverse();
            const double sigma = std::sqrt(cov(3,3));
            const double sigma3d = std::sqrt(cov.block<3,3>(3,3).trace());
            const double corr = cov(3,1)/sigma/std::sqrt(cov(1,1));
            verify(cov.allFinite() && std::abs(corr) <= 1, "invalid local covariance");
            std::cout << "UNCERTAINTY " << c.label << " " << mode << " " << sigma*1000. << " "
                      << sigma3d*1000. << " " << corr << std::endl;
            if (marginal && mode == 1)
                score = marginal_cost(sc, grid);
            if (mode == 3) {
                std::array<int, 12> chosen{};
                const double cost = marginal_cost(sc, chosen);
                verify(chosen == grid, "changed spatial quotas");
                verify(cost <= score + 1e-12 && m.weak_fallback == 0, "marginal score increased");
                std::cout << "SWAP " << c.label << " " << score << " " << cost << std::endl;
            }
        }
    }
}

void no_gradient() {
    // 单独考查选点器。先固定正常通过的候选，再消除当前帧梯度。
    for (unsigned int flat : {0, 123}) {
        std::vector<int> expected;
        for (int mode : {1, 2}) {
            Scene sc;
            auto &m = sc.manager;
            sc.prepare();
            choose_axis(m, mode);
            sc.image.setTo(flat);
            m.computeJacobianAndUpdateEKF(sc.image);
            verify(m.weak_selected == 52 && m.weak_info_all == 0 && m.weak_info_used == 0,
                   "flat image carries pose information");
            if (mode == 1) expected = m.weak_indices;
            if (mode == 2) verify(m.weak_indices == expected && m.weak_fallback == 3, "flat fallback");
            verify(sc.state.pos_end == sc.prior.pos_end && sc.state.rot_end == sc.prior.rot_end,
                   "flat image changed pose under diagonal prior");
        }
    }
}

} // 匿名命名空间

int main(int argc, char **) {
    std::cout << std::setprecision(10);
    no_gradient();
    const Case cases[] = {
        {"nominal",0.,1.,false,true,false},
        {"masked",0.,1.,false,true,true},
        {"gain",0.,1.05,false,true,false},
        {"fixed",0.,1.05,false,false,false},
        {"bright",0.,1.3,false,true,false},
        {"compensated",0.,1.3,true,true,false},
        {"shift3",.024,1.,false,true,false},
        {"shift10",.08,1.,false,true,false},
        {"shift20",.16,1.,false,true,false},
        {"shift80",.64,1.,false,true,false}
    };
    for (const auto &c : cases) run_case(c, argc > 1);
    std::cout << "PASS\n";
}
