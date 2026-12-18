#include "scene.hpp"
#include <array>
#include <chrono>
#include <iomanip>
#include <random>

namespace {

void policy(VIOManager &m, int mode) {
    m.weak_policy = mode;
    m.lidar_information.diagonal() << 1600.,1600.,1600.,0.1,100.,100.;
}

using Count = std::array<int,12>;

Count quotas(const Scene &sc) {
    const auto &m = sc.manager;
    Count counts{};
    for (int index : m.weak_indices) {
        auto *pt = m.visual_submap->voxel_points[index];
        auto uv = sc.camera.world2cam(pt->pos_);
        ++counts[int(uv.x()/160) + 4*int(uv.y()/160)];
    }
    return counts;
}

void trial(int id, double z, V2D flow, double frequency, double gain, double noise) {
    std::mt19937 gen(5000+id);
    std::normal_distribution<double> normal;
    cv::Mat ref(480,640,CV_8UC1), current(480,640,CV_8UC1);
    for (int v = 0; v < ref.rows; ++v) {
        for (int u = 0; u < ref.cols; ++u) {
            auto intensity = [frequency](double x, double y) {
                return 120. + 35.*std::sin(frequency*x) + 24.*std::sin(1.13*frequency*y)
                    + 20.*std::sin(frequency*(.60*y + .49*x));
            };
            ref.at<uchar>(v,u) = cv::saturate_cast<uchar>(intensity(u,v));
            current.at<uchar>(v,u) = cv::saturate_cast<uchar>(
                gain*intensity(u-flow.x(),v-flow.y()) + noise*normal(gen));
        }
    }
    const V3D truth(-z*flow.x()/500.,-z*flow.y()/500.,0.);
    std::vector<V3D> reference;
    Count grid{};
    int budget = -1;
    for (int m_id : {0, 1, 2, 3}) {
        Scene sc;
        sc.reference = ref.clone();
        sc.image = current.clone();
        for (auto &p : sc.scan) p.point_w *= z/4.;
        auto &m = sc.manager;
        policy(m, m_id);
        sc.seed();
        sc.advance();
        const auto &points = m.visual_submap->voxel_points;
        if (m_id == 0)
            for (const auto *p : points) reference.push_back(p->pos_);
        verify(reference.size()==points.size(), "candidate count mismatch");
        for (size_t i = 0; i < points.size(); ++i)
            verify(points[i]->pos_ == reference[i], "candidate order mismatch");
        if (m_id == 1) {
            grid = quotas(sc);
            budget = m.weak_selected;
        }
        if (m_id >= 2)
            verify(m.weak_selected == budget, "budget changed");
        if (m_id == 3)
            verify(quotas(sc) == grid && m.weak_fallback != 4, "spatial allocation failed");
        verify(m.weak_rows == m.weak_selected*64 && sc.state.cov.allFinite() &&
               (sc.state - sc.prior).allFinite(), "invalid update");
        const double err = (sc.state.pos_end-truth).norm()*1000.;
        std::cout << "TRIAL " << id << " " << z << " " << flow.x() << " " << flow.y() << " "
                  << frequency << " " << gain << " " << noise << " " << m_id << " "
                  << m.weak_candidates << " " << m.weak_selected << " " << m.weak_rows << " "
                  << m.weak_fallback << " " << err << " "
                  << std::abs(sc.state.pos_end.x()-truth.x())*1000. << std::endl;
    }
}

void coupled_directions() {
    for (int dim : {1,2}) for (bool exposure : {false,true}) {
        Scene sc;
        sc.prepare();
        auto &m = sc.manager;
        m.exposure_estimate_en = exposure;
        // 激光弱向同时含旋转和平移，第二个弱向与第一个正交。
        Eigen::MatrixXd u = Eigen::MatrixXd::Zero(6, dim);
        u(0,0) = u(3,0) = std::sqrt(.5);
        if (dim == 2) {
            u(1,1) = std::sqrt(.5);
            u(4,1) = -std::sqrt(.5);
        }
        Eigen::MatrixXd inv_scale = Eigen::MatrixXd::Identity(6,6);
        inv_scale.topLeftCorner(3,3) *= 4.;
        m.lidar_information = inv_scale * (100.*Eigen::MatrixXd::Identity(6,6) -
            99.9*u*u.transpose()) * inv_scale;
        Eigen::MatrixXd target = Eigen::MatrixXd::Zero(7, dim);
        target.topRows(6) = inv_scale*u;
        Eigen::MatrixXd prior = sc.state.cov.topLeftCorner(7,7);
        prior(0,3) = prior(3,0) = .005;
        prior(1,6) = prior(6,1) = .00014;
        Eigen::MatrixXd base = prior.inverse();
        base.topLeftCorner(6,6) += m.lidar_information;
        sc.state.cov.topLeftCorner(7,7) = base.inverse();
        sc.prior = sc.state;
        double initial = 0;
        Count grid{};
        for (int mode : {1,3}) {
            m.weak_policy = mode;
            m.weak_indices.clear();
            m.weak_info_all = m.weak_info_used = 0;
            m.measurement_only = false;
            m.updateState(sc.image, 0, true);
            if (mode == 1) grid = quotas(sc);
            verify(m.weak_fallback == 0 && m.weak_selected == 52 && grid == quotas(sc),
                   "coupled quota mismatch");
            auto indices = m.weak_indices;
            m.measurement_only = true;
            Eigen::MatrixXd info = base;
            for (int i : indices) {
                m.weak_indices = {i};
                m.updateState(sc.image, 0);
                info += m.measurement_information /
                    (1.+m.visual_submap->propa_errors[i]/(64.*m.img_point_cov));
            }
            const double score = (target.transpose()*info.inverse()*target).trace();
            if (mode == 1) initial = score;
            if (mode == 3) {
                verify(score < initial, "coupled posterior did not improve");
                std::cout << "COUPLED " << dim << " " << exposure << " " << initial << " "
                          << score << std::endl;
            }
        }
    }
}

void inspect_cost() {
    Scene sc;
    sc.prepare();
    auto &m = sc.manager;
    using Clock = std::chrono::steady_clock;
    // 只读探测真实投影和选择，四臂轮换，每臂舍弃前十二次。
    for (int round = 0; round < 212; ++round) {
        for (int i = 0; i < 4; ++i) {
            const int mode = (round+i)%4;
            policy(m, mode);
            m.weak_selected = m.total_points;
            m.weak_indices.clear();
            m.weak_info_all = m.weak_info_used = 0;
            const auto start = Clock::now();
            m.updateState(sc.image, 0, true);
            const auto stop = Clock::now();
            const double us = std::chrono::duration<double,std::micro>(stop-start).count();
            if (round>=12) std::cout << "PROBE " << round << " " << mode << " " << us << "\n";
        }
    }
}

void covariance_fallback() {
    Scene sc;
    sc.prepare();
    auto &m = sc.manager;
    policy(m, 1);
    m.updateState(sc.image, 0, true);
    auto grid = m.weak_indices;
    m.weak_indices.clear();
    sc.state.cov(5,5) = -1.;
    policy(m, 3);
    m.updateState(sc.image, 0, true);
    verify(m.weak_fallback == 4 && m.weak_indices == grid, "non-positive covariance not handled");
}

} // 匿名命名空间

int main() {
    std::cout << std::setprecision(12);
    covariance_fallback();
    coupled_directions();
    int id = 0;
    for (double z : {2.5,4.,6.5})
        for (const auto &flow : {V2D(.45,-.30),V2D(-.78,.31),V2D(1.1,.69),V2D(-1.9,-.61)})
            for (double f : {.065,.125,.25})
                for (double gain : {1.,1.04})
                    for (double noise : {0.,1.5}) trial(id++, z, flow, f, gain, noise);
    inspect_cost();
    std::cout << "PASS\n";
}
