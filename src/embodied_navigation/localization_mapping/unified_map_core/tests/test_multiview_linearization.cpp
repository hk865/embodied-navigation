#include "../src/multiview_linearization.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace embodied_navigation::unified_map;
using namespace embodied_navigation::unified_map::refinement_detail;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using V3 = Eigen::Vector3d;
using M3 = Eigen::Matrix3d;

const Plane plane{V3(0.12, -0.16, 1.0).normalized(), V3(0.08, -0.07, 2.1)};
const Vec6 xi = (Vec6() << 0.03, 0.026, -0.018, 0.014, -0.006, 0.020).finished();

void compare(const MatrixXd &actual, const MatrixXd &expected, const char *name, double tol = 5e-7) {
    const double err = ((actual - expected).array().abs() / (1.0 + expected.array().abs())).maxCoeff();
    if (!actual.allFinite() || !expected.allFinite() || !(err <= tol)) {
        throw std::runtime_error(std::string(name) + " 与独立参考不一致，误差 " + std::to_string(err));
    }
}

// 在实际更新坐标中差分残差。鲁棒权只在当前状态计算一次，避免把权的导数混入 GN 海森。
template <typename Residual>
MatrixXd difference(Residual residual, int variables) {
    const double step = 1e-6;
    VectorXd delta = VectorXd::Zero(variables);
    MatrixXd J(residual(delta).size(), variables);
    for (int i = 0; i < variables; ++i) {
        delta(i) = step;
        const VectorXd plus = residual(delta);
        delta(i) = -step;
        J.col(i) = (plus - residual(delta)) / (2 * step);
        delta(i) = 0.0;
    }
    return J;
}

void check_lidar(double huber) {
    MultiviewRefinerConfig cfg;
    cfg.lidar_huber_delta_m = huber;
    const std::vector<V3> points{{0.3, 0.2, 2.0}, {-0.1, 0.1, 2.1}, {-0.3, -0.2, 2.3},
                                 {0.5, -0.2, 2.04}, {0.3, -0.1, 2.15}};
    const VectorXd weights = (VectorXd(5) << 0.5, 1.25, 0.8, 1.7, 0.4).finished();
    Cluster10d cluster;
    for (size_t i = 0; i < points.size(); ++i) cluster.add_point(points[i], weights(i));
    auto residual = [&](const VectorXd &delta) {
        const Plane p = advance_plane(plane, delta.head<3>());
        const auto T = exp_se3(xi + delta.tail<6>());
        VectorXd values(points.size());
        for (size_t i = 0; i < points.size(); ++i) values(i) = p.n.dot(T * points[i] - p.c);
        return values;
    };
    const VectorXd r = residual(VectorXd::Zero(9));
    const MatrixXd J = difference(residual, 9);
    const double rms = std::sqrt(weights.dot(r.cwiseProduct(r)) / weights.sum());
    const double inv = 1.0 / std::pow(cfg.lidar_sigma_m, 2);
    const VectorXd w = weights * (inv * std::min(1.0, huber / rms));
    const double expected = inv * weights.sum() *
                            (rms <= huber ? 0.5 * rms * rms : huber * (rms - 0.5 * huber));
    M3 H = M3::Zero();
    V3 g = V3::Zero();
    PoseBlock b;
    double cost = 0;
    const auto moment = Moment10d::from_cluster(cluster).transformed(exp_se3(xi));
    accumulate_lidar_block(moment, plane, cfg, H, g, &b.Hxx, &b.Hxt, &b.gx, cost);
    if (!(std::abs(cost - expected) < 1e-9)) throw std::runtime_error("激光块鲁棒代价不一致");
    const Mat6 L = se3_left_jacobian(xi);
    MatrixXd actual(9, 9);
    actual << H, b.Hxt.transpose() * L, L.transpose() * b.Hxt, L.transpose() * b.Hxx * L;
    VectorXd gradient(9);
    gradient << g, L.transpose() * b.gx;
    compare(actual, J.transpose() * w.asDiagonal() * J, "逐点激光海森");
    compare(gradient, J.transpose() * w.asDiagonal() * r, "逐点激光梯度");
}

// 全量方程按表面三维、相对位姿六维、光度偏置一维排列。用稠密解验证两次消元及回代。
void check_schur(VisualNormal vn, const Mat6 &L, const MatrixXd &visual_H,
                 const VectorXd &visual_g, bool local) {
    const double lambda = 0.2;
    const M3 lidar_H = V3(18.0, 19.0, 85.0).asDiagonal();
    const V3 lidar_g(0.1, -0.2, 0.3);
    const Mat6 info = (Vec6() << 121., 150., 130., 80., 98., 99.).finished().asDiagonal();
    Vec6 prior_g = Vec6::Zero();
    if (local) prior_g = info * xi;
    MatrixXd H = lambda * visual_H;
    VectorXd g = lambda * visual_g;
    H.topLeftCorner<3, 3>() += lidar_H;
    g.head<3>() += lidar_g;
    H.block<6, 6>(3, 3) += info;
    g.segment<6>(3) += prior_g;
    const auto full = H.ldlt();
    const VectorXd solution = full.solve(-g);
    const MatrixXd cov = full.solve(MatrixXd::Identity(10, 3));

    const VisualNormal raw = vn;
    eliminate_beta(vn);
    M3 Htt = lidar_H + lambda * vn.Htt;
    V3 gt = lidar_g + lambda * vn.gt;
    PoseBlock b;
    b.Hxx = info + lambda * L.transpose() * vn.Hxx * L;
    b.Hxt = lambda * L.transpose() * vn.Hxt;
    b.gx = prior_g + lambda * L.transpose() * vn.gx;
    schur_reduce(b, Htt, gt);
    compare(Htt * cov.topRows(3), M3::Identity(), "边缘海森与稠密协方差", 1e-10);
    compare(gt, -Htt * solution.head(3), "边缘梯度", 1e-10);
    const V3 dt = Htt.ldlt().solve(-gt);
    const Vec6 dx = b.Hxx.ldlt().solve(-b.gx - b.Hxt * dt);
    VectorXd recovered(10);
    recovered << dt, dx, -(raw.gb + raw.Htb.dot(dt) + raw.Hxb.dot(L * dx)) / raw.hbb;
    compare(recovered, solution, "位姿与偏置回代", 1e-10);
}

void check_photometry(bool local) {
    MultiviewRefinerConfig cfg;
    RawVisualObservation ref, aux;
    ref.patch_side = aux.patch_side = 4;
    ref.fx = 44.8; ref.fy = 46.9; ref.cx = 21.56; ref.cy = 22.7;
    aux.fx = 48.; aux.fy = 53.; aux.cx = 27.2; aux.cy = 21.9;
    ref.uv_px << 23.2, 22.37;
    ref.exposure_a = 0.9; ref.exposure_b = 3.5;
    aux.exposure_a = 1.15; aux.exposure_b = -1.2;
    aux.roi_x0 = 4; aux.roi_y0 = 3;
    aux.roi.width = aux.roi.height = 44;
    // 双线性函数在网格内可精确插值，差分直接用解析灰度，不调用待测采样器。
    const auto intensity = [](double u, double v) { return 10.0 + u + 2 * v + u * v / 32.0; };
    for (int v = 0; v < 44; ++v) for (int u = 0; u < 44; ++u)
        aux.roi.intensities.push_back(static_cast<float>(intensity(u, v)));
    ActiveView view;
    view.ref = &ref; view.aux = &aux; view.aux_keyframe_id = 2; view.world_pose = local;
    view.ref_T_C_W.linear() = Eigen::AngleAxisd(0.04, V3::UnitY()).toRotationMatrix();
    view.ref_T_C_W.translation() = V3(0.08, -0.02, -0.02);
    view.aux_T_C_W_orig.linear() = Eigen::AngleAxisd(-0.03, V3::UnitX()).toRotationMatrix();
    view.aux_T_C_W_orig.translation() = V3(-0.2, 0.03, 0.1);
    view.view_weight = 0.72; view.sigma2 = 43.; view.beta = 0.7;
    ref.reference_patch.resize(16);
    aux.reference_patch.resize(16);
    const double gain = aux.exposure_a / ref.exposure_a;
    auto residual = [&](const VectorXd &delta) {
        const Plane p = advance_plane(plane, delta.head<3>());
        const auto origin = view.ref_T_C_W.inverse();
        const Vec6 dx = delta.segment<6>(3);
        const auto T = local ? view.aux_T_C_W_orig * exp_se3(xi + dx).inverse()
                             : exp_se3(dx) * view.aux_T_C_W_orig;
        VectorXd values(16);
        for (int i = 0; i < 16; ++i) {
            const V3 ray = origin.linear() * V3((ref.uv_px.x() + i % 4 - 1.5 - ref.cx) / ref.fx,
                                               (ref.uv_px.y() + i / 4 - 1.5 - ref.cy) / ref.fy, 1);
            const double depth = p.n.dot(p.c - origin.translation()) / p.n.dot(ray);
            const V3 x = T * (origin.translation() + depth * ray);
            const double I = intensity(aux.fx * x.x() / x.z() + aux.cx - aux.roi_x0,
                                       aux.fy * x.y() / x.z() + aux.cy - aux.roi_y0);
            values(i) = I - gain * (ref.reference_patch[i] - ref.exposure_b)
                        - aux.exposure_b - view.beta - delta(9);
        }
        return values;
    };
    // 固定四种正负残差，覆盖 Huber 二次区和线性区。
    const VectorXd initial = residual(VectorXd::Zero(10));
    const double offsets[] = {-16., -3., 2., 21.};
    for (int i = 0; i < 16; ++i) ref.reference_patch[i] = static_cast<float>((initial(i) - offsets[i % 4]) / gain);
    const VectorXd r = residual(VectorXd::Zero(10));
    const MatrixXd J = difference(residual, 10);
    const double scale = view.view_weight / (view.sigma2 * r.size());
    const double bias_info = 1 / std::pow(cfg.photometric_bias_sigma, 2);
    double cost = 0.5 * bias_info * view.beta * view.beta;
    VectorXd w(16);
    for (int i = 0; i < 16; ++i) {
        const double a = std::abs(r(i)), h = std::min(a, cfg.visual_huber_delta_gray);
        w(i) = scale * h / a;
        cost += scale * h * (a - 0.5 * h);
    }
    MatrixXd H = J.transpose() * w.asDiagonal() * J;
    VectorXd g = J.transpose() * w.asDiagonal() * r;
    H(9, 9) += bias_info;
    g(9) += bias_info * view.beta;
    VisualNormal vn;
    if (!accumulate_visual_view(view, plane, {{2, xi}}, cfg, vn) ||
        vn.samples != 16 || !(std::abs(vn.cost - cost) < 1e-10))
        throw std::runtime_error("光度采样数或鲁棒代价不一致");
    const Mat6 L = local ? se3_left_jacobian(xi) : Mat6::Identity();
    MatrixXd actual(10, 10);
    actual << vn.Htt, vn.Hxt.transpose() * L, vn.Htb,
              L.transpose() * vn.Hxt, L.transpose() * vn.Hxx * L, L.transpose() * vn.Hxb,
              vn.Htb.transpose(), vn.Hxb.transpose() * L, vn.hbb;
    VectorXd gradient(10);
    gradient << vn.gt, L.transpose() * vn.gx, vn.gb;
    compare(actual, H, "单应光度海森");
    compare(gradient, g, "单应光度梯度");
    check_schur(vn, L, actual, gradient, local);
}
} // 匿名命名空间

int main() {
    try {
        check_lidar(0.3);
        check_lidar(0.03);
        check_photometry(false);
        check_photometry(true);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
