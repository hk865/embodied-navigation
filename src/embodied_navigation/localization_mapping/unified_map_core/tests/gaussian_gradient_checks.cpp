#include "embodied_navigation/unified_map_core/gaussian_surface_map.hpp"
#include "test_surface_observation_test_support.hpp"

#include <Eigen/Geometry>
#include <cmath>
#include <string>
#include <vector>

using namespace embodied_navigation::unified_map;

// 两张非共面薄片只在像素 (1,1) 重叠。以独立的双层闭式损失做中心差分，
// 避开浮点图像量化、可见性变化、正则与步长裁剪，直接检查一次更新的反传结果。
void check_gaussian_gradients() {
    using umc_test::Vec;
    using umc_test::require;
    using umc_test::require_near;
    const Vec ray(0.1, -0.075, 1.0);
    const Vec far_center = 3.5 * ray;
    const Vec near_center(0.12, -0.11, 2.0);
    const auto id = encode_surface_id_from_point(far_center, 0.5, 0);
    const auto near_id = encode_surface_id_from_point(near_center, 0.5, 0);
    std::vector<Vec> points;
    for (int i = -2; i <= 2; ++i)
        for (int j = -2; j <= 2; ++j) points.push_back(far_center + Vec(i * 0.04, j * 0.03, 0.0));
    UnifiedSurfaceLedger ledger;
    require(ledger.ingest_observation_frame(umc_test::make_plane_frame(1, 1, points, id)), "背景未入账");
    for (auto &p : points) p += near_center - far_center;
    require(ledger.ingest_observation_frame(umc_test::make_plane_frame(2, 2, points, near_id)), "前景未入账");
    GaussianSurfaceMap map;
    const Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    require(map.build_from_ledger(ledger, {{1, pose}, {2, pose}}) == 2, "双层平面缺失");
    const size_t near_index = map.gaussians()[0].surface_id == near_id ? 0 : 1;
    // 稀疏深度点关联背景法向，保证前景旋转对法向损失有非零导数。
    GaussianSurface back;
    back.surface_id = id;
    back.center_W = far_center;
    back.normal_W = Vec(0.6, 0.0, 0.8);
    back.axis_u_W = Vec(0.8, 0.0, -0.6);
    back.s1 = back.s2 = 0.15;
    back.alpha = 0.6;
    back.texture.fill(90.0f);
    map.mutable_gaussians()[1 - near_index] = back;
    GaussianSurface front;
    front.surface_id = near_id;
    front.center_W = near_center;
    front.offset_m = 0.015;
    front.s1 = 0.2;
    front.s2 = 0.11;
    front.alpha = 0.5;
    front.texture.fill(40.0f);
    map.mutable_gaussians()[near_index] = front;
    auto frame = umc_test::make_plane_frame(3, 3, {2.25 * ray}, id);
    frame.has_camera = true;
    frame.fx = frame.fy = 1.0;
    frame.cx = 0.9;
    frame.cy = 1.075;
    frame.exposure_a = 0.8;
    frame.exposure_b = 5.0;
    frame.heldout_gray_image = {4, 4, std::vector<float>(16, 50.0f)};
    GaussianOptimizeConfig cfg;
    cfg.probes_per_view = 16;
    cfg.optimize_normals = true;
    cfg.offset_prior = cfg.normal_smoothness = cfg.texture_tv = 0.0;
    cfg.offset_lr = cfg.normal_lr = cfg.scale_lr = 0.0002;
    cfg.alpha_lr = 0.00001;
    cfg.texture_lr = 0.5;
    require(map.optimize_global({frame}, 1, cfg) == 2, "单探针优化未执行");
    const auto &after = map.gaussians()[near_index];

    // 对几何变量截断光度梯度；不透明度同时接收光度、深度和法向残差。
    struct Delta { double alpha = 0, tex = 0, s1 = 0, s2 = 0, offset = 0, nx = 0, ny = 0; };
    const auto loss = [&](Delta d, bool photo) {
        const auto R = (Eigen::AngleAxisd(d.nx, Vec::UnitY()) *
                        Eigen::AngleAxisd(-d.ny, Vec::UnitX())).toRotationMatrix();
        const auto n = R.col(2);
        const double z = (n.dot(front.center_W) + front.offset_m + d.offset) / n.dot(ray);
        const Vec uv = R.transpose() * (z * ray - front.center_W);
        const double x = uv.x() / (front.s1 + d.s1), y = uv.y() / (front.s2 + d.s2);
        const double a = (front.alpha + d.alpha) * std::exp(-0.5 * (x * x + y * y));
        const double p = a / (a + (1.0 - a) * back.alpha);
        const double depth = p * z + (1.0 - p) * far_center.z();
        const double geom = 0.5 * cfg.depth_weight * std::pow(depth - 2.25, 2) +
                            cfg.normal_weight * p * (1.0 - n.dot(back.normal_W));
        if (!photo) return geom;
        // 命中纹素方格 [4,5]×[2,3]，只扰动纹素 (4,3)。
        const double scale = 3.5 / map.config().texture_extent_sigma;
        const double coefficient = (1.5 - scale * x) * (1.5 + scale * y);
        const double color = p * (40.0 + d.tex * coefficient) + (1.0 - p) * 90.0;
        return geom + 0.5 * cfg.photo_weight * std::pow(0.8 * color + 5.0 - 50.0, 2);
    };
    const auto check = [&](double Delta::*field, double change, double lr, const std::string &name) {
        constexpr double h = 1e-6;
        Delta plus, minus;
        plus.*field = h;
        minus.*field = -h;
        const bool photo = field == &Delta::alpha || field == &Delta::tex;
        const double numeric = (loss(plus, photo) - loss(minus, photo)) / (2 * h);
        const double analytic = -change / lr;
        require_near(analytic, numeric, field == &Delta::tex ? 5e-6 : 1e-7,
                     name + " 解析梯度 " + std::to_string(analytic) + " 与差分 " + std::to_string(numeric) + " 不符");
    };
    check(&Delta::alpha, after.alpha - front.alpha, cfg.alpha_lr, "不透明度");
    check(&Delta::tex, after.texture[3 * kGaussianTextureSide + 4] - 40.0, cfg.texture_lr, "纹素");
    check(&Delta::s1, after.s1 - front.s1, cfg.scale_lr, "第一半轴");
    check(&Delta::s2, after.s2 - front.s2, cfg.scale_lr, "第二半轴");
    check(&Delta::offset, after.offset_m - front.offset_m, cfg.offset_lr, "法向偏移");
    check(&Delta::nx, after.normal_W.x() / after.normal_W.z(), cfg.normal_lr, "法向第一自由度");
    check(&Delta::ny, after.normal_W.y() / after.normal_W.z(), cfg.normal_lr, "法向第二自由度");

    // 单视角预算下关掉观测损失，手算相邻偏移、法向和纹理正则的一步更新。
    auto &gs = map.mutable_gaussians();
    gs[near_index] = front;
    gs[1 - near_index] = back;
    gs[1 - near_index].center_W = front.center_W + Vec(0.0, 0.0, 0.5);
    gs[near_index].texture[0] += 2.0f;
    cfg.max_training_views = 1;
    cfg.photo_weight = cfg.depth_weight = cfg.normal_weight = 0.0;
    cfg.offset_prior = 0.5;
    cfg.normal_smoothness = 0.04;
    cfg.texture_tv = 0.01;
    require(map.optimize_global({frame, frame}, 1, cfg) == 2, "单视角预算下无法优化");
    const auto &regularized = gs[near_index];
    require_near(regularized.texture[0], 42.0 - cfg.texture_lr * cfg.texture_tv * 4.0, 2e-6, "角点纹理平滑错误");
    require_near(regularized.offset_m, front.offset_m * (1 - cfg.offset_lr * (0.5 + 2 * 0.04)),
                 1e-12, "偏移先验或相邻偏移正则错误");
    require_near(regularized.normal_W.x() / regularized.normal_W.z(), cfg.normal_lr * 0.04 * 0.6,
                 1e-12, "法向平滑梯度错误");
}
