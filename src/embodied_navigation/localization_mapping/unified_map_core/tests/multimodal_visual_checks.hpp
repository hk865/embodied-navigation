#pragma once

#include "../src/multimodal_motion_internal.hpp"

#include <algorithm>
#include <cmath>
#include <string>

// 孔径、像面位姿噪声和近景遮挡的独立反例，直接检查各分量以免六态滞回掩盖错误。
inline void test_motion_visual_checks(void (*check)(bool, const std::string &)) {
    using namespace embodied_navigation::unified_map;
    using namespace embodied_navigation::unified_map::motion_detail;
    SurfaceMotionConfig config;
    GrayImageView image;
    image.width = image.height = 64;
    image.intensities.resize(64 * 64);
    SampledPatch ref;
    CameraView camera;
    camera.valid = true;
    camera.gray = &image;
    camera.fx = camera.fy = ref.fx = ref.fy = 128.0;
    camera.cx = ref.cx = 31.5;
    camera.cy = ref.cy = 15.5;
    ref.uv_px = {ref.cx, ref.cy};
    const Eigen::Vector3d plane_center(0.0, 0.0, 4.0);
    const auto evaluate = [&]() {
        return evaluate_patch_motion(config, ref, plane_center, Eigen::Vector3d::UnitZ(),
                                     camera, true);
    };
    const auto fill = [&](const auto &texture, int displacement) {
        ref.ref_patch.clear();
        for (int y = 0; y < image.height; ++y) {
            for (int x = 0; x < image.width; ++x) {
                image.intensities[y * image.width + x] = texture(x - displacement);
                if (x >= 28 && x < 36 && y >= 12 && y < 20) {
                    ref.ref_patch.push_back(texture(x));
                }
            }
        }
    };

    // 静止条纹沿纵向无梯度。若把奇异方程交给粗搜，远处的等峰会冒充大幅运动。
    fill([](int x) {
        constexpr float stripe[] = {100, 150, 200, 150};
        return stripe[x % 4];
    }, 0);
    const auto stripe = evaluate();
    check(stripe.flow_reliable && stripe.aperture_ratio < config.aperture_ratio &&
              stripe.flow_obs_px < 1e-6 && stripe.e_flow == 0.0,
          "静止周期条纹的孔径退化不得制造虚假残余流");

    // 单方向坡度沿可观测轴平移两像素。在光轴上，投影协方差可独立写成标量闭式。
    fill([](int x) { return std::clamp(128.0f + 6.0f * (x - 32), 0.0f, 255.0f); }, 2);
    const auto shifted = evaluate();
    const double expected_sigma2 =
        std::pow(camera.fx * config.pose_rotation_sigma_rad, 2) +
        std::pow(camera.fx * config.pose_translation_sigma_m / plane_center.z(), 2) +
        std::pow(config.lk_pixel_sigma, 2) / (64 * 36) + 0.0025;
    check(shifted.flow_reliable && std::abs(shifted.flow_obs_px - 2.0) < 1e-6 &&
              std::abs(shifted.flow_noise_px - config.flow_sigma_k * std::sqrt(expected_sigma2)) < 1e-6 &&
              shifted.e_flow > 1.0 && shifted.e_texture < 1e-6,
          "孔径场景仍应恢复可观测方向的运动并正确传播相机旋转和平移协方差");
    config.pose_rotation_sigma_rad = 0.02;
    check(evaluate().e_flow == 0.0, "位姿不确定度覆盖的像素流不应计入运动证据");

    // 同列两个相反离群值抵消位移项，便于独立复核光度分量的 Huber 权重。
    ref.ref_patch[0] += 75;
    ref.ref_patch[8] -= 75;
    const auto outliers = evaluate();
    const double sigma = std::hypot(config.visual_sigma_floor, ref.intensity_sigma);
    const double delta = config.texture_huber_sigma * sigma;
    const double expected_photo = std::sqrt(4 * delta * (75 - 0.5 * delta) / 64) / sigma;
    check(std::abs(outliers.e_texture - expected_photo) < 1e-6 &&
              outliers.e_texture < outliers.aligned_rmse / sigma,
          "少数离群像素的纹理证据应由曝光校正后的稳健光度残差决定");
    camera.T_C_W.translation().x() = 2.0;
    check(!evaluate().predicted, "移出视场的参考块不得冲抵其他参考块的遮挡证据");
    camera.T_C_W.setIdentity();

    TransformedRay ray;
    ray.hit_W = {0.0, 0.0, 2.0};
    ray.is_hit = false;
    camera.build_depth_grid({}, {ray});
    check(!evaluate().occluded, "穿空自由射线的量程端点不构成近景遮挡");
    ray.is_hit = true;
    ray.in_fov = false;
    camera.build_depth_grid({}, {ray});
    check(!evaluate().occluded, "视场外射线不得写入近景深度图");
    ray.in_fov = true;
    camera.build_depth_grid({}, {ray});
    const auto hidden = evaluate();
    check(hidden.occluded && !hidden.flow_reliable && hidden.e_texture == 0.0,
          "有效近景命中必须抑制背景的光流和光度证据");
}
