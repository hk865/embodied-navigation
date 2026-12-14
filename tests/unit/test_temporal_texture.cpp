#include "embodied_navigation/unified_map_core/temporal_texture.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace embodied_navigation::unified_map;

namespace {

const Eigen::Vector3d center(0.041, -0.022, 2.5);
const Eigen::Vector3d normal(0.4, -0.1, 1.);
constexpr uint8_t hits = 0b0010100;

void require(bool passed, const char *message) {
    if (!passed) throw std::runtime_error(message);
}

// 用世界坐标上的连续纹理渲染斜面，图像随相机运动而改变，曝光按时序变化。
VisualPatchEvidence render(int index, bool moving) {
    VisualPatchEvidence ev;
    ev.stamp_ns = index * 100'000'000LL;
    ev.keyframe_id = index + 10;
    ev.fx = 120.;
    ev.fy = 125.;
    ev.cx = 39.5;
    ev.cy = 31.5;
    const double t = moving ? (index - 3) * 0.06 : 0.;
    const Eigen::Vector3d origin(t, -0.2 * t, 0.);
    const auto R = Eigen::AngleAxisd(0.4 * t, Eigen::Vector3d::UnitY()).toRotationMatrix();
    ev.T_C_W.linear() = R;
    ev.T_C_W.translation() = -R * origin;
    ev.exposure_a = 0.65 + 0.10 * index;
    ev.exposure_b = 14. - 2. * index;
    ev.image.width = 80;
    ev.image.height = 64;
    for (int y = 0; y < ev.image.height; ++y) {
        for (int x = 0; x < ev.image.width; ++x) {
            const Eigen::Vector3d ray =
                R.transpose() * Eigen::Vector3d((x - ev.cx) / ev.fx, (y - ev.cy) / ev.fy, 1.);
            const Eigen::Vector3d p =
                origin + normal.dot(center - origin) / normal.dot(ray) * ray;
            const double texture = 115. + 48. * std::sin(38. * p.x() + 3. * p.y()) +
                                   25. * std::cos(15. * p.y() - 0.5 * p.x());
            ev.image.intensities.push_back(float(ev.exposure_a * texture + ev.exposure_b));
        }
    }
    return ev;
}

void check_crop(const VisualPatchEvidence &full, const VisualPatchEvidence &crop) {
    require(crop.image.valid() && crop.image.width == 13 && crop.image.height == 13,
            "只保留中心局部裁剪，不保留整幅图");
    require(crop.keyframe_id == full.keyframe_id && crop.stamp_ns == full.stamp_ns &&
                crop.T_C_W.matrix().isApprox(full.T_C_W.matrix()) &&
                crop.pose_cov.isApprox(full.pose_cov) && crop.exposure_a == full.exposure_a &&
                crop.exposure_b == full.exposure_b && crop.intensity_sigma == full.intensity_sigma,
            "参考相机状态丢失");
    require(crop.sample_uv.size() == 49 && crop.sample_intensities.size() == 49, "采样数量错误");
    const Eigen::Vector3d p = crop.T_C_W * center;
    const Eigen::Vector2d uv(crop.fx * p.x() / p.z() + crop.cx, crop.fy * p.y() / p.z() + crop.cy);
    require(uv.isApprox(crop.sample_uv[24]), "主点移位后中心点投影不一致");
    for (size_t k = 0; k < crop.sample_uv.size(); ++k) {
        const auto &q = crop.sample_uv[k];
        double local, source, gx, gy;
        require(crop.image.sample_bilinear(q.x(), q.y(), local, gx, gy) &&
                    full.image.sample_bilinear(q.x() + full.cx - crop.cx, q.y() + full.cy - crop.cy,
                                               source, gx, gy) &&
                    std::abs(local - source) < 1e-8 &&
                    std::abs(local - crop.sample_intensities[k]) < 1e-8,
                "裁剪后的子像素采样或灰度发生变化");
    }
}

void check_window(bool moving) {
    std::array<VisualPatchEvidence, 6> frames;
    std::array<const VisualPatchEvidence *, 7> views{};
    for (int i = 0; i < 6; ++i) {
        frames[i] = render(i, moving);
        views[i] = &frames[i];
    }
    auto patch = verify_texture(views, hits, center, -normal);
    require(patch.has_value(), "相机运动或曝光变化导致稳定纹理丢失");
    check_crop(frames[3], *patch);
    require(!verify_texture(views, 0b111, center, normal), "缺少后视图应弃权");
    require(!verify_texture(views, 0b1010000, center, normal), "缺少前视图应弃权");
    require(!verify_texture(views, 0b1000100, center, normal), "未到达的图像不能投票");
    require(!verify_texture(views, hits, center, Eigen::Vector3d::UnitX()), "掠视面应弃权");
    require(!verify_texture(views, hits, {0.79, 0., 2.5}, normal), "边界裁剪越界");
    require(!verify_texture(views, hits, -center, normal), "相机背后的纹理应弃权");

    views[4] = views[3];
    require(!verify_texture(views, hits, center, normal), "重复图像不算独立观测");
    views[4] = &frames[4];
    // 模拟后视图被遮挡，未获激光命中支持的清晰视图不能代替被遮挡的视图。
    for (float &v : frames[4].image.intensities) v = 255.f - v;
    require(!verify_texture(views, hits, center, normal), "不同前景纹理被误判一致");
    require(verify_texture(views, hits | (1u << 5), center, normal).has_value(),
            "后侧另有有效共视图时应可恢复");
    std::fill(frames[3].image.intensities.begin(), frames[3].image.intensities.end(), 128.f);
    require(!verify_texture(views, 0x7f, center, normal), "无纹理块应弃权");
    views[3] = nullptr;
    require(!verify_texture(views, 0x7f, center, normal), "中心图像缺失时应弃权");
}

}

int main() {
    check_window(false);
    check_window(true);
    std::cout << "静止及运动相机的多帧纹理核验通过\n";
}
