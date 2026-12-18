#include "embodied_navigation/unified_map_core/temporal_visibility.hpp"
#include "embodied_navigation/unified_map_core/temporal_texture.hpp"
#include <iostream>
#include <stdexcept>

namespace um = embodied_navigation::unified_map;

namespace {
um::VisibilityScan scan(int ms, double depth) {
    um::VisibilityScan s;
    s.stamp_ns = int64_t(ms) * 1'000'000;
    s.points_W.emplace_back(0., 0., depth);
    return s;
}

void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
}

int main() {
    using Label = um::VisibilityLabel;
    um::CausalVisibility history(5200);
    const um::CausalVisibility::AgesMs near{100, 200, 300};
    check(history.evaluate(scan(100, 2), near)[0].missing == 3, "空历史不能作判断");
    for (int t = 100; t <= 5400; t += 100) history.append(scan(t, t <= 500 ? 6 : 3));
    auto probe = scan(5500, 3);
    auto current = history.evaluate(probe, near)[0];
    check(current.label() == Label::Static && current.hits == 3, "短期连续命中");
    auto old = history.evaluate(probe, {5000, 5100, 5200})[0];
    check(old.label() == Label::Dynamic && old.free == 3, "长期旧射线应穿过当前位置");
    auto mixed = history.evaluate(probe, {100, 200, 5000})[0];
    check(mixed.label() == Label::Unknown && mixed.hits == 2 && mixed.free == 1, "冲突不转正");
    auto wall = history.evaluate(scan(5500, 6), near)[0];
    check(wall.label() == Label::Unknown && wall.occluded == 3 && wall.free == 0, "遮挡保墙");
    auto duplicate = history.evaluate(scan(5500, 2), {100,105,120})[0];
    check(duplicate.label() == Label::Unknown && duplicate.free == 1, "重复扫描只能计一票");
    check(history.evaluate(probe, {50,150,250})[0].missing == 3, "缺帧不可错位");
    check(history.evaluate(scan(5400, 3), near)[0].missing == 3, "禁止比较当前或未来扫描");
    check(history.evaluate(scan(6000, 3), near)[0].missing == 3, "断流必须阻断跨窗推断");
    probe.sigma_m = 1.;
    check(history.evaluate(probe, near)[0].missing == 3, "不确定度过大不能投票");
    history.append(scan(6000, 3));
    check(history.evaluate(scan(6100, 3), {700,800,900})[0].missing == 3, "断流清空旧历史");
    history.append(scan(5000, 3));
    check(history.evaluate(scan(5100, 3), near)[0].hits == 1, "回退后单票");
    um::VisualPatchEvidence now;
    now.stamp_ns = 100;
    now.fx = now.fy = 40.;
    now.cx = now.cy = 12.;
    now.image.width = now.image.height = 25;
    for (int i = 0; i < 625; ++i) now.image.intensities.push_back(10.f*(i%15));
    auto past = now;
    const Eigen::Vector3d p(0.,0.,3.), n(0.,0.,1.);
    check(!um::past_texture_correlation(now,past,p,n), "同一时刻不能自证");
    past.stamp_ns = 50;
    for (auto &value : past.image.intensities) value = 1.2f*value + 15.f;
    auto score = um::past_texture_correlation(now,past,p,n);
    check(score && *score > .999, "线性曝光变化不应触发失配");
    for (auto &value : past.image.intensities) value = 230.f-value;
    score = um::past_texture_correlation(now,past,p,n);
    check(score && *score < -.999, "反相关保留有符号分数");
    for (auto &value : past.image.intensities) value = 10.f;
    check(!um::past_texture_correlation(now,past,p,n), "无纹理不能当作运动");
    std::cout << "因果可见性检查通过\n";
}
