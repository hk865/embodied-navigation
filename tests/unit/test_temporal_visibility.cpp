#include "embodied_navigation/unified_map_core/temporal_visibility.hpp"

#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace embodied_navigation::unified_map;

namespace {

using Vec = Eigen::Vector3d;
using Label = VisibilityLabel;
constexpr int64_t dt_ns = 100'000'000;

void require(bool passed, const char *message) {
    if (!passed) throw std::runtime_error(message);
}

VisibilityScan scan(int n, std::vector<Vec> points, double sigma_m = 0.02) {
    return {n * dt_ns, Vec::Zero(), std::move(points), sigma_m};
}

// 传感器沿 y 轴横移。对准参考平面的各条射线在当前帧首个可见平面上取样。
std::vector<Label> panel(const std::array<double, 7> &depths, double speed_mps) {
    TemporalVisibility window;
    std::optional<VisibilityResult> out;
    for (int j = 0; j < 7; ++j) {
        auto frame = scan(j, {});
        frame.origin_W.y() = (j - 3) * 0.1 * speed_mps;
        for (int y = -2; y <= 2; ++y) {
            for (int z = -3; z <= 3; ++z) {
                Vec target(depths[3], 0.125 * y, 0.125 * z);
                const Vec dir = target - frame.origin_W;
                frame.points_W.emplace_back(frame.origin_W + dir * (depths[j] / depths[3]));
            }
        }
        out = window.push(std::move(frame));
        require(out.has_value() == (j == 6), "首窗超前输出或未能交付");
    }
    require(out->stamp_ns == 3 * dt_ns && out->labels.size() == 35, "中心帧标识或大小错误");
    if (depths[3] == 6. && depths[0] == 3.) {
        for (auto mask : out->hit_masks) {
            require(mask == 0 || mask == 0b0010110, "遮挡帧不得被用作命中视图");
        }
    }
    return out->labels;
}

void check_panels() {
    for (double v : {0., 0.9}) {
        // 靠墙 30 厘米的行人连续遮挡三帧，含前后穿空。
        for (auto label : panel({3.4, 3.4, 3.1, 3.1, 3.1, 3.4, 3.4}, v)) {
            require(label == Label::Dynamic, "贴墙目标漏检");
        }
        // 前景移走后返回，墙在前后均被挡过。遮挡不能作为墙面消失证据。
        for (auto label : panel({3., 6., 6., 6., 6., 3., 3.}, v)) {
            require(label == Label::Static, "被间歇遮挡的墙遭误删");
        }
        for (auto label : panel({3., 3., 3., 6., 3., 3., 3.}, v)) {
            require(label == Label::Unknown, "全时遮挡不应贡献正负票");
        }
        for (auto label : panel({3., 6., 3., 3., 3., 6., 3.}, v)) {
            require(label == Label::Dynamic, "前后各一次穿空未识别往返前景");
        }
        for (auto label : panel({6., 6., 6., 6., 6., 6., 6.}, v)) {
            require(label == Label::Static, "稳定平面无法在首窗晋升");
        }
    }
}

void check_coverage() {
    TemporalVisibility window;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::optional<VisibilityResult> out;
    for (int j = 0; j < 7; ++j) {
        if (j == 3) {
            out = window.push(scan(j, {{2., 0., 0.}, {0., 2., 0.}, {-2., 0., 0.},
                                       {0., -2., 0.}, {0., 0., 2.}, {0., 0., -2.},
                                       {nan, 0., 0.}, Vec::Zero()}));
        } else {
            // 正 x 方向只有一帧重复穿空，正 y 射线超出角门，负 x 跨方位角接缝。
            // 负 y 绕过近遮挡的远回波禁止投穿空票。极轴正负两端分别检验静态和动态。
            auto frame = scan(j, {{0.25, 4., 0.}, {-2., (j % 2 ? 0.015 : -0.015), 0.},
                                  {0., -1., 0.}, {0.01, -4., 0.}, {0., 0., 2.}, {0., 0., -3.}});
            if (j == 0) frame.points_W.insert(frame.points_W.end(), 12, Vec(4., 0., 0.));
            out = window.push(std::move(frame));
        }
    }
    const std::vector<Label> expected{Label::Unknown, Label::Unknown, Label::Static,
                                      Label::Unknown, Label::Static, Label::Dynamic,
                                      Label::Unknown, Label::Unknown};
    require(out && out->labels == expected, "角度覆盖、遮挡、重复射线或非有限点处理错误");
}

void check_uncertainty() {
    for (double sigma : {0.02, 0.10}) {
        TemporalVisibility window;
        std::optional<VisibilityResult> out;
        for (int j = 0; j < 7; ++j) {
            out = window.push(scan(j, {{j == 3 ? 3.1 : 3.4, 0., 0.}}, sigma));
        }
        require(out && out->labels[0] == (sigma < 0.05 ? Label::Dynamic : Label::Unknown),
                "不确定度未约束穿空证据");
    }
}

void check_no_self_vote() {
    TemporalVisibility window;
    std::optional<VisibilityResult> out;
    for (int j = 0; j < 7; ++j) {
        out = window.push(j >= 2 && j <= 4 ? scan(j, {{1., 0., 0.}}) : scan(j, {}));
    }
    require(out && out->labels[0] == Label::Unknown, "中心帧不应给自己投票");
    require(out->hit_masks == std::vector<uint8_t>{0b0010100}, "无覆盖和中心帧不应有命中位");
}

void check_clock() {
    TemporalVisibility window;
    for (int first : {0, 9, 0, 15}) {
        // 连续十帧后依次模拟时间戳重复、倒退和长断流。
        for (int j = first; j < first + 10; ++j) {
            auto out = window.push(scan(j, {{1., 0., 0.}}));
            if (j - first < 6) {
                require(!out, "时间跳变后仍混入上一窗口");
            } else {
                require(out && out->stamp_ns == (j - 3) * dt_ns, "滑窗中心帧延迟异常");
            }
        }
    }
    window.reset();
    require(!window.push(scan(25, {})), "显式重置未清窗");
}

}

int main() {
    check_panels();
    check_coverage();
    check_uncertainty();
    check_no_self_vote();
    check_clock();
    std::cout << "多帧可见性五组检查通过\n";
}
