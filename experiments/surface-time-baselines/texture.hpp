#pragma once
#include "embodied_navigation/unified_map_core/temporal_texture.hpp"

// 共视无限正面板的受控例子。固定角度像素重采样，同一物理面内部切向移动没有几何穿空。
namespace {
um::VisualPatchEvidence make_view(int f, int seed, int moves, double speed,
                                  const std::string &pattern, std::mt19937 &rng) {
    um::VisualPatchEvidence v;
    v.fx = v.fy = 200.;
    v.cx = 48.; v.cy = 20.;
    v.stamp_ns = (1LL + f) * 100'000'000;
    v.image.width = 96; v.image.height = 40;
    v.image.intensities.reserve(96*40);
    const double eye = moves*.04*(f*.1-5.);
    v.T_C_W.translation().x() = -eye;
    const double offset = speed*std::max(0., (f-60)*.1);
    std::normal_distribution<double> noise(0.,1.);
    for (int y = 0; y < 40; ++y) for (int x = 0; x < 96; ++x) {
        const double u = x-v.cx+(eye-offset)*v.fx/4.;
        const double phase = .73*seed;
        double signal = 110.;
        if (pattern == "rich")
            signal += 40.*std::sin(.37*u+.31*y+phase) + 24.*std::cos(.49*u-.39*y-phase);
        if (pattern == "repeat")
            signal += 40.*std::cos(.4*std::acos(-1.)*u+phase);
        const double gain = 1.+.08*std::sin(.2*f);
        v.image.intensities.push_back(float(gain*signal+7.*std::cos(.1*f)+noise(rng)));
    }
    return v;
}

void texture_probe(int seed, int moves, double speed, const std::string &pattern) {
    std::mt19937 rng(seed);
    std::vector<um::VisualPatchEvidence> views;
    const std::string scenario = pattern+(speed == 0. ? "_still" : "_slide");
    for (int f = 0; f <= 100; ++f) {
        views.push_back(make_view(f,seed,moves,speed,pattern,rng));
        if (f <= 60) continue;
        for (const auto &arm : arms) {
            int matches = 0, rejects = 0, disagreed = 0, supported = 0;
            for (double x : {-.2,0.,.2}) {
                int good = 0, bad = 0;
                for (int age : arm.ages) {
                    const auto score = um::past_texture_correlation(
                        views.back(), views.at(f-age/100), {x,0.,4.}, Eigen::Vector3d::UnitZ());
                    if (!score) continue;
                    if (*score >= .8) ++good;
                    else ++bad;
                }
                // 只统计光度不相容、支持和未知，不产生几何穿空，也不影响静态面资格。
                matches += good;
                rejects += bad;
                disagreed += bad >= 2;
                supported += good >= 2 && bad == 0;
            }
            std::cout << scenario << ',' << seed << ',' << moves << ',' << (f-60)*100 << ','
                      << arm.name << ",texture,3," << disagreed << ',' << supported << ','
                      << 3-disagreed-supported << ',' << matches << ',' << rejects << ','
                      << 9-matches-rejects << '\n';
        }
    }
}
}
