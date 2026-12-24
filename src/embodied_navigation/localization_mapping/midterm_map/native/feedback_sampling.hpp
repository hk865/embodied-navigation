#pragma once

#include "window.hpp"
#include <fast_livo2_core/backend/local_feedback.hpp>

namespace midterm {

// 固定原始采样槽，避免掩码改变其他所有点的采样位置。动态点和同根面均不参与
// 选帧、平面拟合、跨帧复见及留出检验；分母仍用剔除前的采样预算。
inline size_t sampleFrame(const LIVMapper &mapper, Frame &frame) {
    using Feedback = fastlivo_backend::LocalFeedback;
    const auto &map = *mapper.voxelmap_manager;
    const auto &pv = mapper._pv_list;
    const auto &mask = map.guard_dynamic_mask;
    const auto blocked = Feedback::dynamicRoots(mapper);
    const size_t count = std::min<size_t>(4096, pv.size());
    frame.dynamic_roots = blocked.size();
    frame.points.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const auto index = i * pv.size() / count;
        if (!mask.empty() && mask[index]) {
            ++frame.dynamic_points;
            continue;
        }
        const auto &p = pv[index];
        const Point body = mapper.extR*p.point_b + mapper.extT;
        if (!blocked.empty() && blocked.count(Feedback::lidarKey(frame.odom*body, map.config_setting_.max_voxel_size_))) {
            ++frame.dynamic_surface_points;
            continue;
        }
        const M3D &R = map.state_.rot_end;
        frame.points.push_back({body, R.transpose()*p.var*R});
    }
    return count;
}

} // 命名空间 midterm
