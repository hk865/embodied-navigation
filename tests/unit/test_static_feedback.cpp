#include "embodied_navigation/unified_map_core/static_feedback.hpp"
#include "embodied_navigation/unified_map_core/selection_and_zupt.hpp"

#include <stdexcept>

using namespace embodied_navigation::unified_map;

int main() {
    const auto verify = [](bool condition, const char *reason) {
        if (!condition) throw std::runtime_error(reason);
    };
    FusedSurfaceEstimate surface;
    const Eigen::Vector3d anchor(0.21, -0.32, 2.15);
    const Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
    const Eigen::Vector3d offset = anchor + normal * 0.15;
    surface.center_W = anchor;
    surface.normal_W = normal;
    surface.surface_id = UnifiedReversibleMap::pack_grid_surface_id(anchor);
    surface.occupancy_log_odds = 2.55;
    surface.texture_views = 1;
    surface.state = LifecycleState::Verified;
    surface.cov_3x3(2, 2) = 0.02 * 0.02;

    StaticFeedback feedback;
    SnapshotMetadata meta;
    feedback.publish(meta, 100, {surface});
    const auto neutral = [&]() {
        return feedback.lidar_weight(offset, normal) == 1. &&
               feedback.visual_group(anchor, normal, 4) == 4;
    };
    for (int64_t stamp : {99, 100}) {
        feedback.begin_scan(meta, stamp);
        verify(neutral(), "当前帧或未来帧泄漏");
    }
    feedback.begin_scan(meta, 101);
    verify(feedback.lidar_weight(anchor, normal) == 1., "不允许对一致测量重复加权");
    verify(feedback.lidar_weight(offset, -normal) == 0.25, "平行冲突没有降低权重");
    verify(feedback.lidar_weight(offset, Eigen::Vector3d::UnitY()) == 1., "误罚垂直结构");
    verify(feedback.lidar_weight(offset + normal, normal) == 1., "不应将影响扩大到邻居");
    verify(feedback.visual_group(offset, normal, 4) == 4, "深度错配不应复用纹理表面");
    verify(feedback.visual_group(anchor, -normal, 4) == surface.surface_id, "纹理未绑定");

    // 画面中六个不同格的纹理块，同面限制为四个。
    const auto select = [&](bool use_feedback) {
        std::vector<VisualPatchCandidate> patches(6);
        for (size_t i = 0; i < patches.size(); ++i) {
            auto &p = patches[i];
            p.point_world = anchor + Eigen::Vector3d(0.05 * i, 0., 0.);
            p.surface_id = use_feedback ? feedback.visual_group(p.point_world, normal, i) : i;
            p.pixel_uv = {double(i * 12), 0.};
            p.image_grad = {6., 12.};
            p.fx = p.fy = 500.;
            p.quality_ok = true;
        }
        VisualSelectionConfig cfg;
        cfg.grid_cell_px = 8;
        const auto imu = Eigen::Isometry3d::Identity();
        return score_and_select_visual_patches(patches, imu, imu, LidarDiagnosisResult{}, cfg).size();
    };
    verify(select(false) == 6 && select(true) == 4, "同面预算未真正生效");
    auto changed = meta;
    ++changed.pose_revision;
    feedback.begin_scan(changed, 102);
    verify(neutral(), "位姿修订后继续使用旧反馈");
    feedback.publish(meta, 85, {surface});
    feedback.begin_scan(meta, 90);
    verify(neutral(), "时钟回退后泄漏旧历史");
    surface.texture_views = 0;
    feedback.publish(meta, 110, {surface});
    feedback.begin_scan(meta, 120);
    verify(feedback.visual_group(anchor, normal, 4) == 4 &&
           feedback.lidar_weight(offset, normal) == 0.25, "纹理和几何门槛应独立");
    surface.texture_views = 1;
    for (int i = 0; i < 4; ++i) {
        auto rejected = surface;
        if (i == 0) rejected.state = LifecycleState::Disputed;
        if (i == 1) rejected.needs_split = true;
        if (i == 2) rejected.occupancy_log_odds = 0.;
        if (i == 3) rejected.cov_3x3(2, 2) = 0.01;
        feedback.publish(meta, 125, {rejected});
        feedback.begin_scan(meta, 131);
        verify(neutral(), "无效表面仍在改变配准");
    }
}
