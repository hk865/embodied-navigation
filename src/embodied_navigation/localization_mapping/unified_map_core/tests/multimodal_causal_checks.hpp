#pragma once

#include "multimodal_motion_data_io.hpp"
#include "multimodal_motion_scene_render.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

// 对照同一组原始观测：篡改评分标签、关闭评分或调低探针上限都不能改变本帧及后续决策。
inline void test_motion_causal_checks(void (*check)(bool, const std::string &)) {
    using namespace embodied_navigation::unified_map;
    using namespace embodied_navigation::unified_map::motion_eval;
    SurfaceMotionConfig config;
    config.emit_decisions = true;
    SurfaceMotionTracker scored(config);
    auto disabled = config;
    disabled.evaluate_heldout = false;
    SurfaceMotionTracker unscored(disabled);
    auto limited = config;
    limited.max_visual_probes_per_frame = 1;
    SurfaceMotionTracker one_probe(limited);
    BenchFrameGT gt;
    const uint64_t panel = encode_surface_id_from_point({0.25, 0.25, 2.25});
    for (int t = 0; t < 22; ++t) {
        auto frame = make_benchmark_frame(BenchScene::SlowSubvoxelForeground, t, gt);
        const auto expected = scored.process_frame(frame);
        for (auto &point : frame.lidar_points) {
            point.is_static = !point.is_static;
        }
        const auto none = unscored.process_frame(frame);
        const auto one = one_probe.process_frame(frame);
        check(none.visual_total_probes == 0 && none.lidar_total_probes == 0 &&
                  one.visual_total_probes <= 1,
              "调整评分预算只改变留出计数");
        for (const auto *actual : {&none, &one}) {
            check(actual->decisions.size() == expected.decisions.size() &&
                      actual->flow_patches_evaluated == expected.flow_patches_evaluated,
                  "改变探针或评分标签不得影响视觉跟踪预算与表面数");
            for (size_t index = 0; index < expected.decisions.size(); ++index) {
                const auto &a = actual->decisions.at(index);
                const auto &b = expected.decisions[index];
                check(a.surface_id == b.surface_id && a.state == b.state &&
                          a.inconsistency.as_array() == b.inconsistency.as_array() &&
                          a.static_probability == b.static_probability &&
                          a.admit_for_matching == b.admit_for_matching,
                      "评分开关和静态标记不应进入五维特征、后验或匹配判定");
                check(std::abs(a.static_probability - 1.0 / (1.0 + std::exp(-a.log_odds))) < 1e-14,
                      "后验与对数几率须逐面一致");
            }
        }
        if (t == 13 || t == 14) {
            const auto record = scored.lookup_surface(panel).value();
            check(std::abs(record.inconsistency.plane - std::sqrt(49.0 / 8) * 0.1 / 0.12) < 1e-8 &&
                      record.inconsistency.depth < 1e-8 &&
                      (record.state == SurfaceMotionState::MovingForeground) == (t == 14),
                  "逐帧一厘米切向位移应连续两帧达到几何确认阈值");
        }
    }

    // 只有下一帧才可读取本帧参考块；未来时间戳的块不能提前注册到地图。
    scored.reset();
    auto first = make_benchmark_frame(BenchScene::SlowSubvoxelForeground, 0, gt);
    for (auto &patch : first.visual_patches) {
        patch.stamp_ns += 2 * kBenchFrameDtNs;
    }
    const auto initial = scored.process_frame(first);
    check(initial.prior_surfaces == 0 && initial.lidar_matched_probes == 0 &&
              initial.visual_total_probes == 0, "首帧不得自匹配");
    const auto second = scored.process_frame(
        make_benchmark_frame(BenchScene::SlowSubvoxelForeground, 1, gt));
    check(second.flow_patches_evaluated == 0 && second.visual_total_probes == 0,
          "未来参考块不得参与当前特征或评分");
    check(scored.process_frame(first).prior_surfaces == 0, "时钟回拨不得继承未来地图");

    std::vector<TumPose> poses(2);
    poses[0].time_s = 1.0L;
    poses[1].time_s = 1.2L;
    poses[1].pose.translation().x() = 9.0;
    check(reference_pose_as_of(poses, 1'150'000'000, 0.5).pose.translation().x() == 0.0 &&
              reference_pose_as_of(poses, 1'200'000'000, 0.5).pose.translation().x() == 9.0,
          "参考位姿只允许持有当前及以前样本，不能插值借用未来位姿");
}

// 构造同格前景、混合射线、重复视角与新占据，直接核对背景几何和状态历史。
inline void test_motion_visibility_checks(void (*check)(bool, const std::string &)) {
    using namespace embodied_navigation::unified_map;
    using namespace embodied_navigation::unified_map::motion_eval;
    const auto sid = encode_surface_id_from_point({0.2, 0.2, 2.4});
    const auto make_plane = [&](int t, double depth) {
        ObservationFrameRecord frame;
        frame.stamp_ns = kBenchBaseStampNs + t * kBenchFrameDtNs;
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                ObservationFrameRecord::LidarPointObs point;
                point.point_I = point.point_W = Eigen::Vector3d(0.14 + x * 0.04, 0.14 + y * 0.04, depth);
                point.surface_id = sid;
                frame.lidar_points.push_back(point);
            }
        }
        return frame;
    };
    const auto ray_frame = [&](int t, double x, bool occluder) {
        ObservationFrameRecord frame;
        frame.stamp_ns = kBenchBaseStampNs + t * kBenchFrameDtNs;
        RawRayEvidence ray;
        ray.stamp_ns = frame.stamp_ns;
        ray.origin_I = {x, 0, 0};
        const Eigen::Vector3d target(0.2, 0.2, 2.4);
        ray.hit_point_I = ray.origin_I + 1.4 * (target - ray.origin_I);
        frame.rays.push_back(ray);
        if (occluder) {
            ray.hit_point_I = ray.origin_I + 0.6 * (target - ray.origin_I);
            frame.rays.push_back(ray);
        }
        return frame;
    };
    SurfaceMotionTracker line;
    auto edge = make_plane(0, 2.4);
    edge.lidar_points.resize(4);
    (void)line.process_frame(edge);
    check(!line.lookup_surface(sid)->plane_valid, "四个共线点不能回退成有效平面");
    for (const auto arm : {SurfaceMotionArm::LidarVoxelVisibilityOnly,
                           SurfaceMotionArm::LidarSubvoxelGeometryAndVisibility,
                           SurfaceMotionArm::FullMultimodalSurfaceMotion}) {
        SurfaceMotionTracker tracker(make_surface_motion_config(arm));
        for (int t = 0; t < 6; ++t) {
            (void)tracker.process_frame(make_plane(t, 2.4));
        }
        auto withheld = make_plane(6, 2.38);
        withheld.map_lidar_admitted = false;
        const auto prior = tracker.lookup_surface(sid).value();
        const auto probes = tracker.process_frame(withheld);
        check(probes.lidar_matched_probes == 16 && std::abs(probes.lidar_abs_sum - 0.32) < 1e-9 &&
                  prior.support_weight == tracker.lookup_surface(sid)->support_weight,
              "非建图帧必须按先验墙面评分且不得写入平面");
        const auto wall = tracker.lookup_surface(sid).value();
        const auto blocked = tracker.process_frame(make_plane(7, 2.06));
        check(blocked.lidar_matched_probes == 0 && blocked.prematch_rejected_lidar_points == 16,
              "与墙同格的近景点不能匹配背景");
        for (int t = 8; t < 12; ++t) {
            (void)tracker.process_frame(ray_frame(t, 0.2 * (t - 8), true));
            const auto hidden = tracker.lookup_surface(sid).value();
            check(hidden.state == SurfaceMotionState::TemporaryOcclusion &&
                      hidden.independent_free_passes == 0 && hidden.inconsistency.visibility == 0 &&
                      hidden.static_probability == wall.static_probability &&
                      hidden.support_weight == wall.support_weight && hidden.center_W == wall.center_W &&
                      hidden.normal_W == wall.normal_W,
                  "出现近景时，混合穿空不得扣分、累计消失票或覆盖墙面几何");
        }
        auto invalid = ray_frame(12, 0, false);
        invalid.rays[0].stamp_ns += kBenchFrameDtNs;
        (void)tracker.process_frame(invalid);
        check(tracker.lookup_surface(sid)->independent_free_passes == 0, "未来射线不能穿空投票");
        for (int t = 13; t < 25; ++t) {
            (void)tracker.process_frame(ray_frame(t, 0, false));
        }
        const auto fixed = tracker.lookup_surface(sid).value();
        check(fixed.independent_free_passes == 1 && fixed.state != SurfaceMotionState::DisappearedStructure,
              "同视角等待超过一秒仍只能算一次穿空");
        (void)tracker.process_frame(ray_frame(25, 0.20, false));
        check(tracker.lookup_surface(sid)->state == SurfaceMotionState::DisappearedStructure,
              "第二空间视角无遮挡穿空才可确认消失");
        const auto reappeared = tracker.process_frame(make_plane(26, 2.10));
        const auto fresh = tracker.lookup_surface(sid).value();
        check(reappeared.lidar_matched_probes == 0 && fresh.support_weight == 16 &&
                  std::abs(fresh.center_W.z() - 2.10) < 1e-9,
              "旧址再占据只能从新几何开始，不能混入旧结构");
    }
}

// 新址在冷启动阶段仍有平移时，不能把这些帧当成静止。配置禁止重定位匹配时，遮挡也不能复开门控。
inline void test_motion_settlement_checks(void (*check)(bool, const std::string &)) {
    using namespace embodied_navigation::unified_map;
    using namespace embodied_navigation::unified_map::motion_eval;
    auto config = make_surface_motion_config(SurfaceMotionArm::LidarSubvoxelGeometryAndVisibility);
    config.admit_relocated_stopped = false;
    SurfaceMotionTracker tracker(config);
    const auto sid = encode_surface_id_from_point({0.35, 0.25, 2.25});
    BenchFrameGT gt;
    for (int t = 0; t <= 24; ++t) {
        auto frame = make_benchmark_frame(BenchScene::RelocatedStoppedObject, t, gt);
        if (t == 15 || t == 16) {
            for (auto &point : frame.lidar_points) {
                if (point.surface_id == sid) {
                    point.point_I.x() -= (17 - t) * 0.01;
                    point.point_W = frame.T_W_I * point.point_I;
                }
            }
        }
        (void)tracker.process_frame(frame);
        if (t >= 15) {
            const auto box = tracker.lookup_surface(sid).value();
            check(!box.admit_for_matching, "重定位匹配策略应作用于整个隔离与停稳过程");
            if (t == 18) {
                check(box.state == SurfaceMotionState::NewlyAppearedForeground,
                      "前两帧的位移不能作为稳定支撑，单帧静止不能直接结算");
            }
        }
    }
    const auto settled = tracker.lookup_surface(sid).value();
    check(settled.state == SurfaceMotionState::RelocatedStoppedObject,
          "连续停稳后仍应更新生命周期，匹配资格单独判定");
    ObservationFrameRecord frame;
    frame.stamp_ns = kBenchBaseStampNs + 25 * kBenchFrameDtNs;
    RawRayEvidence ray;
    ray.hit_point_I = settled.center_W * 0.5;
    frame.rays.push_back(ray);
    (void)tracker.process_frame(frame);
    const auto hidden = tracker.lookup_surface(sid).value();
    check(hidden.state == SurfaceMotionState::TemporaryOcclusion && !hidden.admit_for_matching &&
              hidden.static_probability == settled.static_probability,
          "暂时遮挡不得绕过重定位禁用策略");
}
