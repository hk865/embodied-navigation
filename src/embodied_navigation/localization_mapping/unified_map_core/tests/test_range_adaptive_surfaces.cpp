// 距离自适应多表面地图单元测试：几何分合、视觉尺度、远距联合、穿空与生命周期继承。

#include "embodied_navigation/unified_map_core/range_adaptive_map.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"
#include "test_surface_observation_test_support.hpp"

#include <Eigen/Geometry>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace embodied_navigation::unified_map;
using umc_test::require;
using umc_test::require_near;
using Vec = Eigen::Vector3d;

namespace {

// 构造单帧静态观测：点用 T_W_I 映射，surface_id 按槽位 0 体素编码。
ObservationFrameRecord make_frame(uint64_t keyframe_id, int64_t stamp_ns,
                                  const std::vector<Vec> &points_W, bool admitted = true) {
    auto frame = umc_test::make_plane_frame(keyframe_id, stamp_ns, points_W, 0, admitted);
    for (auto &point : frame.lidar_points) {
        point.surface_id = encode_surface_id_from_point(point.point_W, 0.5, 0);
    }
    return frame;
}

ObservationFrameRecord make_free_ray_frame(uint64_t keyframe_id, int64_t stamp_ns,
                                           const Vec &origin_W, const Vec &hit_W) {
    ObservationFrameRecord frame;
    frame.scan_seq = keyframe_id;
    frame.keyframe_id = keyframe_id;
    frame.stamp_ns = stamp_ns;
    frame.T_W_I = Eigen::Isometry3d::Identity();
    frame.T_C_W = Eigen::Isometry3d::Identity();
    frame.calibration_revision = 1;
    frame.map_lidar_admitted = true;
    RawRayEvidence ray;
    ray.keyframe_id = keyframe_id;
    ray.surface_id = 0;
    ray.stamp_ns = stamp_ns;
    ray.origin_I = origin_W;
    ray.hit_point_I = hit_W;
    ray.is_hit = false;
    ray.pose_valid = true;
    ray.extrinsic_valid = true;
    ray.in_fov = true;
    ray.calibration_revision = 1;
    frame.rays.push_back(ray);
    return frame;
}

// 构造同一 0.5 m 体素内 90 度 L 形双墙面点云，交点位于体素内。
std::vector<Vec> make_l_corner_points() {
    std::vector<Vec> points;
    // 墙角靠近体素原点，使单面拟合在 x+y 方向上的厚度超过 80 mm；两面各 50 点。
    for (int i = 0; i < 10; ++i) {
        const double along = 0.04 + 0.048 * i;
        for (int j = 0; j < 5; ++j) {
            const double height = 0.06 + 0.10 * j;
            points.emplace_back(0.04, along, height); // 墙 A：法向 X
            points.emplace_back(along, 0.04, height); // 墙 B：法向 Y
        }
    }
    return points;
}

std::vector<Vec> make_l_corner_heldout() {
    std::vector<Vec> points;
    for (int i = 0; i < 6; ++i) {
        const double along = 0.10 + 0.06 * i;
        points.emplace_back(0.042, along, 0.12 + 0.05 * i); // 靠墙 A 的留出点
        points.emplace_back(along, 0.042, 0.12 + 0.05 * i); // 靠墙 B 的留出点
    }
    return points;
}

// 测试一：同体素 90 度 L 形双墙角应分裂为两个槽位，留出误差显著低于单面基线。
void test_l_corner_splits_and_reduces_heldout_error() {
    RangeAdaptiveConfig baseline_config;
    RangeAdaptiveSurfaceMap baseline(AdaptiveMapMode::FixedGridBaseline, baseline_config);
    RangeAdaptiveSurfaceMap full(AdaptiveMapMode::FullRangeAdaptive, RangeAdaptiveConfig{});
    const std::vector<Vec> points = make_l_corner_points();
    for (int frame_index = 0; frame_index < 3; ++frame_index) {
        const ObservationFrameRecord frame =
            make_frame(static_cast<uint64_t>(frame_index + 1), frame_index * 600000000LL, points);
        require(baseline.ingest_frame(frame, frame.T_W_I, frame.T_C_W, false), "基线入库失败");
        require(full.ingest_frame(frame, frame.T_W_I, frame.T_C_W, false), "完整模式入库失败");
    }
    const VoxelKey voxel{0, 0, 0};
    const auto baseline_slots = baseline.surfaces_in_voxel(voxel);
    const auto full_slots = full.surfaces_in_voxel(voxel);
    require(baseline_slots.size() == 1, "基线应保持单槽位");
    require(baseline_slots[0].needs_split && baseline_slots[0].plane_valid,
            "L 形墙角在基线下应因厚度超限标 needs_split");
    require(full_slots.size() == 2, "完整模式应把 L 形墙角分裂为两个槽位");
    require(full_slots[0].slot == 0 && full_slots[1].slot == 1, "槽位编号应为 0 与 1");
    require(full_slots[0].plane_valid && full_slots[1].plane_valid, "两个子面均应有效");
    require(std::abs(full_slots[0].normal_W.dot(full_slots[1].normal_W)) < 0.1,
            "双墙角两子面法向应近似正交");
    require(full_slots[0].state == LifecycleState::Verified &&
                full_slots[1].state == LifecycleState::Verified,
            "经三帧观测后两个子面应晋升 Verified");
    const auto full_stats = full.stats();
    require(full_stats.needs_split_voxels == 0 && full_stats.multi_slot_voxels == 1 &&
                full_stats.multi_slot_surfaces == 1,
            "完整模式应消除 needs_split 并激活多槽位");
    require(full_stats.split_events >= 1 && full_stats.merge_events == 0,
            "L 形墙角应发生分裂且不被误合并");
    require(baseline.stats().needs_split_voxels == 1, "基线应保留 1 个 needs_split 体素");
    // 单面基线在 needs_split 下不提供预测；以同一单面拟合的留出残差作为对照。
    const double baseline_single_mae = [&]() {
        const auto &slot = baseline_slots[0];
        double sum = 0.0;
        for (const Vec &point : make_l_corner_heldout()) {
            sum += std::abs(slot.normal_W.dot(point - slot.center_W));
        }
        return sum / 12.0;
    }();
    require(baseline_single_mae > 0.05, "单面拟合在 L 形墙角的留出残差应显著偏大");
    int matched = 0;
    double full_abs_sum = 0.0;
    for (const Vec &point : make_l_corner_heldout()) {
        const RangeAdaptiveLidarQuery baseline_query =
            baseline.predict_point(point, (point - Vec::Zero()).norm());
        require(!baseline_query.matched, "基线 needs_split 表面不得参与留出预测");
        const RangeAdaptiveLidarQuery query =
            full.predict_point(point, (point - Vec::Zero()).norm());
        if (!query.matched) continue;
        ++matched;
        full_abs_sum += std::abs(query.residual_m);
    }
    require(matched == 12, "完整模式应匹配全部 L 形墙角留出探针");
    const double full_mae = full_abs_sum / 12.0;
    require(full_mae < 0.006, "多槽位留出点面 MAE 应低于 6 mm");
    require(full_mae < 0.1 * baseline_single_mae, "多槽位留出误差应显著低于单面基线");
}

// 测试二：共面噪声点形成弱几何分面时应经马氏/显著性回退合并为单槽位，而非碎裂。
void test_coplanar_noise_merges_instead_of_fragmenting() {
    RangeAdaptiveConfig config;
    config.adaptive_split_min_m = 0.014;
    config.adaptive_split_max_m = 0.014;
    RangeAdaptiveSurfaceMap map(AdaptiveMapMode::FullRangeAdaptive, config);
    std::vector<Vec> points;
    // 两层相距 34 mm 的扁平噪声点云：根厚度超过触发阈值，但子面几何上统计一致。
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 5; ++j) {
            const double x = 1.16 + 0.04 * i;
            const double y = 1.16 + 0.045 * j;
            const double noise = ((i + j) % 2 == 0 ? 1.0 : -1.0) * 0.0015;
            points.emplace_back(x, y, 1.233 + noise);
            points.emplace_back(x, y, 1.267 - noise);
        }
    }
    for (int frame_index = 0; frame_index < 3; ++frame_index) {
        const ObservationFrameRecord frame =
            make_frame(static_cast<uint64_t>(frame_index + 1), frame_index * 600000000LL, points);
        require(map.ingest_frame(frame, frame.T_W_I, frame.T_C_W, false), "共面噪声入库失败");
    }
    const VoxelKey voxel{2, 2, 2};
    const auto slots = map.surfaces_in_voxel(voxel);
    require(slots.size() == 1, "共面噪声点不应碎裂为多个槽位");
    require(slots[0].slot == 0 && slots[0].plane_valid && !slots[0].needs_split,
            "合并后应保持唯一有效槽位");
    require(slots[0].thickness_m < 0.03, "合并后平面厚度应回到噪声水平");
    const auto stats = map.stats();
    require(stats.split_events >= 1, "共面噪声应触发过候选分裂以验证合并路径");
    require(stats.merge_events >= 1, "统计一致的子面应触发合并");
    require(stats.multi_slot_voxels == 0 && stats.multi_slot_surfaces == 0,
            "合并后不应保留多槽位碎裂");
    const RangeAdaptiveLidarQuery query = map.predict_point(Vec(1.25, 1.25, 1.25), 2.2);
    require(query.matched && std::abs(query.residual_m) < 0.04, "合并平面应稳定预测中心留出点");
}

// 测试三：>12 m 远距稀疏墙面在基线下覆盖率为 0，完整模式经 26 邻域大支撑恢复。
void test_far_sparse_wall_recovered_by_neighbor_joint() {
    RangeAdaptiveSurfaceMap baseline(AdaptiveMapMode::FixedGridBaseline, RangeAdaptiveConfig{});
    RangeAdaptiveSurfaceMap intra(AdaptiveMapMode::IntraVoxelMultiSlot, RangeAdaptiveConfig{});
    RangeAdaptiveSurfaceMap full(AdaptiveMapMode::FullRangeAdaptive, RangeAdaptiveConfig{});
    std::vector<Vec> dense;
    std::vector<Vec> sparse;
    for (int y_index = -2; y_index <= 2; ++y_index) {
        for (int z_index = -2; z_index <= 2; ++z_index) {
            if (y_index == 0 && z_index == 0) {
                sparse.emplace_back(12.0, 0.07, 0.06); // 本格单帧仅 1 点，累计 3 点仍不足定面
                continue;
            }
            for (int i = 0; i < 6; ++i) {
                for (int j = 0; j < 6; ++j) {
                    dense.emplace_back(12.0 + 0.002 * ((i + j) % 2),
                                       y_index * 0.5 + 0.08 + 0.05 * i,
                                       z_index * 0.5 + 0.08 + 0.05 * j);
                }
            }
        }
    }
    for (int frame_index = 0; frame_index < 3; ++frame_index) {
        const int64_t stamp = frame_index * 600000000LL;
        const ObservationFrameRecord dense_frame =
            make_frame(static_cast<uint64_t>(frame_index + 1), stamp, dense);
        ObservationFrameRecord sparse_frame =
            make_frame(static_cast<uint64_t>(frame_index + 1), stamp, sparse);
        for (RangeAdaptiveSurfaceMap *map : {&baseline, &intra, &full}) {
            require(map->ingest_frame(dense_frame, dense_frame.T_W_I, dense_frame.T_C_W, false),
                    "远距稠密邻格入库失败");
            require(map->ingest_frame(sparse_frame, sparse_frame.T_W_I, sparse_frame.T_C_W, false),
                    "远距稀疏格入库失败");
        }
    }
    std::vector<Vec> heldout;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 3; ++j) {
            heldout.emplace_back(12.0, 0.08 + 0.08 * i, 0.08 + 0.08 * j);
        }
    }
    int baseline_matched = 0;
    int intra_matched = 0;
    int full_matched = 0;
    int joint_matched = 0;
    double full_abs_sum = 0.0;
    for (const Vec &point : heldout) {
        const double range_m = point.norm();
        require(range_m > 10.0, "远距测试点应处于 >10 m 分桶");
        if (baseline.predict_point(point, range_m).matched) ++baseline_matched;
        if (intra.predict_point(point, range_m).matched) ++intra_matched;
        const RangeAdaptiveLidarQuery query = full.predict_point(point, range_m);
        if (query.matched) {
            ++full_matched;
            if (query.far_joint) ++joint_matched;
            full_abs_sum += std::abs(query.residual_m);
        }
    }
    require(baseline_matched == 0, "基线在 >12 m 稀疏格覆盖率应为 0%");
    require(intra_matched == 0, "多槽位模式未启用远距联合，稀疏格不应恢复");
    require(full_matched == 12 && joint_matched == 12, "完整模式应经 26 邻域联合恢复全部稀疏格探针");
    require(full_abs_sum / 12.0 < 0.02, "远距联合点面 MAE 应低于 20 mm");
    const auto stats = full.stats();
    require(stats.far_joint_voxels >= 1, "远距联合成功体素应被统计");
    require(!full.predict_point(Vec(50.0, 50.0, 50.0), 86.6).matched,
            "无共面邻域的远处查询不得被误匹配");
}

// 测试四：远距掠射自由射线不应误触发 Disputed/Archived；明确穿空射线仍应触发。
void test_far_grazing_beam_does_not_toggle_verified_surface() {
    const Vec plane_point = 12.0 * Vec(0.95, 0.30, 0.10).normalized();
    const Vec ray_dir = Vec(0.95, 0.30, 0.10).normalized();
    const Vec normal(0.0, 1.0, 0.0);
    std::vector<Vec> wall;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            const Vec tangent_x(i * 0.045, 0.0, 0.0);
            const Vec tangent_z(0.0, 0.0, j * 0.045);
            wall.push_back(plane_point + tangent_x + tangent_z);
        }
    }
    const auto build_verified_map = [&](AdaptiveMapMode mode) {
        RangeAdaptiveSurfaceMap map(mode, RangeAdaptiveConfig{});
        for (int frame_index = 0; frame_index < 3; ++frame_index) {
            const ObservationFrameRecord frame =
                make_frame(static_cast<uint64_t>(frame_index + 1),
                           frame_index * 600000000LL, wall);
            require(map.ingest_frame(frame, frame.T_W_I, frame.T_C_W, false), "远距墙面入库失败");
        }
        const VoxelKey voxel =
            VoxelKey{static_cast<int64_t>(std::floor(plane_point.x() / 0.5)),
                     static_cast<int64_t>(std::floor(plane_point.y() / 0.5)),
                     static_cast<int64_t>(std::floor(plane_point.z() / 0.5))};
        const auto slots = map.surfaces_in_voxel(voxel);
        require(slots.size() == 1 && slots[0].state == LifecycleState::Verified,
                "远距墙面三帧后应达到 Verified");
        return map;
    };
    // 掠射余量 0.35 m：基线固定 0.25 m 余量会误触发，完整模式足迹余量约 0.48 m 应抑制。
    const ObservationFrameRecord grazing =
        make_free_ray_frame(4, 1800000000LL, Vec::Zero(), 12.35 * ray_dir);
    RangeAdaptiveSurfaceMap baseline = build_verified_map(AdaptiveMapMode::FixedGridBaseline);
    RangeAdaptiveSurfaceMap full = build_verified_map(AdaptiveMapMode::FullRangeAdaptive);
    require(baseline.ingest_frame(grazing, grazing.T_W_I, grazing.T_C_W, false), "基线掠射帧入库失败");
    require(full.ingest_frame(grazing, grazing.T_W_I, grazing.T_C_W, false), "完整模式掠射帧入库失败");
    const auto baseline_grazing_stats = baseline.stats();
    const auto full_grazing_stats = full.stats();
    require(baseline_grazing_stats.dispute_events >= 1 &&
                baseline_grazing_stats.dispute_events_by_bucket[2] >= 1,
            "基线固定余量应在远距掠射束下误触发 Disputed");
    require(full_grazing_stats.dispute_events == 0 &&
                full_grazing_stats.archive_events == 0,
            "完整模式光束足迹余量应抑制远距掠射束误触发");
    const VoxelKey voxel{static_cast<int64_t>(std::floor(plane_point.x() / 0.5)),
                         static_cast<int64_t>(std::floor(plane_point.y() / 0.5)),
                         static_cast<int64_t>(std::floor(plane_point.z() / 0.5))};
    require(full.surfaces_in_voxel(voxel)[0].state == LifecycleState::Verified,
            "完整模式远距表面应保持 Verified");
    // 明确穿空 2.0 m 的远距射线仍应触发 Disputed，证明抑制来自足迹余量而非关闭负证据。
    const ObservationFrameRecord clear_ray =
        make_free_ray_frame(5, 2400000000LL, Vec::Zero(), 14.0 * ray_dir);
    require(full.ingest_frame(clear_ray, clear_ray.T_W_I, clear_ray.T_C_W, false), "明确穿空帧入库失败");
    const auto full_clear_stats = full.stats();
    require(full_clear_stats.dispute_events >= 1 &&
                full_clear_stats.dispute_events_by_bucket[2] >= 1,
            "明确远距穿空射线仍应触发 Disputed");
    require(full.surfaces_in_voxel(voxel)[0].state == LifecycleState::Disputed,
            "明确穿空后表面应进入 Disputed");
}

// 测试五：弱几何分面在视觉块空间尺度与局部纹理对比支持下应保留为多槽位。
void test_visual_texture_assists_weak_geometry_split() {
    RangeAdaptiveConfig config;
    config.adaptive_split_min_m = 0.014;
    config.adaptive_split_max_m = 0.014;
    const auto make_points = []() {
        std::vector<Vec> points;
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 5; ++j) {
                const double x = 1.16 + 0.04 * i;
                const double y = 1.16 + 0.045 * j;
                const double noise = ((i + j) % 2 == 0 ? 1.0 : -1.0) * 0.0015;
                points.emplace_back(x, y, 1.2275 + noise);
                points.emplace_back(x, y, 1.2725 - noise);
            }
        }
        return points;
    };
    const auto make_patch = [](double z, bool positive_texture) {
        VisualPatchObservation patch;
        patch.surface_id = 1;
        patch.visual_point_id = positive_texture ? 11 : 12;
        patch.keyframe_id = 1;
        patch.stamp_ns = 0;
        patch.point_W = Vec(1.25, 1.25, z);
        patch.normal_W = Vec(0.0, 0.0, 1.0);
        patch.fx = 500.0;
        patch.fy = 500.0;
        patch.cx = 250.0;
        patch.cy = 250.0;
        patch.T_C_W = Eigen::Isometry3d::Identity();
        patch.patch_side = 8;
        for (int i = 0; i < 64; ++i) {
            const float value = ((i % 2) == 0 ? 1.0F : -1.0F);
            patch.ref_patch.push_back(positive_texture ? value : -value);
        }
        return patch;
    };
    RangeAdaptiveSurfaceMap control(AdaptiveMapMode::FullRangeAdaptive, config);
    RangeAdaptiveSurfaceMap assisted(AdaptiveMapMode::FullRangeAdaptive, config);
    const std::vector<Vec> points = make_points();
    for (int frame_index = 0; frame_index < 3; ++frame_index) {
        const int64_t stamp = frame_index * 600000000LL;
        ObservationFrameRecord base =
            make_frame(static_cast<uint64_t>(frame_index + 1), stamp, points);
        ObservationFrameRecord with_visual = base;
        if (frame_index < 2) {
            with_visual.visual_patches.push_back(make_patch(1.2275, true));
            with_visual.visual_patches.push_back(make_patch(1.2725, false));
        }
        require(control.ingest_frame(base, base.T_W_I, base.T_C_W, false), "对照帧入库失败");
        require(assisted.ingest_frame(with_visual, with_visual.T_W_I, with_visual.T_C_W, false),
                "视觉辅助帧入库失败");
    }
    const VoxelKey voxel{2, 2, 2};
    require(control.surfaces_in_voxel(voxel).size() == 1,
            "无视觉支持时弱几何分面应合并回单槽位");
    require(control.stats().texture_assisted_splits == 0, "无视觉块时不应计入纹理辅助分裂");
    const auto assisted_slots = assisted.surfaces_in_voxel(voxel);
    require(assisted_slots.size() == 2, "视觉块尺度与纹理对比应保留弱几何双槽位");
    require(assisted.stats().texture_assisted_splits >= 1, "纹理辅助分裂应被统计");
    require(assisted_slots[0].plane_valid && assisted_slots[1].plane_valid,
            "视觉辅助保留的两子面应几何有效");

    // 把相机光轴对准两层中心，改变相机位置而保持世界系几何与纹理不变。
    const auto visual_slot_count = [&](double camera_z, bool mixed_sizes, int64_t patch_stamp = 0) {
        RangeAdaptiveSurfaceMap map(AdaptiveMapMode::FullRangeAdaptive, config);
        auto frame = make_frame(1, 0, points);
        frame.T_C_W.translation() = Vec(-1.25, -1.25, -camera_z);
        frame.visual_patches = {make_patch(1.2275, true), make_patch(1.2725, false)};
        for (auto &patch : frame.visual_patches) {
            patch.T_C_W = frame.T_C_W;
            patch.stamp_ns = patch_stamp;
            patch.uv_px = Eigen::Vector2d(patch.cx, patch.cy);
        }
        if (mixed_sizes) {
            auto &patch = frame.visual_patches.back();
            patch.patch_side = 4;
            patch.ref_patch.resize(16);
        }
        require(map.ingest_frame(frame, frame.T_W_I, frame.T_C_W, false), "平移相机观测入库失败");
        const auto next = make_frame(2, 600000000LL, points);
        require(map.ingest_frame(next, next.T_W_I, next.T_C_W, false), "平移相机几何更新失败");
        return map.surfaces_in_voxel(voxel).size();
    };
    // 平均深度为 2.75 m 与 7.25 m 时，半块物理尺度分别是 22 mm 与 58 mm，横跨 45 mm 间距。
    require(visual_slot_count(-1.5, false) == 2, "世界到相机变换应给出可分辨双面的正深度");
    require(visual_slot_count(-6.0, false) == 1, "视觉块覆盖过大时不得支持弱几何分面");
    require(visual_slot_count(-1.5, true) == 1, "不同尺寸的视觉块不得直接逐像素对比并支持分面");
    require(visual_slot_count(-1.5, false, 900000000LL) == 1, "未来纹理不得干预当前几何分裂");
    config.merge_chi2_threshold = 20.0;
    require(visual_slot_count(-1.5, false) == 1, "马氏一致的子面即使有纹理差异也应合并");
}

// 等间距二进制坐标便于精确构造同格平行面，避免浮点误差使相同法向意外打破平局。
std::vector<Vec> parallel_wall(double x) {
    std::vector<Vec> points;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            points.emplace_back(x, 0.25 + i / 16.0, 0.25 + j / 16.0);
        }
    }
    return points;
}

// 测试六：争议与归档同时切断本格和邻格查询，恢复阶段只使用本轮命中和时间跨度。
void test_far_clearance_and_fresh_hits() {
    RangeAdaptiveSurfaceMap map(AdaptiveMapMode::FullRangeAdaptive);
    const VoxelKey key{24, 0, 0};
    const Vec center(12.25, 0.25, 0.25);
    const Vec sparse(12.25, 0.75, 0.25);
    const auto wall = parallel_wall(center.x());
    const auto ingest = [&](const ObservationFrameRecord &frame) {
        require(map.ingest_frame(frame, frame.T_W_I, frame.T_C_W, false), "远距恢复测试入库失败");
        return map.surfaces_in_voxel(key).at(0);
    };
    for (int k = 1; k <= 3; ++k) {
        auto points = wall;
        if (k == 1) points.push_back(sparse);
        ingest(make_frame(k, (k - 1) * 600000000LL, points));
    }
    const auto joint = map.predict_point(sparse, sparse.norm());
    require(joint.matched && joint.far_joint && is_valid_surface_id(joint.surface_id),
            "有稀疏支持点的邻格应能借助已验证墙面进行联合预测");
    const Vec shifted(12.45, 0.75, 0.25);
    const auto above_old_gate = map.predict_point(shifted, shifted.norm());
    require(above_old_gate.matched && above_old_gate.far_joint,
            "远距预测必须按统一的半米门限保留大于 15 厘米的误差");
    require_near(std::abs(above_old_gate.residual_m), 0.2, 1e-7, "远距残差不得截断");
    const Vec empty(12.25, 0.25, 0.75);
    require(!map.predict_point(empty, empty.norm()).matched, "单一邻格不足以外推到空格");
    for (int k = 4; k <= 5; ++k) {
        const auto slot = ingest(make_free_ray_frame(k, (k - 1) * 600000000LL,
                                                     Vec(0, 0.25, 0.25), Vec(14, 0.25, 0.25)));
        require(slot.state == (k == 4 ? LifecycleState::Disputed : LifecycleState::Archived),
                "两次明确穿空应先触发争议再归档");
        require(!map.predict_point(center, center.norm()).matched, "穿空后的本格不可自称联合匹配");
        require(!map.predict_point(sparse, sparse.norm()).matched, "穿空后的邻格不能提供联合支撑");
    }
    const auto first = ingest(make_frame(6, 3000000000LL, wall));
    const auto second = ingest(make_frame(7, 3100000000LL, wall));
    const auto third = ingest(make_frame(8, 3200000000LL, wall));
    const auto fourth = ingest(make_frame(9, 3600000000LL, wall));
    require(first.hit_count == 1 && first.state == LifecycleState::Candidate,
            "归档重现首帧仅有一次新命中");
    require(second.hit_count == 2 && second.state == LifecycleState::Active,
            "归档前的旧命中不得使重现次帧直接通过验证");
    require(third.hit_count == 3 && third.state == LifecycleState::Active,
            "新命中跨度仅 0.2 秒时不得通过验证");
    require(fourth.hit_count == 4 && fourth.state == LifecycleState::Verified,
            "新命中达到跨度门槛后应恢复验证");
    require(fourth.point_count == 7 * wall.size(), "重启生命周期不得删除历史几何点");
    auto neighbor = wall;
    for (auto &point : neighbor) point.y() += 0.5;
    for (int k = 10; k <= 12; ++k) ingest(make_frame(k, (k - 3) * 600000000LL, neighbor));
    const auto interpolated = map.predict_point(empty, empty.norm());
    require(interpolated.matched && interpolated.far_joint,
            "两个已验证的共面邻格应可联合预测无本格支持点的探针");
}

// 测试七：平行面的支持点数排名反转时，近面的争议不能转移给获得新命中的远面。
void test_parallel_wall_history_survives_reordering() {
    RangeAdaptiveSurfaceMap map(AdaptiveMapMode::FullRangeAdaptive);
    auto points = parallel_wall(1.1875);
    points.emplace_back(1.1875, 0.25, 0.25);
    const auto rear = parallel_wall(1.28125);
    points.insert(points.end(), rear.begin(), rear.end());
    const auto ingest = [&](const ObservationFrameRecord &frame) {
        require(map.ingest_frame(frame, frame.T_W_I, frame.T_C_W, false), "平行面重排测试入库失败");
    };
    for (int k = 1; k <= 3; ++k) ingest(make_frame(k, (k - 1) * 600000000LL, points));
    // 余量足以穿过近面，却不能越过远面。
    ingest(make_free_ray_frame(4, 1800000000LL, Vec(0, 0.25, 0.25), Vec(1.47, 0.25, 0.25)));
    const VoxelKey key{2, 0, 0};
    const auto before = map.surfaces_in_voxel(key);
    require(before.size() == 2 && before[0].state == LifecycleState::Disputed &&
                before[1].state == LifecycleState::Verified, "重排前只有点数较多的近面应进入争议");
    ingest(make_frame(5, 2400000000LL, rear));
    const auto after = map.surfaces_in_voxel(key);
    require(after.size() == 2, "远面增密后应保留两个独立表面");
    for (const auto &slot : after) {
        if (slot.center_W.x() < 1.25) {
            require(slot.state == LifecycleState::Disputed && slot.free_passes == 1 &&
                        slot.point_count == 78, "点数排名下降的近面必须保留原穿空历史");
        } else {
            require(slot.state == LifecycleState::Verified && slot.free_passes == 0 &&
                        slot.point_count == 100, "远面新增正证据不能清除近面的争议");
        }
    }
}

// 测试八：固定世界系双面及其 30 mm 根厚度，单独改变距离、入射角和模式。
void test_range_and_incidence_change_split_trigger() {
    auto points = parallel_wall(2.22);
    const auto rear = parallel_wall(2.28);
    points.insert(points.end(), rear.begin(), rear.end());
    const auto observe = [&](AdaptiveMapMode mode, const Vec &origin) {
        RangeAdaptiveSurfaceMap map(mode);
        auto frame = make_frame(1, 0, points);
        frame.T_W_I.translation() = origin;
        for (auto &point : frame.lidar_points) point.point_I = point.point_W - origin;
        require(map.ingest_frame(frame, frame.T_W_I, frame.T_C_W, false), "变入射角观测入库失败");
        return map.surfaces_in_voxel(VoxelKey{4, 0, 0});
    };
    const auto full = AdaptiveMapMode::FullRangeAdaptive;
    const Vec near_origin(0, 0.25, 0.25);
    require(observe(AdaptiveMapMode::IntraVoxelMultiSlot, near_origin).size() == 1,
            "固定 35 mm 阈值不应拆分 30 mm 厚的根面");
    require(observe(full, near_origin).size() == 2, "近距正入射应能分辨两层相距 60 mm 的平面");
    const auto far = observe(full, Vec(-18.0, 0.25, 0.25));
    require(far.size() == 1 && far[0].sigma_normal_m > 0.04, "远距测距噪声应使分裂阈值升高");
    // 两个观测位置到中心均为 6.25 m，入射余弦分别约为 1 和 0.28。
    const auto normal = observe(full, Vec(-4.0, 0.25, 0.25));
    const auto oblique = observe(full, Vec(0.5, -5.75, 0.25));
    require(normal.size() == 2 && oblique.size() == 1,
            "相同距离下斜入射角扩散应抑制正入射可分辨的双面");
    require_near(oblique[0].mean_cos_inc, 0.28, 0.001, "入射角应由传感器原点和实际法向确定");
    const double expected = std::sqrt(0.012 * 0.012 + std::pow(0.002 * 6.25, 2) +
                                      std::pow(0.0058 * 6.25, 2) * (1 - 0.28 * 0.28));
    require_near(oblique[0].sigma_normal_m, expected, 0.0001, "斜入射法向不确定度应符合投影公式");
}
// 测试九：给定非零外参，非建图帧不能泄漏支持点，两个距离边界都归中距。
void test_lidar_origin_and_admission() {
    RangeAdaptiveSurfaceMap map(AdaptiveMapMode::FullRangeAdaptive);
    const auto &config = map.config();
    require(bucket_of_range(3.999, config) == 0 && bucket_of_range(4.0, config) == 1 &&
                bucket_of_range(10.0, config) == 1 && bucket_of_range(10.001, config) == 2,
            "距离分桶在 4 m 或 10 m 边界错误");
    const auto points = parallel_wall(4.03125);
    auto first = make_frame(1, 0, points);
    RawRayEvidence ray;
    ray.origin_I = Vec(0.125, 0.25, 0.25);
    ray.hit_point_I = points.front();
    first.rays.push_back(ray);
    const auto ingest = [&](const ObservationFrameRecord &frame) {
        require(map.ingest_frame(frame, frame.T_W_I, frame.T_C_W, false), "激光外参测试入库失败");
    };
    ingest(first);
    ingest(make_frame(2, 300000000LL, points, false));
    const Vec center(4.03125, 0.25, 0.25);
    require(!map.predict_point(center, 3.90625).matched, "拒绝准入的点不能补齐第二次命中");
    ingest(make_frame(3, 600000000LL, points));
    double mean_range = 0.0;
    for (const auto &point : points) mean_range += (point - ray.origin_I).norm();
    const auto slot = map.surfaces_in_voxel(VoxelKey{8, 0, 0}).at(0);
    require_near(slot.mean_range_m, mean_range / points.size(), 1e-6, "应沿用历史命中射线的激光原点");
    require(slot.hit_count == 2 && slot.point_count == 2 * points.size(), "准入支持数错误");
    require(map.predict_point(center, 3.90625).matched, "第二次准入后应可预测");
}
} // 命名空间

int main() {
    try {
        test_l_corner_splits_and_reduces_heldout_error();
        test_coplanar_noise_merges_instead_of_fragmenting();
        test_far_sparse_wall_recovered_by_neighbor_joint();
        test_far_grazing_beam_does_not_toggle_verified_surface();
        test_visual_texture_assists_weak_geometry_split();
        test_far_clearance_and_fresh_hits();
        test_parallel_wall_history_survives_reordering();
        test_range_and_incidence_change_split_trigger();
        test_lidar_origin_and_admission();
        std::cout << "range_adaptive_surfaces: 9 项测试全部通过\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "range_adaptive_surfaces 测试失败: " << error.what() << '\n';
        return 1;
    }
}
