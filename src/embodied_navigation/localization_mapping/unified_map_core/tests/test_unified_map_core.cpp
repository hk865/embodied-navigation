#include "embodied_navigation/unified_map_core/adaptive_surface.hpp"
#include "embodied_navigation/unified_map_core/inertial_interval.hpp"
#include "embodied_navigation/unified_map_core/retractable_lag.hpp"
#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"
#include "embodied_navigation/unified_map_core/temporal_visibility.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace embodied_navigation::unified_map;
namespace {
using Vec = Eigen::Vector3d;

void require(bool passed, const std::string &message) {
    if (!passed) {
        throw std::runtime_error(message);
    }
}

void require_near(double actual, double expected, double tolerance, const std::string &message) {
    require(std::abs(actual - expected) <= tolerance, message);
}

template <typename Exception, typename Function>
void require_throws(Function &&function, const std::string &message) {
    bool caught = false;
    try {
        function();
    } catch (const Exception &) {
        caught = true;
    }
    require(caught, message);
}

// 用非共线点同时验证充分统计量的可加性与协方差变换。
Cluster10d make_cluster() {
    Cluster10d cluster;
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            cluster.add_point(Vec(0.2 * x, 0.15 * y, 0.01 * std::sin(x + y)), 1.0 + 0.01 * (x + 2));
        }
    }
    return cluster;
}

void check_cluster_and_gray() {
    const auto cluster = make_cluster();
    require(cluster.point_count == 25 && cluster.weight_sum > 25.0, "点簇累加权重或点数错误");
    const auto original = cluster.eigen_geometry();
    require(original.valid, "点簇几何未形成有效平面");

    Cluster10d left;
    Cluster10d right;
    for (size_t i = 0; i < cluster.point_count; ++i) {
        // 通过解析的平面网格重建左右两半，避免逐点访问充分统计量。
        const int index = static_cast<int>(i);
        const int x = index % 5 - 2;
        const int y = index / 5 - 2;
        (x < 0 ? left : right).add_point(Vec(0.2 * x, 0.15 * y, 0.01 * std::sin(x + y)),
                                        1.0 + 0.01 * (x + 2));
    }
    Cluster10d merged = left;
    merged.merge(right);
    require((merged.first_moment - cluster.first_moment).norm() < 1e-12, "点簇合一阶矩不守恒");
    require((merged.second_moment - cluster.second_moment).norm() < 1e-12, "点簇并二阶矩不守恒");

    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.linear() = Eigen::AngleAxisd(0.63, Vec(1.0, 2.0, -1.0).normalized()).toRotationMatrix();
    T.translation() = Vec(3.0, -2.0, 1.5);
    const auto moved = cluster.transformed(T);
    const auto moved_geometry = moved.eigen_geometry();
    auto merged_moved = left.transformed(T);
    merged_moved.merge(right.transformed(T));
    require((moved.first_moment - merged_moved.first_moment).norm() < 1e-11, "SE(3) 变换与合并不交换");
    require((moved_geometry.centroid - T * original.centroid).norm() < 1e-11, "SE(3) 质心变换错误");
    const Eigen::Matrix3d expected_cov = T.linear() *
        ((cluster.second_moment / cluster.weight_sum) -
         original.centroid * original.centroid.transpose()) * T.linear().transpose();
    const Eigen::Matrix3d actual_cov = (moved.second_moment / moved.weight_sum) -
        moved_geometry.centroid * moved_geometry.centroid.transpose();
    require((expected_cov - actual_cov).norm() < 1e-11, "SE(3) 二阶矩合同变换错误");
    require(std::abs(moved_geometry.normal.dot(T.linear() * original.normal)) > 1.0 - 1e-10,
            "SE(3) 主法向变换错误");

    GrayImageView image;
    image.width = 8;
    image.height = 8;
    image.intensities.resize(64);
    for (int y = 0; y < image.height; ++y) {
        for (int x = 0; x < image.width; ++x) {
            image.intensities[static_cast<size_t>(y) * image.width + x] = 2.0F * x + 3.0F * y;
        }
    }
    double intensity = 0.0;
    double grad_u = 0.0;
    double grad_v = 0.0;
    require(image.sample_bilinear(3.25, 2.5, intensity, grad_u, grad_v), "双线性采样被拒绝");
    require_near(intensity, 14.0, 1e-12, "双线性灰度插值错误");
    require_near(grad_u, 2.0, 1e-12, "横向灰度导数错误");
    require_near(grad_v, 3.0, 1e-12, "纵向灰度导数错误");
    require(!image.sample_bilinear(-1.0, 2.0, intensity, grad_u, grad_v), "边界外采样未拒绝");
}

std::vector<Vec> plane_points(double z) {
    std::vector<Vec> points;
    for (int y = -4; y <= 4; ++y) {
        for (int x = -4; x <= 4; ++x) {
            points.emplace_back(0.02 * x + 0.1, 0.02 * y + 0.1, z);
        }
    }
    return points;
}

KeyframeObservationBatch make_batch(uint64_t id, int64_t stamp_ns) {
    KeyframeObservationBatch batch;
    batch.keyframe_id = id;
    batch.stamp_ns = stamp_ns;
    KeyframeObservationBatch::SurfacePointsI surface;
    surface.surface_id = UnifiedReversibleMap::pack_grid_surface_id(Vec(0.1, 0.1, 0.0));
    surface.points_I = plane_points(0.0);
    batch.lidar_clusters.push_back(std::move(surface));
    return batch;
}

RawRayEvidence make_clear_ray(uint64_t id, uint64_t surface_id, int64_t stamp_ns) {
    RawRayEvidence ray;
    ray.keyframe_id = id;
    ray.surface_id = surface_id;
    ray.stamp_ns = stamp_ns;
    ray.origin_I = Vec(0.1, 0.1, -2.0);
    ray.hit_point_I = Vec(0.1, 0.1, 4.0);
    ray.is_hit = false;
    return ray;
}

void check_lifecycle_and_atomic_rejection() {
    UnifiedReversibleMap map;
    const uint64_t surface_id = UnifiedReversibleMap::pack_grid_surface_id(Vec(0.1, 0.1, 0.0));
    auto first = make_batch(1, 0);
    require(map.ingest_keyframe(first), "首个关键帧未被底图采纳");
    require(map.get_surface(surface_id)->state == LifecycleState::Candidate, "首帧未保持 Candidate");
    require(map.lifecycle_summary().candidate == 1, "Candidate 生命周期统计错误");

    auto second = make_batch(2, 100'000'000);
    require(map.ingest_keyframe(second), "第二个关键帧未被底图采纳");
    require(map.get_surface(surface_id)->state == LifecycleState::Active, "第二帧未晋升 Active");

    auto third = make_batch(3, 1'000'000'000);
    require(map.ingest_keyframe(third), "第三个关键帧未被底图采纳");
    require(map.get_surface(surface_id)->state == LifecycleState::Verified, "满足跨度后未晋升 Verified");
    const auto surfaces = map.query_tracking_surfaces(map.current_metadata());
    require(surfaces.size() == 1 && surfaces.front().tracking_variance_scale == 1.0,
            "Verified 面未进入无膨胀跟踪查询");
    require(map.get_presence_episodes(surface_id).size() == 1, "存在阶段账本未建立");

    auto stale = make_batch(4, 1'100'000'000);
    stale.rays.push_back(make_clear_ray(4, surface_id, stale.stamp_ns));
    // 穿空批次不再携带命中点，避免入库先重置穿空计数。
    stale.lidar_clusters.clear();
    require(map.ingest_keyframe(stale), "首次穿空批次未被底图采纳");
    require(map.get_surface(surface_id)->state == LifecycleState::Disputed, "单次穿空未进入 Disputed");
    auto cleared = make_batch(5, 1'200'000'000);
    cleared.rays.push_back(make_clear_ray(5, surface_id, cleared.stamp_ns));
    cleared.lidar_clusters.clear();
    require(map.ingest_keyframe(cleared), "第二次穿空批次未被底图采纳");
    require(map.get_surface(surface_id)->state == LifecycleState::Archived, "第二次穿空未进入 Archived");
    require(map.query_tracking_surfaces(map.current_metadata()).empty(), "Archived 面仍参与跟踪");
    const auto episodes = map.get_presence_episodes(surface_id);
    require(episodes.size() == 1 && !episodes.front().is_open &&
            episodes.front().t_first_confirmed_cleared_ns == cleared.stamp_ns,
            "归档未封闭存在阶段");

    const auto before_meta = map.current_metadata();
    const auto before_surface = map.get_surface(surface_id);
    const auto before_cluster = map.get_raw_cluster(surface_id, 1);
    BackendDeltaProposal delta;
    delta.base_snapshot_id = before_meta.snapshot_id;
    delta.reset_generation = before_meta.reset_generation + 1;
    delta.base_observation_watermark = before_meta.observation_watermark;
    delta.calibration_revision = before_meta.calibration_revision;
    delta.updated_keyframe_poses[1] = Eigen::Isometry3d::Identity();
    const auto rejected = map.commit_backend_delta(delta);
    require(!rejected.committed && rejected.rejection_reason == "stale_reset_generation",
            "陈旧 reset_generation 未被拒绝");
    require(map.current_metadata().snapshot_id == before_meta.snapshot_id &&
            map.current_metadata().pose_revision == before_meta.pose_revision,
            "拒绝提交仍修改快照元数据");
    const auto after_surface = map.get_surface(surface_id);
    require(after_surface && after_surface->state == before_surface->state &&
            after_surface->version == before_surface->version &&
            (after_surface->center_W - before_surface->center_W).norm() < 1e-12,
            "拒绝提交仍修改表面状态");
    const auto after_cluster = map.get_raw_cluster(surface_id, 1);
    require(after_cluster && (after_cluster->first_moment - before_cluster->first_moment).norm() < 1e-12,
            "拒绝提交仍修改原始点簇");

    delta.reset_generation = before_meta.reset_generation;
    delta.calibration_revision = before_meta.calibration_revision + 1;
    require(map.commit_backend_delta(delta).rejection_reason == "calibration_revision_mismatch",
            "标定代际不一致未被拒绝");
    delta.calibration_revision = before_meta.calibration_revision;
    const auto committed = map.commit_backend_delta(delta);
    require(committed.committed && map.current_metadata().snapshot_id == committed.new_snapshot_id,
            "有效恒等修订无法提交");
    require(map.get_surface(surface_id)->state == LifecycleState::Archived,
            "重放历史射线改变了生命周期状态");
    map.trigger_reset();
    require(map.lifecycle_summary().keyframes == 0 && map.current_metadata().reset_generation == 1,
            "重置未清空地图并推进代际");
}

std::vector<VisibilityLabel> panel_labels(const std::array<double, 7> &depths) {
    constexpr int64_t dt_ns = 100'000'000;
    TemporalVisibility window;
    std::optional<VisibilityResult> result;
    for (int frame = 0; frame < 7; ++frame) {
        VisibilityScan scan;
        scan.stamp_ns = frame * dt_ns;
        scan.origin_W = Vec(0.0, (frame - 3) * 0.1, 0.0);
        for (int y = -2; y <= 2; ++y) {
            for (int z = -3; z <= 3; ++z) {
                const Vec target(depths[3], 0.125 * y, 0.125 * z);
                const Vec direction = target - scan.origin_W;
                scan.points_W.push_back(scan.origin_W + direction * (depths[frame] / depths[3]));
            }
        }
        result = window.push(std::move(scan));
        require(result.has_value() == (frame == 6), "七帧窗口输出时机错误");
    }
    require(result->stamp_ns == 3 * dt_ns && result->labels.size() == 35, "中心帧标识或标签数错误");
    return result->labels;
}

void check_temporal_visibility() {
    for (auto label : panel_labels({3.4, 3.4, 3.1, 3.1, 3.1, 3.4, 3.4})) {
        require(label == VisibilityLabel::Dynamic, "贴墙往返前景未被标为动态");
    }
    for (auto label : panel_labels({6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0})) {
        require(label == VisibilityLabel::Static, "稳定墙未被标为静态");
    }
    for (auto label : panel_labels({3.0, 6.0, 3.0, 3.0, 3.0, 6.0, 3.0})) {
        require(label == VisibilityLabel::Dynamic, "前后各一次穿空未被标为动态");
    }
    for (auto label : panel_labels({3.0, 6.0, 6.0, 6.0, 6.0, 3.0, 3.0})) {
        require(label == VisibilityLabel::Static, "遮挡被误当作墙面消失");
    }
}

void check_partition_surfaces() {
    const auto wall = plane_points(0.0);
    std::vector<size_t> wall_indices;
    for (size_t i = 0; i < wall.size(); ++i) {
        wall_indices.push_back(i);
    }
    SurfaceViews no_views{};
    PartitionCounts counts;
    const auto single = partition_surfaces(wall, wall_indices, no_views, {}, &counts);
    require(single.size() == 1 && single.front().indices.size() == wall.size(),
            "单平面墙被错误拆分或丢失点");
    require(counts.geometry_splits == 0 && counts.texture_splits == 0, "单平面墙触发了拆分计数");

    auto points = wall;
    const auto second = plane_points(0.16);
    points.insert(points.end(), second.begin(), second.end());
    std::vector<size_t> indices;
    for (size_t i = 0; i < points.size(); ++i) {
        indices.push_back(i);
    }
    const auto parts = partition_surfaces(points, indices, no_views, {}, &counts);
    require(parts.size() == 2 && counts.geometry_splits == 1 && counts.texture_splits == 0,
            "无图像双平行面未执行几何拆分");
    std::vector<size_t> assigned(points.size(), 0);
    for (const auto &part : parts) {
        require(part.indices.size() == wall.size(), "双平面拆分两侧支持点数错误");
        require(part.geometry.valid && std::abs(part.geometry.normal.z()) > 0.999,
                "拆分平面法向不准确");
        const double center_z = part.geometry.centroid.z();
        require(std::min(std::abs(center_z), std::abs(center_z - 0.16)) < 1e-8,
                "拆分平面对应了错误的高度");
        for (size_t index : part.indices) {
            require(index < assigned.size() && ++assigned[index] == 1, "拆分丢失或重复分配点");
        }
    }
    require(parts[0].geometry.centroid.z() != parts[1].geometry.centroid.z(),
            "双平面拆分产生两个同一平面");

    static_assert(!AdaptiveSurfaceOptions{}.allow_texture_split, "纹理触发分裂必须默认关闭");
    static_assert(RealtimeDynamicFilterConfig{}.ray_surface_margin_m == 0.45,
                  "实时射线表面余量默认值发生改变");
    static_assert(RealtimeDynamicFilterConfig{}.max_sampled_rays == 256,
                  "实时射线采样上限默认值发生改变");

    // 间距不足且无纹理的候选必须回退为完整单面，所有点仍可由调用方使用。
    auto close_points = wall;
    const auto close_second = plane_points(0.06);
    close_points.insert(close_points.end(), close_second.begin(), close_second.end());
    std::vector<size_t> close_indices;
    for (size_t i = 0; i < close_points.size(); ++i) {
        close_indices.push_back(i);
    }
    PartitionCounts fallback_counts;
    const auto fallback = partition_surfaces(close_points, close_indices, no_views, {},
                                              &fallback_counts);
    require(fallback.size() == 1 && fallback.front().indices == close_indices &&
            fallback_counts.deferred == 1 && fallback_counts.geometry_splits == 0,
            "弱分裂回退丢失点或错误计数");
    AdaptiveSurfaceOptions texture_enabled;
    texture_enabled.allow_texture_split = true;
    PartitionCounts no_texture_counts;
    const auto no_texture = partition_surfaces(close_points, close_indices, no_views, {},
                                               &no_texture_counts, texture_enabled);
    require(no_texture.size() == 1 && no_texture.front().indices == close_indices &&
            no_texture_counts.deferred == 1 && no_texture_counts.texture_splits == 0,
            "允许纹理但缺少纹理时未保持单面回退");
}

std::vector<Vec> vertical_plane_points(double x, double z_center) {
    std::vector<Vec> points;
    for (int y = -4; y <= 4; ++y) {
        for (int z = -4; z <= 4; ++z) {
            points.emplace_back(x, 0.1 + 0.02 * y, z_center + 0.02 * z);
        }
    }
    return points;
}

void check_texture_masks_and_verification() {
    const auto wall = vertical_plane_points(0.0, 0.1);
    std::vector<size_t> indices;
    for (size_t i = 0; i < wall.size(); ++i) indices.push_back(i);
    std::array<VisualPatchEvidence, 7> images;
    SurfaceViews views;
    for (size_t i = 0; i < images.size(); ++i) {
        auto &image = images[i];
        image.stamp_ns = static_cast<int64_t>(i) * 100000000;
        image.T_C_W.linear() << 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0;
        image.T_C_W.translation() = Vec(0.0, 0.0, 2.0);
        image.fx = image.fy = 160.0;
        image.cx = 64.0;
        image.cy = 48.0;
        image.image.width = image.image.height = 128;
        for (int y = 0; y < 128; ++y) {
            for (int x = 0; x < 128; ++x) {
                image.image.intensities.push_back(static_cast<float>(
                    128.0 + 42.0 * std::sin(0.51 * x) + 29.0 * std::cos(0.73 * y)));
            }
        }
        views[i] = &image;
    }

    PartitionCounts empty_counts;
    const auto empty_masks = partition_surfaces(wall, indices, views, {}, &empty_counts);
    require(empty_masks.size() == 1 && empty_masks.front().indices == indices &&
            !empty_masks.front().patch && empty_counts.trials == 0,
            "空命中掩码未安全跳过纹理验证");
    PartitionCounts short_counts;
    const auto short_masks = partition_surfaces(wall, indices, views, {0x7f}, &short_counts);
    require(short_masks.size() == 1 && short_masks.front().indices == indices &&
            !short_masks.front().patch && short_counts.trials == 0,
            "短命中掩码越界或未安全跳过纹理验证");
    const std::vector<uint8_t> full_masks(indices.size(), 0x7f);
    PartitionCounts full_counts;
    const auto full = partition_surfaces(wall, indices, views, full_masks, &full_counts);
    require(full.size() == 1 && full.front().patch && full_counts.trials == 1 &&
            full.front().patch->sample_uv.size() == 49,
            "完整七视角命中掩码未通过纹理验证，试验次数 " +
            std::to_string(full_counts.trials));
    require_throws<std::invalid_argument>([&]() {
        partition_surfaces(wall, {wall.size()}, views, full_masks);
    }, "越界点索引未显式拒绝");

    auto points = wall;
    const auto second = vertical_plane_points(0.06, 0.35);
    points.insert(points.end(), second.begin(), second.end());
    std::vector<size_t> split_indices;
    for (size_t i = 0; i < points.size(); ++i) split_indices.push_back(i);
    const std::vector<uint8_t> split_masks(points.size(), 0x7f);
    AdaptiveSurfaceOptions options;
    options.allow_texture_split = true;
    PartitionCounts texture_counts;
    const auto split = partition_surfaces(points, split_indices, views, split_masks,
                                          &texture_counts, options);
    require(split.size() == 2 && split[0].patch && split[1].patch &&
            texture_counts.texture_splits == 1 && texture_counts.geometry_splits == 0,
            "多视角非重叠纹理未触发弱几何分裂");
    PartitionCounts default_counts;
    const auto fallback = partition_surfaces(points, split_indices, views, split_masks,
                                             &default_counts);
    require(fallback.size() == 1 && fallback.front().indices == split_indices &&
            default_counts.deferred == 1 && default_counts.texture_splits == 0,
            "纹理分裂默认关闭或回退丢失点");
}

std::vector<ImuReading> make_imu() {
    std::vector<ImuReading> samples;
    for (int i = 0; i <= 20; ++i) {
        samples.push_back({i * 5'000'000LL, Vec(0.01, -0.02, 0.005), Vec(0.2, -0.1, 9.81)});
    }
    return samples;
}

InertialState perturbed_state(const InertialState &state, const LagVector &delta) {
    InertialState out = state;
    out.R = state.R * Eigen::AngleAxisd(delta.head<3>().norm(),
                                       delta.head<3>().normalized()).toRotationMatrix();
    out.p += delta.segment<3>(3);
    out.v += delta.segment<3>(6);
    out.bg += delta.segment<3>(9);
    out.ba += delta.tail<3>();
    return out;
}

void check_inertial_validation_and_jacobian() {
    const auto samples = make_imu();
    InertialState start;
    for (int field = 0; field < 3; ++field) {
        for (double invalid : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN()}) {
            ImuNoiseParams noise;
            if (field == 0) noise.gyro_psd = invalid;
            if (field == 1) noise.accel_psd = invalid;
            if (field == 2) noise.bias_psd = invalid;
            require_throws<std::invalid_argument>([&]() {
                InertialInterval invalid_interval(samples, start, noise);
            }, "无效 IMU 功率谱未显式拒绝");
        }
    }
    require_throws<std::invalid_argument>([&]() {
        InertialInterval empty({}, start);
    }, "空 IMU 序列未显式拒绝");
    require_throws<std::invalid_argument>([&]() {
        InertialInterval single({samples.front()}, start);
    }, "单样本 IMU 区间未显式拒绝");
    auto duplicate = samples;
    duplicate[1].stamp_ns = duplicate[0].stamp_ns;
    require_throws<std::invalid_argument>([&]() {
        InertialInterval invalid_interval(duplicate, start);
    }, "重复 IMU 时间戳未显式拒绝");
    auto decreasing = samples;
    decreasing[1].stamp_ns = decreasing[0].stamp_ns - 1;
    require_throws<std::invalid_argument>([&]() {
        InertialInterval invalid_interval(decreasing, start);
    }, "倒退 IMU 时间戳未显式拒绝");
    auto non_finite = samples;
    non_finite[1].gyro.x() = std::numeric_limits<double>::quiet_NaN();
    require_throws<std::invalid_argument>([&]() {
        InertialInterval invalid_interval(non_finite, start);
    }, "非有限角速度未显式拒绝");
    non_finite = samples;
    non_finite[1].accel.z() = std::numeric_limits<double>::infinity();
    require_throws<std::invalid_argument>([&]() {
        InertialInterval invalid_interval(non_finite, start);
    }, "非有限加速度未显式拒绝");

    const Vec gravity(0.0, 0.0, -9.81);
    const InertialInterval interval(samples, start);
    const auto predicted = interval.predict(start, gravity);
    const auto rows = interval.linearize(start, predicted, gravity);
    constexpr double epsilon = 1e-6;
    for (int column = 0; column < 30; ++column) {
        LagVector delta = LagVector::Zero();
        delta[column % 15] = epsilon;
        // 前十五列扰动起点，后十五列扰动终点，与 J 的左右状态块划分一致。
        const auto plus = column < 15
            ? interval.linearize(perturbed_state(start, delta), predicted, gravity).residual
            : interval.linearize(start, perturbed_state(predicted, delta), gravity).residual;
        const auto minus = column < 15
            ? interval.linearize(perturbed_state(start, -delta), predicted, gravity).residual
            : interval.linearize(start, perturbed_state(predicted, -delta), gravity).residual;
        const LagVector numerical = (plus - minus) / (2.0 * epsilon);
        const LagVector analytical = rows.J.col(column);
        const double relative_error = (numerical - analytical).norm() / (1.0 + analytical.norm());
        require(relative_error < 1e-6,
                "白化 IMU 雅可比与有限差分不一致，列 " + std::to_string(column));
    }
}

void check_lag_rejections_and_sliding_equivalence() {
    {
        LagPrior degenerate;
        degenerate.H = LagMatrix::Identity();
        degenerate.H(0, 0) = 0.0;
        // 无约束或近奇异先验可建档，但必须等节点观测补齐后再求解。
        RetractableLag invalid_lag(degenerate);
        require_throws<std::runtime_error>([&]() {
            invalid_lag.solve();
        }, "秩亏或近奇异滑窗先验未显式拒绝");
    }
    LagPrior negative_prior;
    negative_prior.H = LagMatrix::Identity();
    negative_prior.H(0, 0) = -1.0;
    require_throws<std::runtime_error>([&]() {
        RetractableLag invalid_lag(negative_prior);
    }, "负定先验未在构造期拒绝");
    LagPrior asymmetric_prior;
    asymmetric_prior.H = LagMatrix::Identity();
    asymmetric_prior.H(0, 1) = 1.0;
    require_throws<std::runtime_error>([&]() {
        RetractableLag invalid_lag(asymmetric_prior);
    }, "非对称先验未在构造期拒绝");

    // 两条几乎共线的扫描平面构成精确多尺度复现，平衡缩放后仍保留微小方向信息。
    for (double d : {0.01, 0.0, 1e-10}) {
        LagPrior unconstrained;
        unconstrained.H = LagMatrix::Identity();
        unconstrained.H(0, 0) = unconstrained.H(1, 1) = 0.0;
        RetractableLag coupled_lag(unconstrained);
        ScanInformation scan(2);
        PoseRow row1;
        row1 << 1.0, 1.0 + d, 0.0, 0.0, 0.0, 0.0, 0.0;
        PoseRow row2;
        row2 << 1.0, 1.0 - d, 0.0, 0.0, 0.0, 0.0, 2.0;
        scan.add(0, row1);
        scan.add(1, row2);
        coupled_lag.replace(0, scan.gram());
        if (d == 0.01) {
            const auto solution = coupled_lag.solve();
            require(solution.size() == 1 &&
                    (solution[0].head<2>() - Eigen::Vector2d(-101.0, 100.0)).norm() < 1e-6,
                    "弱耦合平面未解得正确状态");
        } else {
            require_throws<std::runtime_error>([&]() {
                coupled_lag.solve();
            }, "共线或近共线平面未显式拒绝");
        }
    }

    require(eliminate_exposure(PatchGram::Zero()).isZero(), "空曝光信息未返回零矩阵");
    PoseGram zero_column = PoseGram::Zero();
    zero_column.topLeftCorner<6, 6>() = Eigen::Matrix<double, 6, 6>::Identity();
    zero_column(6, 6) = 1.0;
    PatchGram no_exposure = PatchGram::Zero();
    no_exposure.topLeftCorner<6, 6>() = zero_column.topLeftCorner<6, 6>();
    no_exposure(7, 7) = 1.0;
    require((eliminate_exposure(no_exposure) - zero_column).norm() < 1e-12,
            "零曝光列未直接保留 pose 信息");
    for (double residual : {0.0, 1e-5}) {
        PoseRow patch;
        patch << 0.3, -0.2, 0.1, 0.4, -0.5, 0.6, 0.7;
        Eigen::Matrix<double, 8, 1> augmented;
        augmented.head<6>() = patch.head<6>();
        augmented[6] = patch[6];
        augmented[7] = residual;
        const PatchGram information = augmented * augmented.transpose();
        const PoseGram expected = patch[6] == 0.0
            ? PoseGram(patch * patch.transpose()) : PoseGram::Zero();
        require((eliminate_exposure(information) - expected).norm() < 1e-12,
                "零残差或微小残差单 patch 曝光消元错误");
    }
    PatchGram degenerate_patch = PatchGram::Identity();
    degenerate_patch(6, 6) = 0.0;
    degenerate_patch(0, 6) = degenerate_patch(6, 0) = 1.0;
    require_throws<std::runtime_error>([&]() {
        eliminate_exposure(degenerate_patch);
    }, "零曝光块未显式拒绝");
    degenerate_patch = PatchGram::Identity();
    degenerate_patch(6, 6) = 1e-13;
    require_throws<std::runtime_error>([&]() {
        eliminate_exposure(degenerate_patch);
    }, "近零曝光块未显式拒绝");
    PatchGram non_finite_patch = PatchGram::Identity();
    non_finite_patch(0, 0) = std::numeric_limits<double>::quiet_NaN();
    require_throws<std::runtime_error>([&]() {
        eliminate_exposure(non_finite_patch);
    }, "非有限曝光信息矩阵未显式拒绝");

    constexpr size_t frames = 18;
    LagPrior prior;
    prior.H = LagMatrix::Identity();
    RetractableLag lag(prior);
    Eigen::MatrixXd full = Eigen::MatrixXd::Zero(15 * frames, 15 * frames);
    Eigen::VectorXd g = Eigen::VectorXd::Zero(15 * frames);
    full.topLeftCorner<15, 15>() = prior.H;
    std::vector<PoseGram> observations(frames, PoseGram::Zero());
    for (size_t frame = 1; frame < frames; ++frame) {
        InertialRows edge;
        edge.J.leftCols<15>() = -LagMatrix::Identity() + 0.01 * LagMatrix::Random();
        edge.J.rightCols<15>().setIdentity();
        edge.residual.setRandom();
        const auto offset = 15 * (frame - 1);
        full.block<30, 30>(offset, offset) += edge.J.transpose() * edge.J;
        g.segment<30>(offset) += edge.J.transpose() * edge.residual;
        PoseRow row;
        row.setRandom();
        PoseGram observation = row * row.transpose();
        if (frame >= 6) {
            // 迟到三帧的观测替换持续落在当前七节点窗口内。
            const size_t replaced = frame - 3;
            const size_t window_begin = frame - std::min<size_t>(frame, 7);
            lag.replace(replaced - window_begin, PoseGram::Zero());
            full.block<6, 6>(15 * replaced, 15 * replaced) -=
                observations[replaced].topLeftCorner<6, 6>();
            g.segment<6>(15 * replaced) -= observations[replaced].topRightCorner<6, 1>();
        }
        observations[frame] = observation;
        lag.append(edge, observation);
        full.block<6, 6>(15 * frame, 15 * frame) += observation.topLeftCorner<6, 6>();
        g.segment<6>(15 * frame) += observation.topRightCorner<6, 1>();

        const auto solution = lag.solve();
        const size_t begin = frame + 1 - solution.size();
        require(solution.size() == std::min<size_t>(frame + 1, 7), "滑窗容量不是七节点");
        const size_t active_size = 15 * solution.size();
        const size_t active_offset = 15 * begin;
        Eigen::MatrixXd reduced = full.block(active_offset, active_offset, active_size, active_size);
        Eigen::VectorXd reduced_g = g.segment(active_offset, active_size);
        if (begin > 0) {
            // 独立稠密舒尔补给出旧帧消元后的边界先验，再与增量滑窗逐状态比较。
            const Eigen::MatrixXd prefix = full.block(0, 0, active_offset, active_offset);
            const Eigen::MatrixXd cross = full.block(0, active_offset, active_offset, active_size);
            const Eigen::LLT<Eigen::MatrixXd> factor(prefix);
            require(factor.info() == Eigen::Success, "稠密边界先验分解失败");
            const Eigen::MatrixXd schur = cross.transpose() * factor.solve(cross);
            const Eigen::VectorXd schur_g = cross.transpose() * factor.solve(g.head(active_offset));
            reduced -= schur;
            reduced_g -= schur_g;
        }
        const Eigen::LLT<Eigen::MatrixXd> active_factor(reduced);
        require(active_factor.info() == Eigen::Success && reduced.allFinite() && reduced_g.allFinite(),
                "稠密舒尔补系统非有限或分解失败，帧 " + std::to_string(frame));
        const Eigen::VectorXd batch = active_factor.solve(-reduced_g);
        for (size_t i = 0; i < solution.size(); ++i) {
            require((solution[i] - batch.segment<15>(15 * i)).norm() < 1e-9,
                    "十八帧滑窗与稠密舒尔补解不一致");
        }
    }
}

void check_inertial_and_retractable_lag() {
    const auto samples = make_imu();
    InertialState start;
    start.p = Vec(1.0, 2.0, 3.0);
    start.v = Vec(0.3, -0.2, 0.1);
    InertialInterval interval(samples, start);
    const InertialInterval explicit_default(samples, start, ImuNoiseParams{});
    const Vec gravity(0.0, 0.0, -9.81);
    const auto predicted = interval.predict(start, gravity);
    require(predicted.R.allFinite() && predicted.p.allFinite() && predicted.v.allFinite(),
            "IMU 预测出现非有限状态");
    // 非零角速度使水平加速度在离散中点积分中产生少量横向耦合。
    require((predicted.v - start.v - 0.1 * (gravity + Vec(0.2, -0.1, 9.81))).norm() < 2e-3,
            "IMU 速度积分错误");
    const auto rows = interval.linearize(start, predicted, gravity);
    require(rows.residual.norm() < 1e-10 && rows.J.allFinite(), "预测点处 IMU 残差不归零");
    require((rows.J - explicit_default.linearize(start, predicted, gravity).J).norm() < 1e-12,
            "默认噪声与显式默认噪声不一致");
    ImuNoiseParams quiet;
    quiet.gyro_psd *= 0.01;
    quiet.accel_psd *= 0.01;
    quiet.bias_psd *= 0.01;
    const InertialInterval quiet_interval(samples, start, quiet);
    require(quiet_interval.linearize(start, predicted, gravity).J.norm() > rows.J.norm(),
            "传感器 PSD 覆盖未改变噪声权重");

    ScanInformation scan(6);
    std::array<PoseRow, 6> original;
    for (size_t i = 0; i < original.size(); ++i) {
        original[i] = PoseRow::Random();
        scan.add(i, original[i]);
    }
    for (size_t i = 0; i < 3; ++i) {
        require(scan.remove(i), "观测撤销失败");
        require(!scan.remove(i), "重复撤销错误地再次扣减");
        require((scan.rebuild() - scan.gram()).norm() < 1e-10, "逐点撤销不等于全量重建");
    }

    Eigen::Matrix<double, 32, 8> pixels = Eigen::Matrix<double, 32, 8>::Random();
    const auto exposure = pixels.col(6);
    Eigen::Matrix<double, 32, 7> projected_rows;
    projected_rows << pixels.leftCols<6>(), pixels.col(7);
    const auto projected = projected_rows - exposure *
        (exposure.transpose() * projected_rows) / exposure.squaredNorm();
    require((projected.transpose() * projected - eliminate_exposure(pixels.transpose() * pixels)).norm() < 1e-10,
            "曝光消元不等于观测投影");

    LagPrior prior;
    prior.H = LagMatrix::Identity();
    RetractableLag lag(prior);
    constexpr size_t frames = 6;
    Eigen::MatrixXd full = Eigen::MatrixXd::Zero(15 * frames, 15 * frames);
    Eigen::VectorXd g = Eigen::VectorXd::Zero(15 * frames);
    full.topLeftCorner<15, 15>() = prior.H;
    std::vector<PoseGram> observations(frames, PoseGram::Zero());
    for (size_t frame = 1; frame < frames; ++frame) {
        // 使用良态人工边单独校验滑窗消元，避免默认 IMU 白化的极端条件数掩盖算法差异。
        InertialRows edge;
        edge.J.leftCols<15>() = -LagMatrix::Identity() + 0.01 * LagMatrix::Random();
        edge.J.rightCols<15>().setIdentity();
        edge.residual.setRandom();
        const auto offset = 15 * (frame - 1);
        full.block<30, 30>(offset, offset) += edge.J.transpose() * edge.J;
        g.segment<30>(offset) += edge.J.transpose() * edge.residual;
        PoseRow row;
        row.setRandom();
        const PoseGram observation = row * row.transpose();
        observations[frame] = observation;
        lag.append(edge, observation);
        full.block<6, 6>(15 * frame, 15 * frame) += observation.topLeftCorner<6, 6>();
        g.segment<6>(15 * frame) += observation.topRightCorner<6, 1>();
    }
    const auto check_dense = [&]() {
        const auto solution = lag.solve();
        require(solution.size() == frames, "滑窗节点数量错误");
        const Eigen::VectorXd batch = full.llt().solve(-g);
        for (size_t i = 0; i < frames; ++i) {
            require((solution[i] - batch.segment<15>(15 * i)).norm() < 1e-9,
                    "增量滑窗解不等于稠密全量重建，节点 " + std::to_string(i) +
                    " 误差 " + std::to_string((solution[i] - batch.segment<15>(15 * i)).norm()));
        }
    };
    check_dense();
    require(lag.last_eliminations() == frames, "首次求解未执行全部消元");
    lag.solve();
    require(lag.last_eliminations() == 0, "无改动求解仍重复消元");

    const size_t replaced = 3;
    lag.replace(replaced, PoseGram::Zero());
    full.block<6, 6>(15 * replaced, 15 * replaced) -= observations[replaced].topLeftCorner<6, 6>();
    g.segment<6>(15 * replaced) -= observations[replaced].topRightCorner<6, 1>();
    check_dense();
    require(lag.last_eliminations() == frames - replaced, "替换后未复用未改动前缀");
}

void check_schur_rounding_and_exposure_scale() {
    std::vector<ImuReading> stationary;
    for (int i = 0; i <= 20; ++i) {
        stationary.push_back({i * 5000000LL, Vec::Zero(), Vec::Zero()});
    }
    InertialState start;
    InertialState end;
    end.p.x() = 0.01;
    const auto translation_rows = InertialInterval(stationary, start).linearize(
        start, end, Vec::Zero());
    require((translation_rows.J.col(3) + translation_rows.J.col(18)).norm() == 0.0,
            "全局 X 平移未形成精确共同零空间");
    LagPrior translation_prior;
    translation_prior.H = LagMatrix::Identity();
    translation_prior.H(3, 3) = 0.0;
    RetractableLag translation_lag(translation_prior);
    PoseGram anchor = PoseGram::Zero();
    anchor(3, 3) = 1.0;
    translation_lag.append(translation_rows, anchor);
    for (bool anchored : {true, false, true}) {
        translation_lag.replace(1, anchored ? anchor : PoseGram::Zero());
        if (anchored) {
            const auto solution = translation_lag.solve();
            require(solution.size() == 2 && std::abs(solution[0](3) - 0.01) < 1e-8 &&
                    std::abs(solution[1](3)) < 1e-8,
                    "有锚点的全局平移未正确求解");
        } else {
            require_throws<std::runtime_error>([&]() {
                translation_lag.solve();
            }, "跨帧 Schur 舍入噪声被当作有效平移信息");
        }
    }

    // 重力下的世界系 Z 平移具有同样的共同零空间，也必须显式拒绝无锚点系统。
    end = InertialState{};
    end.p.z() = 0.01;
    const auto gravity_rows = InertialInterval(stationary, start).linearize(
        start, end, Vec(0.0, 0.0, -9.81));
    LagPrior gravity_prior;
    gravity_prior.H = LagMatrix::Identity();
    gravity_prior.H(5, 5) = 0.0;
    RetractableLag gravity_lag(gravity_prior);
    gravity_lag.append(gravity_rows, PoseGram::Zero());
    require_throws<std::runtime_error>([&]() {
        gravity_lag.solve();
    }, "重力下的无锚点全局平移未被拒绝");

    for (double residual : {0.0, 1e-5}) {
        for (double scale : {1000.0, 2000.0}) {
            Eigen::Matrix<double, 8, 1> row;
            row << 0.3, -0.2, 0.1, 0.4, -0.5, 0.6, 0.7, residual;
            row.head<6>() *= scale;
            const PatchGram information = row * row.transpose();
            const PoseGram result = eliminate_exposure(information);
            require(result.allFinite() && result.norm() < 1e-6,
                    "大尺度单 patch 曝光消元产生非零伪影");
            require(Eigen::SelfAdjointEigenSolver<PoseGram>(result).eigenvalues().minCoeff() >= -1e-12,
                    "大尺度曝光消元结果未清理为半正定");
        }
        // 针孔 fx=500、深度 2 m、梯度 5 对应的典型雅可比尺度。
        Eigen::Matrix<double, 8, 1> pinhole;
        pinhole << 250.0, -125.0, 62.5, 125.0, -250.0, 375.0, 0.7, residual;
        require(eliminate_exposure(pinhole * pinhole.transpose()).norm() < 1e-6,
                "典型针孔尺度曝光消元被误拒绝或产生伪影");
    }

    {
        // 非对角/耦合零空间：先验 (3,3) 块在 (1,1,0) 方向精确无信息，
        // 定向 Schur 检查必须拒绝无锚点系统，有锚点时须恢复正确平移。
        const Vec gravity(0.0, 0.0, -9.81);
        std::vector<ImuReading> gravity_samples;
        for (int i = 0; i <= 20; ++i) {
            gravity_samples.push_back({i * 5000000LL, Vec::Zero(), -gravity});
        }
        InertialState origin;
        InertialState shifted;
        shifted.p.x() = 0.01;
        const auto rows = InertialInterval(gravity_samples, origin).linearize(
            origin, shifted, gravity);
        LagPrior coupled_prior;
        coupled_prior.H = LagMatrix::Identity();
        coupled_prior.H.block<2, 2>(3, 3) << 2.0, -2.0, -2.0, 2.0;
        LagVector null_direction = LagVector::Zero();
        null_direction(3) = null_direction(4) = 1.0;
        require((coupled_prior.H * null_direction).isZero(0.0) &&
                ((rows.J.leftCols<15>() + rows.J.rightCols<15>()) * null_direction).isZero(0.0),
                "耦合零空间方向未精确无信息");
        PoseGram coupled_anchor = PoseGram::Zero();
        coupled_anchor(3, 3) = 1.0;
        RetractableLag coupled_lag(coupled_prior);
        coupled_lag.append(rows, coupled_anchor);
        const auto before = coupled_lag.solve();
        coupled_lag.replace(1, PoseGram::Zero());
        require_throws<std::runtime_error>([&]() {
            coupled_lag.solve();
        }, "非对角零空间方向未被定向 Schur 检查拒绝");
        coupled_lag.replace(1, coupled_anchor);
        const auto after = coupled_lag.solve();
        require(std::abs(before[0](3) - 0.01) < 1e-8 &&
                (after[0] - before[0]).norm() < 1e-8,
                "耦合零空间锚点恢复后解不一致");
    }

    {
        // 曝光消元在微小正负舍入特征值下都必须清理为零，避免伪信息绕过无约束方向检查。
        for (double residual : {0.0, 1e-5, 1.0}) {
            Eigen::Matrix<double, 8, 1> row;
            row << 300.0, -200.0, 100.0, 400.0, -500.0, 600.0, 0.7, residual;
            PoseGram observation = eliminate_exposure(row * row.transpose());
            require(observation.allFinite() && observation.norm() < 1e-6,
                    "曝光消元残留微小伪信息");
            LagPrior missing_y;
            missing_y.H = LagMatrix::Identity();
            missing_y.H(4, 4) = 0.0;
            RetractableLag lag(missing_y);
            lag.replace(0, observation);
            require_throws<std::runtime_error>([&]() {
                lag.solve();
            }, "曝光消元舍入噪声被当作有效 Y 轴信息");
            observation(4, 4) += 1.0;
            lag.replace(0, observation);
            const auto solution = lag.solve();
            require(solution.size() == 1 && solution[0].allFinite(),
                    "补齐真实锚点后滑窗求解失败");
        }
    }
}

} // 匿名命名空间

int main() {
    try {
        check_cluster_and_gray();
        check_lifecycle_and_atomic_rejection();
        check_temporal_visibility();
        check_partition_surfaces();
        check_texture_masks_and_verification();
        check_inertial_and_retractable_lag();
        check_inertial_validation_and_jacobian();
        check_lag_rejections_and_sliding_equivalence();
        check_schur_rounding_and_exposure_scale();
        std::cout << "统一地图核心五组验收检查通过\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "统一地图核心验收失败：" << error.what() << '\n';
        return 1;
    }
}
