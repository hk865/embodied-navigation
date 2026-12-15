#pragma once

#include "embodied_navigation/unified_map_core/multimodal_surface_motion.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace embodied_navigation::unified_map::motion_eval {

// 受控四场景枚举。
enum class BenchScene : uint8_t {
    SlowSubvoxelForeground = 0,
    TemporaryOcclusion = 1,
    DisappearedStaticObject = 2,
    RelocatedStoppedObject = 3,
};

inline const char *bench_scene_name(BenchScene scene) noexcept {
    switch (scene) {
    case BenchScene::SlowSubvoxelForeground:
        return "slow_subvoxel_foreground";
    case BenchScene::TemporaryOcclusion:
        return "temporary_occlusion";
    case BenchScene::DisappearedStaticObject:
        return "disappeared_static_object";
    case BenchScene::RelocatedStoppedObject:
        return "relocated_stopped_object";
    }
    return "unknown";
}

inline int bench_scene_frame_count(BenchScene scene) noexcept {
    switch (scene) {
    case BenchScene::SlowSubvoxelForeground:
        return 70;
    case BenchScene::TemporaryOcclusion:
        return 50;
    case BenchScene::DisappearedStaticObject:
        return 50;
    case BenchScene::RelocatedStoppedObject:
        return 60;
    }
    return 0;
}

// 受控场景中的轴对齐前向平面物体，统一朝向相机（z 越小越靠近相机）。
struct BenchObject {
    int object_id = 0;
    int texture_id = 0;
    double z = 3.05;
    double cx = 0.0;
    double cy = 0.0;
    double half_x = 0.0;
    double half_y = 0.0;
    bool dynamic_gt = false;
};

inline constexpr int kBenchImageWidth = 320;
inline constexpr int kBenchImageHeight = 240;
inline constexpr double kBenchFx = 500.0;
inline constexpr double kBenchFy = 500.0;
inline constexpr double kBenchCx = 160.0;
inline constexpr double kBenchCy = 120.0;
inline constexpr int64_t kBenchBaseStampNs = 1700000000000000000LL;
inline constexpr int64_t kBenchFrameDtNs = 100000000LL;

// 给定场景与帧号生成当前在场物体列表；墙始终存在，其余物体按脚本出现/移走。
inline std::vector<BenchObject> bench_objects_at(BenchScene scene, int frame) {
    std::vector<BenchObject> objects;
    BenchObject wall;
    wall.object_id = 0;
    wall.texture_id = 0;
    wall.z = 3.05;
    wall.cx = 0.6;
    wall.cy = 0.0;
    wall.half_x = 1.6;
    wall.half_y = 1.3;
    wall.dynamic_gt = false;
    objects.push_back(wall);
    const double t_s = 0.1 * static_cast<double>(frame);
    switch (scene) {
    case BenchScene::SlowSubvoxelForeground:
        if (t_s >= 1.0 - 1e-9) {
            BenchObject panel;
            panel.object_id = 1;
            panel.texture_id = 1;
            panel.z = 2.25;
            panel.cx = 0.25 + 0.08 * (t_s - 1.0);
            panel.cy = 0.25 + 0.06 * (t_s - 1.0);
            panel.half_x = 0.14;
            panel.half_y = 0.14;
            panel.dynamic_gt = true;
            objects.push_back(panel);
        }
        break;
    case BenchScene::TemporaryOcclusion:
        if (frame >= 10 && frame <= 29) {
            BenchObject pedestrian;
            pedestrian.object_id = 2;
            pedestrian.texture_id = 2;
            pedestrian.z = 2.25;
            pedestrian.cx = -0.5 + 1.0 * (t_s - 1.0);
            pedestrian.cy = 0.0;
            pedestrian.half_x = 0.30;
            pedestrian.half_y = 0.5;
            pedestrian.dynamic_gt = true;
            objects.push_back(pedestrian);
        }
        break;
    case BenchScene::DisappearedStaticObject:
        if (frame <= 14) {
            BenchObject chair;
            chair.object_id = 3;
            chair.texture_id = 3;
            chair.z = 2.25;
            chair.cx = 0.2;
            chair.cy = 0.2;
            chair.half_x = 0.15;
            chair.half_y = 0.18;
            chair.dynamic_gt = false;
            objects.push_back(chair);
        }
        break;
    case BenchScene::RelocatedStoppedObject:
        if (frame <= 14) {
            BenchObject old_box;
            old_box.object_id = 4;
            old_box.texture_id = 4;
            old_box.z = 2.25;
            old_box.cx = -0.35;
            old_box.cy = -0.25;
            old_box.half_x = 0.12;
            old_box.half_y = 0.12;
            old_box.dynamic_gt = false;
            objects.push_back(old_box);
        } else {
            BenchObject new_box;
            new_box.object_id = 5;
            new_box.texture_id = 5;
            new_box.z = 2.25;
            new_box.cx = 0.35;
            new_box.cy = 0.25;
            new_box.half_x = 0.12;
            new_box.half_y = 0.12;
            new_box.dynamic_gt = false;
            objects.push_back(new_box);
        }
        break;
    }
    return objects;
}

inline Eigen::Vector3d bench_sensor_position(BenchScene scene, int frame) {
    if (scene == BenchScene::SlowSubvoxelForeground) {
        // 初始体素完全腾空后再侧移，前 59 帧沿用固定视点。
        return Eigen::Vector3d(0.032 * std::clamp(frame - 59, 0, 5), 0.0, 0.0);
    }
    // 移除或搬走物体后以第二个真实视点复核穿空，15 到 20 帧的基线约 0.159 m。
    const double y = scene == BenchScene::TemporaryOcclusion
                         ? 0.0
                         : -0.028 * std::clamp(frame - 15, 0, 5);
    return Eigen::Vector3d(0.015 * static_cast<double>(frame), y, 0.0);
}

// 程序化灰度纹理，保证强梯度与可区分外观；峰值约在 0..255 内。
inline double bench_texture(int texture_id, double x, double y) {
    double value = 128.0;
    switch (texture_id) {
    case 0: // 墙
        value = 120.0 + 35.0 * std::sin(37.0 * x + 11.0 * y) + 25.0 * std::cos(23.0 * y - 5.0 * x) +
                12.0 * std::sin(71.0 * x * y);
        break;
    case 1: // 慢速前景板
        value = 128.0 + 52.0 * std::sin(80.0 * x + 37.0 * y) + 42.0 * std::cos(53.0 * x - 61.0 * y);
        break;
    case 2: // 横穿行人
        value = 110.0 + 48.0 * std::sin(60.0 * x + 40.0 * y) + 34.0 * std::cos(90.0 * y);
        break;
    case 3: // 椅子
        value = 130.0 + 50.0 * std::cos(70.0 * x) + 35.0 * std::sin(55.0 * y);
        break;
    default: // 箱子
        value = 125.0 + 46.0 * std::sin(65.0 * x + 50.0 * y) +
                36.0 * std::cos(45.0 * x - 70.0 * y);
        break;
    }
    return std::max(5.0, std::min(250.0, value));
}

inline bool bench_point_in_fov(const Eigen::Vector3d &point_W, const Eigen::Vector3d &sensor_pos,
                               double margin_px = 2.0) {
    const Eigen::Vector3d p_C = point_W - sensor_pos;
    if (!(p_C.z() > 0.1)) {
        return false;
    }
    const double u = kBenchFx * p_C.x() / p_C.z() + kBenchCx;
    const double v = kBenchFy * p_C.y() / p_C.z() + kBenchCy;
    return u >= margin_px && u <= kBenchImageWidth - 1.0 - margin_px && v >= margin_px &&
           v <= kBenchImageHeight - 1.0 - margin_px;
}

// 点是否被更靠近相机的物体矩形遮挡：按传感器到该点的实际射线在近体平面上的交点判定。
inline bool bench_point_occluded(const std::vector<BenchObject> &objects,
                                 const Eigen::Vector3d &point_W, int self_object_id,
                                 const Eigen::Vector3d &sensor_pos) {
    const double dz = point_W.z() - sensor_pos.z();
    if (!(dz > 1e-6)) {
        return false;
    }
    for (const auto &object : objects) {
        if (object.object_id == self_object_id || !(object.z < point_W.z() - 1e-6)) {
            continue;
        }
        const double t = (object.z - sensor_pos.z()) / dz;
        if (!(t > 0.0 && t < 1.0)) {
            continue;
        }
        const double x = sensor_pos.x() + t * (point_W.x() - sensor_pos.x());
        const double y = sensor_pos.y() + t * (point_W.y() - sensor_pos.y());
        if (x >= object.cx - object.half_x && x <= object.cx + object.half_x &&
            y >= object.cy - object.half_y && y <= object.cy + object.half_y) {
            return true;
        }
    }
    return false;
}

// 单物体表面固定采样点（既用于激光点也用于体素覆盖统计）。
inline std::vector<Eigen::Vector3d> bench_object_grid(const BenchObject &object, int nx, int ny) {
    std::vector<Eigen::Vector3d> points;
    points.reserve(static_cast<size_t>(nx) * ny);
    for (int iy = 0; iy < ny; ++iy) {
        const double fy = ny > 1 ? -1.0 + 2.0 * static_cast<double>(iy) / (ny - 1) : 0.0;
        for (int ix = 0; ix < nx; ++ix) {
            const double fx = nx > 1 ? -1.0 + 2.0 * static_cast<double>(ix) / (nx - 1) : 0.0;
            points.emplace_back(object.cx + fx * object.half_x, object.cy + fy * object.half_y,
                                object.z);
        }
    }
    return points;
}

inline std::vector<Eigen::Vector3d> bench_lidar_points_for(const BenchObject &object) {
    if (object.object_id == 0) {
        return bench_object_grid(object, 22, 18);
    }
    if (object.object_id == 2) {
        return bench_object_grid(object, 3, 9);
    }
    if (object.object_id == 3) {
        return bench_object_grid(object, 5, 6);
    }
    if (object.object_id == 1) {
        return bench_object_grid(object, 7, 7);
    }
    return bench_object_grid(object, 5, 5);
}

// 透视投影到 320x240 灰度图，生成曝光增益下的场景灰度图。
inline GrayImageView bench_render_gray(const std::vector<BenchObject> &objects,
                                       const Eigen::Vector3d &sensor_pos, double exposure_a) {
    GrayImageView image;
    image.width = kBenchImageWidth;
    image.height = kBenchImageHeight;
    image.intensities.resize(static_cast<size_t>(image.width) * image.height);
    for (int v = 0; v < image.height; ++v) {
        const double dir_y = (static_cast<double>(v) - kBenchCy) / kBenchFy;
        for (int u = 0; u < image.width; ++u) {
            const double dir_x = (static_cast<double>(u) - kBenchCx) / kBenchFx;
            double best_z = 1e9;
            const BenchObject *hit = nullptr;
            double hit_x = 0.0;
            double hit_y = 0.0;
            for (const auto &object : objects) {
                const double t = object.z - sensor_pos.z();
                if (!(t > 0.1)) {
                    continue;
                }
                const double x = sensor_pos.x() + t * dir_x;
                const double y = sensor_pos.y() + t * dir_y;
                if (x >= object.cx - object.half_x && x <= object.cx + object.half_x &&
                    y >= object.cy - object.half_y && y <= object.cy + object.half_y &&
                    object.z < best_z) {
                    best_z = object.z;
                    hit = &object;
                    hit_x = x;
                    hit_y = y;
                }
            }
            double intensity = 0.0;
            if (hit != nullptr) {
                // 纹理固连在物体表面。墙沿用世界坐标以兼容独立的纯旋转场景。
                if (hit->object_id != 0) {
                    hit_x -= hit->cx;
                    hit_y -= hit->cy;
                }
                intensity = exposure_a * bench_texture(hit->texture_id, hit_x, hit_y);
            }
            image.intensities[static_cast<size_t>(v) * image.width + u] =
                static_cast<float>(std::max(0.0, std::min(255.0, intensity)));
        }
    }
    return image;
}

// 受控场景单帧真值附件：逐点物体标签、可见体素的物体编号与墙面可见/总点数。
struct BenchFrameGT {
    std::vector<int> point_object_ids;
    std::vector<uint8_t> point_dynamic;
    std::unordered_map<uint64_t, int> voxel_object;
    std::unordered_map<uint64_t, int> wall_voxel_visible;
    std::unordered_map<uint64_t, int> wall_voxel_total;
};

// 为受控场景构造严格同步的 ObservationFrameRecord：灰度图、激光点、射线与视觉块。
inline ObservationFrameRecord make_benchmark_frame(BenchScene scene, int frame, BenchFrameGT &gt,
                                                    bool fixed_camera = false) {
    gt = BenchFrameGT{};
    const std::vector<BenchObject> objects = bench_objects_at(scene, frame);
    const Eigen::Vector3d sensor_pos =
        fixed_camera ? Eigen::Vector3d::Zero() : bench_sensor_position(scene, frame);
    const double exposure_a = 1.0 + 0.02 * std::sin(0.35 * static_cast<double>(frame));
    const GrayImageView image = bench_render_gray(objects, sensor_pos, exposure_a);
    const Eigen::Isometry3d T_W_I = Eigen::Isometry3d(Eigen::Translation3d(sensor_pos));

    ObservationFrameRecord record;
    record.scan_seq = static_cast<uint64_t>(frame) + 1;
    record.keyframe_id = static_cast<uint64_t>(frame) + 1;
    record.stamp_ns = kBenchBaseStampNs + static_cast<int64_t>(frame) * kBenchFrameDtNs;
    record.T_W_I = T_W_I;
    record.T_C_W = T_W_I.inverse();
    record.fx = kBenchFx;
    record.fy = kBenchFy;
    record.cx = kBenchCx;
    record.cy = kBenchCy;
    record.has_camera = true;
    record.map_lidar_admitted = true;
    record.calibration_revision = 1;
    record.exposure_a = exposure_a;
    record.exposure_b = 0.0;
    record.heldout_gray_image = image;

    // 激光点：相机视场内且未被更近物体遮挡的物体表面点。
    for (const auto &object : objects) {
        const auto grid = bench_lidar_points_for(object);
        for (const auto &point_W : grid) {
            if (!bench_point_in_fov(point_W, sensor_pos)) {
                continue;
            }
            const bool occluded =
                bench_point_occluded(objects, point_W, object.object_id, sensor_pos);
            if (object.object_id == 0) {
                const uint64_t sid = encode_surface_id_from_point(point_W, 0.5, 0);
                ++gt.wall_voxel_total[sid];
                if (!occluded) {
                    ++gt.wall_voxel_visible[sid];
                }
            }
            if (occluded) {
                continue;
            }
            ObservationFrameRecord::LidarPointObs obs;
            obs.point_W = point_W;
            obs.point_I = T_W_I.inverse() * point_W;
            // 体素键按实际送入跟踪器的局部点重投影，防止边界处浮点舍入造成计分错位。
            obs.surface_id = encode_surface_id_from_point(T_W_I * obs.point_I, 0.5, 0);
            gt.voxel_object.emplace(obs.surface_id, object.object_id);
            obs.is_static = !object.dynamic_gt;
            record.lidar_points.push_back(obs);
            gt.point_object_ids.push_back(object.object_id);
            gt.point_dynamic.push_back(object.dynamic_gt ? 1 : 0);
        }
    }
    // 射线：固定像面网格穿过最近物体，命中点作为实测端点。
    constexpr int kRayCols = 24;
    constexpr int kRayRows = 18;
    for (int iy = 0; iy < kRayRows; ++iy) {
        const double v = (static_cast<double>(iy) + 0.5) * kBenchImageHeight / kRayRows;
        const double dir_y = (v - kBenchCy) / kBenchFy;
        for (int ix = 0; ix < kRayCols; ++ix) {
            const double u = (static_cast<double>(ix) + 0.5) * kBenchImageWidth / kRayCols;
            const double dir_x = (u - kBenchCx) / kBenchFx;
            double best_z = 1e9;
            Eigen::Vector3d hit_W = Eigen::Vector3d::Zero();
            bool hit_any = false;
            for (const auto &object : objects) {
                const double t = object.z - sensor_pos.z();
                if (!(t > 0.1)) {
                    continue;
                }
                const double x = sensor_pos.x() + t * dir_x;
                const double y = sensor_pos.y() + t * dir_y;
                if (x >= object.cx - object.half_x && x <= object.cx + object.half_x &&
                    y >= object.cy - object.half_y && y <= object.cy + object.half_y &&
                    object.z < best_z) {
                    best_z = object.z;
                    hit_W = Eigen::Vector3d(x, y, object.z);
                    hit_any = true;
                }
            }
            if (!hit_any) {
                continue;
            }
            RawRayEvidence ray;
            ray.keyframe_id = record.keyframe_id;
            ray.surface_id = encode_surface_id_from_point(hit_W, 0.5, 0);
            ray.stamp_ns = record.stamp_ns;
            ray.origin_I = T_W_I.inverse() * sensor_pos;
            ray.hit_point_I = T_W_I.inverse() * hit_W;
            ray.is_hit = true;
            ray.pose_valid = true;
            ray.extrinsic_valid = true;
            ray.in_fov = true;
            ray.calibration_revision = 1;
            record.rays.push_back(ray);
        }
    }
    // 视觉块：每个物体选取固定采样点，渲染 8x8 参考块并记录当前位姿与曝光。
    for (const auto &object : objects) {
        std::vector<Eigen::Vector3d> samples;
        if (object.object_id == 0) {
            samples = {Eigen::Vector3d(0.0, -0.15, object.z), Eigen::Vector3d(0.4, 0.15, object.z),
                       Eigen::Vector3d(0.8, -0.1, object.z), Eigen::Vector3d(1.2, 0.15, object.z)};
        } else if (object.object_id == 2) {
            samples = {Eigen::Vector3d(object.cx, object.cy - 0.25, object.z),
                       Eigen::Vector3d(object.cx, object.cy + 0.25, object.z)};
        } else {
            samples = {Eigen::Vector3d(object.cx - 0.4 * object.half_x,
                                       object.cy - 0.3 * object.half_y, object.z),
                       Eigen::Vector3d(object.cx + 0.4 * object.half_x,
                                       object.cy + 0.3 * object.half_y, object.z)};
        }
        for (size_t sample_index = 0; sample_index < samples.size(); ++sample_index) {
            const Eigen::Vector3d point_W = samples[sample_index];
            if (!bench_point_in_fov(point_W, sensor_pos, 5.0) ||
                bench_point_occluded(objects, point_W, object.object_id, sensor_pos)) {
                continue;
            }
            const Eigen::Vector3d point_C = T_W_I.inverse() * point_W;
            const double u = kBenchFx * point_C.x() / point_C.z() + kBenchCx;
            const double v = kBenchFy * point_C.y() / point_C.z() + kBenchCy;
            double center_intensity = 0.0;
            double center_gu = 0.0;
            double center_gv = 0.0;
            if (!image.sample_bilinear(u, v, center_intensity, center_gu, center_gv)) {
                continue;
            }
            VisualPatchObservation patch;
            patch.surface_id = encode_surface_id_from_point(point_W, 0.5, 0);
            patch.visual_point_id = static_cast<uint64_t>(object.object_id) * 100 + sample_index + 1;
            patch.keyframe_id = record.keyframe_id;
            patch.stamp_ns = record.stamp_ns;
            patch.point_W = point_W;
            patch.normal_W = Eigen::Vector3d(0.0, 0.0, -1.0);
            patch.uv_px = Eigen::Vector2d(u, v);
            patch.grad_uv = Eigen::Vector2d(center_gu, center_gv);
            patch.fx = kBenchFx;
            patch.fy = kBenchFy;
            patch.cx = kBenchCx;
            patch.cy = kBenchCy;
            patch.T_C_W = record.T_C_W;
            patch.exposure_a = exposure_a;
            patch.exposure_b = 0.0;
            patch.intensity_sigma = 4.0;
            patch.zncc_score = 0.0;
            patch.patch_side = 8;
            bool valid_patch = true;
            for (int py = 0; py < 8 && valid_patch; ++py) {
                for (int px = 0; px < 8; ++px) {
                    const double du = static_cast<double>(px) - 3.5;
                    const double dv = static_cast<double>(py) - 3.5;
                    double intensity = 0.0;
                    double gu = 0.0;
                    double gv = 0.0;
                    if (!image.sample_bilinear(u + du, v + dv, intensity, gu, gv)) {
                        valid_patch = false;
                        break;
                    }
                    patch.ref_patch.push_back(static_cast<float>(intensity));
                }
            }
            if (!valid_patch) {
                continue;
            }
            record.visual_patches.push_back(std::move(patch));
        }
    }
    return record;
}

} // 命名空间 embodied_navigation::unified_map::motion_eval
