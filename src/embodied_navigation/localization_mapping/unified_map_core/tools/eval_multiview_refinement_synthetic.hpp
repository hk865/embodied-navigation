#pragma once

// 多视角表面优化合成基准：墙面重访、关键帧漂移与纯旋转零视差三类场景。
// 仅复用 MultiviewSurfaceRefiner 公开 API，输出有限数值 JSON 对象字符串。

#include "eval_multiview_refinement_common.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace embodied_navigation::unified_map::eval_synthetic {
namespace detail {
constexpr double kPi = 3.14159265358979323846;
constexpr int kImageWidth = 320;
constexpr int kImageHeight = 240;
constexpr double kFx = 300.0;
constexpr double kFy = 300.0;
constexpr double kCx = 160.0;
constexpr double kCy = 120.0;
constexpr double kDriftRotationRad = 0.026; // 约 1.49 度
// 合成墙面真实平面：法向近似朝向 +z，中心在相机前方 2 米。
const Eigen::Vector3d kTrueNormal = Eigen::Vector3d(0.06, -0.08, 1.0).normalized();
const Eigen::Vector3d kTrueCenter = Eigen::Vector3d(0.05, -0.02, 2.0);
// 带限墙面纹理：多频正弦叠加，保证梯度能量高于默认门限且便于双线性采样。
double wall_texture(double x, double y) {
    const double a = 2.0 * kPi;
    return 128.0 + 65.0 * std::sin(a * x / 0.30 + 0.4) +
           50.0 * std::cos(a * y / 0.367 - 0.7) +
           32.0 * std::sin(a * (x + y) / 0.267 + 1.2);
}
// 由世界到相机外参构造相机位姿（T_W_C，与 T_W_I 在相机与机体系重合时一致）。
Eigen::Isometry3d camera_pose(const Eigen::Vector3d &center, double rot_y = 0.0) {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear() = Eigen::AngleAxisd(rot_y, Eigen::Vector3d::UnitY()).toRotationMatrix();
    pose.translation() = center;
    return pose;
}
// 按针孔模型渲染由 T_W_C 观察到的墙面灰度图，墙外区域置 0。
GrayImageView render_image(const Eigen::Isometry3d &T_W_C) {
    GrayImageView image;
    image.width = kImageWidth;
    image.height = kImageHeight;
    image.intensities.resize(static_cast<size_t>(kImageWidth) * kImageHeight);
    const Eigen::Vector3d center = T_W_C.translation();
    const Eigen::Matrix3d rot = T_W_C.linear();
    for (int v = 0; v < kImageHeight; ++v) {
        for (int u = 0; u < kImageWidth; ++u) {
            const Eigen::Vector3d ray_C((u - kCx) / kFx, (v - kCy) / kFy, 1.0);
            const Eigen::Vector3d ray_W = rot * ray_C;
            double value = 0.0;
            const double denom = kTrueNormal.dot(ray_W);
            if (std::abs(denom) > 1e-9) {
                const double t = kTrueNormal.dot(kTrueCenter - center) / denom;
                if (t > 0.05) {
                    const Eigen::Vector3d hit = center + t * ray_W;
                    if (std::abs(hit.x()) < 1.15 && std::abs(hit.y()) < 1.0) {
                        value = std::clamp(wall_texture(hit.x(), hit.y()), 0.0, 255.0);
                    }
                }
            }
            image.intensities[static_cast<size_t>(v) * kImageWidth + u] = static_cast<float>(value);
        }
    }
    return image;
}
// 在给定像素中心周围双线性采样 patch_side x patch_side 参考块。
std::vector<float> sample_patch(const GrayImageView &image, const Eigen::Vector2d &uv, int side) {
    std::vector<float> patch(static_cast<size_t>(side) * side, 0.0F);
    const double half = 0.5 * static_cast<double>(side - 1);
    for (int py = 0; py < side; ++py) {
        for (int px = 0; px < side; ++px) {
            double intensity = 0.0, gu = 0.0, gv = 0.0;
            const bool ok = image.sample_bilinear(uv.x() + px - half, uv.y() + py - half, intensity, gu, gv);
            patch[static_cast<size_t>(py) * side + px] = ok ? static_cast<float>(intensity) : 0.0F;
        }
    }
    return patch;
}
// 构造固定噪声墙面点云：绕世界 y 轴倾斜 tilt_deg 度并叠加确定性法向抖动。
std::vector<Eigen::Vector3d> make_lidar_cloud(double tilt_deg, int grid_n) {
    const Eigen::Vector3d normal =
        Eigen::AngleAxisd(tilt_deg * kPi / 180.0, Eigen::Vector3d::UnitY()) * kTrueNormal;
    const Eigen::Vector3d u = normal.cross(Eigen::Vector3d::UnitY()).normalized();
    const Eigen::Vector3d v = normal.cross(u).normalized();
    std::vector<Eigen::Vector3d> points;
    for (int i = 0; i < grid_n; ++i) {
        for (int j = 0; j < grid_n; ++j) {
            const double s = -0.22 + 0.44 * i / (grid_n - 1);
            const double t = -0.22 + 0.44 * j / (grid_n - 1);
            const double k = static_cast<double>(i * grid_n + j);
            const double noise = 0.002 * std::sin(k * 1.7) + 0.0015 * std::cos(k * 0.9);
            points.push_back(kTrueCenter + s * u + t * v + noise * normal);
        }
    }
    return points;
}
// 构造单帧观测：激光点由真实位姿生成局部量测，图像与参考块按真实位姿渲染，
// 入账位姿使用 T_W_I_eval/T_C_W_eval 以模拟位姿漂移。
ObservationFrameRecord make_frame(uint64_t id, const Eigen::Isometry3d &T_true,
                                  const Eigen::Isometry3d &T_eval,
                                  const std::vector<Eigen::Vector3d> &cloud_W) {
    ObservationFrameRecord frame;
    frame.scan_seq = id;
    frame.keyframe_id = id;
    frame.stamp_ns = static_cast<int64_t>(id) * 100000000LL;
    frame.T_W_I = T_eval;
    frame.T_C_W = T_eval.inverse();
    frame.fx = kFx; frame.fy = kFy; frame.cx = kCx; frame.cy = kCy;
    frame.has_camera = true;
    frame.exposure_a = 1.0; frame.exposure_b = 0.0;
    frame.heldout_gray_image = render_image(T_true);
    for (const Eigen::Vector3d &point_W : cloud_W) {
        ObservationFrameRecord::LidarPointObs point;
        point.surface_id = 1;
        point.point_I = T_true.inverse() * point_W;
        point.point_W = point_W;
        point.is_static = true;
        frame.lidar_points.push_back(point);
    }
    const Eigen::Vector3d point_C = T_true.inverse() * kTrueCenter;
    const Eigen::Vector2d uv(kFx * point_C.x() / point_C.z() + kCx,
                             kFy * point_C.y() / point_C.z() + kCy);
    VisualPatchObservation patch;
    patch.surface_id = 1;
    patch.visual_point_id = 1;
    patch.keyframe_id = id;
    patch.stamp_ns = frame.stamp_ns;
    patch.point_W = kTrueCenter;
    patch.normal_W = kTrueNormal;
    patch.uv_px = uv;
    patch.fx = kFx; patch.fy = kFy; patch.cx = kCx; patch.cy = kCy;
    patch.exposure_a = 1.0; patch.exposure_b = 0.0;
    patch.intensity_sigma = 4.0;
    patch.patch_side = 8;
    patch.ref_patch = sample_patch(frame.heldout_gray_image, uv, 8);
    frame.visual_patches.push_back(patch);
    return frame;
}
double normal_error_deg(const Eigen::Vector3d &normal) {
    const double dot = std::clamp(std::abs(normal.normalized().dot(kTrueNormal)), 0.0, 1.0);
    return std::acos(dot) * 180.0 / kPi;
}
double plane_mae_mm(const SurfaceGeometry &geometry) {
    const Eigen::Vector3d u = kTrueNormal.cross(Eigen::Vector3d::UnitY()).normalized();
    const Eigen::Vector3d v = kTrueNormal.cross(u).normalized();
    double sum = 0.0;
    int count = 0;
    for (int i = 0; i < 11; ++i) {
        for (int j = 0; j < 11; ++j) {
            const Eigen::Vector3d point = kTrueCenter + (-0.25 + 0.05 * i) * u + (-0.25 + 0.05 * j) * v;
            sum += std::abs(geometry.normal_W.normalized().dot(point - geometry.center_W));
            ++count;
        }
    }
    return 1000.0 * sum / static_cast<double>(count);
}
// 以真实墙点网格评估指定模式对同一批观测的后验与留出重投影误差。
struct DriftMetrics {
    bool accepted = false;
    std::string status;
    double normal_deg = 0.0;
    double mae_mm = 0.0;
    double reproj_rmse = 0.0;
    double zncc = 0.0;
    size_t pose_corrections = 0;
    size_t visual_views = 0;
};
DriftMetrics run_drift(MultiviewRefinementMode mode, const std::vector<ObservationFrameRecord> &frames,
                       const std::vector<Eigen::Isometry3d> &eval_poses,
                       const GrayImageView &target, const Eigen::Isometry3d &T_target_C_W) {
    MultiviewRefinerConfig config;
    config.visual_weight = 5.0;
    MultiviewSurfaceRefiner refiner(mode, config);
    for (size_t i = 0; i < frames.size(); ++i) {
        (void)refiner.ingest_frame(frames[i], eval_poses[i], eval_poses[i].inverse());
    }
    (void)refiner.refine_surface(1);
    const auto post = refiner.posterior(1);
    const auto pred = refiner.evaluate_heldout_visual(1, 1, target, T_target_C_W, kFx, kFy, kCx, kCy, 1.0, 0.0);
    // 失配预测的默认误差为零，不能用来判定漂移修正有效。
    if (!pred.matched) throw std::runtime_error("合成漂移场景留出视觉探针失配");
    DriftMetrics out;
    out.accepted = post->accepted;
    out.status = post->status;
    out.normal_deg = normal_error_deg(post->geometry.normal_W);
    out.mae_mm = plane_mae_mm(post->geometry);
    out.reproj_rmse = eval_tool::finite_metric(pred.photometric_rmse);
    out.zncc = pred.zncc;
    out.pose_corrections = post->local_pose_corrections.size();
    out.visual_views = post->visual_views_used;
    return out;
}
} // 命名空间 detail
// 运行合成基准并返回 JSON 对象字符串（所有数值有限）。
inline std::string benchmark_json() {
    using namespace detail;
    using eval_tool::finite_metric;
    const Eigen::Vector3d origin(0.0, 0.0, 0.0);
    // 场景一：固定噪声激光点云（A 组法向误差恒定约 2.9 度），按递增基线加入 1/2/3/5/10 次视觉重访。
    const auto tilted_cloud = make_lidar_cloud(2.94, 5);
    std::vector<Eigen::Isometry3d> revisit_poses;
    revisit_poses.push_back(camera_pose(origin));
    for (int i = 1; i <= 10; ++i) {
        revisit_poses.push_back(camera_pose(Eigen::Vector3d(0.08 * i, 0.015 * i, 0.0)));
    }
    const std::vector<size_t> restart_counts = {1, 2, 3, 5, 10};
    double revisit_errors[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    size_t revisit_views[5] = {0, 0, 0, 0, 0};
    for (size_t k = 0; k < restart_counts.size(); ++k) {
        const size_t count = restart_counts[k];
        MultiviewRefinerConfig config;
        config.visual_weight = 20.0;
        MultiviewSurfaceRefiner refiner(MultiviewRefinementMode::JointLidarVisualFixedPose, config);
        for (size_t i = 0; i < count; ++i) {
            const auto frame = make_frame(i + 1, revisit_poses[i], revisit_poses[i], tilted_cloud);
            (void)refiner.ingest_frame(frame, revisit_poses[i], revisit_poses[i].inverse());
        }
        (void)refiner.refine_surface(1);
        const auto post = refiner.posterior(1);
        revisit_errors[k] = normal_error_deg(post->geometry.normal_W);
        revisit_views[k] = post->visual_views_used;
    }
    bool revisit_monotonic = true;
    for (size_t k = 1; k < restart_counts.size(); ++k) {
        if (!(revisit_errors[k - 1] > revisit_errors[k])) revisit_monotonic = false;
    }
    // 场景二：锚点无漂移，其余 4 个关联关键帧施加 2cm 平移与 1.5 度旋转漂移；
    // LiDAR 量测按真实位姿生成、图像按真实位姿渲染，C 固定位姿，D 联合修正局部位姿。
    const auto clean_cloud = make_lidar_cloud(0.0, 5);
    Eigen::Isometry3d drift = Eigen::Isometry3d::Identity();
    drift.linear() = Eigen::AngleAxisd(kDriftRotationRad, Eigen::Vector3d::UnitY()).toRotationMatrix();
    drift.translation() = Eigen::Vector3d(0.004, 0.006, 0.020);
    std::vector<ObservationFrameRecord> drift_frames;
    std::vector<Eigen::Isometry3d> drift_eval_poses;
    for (int i = 0; i < 5; ++i) {
        const Eigen::Isometry3d true_pose = camera_pose(Eigen::Vector3d(0.12 * i, 0.02 * i, 0.0));
        const Eigen::Isometry3d eval_pose = (i == 0) ? true_pose : (drift * true_pose);
        drift_frames.push_back(make_frame(static_cast<uint64_t>(i + 1), true_pose, eval_pose, clean_cloud));
        drift_eval_poses.push_back(eval_pose);
    }
    const Eigen::Isometry3d target_pose = camera_pose(Eigen::Vector3d(0.72, 0.12, 0.0));
    const GrayImageView target_image = render_image(target_pose);
    const DriftMetrics c_drift = run_drift(MultiviewRefinementMode::JointLidarVisualFixedPose,
                                           drift_frames, drift_eval_poses, target_image, target_pose.inverse());
    const DriftMetrics d_drift = run_drift(MultiviewRefinementMode::JointLidarVisualLocalPose,
                                           drift_frames, drift_eval_poses, target_image, target_pose.inverse());
    const bool geometry_improved = d_drift.mae_mm < c_drift.mae_mm;
    const bool reprojection_improved = d_drift.reproj_rmse < c_drift.reproj_rmse;
    // 场景三：相机中心完全重合仅绕 y 轴旋转，带纹理重访视差为零，C/D 不得产生几何修正。
    const double rotations[5] = {0.0, 0.035, -0.035, 0.052, 0.018};
    std::vector<ObservationFrameRecord> rotation_frames;
    std::vector<Eigen::Isometry3d> rotation_poses;
    for (int i = 0; i < 5; ++i) {
        const Eigen::Isometry3d pose = camera_pose(origin, rotations[i]);
        rotation_frames.push_back(make_frame(static_cast<uint64_t>(i + 1), pose, pose, tilted_cloud));
        rotation_poses.push_back(pose);
    }
    SurfaceGeometry rotation_geoms[3];
    size_t rotation_views[3] = {0, 0, 0};
    bool rotation_accepted[3] = {false, false, false};
    std::string rotation_status[3];
    const MultiviewRefinementMode rotation_modes[3] = {
        MultiviewRefinementMode::LidarGeometryOnly,
        MultiviewRefinementMode::JointLidarVisualFixedPose,
        MultiviewRefinementMode::JointLidarVisualLocalPose};
    for (int m = 0; m < 3; ++m) {
        MultiviewRefinerConfig config;
        config.visual_weight = 5.0;
        MultiviewSurfaceRefiner refiner(rotation_modes[m], config);
        for (size_t i = 0; i < rotation_frames.size(); ++i) {
            (void)refiner.ingest_frame(rotation_frames[i], rotation_poses[i], rotation_poses[i].inverse());
        }
        (void)refiner.refine_surface(1);
        const auto post = refiner.posterior(1);
        rotation_geoms[m] = post->geometry;
        rotation_views[m] = post->visual_views_used;
        rotation_accepted[m] = post->accepted;
        rotation_status[m] = post->status;
    }
    auto normal_diff_deg = [](const Eigen::Vector3d &a, const Eigen::Vector3d &b) {
        return std::acos(std::clamp(std::abs(a.normalized().dot(b.normalized())), 0.0, 1.0)) * 180.0 / kPi;
    };
    const double c_rot_diff = normal_diff_deg(rotation_geoms[1].normal_W, rotation_geoms[0].normal_W);
    const double d_rot_diff = normal_diff_deg(rotation_geoms[2].normal_W, rotation_geoms[0].normal_W);
    const double c_rot_shift = (rotation_geoms[1].center_W - rotation_geoms[0].center_W).norm();
    const double d_rot_shift = (rotation_geoms[2].center_W - rotation_geoms[0].center_W).norm();
    const bool rotation_unchanged =
        c_rot_diff <= 1e-9 && d_rot_diff <= 1e-9 && c_rot_shift <= 1e-9 && d_rot_shift <= 1e-9 &&
        rotation_views[1] == 0 && rotation_views[2] == 0 &&
        !rotation_accepted[1] && !rotation_accepted[2] &&
        rotation_status[1] == "insufficient_visual_views" &&
        rotation_status[2] == "insufficient_visual_views";
    const bool passed = revisit_monotonic && geometry_improved && reprojection_improved && rotation_unchanged;
    std::ostringstream out;
    out << std::setprecision(9);
    out << "{";
    out << "\"wall_normal_deg\":{\"views_1\":" << finite_metric(revisit_errors[0])
        << ",\"views_2\":" << finite_metric(revisit_errors[1])
        << ",\"views_3\":" << finite_metric(revisit_errors[2])
        << ",\"views_5\":" << finite_metric(revisit_errors[3])
        << ",\"views_10\":" << finite_metric(revisit_errors[4]) << "}";
    out << ",\"wall_views_used\":{\"views_1\":" << revisit_views[0]
        << ",\"views_2\":" << revisit_views[1]
        << ",\"views_3\":" << revisit_views[2]
        << ",\"views_5\":" << revisit_views[3]
        << ",\"views_10\":" << revisit_views[4] << "}";
    out << ",\"wall_normal_monotonic_decrease\":" << (revisit_monotonic ? "true" : "false");
    out << ",\"drift_c_vs_d\":{";
    out << "\"c_normal_deg\":" << finite_metric(c_drift.normal_deg)
        << ",\"d_normal_deg\":" << finite_metric(d_drift.normal_deg)
        << ",\"c_plane_mae_mm\":" << finite_metric(c_drift.mae_mm)
        << ",\"d_plane_mae_mm\":" << finite_metric(d_drift.mae_mm)
        << ",\"c_reprojection_rmse\":" << finite_metric(c_drift.reproj_rmse)
        << ",\"d_reprojection_rmse\":" << finite_metric(d_drift.reproj_rmse)
        << ",\"c_zncc\":" << finite_metric(c_drift.zncc)
        << ",\"d_zncc\":" << finite_metric(d_drift.zncc)
        << ",\"c_pose_corrections\":" << c_drift.pose_corrections
        << ",\"d_pose_corrections\":" << d_drift.pose_corrections
        << ",\"c_visual_views\":" << c_drift.visual_views
        << ",\"d_visual_views\":" << d_drift.visual_views
        << ",\"c_accepted\":" << (c_drift.accepted ? "true" : "false")
        << ",\"d_accepted\":" << (d_drift.accepted ? "true" : "false")
        << ",\"geometry_improved\":" << (geometry_improved ? "true" : "false")
        << ",\"reprojection_improved\":" << (reprojection_improved ? "true" : "false") << "}";
    out << ",\"pure_rotation\":{";
    out << "\"a_normal_deg\":" << finite_metric(normal_error_deg(rotation_geoms[0].normal_W))
        << ",\"c_normal_deg\":" << finite_metric(normal_error_deg(rotation_geoms[1].normal_W))
        << ",\"d_normal_deg\":" << finite_metric(normal_error_deg(rotation_geoms[2].normal_W))
        << ",\"c_normal_diff_from_a_deg\":" << finite_metric(c_rot_diff)
        << ",\"d_normal_diff_from_a_deg\":" << finite_metric(d_rot_diff)
        << ",\"c_center_shift_m\":" << finite_metric(c_rot_shift)
        << ",\"d_center_shift_m\":" << finite_metric(d_rot_shift)
        << ",\"c_visual_views_used\":" << rotation_views[1]
        << ",\"d_visual_views_used\":" << rotation_views[2]
        << ",\"c_accepted\":" << (rotation_accepted[1] ? "true" : "false")
        << ",\"d_accepted\":" << (rotation_accepted[2] ? "true" : "false")
        << ",\"c_status\":\"" << rotation_status[1] << "\""
        << ",\"d_status\":\"" << rotation_status[2] << "\""
        << ",\"geometry_unchanged\":" << (rotation_unchanged ? "true" : "false") << "}";
    out << ",\"passed\":" << (passed ? "true" : "false") << "}";
    return out.str();
}
} // 命名空间 embodied_navigation::unified_map::eval_synthetic
