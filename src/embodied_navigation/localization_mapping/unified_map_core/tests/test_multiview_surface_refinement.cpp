#include "embodied_navigation/unified_map_core/multiview_surface_refiner.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace embodied_navigation::unified_map;

namespace {

using Vec = Eigen::Vector3d;
using Vec2 = Eigen::Vector2d;

constexpr uint64_t kSurfaceId = 7;
constexpr uint64_t kVisualPointId = 101;
constexpr int kImageWidth = 160;
constexpr int kImageHeight = 120;
constexpr double kFx = 120.0;
constexpr double kFy = 120.0;
constexpr double kCx = 80.0;
constexpr double kCy = 60.0;
constexpr double kPi = 3.14159265358979323846;
const Vec kTruthNormal(0.0, 0.0, 1.0);
const Vec kAnchor(0.0, 0.0, 0.0);

// 断言失败抛出带文件行号的异常，由 main 逐项捕获并汇总失败数量后返回非零。
struct TestFailure : std::runtime_error { using std::runtime_error::runtime_error; };
[[noreturn]] void raise_failure(const char *file, int line, const std::string &message) {
    throw TestFailure(std::string(file) + ":" + std::to_string(line) + " " + message);
}
#define CHECK(condition, message) do { if (!(condition)) raise_failure(__FILE__, __LINE__, message); } while (0)
#define CHECK_NEAR(actual, expected, tolerance, message) do { \
    const double a_ = (actual), e_ = (expected), t_ = (tolerance); \
    if (!(std::abs(a_ - e_) <= t_)) { std::ostringstream s_; s_ << message << "（实际 " << a_ << "，期望 " << e_ << "，容差 " << t_ << "）"; raise_failure(__FILE__, __LINE__, s_.str()); } \
} while (0)
#define CHECK_CMP(lhs, op, rhs, message) do { \
    const double l_ = (lhs), r_ = (rhs); \
    if (!(l_ op r_)) { std::ostringstream s_; s_ << message << "（左值 " << l_ << "，右值 " << r_ << "）"; raise_failure(__FILE__, __LINE__, s_.str()); } \
} while (0)
#define CHECK_LT(lhs, rhs, message) CHECK_CMP(lhs, <, rhs, message)
#define CHECK_GT(lhs, rhs, message) CHECK_CMP(lhs, >, rhs, message)
#define CHECK_GE(lhs, rhs, message) CHECK_CMP(lhs, >=, rhs, message)

// 带限正弦叠加纹理：4 m 取景与 120 px 焦距下最高空间频率低于像素奈奎斯特，避免混叠。
double texture_gray(double x, double y) {
    const double value = 128.0 + 28.0 * std::sin(18.0 * x + 12.0 * y) + 24.0 * std::cos(16.0 * y - 10.0 * x) +
                         20.0 * std::sin(24.0 * x - 15.0 * y);
    return std::clamp(value, 0.0, 255.0);
}

// 相机/本体世界位姿：R=diag(1,1,-1) 使光轴沿世界 -Z，相机中心位于 (xc, yc, zc)。
Eigen::Isometry3d pose_wc(double xc, double yc, double zc, double yaw = 0.0, double pitch = 0.0) {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.linear() = (Eigen::AngleAxisd(yaw, Vec::UnitY()) * Eigen::AngleAxisd(pitch, Vec::UnitX())).toRotationMatrix() *
                 Eigen::Matrix3d(Eigen::DiagonalMatrix<double, 3>(1.0, 1.0, -1.0));
    T.translation() = Vec(xc, yc, zc);
    return T;
}

// 关键帧左乘漂移：平移 + 绕世界轴欧拉旋转，模拟 2 cm / 1.5° 位姿误差。
Eigen::Isometry3d drift(double tx, double ty, double tz, double rx, double ry, double rz) {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.linear() = (Eigen::AngleAxisd(rz, Vec::UnitZ()) * Eigen::AngleAxisd(ry, Vec::UnitY()) *
                  Eigen::AngleAxisd(rx, Vec::UnitX())).toRotationMatrix();
    T.translation() = Vec(tx, ty, tz);
    return T;
}

// 按相机位姿对 z=0 带限纹理墙面做逐像素光线投射，可叠加曝光 I = a*纹理 + b。
GrayImageView render_wall(const Eigen::Isometry3d &T_C_W, double exposure_a = 1.0, double exposure_b = 0.0) {
    GrayImageView image;
    image.width = kImageWidth; image.height = kImageHeight;
    image.intensities.assign(static_cast<size_t>(kImageWidth) * kImageHeight, 0.0F);
    const Eigen::Isometry3d T_W_C = T_C_W.inverse();
    for (int v = 0; v < kImageHeight; ++v) for (int u = 0; u < kImageWidth; ++u) {
        const Vec dir_W = T_W_C.linear() * Vec((u - kCx) / kFx, (v - kCy) / kFy, 1.0);
        const Vec origin = T_W_C.translation();
        const double lambda = -origin.z() / dir_W.z();
        const Vec point_W = origin + lambda * dir_W;
        const double value = (point_W.allFinite() && lambda > 0.0)
                                 ? exposure_a * texture_gray(point_W.x(), point_W.y()) + exposure_b : 0.0;
        image.intensities[static_cast<size_t>(v) * kImageWidth + u] = static_cast<float>(std::clamp(value, 0.0, 255.0));
    }
    return image;
}

// 构造观测帧：LiDAR 点由真实位姿生成，评测位姿可含漂移；图像与参考块始终按真实位姿渲染。
ObservationFrameRecord make_wall_frame(uint64_t scan_seq, uint64_t keyframe_id, const Eigen::Isometry3d &T_W_I_eval,
                                       const Eigen::Isometry3d &T_W_I_true, const std::vector<Vec> &points_W,
                                       const Vec &anchor, double exposure_a = 1.0, double exposure_b = 0.0) {
    ObservationFrameRecord frame;
    frame.scan_seq = scan_seq; frame.keyframe_id = keyframe_id; frame.stamp_ns = static_cast<int64_t>(scan_seq) * 100000000LL;
    frame.T_W_I = T_W_I_eval; frame.T_C_W = T_W_I_eval.inverse();
    frame.fx = kFx; frame.fy = kFy; frame.cx = kCx; frame.cy = kCy;
    frame.has_camera = true; frame.map_lidar_admitted = true; frame.calibration_revision = 1;
    frame.exposure_a = exposure_a; frame.exposure_b = exposure_b;
    for (const Vec &point_W : points_W) {
        ObservationFrameRecord::LidarPointObs obs;
        obs.surface_id = kSurfaceId; obs.point_I = T_W_I_true.inverse() * point_W;
        obs.point_W = T_W_I_eval * obs.point_I; obs.is_static = true; frame.lidar_points.push_back(obs);
    }
    const Eigen::Isometry3d T_C_W_true = T_W_I_true.inverse();
    frame.heldout_gray_image = render_wall(T_C_W_true, exposure_a, exposure_b);
    const Vec anchor_C = T_C_W_true * anchor;
    const double u = kFx * anchor_C.x() / anchor_C.z() + kCx, v = kFy * anchor_C.y() / anchor_C.z() + kCy;
    VisualPatchObservation patch;
    patch.surface_id = kSurfaceId; patch.visual_point_id = kVisualPointId; patch.keyframe_id = keyframe_id;
    patch.stamp_ns = frame.stamp_ns; patch.point_W = anchor; patch.normal_W = kTruthNormal;
    patch.uv_px = Vec2(u, v); patch.grad_uv = Vec2(1.0, 1.0);
    patch.fx = kFx; patch.fy = kFy; patch.cx = kCx; patch.cy = kCy; patch.T_C_W = T_W_I_eval.inverse();
    patch.exposure_a = exposure_a; patch.exposure_b = exposure_b; patch.intensity_sigma = 10.0; patch.patch_side = 8;
    patch.ref_patch.assign(64, 0.0F);
    for (int py = 0; py < 8; ++py) for (int px = 0; px < 8; ++px) {
        double intensity = 0.0, grad_u = 0.0, grad_v = 0.0;
        frame.heldout_gray_image.sample_bilinear(u + px - 3.5, v + py - 3.5, intensity, grad_u, grad_v);
        patch.ref_patch[static_cast<size_t>(py) * 8 + px] = static_cast<float>(intensity);
    }
    frame.visual_patches.push_back(patch);
    return frame;
}

// 由相机位姿直接计算相机中心：C = -R_CW^T t_CW；并给出单位法向夹角（度）。
Vec camera_center_W(const Eigen::Isometry3d &T_C_W) { return -T_C_W.linear().transpose() * T_C_W.translation(); }
double angle_deg(const Vec &a, const Vec &b) {
    return std::acos(std::clamp(std::abs(a.normalized().dot(b.normalized())), 0.0, 1.0)) * 180.0 / kPi;
}

// 在 z=0 真值平面网格上计算留出点面几何 MAE（毫米）。
double heldout_plane_mae_mm(const SurfaceGeometry &geometry, double spacing_x, double spacing_y) {
    double sum = 0.0; size_t count = 0;
    for (int iy = -3; iy <= 3; ++iy) for (int ix = -3; ix <= 3; ++ix) {
        const Vec point(ix * spacing_x, iy * spacing_y, 0.0);
        sum += std::abs(geometry.normal_W.dot(point - geometry.center_W));
        ++count;
    }
    return sum / static_cast<double>(count) * 1000.0;
}

// 断言两份几何完全一致（用于 A/B 同几何与纯旋转拒绝时几何未被改写）。
void check_geometry_equal(const SurfaceGeometry &actual, const SurfaceGeometry &expected, double tolerance, const std::string &message) {
    CHECK(actual.valid == expected.valid, message + "：valid 不一致");
    CHECK_NEAR((actual.normal_W - expected.normal_W).norm(), 0.0, tolerance, message + "：法向不一致");
    CHECK_NEAR((actual.center_W - expected.center_W).norm(), 0.0, tolerance, message + "：中心不一致");
    CHECK_NEAR(actual.offset_W, expected.offset_W, tolerance, message + "：offset 不一致");
    CHECK_NEAR(actual.thickness_m, expected.thickness_m, tolerance, message + "：厚度不一致");
    CHECK_NEAR(actual.spectral_gap, expected.spectral_gap, tolerance, message + "：谱间隙不一致");
    CHECK(actual.point_count == expected.point_count, message + "：点数不一致");
    CHECK_NEAR((actual.covariance - expected.covariance).norm(), 0.0, tolerance, message + "：协方差不一致");
    CHECK_NEAR((actual.eigenvalues - expected.eigenvalues).norm(), 0.0, tolerance, message + "：特征值不一致");
}

// 精确共面（z=0）7x7 LiDAR 世界点；三视角洁净墙面带显著曝光差异（1.0/0、1.2/+8、0.8/+6）。
std::vector<Vec> clean_wall_points() {
    std::vector<Vec> points;
    for (int iy = -3; iy <= 3; ++iy) for (int ix = -3; ix <= 3; ++ix) points.emplace_back(ix * 0.05, iy * 0.07, 0.0);
    return points;
}
std::vector<ObservationFrameRecord> make_clean_wall_frames() {
    const std::vector<Vec> points_W = clean_wall_points();
    const std::array<std::array<double, 4>, 3> views{{{{-0.4, 0.0, 1.0, 0.0}}, {{0.0, 0.0, 1.2, 8.0}}, {{0.4, -0.1, 0.8, 6.0}}}};
    std::vector<ObservationFrameRecord> frames;
    for (size_t i = 0; i < views.size(); ++i) {
        const Eigen::Isometry3d T = pose_wc(views[i][0], views[i][1], 4.0);
        frames.push_back(make_wall_frame(i + 1, i + 1, T, T, points_W, kAnchor, views[i][2], views[i][3]));
    }
    return frames;
}

// C 组重访场景：固定 3x3 带噪 LiDAR 世界点在不同位姿重复观测（A 误差恒定约 2.9°）；
// 相机沿 x 平移并伴随 y 缓慢漂移，任意辅助视角相对参考帧的平移视差比高于 0.04。
struct CGroupScene { std::vector<Vec> points_W; std::vector<ObservationFrameRecord> frames; };
CGroupScene make_c_group_scene(size_t view_count) {
    std::mt19937 rng(7); std::normal_distribution<double> noise(0.0, 0.045);
    CGroupScene scene;
    for (int iy = -1; iy <= 1; ++iy) for (int ix = -1; ix <= 1; ++ix) scene.points_W.emplace_back(ix * 0.12, iy * 0.16, noise(rng));
    const std::array<double, 10> xs{{-2.0, -1.6, -1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6}};
    for (size_t i = 0; i < view_count; ++i) {
        const Eigen::Isometry3d T = pose_wc(xs[i], -0.2 + 0.04 * static_cast<double>(i), 4.0);
        scene.frames.push_back(make_wall_frame(i + 1, i + 1, T, T, scene.points_W, kAnchor));
    }
    return scene;
}

// D 组漂移场景：参考锚点帧（第 1 帧）无漂移，其余 4 个关键帧左乘 z+0.02 m 平移与绕 y 0.026 rad 旋转；
// LiDAR 点由真实位姿产生但按漂移位姿入账，图像与参考块仍按真实位姿渲染。
struct DGroupScene { std::vector<ObservationFrameRecord> frames; std::vector<Eigen::Isometry3d> true_poses; ObservationFrameRecord target; };
DGroupScene make_d_group_scene() {
    DGroupScene scene; std::mt19937 rng(3);
    for (int i = 0; i < 5; ++i) {
        std::normal_distribution<double> noise(0.0, 0.003); std::vector<Vec> points_W;
        for (int iy = -3; iy <= 3; ++iy) for (int ix = -3; ix <= 3; ++ix) points_W.emplace_back(ix * 0.05, iy * 0.07, noise(rng));
        const Eigen::Isometry3d T_true = pose_wc(-1.0 + 0.45 * static_cast<double>(i), 0.0, 4.0);
        const Eigen::Isometry3d T_eval = i > 0 ? drift(0.0, 0.0, 0.02, 0.0, 0.026, 0.0) * T_true : T_true;
        scene.true_poses.push_back(T_true);
        scene.frames.push_back(make_wall_frame(i + 1, i + 1, T_eval, T_true, points_W, kAnchor));
    }
    const Eigen::Isometry3d target_pose = pose_wc(1.0, 0.0, 4.0);
    scene.target = make_wall_frame(99, 99, target_pose, target_pose, {}, kAnchor);
    return scene;
}

void ingest_frames(MultiviewSurfaceRefiner &refiner, const std::vector<ObservationFrameRecord> &frames, const std::string &label) {
    for (const ObservationFrameRecord &frame : frames) {
        const std::vector<uint64_t> touched = refiner.ingest_frame(frame, frame.T_W_I, frame.T_C_W);
        CHECK(touched.size() == 1 && touched.front() == kSurfaceId, label + "：每帧应触及唯一测试墙面");
    }
}

std::vector<unsigned char> copy_bytes(const void *source, size_t size) {
    std::vector<unsigned char> bytes(size);
    if (size > 0) std::memcpy(bytes.data(), source, size);
    return bytes;
}
struct RawLidarBytes {
    uint64_t keyframe_id = 0; uint64_t scan_seq = 0; uint64_t raw_keyframe_id = 0; int64_t stamp_ns = 0;
    std::vector<unsigned char> cluster; std::vector<unsigned char> moment; std::vector<unsigned char> pose;
};
// 优化前经 raw_lidar_observation 拷贝原始 Cluster10d / Moment10d 字节，优化后 memcmp 核对只读性。
std::vector<RawLidarBytes> snapshot_raw_lidar(const MultiviewSurfaceRefiner &refiner) {
    const SurfaceEvidence *evidence = refiner.evidence(kSurfaceId);
    CHECK(evidence != nullptr, "快照前证据仓应存在");
    std::vector<RawLidarBytes> snapshot;
    for (const auto &entry : evidence->lidar_by_keyframe) {
        const KeyframeLidarEvidence *raw = refiner.raw_lidar_observation(kSurfaceId, entry.first);
        CHECK(raw != nullptr, "原始激光观测应可按关键帧号读取");
        RawLidarBytes item;
        item.keyframe_id = entry.first; item.scan_seq = raw->scan_seq; item.raw_keyframe_id = raw->raw_keyframe_id; item.stamp_ns = raw->stamp_ns;
        item.cluster = copy_bytes(&raw->raw_cluster_I, sizeof(Cluster10d));
        item.moment = copy_bytes(&raw->moment_W, sizeof(Moment10d));
        item.pose = copy_bytes(raw->T_W_I.matrix().data(), sizeof(Eigen::Matrix4d));
        snapshot.push_back(std::move(item));
    }
    return snapshot;
}
const RawLidarBytes &find_snapshot(const std::vector<RawLidarBytes> &snapshot, uint64_t keyframe_id) {
    for (const RawLidarBytes &item : snapshot) if (item.keyframe_id == keyframe_id) return item;
    raise_failure(__FILE__, __LINE__, "原始激光字节快照缺少目标关键帧");
}
void check_raw_lidar_unchanged(const MultiviewSurfaceRefiner &refiner, const std::vector<RawLidarBytes> &snapshot, const std::string &label) {
    const SurfaceEvidence *evidence = refiner.evidence(kSurfaceId);
    CHECK(evidence != nullptr && evidence->lidar_by_keyframe.size() == snapshot.size(), label + "：原始关键帧数量变化");
    for (const RawLidarBytes &item : snapshot) {
        const KeyframeLidarEvidence *raw = refiner.raw_lidar_observation(kSurfaceId, item.keyframe_id);
        CHECK(raw != nullptr, label + "：原始关键帧观测丢失");
        CHECK(std::memcmp(item.cluster.data(), &raw->raw_cluster_I, item.cluster.size()) == 0, label + "：raw_cluster_I 字节被回写");
        CHECK(std::memcmp(item.moment.data(), &raw->moment_W, item.moment.size()) == 0, label + "：moment_W 字节被回写");
        CHECK(std::memcmp(item.pose.data(), raw->T_W_I.matrix().data(), item.pose.size()) == 0, label + "：原始 T_W_I 被回写");
        CHECK(raw->scan_seq == item.scan_seq && raw->raw_keyframe_id == item.raw_keyframe_id && raw->stamp_ns == item.stamp_ns,
              label + "：原始关键帧元数据被修改");
    }
}

// 把参考视觉块采样点反投影到 z=0 真值墙面并取带限纹理灰度，供核对 B 组纹理平均。
double reference_sample_texture(const RawVisualObservation &obs, int py, int px) {
    const double half = 0.5 * static_cast<double>(obs.patch_side - 1);
    const Vec2 uv(obs.uv_px.x() + px - half, obs.uv_px.y() + py - half);
    const Eigen::Isometry3d T_W_C = obs.T_C_W.inverse();
    const Vec ray_W = T_W_C.linear() * Vec((uv.x() - obs.cx) / obs.fx, (uv.y() - obs.cy) / obs.fy, 1.0);
    const Vec origin = T_W_C.translation();
    const Vec point_W = origin + (-origin.z() / ray_W.z()) * ray_W;
    return texture_gray(point_W.x(), point_W.y());
}

// 测试①：C/D 优化前后原始 Cluster10d 与 Moment10d 字节级只读，且 D 组修正记录独立于原始证据。
void check_raw_evidence_byte_readonly() {
    const DGroupScene scene = make_d_group_scene();
    MultiviewRefinerConfig config; config.max_plane_thickness_m = 0.12; config.visual_weight = 0.2; config.max_local_keyframes = 8;
    MultiviewSurfaceRefiner fixed(MultiviewRefinementMode::JointLidarVisualFixedPose, config);
    MultiviewSurfaceRefiner local(MultiviewRefinementMode::JointLidarVisualLocalPose, config);
    ingest_frames(fixed, scene.frames, "C 组原始证据");
    ingest_frames(local, scene.frames, "D 组原始证据");
    const SurfaceEvidence *evidence = local.evidence(kSurfaceId);
    CHECK(evidence != nullptr, "D 组证据仓应存在");
    CHECK(evidence->lidar_by_keyframe.size() == 5 && evidence->visual_observations.size() == 5, "应入账 5 个关键帧与 5 条视觉观测");
    CHECK(evidence->observation_count == 5, "观测计数应为 5");
    CHECK_NEAR(evidence->raw_total_moment_W.N, 245.0, 1e-12, "原始激光总权重应为 5*49");
    for (const auto &entry : evidence->lidar_by_keyframe) {
        const KeyframeLidarEvidence &raw = entry.second;
        CHECK(raw.raw_cluster_I.point_count == 49, "每帧原始点簇应包含 49 个点");
        CHECK_NEAR(raw.raw_cluster_I.weight_sum, 49.0, 1e-12, "原始点簇权重应为 49");
        CHECK_NEAR(raw.moment_W.N, 49.0, 1e-12, "原始世界二阶矩权重应为 49");
        const double pose_error = (raw.T_W_I.translation() - scene.true_poses.at(entry.first - 1).translation()).norm();
        if (entry.first == 1) CHECK_NEAR(pose_error, 0.0, 1e-9, "参考锚点帧原始位姿不应含漂移");
        else CHECK_GT(pose_error, 0.05, "漂移关键帧原始位姿应以漂移位姿入账");
    }
    const std::vector<RawLidarBytes> fixed_before = snapshot_raw_lidar(fixed);
    const std::vector<RawLidarBytes> local_before = snapshot_raw_lidar(local);
    CHECK(fixed_before.size() == 5 && local_before.size() == 5, "C/D 优化前应各快照 5 个原始关键帧");
    const std::vector<unsigned char> fixed_total_before = copy_bytes(&fixed.evidence(kSurfaceId)->raw_total_moment_W, sizeof(Moment10d));
    const std::vector<unsigned char> local_total_before = copy_bytes(&local.evidence(kSurfaceId)->raw_total_moment_W, sizeof(Moment10d));
    const std::vector<unsigned char> fixed_patch_before = copy_bytes(evidence->visual_observations.front().reference_patch.data(), 64 * sizeof(float));
    const RefinementResult fixed_result = fixed.refine_surface(kSurfaceId);
    CHECK(fixed_result.status == "joint_fixed_pose" && fixed_result.accepted, "C 组应接受固定位姿联合优化");
    check_raw_lidar_unchanged(fixed, fixed_before, "C 优化后");
    CHECK(std::memcmp(fixed_total_before.data(), &fixed.evidence(kSurfaceId)->raw_total_moment_W, sizeof(Moment10d)) == 0, "C 优化后 raw_total_moment_W 被回写");
    CHECK(fixed.evidence(kSurfaceId)->visual_observations.size() == 5 &&
              std::memcmp(fixed_patch_before.data(), fixed.evidence(kSurfaceId)->visual_observations.front().reference_patch.data(), 64 * sizeof(float)) == 0,
          "C 优化后原始视觉参考块被回写");
    const auto fixed_posterior = fixed.posterior(kSurfaceId);
    CHECK(fixed_posterior.has_value(), "C 优化后应存在后验");
    CHECK(fixed_posterior->local_pose_corrections.empty() && fixed_posterior->corrected_moments.empty(), "C 组不得生成局部位姿修正");
    const RefinementResult local_result = local.refine_surface(kSurfaceId);
    CHECK(local_result.status == "joint_local_pose" && local_result.accepted, "D 组应接受局部位姿联合优化");
    check_raw_lidar_unchanged(local, local_before, "D 优化后");
    CHECK(std::memcmp(local_total_before.data(), &local.evidence(kSurfaceId)->raw_total_moment_W, sizeof(Moment10d)) == 0 &&
              std::memcmp(fixed_patch_before.data(), local.evidence(kSurfaceId)->visual_observations.front().reference_patch.data(), 64 * sizeof(float)) == 0,
          "D 优化后原始总矩或视觉参考块被回写");
    const auto local_posterior = local.posterior(kSurfaceId);
    CHECK(local_posterior.has_value(), "D 优化后应存在后验");
    CHECK(local_posterior->local_pose_corrections.size() == 4 && local_posterior->corrected_moments.size() == 4,
          "D 组应为 4 个漂移关键帧生成局部位姿修正与修正二阶矩");
    CHECK(local_posterior->local_pose_corrections.count(1) == 0, "参考锚点帧不应被加入局部位姿修正");
    for (uint64_t keyframe = 2; keyframe <= 5; ++keyframe) {
        const auto pose_it = local_posterior->local_pose_corrections.find(keyframe);
        const auto moment_it = local_posterior->corrected_moments.find(keyframe);
        CHECK(pose_it != local_posterior->local_pose_corrections.end() && moment_it != local_posterior->corrected_moments.end(),
              "D 组修正表缺少漂移关键帧");
        const Eigen::Isometry3d &correction = pose_it->second;
        CHECK(correction.matrix().allFinite(), "局部位姿修正应为有限等距变换");
        CHECK_NEAR((correction.linear().transpose() * correction.linear() - Eigen::Matrix3d::Identity()).norm(), 0.0, 1e-9, "修正旋转应正交");
        CHECK_NEAR(correction.linear().determinant(), 1.0, 1e-9, "修正旋转应保持右手系");
        const double rotation_deg = Eigen::AngleAxisd(correction.linear()).angle() * 180.0 / kPi;
        CHECK_GT(rotation_deg, 0.2, "局部位姿修正应包含可见旋转量");
        CHECK_LT(rotation_deg, 2.5, "局部位姿修正旋转不应远超 1.5° 漂移");
        CHECK_GT(correction.translation().norm(), 0.01, "局部位姿修正应包含可见平移量");
        CHECK_LT(correction.translation().norm(), 0.04, "局部位姿修正平移不应远超 2 cm 漂移");
        CHECK_GT(-correction.translation().z(), 0.008, "局部位姿修正应抵消 z 向法向漂移");
        const KeyframeLidarEvidence *raw = local.raw_lidar_observation(kSurfaceId, keyframe);
        CHECK(raw != nullptr, "原始漂移关键帧应仍可读取");
        const Moment10d expected = raw->moment_W.transformed(correction);
        CHECK_NEAR((moment_it->second.Q - expected.Q).cwiseAbs().maxCoeff(), 0.0, 1e-9, "修正二阶矩 Q 应等于原始矩左乘修正");
        CHECK_NEAR((moment_it->second.s - expected.s).cwiseAbs().maxCoeff(), 0.0, 1e-9, "修正二阶矩 s 应等于原始矩左乘修正");
        CHECK_NEAR(moment_it->second.N, expected.N, 1e-9, "修正二阶矩权重应保持不变");
        const double raw_centroid_z = raw->moment_W.s.z() / raw->moment_W.N;
        const double corrected_centroid_z = moment_it->second.s.z() / moment_it->second.N;
        CHECK_GT(raw_centroid_z, 0.015, "漂移关键帧原始世界矩质心应含约 2 cm 法向偏移");
        CHECK_LT(std::abs(corrected_centroid_z), 0.002, "修正后世界矩质心应回到真值平面附近");
        CHECK_LT(std::abs(corrected_centroid_z), 0.1 * raw_centroid_z, "修正应把法向偏移压低一个量级");
        const RawLidarBytes &snapshot = find_snapshot(local_before, keyframe);
        CHECK(std::memcmp(snapshot.moment.data(), &raw->moment_W, snapshot.moment.size()) == 0, "修正二阶矩不得原地覆盖原始 moment_W");
    }
    const SurfaceGeometry &corrected_geometry = local_posterior->corrected_lidar_geometry;
    CHECK(corrected_geometry.valid && std::abs(corrected_geometry.offset_W) < 0.002 && angle_deg(corrected_geometry.normal_W, kTruthNormal) < 0.85,
          "D 组修正后激光几何应有效且法向/offset 回到真值附近");
}

// 测试②：相机中心相同仅旋转的带纹理重访不得产生虚妄几何修正；平移视差对照应恢复联合优化。
void check_pure_rotation_zero_parallax() {
    MultiviewRefinerConfig config; config.max_plane_thickness_m = 0.15;
    std::mt19937 rng(7); std::normal_distribution<double> noise(0.0, 0.045); std::vector<Vec> points_W;
    for (int iy = -1; iy <= 1; ++iy) for (int ix = -1; ix <= 1; ++ix) points_W.emplace_back(ix * 0.12, iy * 0.16, noise(rng));
    const std::array<std::pair<double, double>, 5> rotations{{{0.0, 0.0}, {0.10, 0.0}, {-0.10, 0.0}, {0.0, 0.06}, {0.10, -0.06}}};
    std::vector<ObservationFrameRecord> frames;
    for (size_t i = 0; i < rotations.size(); ++i) {
        const Eigen::Isometry3d T = pose_wc(0.0, 0.0, 4.0, rotations[i].first, rotations[i].second);
        frames.push_back(make_wall_frame(i + 1, i + 1, T, T, points_W, kAnchor));
    }
    const Vec reference_center = camera_center_W(frames.front().T_C_W);
    for (const ObservationFrameRecord &frame : frames)
        CHECK_NEAR((camera_center_W(frame.T_C_W) - reference_center).norm(), 0.0, 1e-12, "纯旋转场景各帧相机中心应严格相同");
    for (size_t i = 1; i < frames.size(); ++i)
        CHECK_GT((frames[i].T_C_W.linear() - frames.front().T_C_W.linear()).norm(), 0.05, "纯旋转场景应存在真实姿态差异");
    MultiviewSurfaceRefiner fixed(MultiviewRefinementMode::JointLidarVisualFixedPose, config);
    MultiviewSurfaceRefiner local(MultiviewRefinementMode::JointLidarVisualLocalPose, config);
    ingest_frames(fixed, frames, "纯旋转 C 组");
    ingest_frames(local, frames, "纯旋转 D 组");
    const SurfaceEvidence *evidence = fixed.evidence(kSurfaceId);
    CHECK(evidence != nullptr && evidence->visual_observations.size() == 5 && evidence->track_counts.size() == 1 &&
              evidence->track_counts.at(kVisualPointId) == 5, "纯旋转应保存 5 次同轨带纹理重访");
    for (const RawVisualObservation &obs : evidence->visual_observations) {
        CHECK(obs.patch_side == 8 && obs.roi.valid() && obs.roi.width == 24 && obs.roi.height == 24, "纯旋转视觉块应为 8x8 且 ROI 24x24");
        CHECK_GE(obs.gradient_energy, config.min_grad_energy, "纯旋转重访纹理应可观（排除低纹理原因）");
    }
    const SurfaceGeometry a_geometry = fixed.lidar_geometry_only(kSurfaceId);
    CHECK(a_geometry.valid, "纯旋转测试的 A 组激光平面应有效");
    CHECK_NEAR(angle_deg(a_geometry.normal_W, kTruthNormal), 2.94, 0.08, "纯旋转测试 A 组法向误差应约 2.9°");
    auto check_rejected = [&](MultiviewSurfaceRefiner &refiner, const std::string &label, bool expect_local_pose) {
        const RefinementResult result = refiner.refine_surface(kSurfaceId);
        CHECK(result.status == "insufficient_visual_views", label + "：纯旋转零视差应返回无有效视差状态");
        CHECK(!result.accepted && result.visual_views == 0 && result.lidar_views == 5, label + "：纯旋转不得接受修正或使用辅助视角");
        CHECK_GT(result.lidar_cost, 0.0, label + "：应保留 A 组激光代价");
        CHECK_NEAR(result.visual_cost, 0.0, 1e-12, label + "：纯旋转不应贡献视觉代价");
        CHECK_NEAR(result.joint_cost, result.lidar_cost, 1e-12, label + "：纯旋转联合代价应等于激光代价");
        const auto posterior = refiner.posterior(kSurfaceId);
        CHECK(posterior.has_value(), label + "：零视差拒绝时仍应保存与 A 一致的后验");
        check_geometry_equal(posterior->geometry, a_geometry, 1e-12, label + "：后验几何应与 A 组完全相同");
        CHECK(!posterior->accepted && posterior->visual_views_used == 0 && posterior->status == "insufficient_visual_views",
              label + "：后验不得标记接受、使用视觉视角或改变状态");
        CHECK(posterior->observation_count == 5 && posterior->lidar_views_used == 5 && posterior->visual_tracks == 1 &&
                  posterior->primary_track_id == kVisualPointId, label + "：后验统计信息应保留 5 帧与唯一主轨迹");
        CHECK(posterior->local_pose_corrections.empty() && posterior->corrected_moments.empty(), label + "：纯旋转不得生成虚妄局部位姿修正");
        CHECK(!posterior->marginal_plane, "零视差不得发布联合边缘信息");
        if (expect_local_pose) CHECK(!posterior->corrected_lidar_geometry.valid, label + "：纯旋转 D 组不得生成修正后激光几何");
    };
    check_rejected(fixed, "C 组", false);
    check_rejected(local, "D 组", true);
    // 对照：第 2 帧平移 0.35 m 制造真实平移视差，应恢复联合固定位姿优化。
    std::vector<ObservationFrameRecord> control_frames;
    for (size_t i = 0; i < rotations.size(); ++i) {
        const Eigen::Isometry3d T = i == 1 ? pose_wc(0.35, 0.0, 4.0, rotations[i].first, rotations[i].second)
                                           : pose_wc(0.0, 0.0, 4.0, rotations[i].first, rotations[i].second);
        control_frames.push_back(make_wall_frame(i + 1, i + 1, T, T, points_W, kAnchor));
    }
    MultiviewSurfaceRefiner control(MultiviewRefinementMode::JointLidarVisualFixedPose, config);
    ingest_frames(control, control_frames, "纯旋转视差对照");
    const RefinementResult control_result = control.refine_surface(kSurfaceId);
    const auto control_posterior = control.posterior(kSurfaceId);
    CHECK(control_posterior.has_value() && control_result.status == "joint_fixed_pose" && control_result.accepted,
          "加入真实平移视差后应接受联合优化");
    CHECK(control_result.visual_views == 1 && control_posterior->visual_views_used == 1, "平移视差对照应恰好使用 1 个辅助视角");
}

// 测试③：固定带噪墙面上，C 组法向误差随重访视角 1→3→5→10 严格单调下降。
void check_c_group_normal_error_monotonic() {
    MultiviewRefinerConfig config; config.max_plane_thickness_m = 0.15; config.visual_weight = 5.0; config.lidar_huber_delta_m = 0.08;
    const std::array<size_t, 4> view_counts{{1, 3, 5, 10}};
    std::array<double, 4> a_errors{}, c_errors{};
    for (size_t index = 0; index < view_counts.size(); ++index) {
        const size_t view_count = view_counts[index];
        const CGroupScene scene = make_c_group_scene(view_count);
        MultiviewSurfaceRefiner refiner(MultiviewRefinementMode::JointLidarVisualFixedPose, config);
        ingest_frames(refiner, scene.frames, "C 组重访");
        const SurfaceEvidence *evidence = refiner.evidence(kSurfaceId);
        CHECK(evidence != nullptr && evidence->lidar_by_keyframe.size() == view_count && evidence->visual_observations.size() == view_count,
              "C 组多视角激光与视觉观测应全部入账");
        Vec reference_centroid = Vec::Zero(); bool first = true;
        for (const auto &entry : evidence->lidar_by_keyframe) {
            const Vec centroid = entry.second.moment_W.s / entry.second.moment_W.N;
            if (first) { reference_centroid = centroid; first = false; }
            CHECK_NEAR((centroid - reference_centroid).norm(), 0.0, 1e-12, "同一组固定世界点在重复观测下世界质心应一致");
        }
        for (const RawVisualObservation &obs : evidence->visual_observations) {
            CHECK(obs.patch_side == 8 && obs.roi.valid() && obs.roi.width == 24 && obs.roi.height == 24, "C 组视觉块应为 8x8 且 ROI 24x24");
            CHECK_GE(obs.gradient_energy, config.min_grad_energy, "C 组重访纹理梯度应高于门限");
        }
        const SurfaceGeometry a_geometry = refiner.lidar_geometry_only(kSurfaceId);
        CHECK(a_geometry.valid, "C 组 A 激光平面应有效");
        const Vec reference_center = camera_center_W(scene.frames.front().T_C_W);
        const double depth = std::max(0.1, (a_geometry.center_W - reference_center).norm());
        for (size_t i = 1; i < view_count; ++i) {
            const double parallax = (camera_center_W(scene.frames[i].T_C_W) - reference_center).norm() / depth;
            CHECK_GE(parallax, config.min_parallax_ratio, "C 组辅助视角应满足平移视差门限");
        }
        const RefinementResult result = refiner.refine_surface(kSurfaceId);
        const auto posterior = refiner.posterior(kSurfaceId);
        CHECK(posterior.has_value(), "C 组应生成后验");
        a_errors[index] = angle_deg(a_geometry.normal_W, kTruthNormal);
        c_errors[index] = angle_deg(posterior->geometry.normal_W, kTruthNormal);
        CHECK_NEAR(a_errors[index], 2.94, 0.08, "A 组法向误差应稳定在约 2.9°");
        CHECK(posterior->geometry.valid, "C 组后验几何应有效");
        CHECK_NEAR(posterior->geometry.offset_W, -posterior->geometry.normal_W.dot(posterior->geometry.center_W), 1e-12,
                   "C 组平面 offset 应满足 -n·c 定义");
        CHECK(posterior->visual_tracks == 1, "C 组应记录唯一视觉轨迹");
        if (view_count == 1) {
            CHECK(result.status == "insufficient_visual_views" && !result.accepted && result.visual_views == 0 &&
                      posterior->visual_views_used == 0, "仅 1 次视角时 C 组应无有效视觉视图");
            CHECK_NEAR(c_errors[index], a_errors[index], 1e-12, "单视角 C 组几何应与 A 组一致");
            check_geometry_equal(posterior->geometry, a_geometry, 1e-12, "单视角 C 组几何");
        } else {
            const size_t expected_views = std::min(view_count - 1, config.max_visual_views);
            CHECK(result.status == "joint_fixed_pose" && result.accepted, "C 组应接受固定位姿联合优化");
            CHECK(result.visual_views == expected_views && posterior->visual_views_used == expected_views, "C 组辅助视角数应符合 max_visual_views 上限");
            CHECK(result.lidar_views == view_count && posterior->lidar_views_used == view_count, "C 组应统计全部激光关键帧");
            CHECK(posterior->primary_track_id == kVisualPointId, "C 组应记录主视觉轨迹");
            CHECK_GT(posterior->visual_cost, 0.0, "C 组应产生非零视觉代价");
            CHECK_GT(posterior->joint_cost, posterior->lidar_cost, "C 组联合代价应高于纯激光代价");
            CHECK_NEAR(posterior->joint_cost, posterior->lidar_cost + config.visual_weight * posterior->visual_cost,
                       1e-9 * (1.0 + posterior->joint_cost), "C 组联合代价应等于激光代价加视觉权重乘视觉代价");
            CHECK_LT(c_errors[index], a_errors[index], "C 组法向误差应低于 A 组");
            CHECK_GT(posterior->geometry.normal_W.dot(kTruthNormal), a_geometry.normal_W.dot(kTruthNormal),
                     "C 组法向应比 A 组更贴近真值法向");
        }
    }
    for (size_t i = 1; i < a_errors.size(); ++i) CHECK_NEAR(a_errors[i], a_errors[0], 1e-9, "固定噪声点集下 A 组法向误差应恒定");
    CHECK_LT(c_errors[1], c_errors[0] - 0.005, "重访 1→3 视角法向误差应严格下降");
    CHECK_LT(c_errors[2], c_errors[1] - 0.01, "重访 3→5 视角法向误差应严格下降");
    CHECK_LT(c_errors[3], c_errors[2] - 0.05, "重访 5→10 视角法向误差应严格下降");
    CHECK_LT(c_errors[3], 0.96 * c_errors[0], "10 视角重访应带来显著法向收敛");
    CHECK_NEAR(c_errors[1], 2.92, 0.05, "3 视角 C 组法向误差应在约 2.92°");
    CHECK_NEAR(c_errors[2], 2.88, 0.05, "5 视角 C 组法向误差应在约 2.88°");
    CHECK_NEAR(c_errors[3], 2.75, 0.06, "10 视角 C 组法向误差应在约 2.75°");
}

// 测试④：2 cm / 1.5° 关键帧漂移下，D 组相对 C 组显著压低留出误差，并把法向/offset 拉回真值。
void check_d_group_drift_and_local_pose_correction() {
    const DGroupScene scene = make_d_group_scene();
    MultiviewRefinerConfig config; config.max_plane_thickness_m = 0.12; config.visual_weight = 0.2; config.max_local_keyframes = 8;
    MultiviewSurfaceRefiner fixed(MultiviewRefinementMode::JointLidarVisualFixedPose, config);
    MultiviewSurfaceRefiner local(MultiviewRefinementMode::JointLidarVisualLocalPose, config);
    ingest_frames(fixed, scene.frames, "D 组 C 对照");
    ingest_frames(local, scene.frames, "D 组局部优化");
    const SurfaceGeometry a_geometry = fixed.lidar_geometry_only(kSurfaceId);
    CHECK(a_geometry.valid, "D 场景 A 组激光平面应有效");
    const double a_error = angle_deg(a_geometry.normal_W, kTruthNormal);
    const double a_mae_mm = heldout_plane_mae_mm(a_geometry, 0.05, 0.07);
    CHECK_NEAR(a_error, 1.18, 0.12, "D 场景 A 组法向误差应约 1.2°");
    CHECK_GT(std::abs(a_geometry.offset_W), 0.01, "D 场景 A 组平面 offset 应受漂移影响");
    CHECK_GT(a_mae_mm, 10.0, "D 场景 A 组留出点面 MAE 应超过 10 mm");
    const RefinementResult fixed_result = fixed.refine_surface(kSurfaceId);
    const auto fixed_posterior = fixed.posterior(kSurfaceId);
    CHECK(fixed_posterior.has_value(), "C 对照应生成后验");
    CHECK(fixed_result.status == "joint_fixed_pose" && fixed_result.accepted, "C 对照应接受固定位姿联合优化");
    CHECK(fixed_posterior->visual_views_used == 4 && fixed_posterior->lidar_views_used == 5, "C 对照应使用 4 个辅助视角与 5 个激光关键帧");
    CHECK_GT(fixed_posterior->visual_cost, 0.0, "C 对照应产生视觉代价");
    CHECK_NEAR(fixed_posterior->prior_cost, 0.0, 1e-12, "C 组不应产生位姿先验代价");
    CHECK_NEAR(fixed_posterior->joint_cost, fixed_posterior->lidar_cost + config.visual_weight * fixed_posterior->visual_cost,
               1e-9 * (1.0 + fixed_posterior->joint_cost), "C 对照联合代价应等于激光代价加视觉权重乘视觉代价");
    const double fixed_error = angle_deg(fixed_posterior->geometry.normal_W, kTruthNormal);
    CHECK_GT(fixed_error, 1.0, "C 固定位姿受漂移影响，法向误差应维持在 1° 以上");
    const double fixed_mae_mm = heldout_plane_mae_mm(fixed_posterior->geometry, 0.05, 0.07);
    const RefinementResult local_result = local.refine_surface(kSurfaceId);
    const auto local_posterior = local.posterior(kSurfaceId);
    CHECK(local_posterior.has_value(), "D 组应生成后验");
    CHECK(local_result.status == "joint_local_pose" && local_result.accepted, "D 组应接受局部位姿联合优化");
    CHECK(local_posterior->visual_views_used == 4 && local_posterior->lidar_views_used == 5, "D 组应使用 4 个辅助视角与 5 个激光关键帧");
    CHECK_GT(local_posterior->prior_cost, 0.0, "D 组应产生非零位姿先验代价");
    CHECK_NEAR(local_posterior->joint_cost,
               local_posterior->lidar_cost + config.visual_weight * local_posterior->visual_cost + local_posterior->prior_cost,
               1e-9 * (1.0 + local_posterior->joint_cost), "D 组联合代价应等于激光 + 视觉权重*视觉 + 位姿先验");
    const double local_error = angle_deg(local_posterior->geometry.normal_W, kTruthNormal);
    CHECK_LT(local_error, 0.75 * fixed_error, "D 组法向误差应显著低于 C 组");
    CHECK_LT(local_error, 0.85, "D 组法向误差应回到 1° 以内");
    CHECK_LT(local_error, 0.75 * a_error, "D 组法向误差应显著低于 A 组激光倾斜");
    CHECK_LT(std::abs(local_posterior->geometry.offset_W), 0.002, "D 组平面 offset 应回到 2 mm 以内");
    CHECK_LT(std::abs(local_posterior->geometry.offset_W), 0.25 * std::abs(fixed_posterior->geometry.offset_W),
             "D 组平面 offset 应显著低于 C 组");
    const SurfaceGeometry &corrected_geometry = local_posterior->corrected_lidar_geometry;
    CHECK(corrected_geometry.valid, "D 组修正后激光几何应有效");
    CHECK_LT(angle_deg(corrected_geometry.normal_W, kTruthNormal), 0.85, "D 组修正后激光法响应贴近真值法向");
    CHECK_LT(std::abs(corrected_geometry.offset_W), 0.002, "D 组修正后激光平面 offset 应回到 2 mm 以内");
    CHECK_LT(angle_deg(corrected_geometry.normal_W, local_posterior->geometry.normal_W), 0.05, "D 组修正后激光几何与后验几何法向应一致");
    CHECK_NEAR(corrected_geometry.offset_W, local_posterior->geometry.offset_W, 0.001, "D 组修正后激光几何与后验几何 offset 应一致");
    const double local_mae_mm = heldout_plane_mae_mm(local_posterior->geometry, 0.05, 0.07);
    const double corrected_mae_mm = heldout_plane_mae_mm(corrected_geometry, 0.05, 0.07);
    CHECK_GT(fixed_mae_mm, 10.0, "C 留出点面几何 MAE 应超过 10 mm");
    CHECK_LT(local_mae_mm, 2.0, "D 留出点面几何 MAE 应低于 2 mm");
    CHECK_LT(local_mae_mm, 0.25 * fixed_mae_mm, "D 留出点面几何 MAE 应低于 C 的 0.25 倍");
    CHECK_LT(corrected_mae_mm, 2.0, "D 修正后激光几何留出 MAE 应低于 2 mm");
    for (uint64_t keyframe = 2; keyframe <= 5; ++keyframe) {
        const auto pose_it = local_posterior->local_pose_corrections.find(keyframe);
        CHECK(pose_it != local_posterior->local_pose_corrections.end(), "D 组修正表应覆盖全部漂移关键帧");
        const KeyframeLidarEvidence *raw = local.raw_lidar_observation(kSurfaceId, keyframe);
        CHECK(raw != nullptr, "漂移关键帧原始观测应可读取");
        const Eigen::Isometry3d &true_pose = scene.true_poses.at(keyframe - 1);
        const double raw_center_error = (raw->T_W_I.translation() - true_pose.translation()).norm();
        const double corrected_center_error = ((pose_it->second * raw->T_W_I).translation() - true_pose.translation()).norm();
        CHECK_GT(raw_center_error, 0.05, "漂移关键帧相机中心应偏离真实位姿");
        CHECK_LT(corrected_center_error, 0.75 * raw_center_error, "D 组局部位姿修正应把关键帧相机中心拉回真值");
    }
    const ObservationFrameRecord &target = scene.target;
    const VisualPrediction fixed_visual = fixed.evaluate_heldout_visual(kSurfaceId, kVisualPointId, target.heldout_gray_image,
                                                                       target.T_C_W, kFx, kFy, kCx, kCy, 1.0, 0.0);
    const VisualPrediction local_visual = local.evaluate_heldout_visual(kSurfaceId, kVisualPointId, target.heldout_gray_image,
                                                                       target.T_C_W, kFx, kFy, kCx, kCy, 1.0, 0.0);
    CHECK(fixed_visual.matched && local_visual.matched, "C/D 留出视觉探针均应匹配");
    CHECK(fixed_visual.sample_count == 64 && local_visual.sample_count == 64 && fixed_visual.historical_views == 1 && local_visual.historical_views == 1,
          "C/D 留出视觉探针应覆盖 8x8 块并记录 1 个历史视角");
    CHECK_GT(fixed_visual.photometric_rmse, 1.0, "C 留出视觉重投影 RMSE 应反映漂移误差");
    CHECK_LT(local_visual.photometric_rmse, 0.6 * fixed_visual.photometric_rmse, "D 留出视觉重投影 RMSE 应低于 C 的 0.6 倍");
    CHECK_LT(local_visual.photometric_rmse, 0.5, "D 留出视觉重投影 RMSE 应足够小");
    CHECK_GT(local_visual.zncc, 0.99, "D 留出视觉 ZNCC 应接近 1");
    CHECK_GT(local_visual.zncc, fixed_visual.zncc, "D 留出视觉 ZNCC 应高于 C");
    CHECK_LT(local_visual.nis, 0.1 * fixed_visual.nis, "D 留出视觉 NIS 应显著低于 C");
}

// 测试⑤：Moment10d 变换与逐点变换一致；A 组几何等于原始二阶矩；B 组纹理平均不改 n/c 且补偿曝光。
void check_moment_algebra_and_lidar_modes() {
    struct WeightedPoint { Vec point; double weight; };
    std::vector<WeightedPoint> samples;
    for (int i = 0; i < 12; ++i) samples.push_back({Vec(-0.3 + 0.06 * i, 0.2 * std::sin(0.7 * i), 0.03 * std::cos(1.3 * i)), 0.5 + 0.25 * i});
    Cluster10d cluster;
    for (const WeightedPoint &sample : samples) cluster.add_point(sample.point, sample.weight);
    Eigen::Matrix3d manual_Q = Eigen::Matrix3d::Zero(); Vec manual_s = Vec::Zero(); double manual_N = 0.0;
    for (const WeightedPoint &sample : samples) {
        manual_Q += sample.weight * sample.point * sample.point.transpose();
        manual_s += sample.weight * sample.point; manual_N += sample.weight;
    }
    const Moment10d moment = Moment10d::from_cluster(cluster);
    CHECK_NEAR(moment.N, manual_N, 1e-12, "from_cluster 权重和应等于逐点加权和");
    CHECK_NEAR((moment.s - manual_s).norm(), 0.0, 1e-12, "from_cluster 一阶矩应等于逐点加权和");
    CHECK_NEAR((moment.Q - manual_Q).norm(), 0.0, 1e-12, "from_cluster 二阶矩应等于逐点加权和");
    CHECK_NEAR(moment.point_count_weight(), manual_N, 1e-12, "point_count_weight 应返回权重和");
    const Eigen::Matrix4d homogeneous = moment.homogeneous();
    CHECK_NEAR((homogeneous.topLeftCorner<3, 3>() - moment.Q).norm(), 0.0, 1e-12, "homogeneous 左上应为 Q");
    CHECK_NEAR((homogeneous.topRightCorner<3, 1>() - moment.s).norm(), 0.0, 1e-12, "homogeneous 右上应为 s");
    CHECK_NEAR((homogeneous.bottomLeftCorner<1, 3>() - moment.s.transpose()).norm(), 0.0, 1e-12, "homogeneous 左下应为 s^T");
    CHECK_NEAR(homogeneous(3, 3), moment.N, 1e-12, "homogeneous 右下应为 N");
    Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
    transform.linear() = (Eigen::AngleAxisd(0.4, Vec(1.0, 2.0, 3.0).normalized()) * Eigen::AngleAxisd(-0.25, Vec::UnitX())).toRotationMatrix();
    transform.translation() = Vec(0.3, -0.7, 1.2);
    Eigen::Matrix3d pointwise_Q = Eigen::Matrix3d::Zero(); Vec pointwise_s = Vec::Zero(); double pointwise_N = 0.0;
    for (const WeightedPoint &sample : samples) {
        const Vec moved_point = transform * sample.point;
        pointwise_Q += sample.weight * moved_point * moved_point.transpose();
        pointwise_s += sample.weight * moved_point; pointwise_N += sample.weight;
    }
    const Moment10d moved = moment.transformed(transform);
    CHECK_NEAR((moved.Q - pointwise_Q).norm(), 0.0, 1e-10, "Moment10d 变换 Q 应与逐点变换一致");
    CHECK_NEAR((moved.s - pointwise_s).norm(), 0.0, 1e-10, "Moment10d 变换 s 应与逐点变换一致");
    CHECK_NEAR(moved.N, pointwise_N, 1e-12, "Moment10d 变换应保持权重和");
    const Moment10d cluster_moved = Moment10d::from_cluster(cluster.transformed(transform));
    CHECK_NEAR((cluster_moved.Q - moved.Q).norm(), 0.0, 1e-10, "Cluster10d 合同变换应与 Moment10d 一致");
    CHECK_NEAR((cluster_moved.s - moved.s).norm(), 0.0, 1e-10, "Cluster10d 合同变换一阶矩应一致");
    const Moment10d identity_moved = moment.transformed(Eigen::Isometry3d::Identity());
    CHECK_NEAR((identity_moved.Q - moment.Q).norm(), 0.0, 1e-12, "单位变换不应改变 Q");
    CHECK_NEAR((identity_moved.s - moment.s).norm(), 0.0, 1e-12, "单位变换不应改变 s");
    Moment10d accumulated = moment; accumulated += moved;
    CHECK_NEAR((accumulated.Q - (moment.Q + moved.Q)).norm(), 0.0, 1e-12, "operator+= 应累加 Q");
    CHECK_NEAR((accumulated.s - (moment.s + moved.s)).norm(), 0.0, 1e-12, "operator+= 应累加 s");
    CHECK_NEAR(accumulated.N, moment.N + moved.N, 1e-12, "operator+= 应累加 N");
    accumulated -= moved;
    CHECK_NEAR((accumulated.Q - moment.Q).norm(), 0.0, 1e-12, "operator-= 应可逆还原 Q");
    CHECK_NEAR((accumulated.s - moment.s).norm(), 0.0, 1e-12, "operator-= 应可逆还原 s");
    CHECK_NEAR(accumulated.N, moment.N, 1e-12, "operator-= 应可逆还原 N");
    MultiviewRefinerConfig config; config.max_plane_thickness_m = 0.15;
    const std::vector<ObservationFrameRecord> frames = make_clean_wall_frames();
    MultiviewSurfaceRefiner lidar_only(MultiviewRefinementMode::LidarGeometryOnly, config);
    ingest_frames(lidar_only, frames, "A 组");
    const RefinementResult a_result = lidar_only.refine_surface(kSurfaceId);
    const auto a_posterior = lidar_only.posterior(kSurfaceId);
    CHECK(a_posterior.has_value(), "A 组后验应存在");
    CHECK(a_result.status == "lidar_geometry_only" && a_result.updated && !a_result.accepted && a_result.visual_views == 0,
          "A 组应生成激光几何后验且不使用视觉或标记联合接受");
    CHECK(a_posterior->visual_views_used == 0 && a_posterior->lidar_views_used == 3 && a_posterior->geometry.valid,
          "A 组应使用 3 个激光关键帧并得到有效平面");
    CHECK_NEAR(a_posterior->geometry.normal_W.x(), 0.0, 1e-9, "精确共面点 A 组法向 x 应为 0");
    CHECK_NEAR(a_posterior->geometry.normal_W.y(), 0.0, 1e-9, "精确共面点 A 组法向 y 应为 0");
    CHECK_NEAR(a_posterior->geometry.normal_W.z(), 1.0, 1e-9, "精确共面点 A 组法向 z 应为 1");
    CHECK_NEAR(a_posterior->geometry.offset_W, 0.0, 1e-9, "精确共面点 A 组平面 offset 应为 0");
    check_geometry_equal(a_posterior->geometry, lidar_only.lidar_geometry_only(kSurfaceId), 1e-12, "A 后验几何应与 lidar_geometry_only 一致");
    const SurfaceEvidence *a_evidence = lidar_only.evidence(kSurfaceId);
    CHECK(a_evidence != nullptr, "A 组证据仓应存在");
    const Moment10d &raw_total = a_evidence->raw_total_moment_W;
    const Vec raw_mean = raw_total.s / raw_total.N;
    const Eigen::Matrix3d raw_cov = raw_total.Q / raw_total.N - raw_mean * raw_mean.transpose();
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(raw_cov);
    CHECK(solver.info() == Eigen::Success, "原始二阶矩协方差特征分解应成功");
    Vec raw_normal = solver.eigenvectors().col(0).normalized();
    Eigen::Index max_axis = 0; raw_normal.cwiseAbs().maxCoeff(&max_axis);
    if (raw_normal(max_axis) < 0.0) raw_normal = -raw_normal;
    CHECK_NEAR((a_posterior->geometry.normal_W - raw_normal).norm(), 0.0, 1e-10, "A 组法向应与原始二阶矩特征向量一致");
    CHECK_NEAR((a_posterior->geometry.center_W - raw_mean).norm(), 0.0, 1e-10, "A 组中心应与原始二阶矩质心一致");
    CHECK_NEAR(a_posterior->geometry.offset_W, -raw_normal.dot(raw_mean), 1e-10, "A 组 offset 应与原始二阶矩一致");
    CHECK_NEAR((a_posterior->geometry.eigenvalues - solver.eigenvalues().cwiseMax(0.0)).norm(), 0.0, 1e-12, "A 组特征值应与原始二阶矩协方差一致");
    CHECK(a_posterior->geometry.point_count == 147, "A 组点计数应为 3*49");
    MultiviewSurfaceRefiner texture_average(MultiviewRefinementMode::LidarPlusTextureAverage, config);
    ingest_frames(texture_average, frames, "B 组");
    const RefinementResult b_result = texture_average.refine_surface(kSurfaceId);
    const auto b_posterior = texture_average.posterior(kSurfaceId);
    CHECK(b_posterior.has_value(), "B 组后验应存在");
    CHECK(b_result.status == "lidar_texture_average" && !b_result.accepted, "B 组应输出纹理平均且不接受几何更新");
    CHECK(b_posterior->visual_views_used == 3 && b_posterior->appearance_patch.size() == 64, "B 组应使用全部 3 个视角输出 8x8 纹理平均块");
    CHECK(b_posterior->primary_track_id == kVisualPointId && b_posterior->appearance_reference_keyframe == 1, "B 组应以最早重访帧为参考并记录主轨迹");
    check_geometry_equal(b_posterior->geometry, a_posterior->geometry, 1e-12, "B 组几何必须与 A 组完全一致（不得回改 n/c）");
    const SurfaceEvidence *b_evidence = texture_average.evidence(kSurfaceId);
    CHECK(b_evidence != nullptr, "B 组证据仓应存在");
    const RawVisualObservation *reference_obs = nullptr;
    for (const RawVisualObservation &obs : b_evidence->visual_observations) if (obs.keyframe_id == b_posterior->appearance_reference_keyframe) reference_obs = &obs;
    CHECK(reference_obs != nullptr, "应能定位 B 组纹理平均参考视角");
    double appearance_mae = 0.0;
    for (int py = 0; py < 8; ++py) for (int px = 0; px < 8; ++px) {
        const double expected = reference_sample_texture(*reference_obs, py, px);
        appearance_mae += std::abs(static_cast<double>(b_posterior->appearance_patch[static_cast<size_t>(py) * 8 + px]) - expected);
    }
    CHECK_LT(appearance_mae / 64.0, 3.0, "B 组曝光补偿纹理平均应恢复真值灰度（远小于未补偿曝光偏差）");
}

// 测试⑥：evaluate_heldout_visual 的匹配/未匹配语义、曝光补偿与 B 组纹理平均重投影。
void check_heldout_visual_semantics() {
    MultiviewRefinerConfig config; config.max_plane_thickness_m = 0.15;
    const std::vector<ObservationFrameRecord> frames = make_clean_wall_frames();
    MultiviewSurfaceRefiner lidar_only(MultiviewRefinementMode::LidarGeometryOnly, config);
    MultiviewSurfaceRefiner texture_average(MultiviewRefinementMode::LidarPlusTextureAverage, config);
    ingest_frames(lidar_only, frames, "留出评测 A 组");
    ingest_frames(texture_average, frames, "留出评测 B 组");
    // 目标帧与最新参考帧（第 3 帧）相差整数像素平移，重投影应精确复现带限纹理。
    const Eigen::Isometry3d target_pose = pose_wc(0.4, 0.2, 4.0);
    const ObservationFrameRecord target_plain = make_wall_frame(90, 90, target_pose, target_pose, {}, kAnchor);
    const ObservationFrameRecord target_exposed = make_wall_frame(91, 91, target_pose, target_pose, {}, kAnchor, 1.2, 6.0);
    const VisualPrediction before_refine = lidar_only.evaluate_heldout_visual(kSurfaceId, kVisualPointId, target_plain.heldout_gray_image, target_plain.T_C_W, kFx, kFy, kCx, kCy, 1.0, 0.0);
    CHECK(!before_refine.matched && before_refine.sample_count == 0, "未生成后验前留出视觉探针应不匹配");
    const RefinementResult a_result = lidar_only.refine_surface(kSurfaceId);
    CHECK(a_result.status == "lidar_geometry_only", "A 组应生成激光几何后验");
    const VisualPrediction plain_match = lidar_only.evaluate_heldout_visual(kSurfaceId, kVisualPointId, target_plain.heldout_gray_image, target_plain.T_C_W, kFx, kFy, kCx, kCy, 1.0, 0.0);
    CHECK(plain_match.matched && plain_match.sample_count == 64 && plain_match.historical_views == 1, "A 组留出视觉探针应匹配完整 8x8 块并记录 1 个历史视角");
    CHECK_NEAR(plain_match.photometric_rmse, 0.0, 1e-3, "A 组同曝光整数像素平移重投影 RMSE 应接近 0");
    CHECK_GT(plain_match.zncc, 0.999, "A 组留出视觉 ZNCC 应接近 1");
    CHECK_LT(plain_match.nis, 1e-6, "A 组留出视觉 NIS 应接近 0");
    const VisualPrediction exposed_match = lidar_only.evaluate_heldout_visual(kSurfaceId, kVisualPointId, target_exposed.heldout_gray_image, target_exposed.T_C_W, kFx, kFy, kCx, kCy, 1.2, 6.0);
    CHECK(exposed_match.matched && exposed_match.sample_count == 64, "不同曝光目标图应仍可匹配");
    CHECK_NEAR(exposed_match.photometric_rmse, 0.0, 1e-3, "曝光补偿后 A 组重投影 RMSE 应接近 0");
    CHECK_GT(exposed_match.zncc, 0.999, "曝光补偿后 A 组留出视觉 ZNCC 应接近 1");
    const VisualPrediction wrong_track = lidar_only.evaluate_heldout_visual(kSurfaceId, kVisualPointId + 1, target_plain.heldout_gray_image, target_plain.T_C_W, kFx, kFy, kCx, kCy, 1.0, 0.0);
    CHECK(!wrong_track.matched && wrong_track.sample_count == 0 && wrong_track.photometric_rmse == 0.0 && wrong_track.zncc == 0.0 &&
              wrong_track.nis == 0.0 && wrong_track.historical_views == 0, "未知视觉轨迹应返回全零未匹配结果");
    CHECK(!lidar_only.evaluate_heldout_visual(kSurfaceId + 100, kVisualPointId, target_plain.heldout_gray_image, target_plain.T_C_W, kFx, kFy, kCx, kCy, 1.0, 0.0).matched, "未知表面应返回未匹配");
    const GrayImageView empty_image;
    CHECK(!lidar_only.evaluate_heldout_visual(kSurfaceId, kVisualPointId, empty_image, target_plain.T_C_W, kFx, kFy, kCx, kCy, 1.0, 0.0).matched, "无效目标图像应返回未匹配");
    Eigen::Isometry3d behind_plane = target_pose; behind_plane.translation().z() = -1.0;
    CHECK(!lidar_only.evaluate_heldout_visual(kSurfaceId, kVisualPointId, target_plain.heldout_gray_image, behind_plane.inverse(), kFx, kFy, kCx, kCy, 1.0, 0.0).matched, "目标相机位于平面背面时应返回未匹配");
    const Eigen::Isometry3d far_pose = pose_wc(20.0, 0.0, 4.0);
    const ObservationFrameRecord far_target = make_wall_frame(92, 92, far_pose, far_pose, {}, kAnchor);
    CHECK(!lidar_only.evaluate_heldout_visual(kSurfaceId, kVisualPointId, far_target.heldout_gray_image, far_target.T_C_W, kFx, kFy, kCx, kCy, 1.0, 0.0).matched, "目标锚点投影出界时应返回未匹配");
    const RefinementResult b_result = texture_average.refine_surface(kSurfaceId);
    CHECK(b_result.status == "lidar_texture_average", "B 组应生成纹理平均后验");
    const VisualPrediction b_plain = texture_average.evaluate_heldout_visual(kSurfaceId, kVisualPointId, target_plain.heldout_gray_image, target_plain.T_C_W, kFx, kFy, kCx, kCy, 1.0, 0.0);
    CHECK(b_plain.matched && b_plain.sample_count == 64 && b_plain.historical_views == 3, "B 组留出视觉探针应匹配并记录全部 3 个历史视角");
    CHECK_NEAR(b_plain.photometric_rmse, 0.0, 1e-3, "B 组纹理平均重投影 RMSE 应接近 0");
    CHECK_GT(b_plain.zncc, 0.999, "B 组留出视觉 ZNCC 应接近 1");
    CHECK_LT(b_plain.nis, 1e-6, "B 组留出视觉 NIS 应接近 0");
    const VisualPrediction b_exposed = texture_average.evaluate_heldout_visual(kSurfaceId, kVisualPointId, target_exposed.heldout_gray_image, target_exposed.T_C_W, kFx, kFy, kCx, kCy, 1.2, 6.0);
    CHECK(b_exposed.matched && b_exposed.sample_count == 64 && b_exposed.historical_views == 3, "B 组不同曝光目标图应匹配并记录 3 个历史视角");
    CHECK_NEAR(b_exposed.photometric_rmse, 0.0, 1e-3, "B 组曝光补偿重投影 RMSE 应接近 0");
    CHECK_GT(b_exposed.zncc, 0.999, "B 组曝光补偿留出视觉 ZNCC 应接近 1");
}

// 四组连续优化两次，检查每个原始视觉对象及其堆上的像素缓冲区，覆盖辅助视角。
void check_all_observations_readonly() {
    const auto scene = make_d_group_scene();
    for (const auto mode : {MultiviewRefinementMode::LidarGeometryOnly,
                            MultiviewRefinementMode::LidarPlusTextureAverage,
                            MultiviewRefinementMode::JointLidarVisualFixedPose,
                            MultiviewRefinementMode::JointLidarVisualLocalPose}) {
        MultiviewSurfaceRefiner refiner(mode);
        ingest_frames(refiner, scene.frames, "全视角原始证据");
        const auto lidar = snapshot_raw_lidar(refiner);
        const auto snapshot = [&]() {
            std::vector<std::vector<unsigned char>> bytes;
            const auto &ev = *refiner.evidence(kSurfaceId);
            bytes.push_back(copy_bytes(&ev.raw_total_moment_W, sizeof(Moment10d)));
            for (const auto &o : ev.visual_observations) {
                bytes.push_back(copy_bytes(&o, sizeof(o)));
                bytes.push_back(copy_bytes(o.reference_patch.data(), o.reference_patch.size() * sizeof(float)));
                bytes.push_back(copy_bytes(o.roi.intensities.data(), o.roi.intensities.size() * sizeof(float)));
            }
            for (const auto &frame : scene.frames) {
                const auto &patch = frame.visual_patches.front();
                bytes.push_back(copy_bytes(&patch, sizeof(patch)));
                bytes.push_back(copy_bytes(patch.ref_patch.data(), patch.ref_patch.size() * sizeof(float)));
            }
            return bytes;
        };
        const auto before = snapshot();
        for (int pass = 0; pass < 2; ++pass) {
            CHECK(refiner.refine_all_surfaces() == 1, "只有一面墙");
            CHECK(snapshot() == before, "任一原始视觉块、位姿、曝光、ROI 或总矩被改写");
            check_raw_lidar_unchanged(refiner, lidar, "四组重算后");
        }
        const auto post = refiner.posterior(kSurfaceId).value();
        if (mode == MultiviewRefinementMode::JointLidarVisualLocalPose) {
            CHECK(post.accepted && post.marginal_plane.has_value(), "局部联合后验应发布边缘信息");
            CHECK(post.marginal_plane->information.llt().info() == Eigen::Success, "局部边缘信息应正定");
            for (const auto &[key, T] : post.local_pose_corrections) {
                const auto raw = refiner.raw_lidar_observation(kSurfaceId, key)->moment_W.homogeneous();
                const Eigen::Matrix4d expected = T.matrix() * raw * T.matrix().transpose();
                CHECK(post.corrected_moments.at(key).homogeneous().isApprox(expected, 1e-12),
                      "D 组有效矩不等于 T C Tᵀ");
            }
        } else {
            CHECK(post.local_pose_corrections.empty() && post.corrected_moments.empty(),
                  "仅 D 组可发布局部位姿与重合成矩");
        }
    }
}

// 未准入扫描可以有视觉重访，不能增加激光证据。视觉队列滚动后长度不变但参考帧必须更新。
void check_admission_and_visual_eviction() {
    MultiviewRefinerConfig cfg;
    cfg.max_visual_observations_per_surface = 2;
    MultiviewSurfaceRefiner refiner(MultiviewRefinementMode::LidarPlusTextureAverage, cfg);
    auto frames = make_clean_wall_frames();
    frames[1].map_lidar_admitted = false;
    frames[2].map_lidar_admitted = false;
    for (auto &frame : frames) {
        (void)refiner.ingest_frame(frame, frame.T_W_I, frame.T_C_W);
        (void)refiner.refine_surface(kSurfaceId);
    }
    const auto &ev = *refiner.evidence(kSurfaceId);
    CHECK(ev.observation_count == 3 && ev.lidar_by_keyframe.size() == 1, "视觉与激光准入必须独立");
    CHECK(ev.raw_total_moment_W.N == 49 && ev.lidar_by_keyframe.count(1), "未准入点不得进入正几何");
    CHECK(refiner.posterior(kSurfaceId)->appearance_reference_keyframe == 2, "滚动队列不得复用旧纹理");
    auto &probe = frames.back();
    probe.visual_patches.clear();
    CHECK(refiner.ingest_frame(probe, probe.T_W_I, probe.T_C_W).empty(), "纯留出探针不得触发优化");
    CHECK(ev.observation_count == 3, "纯探针不得增加入账次数");
}

// C 固定位姿点估计应与相机先验无关，放宽先验会降低边缘信息。
void check_fixed_pose_marginal() {
    const auto scene = make_c_group_scene(5);
    auto solve = [&](double sigma) {
        MultiviewRefinerConfig cfg;
        cfg.pose_prior_rotation_sigma_rad = cfg.pose_prior_translation_sigma_m = sigma;
        MultiviewSurfaceRefiner refiner(MultiviewRefinementMode::JointLidarVisualFixedPose, cfg);
        ingest_frames(refiner, scene.frames, "C 组位姿先验");
        CHECK(refiner.refine_surface(kSurfaceId).accepted, "C 组应接受更新");
        return refiner.posterior(kSurfaceId).value();
    };
    const auto strong = solve(0.002), weak = solve(0.2);
    check_geometry_equal(strong.geometry, weak.geometry, 1e-12, "固定相机条件估计");
    CHECK(strong.marginal_plane && weak.marginal_plane, "缺少边缘法方程");
    const Eigen::Matrix3d loss = strong.marginal_plane->information - weak.marginal_plane->information;
    CHECK(loss.isApprox(loss.transpose(), 1e-9), "边缘信息差必须对称");
    CHECK_GT(loss.trace(), 0.0, "位姿不确定度应消减视觉贡献");
    CHECK_GE(Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(loss).eigenvalues().minCoeff(), -1e-10,
             "弱化先验不得在任意方向增加边缘信息");
}

} // 匿名命名空间

int main() {
    const std::vector<std::pair<std::string, void (*)()>> tests{
        {"四组逐视角证据只读与合同变换", check_all_observations_readonly},
        {"激光准入与视觉滚动窗口", check_admission_and_visual_eviction},
        {"固定相机条件解与边缘信息", check_fixed_pose_marginal},
        {"原始证据字节级只读与 D 组修正记录", check_raw_evidence_byte_readonly},
        {"纯旋转零视差拒绝虚妄几何修正", check_pure_rotation_zero_parallax},
        {"C 组法向误差随重访视角单调下降", check_c_group_normal_error_monotonic},
        {"D 组位姿漂移下重投影与留出几何显著降低", check_d_group_drift_and_local_pose_correction},
        {"Moment10d 变换与 A/B 组几何和纹理平均", check_moment_algebra_and_lidar_modes},
        {"留出视觉探针匹配与未匹配语义", check_heldout_visual_semantics},
    };
    size_t failed = 0;
    for (const auto &[name, function] : tests) {
        try {
            function();
            std::cout << "[PASS] " << name << "\n";
        } catch (const std::exception &error) {
            ++failed;
            std::cerr << "[FAIL] " << name << "：" << error.what() << "\n";
        }
    }
    if (failed > 0) {
        std::cerr << "多视角表面优化单测失败：" << failed << "/" << tests.size() << "\n";
        return 1;
    }
    std::cout << "多视角表面优化全部 " << tests.size() << " 项检查通过\n";
    return 0;
}
