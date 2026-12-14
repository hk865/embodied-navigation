#include "embodied_navigation/unified_map_core/gaussian_surface_map.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"
#include "embodied_navigation/unified_map_core/surface_observation.hpp"

#include "test_surface_observation_test_support.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace embodied_navigation::unified_map;
namespace {
using Vec = Eigen::Vector3d;
using Vec2 = Eigen::Vector2d;
// 合成基准相机参数：图像中心 2x2 像素覆盖光轴附近射线，对像素中心两种约定均稳健。
constexpr int kImageWidth = 64, kImageHeight = 64, kCenterPixel = kImageWidth / 2 - 1;
constexpr double kFx = 100.0, kFy = 100.0, kCx = 31.5, kCy = 31.5;
// 合成基准语义一致率下限：多视角融合后的表面与像素 Top-1 一致率均须达到该阈值。
constexpr double kSurfaceTop1AgreementThresholdPct = 80.0;
constexpr double kPixelTop1AgreementThresholdPct = 80.0;

std::string format_double(double value, int precision = 4) {
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(precision) << value;
    return stream.str();
}
using umc_test::require;
using umc_test::require_near;
using umc_test::require_throws;
double sigmoid(double value) { return 1.0 / (1.0 + std::exp(-value)); }

// 关键帧位姿按序号生成微小旋转与平移，用于验证世界系二阶矩聚合确实使用关键帧位姿。
Eigen::Isometry3d make_pose(size_t index) {
    const double step = static_cast<double>(index) + 1.0;
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear() = Eigen::AngleAxisd(0.04 * step, Vec::UnitZ()).toRotationMatrix();
    pose.translation() = Vec(0.01 * step, -0.005 * step, 0.003 * step);
    return pose;
}
std::vector<Eigen::Isometry3d> pose_sequence(size_t count) {
    std::vector<Eigen::Isometry3d> poses;
    for (size_t i = 0; i < count; ++i) poses.push_back(make_pose(i));
    return poses;
}
std::unordered_map<uint64_t, Eigen::Isometry3d> pose_map(const std::vector<Eigen::Isometry3d> &poses) {
    std::unordered_map<uint64_t, Eigen::Isometry3d> out;
    for (size_t i = 0; i < poses.size(); ++i) out.emplace(static_cast<uint64_t>(i) + 1, poses[i]);
    return out;
}

// 平面表面夹具：中心、右手正交切平面基 (u, v, normal = u x v)、点阵间距与视觉块灰度。
struct SurfaceSpec {
    Vec center = Vec::Zero(), u_axis = Vec::UnitX(), v_axis = Vec::UnitY(), normal = Vec::UnitZ();
    double spacing_u = 0.08, spacing_v = 0.08;
    int half_count = 3;
    float intensity = 128.0F;
};
SurfaceSpec make_surface(const Vec &center, const Vec &u_axis, const Vec &v_axis, double spacing_u,
                         double spacing_v, float intensity) {
    SurfaceSpec spec;
    spec.center = center;
    spec.u_axis = u_axis.normalized();
    spec.v_axis = v_axis.normalized();
    spec.normal = spec.u_axis.cross(spec.v_axis).normalized();
    spec.spacing_u = spacing_u; spec.spacing_v = spacing_v; spec.intensity = intensity;
    return spec;
}
uint64_t surface_id_of(const SurfaceSpec &spec) {
    return encode_surface_id_from_point(spec.center, 0.5, 0);
}
// 7x7 网格点阵在 u/v 方向标准差恰为 2*spacing，可与集群特征值直接对照。
std::vector<Vec> grid_points(const SurfaceSpec &spec) {
    std::vector<Vec> points;
    for (int iy = -spec.half_count; iy <= spec.half_count; ++iy) {
        for (int ix = -spec.half_count; ix <= spec.half_count; ++ix) {
            points.push_back(spec.center + (spec.spacing_u * ix) * spec.u_axis + (spec.spacing_v * iy) * spec.v_axis);
        }
    }
    return points;
}
ObservationFrameRecord make_empty_frame(uint64_t keyframe_id, int64_t stamp_ns,
                                        const Eigen::Isometry3d &T_W_I) {
    ObservationFrameRecord frame;
    frame.scan_seq = keyframe_id;
    frame.keyframe_id = keyframe_id;
    frame.stamp_ns = stamp_ns;
    frame.T_W_I = T_W_I;
    frame.T_C_W = Eigen::Isometry3d::Identity();
    frame.fx = kFx; frame.fy = kFy; frame.cx = kCx; frame.cy = kCy;
    frame.has_camera = true; frame.map_lidar_admitted = true; frame.calibration_revision = 1;
    frame.exposure_a = 1.0; frame.exposure_b = 0.0;
    frame.heldout_gray_image.width = kImageWidth;
    frame.heldout_gray_image.height = kImageHeight;
    frame.heldout_gray_image.intensities.assign(static_cast<size_t>(kImageWidth) * kImageHeight, 128.0F);
    return frame;
}
void push_lidar(ObservationFrameRecord &frame, uint64_t surface_id, const Vec &point_W,
                const Eigen::Isometry3d &T_I_W) {
    ObservationFrameRecord::LidarPointObs observation;
    observation.surface_id = surface_id;
    observation.point_I = T_I_W * point_W;
    observation.point_W = point_W;
    observation.is_static = true;
    frame.lidar_points.push_back(observation);
}
// 把单个平面表面的 LiDAR 点（世界系铺点、局部系入账）与曝光归一化视觉块加入观测帧。
void add_surface_to_frame(ObservationFrameRecord &frame, const SurfaceSpec &spec,
                          const Eigen::Isometry3d &T_W_I, size_t surface_index) {
    const uint64_t surface_id = surface_id_of(spec);
    const Eigen::Isometry3d T_I_W = T_W_I.inverse();
    for (const Vec &point_W : grid_points(spec)) push_lidar(frame, surface_id, point_W, T_I_W);
    // 视觉块相机沿表面法向距中心 1m 正对表面，使 uv 中心射线反投影命中表面质心。
    Eigen::Matrix3d R_W_C;
    R_W_C.col(0) = spec.u_axis;
    R_W_C.col(1) = spec.v_axis;
    R_W_C.col(2) = spec.normal;
    const Vec camera_W = spec.center - spec.normal;
    VisualPatchObservation patch;
    patch.surface_id = surface_id;
    patch.visual_point_id = frame.keyframe_id * 1000 + surface_index + 1;
    patch.keyframe_id = frame.keyframe_id; patch.stamp_ns = frame.stamp_ns;
    patch.point_W = spec.center; patch.normal_W = spec.normal;
    patch.uv_px = Vec2(kCx, kCy); patch.fx = kFx; patch.fy = kFy; patch.cx = kCx; patch.cy = kCy;
    patch.T_C_W.linear() = R_W_C.transpose();
    patch.T_C_W.translation() = -R_W_C.transpose() * camera_W;
    patch.exposure_a = 1.0; patch.exposure_b = 0.0; patch.zncc_score = 0.9; patch.patch_side = 8;
    patch.ref_patch.assign(static_cast<size_t>(patch.patch_side) * patch.patch_side, spec.intensity);
    frame.visual_patches.push_back(patch);
    frame.heldout_gray_image.intensities.assign(static_cast<size_t>(kImageWidth) * kImageHeight, spec.intensity);
}
// 共线退化点簇：第二特征值不足，不应生成有效平面。
void add_collinear_surface(ObservationFrameRecord &frame, const SurfaceSpec &spec,
                           const Eigen::Isometry3d &T_W_I) {
    const Eigen::Isometry3d T_I_W = T_W_I.inverse();
    for (int i = -2; i <= 2; ++i) {
        push_lidar(frame, surface_id_of(spec), spec.center + Vec(0.1 * i, 0.0, 0.0), T_I_W);
    }
}
// 超厚点簇：沿法向交替偏移 0.15 m，超过 max_plane_thickness_m 应标记 needs_split。
void add_thick_surface(ObservationFrameRecord &frame, const SurfaceSpec &spec,
                       const Eigen::Isometry3d &T_W_I) {
    const Eigen::Isometry3d T_I_W = T_W_I.inverse();
    const std::vector<Vec> base_points = grid_points(spec);
    for (size_t i = 0; i < base_points.size(); ++i) {
        push_lidar(frame, surface_id_of(spec),
                   base_points[i] + Vec(0.0, 0.0, (i % 2 == 0) ? 0.15 : -0.15), T_I_W);
    }
}
SurfaceLedgerConfig ledger_config() {
    SurfaceLedgerConfig config;
    // 关闭时间跨度门槛并用 3 帧命中，使有效表面在夹具内进入 Verified。
    config.map_config.verify_span_ns = 0;
    config.map_config.verify_min_hits = 3;
    config.map_config.active_min_hits = 2;
    return config;
}
void ingest_spec_frames(UnifiedSurfaceLedger &ledger, const std::vector<SurfaceSpec> &specs,
                        const std::vector<Eigen::Isometry3d> &poses) {
    for (size_t i = 0; i < poses.size(); ++i) {
        const uint64_t kf = static_cast<uint64_t>(i) + 1;
        ObservationFrameRecord frame = make_empty_frame(kf, static_cast<int64_t>(kf) * 1'000'000, poses[i]);
        for (size_t s = 0; s < specs.size(); ++s) add_surface_to_frame(frame, specs[s], poses[i], s);
        require(ledger.ingest_observation_frame(frame), "测试观测帧未被台账采纳");
    }
}
GaussianSurface *find_gaussian(GaussianSurfaceMap &map, uint64_t surface_id) {
    for (GaussianSurface &gaussian : map.mutable_gaussians()) {
        if (gaussian.surface_id == surface_id) return &gaussian;
    }
    return nullptr;
}

// 断言单条高斯的协方差对称正定、旋转正交右手、与 R·diag(s1²,s2²,ε²)·Rᵀ 一致且满足扁平约束。
void check_covariance_and_flatness(const GaussianSurface &gaussian, const GaussianMapConfig &config,
                                   const std::string &tag) {
    const Eigen::Matrix3d &cov = gaussian.covariance;
    require(cov.allFinite(), tag + " 协方差含非有限值");
    require((cov - cov.transpose()).norm() <= 1e-10, tag + " 协方差非对称");
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov);
    require(solver.info() == Eigen::Success, tag + " 协方差特征分解失败");
    require(solver.eigenvalues().minCoeff() > 0.0, tag + " 协方差非正定（存在非正特征值）");
    require(cov.determinant() > 0.0, tag + " 协方差行列式非正");
    const Eigen::Matrix3d R = gaussian.rotation;
    require((R.transpose() * R - Eigen::Matrix3d::Identity()).norm() <= 1e-8, tag + " R 非正交");
    require_near(R.determinant(), 1.0, 1e-8, tag + " R 行列式不为 +1");
    const Eigen::Vector3d expected_diag(gaussian.s1 * gaussian.s1, gaussian.s2 * gaussian.s2,
                                        gaussian.epsilon * gaussian.epsilon);
    const Eigen::Matrix3d expected_cov = R * expected_diag.asDiagonal() * R.transpose();
    require((cov - expected_cov).norm() <= 1e-9 * std::max(1.0, expected_cov.norm()),
            tag + " 协方差未按 R·diag(s1²,s2²,ε²)·Rᵀ 构造");
    require((gaussian.axis_u_W - R.col(0)).norm() <= 1e-8 &&
                (gaussian.axis_v_W - R.col(1)).norm() <= 1e-8 &&
                (gaussian.normal_W - R.col(2)).norm() <= 1e-8,
            tag + " u/v/n 轴字段与旋转矩阵列不一致");
    require(gaussian.s1 >= config.s_min_m - 1e-9 && gaussian.s1 <= config.s_max_m + 1e-9,
            tag + " s1 超出 [s_min, s_max]");
    require(gaussian.s2 >= config.s_min_m - 1e-9 && gaussian.s2 <= config.s_max_m + 1e-9,
            tag + " s2 超出 [s_min, s_max]");
    require(gaussian.s1 >= gaussian.s2 - 1e-9, tag + " 切向半轴未按 s1 >= s2 排序");
    const double min_scale = std::min(gaussian.s1, gaussian.s2);
    require(gaussian.epsilon <= config.epsilon_flatness_ratio * min_scale + 1e-9,
            tag + " 法向厚度超过 epsilon_flatness_ratio * min(s1, s2)");
    require(gaussian.epsilon <= 0.1 * min_scale + 1e-9, tag + " 法向厚度未远小于切向半轴");
    require(gaussian.alpha > 0.0 && gaussian.alpha < 1.0, tag + " 不透明度不在 (0,1)");
}

// 一、协方差正定与扁平性：合成观测帧 → 台账 + 关键帧位姿 → 高斯表；同时验证排除无效/争议/归档表面。
void check_covariance_positive_definite_and_flatness() {
    const Vec ex(1.0, 0.0, 0.0), ey(0.0, 1.0, 0.0), ez(0.0, 0.0, 1.0);
    const SurfaceSpec horizontal = make_surface(Vec(0.25, 0.25, 0.25), ex, ey, 0.07, 0.04, 196.0F);
    const SurfaceSpec tilted = make_surface(Vec(0.25, 0.25, 1.25), Vec(1.0, -1.0, 0.0), Vec(1.0, 1.0, -2.0),
                                            0.08, 0.05, 110.0F);
    const SurfaceSpec vertical = make_surface(Vec(1.25, 0.25, 0.25), ey, ez, 0.07, 0.04, 64.0F);
    // 应被 build_from_ledger 排除的类别：争议、二次穿空归档、显式退役、共线退化、超厚需分裂。
    const SurfaceSpec disputed = make_surface(Vec(0.25, 1.25, 0.25), ex, ey, 0.08, 0.08, 150.0F);
    const SurfaceSpec archived_by_ray = make_surface(Vec(0.25, 2.25, 0.25), ex, ey, 0.08, 0.08, 150.0F);
    const SurfaceSpec explicit_retired = make_surface(Vec(0.25, 1.75, 0.25), ex, ey, 0.08, 0.08, 150.0F);
    const SurfaceSpec degenerate = make_surface(Vec(1.25, 1.25, 0.25), ex, ey, 0.08, 0.08, 150.0F);
    const SurfaceSpec thick = make_surface(Vec(1.25, 2.25, 0.25), ex, ey, 0.08, 0.08, 150.0F);
    UnifiedSurfaceLedger ledger(ledger_config());
    const std::vector<Eigen::Isometry3d> poses = pose_sequence(3);
    for (size_t i = 0; i < poses.size(); ++i) {
        const uint64_t kf = static_cast<uint64_t>(i) + 1;
        ObservationFrameRecord frame = make_empty_frame(kf, static_cast<int64_t>(kf) * 1'000'000, poses[i]);
        for (const SurfaceSpec *spec : {&horizontal, &tilted, &vertical, &disputed, &archived_by_ray,
                                        &explicit_retired}) {
            add_surface_to_frame(frame, *spec, poses[i], 0);
        }
        add_thick_surface(frame, thick, poses[i]);
        add_collinear_surface(frame, degenerate, poses[i]);
        require(ledger.ingest_observation_frame(frame), "协方差夹具观测帧未被台账采纳");
    }
    const auto add_clear_ray = [](ObservationFrameRecord &frame, uint64_t surface_id, double y) {
        RawRayEvidence ray;
        ray.keyframe_id = frame.keyframe_id; ray.surface_id = surface_id; ray.stamp_ns = frame.stamp_ns;
        ray.origin_I = Vec(0.25, y, -2.0); ray.hit_point_I = Vec(0.25, y, 4.0);
        ray.is_hit = false; ray.pose_valid = true; ray.extrinsic_valid = true; ray.in_fov = true;
        ray.calibration_revision = 1;
        frame.rays.push_back(ray);
    };
    // 第四帧：disputed 与 archived_by_ray 首次穿空进入 Disputed，同时显式退役 explicit_retired。
    ObservationFrameRecord clear4 = make_empty_frame(4, 4'000'000, Eigen::Isometry3d::Identity());
    clear4.map_lidar_admitted = false;
    add_clear_ray(clear4, surface_id_of(disputed), 1.25);
    add_clear_ray(clear4, surface_id_of(archived_by_ray), 2.25);
    clear4.retired_surface_ids = {surface_id_of(explicit_retired)};
    require(ledger.ingest_observation_frame(clear4), "争议与显式退役触发帧未被台账采纳");
    // 第五帧：archived_by_ray 第二次穿空进入 Archived。
    ObservationFrameRecord clear5 = make_empty_frame(5, 5'000'000, Eigen::Isometry3d::Identity());
    clear5.map_lidar_admitted = false;
    add_clear_ray(clear5, surface_id_of(archived_by_ray), 2.25);
    require(ledger.ingest_observation_frame(clear5), "二次穿空归档触发帧未被台账采纳");

    FusedSurfaceEstimate estimate;
    require(ledger.lookup_surface(surface_id_of(horizontal), estimate) && estimate.state == LifecycleState::Verified,
            "有效水平表面未在 3 帧后晋升 Verified");
    require(ledger.lookup_surface(surface_id_of(disputed), estimate) && estimate.state == LifecycleState::Disputed,
            "单次穿空未使争议表面进入 Disputed");
    require(ledger.lookup_surface(surface_id_of(archived_by_ray), estimate) &&
                estimate.state == LifecycleState::Archived,
            "二次穿空未使表面进入 Archived");
    require(ledger.lookup_surface(surface_id_of(explicit_retired), estimate) && estimate.state == LifecycleState::Archived,
            "显式退役未使台账有效状态为 Archived");
    require(ledger.map().get_surface(surface_id_of(explicit_retired))->state == LifecycleState::Verified,
            "显式退役表面在底层地图应仍为 Verified（由台账有效态覆盖）");
    require(ledger.lookup_surface(surface_id_of(degenerate), estimate) && !estimate.plane_valid,
            "共线点簇不应具有有效平面几何");
    require(ledger.lookup_surface(surface_id_of(thick), estimate) && estimate.needs_split && estimate.plane_valid,
            "超厚点簇应标记 needs_split 且平面几何有效");
    require(ledger.map().list_surfaces().size() == 8, "台账 list_surfaces 应返回全部八个表面（非空校验失败）");

    std::unordered_map<uint64_t, Eigen::Isometry3d> poses_W_I = pose_map(poses);
    poses_W_I.emplace(4, Eigen::Isometry3d::Identity());
    poses_W_I.emplace(5, Eigen::Isometry3d::Identity());
    GaussianMapConfig config;
    GaussianSurfaceMap map(config);
    const size_t built = map.build_from_ledger(ledger, poses_W_I);
    require(built == 3 && map.size() == 3,
            "build_from_ledger 未仅纳入三个有效表面（争议/归档/显式退役/退化/超厚未正确排除）");
    require(map.memory_bytes() > 0, "高斯表内存估算应为正");
    const std::unordered_set<uint64_t> expected_ids = {surface_id_of(horizontal), surface_id_of(tilted), surface_id_of(vertical)};
    std::unordered_set<uint64_t> built_ids;
    for (const GaussianSurface &gaussian : map.gaussians()) built_ids.insert(gaussian.surface_id);
    require(built_ids == expected_ids, "build_from_ledger 纳入的表面编号集合错误");
    std::unordered_map<uint64_t, const SurfaceSpec *> spec_by_id;
    for (const SurfaceSpec *spec : {&horizontal, &tilted, &vertical}) spec_by_id.emplace(surface_id_of(*spec), spec);
    for (const GaussianSurface &gaussian : map.gaussians()) {
        const SurfaceSpec &spec = *spec_by_id.at(gaussian.surface_id);
        const std::string tag = "高斯(" + std::to_string(gaussian.surface_id) + ")";
        check_covariance_and_flatness(gaussian, config, tag);
        // 7x7 网格点簇在 u/v 方向标准差为 2*spacing，验证半轴确由局部几何二阶矩导出。
        require_near(gaussian.s1, 2.0 * spec.spacing_u, 0.01, tag + " 第一切向半轴未由点簇特征值导出");
        require_near(gaussian.s2, 2.0 * spec.spacing_v, 0.01, tag + " 第二切向半轴未由点簇特征值导出");
        require(gaussian.s1 > gaussian.s2, tag + " 各向异性平面应满足 s1 > s2");
        require((gaussian.center_W - spec.center).norm() <= 1e-5, tag + " 世界系中心未正确聚合关键帧位姿");
        require_near(gaussian.offset_m, 0.0, 1e-9, tag + " 初始法向偏移应为零");
        require((gaussian.plane_center() - spec.center).norm() <= 1e-5, tag + " plane_center 与初始中心不一致");
        require(std::abs(gaussian.normal_W.dot(spec.normal)) >= 1.0 - 1e-6, tag + " 法向与平面几何不一致");
        require(std::abs(gaussian.axis_u_W.dot(spec.u_axis)) >= 1.0 - 1e-6, tag + " 主轴 u 未对齐最大方差方向");
        require(std::abs(gaussian.axis_v_W.dot(spec.v_axis)) >= 1.0 - 1e-6, tag + " 主轴 v 未对齐次大方差方向");
        require(gaussian.has_texture, tag + " 视觉块未生成规范纹理");
        require_near(gaussian.base_color, spec.intensity, 1.5, tag + " 基色未按曝光归一化视觉块初始化");
        for (size_t i = 0; i < gaussian.texture.size(); ++i) {
            require_near(gaussian.texture[i], spec.intensity, 1.5, tag + " 规范纹理纹素初始化错误");
        }
        require(ledger.lookup_surface(gaussian.surface_id, estimate), tag + " 台账表面查询失败");
        require_near(gaussian.alpha, sigmoid(estimate.occupancy_log_odds), 1e-6,
                     tag + " 不透明度不等于 sigmoid(occupancy_log_odds)");
        require(gaussian.patch_count >= 1 && gaussian.revisit_coverage == 0 && !gaussian.semantic_valid,
                tag + " 初始补丁/重访/语义状态错误");
    }
}

struct CenterSample {
    double intensity = 0.0, depth = 0.0, coverage = 0.0;
};
// 取图像中心 2x2 像素均值，避免渲染器像素中心约定差异影响遮挡顺序判定。
CenterSample sample_center(const GaussianRenderResult &result) {
    CenterSample sample;
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            const size_t index = static_cast<size_t>((kCenterPixel + dy) * kImageWidth + (kCenterPixel + dx));
            require(result.depth[index] > 0.0, "中心像素未命中任何高斯表面");
            sample.intensity += static_cast<double>(result.intensity[index]);
            sample.depth += static_cast<double>(result.depth[index]);
            sample.coverage += static_cast<double>(result.coverage[index]);
        }
    }
    sample.intensity /= 4.0;
    sample.depth /= 4.0;
    sample.coverage /= 4.0;
    return sample;
}

// 二、Alpha-Compositing 遮挡顺序：前景（z=2，亮）与背景（z=4，暗）平行平面，降低前景 α 后景贡献增大。
void check_alpha_compositing_occlusion_order() {
    const Vec ex(1.0, 0.0, 0.0), ey(0.0, 1.0, 0.0);
    const SurfaceSpec front = make_surface(Vec(0.0, 0.0, 2.0), ex, ey, 0.05, 0.05, 200.0F);
    const SurfaceSpec back = make_surface(Vec(0.0, 0.0, 4.0), ex, ey, 0.05, 0.05, 50.0F);
    UnifiedSurfaceLedger ledger(ledger_config());
    const std::vector<Eigen::Isometry3d> poses = pose_sequence(3);
    ingest_spec_frames(ledger, std::vector<SurfaceSpec>{front, back}, poses);
    GaussianSurfaceMap map;
    const size_t built = map.build_from_ledger(ledger, pose_map(poses));
    require(built == 2 && map.size() == 2, "前景/背景平面未构建为两个高斯表面");
    GaussianSurface *front_gaussian = find_gaussian(map, surface_id_of(front));
    GaussianSurface *back_gaussian = find_gaussian(map, surface_id_of(back));
    require(front_gaussian != nullptr && back_gaussian != nullptr, "未能按表面编号定位前景/背景高斯");
    GaussianRenderConfig render_config;
    render_config.hard_surfel = false;
    render_config.num_semantic_classes = 0;
    const Eigen::Isometry3d T_C_W = Eigen::Isometry3d::Identity();
    const size_t pixel_count = static_cast<size_t>(kImageWidth) * kImageHeight;
    // 前景保持 3 帧建立的高不透明度，背景设 0.8 使降低前景 α 后的景深变化清晰可见。
    back_gaussian->alpha = 0.8;
    require(front_gaussian->alpha > 0.8, "3 帧前景不透明度应处于高值");
    GaussianRenderResult high_alpha =
        map.render(render_config, T_C_W, kFx, kFy, kCx, kCy, kImageWidth, kImageHeight);
    require(high_alpha.width == kImageWidth && high_alpha.height == kImageHeight &&
                high_alpha.intensity.size() == pixel_count && high_alpha.depth.size() == pixel_count &&
                high_alpha.coverage.size() == pixel_count,
            "渲染结果尺寸与图像不一致");
    require(high_alpha.hit_pixels > 0 && high_alpha.hit_pixels < pixel_count,
            "平面支撑应仅覆盖部分像素（hit_pixels 越界）");
    const CenterSample high = sample_center(high_alpha);
    require(high.intensity > 175.0 && high.intensity <= 205.0,
            "高前景 α 下中心预测灰度未接近前景纹理: " + format_double(high.intensity));
    require(high.depth > 1.85 && high.depth < 2.35,
            "高前景 α 下预期深度未接近前景深度: " + format_double(high.depth));
    require(high.coverage > 0.9, "高前景 α 下中心覆盖率应接近 1: " + format_double(high.coverage));
    require(high_alpha.depth[0] == 0.0F && high_alpha.coverage[0] == 0.0F, "未命中像素的深度/覆盖率应为 0");
    // 降低前景 α：背景透射权重增大，灰度向背景（暗）移动且预期深度后移。
    front_gaussian->alpha = 0.25;
    GaussianRenderResult low_alpha =
        map.render(render_config, T_C_W, kFx, kFy, kCx, kCy, kImageWidth, kImageHeight);
    const CenterSample low = sample_center(low_alpha);
    require(low.intensity < high.intensity - 40.0 && low.intensity > 60.0 && low.intensity < 140.0,
            "降低前景 α 后中心灰度未向背景纹理移动: high=" + format_double(high.intensity) +
                " low=" + format_double(low.intensity));
    require(low.depth > high.depth + 0.5 && low.depth > 2.8 && low.depth < 3.9,
            "降低前景 α 后预期深度未后移至前后景之间: high=" + format_double(high.depth) +
                " low=" + format_double(low.depth));
    require(low.coverage > 0.5 && low.coverage < high.coverage, "降低前景 α 后中心覆盖率未按透射率下降");
    // 硬边界 Surfel 忽略前景低 α 的透射混合，只取最近命中（前景平面 z=2.0）。
    render_config.hard_surfel = true;
    GaussianRenderResult hard_surfel =
        map.render(render_config, T_C_W, kFx, kFy, kCx, kCy, kImageWidth, kImageHeight);
    const CenterSample hard = sample_center(hard_surfel);
    require(std::abs(hard.depth - 2.0) < 0.1 && low.depth > hard.depth + 0.5,
            "hard_surfel=true 未取最近命中前景深度: hard=" + format_double(hard.depth) +
                " low=" + format_double(low.depth));
    require(hard.intensity > 150.0, "hard_surfel=true 时中心灰度未取前景纹理: " + format_double(hard.intensity));
    require(hard_surfel.depth[0] == 0.0F && hard_surfel.coverage[0] == 0.0F,
            "hard_surfel 未命中像素的深度/覆盖率应为 0");
    std::cout << "  [遮挡顺序] 高α: I=" << format_double(high.intensity, 2) << " D=" << format_double(high.depth, 3)
              << " Cov=" << format_double(high.coverage, 3) << " | 低α: I=" << format_double(low.intensity, 2)
              << " D=" << format_double(low.depth, 3) << " | hard: I=" << format_double(hard.intensity, 2) << " D=" << format_double(hard.depth, 3) << "\n";
}

// 四（直接构造）：带噪声多视角语义证据在 GaussianSurfaceMap 内对数域累积与后验一致性。
void check_semantic_evidence_multiview_fusion() {
    std::array<SurfaceSpec, 4> specs;
    for (int i = 0; i < 4; ++i) {
        specs[static_cast<size_t>(i)] = make_surface(Vec(0.25, 0.25 + 0.5 * i, 0.25), Vec::UnitX(), Vec::UnitY(),
                                                     0.06, 0.06, 96.0F + 24.0F * static_cast<float>(i));
    }
    UnifiedSurfaceLedger ledger(ledger_config());
    const std::vector<Eigen::Isometry3d> poses = pose_sequence(3);
    ingest_spec_frames(ledger, std::vector<SurfaceSpec>(specs.begin(), specs.end()), poses);
    GaussianSurfaceMap map;
    const size_t built = map.build_from_ledger(ledger, pose_map(poses));
    require(built == 4 && map.size() == 4, "语义融合夹具未构建四个高斯表面");
    // 稀疏类别按缺失似然计入历史，非正权重不应增加捕获数。剩余概率属于未知类。
    auto sparse = map;
    const uint64_t sid = surface_id_of(specs.front());
    sparse.apply_frame_semantics({{sid, {0, std::log(0.2f), 1}}, {sid, {1, 0.0f, 0}}});
    require_near(sparse.semantic_posterior(sid)[0], 0.2, 1e-6, "稀疏观测丢失未知类概率");
    sparse.apply_frame_semantics({{sid, {0, std::log(0.1f), 1}}, {sid, {1, std::log(0.9f), 1}}});
    require(sparse.semantic_posterior(sid)[0] > 0.99999, "后出现的类别未计入首帧缺失似然");
    GaussianRenderConfig invalid;
    invalid.num_semantic_classes = kMaxGaussianSemanticClasses + 1;
    require_throws<std::invalid_argument>([&] {
        (void)map.render(invalid, Eigen::Isometry3d::Identity(), 1, 1, 0, 0, 1, 1);
    }, "语义渲染不应读写超出类别数组的槽位");
    // 三个视角的带噪声类别概率：每个视角单独 Top-1 均存在错误，对数域累积后应全部纠正。
    const double probs[3][4][3] = {
        {{0.42, 0.44, 0.14}, {0.46, 0.40, 0.14}, {0.15, 0.46, 0.39}, {0.60, 0.25, 0.15}},
        {{0.44, 0.42, 0.14}, {0.44, 0.41, 0.15}, {0.15, 0.35, 0.50}, {0.55, 0.30, 0.15}},
        {{0.50, 0.35, 0.15}, {0.20, 0.65, 0.15}, {0.40, 0.25, 0.35}, {0.50, 0.35, 0.15}},
    };
    const uint16_t gt_classes[4] = {0, 1, 2, 0};
    for (int view = 0; view < 3; ++view) {
        std::vector<std::pair<uint64_t, SemanticEvidence>> updates;
        for (int s = 0; s < 4; ++s) {
            for (uint16_t c = 0; c < 3; ++c) {
                SemanticEvidence evidence;
                evidence.class_id = c;
                evidence.log_prob = static_cast<float>(std::log(probs[view][s][c]));
                evidence.hits = 1;
                updates.emplace_back(surface_id_of(specs[static_cast<size_t>(s)]), evidence);
            }
        }
        map.apply_frame_semantics(updates);
    }
    size_t fused_correct = 0;
    for (int s = 0; s < 4; ++s) {
        std::array<double, 3> logits{0.0, 0.0, 0.0};
        for (int view = 0; view < 3; ++view) {
            for (int c = 0; c < 3; ++c) {
                logits[static_cast<size_t>(c)] += static_cast<double>(static_cast<float>(std::log(probs[view][s][c])));
            }
        }
        const double max_logit = *std::max_element(logits.begin(), logits.end());
        std::array<double, 3> hand{};
        double hand_sum = 0.0;
        for (int c = 0; c < 3; ++c) {
            hand[static_cast<size_t>(c)] = std::exp(logits[static_cast<size_t>(c)] - max_logit);
            hand_sum += hand[static_cast<size_t>(c)];
        }
        for (double &value : hand) value /= hand_sum;
        const auto posterior = map.semantic_posterior(surface_id_of(specs[static_cast<size_t>(s)]));
        double posterior_sum = 0.0;
        for (size_t c = 0; c < posterior.size(); ++c) {
            require(std::isfinite(posterior[c]) && posterior[c] >= 0.0F, "语义后验含非法值");
            posterior_sum += static_cast<double>(posterior[c]);
        }
        require_near(posterior_sum, 1.0, 1e-5, "语义后验未归一化");
        for (int c = 0; c < 3; ++c) {
            require_near(static_cast<double>(posterior[static_cast<size_t>(c)]), hand[static_cast<size_t>(c)],
                         2e-5, "语义后验与手算对数域融合不一致（表面 " + std::to_string(s) + " 类别 " +
                                   std::to_string(c) + "）");
        }
        for (size_t c = 3; c < posterior.size(); ++c) {
            require(posterior[c] < 1e-5F, "未观测语义类别获得了非零后验");
        }
        const size_t top1 = static_cast<size_t>(std::max_element(posterior.begin(), posterior.end()) -
                                                  posterior.begin());
        const size_t hand_top1 = static_cast<size_t>(std::max_element(hand.begin(), hand.end()) - hand.begin());
        require(top1 == hand_top1, "语义后验 Top-1 与手算 Top-1 不一致");
        require(top1 == gt_classes[s], "多视角融合后 Top-1 未命中真实类别");
        ++fused_correct;
    }
    require(fused_correct == 4, "多视角融合后语义 Top-1 未全部正确");
    double single_view_accuracy[3] = {0.0, 0.0, 0.0};
    size_t pooled_correct = 0;
    for (int view = 0; view < 3; ++view) {
        size_t correct = 0;
        for (int s = 0; s < 4; ++s) {
            const double *row = probs[view][s];
            if (static_cast<int>(std::max_element(row, row + 3) - row) == gt_classes[s]) ++correct;
        }
        single_view_accuracy[view] = static_cast<double>(correct) / 4.0;
        pooled_correct += correct;
    }
    const double fused_accuracy = static_cast<double>(fused_correct) / 4.0;
    require(fused_accuracy > single_view_accuracy[0] && fused_accuracy > single_view_accuracy[1] &&
                fused_accuracy > single_view_accuracy[2],
            "单视角独立观测 Top-1 准确率未低于多视角融合准确率");
    require(static_cast<double>(pooled_correct) / 12.0 < fused_accuracy,
            "单视角池化 Top-1 准确率未低于多视角融合准确率");
    for (const GaussianSurface &gaussian : map.gaussians()) {
        require(gaussian.semantic_valid, "语义融合后高斯 semantic_valid 未置位");
        require(gaussian.semantic_hits > 0, "语义融合后高斯 semantic_hits 未累计");
    }
    std::cout << "  [语义融合] 单视角Top1=" << format_double(100.0 * single_view_accuracy[0], 1) << "%/"
              << format_double(100.0 * single_view_accuracy[1], 1) << "%/" << format_double(100.0 * single_view_accuracy[2], 1)
              << "%，池化=" << format_double(100.0 * pooled_correct / 12.0, 1) << "%，融合=" << format_double(100.0 * fused_accuracy, 1) << "%\n";
}

double photometric_error_from_psnr(double psnr_db) {
    return 255.0 * 255.0 / std::pow(10.0, psnr_db / 10.0);
}
struct SemanticAgreement {
    double fused_pct = 0.0, single_view_pct = 0.0;
    size_t views = 0;
};
// 合成基准每 capture 一帧且 beta=1，故 Python semantic_posterior 等价融合退化为逐视角 log 概率累加；
// 同一遍历同时统计独立单视角 Top-1 准确率，用于核对“单视角低于多视角融合”的投影一致率结论。
SemanticAgreement hand_fused_surface_agreement(const std::vector<GaussianSemanticObservation> &observations,
                                               size_t classes) {
    SemanticAgreement agreement;
    size_t fused_correct = 0, view_correct = 0;
    for (const GaussianSemanticObservation &observation : observations) {
        require(observation.gt_class < classes, "语义观测 gt_class 越界");
        require(!observation.views.empty(), "语义观测缺少视角");
        std::vector<double> scores(classes, 0.0);
        for (const auto &view : observation.views) {
            require(!view.probabilities.empty(), "语义视角缺少类别概率");
            double sum = 0.0;
            double best = -1.0;
            uint16_t best_class = 0;
            for (const auto &[class_id, probability] : view.probabilities) {
                require(class_id < classes, "语义类别编号越界");
                require(std::isfinite(probability) && probability >= 0.0 && probability <= 1.0 + 1e-6,
                        "语义概率非法");
                sum += probability;
                scores[class_id] += std::log(std::max(1e-12, probability));
                if (probability > best) { best = probability; best_class = class_id; }
            }
            require(sum > 0.0 && sum <= 1.0 + 1e-3, "语义概率和非法: " + format_double(sum, 6));
            ++agreement.views;
            if (best_class == observation.gt_class) ++view_correct;
        }
        const size_t top1 = static_cast<size_t>(std::max_element(scores.begin(), scores.end()) - scores.begin());
        if (top1 == observation.gt_class) ++fused_correct;
    }
    agreement.fused_pct = 100.0 * static_cast<double>(fused_correct) / static_cast<double>(observations.size());
    agreement.single_view_pct = agreement.views
                                    ? 100.0 * static_cast<double>(view_correct) / static_cast<double>(agreement.views)
                                    : 0.0;
    return agreement;
}

// 单档方法全部指标字段的有限性、范围与内部一致性检查。
void check_method_metrics(const MethodMetrics &method, const GaussianBenchmarkInput &input,
                          const std::string &name) {
    const std::string tag = name + " 方法";
    const GeometryMetrics &geo = method.geometry;
    require(geo.evaluated_points > 0 && geo.covered_points <= geo.evaluated_points && geo.depth_pixels > 0 &&
                geo.depth_covered_pixels <= geo.depth_pixels,
            tag + " 几何点数/像素计数非法");
    for (double value : {geo.coverage_pct, geo.surface_mae_mm, geo.surface_rmse_mm, geo.depth_coverage_pct,
                         geo.depth_mae_mm, geo.depth_rmse_mm}) {
        require(std::isfinite(value) && value >= 0.0, tag + " 几何指标含非法值");
    }
    require(geo.coverage_pct <= 100.0 + 1e-9 && geo.depth_coverage_pct <= 100.0 + 1e-9, tag + " 几何覆盖率超过 100%");
    require(method.heldout.views == input.heldout_views.size() && method.heldout.eval_pixels > 0 &&
                method.heldout.coverage_pct > 0.0 && method.heldout.coverage_pct <= 100.0 + 1e-9,
            tag + " 留出视角/像素/覆盖率非法");
    require(std::isfinite(method.heldout.psnr_db) && std::isfinite(method.heldout.psnr_raw_db) &&
                std::isfinite(method.heldout.ssim) && method.heldout.ssim >= -1.0 - 1e-9 &&
                method.heldout.ssim <= 1.0 + 1e-9,
            tag + " 留出 PSNR/SSIM 非有限或越界");
    require(method.revisit.views == method.heldout.views && method.revisit.views > 0 &&
                method.revisit.eval_pixels > 0,
            tag + " 重访评估视角/像素非法");
    for (double value : {method.revisit.before_psnr_db, method.revisit.before_ssim,
                         method.revisit.ingest_only_psnr_db, method.revisit.ingest_only_ssim,
                         method.revisit.after_psnr_db, method.revisit.after_ssim,
                         method.revisit.delta_psnr_db, method.revisit.delta_ssim}) {
        require(std::isfinite(value), tag + " 重访指标含非有限值");
    }
    require_near(method.revisit.delta_psnr_db, method.revisit.after_psnr_db - method.revisit.before_psnr_db, 1e-6,
                 tag + " delta_psnr_db 与前/后值不一致");
    require_near(method.revisit.delta_ssim, method.revisit.after_ssim - method.revisit.before_ssim, 1e-6,
                 tag + " delta_ssim 与前/后值不一致");
    require(method.timing.opt_steps == method.opt_steps && method.timing.revisit_frames == input.revisit_frames.size() &&
                std::isfinite(method.timing.init_ms) && std::isfinite(method.timing.revisit_ingest_ms) &&
                std::isfinite(method.timing.opt_ms_total) && std::isfinite(method.timing.opt_ms_per_step) &&
                std::isfinite(method.timing.revisit_update_ms_per_frame) && method.timing.opt_ms_total >= 0.0 &&
                method.timing.opt_ms_per_step >= 0.0,
            tag + " 耗时字段含非法值或步数不一致");
    require(method.memory.gaussian_count > 0 && method.memory.bytes_per_gaussian > 0 &&
                method.memory.gaussian_table_bytes > 0 && method.memory.gaussian_table_mb > 0.0 &&
                std::isfinite(method.memory.gaussian_table_mb),
            tag + " 内存估算字段应为正");
    const SemanticMetrics &semantic = method.semantic;
    require(semantic.available && semantic.surfaces_with_evidence > 0 && semantic.surfaces_evaluated > 0,
            tag + " 合成基准语义不可用或缺少评估表面");
    require(std::isfinite(semantic.surface_top1_agreement_pct) &&
                semantic.surface_top1_agreement_pct >= kSurfaceTop1AgreementThresholdPct &&
                semantic.surface_top1_agreement_pct <= 100.0 + 1e-9,
            tag + " surface_top1_agreement_pct 低于阈值或越界: " +
                format_double(semantic.surface_top1_agreement_pct, 2));
    require(std::isfinite(semantic.surface_cross_entropy) && semantic.surface_cross_entropy > 0.0,
            tag + " surface_cross_entropy 应为有限正数");
    require(semantic.pixel_count > 0 && std::isfinite(semantic.pixel_top1_agreement_pct) &&
                semantic.pixel_top1_agreement_pct >= kPixelTop1AgreementThresholdPct &&
                semantic.pixel_top1_agreement_pct <= 100.0 + 1e-9,
            tag + " pixel_top1_agreement_pct 低于阈值或越界: " +
                format_double(semantic.pixel_top1_agreement_pct, 2));
    require(std::isfinite(semantic.pixel_cross_entropy) && semantic.pixel_cross_entropy >= 0.0,
            tag + " pixel_cross_entropy 应为有限非负数");
}

// 三、0/1/5/20 步局部优化单调性；四（合成基准）：六档方法语义一致率与指标有限性。
void check_progressive_optimization_and_semantic_benchmark() {
    const GaussianBenchmarkInput input = make_synthetic_semantic_benchmark(3);
    require(input.synthetic && input.semantic_classes == 3, "合成基准标记或语义类别数错误");
    require(!input.base_frames.empty() && !input.revisit_frames.empty() && !input.heldout_views.empty() &&
                !input.semantic_observations.empty(),
            "合成基准缺少基础帧/重访帧/留出视角/语义观测");
    const GaussianBenchmarkConfig config;
    const GaussianBenchmarkOutput output = run_gaussian_benchmark(input, config);
    require(output.synthetic && output.gaussian_count > 0 && output.semantic_classes == 3 &&
                output.base_frames == input.base_frames.size() &&
                output.revisit_frames == input.revisit_frames.size() &&
                output.heldout_views == input.heldout_views.size() && !output.semantic_observations.empty(),
            "基准输出帧数/高斯数/语义观测与输入不一致");
    const std::vector<ReconMethod> methods = all_recon_methods();
    require(methods.size() == kReconMethodCount && output.methods.size() == methods.size(), "基准方法档数不等于 6");
    const char *expected_names[kReconMethodCount] = {"SurfelDirect0", "GaussianInit0", "GaussianOpt1",
                                                     "GaussianOpt5", "GaussianOpt20", "OfflineGlobal2DGS"};
    std::unordered_map<std::string, const MethodMetrics *> by_name;
    for (size_t i = 0; i < methods.size(); ++i) {
        require(output.methods[i].method == methods[i], "基准方法顺序与 all_recon_methods 不一致");
        const std::string name = recon_method_name(methods[i]);
        require(name == expected_names[i], "方法名称不符合契约: " + name);
        by_name.emplace(name, &output.methods[i]);
    }
    const MethodMetrics &surfel = *by_name.at("SurfelDirect0");
    const MethodMetrics &init0 = *by_name.at("GaussianInit0");
    const MethodMetrics &opt1 = *by_name.at("GaussianOpt1");
    const MethodMetrics &opt5 = *by_name.at("GaussianOpt5");
    const MethodMetrics &opt20 = *by_name.at("GaussianOpt20");
    const MethodMetrics &offline = *by_name.at("OfflineGlobal2DGS");
    for (const auto &entry : {std::pair{"SurfelDirect0", &surfel}, std::pair{"GaussianInit0", &init0},
                              std::pair{"GaussianOpt1", &opt1}, std::pair{"GaussianOpt5", &opt5},
                              std::pair{"GaussianOpt20", &opt20}, std::pair{"OfflineGlobal2DGS", &offline}}) {
        check_method_metrics(*entry.second, input, entry.first);
    }
    require(surfel.opt_steps == 0 && init0.opt_steps == 0, "0 步方法 opt_steps 应为 0");
    require(opt1.opt_steps == 1 && opt5.opt_steps == 5 && opt20.opt_steps == 20, "局部优化 1/5/20 步档位 opt_steps 错误");
    require(offline.opt_steps == config.global_steps, "全局基准 opt_steps 应等于 global_steps");
    require(surfel.timing.opt_ms_total == 0.0 && init0.timing.opt_ms_total == 0.0, "0 步方法 opt_ms_total 应为 0");
    require(!init0.timing.offline_batch && !opt1.timing.offline_batch && !opt5.timing.offline_batch &&
                !opt20.timing.offline_batch && offline.timing.offline_batch,
            "离线批优化标记错误");
    for (const MethodMetrics *method : {&init0, &opt1, &opt5, &opt20, &offline}) {
        require(method->memory.gaussian_count == output.gaussian_count,
                std::string(recon_method_name(method->method)) + " 内存表高斯数与基准高斯数不一致");
    }
    require(opt1.timing.opt_ms_total > 0.0, "1 步局部优化 opt_ms_total 应大于 0");
    require(opt5.timing.opt_ms_total > opt1.timing.opt_ms_total,
            "5 步局部优化耗时未超过 1 步: " + format_double(opt1.timing.opt_ms_total, 3) + " -> " +
                format_double(opt5.timing.opt_ms_total, 3));
    require(opt20.timing.opt_ms_total > opt5.timing.opt_ms_total,
            "20 步局部优化耗时未超过 5 步: " + format_double(opt5.timing.opt_ms_total, 3) + " -> " +
                format_double(opt20.timing.opt_ms_total, 3));
    require(offline.timing.opt_ms_total > 0.0, "全局批优化 opt_ms_total 应大于 0");
    // 单调性：0 -> 1 -> 5 -> 20 步留出 PSNR 严格上升、SSIM 上升、由 PSNR 反算的光度误差严格下降。
    const std::string psnr_text = "PSNR(init0,opt1,opt5,opt20)=" + format_double(init0.heldout.psnr_db, 4) + "," +
                                  format_double(opt1.heldout.psnr_db, 4) + "," +
                                  format_double(opt5.heldout.psnr_db, 4) + "," +
                                  format_double(opt20.heldout.psnr_db, 4) + " dB";
    require(init0.heldout.psnr_db < opt1.heldout.psnr_db && opt1.heldout.psnr_db < opt5.heldout.psnr_db &&
                opt5.heldout.psnr_db < opt20.heldout.psnr_db,
            "0/1/5/20 步留出视角 PSNR 未严格上升: " + psnr_text);
    const std::string ssim_text = "SSIM(init0,opt1,opt5,opt20)=" + format_double(init0.heldout.ssim, 5) + "," +
                                  format_double(opt1.heldout.ssim, 5) + "," +
                                  format_double(opt5.heldout.ssim, 5) + "," +
                                  format_double(opt20.heldout.ssim, 5);
    require(init0.heldout.ssim < opt1.heldout.ssim && opt1.heldout.ssim < opt5.heldout.ssim &&
                opt5.heldout.ssim < opt20.heldout.ssim,
            "0/1/5/20 步留出视角 SSIM 未上升: " + ssim_text);
    const double error_init0 = photometric_error_from_psnr(init0.heldout.psnr_db);
    const double error_opt1 = photometric_error_from_psnr(opt1.heldout.psnr_db);
    const double error_opt5 = photometric_error_from_psnr(opt5.heldout.psnr_db);
    const double error_opt20 = photometric_error_from_psnr(opt20.heldout.psnr_db);
    require(error_init0 > error_opt1 && error_opt1 > error_opt5 && error_opt5 > error_opt20,
            "0/1/5/20 步由 PSNR 反算的光度误差未严格下降: 误差(init0,opt1,opt5,opt20)=" +
                format_double(error_init0, 3) + "," + format_double(error_opt1, 3) + "," +
                format_double(error_opt5, 3) + "," + format_double(error_opt20, 3));
    // 合成基准导出观测的手算 log 域融合应复现 C++ surface_top1_agreement_pct，且单视角 Top-1 低于融合后。
    const SemanticAgreement agreement =
        hand_fused_surface_agreement(output.semantic_observations, input.semantic_classes);
    const double surface_pct = init0.semantic.surface_top1_agreement_pct;
    require(agreement.views > 0 && agreement.single_view_pct < surface_pct,
            "合成基准单视角 Top-1 准确率未低于多视角融合: 单视角=" +
                format_double(agreement.single_view_pct, 2) + "% 融合=" + format_double(surface_pct, 2) + "%");
    require_near(agreement.fused_pct, surface_pct, 1e-6,
                 "合成基准 surface_top1_agreement_pct 与手算对数域融合不一致: 手算=" +
                     format_double(agreement.fused_pct, 2) + "% C++=" + format_double(surface_pct, 2) + "%");
    std::cout << "  [合成基准语义] 单视角Top1=" << format_double(agreement.single_view_pct, 2)
              << "%，手算融合=" << format_double(agreement.fused_pct, 2) << "%，C++融合=" << format_double(surface_pct, 2) << "%\n";
    for (const MethodMetrics *method : {&surfel, &init0, &opt1, &opt5, &opt20, &offline}) {
        std::cout << "  [合成基准] " << recon_method_name(method->method)
                  << " PSNR=" << format_double(method->heldout.psnr_db, 3) << " SSIM=" << format_double(method->heldout.ssim, 5)
                  << " 误差=" << format_double(photometric_error_from_psnr(method->heldout.psnr_db), 2)
                  << " surfaceTop1=" << format_double(method->semantic.surface_top1_agreement_pct, 2)
                  << "% pixelTop1=" << format_double(method->semantic.pixel_top1_agreement_pct, 2)
                  << "% 耗时ms=" << format_double(method->timing.opt_ms_total, 2) << "\n";
    }
}
// 附加：mark_revisit_coverage 与 optimize_local 仅更新被重访覆盖的高斯，未覆盖高斯全部参数保持不变。
void check_revisit_coverage_and_local_update_scope() {
    const Vec ex(1.0, 0.0, 0.0), ey(0.0, 1.0, 0.0);
    const SurfaceSpec covered = make_surface(Vec(0.0, 0.0, 2.0), ex, ey, 0.05, 0.05, 180.0F);
    const SurfaceSpec untouched = make_surface(Vec(1.25, 0.25, 0.25), ex, ey, 0.07, 0.04, 60.0F);
    UnifiedSurfaceLedger ledger(ledger_config());
    const std::vector<Eigen::Isometry3d> poses = pose_sequence(3);
    ingest_spec_frames(ledger, {covered, untouched}, poses);
    GaussianSurfaceMap map;
    require(map.build_from_ledger(ledger, pose_map(poses)) == 2, "重访夹具未构建两个高斯表面");
    // 重访帧相机位于原点朝 +z，仅覆盖光轴前方的 covered 表面；目标灰度 230 高于其初始纹理 180。
    ObservationFrameRecord revisit = make_empty_frame(1, 10'000'000, Eigen::Isometry3d::Identity());
    add_surface_to_frame(revisit, covered, Eigen::Isometry3d::Identity(), 0);
    revisit.heldout_gray_image.intensities.assign(static_cast<size_t>(kImageWidth) * kImageHeight, 230.0F);
    const size_t marked = map.mark_revisit_coverage({revisit});
    GaussianSurface *covered_ptr = find_gaussian(map, surface_id_of(covered));
    GaussianSurface *untouched_ptr = find_gaussian(map, surface_id_of(untouched));
    require(marked == 1 && covered_ptr != nullptr && untouched_ptr != nullptr &&
                covered_ptr->revisit_coverage == 1 && untouched_ptr->revisit_coverage == 0,
            "mark_revisit_coverage 未只标记被重访帧覆盖的高斯");
    const GaussianSurface untouched_before = *untouched_ptr;
    const double covered_texture_before =
        std::accumulate(covered_ptr->texture.begin(), covered_ptr->texture.end(), 0.0);
    const double covered_alpha_before = covered_ptr->alpha, covered_offset_before = covered_ptr->offset_m, covered_s1_before = covered_ptr->s1;
    GaussianOptimizeConfig optimize_config;
    const size_t updated = map.optimize_local({revisit}, 5, optimize_config);
    require(updated == 1, "optimize_local 更新范围未限定为 revisit_coverage>0 的高斯");
    const GaussianSurface &untouched_now = *find_gaussian(map, surface_id_of(untouched));
    require(untouched_before.texture == untouched_now.texture &&
                (untouched_before.center_W - untouched_now.center_W).norm() == 0.0 &&
                (untouched_before.rotation - untouched_now.rotation).norm() == 0.0 &&
                (untouched_before.covariance - untouched_now.covariance).norm() == 0.0 &&
                untouched_before.alpha == untouched_now.alpha && untouched_before.s1 == untouched_now.s1 &&
                untouched_before.s2 == untouched_now.s2 && untouched_before.epsilon == untouched_now.epsilon &&
                untouched_before.offset_m == untouched_now.offset_m && untouched_now.revisit_coverage == 0,
            "optimize_local 修改了未被重访覆盖的高斯参数");
    const GaussianSurface &covered_now = *find_gaussian(map, surface_id_of(covered));
    const double covered_texture_after =
        std::accumulate(covered_now.texture.begin(), covered_now.texture.end(), 0.0);
    require(covered_now.revisit_coverage == 1 &&
                (covered_texture_after != covered_texture_before || covered_now.alpha != covered_alpha_before ||
                 covered_now.offset_m != covered_offset_before || covered_now.s1 != covered_s1_before),
            "optimize_local 未更新被重访覆盖的高斯");
    check_covariance_and_flatness(covered_now, map.config(), "局部优化后高斯");
    std::cout << "  [重访更新] marked=1，updated=1，覆盖高斯纹理和 " << format_double(covered_texture_before, 1) << " -> "
              << format_double(covered_texture_after, 1) << "，未覆盖高斯保持不变\n";
}

// 留出和未选尾帧的语义、贴图不得影响训练。拒收帧与倒序的直接输入不得产生成绩。
void check_causal_split() {
    auto input = make_synthetic_semantic_benchmark();
    auto frames = input.base_frames;
    frames.insert(frames.end(), input.revisit_frames.begin(), input.revisit_frames.end());
    for (const auto &v : input.heldout_views) frames.push_back(v.frame);
    for (size_t i = 6; i < frames.size(); ++i) {
        frames[i].semantic_updates.emplace_back(1, SemanticEvidence{65535, 0.0f, 1});
        frames[i].visual_patches = frames.front().visual_patches;
    }
    auto split = build_real_benchmark_input(frames, 3, 2, 3, 0.5, "online_pose");
    require(split.semantic_classes == 3 && split.revisit_frames.back().scan_seq == 6 &&
            split.heldout_views.front().frame.scan_seq == 7 && split.heldout_views.back().frame.scan_seq == 8,
            "留出或未选择的帧影响了训练切分或语义类别数");
    for (const auto &v : split.heldout_views) {
        require(v.frame.semantic_updates.empty() && v.frame.visual_patches.empty(), "留出视角保留了入图证据");
    }
    split.heldout_views.front().frame.stamp_ns = split.revisit_frames.back().stamp_ns;
    require_throws<std::invalid_argument>([&] { (void)run_gaussian_benchmark(split, {}); },
                                          "同时间戳训练和留出未被拒绝");
    input.revisit_frames.front().calibration_revision = 0;
    require_throws<std::runtime_error>([&] { (void)run_gaussian_benchmark(input, {}); },
                                       "标定拒收帧不得用于优化");
    frames[4].semantic_updates.emplace_back(1, SemanticEvidence{8, 0.0f, 1});
    require_throws<std::invalid_argument>([&] {
        (void)run_gaussian_benchmark(build_real_benchmark_input(frames, 3, 2, 3, 0.5, "online_pose"), {});
    }, "训练帧的越界类别没有被拒绝");
}

// 近裁剪面、低透射率尾层和偏轴透视放大均可能导致候选漏检。
void check_ray_support() {
    GaussianSurfaceMap map;
    for (double z : {3.0, 2.0, 0.1}) {
        GaussianSurface g;
        g.center_W.z() = z;
        g.s1 = g.s2 = 0.1;
        g.alpha = z == 3.0 ? 0.5 : 0.98;
        g.texture.fill(z == 3.0 ? 250.0f : 0.0f);
        map.mutable_gaussians().push_back(g);
    }
    const auto pose = Eigen::Isometry3d::Identity();
    const auto r = map.render({}, pose, 100, 100, 0, 0, 1, 1);
    require_near(r.coverage[0], 0.9998, 1e-7, "尾层透射率质量丢失");
    require_near(r.intensity[0], 0.0002 * 250.0 / 0.9998, 1e-7, "提前截断了尾层颜色");
    require_near(r.depth[0], (0.98 * 0.1 + 0.0196 * 2 + 0.0002 * 3) / 0.9998, 1e-7, "近层深度被裁掉");
    auto &gs = map.mutable_gaussians();
    gs.resize(1);
    gs[0].center_W = Vec(1.0, 0.0, 1.0);
    gs[0].axis_u_W = Vec(1.0, 0, -1.0).normalized();
    gs[0].normal_W = gs[0].axis_u_W.cross(Vec::UnitY());
    gs[0].s1 = 0.15;
    gs[0].alpha = 0.98;
    const auto edge = map.render({}, pose, 100, 100, 0, 0, 151, 1);
    require_near(edge.depth[150], 0.8, 1e-6, "透视倾斜椭盘在画面边缘漏检");
}

} // 匿名命名空间

void check_gaussian_gradients();

int main() {
    try {
        check_covariance_positive_definite_and_flatness();
        check_alpha_compositing_occlusion_order();
        check_gaussian_gradients();
        check_ray_support();
        check_causal_split();
        check_semantic_evidence_multiview_fusion();
        check_revisit_coverage_and_local_update_scope();
        check_progressive_optimization_and_semantic_benchmark();
        std::cout << "gaussian_surface_reconstruction: 全部断言通过" << std::endl;
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "gaussian_surface_reconstruction 失败: " << error.what() << std::endl;
        return 1;
    }
}
