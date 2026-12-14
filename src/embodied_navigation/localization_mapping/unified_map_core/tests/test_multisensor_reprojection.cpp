#include "embodied_navigation/unified_map_core/multisensor_reprojector.hpp"
#include "embodied_navigation/unified_map_core/prediction_evaluator.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"
#include "embodied_navigation/unified_map_core/surface_observation.hpp"
#include "test_surface_observation_test_support.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace embodied_navigation::unified_map;
using umc_test::require;
using umc_test::require_near;
using umc_test::temp_path;

namespace {

using Vec = Eigen::Vector3d;
using Vec2 = Eigen::Vector2d;

constexpr double kFx = 80.0;
constexpr double kFy = 80.0;
constexpr double kCx = 50.0;
constexpr double kCy = 50.0;
constexpr double kVoxelM = 0.5;
constexpr int64_t kStepNs = 300000000LL;

// 构造朝向世界 +x 的相机位姿：相机 z 轴为世界 +x，x 轴为世界 +z，y 轴为世界 -y。
Eigen::Isometry3d camera_looking_plus_x() {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    Eigen::Matrix3d rotation;
    rotation.col(0) = Vec(0.0, 0.0, 1.0);
    rotation.col(1) = Vec(0.0, -1.0, 0.0);
    rotation.col(2) = Vec(1.0, 0.0, 0.0);
    pose.linear() = rotation;
    return pose;
}
// 将世界点投影到位于原点、朝向 +x 的相机像素坐标。
Vec2 project_x_camera(const Vec &point_W) {
    const Vec point_C = camera_looking_plus_x().inverse() * point_W;
    return Vec2(kFx * point_C.x() / point_C.z() + kCx, kFy * point_C.y() / point_C.z() + kCy);
}
// 构造 x=x_wall 平面上的 5x5 激光点阵（y/z 从给定起点按步长递增）。
std::vector<Vec> wall_points_x(double x_wall, double y0, double z0, double step) {
    std::vector<Vec> points;
    for (int iy = 0; iy < 5; ++iy) {
        for (int iz = 0; iz < 5; ++iz) {
            points.emplace_back(x_wall, y0 + step * iy, z0 + step * iz);
        }
    }
    return points;
}
// 构造 z=z_wall 平面上的 5x5 激光点阵（x/y 覆盖 0.05..0.45）。
std::vector<Vec> wall_points_z(double z_wall) {
    std::vector<Vec> points;
    for (int ix = 0; ix < 5; ++ix) {
        for (int iy = 0; iy < 5; ++iy) {
            points.emplace_back(0.05 + 0.1 * ix, 0.05 + 0.1 * iy, z_wall);
        }
    }
    return points;
}
ObservationFrameRecord empty_frame(uint64_t keyframe_id, int64_t stamp_ns) {
    ObservationFrameRecord frame;
    frame.scan_seq = keyframe_id;
    frame.keyframe_id = keyframe_id;
    frame.stamp_ns = stamp_ns;
    frame.T_W_I = Eigen::Isometry3d::Identity();
    frame.T_C_W = Eigen::Isometry3d::Identity();
    frame.calibration_revision = 1;
    return frame;
}
// 向观测帧追加静态激光点；point_W 为世界坐标，point_I 由给定位姿反算。
void add_lidar_points(ObservationFrameRecord &frame, const std::vector<Vec> &points_W, uint64_t surface_id, const Eigen::Isometry3d &T_W_I = Eigen::Isometry3d::Identity()) {
    for (const auto &point_W : points_W) {
        ObservationFrameRecord::LidarPointObs observation;
        observation.surface_id = surface_id;
        observation.point_I = T_W_I.inverse() * point_W;
        observation.point_W = point_W;
        observation.is_static = true;
        frame.lidar_points.push_back(observation);
    }
}
void set_camera(ObservationFrameRecord &frame, const Eigen::Isometry3d &T_C_W, const GrayImageView &image) {
    frame.has_camera = true;
    frame.T_C_W = T_C_W;
    frame.fx = kFx;
    frame.fy = kFy;
    frame.cx = kCx;
    frame.cy = kCy;
    frame.exposure_a = 1.0;
    frame.exposure_b = 0.0;
    frame.heldout_gray_image = image;
}
// 近墙暗纹理与远墙亮纹理：前景错采会显著放大基线视觉光度 RMSE。
double near_wall_texture(const Vec &p) {
    return 20.0 + 4.0 * std::sin(5.0 * p.y()) + 3.0 * std::cos(6.0 * p.z());
}
double far_wall_texture(const Vec &p) {
    return 200.0 + 10.0 * std::sin(4.0 * p.y()) + 8.0 * std::cos(5.0 * p.z());
}
double plane_wall_texture(const Vec &p) {
    return 128.0 + 40.0 * std::sin(6.0 * p.x()) + 30.0 * std::cos(5.0 * p.y());
}
// 渲染双墙场景灰度图：近墙（x=1.2）遮挡远墙（x=3.2），两墙均为 y/z 覆盖 0.05..0.45 的方形墙。
GrayImageView render_two_wall_image() {
    GrayImageView image;
    image.width = 100;
    image.height = 100;
    image.intensities.assign(10000, 100.0F);
    const auto inside_wall = [](const Vec &p) {
        return p.y() >= 0.05 && p.y() <= 0.45 && p.z() >= 0.05 && p.z() <= 0.45;
    };
    for (int v = 0; v < 100; ++v) {
        for (int u = 0; u < 100; ++u) {
            const Vec direction(1.0, (kCy - v) / kFy, (u - kCx) / kFx);
            const Vec near_point = direction * (1.2 / direction.x());
            const Vec far_point = direction * (3.2 / direction.x());
            double value = 100.0;
            if (inside_wall(near_point)) value = near_wall_texture(near_point);
            else if (inside_wall(far_point)) value = far_wall_texture(far_point);
            image.intensities[static_cast<size_t>(v) * 100 + u] = static_cast<float>(value);
        }
    }
    return image;
}
// 渲染单平面 z=2.1 场景灰度图（相机位于原点、朝向 +z，位姿为单位阵）。
GrayImageView render_plane_image() {
    GrayImageView image;
    image.width = 100;
    image.height = 100;
    image.intensities.assign(10000, 0.0F);
    for (int v = 0; v < 100; ++v) {
        for (int u = 0; u < 100; ++u) {
            const Vec ray((u - kCx) / kFx, (v - kCy) / kFy, 1.0);
            image.intensities[static_cast<size_t>(v) * 100 + u] = static_cast<float>(plane_wall_texture(ray * 2.1));
        }
    }
    return image;
}
// 构造参考块公共字段（8x8 像素块、单位曝光与灰度噪声）。
VisualPatchObservation make_patch_base(uint64_t surface_id, uint64_t visual_point_id, uint64_t keyframe_id, int64_t stamp_ns, const Vec &point_W, const Vec &normal_W, const Eigen::Isometry3d &T_C_W, const Vec2 &uv_px) {
    VisualPatchObservation patch;
    patch.surface_id = surface_id;
    patch.visual_point_id = visual_point_id;
    patch.keyframe_id = keyframe_id;
    patch.stamp_ns = stamp_ns;
    patch.point_W = point_W;
    patch.normal_W = normal_W;
    patch.T_C_W = T_C_W;
    patch.fx = kFx;
    patch.fy = kFy;
    patch.cx = kCx;
    patch.cy = kCy;
    patch.uv_px = uv_px;
    patch.patch_side = 8;
    patch.exposure_a = 1.0;
    patch.exposure_b = 0.0;
    patch.intensity_sigma = 4.0;
    return patch;
}
// 从目标图像按 8x8 像素网格双线性采样生成参考块，使同视角重投影残差近零。
VisualPatchObservation make_image_patch(uint64_t surface_id, uint64_t visual_point_id, uint64_t keyframe_id, int64_t stamp_ns, const Vec &point_W, const Vec &normal_W, const Eigen::Isometry3d &T_C_W, const Vec2 &uv_px, const GrayImageView &image) {
    VisualPatchObservation patch = make_patch_base(surface_id, visual_point_id, keyframe_id, stamp_ns, point_W, normal_W, T_C_W, uv_px);
    for (int py = 0; py < 8; ++py) {
        for (int px = 0; px < 8; ++px) {
            double intensity = 0.0;
            double grad_u = 0.0;
            double grad_v = 0.0;
            require(image.sample_bilinear(uv_px.x() + px - 3.5, uv_px.y() + py - 3.5, intensity, grad_u, grad_v), "参考块采样超出图像边界");
            patch.ref_patch.push_back(static_cast<float>(intensity));
        }
    }
    return patch;
}
// 生成远墙亮纹理参考块（模拟远墙未被遮挡时记录的外观）；被近墙遮挡时基线会错采暗纹。
VisualPatchObservation make_far_texture_patch(uint64_t surface_id, uint64_t visual_point_id, uint64_t keyframe_id, int64_t stamp_ns, const Vec &point_W, const Vec2 &uv_px) {
    VisualPatchObservation patch = make_patch_base(surface_id, visual_point_id, keyframe_id, stamp_ns, point_W, Vec(1.0, 0.0, 0.0), camera_looking_plus_x(), uv_px);
    for (int py = 0; py < 8; ++py) {
        for (int px = 0; px < 8; ++px) {
            const Vec direction(1.0, (kCy - (uv_px.y() + py - 3.5)) / kFy, (uv_px.x() + px - 3.5 - kCx) / kFx);
            patch.ref_patch.push_back(static_cast<float>( far_wall_texture(direction * (3.2 / direction.x()))));
        }
    }
    return patch;
}
// 双墙遮挡场景：前三帧同时建立近墙与远墙（满足默认 3 命中 + 0.5s 跨度 Verified 门槛），
// 后三帧仅含远墙激光探针与相机图像，用于评测遮挡判定与两模式差距。
struct TwoWallScene {
    uint64_t near_id = 0;
    uint64_t far_id = 0;
    std::vector<Vec> near_points;
    std::vector<Vec> far_points;
    std::vector<Vec> far_probes;
    std::vector<Vec> far_patch_points;
    Vec near_probe;
    GrayImageView image;
    std::vector<ObservationFrameRecord> frames;
};

TwoWallScene build_two_wall_scene() {
    TwoWallScene scene;
    scene.near_points = wall_points_x(1.2, 0.05, 0.05, 0.1);
    scene.far_points = wall_points_x(3.2, 0.05, 0.05, 0.1);
    scene.far_probes = {Vec(3.2, 0.25, 0.25), Vec(3.2, 0.30, 0.25), Vec(3.2, 0.25, 0.30), Vec(3.2, 0.30, 0.30)};
    scene.near_probe = Vec(1.2, 0.25, 0.25);
    scene.far_patch_points = {Vec(3.2, 0.35, 0.30), Vec(3.2, 0.32, 0.28)};
    scene.near_id = encode_surface_id_from_point(scene.near_probe, kVoxelM, 0);
    scene.far_id = encode_surface_id_from_point(scene.far_probes.front(), kVoxelM, 0);
    scene.image = render_two_wall_image();
    const Eigen::Isometry3d camera = camera_looking_plus_x();
    for (int i = 0; i < 6; ++i) {
        const uint64_t keyframe_id = static_cast<uint64_t>(i + 1);
        const int64_t stamp_ns = static_cast<int64_t>(i) * kStepNs;
        ObservationFrameRecord frame = empty_frame(keyframe_id, stamp_ns);
        set_camera(frame, camera, scene.image);
        if (i < 3) {
            add_lidar_points(frame, scene.near_points, scene.near_id);
            add_lidar_points(frame, scene.far_points, scene.far_id);
            frame.visual_patches.push_back(make_image_patch( scene.near_id, 11, keyframe_id, stamp_ns, scene.near_probe, Vec(1.0, 0.0, 0.0), camera, project_x_camera(scene.near_probe), scene.image));
            for (size_t k = 0; k < scene.far_patch_points.size(); ++k) {
                const Vec &point = scene.far_patch_points[k];
                frame.visual_patches.push_back(make_far_texture_patch( scene.far_id, 21 + k, keyframe_id, stamp_ns, point, project_x_camera(point)));
            }
        } else {
            add_lidar_points(frame, scene.far_probes, scene.far_id);
        }
        scene.frames.push_back(frame);
    }
    return scene;
}
// 参考轨迹样本行：t x y z 0 0 0 1（单位四元数）。
std::string tum_record(double time_s, const Vec &position) {
    std::ostringstream out;
    out.precision(17);
    out << time_s << " " << position.x() << " " << position.y() << " " << position.z()
        << " 0 0 0 1" << static_cast<char>(10);
    return out.str();
}
std::filesystem::path multisensor_binary_path(const std::string &argv0) {
    const auto self = std::filesystem::absolute(argv0);
    return self.parent_path() / "eval_multisensor_reprojection";
}
std::string shell_quote(const std::string &value) {
    const std::string quote(1, static_cast<char>(34));
    return quote + value + quote;
}
void write_text_file(const std::string &path, const std::string &text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(out), "无法写入临时文本文件");
    out << text;
    require(static_cast<bool>(out), "写入临时文本文件失败");
}
std::string read_text_file(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    require(static_cast<bool>(in), "无法读取临时文件");
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}
std::string write_stream_file(const std::string &tag, const std::vector<ObservationFrameRecord> &frames) {
    const std::string path = temp_path("mrs", tag);
    ObservationStreamWriter writer(path);
    for (const auto &frame : frames) writer.write_frame(frame);
    writer.finish();
    return path;
}
int run_multisensor_cli(const std::filesystem::path &binary, const std::string &args, const std::string &stdout_path, const std::string &stderr_path) {
    return umc_test::run_shell(shell_quote(binary.string()) + " " + args + " > " +
                               shell_quote(stdout_path) + " 2> " + shell_quote(stderr_path));
}
size_t count_occurrences(const std::string &text, const std::string &needle) {
    size_t count = 0;
    for (size_t pos = text.find(needle); pos != std::string::npos;
         pos = text.find(needle, pos + needle.size())) {
        ++count;
    }
    return count;
}
std::vector<double> collect_values(const std::string &text, const std::string &key) {
    std::vector<double> values;
    for (size_t pos = text.find(key); pos != std::string::npos;
         pos = text.find(key, pos + key.size())) {
        const char *begin = text.c_str() + pos + key.size();
        char *end = nullptr;
        const double value = std::strtod(begin, &end);
        require(end != begin, "JSON 键缺少数值: " + key);
        values.push_back(value);
    }
    return values;
}

void check_sensor_origins(const TwoWallScene &scene, const UnifiedSurfaceLedger &ledger);

// ① 前景近墙遮挡背景贴墙：激光 DDA 首命中判 Occluded、视觉探针被拦截、合成遮挡真值 100%。
void check_occlusion_and_oracle_accuracy() {
    const TwoWallScene scene = build_two_wall_scene();
    MultisensorReprojectionConfig config;
    config.warmup_frames = 3;
    config.match_mode = ReprojectionMatchMode::PredictiveOcclusionDDA;
    config.ledger_config.map_config.store_raw_points = false;
    UnifiedSurfaceLedger ledger(config.ledger_config);
    for (size_t i = 0; i < 3; ++i) require(ledger.ingest_observation_frame(scene.frames[i]), "遮挡场景预热帧入账失败");
    FusedSurfaceEstimate near_estimate;
    FusedSurfaceEstimate far_estimate;
    require(ledger.lookup_surface(scene.near_id, near_estimate) && near_estimate.state == LifecycleState::Verified && ledger.lookup_surface(scene.far_id, far_estimate) && far_estimate.state == LifecycleState::Verified, "多帧与时间跨度未将前后墙构造为 Verified 表面");
    const MultisensorFramePredictor predictor(config);
    const MultisensorFramePrediction prediction = predictor.predict(ledger, scene.frames[3], scene.frames[3].T_W_I, scene.frames[3].T_C_W);
    require(prediction.lidar_probes.size() == 4, "遮挡场景激光探针数量错误");
    for (const auto &probe : prediction.lidar_probes) {
        require(probe.status == LidarPredictionStatus::Occluded, "激光 DDA 首命中未判为 Occluded");
        require(probe.observed_surface_id == scene.far_id && probe.predicted_surface_id == scene.near_id, "激光遮挡探针的观测/预测表面编号错误");
        require(probe.observed_range_m > 3.1 && probe.observed_range_m < 3.3, "背景激光探针观测距离应约 3.2m");
        require_near(probe.predicted_range_m, 0.375 * probe.observed_range_m, 1e-9, "近墙预测距离应为射线在 x=1.2 平面的交距");
        require_near(probe.residual_m, probe.observed_range_m - probe.predicted_range_m, 1e-12, "激光残差应等于观测距离减预测距离");
        require(probe.residual_m > 1.5 && probe.cos_incidence > 0.9, "激光遮挡残差或入射余弦异常");
        const double variance = 0.03 * 0.03 + 1e-5 / (probe.cos_incidence * probe.cos_incidence);
        require_near(probe.range_variance_m2, variance, 1e-12, "激光遮挡分支漏算首命中测距方差");
        require_near(probe.nis, probe.residual_m * probe.residual_m / variance, 1e-7, "激光遮挡分支未按首命中计入 NIS");
    }
    require(prediction.visual_probes.size() == 3, "遮挡场景视觉探针数量错误");
    size_t occluded_visual = 0;
    size_t visible_visual = 0;
    for (const auto &probe : prediction.visual_probes) {
        if (probe.surface_id == scene.far_id) {
            require(probe.status == VisualPredictionStatus::Occluded && probe.truth_occluded && !probe.sampled && probe.occluder_surface_id == scene.near_id, "背景视觉探针未被 DDA 正确拦截为 Occluded");
            require_near(probe.occluder_distance_m, 0.375 * probe.reference_distance_m, 1e-9, "视觉遮挡距离应等于相机到近墙交点距离");
            require(probe.occluder_distance_m < probe.reference_distance_m, "遮挡距离应小于参考表面距离");
            ++occluded_visual;
        } else {
            require(probe.surface_id == scene.near_id && probe.status == VisualPredictionStatus::VisibleMatched && !probe.truth_occluded && probe.sampled, "近墙视觉探针应可见并完成采样");
            require(probe.photometric_rmse < 1e-3 && probe.zncc > 0.999, "近墙可见视觉探针光度残差或 ZNCC 异常");
            ++visible_visual;
        }
    }
    require(occluded_visual == 2 && visible_visual == 1, "视觉遮挡明细分类计数错误");
    const MultisensorReprojectionMetrics metrics = MultisensorReprojectionEvaluator(config).evaluate_stream(scene.frames);
    require(metrics.frames_evaluated == 3 && metrics.frames_ingested == 6, "遮挡场景帧计数错误");
    require(metrics.lidar_total_probes == 12 && metrics.lidar_visible_hits == 0 && metrics.lidar_occluded == 12 && metrics.lidar_unmapped == 0, "激光遮挡聚合计数错误");
    require_near(metrics.lidar_coverage_pct, 0.0, 1e-12, "全遮挡激光覆盖率应为 0");
    require_near(metrics.lidar_explained_pct, 100.0, 1e-12, "全遮挡激光可解释率应为 100");
    require(metrics.visual_total_probes == 9 && metrics.visual_visible_matched == 3 && metrics.visual_occluded == 6 && metrics.visual_unmatched == 0, "视觉遮挡聚合计数错误");
    require(metrics.occlusion_intercepted == 6, "遮挡拦截计数错误");
    require_near(metrics.occlusion_intercept_pct, 200.0 / 3.0, 1e-6, "遮挡拦截比例错误");
    require(metrics.occlusion_truth_total == 9 && metrics.occlusion_truth_occluded == 6, "合成遮挡真值计数错误");
    require(metrics.occlusion_true_positive == 6 && metrics.occlusion_false_positive == 0 && metrics.occlusion_false_negative == 0, "合成遮挡 TP/FP/FN 错误");
    require_near(metrics.occlusion_accuracy_pct, 100.0, 1e-9, "合成遮挡准确率应为 100%");
    require_near(metrics.occlusion_recall_pct, 100.0, 1e-9, "合成遮挡召回率应为 100%");
    require_near(metrics.occlusion_precision_pct, 100.0, 1e-9, "合成遮挡精确率应为 100%");
    require(metrics.visual_photometric_rmse < 1e-3 && metrics.visual_mean_zncc > 0.999, "DDA 可见视觉光度指标异常");
    require_near(metrics.visual_predicted_depth_mean_m, 1.251, 0.005, "DDA 预测深度均值应仅来自可见近墙");
    require(metrics.lidar_same_surface_hits == 0 && metrics.lidar_cross_surface_hits == 0, "遮挡探针不应计入可见同面/跨面命中");
    require(metrics.scorable && std::isfinite(metrics.diagnostic_zero_cost_joint) && metrics.diagnostic_zero_cost_joint >= 0.0 && metrics.diagnostic_zero_cost_joint < 1e-6, "遮挡免罚诊断值应近零");
    require_near(metrics.e_prediction_joint, 12.0 * 25.0 / 21.0, 1e-9, "12 条激光远回波均与首命中冲突，不得因遮挡免罚");
    require(metrics.final_lifecycle.keyframes == 6 && metrics.final_lifecycle.verified == 2, "遮挡场景生命周期错误");
    MultisensorReprojectionConfig verified_config = config;
    verified_config.filter_mode = SurfaceFilterMode::VerifiedOnly;
    const MultisensorReprojectionMetrics verified_metrics = MultisensorReprojectionEvaluator(verified_config).evaluate_stream(scene.frames);
    require(verified_metrics.lidar_occluded == 12 && verified_metrics.visual_occluded == 6 && verified_metrics.occlusion_true_positive == 6, "verified_only 过滤下遮挡判定发生变化");
    check_sensor_origins(scene, ledger);
    // 缩小支撑圆盘，远墙的参考交点仍在锚格内，但两个中心都在支撑外。
    config.support_envelope_sigma = 0.25;
    auto clipped = scene.frames;
    for (size_t i = 3; i < clipped.size(); ++i) clipped[i].lidar_points.clear();
    for (auto mode : {ReprojectionMatchMode::SameVoxelNearest, ReprojectionMatchMode::PredictiveOcclusionDDA}) {
        config.match_mode = mode;
        const auto result = MultisensorReprojectionEvaluator(config).evaluate_stream(clipped);
        require(result.visual_unmatched == 6 && result.occlusion_truth_total == 3 &&
                result.occlusion_intercepted == 0, "无支撑交点不得参与遮挡真值或记为正确拦截");
        require(result.joint_probe_count == 9, "无真值视觉探针不能从联合分母中消失");
        require_near(result.e_prediction_joint, 6.0 * 25.0 / 9.0, 1e-9, "无支撑交点应按未匹配计分");
    }
}

// 相机和激光雷达的世界系原点均移到 (0.4, 0, 0)，近墙与远墙的射程比为 0.8/2.8。
void check_sensor_origins(const TwoWallScene &scene, const UnifiedSurfaceLedger &ledger) {
    const Vec origin_W(0.4, 0, 0);
    auto frame = scene.frames[3];
    frame.T_C_W.translation() = -frame.T_C_W.linear() * origin_W;
    frame.T_W_I.linear() = camera_looking_plus_x().linear();
    frame.T_W_I.translation() = Vec(0.1, 0.0, 0.0);
    for (auto &point : frame.lidar_points) point.point_I = frame.T_W_I.inverse() * point.point_W;
    RawRayEvidence ray;
    ray.keyframe_id = frame.keyframe_id;
    ray.stamp_ns = frame.stamp_ns;
    ray.surface_id = scene.far_id;
    ray.origin_I = frame.T_W_I.inverse() * origin_W;
    ray.hit_point_I = frame.lidar_points.front().point_I;
    frame.rays.push_back(ray);
    MultisensorReprojectionConfig config;
    for (const bool dda : {false, true}) {
        config.match_mode = dda ? ReprojectionMatchMode::PredictiveOcclusionDDA : ReprojectionMatchMode::SameVoxelNearest;
        const auto prediction = MultisensorFramePredictor(config).predict(ledger, frame, frame.T_W_I, frame.T_C_W);
        require(prediction.lidar_probes.size() == 4 && prediction.visual_probes.size() == 3, "移动后两模式应保留相同探针集");
        for (size_t i = 0; i < scene.far_probes.size(); ++i) {
            const auto &probe = prediction.lidar_probes[i];
            const double range = (scene.far_probes[i] - origin_W).norm();
            require_near(probe.observed_range_m, range, 1e-12, "激光观测量程须从发射中心计算");
            require_near(probe.predicted_range_m, dda ? range * 2.0 / 7.0 : range, 1e-9, "预测射线未正确变换激光外参");
        }
        for (const auto &probe : prediction.visual_probes) {
            const bool far = probe.surface_id == scene.far_id;
            const Vec point = far ? scene.far_patch_points.at(probe.visual_point_id - 21) : scene.near_probe;
            const double range = (point - origin_W).norm();
            require_near(probe.reference_distance_m, range, 1e-9, "目标相机中心应为世界系的负转置旋转乘平移");
            require(probe.truth_available && probe.truth_occluded == far, "平移后真值射线应只遮挡远墙");
            if (dda && far) require_near(probe.occluder_distance_m, range * 2.0 / 7.0, 1e-9, "平移后遮挡距离比例错误");
        }
    }
    // 仅首个关键帧保存发射中心。后续射线从近墙下方穿过，误用惯导中心会把它们拦下。
    auto frames = scene.frames;
    ray.origin_I = Vec(0.0, 0.0, -0.4);
    ray.keyframe_id = frames.front().keyframe_id;
    ray.stamp_ns = frames.front().stamp_ns;
    ray.hit_point_I = scene.far_probes.front();
    frames.front().rays.push_back(ray);
    config.warmup_frames = 3;
    const auto metrics = MultisensorReprojectionEvaluator(config).evaluate_stream(frames);
    require(metrics.lidar_visible_hits == 12 && metrics.lidar_occluded == 0, "无射线帧应沿用已知发射中心");
}

// 二进制可精确表示的轴向射线，严格区分遮挡临界值及其两侧。
void check_strict_occlusion_margin() {
    const Vec origin(0.0, 0.25, 0.25);
    const Vec target(1.625, 0.25, 0.25);
    const uint64_t far_id = encode_surface_id_from_point(target, kVoxelM, 0);
    auto camera = camera_looking_plus_x();
    camera.translation() = -camera.linear() * origin;
    const auto image = render_two_wall_image();
    UnifiedSurfaceLedger ledger(SurfaceLedgerConfig{});
    for (int i = 0; i < 3; ++i) {
        auto frame = empty_frame(i + 1, i * kStepNs);
        set_camera(frame, camera, image);
        for (const double x : {1.375, 1.625}) {
            const auto points = wall_points_x(x, 0.125, 0.125, 0.0625);
            add_lidar_points(frame, points, encode_surface_id_from_point(points.front(), kVoxelM, 0));
        }
        frame.visual_patches.push_back(make_image_patch(far_id, 21, frame.keyframe_id, frame.stamp_ns,
            target, Vec::UnitX(), camera, Vec2(kCx, kCy), image));
        require(ledger.ingest_observation_frame(frame), "临界双墙入账失败");
    }
    auto frame = empty_frame(4, 3 * kStepNs);
    frame.T_W_I.translation() = origin;
    set_camera(frame, camera, image);
    add_lidar_points(frame, {target}, far_id, frame.T_W_I);
    for (double margin : {0.25 - 1e-8, 0.25, 0.25 + 1e-8}) {
        MultisensorReprojectionConfig config;
        config.occlusion_margin_m = margin;
        const auto prediction = MultisensorFramePredictor(config).predict(ledger, frame, frame.T_W_I, frame.T_C_W);
        require(prediction.lidar_probes.size() == 1 && prediction.visual_probes.size() == 1, "临界双墙探针数量错误");
        const bool blocked = margin < 0.25;
        const auto &visual = prediction.visual_probes.front();
        const auto &lidar = prediction.lidar_probes.front();
        require_near(lidar.predicted_range_m, 1.375, 1e-12, "临界双墙激光首命中错误");
        require(visual.truth_available && visual.truth_occluded == blocked, "合成真值的严格遮挡边界错误");
        require((visual.status == VisualPredictionStatus::Occluded) == blocked, "视觉预测的严格遮挡边界错误");
        require((lidar.status == LidarPredictionStatus::Occluded) == blocked, "激光预测的严格遮挡边界错误");
    }
}

// ② 因果前缀隔离：预测帧 t 仅依赖入账前缀 t-1；当前帧新增前景几何在入账后才对下一帧生效。
void check_causal_prefix_isolation() {
    const std::vector<Vec> background_points = wall_points_x(3.2, 0.05, 0.05, 0.1);
    const std::vector<Vec> foreground_points = wall_points_x(1.2, 0.06, 0.06, 0.03);
    const std::vector<Vec> background_probes = {Vec(3.2, 0.25, 0.25), Vec(3.2, 0.15, 0.15), Vec(3.2, 0.15, 0.35), Vec(3.2, 0.35, 0.15), Vec(3.2, 0.35, 0.35)};
    const uint64_t background_id = encode_surface_id_from_point(background_points.front(), kVoxelM, 0);
    const uint64_t foreground_id = encode_surface_id_from_point(foreground_points.front(), kVoxelM, 0);
    std::vector<ObservationFrameRecord> frames;
    for (int i = 0; i < 3; ++i) {
        ObservationFrameRecord frame = empty_frame(static_cast<uint64_t>(i + 1), static_cast<int64_t>(i) * kStepNs);
        add_lidar_points(frame, background_points, background_id);
        frames.push_back(frame);
    }
    for (int i = 3; i < 5; ++i) {
        ObservationFrameRecord frame = empty_frame(static_cast<uint64_t>(i + 1), static_cast<int64_t>(i) * kStepNs);
        add_lidar_points(frame, foreground_points, foreground_id);
        add_lidar_points(frame, background_probes, background_id);
        set_camera(frame, camera_looking_plus_x(), render_two_wall_image());
        const auto &center = foreground_points[12];
        frame.visual_patches.push_back(make_image_patch(foreground_id, i, frame.keyframe_id, frame.stamp_ns,
            center, Vec::UnitX(), frame.T_C_W, project_x_camera(center), frame.heldout_gray_image));
        frames.push_back(frame);
    }
    MultisensorReprojectionConfig config;
    config.warmup_frames = 3;
    config.match_mode = ReprojectionMatchMode::PredictiveOcclusionDDA;
    config.ledger_config.map_config.store_raw_points = false;
    config.ledger_config.map_config.active_min_hits = 1; // 前景单帧即升 Active，验证入账后下一帧生效
    const MultisensorReprojectionMetrics metrics = MultisensorReprojectionEvaluator(config).evaluate_stream(frames);
    require(metrics.frames_evaluated == 2 && metrics.frames_ingested == 5, "因果前缀场景帧计数错误");
    require(metrics.lidar_total_probes == 60 && metrics.lidar_visible_hits == 55 && metrics.lidar_occluded == 5 && metrics.lidar_unmapped == 0, "因果前缀场景激光计数错误");
    require_near(metrics.lidar_coverage_pct, 100.0 * 55.0 / 60.0, 1e-6, "因果前缀场景激光覆盖率错误");
    require_near(metrics.lidar_mae_m, 0.9193, 0.01, "因果前缀场景激光 MAE 错误");
    require(metrics.lidar_same_surface_hits == 30 && metrics.lidar_cross_surface_hits == 25, "因果前缀场景同面/跨面命中计数错误");
    require(metrics.lidar_same_surface_mae_m < 1e-3 && metrics.lidar_cross_surface_mae_m > 1.9 && metrics.lidar_cross_surface_mae_m < 2.1, "因果前缀场景同面与跨面激光残差统计错误");
    require(metrics.final_lifecycle.keyframes == 5 && metrics.final_lifecycle.verified == 1 && metrics.final_lifecycle.active == 1, "因果前缀场景生命周期错误");
    auto baseline_config = config;
    baseline_config.match_mode = ReprojectionMatchMode::SameVoxelNearest;
    const auto baseline = MultisensorReprojectionEvaluator(baseline_config).evaluate_stream(frames);
    require(baseline.lidar_total_probes == 60 && baseline.lidar_unmapped == 25 && baseline.lidar_same_surface_hits == 35,
            "基线当前帧的 25 条新前景探针须无匹配，下一帧才可命中");
    require(baseline.visual_total_probes == 1 && metrics.visual_total_probes == 1, "两模式均只能在下一帧使用历史视觉块");
    PredictionEvalConfig eval_config;
    eval_config.ledger_config = config.ledger_config;
    eval_config.filter_mode = config.filter_mode;
    eval_config.warmup_frames = config.warmup_frames;
    eval_config.run_builtin_probes = false;
    UnifiedSurfaceLedger prefix_ledger(eval_config.ledger_config);
    for (size_t i = 0; i < 3; ++i) require(prefix_ledger.ingest_observation_frame(frames[i]), "前缀台账预热帧入账失败");
    const MultisensorFramePredictor predictor(config);
    const MultisensorFramePredictor baseline_predictor(baseline_config);
    size_t callback_count = 0;
    bool foreground_absent_before_ingest = false;
    bool foreground_active_on_next_frame = false;
    eval_config.frame_probe_callback = [&](const UnifiedSurfaceLedger &live_ledger, const ObservationFrameRecord &frame, const Eigen::Isometry3d &T_W_I_eval, const Eigen::Isometry3d &T_C_W_eval) {
        FusedSurfaceEstimate live_foreground;
        FusedSurfaceEstimate prefix_foreground;
        const bool live_has = live_ledger.lookup_surface(foreground_id, live_foreground);
        const bool prefix_has = prefix_ledger.lookup_surface(foreground_id, prefix_foreground);
        require(live_has == prefix_has && live_ledger.lifecycle_summary().keyframes == prefix_ledger.lifecycle_summary().keyframes, "回调时在线台账与前缀台账状态不一致");
        const MultisensorFramePrediction live_prediction = predictor.predict(live_ledger, frame, T_W_I_eval, T_C_W_eval);
        const MultisensorFramePrediction prefix_prediction = predictor.predict(prefix_ledger, frame, T_W_I_eval, T_C_W_eval);
        const auto baseline_live = baseline_predictor.predict(live_ledger, frame, T_W_I_eval, T_C_W_eval);
        const auto baseline_prefix = baseline_predictor.predict(prefix_ledger, frame, T_W_I_eval, T_C_W_eval);
        require(baseline_live.lidar_probes.size() == 30 && baseline_prefix.lidar_probes.size() == 30, "基线前缀探针数量错误");
        for (const auto *prediction : {&live_prediction, &prefix_prediction, &baseline_live, &baseline_prefix}) {
            require(prediction->visual_probes.size() == callback_count, "视觉块应在入账后下一帧才出现");
            if (callback_count == 1) require(prediction->visual_probes.front().visual_point_id == 3, "视觉探针应来自上一帧");
        }
        require(live_prediction.lidar_probes.size() == 30 && prefix_prediction.lidar_probes.size() == 30, "因果回调探针数量错误");
        for (size_t k = 0; k < 30; ++k) {
            const auto &live = live_prediction.lidar_probes[k];
            const auto &prefix = prefix_prediction.lidar_probes[k];
            const auto &nearest = baseline_live.lidar_probes[k];
            const auto &before = baseline_prefix.lidar_probes[k];
            require(nearest.status == before.status && nearest.predicted_surface_id == before.predicted_surface_id, "基线回调与前缀台账预测不符");
            require_near(nearest.predicted_range_m, before.predicted_range_m, 1e-12, "基线回调与前缀台账射程不符");
            require(live.status == prefix.status && live.predicted_surface_id == prefix.predicted_surface_id && live.observed_surface_id == prefix.observed_surface_id, "回调预测与前缀台账预测状态不一致");
            require_near(live.predicted_range_m, prefix.predicted_range_m, 1e-12, "回调预测与前缀台账预测距离不一致");
        }
        if (callback_count == 0) {
            require(!live_has, "当前帧新增前景几何在预测时已存在于台账（违反严格因果）");
            foreground_absent_before_ingest = true;
            for (size_t k = 0; k < 25; ++k) {
                const auto &probe = live_prediction.lidar_probes[k];
                require(probe.status == LidarPredictionStatus::VisibleHit && probe.predicted_surface_id == background_id && probe.predicted_range_m > 2.5, "当前帧新增前景几何污染了本帧预测");
            }
            for (size_t k = 25; k < 30; ++k) {
                const auto &probe = live_prediction.lidar_probes[k];
                require(probe.status == LidarPredictionStatus::VisibleHit && probe.predicted_surface_id == background_id && std::abs(probe.residual_m) < 0.05, "当前帧背景探针在本帧预测中应看到背景墙本身");
            }
        } else {
            require(live_has && live_foreground.state == LifecycleState::Active, "前景几何入账后未在下一帧以 Active 状态生效");
            foreground_active_on_next_frame = true;
            for (size_t k = 0; k < 25; ++k) {
                const auto &probe = live_prediction.lidar_probes[k];
                require(probe.status == LidarPredictionStatus::VisibleHit && probe.predicted_surface_id == foreground_id && std::abs(probe.residual_m) < 0.05, "前景入账后前景点探针未命中前景表面");
            }
            for (size_t k = 25; k < 30; ++k) {
                const auto &probe = live_prediction.lidar_probes[k];
                require(probe.status == LidarPredictionStatus::Occluded && probe.predicted_surface_id == foreground_id && probe.observed_range_m > 3.1 && probe.predicted_range_m < 1.35, "前景入账后背景探针未被正确遮挡");
            }
        }
        ++callback_count;
        require(prefix_ledger.ingest_observation_frame(frame), "前缀台账当前帧入账失败");
    };
    const PredictionEvalMetrics callback_metrics = HeldOutPredictionEvaluator(eval_config).evaluate_stream(frames);
    require(callback_count == 2 && foreground_absent_before_ingest && foreground_active_on_next_frame && callback_metrics.frames_evaluated == 2 && callback_metrics.frames_ingested == 5, "因果前缀回调检查未完整覆盖两帧");
}

// ③ 测距协方差：随掠射角增大（cos_incidence 减小）与表面不确定性单调增大，并与公式数值一致。
void check_range_covariance_model() {
    const std::vector<Vec> plane_points = wall_points_z(2.1);
    const Vec target_W(0.25, 0.25, 2.1);
    const uint64_t surface_id = encode_surface_id_from_point(target_W, kVoxelM, 0);
    const auto make_ledger_config = [&](uint32_t active_hits, uint32_t verify_hits) {
        SurfaceLedgerConfig config;
        config.map_config.store_raw_points = false;
        config.map_config.active_min_hits = active_hits;
        config.map_config.verify_min_hits = verify_hits;
        return config;
    };
    const auto ingest_plane_frames = [&](UnifiedSurfaceLedger &ledger, const std::vector<Vec> &points, int count) {
        for (int i = 0; i < count; ++i) {
            ObservationFrameRecord frame = empty_frame(static_cast<uint64_t>(i + 1), static_cast<int64_t>(i) * kStepNs);
            add_lidar_points(frame, points, surface_id);
            require(ledger.ingest_observation_frame(frame), "协方差用例平面帧入账失败");
        }
    };
    const auto normal_variance_of = [](const FusedSurfaceEstimate &estimate) {
        const Vec normal = estimate.normal_W.normalized();
        return normal.dot(estimate.cov_3x3 * normal);
    };
    MultisensorReprojectionConfig predictor_config;
    predictor_config.match_mode = ReprojectionMatchMode::PredictiveOcclusionDDA;
    predictor_config.ledger_config.map_config.store_raw_points = false;
    const MultisensorFramePredictor predictor(predictor_config);
    const auto predict_probe = [&](const UnifiedSurfaceLedger &ledger, double dx) {
        ObservationFrameRecord frame = empty_frame(9, 0);
        frame.T_W_I.translation() = target_W + Vec(dx, 0.0, -2.0);
        add_lidar_points(frame, {target_W}, surface_id, frame.T_W_I);
        const MultisensorFramePrediction prediction = predictor.predict(ledger, frame, frame.T_W_I, frame.T_C_W);
        require(prediction.lidar_probes.size() == 1 && prediction.lidar_probes[0].status == LidarPredictionStatus::VisibleHit, "测距协方差探针未命中平面");
        return prediction.lidar_probes[0];
    };
    UnifiedSurfaceLedger verified_ledger(make_ledger_config(2, 3));
    ingest_plane_frames(verified_ledger, plane_points, 3);
    const auto verified_tracked = verified_ledger.map().query_tracking_surfaces(verified_ledger.map().current_metadata());
    require(verified_tracked.size() == 1 && verified_tracked[0].state == LifecycleState::Verified && verified_tracked[0].surface_id == surface_id, "协方差用例平面未进入 Verified");
    const double flat_normal_variance = normal_variance_of(verified_tracked[0]);
    require_near(flat_normal_variance, 1e-5, 1e-12, "平整平面法向方差应为平面厚度下限 1e-5");
    double prev_cos = 2.0;
    double prev_variance = 0.0;
    for (double dx : {0.0, 1.0, 2.0, 3.5, 5.0}) {
        const auto probe = predict_probe(verified_ledger, dx);
        const double expected_cos = 2.0 / std::sqrt(dx * dx + 4.0);
        require_near(probe.cos_incidence, expected_cos, 1e-9, "探针入射余弦与几何构造不一致");
        const double expected = 0.03 * 0.03 + flat_normal_variance / (probe.cos_incidence * probe.cos_incidence);
        require_near(probe.range_variance_m2, expected, 1e-12, "测距协方差与 σ_lidar² + nᵀΣn/(dᵀn)² 公式不一致");
        require(expected_cos <= prev_cos && probe.range_variance_m2 > prev_variance, "测距协方差未随掠射角增大而单调增大");
        prev_cos = expected_cos;
        prev_variance = probe.range_variance_m2;
    }
    std::vector<Vec> noisy_points = plane_points;
    for (size_t k = 0; k < noisy_points.size(); ++k) noisy_points[k].z() += 0.02 * (static_cast<int>(k % 3) - 1);
    UnifiedSurfaceLedger noisy_ledger(make_ledger_config(2, 3));
    ingest_plane_frames(noisy_ledger, noisy_points, 3);
    const auto noisy_tracked = noisy_ledger.map().query_tracking_surfaces(noisy_ledger.map().current_metadata());
    require(noisy_tracked.size() == 1 && noisy_tracked[0].state == LifecycleState::Verified, "噪声平面未进入 Verified");
    const double noisy_normal_variance = normal_variance_of(noisy_tracked[0]);
    const auto noisy_probe = predict_probe(noisy_ledger, 0.0);
    const double noisy_expected = 0.03 * 0.03 + noisy_normal_variance / (noisy_probe.cos_incidence * noisy_probe.cos_incidence);
    require_near(noisy_probe.range_variance_m2, noisy_expected, 1e-12, "噪声平面测距协方差公式不一致");
    require(noisy_normal_variance > flat_normal_variance * 5.0 && noisy_probe.range_variance_m2 > predict_probe(verified_ledger, 0.0).range_variance_m2, "噪声更大平面的法向方差或测距协方差未增大");
    UnifiedSurfaceLedger active_ledger(make_ledger_config(2, 100));
    ingest_plane_frames(active_ledger, plane_points, 2);
    const auto active_tracked = active_ledger.map().query_tracking_surfaces(active_ledger.map().current_metadata());
    require(active_tracked.size() == 1 && active_tracked[0].state == LifecycleState::Active && active_tracked[0].tracking_variance_scale == 4.0, "Active 平面保守方差放大配置未生效");
    const double active_normal_variance = normal_variance_of(active_tracked[0]);
    require_near(active_normal_variance, 4.0 * flat_normal_variance, 1e-12, "Active 平面法向方差应为 Verified 的 4 倍");
    const auto active_probe = predict_probe(active_ledger, 0.0);
    const double active_expected = 0.03 * 0.03 + active_normal_variance / (active_probe.cos_incidence * active_probe.cos_incidence);
    require_near(active_probe.range_variance_m2, active_expected, 1e-12, "Active 平面测距协方差公式不一致");
    require(active_probe.range_variance_m2 > predict_probe(verified_ledger, 0.0).range_variance_m2, "Active 保守方差未使测距协方差增大");
}

// ④ 同体素基线与 DDA 在已知遮挡场景的显著差距：DDA 拦截与准确率显著更高，且视觉 RMSE 不被前景污染。
void check_mode_gap_on_occlusion() {
    const TwoWallScene scene = build_two_wall_scene();
    MultisensorReprojectionConfig config;
    config.warmup_frames = 3;
    config.ledger_config.map_config.store_raw_points = false;
    config.match_mode = ReprojectionMatchMode::SameVoxelNearest;
    const MultisensorReprojectionMetrics baseline = MultisensorReprojectionEvaluator(config).evaluate_stream(scene.frames);
    config.match_mode = ReprojectionMatchMode::PredictiveOcclusionDDA;
    const MultisensorReprojectionMetrics dda = MultisensorReprojectionEvaluator(config).evaluate_stream(scene.frames);
    require(baseline.lidar_total_probes == 12 && baseline.lidar_visible_hits == 12 && baseline.lidar_occluded == 0 && baseline.lidar_coverage_pct > 99.9, "SameVoxelNearest 基线不应产生遮挡拦截");
    require(baseline.lidar_same_surface_hits == 12 && baseline.lidar_cross_surface_hits == 0, "基线激光同面命中统计错误");
    require(baseline.visual_occluded == 0 && baseline.occlusion_intercepted == 0 && baseline.occlusion_true_positive == 0 && baseline.occlusion_false_negative == 6, "SameVoxelNearest 基线遮挡混淆矩阵错误");
    require_near(baseline.occlusion_accuracy_pct, 100.0 / 3.0, 1e-6, "基线遮挡准确率应约为 33.33%");
    require_near(baseline.occlusion_recall_pct, 0.0, 1e-12, "基线遮挡召回率应为 0");
    require(dda.lidar_occluded == 12 && dda.lidar_visible_hits == 0, "PredictiveOcclusionDDA 未拦截全部被遮挡激光探针");
    require(dda.visual_occluded == 6 && dda.occlusion_intercepted == 6 && dda.occlusion_true_positive == 6 && dda.occlusion_false_positive == 0 && dda.occlusion_false_negative == 0, "PredictiveOcclusionDDA 遮挡混淆矩阵错误");
    require_near(dda.occlusion_accuracy_pct, 100.0, 1e-9, "DDA 合成遮挡准确率应为 100%");
    require(dda.occlusion_accuracy_pct - baseline.occlusion_accuracy_pct > 50.0, "DDA 与基线遮挡准确率差距不显著");
    require(dda.lidar_occluded > baseline.lidar_occluded + 10 && dda.visual_occluded > baseline.visual_occluded + 4, "DDA 遮挡拦截数未显著高于基线");
    require(baseline.visual_photometric_rmse > 50.0 && dda.visual_photometric_rmse < 1.0, "DDA 视觉光度 RMSE 应显著低于被前景污染的基线");
    require(baseline.visual_photometric_rmse > dda.visual_photometric_rmse * 20.0, "基线与 DDA 视觉光度 RMSE 差距不显著");
    require(baseline.visual_mean_zncc < 0.9 && dda.visual_mean_zncc > 0.999, "基线 ZNCC 应被错采污染而 DDA 保持高相关");
    require(baseline.visual_total_probes == dda.visual_total_probes && baseline.visual_total_probes == 9, "两模式视觉探针总数应一致");
    require(baseline.diagnostic_zero_cost_joint > 5.0 && dda.diagnostic_zero_cost_joint >= 0.0 && dda.diagnostic_zero_cost_joint < 1e-6, "遮挡免罚的 DDA 诊断值应显著低于基线");
    require_near(baseline.e_prediction_joint, 6.0 * 25.0 / 21.0, 1e-9, "基线漏判的 6 条遮挡须计入联合损失");
    require_near(dda.e_prediction_joint, 12.0 * 25.0 / 21.0, 1e-9, "视觉拦截正确也不能抵消 12 条错误的激光首命中");

    // 两面纹理相同会使漏判后的光度残差接近零，遮挡误判仍须计分。
    auto same_texture = scene.frames;
    for (size_t i = 0; i < 3; ++i) {
        for (auto &patch : same_texture[i].visual_patches) {
            if (patch.surface_id != scene.far_id) continue;
            patch = make_image_patch(patch.surface_id, patch.visual_point_id, patch.keyframe_id, patch.stamp_ns,
                                     patch.point_W, patch.normal_W, patch.T_C_W, patch.uv_px, scene.image);
        }
    }
    config.match_mode = ReprojectionMatchMode::SameVoxelNearest;
    const auto missed = MultisensorReprojectionEvaluator(config).evaluate_stream(same_texture);
    require(missed.occlusion_false_negative == 6 && missed.visual_photometric_rmse < 1e-3, "相同纹理场景应漏判 6 次且光度残差近零");
    require_near(missed.e_prediction_joint, 6.0 * 25.0 / 21.0, 1e-9, "相同纹理下误采前景不得免罚");
}

// ⑤ 视觉无遮挡平面：r_V/ZNCC/NIS 与 Stage1 一致，法向残差 r_N 基本为 0，激光同面命中残差近零。
void check_visible_plane_parity_and_normal_residual() {
    const std::vector<Vec> plane_points = wall_points_z(2.1);
    const Vec target_W(0.25, 0.25, 2.1);
    const uint64_t surface_id = encode_surface_id_from_point(target_W, kVoxelM, 0);
    const GrayImageView image = render_plane_image();
    std::vector<ObservationFrameRecord> frames;
    for (int i = 0; i < 4; ++i) {
        const uint64_t keyframe_id = static_cast<uint64_t>(i + 1);
        const int64_t stamp_ns = static_cast<int64_t>(i) * kStepNs;
        ObservationFrameRecord frame = empty_frame(keyframe_id, stamp_ns);
        set_camera(frame, Eigen::Isometry3d::Identity(), image);
        add_lidar_points(frame, plane_points, surface_id);
        if (i < 3) {
            const Vec2 uv(kFx * target_W.x() / target_W.z() + kCx, kFy * target_W.y() / target_W.z() + kCy);
            frame.visual_patches.push_back(make_image_patch(surface_id, 7, keyframe_id, stamp_ns, target_W, Vec(0.0, 0.0, 1.0), Eigen::Isometry3d::Identity(), uv, image));
        }
        frames.push_back(frame);
    }
    MultisensorReprojectionConfig config;
    config.warmup_frames = 3;
    config.match_mode = ReprojectionMatchMode::PredictiveOcclusionDDA;
    config.ledger_config.map_config.store_raw_points = false;
    const MultisensorReprojectionMetrics metrics = MultisensorReprojectionEvaluator(config).evaluate_stream(frames);
    require(metrics.frames_evaluated == 1 && metrics.frames_ingested == 4, "可见平面场景帧计数错误");
    require(metrics.lidar_total_probes == 25 && metrics.lidar_visible_hits == 25 && metrics.lidar_occluded == 0 && metrics.lidar_unmapped == 0 && metrics.lidar_coverage_pct > 99.9, "可见平面激光预测未全部命中");
    require(metrics.lidar_mae_m < 1e-6 && metrics.lidar_rmse_m < 1e-6, "可见平面激光测距残差应近零");
    require(metrics.lidar_same_surface_hits == 25 && metrics.lidar_cross_surface_hits == 0 && metrics.lidar_same_surface_mae_m < 1e-6, "可见平面应全部为同面命中");
    require(metrics.normal_residual_count == 25 && metrics.normal_residual_mean < 1e-6 && metrics.normal_residual_p95 < 0.01, "平面场景法向残差 r_N 应基本为 0");
    require(metrics.visual_total_probes == 1 && metrics.visual_visible_matched == 1 && metrics.visual_occluded == 0 && metrics.visual_unmatched == 0, "可见平面视觉探针应全部匹配");
    require(metrics.visual_photometric_rmse < 1e-3 && metrics.visual_pixel_rmse < 1e-3 && metrics.visual_mean_zncc > 0.999, "可见平面视觉重投影残差或 ZNCC 异常");
    require_near(metrics.visual_predicted_depth_mean_m, std::sqrt(target_W.squaredNorm()), 1e-6, "可见平面预测深度均值错误");
    require(metrics.occlusion_truth_total == 1 && metrics.occlusion_truth_occluded == 0 && metrics.occlusion_accuracy_pct == 100.0 && metrics.occlusion_recall_pct == 0.0 && metrics.occlusion_precision_pct == 0.0, "无遮挡平面合成遮挡真值统计错误");
    PredictionEvalConfig stage1_config;
    stage1_config.ledger_config = config.ledger_config;
    stage1_config.filter_mode = config.filter_mode;
    stage1_config.warmup_frames = config.warmup_frames;
    const PredictionEvalMetrics stage1 = HeldOutPredictionEvaluator(stage1_config).evaluate_stream(frames);
    require(stage1.frames_evaluated == metrics.frames_evaluated && stage1.frames_ingested == metrics.frames_ingested, "Stage1 与多传感器评测帧计数不一致");
    require(stage1.lidar_total_probes == metrics.lidar_total_probes && stage1.lidar_matched_probes == 25 && stage1.visual_total_probes == metrics.visual_total_probes && stage1.visual_matched_probes == metrics.visual_visible_matched, "Stage1 与多传感器评测探针计数不一致");
    require_near(stage1.visual_photometric_rmse, metrics.visual_photometric_rmse, 1e-9, "Stage1 与多传感器视觉光度 RMSE 不一致");
    require_near(stage1.visual_pixel_rmse, metrics.visual_pixel_rmse, 1e-9, "Stage1 与多传感器像素 RMSE 不一致");
    require_near(stage1.visual_mean_zncc, metrics.visual_mean_zncc, 1e-9, "Stage1 与多传感器 ZNCC 不一致");
    require_near(stage1.visual_nis_mean, metrics.visual_nis_mean, 1e-9, "Stage1 与多传感器视觉 NIS 不一致");
    require(stage1.final_lifecycle.keyframes == metrics.final_lifecycle.keyframes && stage1.final_lifecycle.verified == metrics.final_lifecycle.verified && stage1.final_lifecycle.active == metrics.final_lifecycle.active, "Stage1 与多传感器生命周期不一致");
    SurfaceLedgerConfig ledger_config;
    ledger_config.map_config.store_raw_points = false;
    UnifiedSurfaceLedger ledger(ledger_config);
    for (size_t i = 0; i < 3; ++i) require(ledger.ingest_observation_frame(frames[i]), "可见平面预热帧入账失败");
    const MultisensorFramePrediction prediction = MultisensorFramePredictor(config).predict(ledger, frames[3], frames[3].T_W_I, frames[3].T_C_W);
    require(prediction.lidar_probes.size() == 25, "可见平面探针数量错误");
    for (const auto &probe : prediction.lidar_probes) {
        require(probe.status == LidarPredictionStatus::VisibleHit && probe.has_normal_residual, "可见平面探针未给出法向残差");
        require(probe.normal_residual < 1e-6, "平面场景观测法向与地图法向残差 r_N 应近零");
        require(probe.range_variance_m2 > 0.0009 && probe.range_variance_m2 < 0.00095, "平整平面测距方差应接近 0.03²+1e-5/cos²");
    }
}

// ⑥ 工具 CLI：8 组合/子集 JSON 字段与顺序、参考轨迹严格校验、非默认参数与错误退出码。
void check_cli_json_and_validation(const std::string &argv0) {
    const auto binary = multisensor_binary_path(argv0);
    require(std::filesystem::exists(binary), "eval_multisensor_reprojection 可执行文件不存在");
    const TwoWallScene scene = build_two_wall_scene();
    const std::string stream = write_stream_file("two_wall.umcobs", scene.frames);
    const std::string tum = temp_path("mrs", "moving_ref.tum");
    std::string tum_text;
    for (int i = 0; i < 5; ++i) tum_text += tum_record(0.5 * i, Vec(0.01 * i, 0.0, 0.0));
    write_text_file(tum, tum_text);
    const std::string out_log = temp_path("mrs", "cli_out.json");
    const std::string err_log = temp_path("mrs", "cli_err.txt");
    const std::string quote = shell_quote(stream);
    const std::string full_args = "--stream " + quote + " --ref-tum " + shell_quote(tum) +
                                 " --warmup 3 --stride 2 --max-surfaces 64 --retain-radius-m 8.0";
    require(run_multisensor_cli(binary, full_args, out_log, err_log) == 0, "8 组合 CLI 未正常退出");
    require(read_text_file(err_log).empty(), "8 组合 CLI 成功路径向 stderr 输出内容");
    const std::string json = read_text_file(out_log);
    require(!json.empty() && json.front() == static_cast<char>(123) && json.back() == static_cast<char>(10) && json.find(static_cast<char>(10)) == json.size() - 1, "CLI stdout 应为单行紧凑 JSON");
    require(json.rfind(R"({"schema":"multisensor_reprojection.v1","stream_path":)", 0) == 0, "CLI JSON 顶层 schema/stream_path 顺序错误");
    require(json.find(R"("reference_pose_source":)" + shell_quote(tum)) != std::string::npos, "CLI reference_pose_source 应输出参考轨迹路径");
    for (const char *key : {
             R"("has_ref_tum":true)", R"("config":{)", R"("results":{)", R"("warmup_frames":3)", R"("lidar_holdout_stride":2)", R"("max_visual_probes_per_frame":256)", R"("min_hit_range_m":0.3)", R"("max_predict_range_m":20)", R"("min_cos_inc":0.2)", R"("occlusion_margin_m":0.25)", R"("support_envelope_sigma":3)", R"("lidar_sigma_floor_m":0.03)", R"("visual_sigma_floor":6)", R"("normal_neighborhood_radius_m":0.3)", R"("normal_min_neighbors":6)", R"("normal_max_planarity_ratio":0.2)", R"("unmatched_probe_penalty":25)", R"("occluded_probe_penalty":0)", R"("include_occluded_probes_in_joint_loss":true)", R"("max_surfaces":64)", R"("retain_radius_m":8)", R"("allow_legacy_v1":false)"}) {
        require(json.find(key) != std::string::npos, std::string("CLI JSON 缺少字段: ") + key);
    }
    for (const char *key : {
             R"("match_mode":)", R"("filter_mode":)", R"("pose_source":)", R"("frames_evaluated":)", R"("frames_ingested":)",
             R"("mean_predict_ms_per_frame":)", R"("predict_wall_ms":)", R"("total_probes":)", R"("visible_hits":)",
             R"("occluded":)", R"("unmapped":)", R"("coverage_pct":)", R"("explained_pct":)", R"("mae_m":)", R"("bias_m":)",
             R"("rmse_m":)", R"("nis_mean":)", R"("same_surface_hits":)", R"("same_surface_mae_m":)", R"("same_surface_rmse_m":)",
             R"("same_surface_nis_mean":)", R"("cross_surface_hits":)", R"("cross_surface_mae_m":)", R"("cross_surface_rmse_m":)",
             R"("cross_surface_nis_mean":)", R"("normal_residual_count":)", R"("normal_residual_mean":)", R"("normal_residual_p95":)",
             R"("visible_matched":)", R"("unmatched":)", R"("photometric_rmse":)", R"("pixel_rmse":)", R"("mean_zncc":)",
             R"("predicted_depth_mean_m":)", R"("occlusion_intercepted":)", R"("occlusion_intercept_pct":)",
             R"("occlusion_truth_total":)", R"("occlusion_truth_occluded":)", R"("occlusion_true_positive":)",
             R"("occlusion_false_positive":)", R"("occlusion_false_negative":)", R"("occlusion_accuracy_pct":)",
             R"("occlusion_recall_pct":)", R"("occlusion_precision_pct":)", R"("scorable":)", R"("e_prediction_joint":)",
             R"("unmatched_penalty":)", R"("occluded_penalty":)", R"("include_occluded_probes_in_joint_loss":)", R"("keyframes":)",
             R"("candidate":)", R"("active":)", R"("verified":)", R"("disputed":)", R"("archived":)"}) {
        require(count_occurrences(json, key) >= 8, std::string("CLI JSON 指标字段缺失: ") + key);
    }
    require(json.find(R"("online_pose":{)") < json.find(R"("ref_pose":{)"), "CLI JSON 位姿顺序应为 online_pose 先于 ref_pose");
    require(json.find(R"("verified_or_active":{)") < json.find(R"("verified_only":{)"), "CLI JSON 过滤顺序错误");
    require(json.find(R"("same_voxel_nearest":{)") < json.find(R"("predictive_occlusion_dda":{)"), "CLI JSON 模式顺序错误");
    require(json.find(R"("nis_mean":)") < json.find(R"("same_surface_hits":)") && json.find(R"("same_surface_hits":)") < json.find(R"("normal_residual_count":)"), "CLI JSON 激光同面/跨面字段顺序错误");
    require(count_occurrences(json, R"("match_mode":)") == 8, "8 组合应输出 8 个 metrics 对象");
    require(count_occurrences(json, R"("match_mode":"same_voxel_nearest")") == 4 && count_occurrences(json, R"("match_mode":"predictive_occlusion_dda")") == 4, "模式键计数错误");
    require(count_occurrences(json, R"("filter_mode":"verified_or_active")") == 4 && count_occurrences(json, R"("filter_mode":"verified_only")") == 4, "过滤键计数错误");
    require(count_occurrences(json, R"("pose_source":"online_pose")") == 4 && count_occurrences(json, R"("pose_source":"ref_pose")") == 4, "位姿键计数错误");
    require(count_occurrences(json, R"("frames_evaluated":3)") == 8 && count_occurrences(json, R"("frames_ingested":6)") == 8, "frames_evaluated/frames_ingested 计数错误");
    const auto accuracies = collect_values(json, R"("occlusion_accuracy_pct":)");
    require(accuracies.size() == 8, "遮挡准确率字段数量错误");
    const auto joint_values = collect_values(json, R"("e_prediction_joint":)");
    require(joint_values.size() == 8, "联合损失字段数量错误");
    const auto diagnostic_values = collect_values(json, R"("diagnostic_zero_cost_joint":)");
    require(diagnostic_values.size() == 8, "遮挡免罚诊断字段数量错误");
    const auto same_hits = collect_values(json, R"("same_surface_hits":)");
    require(same_hits.size() == 8, "激光同面命中字段数量错误");
    for (size_t i = 0; i < 8; ++i) {
        const bool predictive = i % 2 == 1;
        if (predictive) {
            require_near(accuracies[i], 100.0, 1e-6, "CLI DDA 组合遮挡准确率应为 100%");
            require(diagnostic_values[i] >= 0.0 && diagnostic_values[i] < 1e-3, "CLI DDA 组合的免罚诊断值应近零");
            // 参考位姿插值时两值含相同的非零重投影项。
            require_near(joint_values[i] - diagnostic_values[i], 6.0 * 25.0 / 15.0, 1e-12, "CLI 激光遮挡探针截断损失漏计");
            require_near(same_hits[i], 0.0, 1e-12, "CLI DDA 组合同面激光命中应为 0");
        } else {
            require(accuracies[i] < 50.0, "CLI 基线组合遮挡准确率应显著低于 DDA");
            require(joint_values[i] > 1.0 && diagnostic_values[i] > 1.0, "CLI 基线组合应计入错采的代价");
            require_near(same_hits[i], 6.0, 1e-9, "CLI 基线组合同面激光命中应为 6");
        }
        if (i < 4) require_near(joint_values[i], 6.0 * 25.0 / 15.0, 1e-9, "在线双墙隔点抽样应有 6 条满罚及 9 条零罚");
    }
    const auto wall_ms = collect_values(json, R"("predict_wall_ms":)");
    require(wall_ms.size() == 8 && std::all_of(wall_ms.begin(), wall_ms.end(), [](double value) { return std::isfinite(value) && value >= 0.0; }), "predict_wall_ms 应为非负有限数");
    const std::string base = "--stream " + quote;
    require(run_multisensor_cli(binary, base + " --warmup 3 --modes same_voxel --filters verified_only --poses online_pose", out_log, err_log) == 0, "CLI 子集/别名运行失败");
    const std::string subset = read_text_file(out_log);
    require(subset.find(R"("has_ref_tum":false)") != std::string::npos && subset.find(R"("reference_pose_source":null)") != std::string::npos, "CLI 无参考轨迹时顶层字段错误");
    require(count_occurrences(subset, R"("match_mode":)") == 1 && count_occurrences(subset, R"("match_mode":"same_voxel_nearest")") == 1, "CLI 子集模式键错误");
    require(count_occurrences(subset, R"("filter_mode":"verified_only")") == 1 && count_occurrences(subset, R"("pose_source":"online_pose")") == 1, "CLI 子集过滤/位姿键错误");
    require(subset.find(R"("predictive_occlusion_dda")") == std::string::npos && subset.find(R"("ref_pose")") == std::string::npos && subset.find(R"("verified_or_active")") == std::string::npos, "CLI 子集不应输出未选中组合");
    require(run_multisensor_cli(binary, base + " --poses ref_pose", out_log, err_log) == 0, "无参考轨迹时指定 ref_pose 不应报错");
    require(read_text_file(out_log).find(R"("results":{})") != std::string::npos, "无参考轨迹时 ref_pose 组合应被忽略且 results 为空");
    require(run_multisensor_cli(binary, base + " --warmup 3 --poses all", out_log, err_log) == 0, "无参考轨迹时 poses=all 运行失败");
    const std::string online_only = read_text_file(out_log);
    require(count_occurrences(online_only, R"("match_mode":)") == 4 && count_occurrences(online_only, R"("pose_source":"online_pose")") == 4 && online_only.find(R"("pose_source":"ref_pose")") == std::string::npos, "无参考轨迹时 poses=all 应仅输出 online_pose 4 组合");
    require(run_multisensor_cli(binary, base + " --ref-tum " + shell_quote(tum) + " --warmup 3 --poses ref_pose", out_log, err_log) == 0, "仅 ref_pose 运行失败");
    const std::string ref_only = read_text_file(out_log);
    require(count_occurrences(ref_only, R"("pose_source":"ref_pose")") == 4 && ref_only.find(R"("pose_source":"online_pose")") == std::string::npos && count_occurrences(ref_only, R"("match_mode":)") == 4, "poses=ref_pose 应仅输出 ref_pose 4 组合");
    const std::vector<std::string> failing_args = {
        "", // 缺少 --stream
        base + " --unknown-flag 1", base + " --warmup -1", base + " --stride 0", base + " --max-surfaces -1",
        base + " --retain-radius-m -0.5", base + " --retain-radius-m nan", base + " --max-ref-gap-s 0",
        base + " --modes bad", base + " --filters bad", base + " --poses bad", base + " --modes same_voxel,",
        base + " --ref-tum " + shell_quote(temp_path("mrs", "missing.tum")),
    };
    for (const auto &args : failing_args) {
        require(run_multisensor_cli(binary, args, out_log, err_log) != 0, "CLI 未拒绝非法参数: " + args);
        require(read_text_file(err_log).find("评测失败") != std::string::npos, "CLI 错误信息缺少中文说明: " + args);
        require(read_text_file(out_log).empty(), "CLI 失败时不应向 stdout 输出内容: " + args);
    }
    const std::string duplicate_tum = temp_path("mrs", "duplicate.tum");
    write_text_file(duplicate_tum, tum_record(0.0, Vec::Zero()) + tum_record(0.0, Vec::Zero()));
    require(run_multisensor_cli(binary, base + " --ref-tum " + shell_quote(duplicate_tum), out_log, err_log) != 0, "CLI 未拒绝重复时间戳参考轨迹");
    const std::string gap_tum = temp_path("mrs", "gap.tum");
    write_text_file(gap_tum, tum_record(0.0, Vec::Zero()) + tum_record(10.0, Vec(1.0, 0.0, 0.0)));
    require(run_multisensor_cli(binary, base + " --ref-tum " + shell_quote(gap_tum), out_log, err_log) != 0, "CLI 未拒绝超跨度参考轨迹");
    require(run_multisensor_cli(binary, base + " --ref-tum " + shell_quote(gap_tum) + " --max-ref-gap-s 500", out_log, err_log) == 0, "CLI 放宽 --max-ref-gap-s 后应接受大跨度参考轨迹");
    require(count_occurrences(read_text_file(out_log), R"("match_mode":)") == 8, "放宽 --max-ref-gap-s 后未输出 8 组合");
    require(run_multisensor_cli(binary, base + " --allow-legacy-v1 --warmup 3 --modes predictive --filters verified_only --poses online_pose", out_log, err_log) == 0, "CLI --allow-legacy-v1 兼容 v2 流运行失败");
    const std::string legacy_json = read_text_file(out_log);
    require(legacy_json.find(R"("allow_legacy_v1":true)") != std::string::npos && count_occurrences(legacy_json, R"("match_mode":)") == 1, "CLI --allow-legacy-v1 未生效或输出组合错误");
    require(run_multisensor_cli(binary, base + " --ref-tum " + shell_quote(tum) + " --allow-constant-ref", out_log, err_log) != 0, "CLI 未拒绝非常量参考配合 --allow-constant-ref");
    const std::string constant_tum = temp_path("mrs", "constant.tum");
    write_text_file(constant_tum, tum_record(0.0, Vec::Zero()) + tum_record(10.0, Vec::Zero()));
    require(run_multisensor_cli(binary, base + " --ref-tum " + shell_quote(constant_tum) + " --allow-constant-ref --warmup 3", out_log, err_log) == 0, "CLI 未放行 --allow-constant-ref 的恒定参考轨迹");
    require(count_occurrences(read_text_file(out_log), R"("match_mode":)") == 8, "恒定参考通过后未输出 8 组合");
}
} // 匿名命名空间

int main(int argc, char **argv) {
    try {
        const std::string argv0 = argc > 0 ? argv[0] : "";
        check_occlusion_and_oracle_accuracy();
        check_strict_occlusion_margin();
        check_causal_prefix_isolation();
        check_range_covariance_model();
        check_mode_gap_on_occlusion();
        check_visible_plane_parity_and_normal_residual();
        check_cli_json_and_validation(argv0);
        std::cout << "多传感器重投影预测验收检查通过" << std::endl;
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "多传感器重投影预测验收失败：" << error.what() << std::endl;
        return 1;
    }
}
