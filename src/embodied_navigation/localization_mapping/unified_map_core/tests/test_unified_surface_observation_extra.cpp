#include "embodied_navigation/unified_map_core/prediction_evaluator.hpp"
#include "embodied_navigation/unified_map_core/retractable_lag.hpp"
#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"
#include "embodied_navigation/unified_map_core/surface_observation.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace embodied_navigation::unified_map;

namespace {

using Vec = Eigen::Vector3d;
using Vec2 = Eigen::Vector2d;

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

std::string temp_path(const std::string &name) {
    static const std::string prefix = []() {
        std::random_device rd;
        return "umc_obs_extra_" + std::to_string(rd()) + "_" + std::to_string(rd()) + "_";
    }();
    return (std::filesystem::temp_directory_path() / (prefix + name)).string();
}

std::vector<char> read_bytes(const std::string &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("无法读取临时观测流文件");
    }
    return std::vector<char>(std::istreambuf_iterator<char>(input),
                             std::istreambuf_iterator<char>());
}

void write_bytes(const std::string &path, const std::vector<char> &bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("无法写入临时观测流文件");
    }
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!output) {
        throw std::runtime_error("写入临时观测流文件失败");
    }
}

std::vector<Vec> wall_grid(double x0, double y0, double z) {
    std::vector<Vec> points;
    for (int iy = 0; iy < 5; ++iy) {
        for (int ix = 0; ix < 5; ++ix) {
            points.emplace_back(x0 + 0.1 * ix, y0 + 0.1 * iy, z);
        }
    }
    return points;
}

ObservationFrameRecord make_plane_frame(uint64_t keyframe_id, int64_t stamp_ns,
                                       const std::vector<Vec> &points, uint64_t surface_id,
                                       bool admitted = true) {
    ObservationFrameRecord frame;
    frame.scan_seq = keyframe_id;
    frame.keyframe_id = keyframe_id;
    frame.stamp_ns = stamp_ns;
    frame.T_W_I = Eigen::Isometry3d::Identity();
    frame.map_lidar_admitted = admitted;
    for (const auto &point : points) {
        ObservationFrameRecord::LidarPointObs observation;
        observation.surface_id = surface_id;
        observation.point_I = point;
        observation.point_W = point;
        observation.is_static = true;
        frame.lidar_points.push_back(observation);
    }
    return frame;
}

void check_wall_covariance_symmetry() {
    UnifiedMapConfig config;
    config.active_min_hits = 1;
    config.verify_min_hits = 1;
    config.verify_span_ns = 0;
    UnifiedReversibleMap map(config);
    KeyframeObservationBatch batch;
    batch.keyframe_id = 1;
    batch.stamp_ns = 0;
    batch.T_W_I = Eigen::Isometry3d::Identity();
    const Vec horizontal_center(1.25, 0.25, 0.25);
    const Vec vertical_center(0.25, 0.25, 0.25);
    const uint64_t horizontal_id = encode_surface_id_from_point(horizontal_center, 0.5, 0);
    const uint64_t vertical_id = encode_surface_id_from_point(vertical_center, 0.5, 0);
    KeyframeObservationBatch::SurfacePointsI horizontal;
    horizontal.surface_id = horizontal_id;
    for (int iy = 0; iy < 5; ++iy) {
        for (int ix = 0; ix < 5; ++ix) {
            horizontal.points_I.emplace_back(1.05 + 0.1 * ix, 0.05 + 0.1 * iy, 0.25);
        }
    }
    KeyframeObservationBatch::SurfacePointsI vertical;
    vertical.surface_id = vertical_id;
    for (int iz = 0; iz < 5; ++iz) {
        for (int iy = 0; iy < 5; ++iy) {
            vertical.points_I.emplace_back(0.25, 0.05 + 0.1 * iy, 0.05 + 0.1 * iz);
        }
    }
    batch.lidar_clusters = {horizontal, vertical};
    require(map.ingest_keyframe(batch), "水平面和竖直面批次未被底图采纳");
    const auto h_surface = map.get_surface(horizontal_id);
    const auto v_surface = map.get_surface(vertical_id);
    require(h_surface && v_surface && h_surface->plane_valid && v_surface->plane_valid,
            "平面有效标记未写入或未拷贝");
    require(h_surface->version >= 3 && v_surface->version >= 3, "表面版本号未正确拷贝");
    const Vec h_normal = h_surface->normal_W.normalized();
    const Vec v_normal = v_surface->normal_W.normalized();
    require(std::abs(std::abs(h_normal.z()) - 1.0) < 1e-6 &&
                std::abs(std::abs(v_normal.x()) - 1.0) < 1e-6,
            "水平面与竖直墙法向错误");
    const double h_var = h_normal.dot(h_surface->cov_3x3 * h_normal);
    const double v_var = v_normal.dot(v_surface->cov_3x3 * v_normal);
    require_near(h_var, v_var, 1e-9, "世界系协方差未使水平与竖直法向方差一致");
    require(h_var < 0.01 && v_var < 0.01, "世界系协方差退化为硬编码切向方差");
    const double h_nis = 0.1 * 0.1 / (0.03 * 0.03 + std::max(1e-6, h_var));
    const double v_nis = 0.1 * 0.1 / (0.03 * 0.03 + std::max(1e-6, v_var));
    require_near(h_nis, v_nis, 1e-9, "0.1m 法向残差下水平与竖直 NIS 不一致");
}

double wall_texture(const Vec &point) {
    return 128.0 + 40.0 * std::sin(6.0 * point.x()) + 30.0 * std::cos(5.0 * point.y());
}

GrayImageView render_wall_image(double plane_z) {
    GrayImageView image;
    image.width = 100;
    image.height = 100;
    image.intensities.resize(10000);
    for (int v = 0; v < 100; ++v) {
        for (int u = 0; u < 100; ++u) {
            const double ray_x = (u - 50.0) / 80.0;
            const double ray_y = (v - 50.0) / 80.0;
            const Vec point(ray_x * plane_z, ray_y * plane_z, plane_z);
            image.intensities[static_cast<size_t>(v) * 100 + u] =
                static_cast<float>(wall_texture(point));
        }
    }
    return image;
}

VisualPatchObservation make_wall_patch(uint64_t surface_id, uint64_t keyframe_id, int64_t stamp_ns,
                                      double plane_z) {
    VisualPatchObservation patch;
    patch.surface_id = surface_id;
    patch.visual_point_id = 7;
    patch.keyframe_id = keyframe_id;
    patch.stamp_ns = stamp_ns;
    patch.point_W = Vec(0.25, 0.25, plane_z);
    patch.normal_W = Vec(0.0, 0.0, 1.0);
    patch.fx = 80.0;
    patch.fy = 80.0;
    patch.cx = 50.0;
    patch.cy = 50.0;
    patch.T_C_W = Eigen::Isometry3d::Identity();
    patch.uv_px = Vec2(80.0 * 0.25 / plane_z + 50.0, 80.0 * 0.25 / plane_z + 50.0);
    patch.patch_side = 8;
    patch.exposure_a = 1.0;
    patch.exposure_b = 0.0;
    patch.intensity_sigma = 4.0;
    const int side = patch.patch_side;
    for (int py = 0; py < side; ++py) {
        for (int px = 0; px < side; ++px) {
            const double dx = px - 0.5 * static_cast<double>(side - 1);
            const double dy = py - 0.5 * static_cast<double>(side - 1);
            const double ray_x = (patch.uv_px.x() + dx - patch.cx) / patch.fx;
            const double ray_y = (patch.uv_px.y() + dy - patch.cy) / patch.fy;
            const Vec point(ray_x * plane_z, ray_y * plane_z, plane_z);
            patch.ref_patch.push_back(static_cast<float>(wall_texture(point)));
        }
    }
    return patch;
}

void check_visual_probe_independent_of_current_frame_patches() {
    constexpr double kPlaneZ = 2.1;
    const std::vector<Vec> points = wall_grid(0.05, 0.05, kPlaneZ);
    const uint64_t surface_id = encode_surface_id_from_point(Vec(0.25, 0.25, kPlaneZ), 0.5, 0);
    ObservationFrameRecord frame0 = make_plane_frame(1, 0, points, surface_id, true);
    frame0.visual_patches.push_back(make_wall_patch(surface_id, 1, 0, kPlaneZ));
    ObservationFrameRecord frame1;
    frame1.scan_seq = 2;
    frame1.keyframe_id = 2;
    frame1.stamp_ns = 100000000LL;
    frame1.T_W_I = Eigen::Isometry3d::Identity();
    frame1.T_C_W = Eigen::Isometry3d::Identity();
    frame1.fx = 80.0;
    frame1.fy = 80.0;
    frame1.cx = 50.0;
    frame1.cy = 50.0;
    frame1.has_camera = true;
    frame1.heldout_gray_image = render_wall_image(kPlaneZ);
    PredictionEvalConfig config;
    config.warmup_frames = 1;
    config.ledger_config.map_config.active_min_hits = 1;
    config.ledger_config.map_config.verify_min_hits = 1;
    config.ledger_config.map_config.verify_span_ns = 0;
    const HeldOutPredictionEvaluator evaluator(config);
    ObservationFrameRecord frame_with_patch = frame1;
    frame_with_patch.visual_patches.push_back(
        make_wall_patch(surface_id, 2, frame1.stamp_ns, kPlaneZ));
    const PredictionEvalMetrics empty_metrics =
        evaluator.evaluate_stream(std::vector<ObservationFrameRecord>{frame0, frame1});
    const PredictionEvalMetrics patch_metrics = evaluator.evaluate_stream(
        std::vector<ObservationFrameRecord>{frame0, frame_with_patch});
    require(empty_metrics.visual_total_probes == 1 && empty_metrics.visual_matched_probes == 1,
            "清空当前帧视觉块后地图内视觉探针未保留或未匹配");
    require(empty_metrics.visual_coverage_pct == patch_metrics.visual_coverage_pct &&
                empty_metrics.visual_photometric_rmse == patch_metrics.visual_photometric_rmse &&
                empty_metrics.visual_mean_zncc == patch_metrics.visual_mean_zncc &&
                empty_metrics.e_prediction_joint == patch_metrics.e_prediction_joint,
            "当前帧视觉块影响了留出视觉探针选择");
    require(empty_metrics.visual_photometric_rmse < 2.0, "因果视觉预测光度误差过大");
}

void check_admission_excludes_dynamic_and_unadmitted() {
    SurfaceLedgerConfig config;
    config.map_config.active_min_hits = 1;
    config.map_config.verify_min_hits = 1;
    config.map_config.verify_span_ns = 0;
    UnifiedSurfaceLedger ledger(config);
    const std::vector<Vec> static_points = wall_grid(0.05, 0.05, 0.0);
    const std::vector<Vec> dynamic_points = wall_grid(2.05, 0.05, 0.0);
    const std::vector<Vec> unadmitted_points = wall_grid(4.05, 0.05, 0.0);
    const uint64_t static_id = encode_surface_id_from_point(Vec(0.25, 0.25, 0.0), 0.5, 0);
    const uint64_t dynamic_id = encode_surface_id_from_point(Vec(2.25, 0.25, 0.0), 0.5, 0);
    const uint64_t unadmitted_id = encode_surface_id_from_point(Vec(4.25, 0.25, 0.0), 0.5, 0);
    ObservationFrameRecord frame1 = make_plane_frame(1, 1000000, {}, static_id, true);
    for (const auto &point : static_points) {
        ObservationFrameRecord::LidarPointObs observation;
        observation.surface_id = static_id;
        observation.point_I = point;
        observation.point_W = point;
        observation.is_static = true;
        frame1.lidar_points.push_back(observation);
    }
    for (const auto &point : dynamic_points) {
        ObservationFrameRecord::LidarPointObs observation;
        observation.surface_id = dynamic_id;
        observation.point_I = point;
        observation.point_W = point;
        observation.is_static = false;
        frame1.lidar_points.push_back(observation);
    }
    (void)ledger.ingest_observation_frame(frame1);
    FusedSurfaceEstimate estimate;
    require(ledger.lookup_surface(static_id, estimate) && estimate.plane_valid,
            "真实静态点未建立有效正几何表面");
    require(!ledger.lookup_surface(dynamic_id, estimate), "动态点被写成正几何表面");
    ObservationFrameRecord frame2 =
        make_plane_frame(2, 2000000, unadmitted_points, unadmitted_id, false);
    (void)ledger.ingest_observation_frame(frame2);
    require(!ledger.lookup_surface(unadmitted_id, estimate),
            "未准入纯穿空帧的探针点被写成正几何");
    const auto summary = ledger.lifecycle_summary();
    require(summary.candidate + summary.active + summary.verified + summary.disputed +
                    summary.archived == 1,
            "正几何表面数量受到动态点或未准入帧污染");
}

void check_explicit_retire_immediate_and_ref_ray_reintersection() {
    const std::vector<Vec> points = wall_grid(0.05, 0.05, 0.0);
    const uint64_t surface_id = encode_surface_id_from_point(Vec(0.25, 0.25, 0.0), 0.5, 0);
    {
        PredictionEvalConfig config;
        config.warmup_frames = 2;
        config.filter_mode = SurfaceFilterMode::VerifiedOrActive;
        config.ledger_config.map_config.active_min_hits = 1;
        config.ledger_config.map_config.verify_min_hits = 1;
        config.ledger_config.map_config.verify_span_ns = 0;
        const ObservationFrameRecord frame0 = make_plane_frame(1, 0, points, surface_id, true);
        ObservationFrameRecord frame1;
        frame1.scan_seq = 2;
        frame1.keyframe_id = 2;
        frame1.stamp_ns = 100000000LL;
        frame1.T_W_I = Eigen::Isometry3d::Identity();
        frame1.retired_surface_ids = {surface_id};
        const ObservationFrameRecord frame2 =
            make_plane_frame(3, 200000000LL, points, surface_id, true);
        const PredictionEvalMetrics metrics =
            HeldOutPredictionEvaluator(config).evaluate_stream({frame0, frame1, frame2});
        require(metrics.lidar_total_probes == points.size(), "显式退役探针总数错误");
        require(metrics.lidar_matched_probes == 0, "显式退役未立即使匹配降至 0/N");
        require(metrics.scorable && std::abs(metrics.e_prediction_joint - 25.0) < 1e-9,
                "显式退役失配联合预测误差错误");
    }
    {
        PredictionEvalConfig config;
        config.warmup_frames = 3;
        config.filter_mode = SurfaceFilterMode::VerifiedOrActive;
        config.ledger_config.map_config.verify_min_hits = 3;
        config.ledger_config.map_config.verify_span_ns = 0;
        const std::vector<Vec> reference_points = wall_grid(0.05, 0.05, 0.5);
        Eigen::Isometry3d drift = Eigen::Isometry3d::Identity();
        drift.translation() = Vec(0.0, 0.0, -0.1);
        std::vector<ObservationFrameRecord> frames;
        std::vector<Eigen::Isometry3d> reference_poses;
        for (int i = 0; i < 3; ++i) {
            ObservationFrameRecord frame;
            frame.scan_seq = static_cast<uint64_t>(i);
            frame.keyframe_id = static_cast<uint64_t>(i + 1);
            frame.stamp_ns = static_cast<int64_t>(i) * 100000000LL;
            frame.T_W_I = drift;
            frame.map_lidar_admitted = true;
            for (const auto &point : reference_points) {
                ObservationFrameRecord::LidarPointObs observation;
                observation.surface_id =
                    encode_surface_id_from_point(drift * point, 0.5, 0);
                observation.point_I = point;
                observation.point_W = drift * point;
                observation.is_static = true;
                frame.lidar_points.push_back(observation);
            }
            frames.push_back(frame);
            reference_poses.push_back(Eigen::Isometry3d::Identity());
        }
        ObservationFrameRecord frame3;
        frame3.scan_seq = 3;
        frame3.keyframe_id = 4;
        frame3.stamp_ns = 300000000LL;
        frame3.T_W_I = drift;
        frame3.map_lidar_admitted = false;
        RawRayEvidence ray;
        ray.keyframe_id = 4;
        ray.surface_id = encode_surface_id_from_point(drift * Vec(0.25, 0.25, 0.5), 0.5, 0);
        ray.stamp_ns = frame3.stamp_ns;
        ray.origin_I = Vec(0.25, 0.25, -1.0);
        ray.hit_point_I = Vec(0.25, 0.25, 2.0);
        ray.is_hit = false;
        frame3.rays.push_back(ray);
        frames.push_back(frame3);
        reference_poses.push_back(Eigen::Isometry3d::Identity());
        const PredictionEvalMetrics metrics =
            HeldOutPredictionEvaluator(config).evaluate_stream(frames, &reference_poses);
        require(metrics.final_lifecycle.disputed == 1 && metrics.final_lifecycle.archived == 0 &&
                    metrics.final_lifecycle.verified == 0,
                "ref_pose 负射线未重求交穿透 0.1m 平移后的平面");
    }
}

void check_v2_stream_and_validation(const std::string &argv0) {
    const std::string stream_path = temp_path("v2_stream.umcobs");
    ObservationFrameRecord frame0;
    frame0.scan_seq = 0;
    frame0.keyframe_id = 1;
    frame0.stamp_ns = 0;
    ObservationFrameRecord frame1;
    frame1.scan_seq = 1;
    frame1.keyframe_id = 2;
    frame1.stamp_ns = 1000000;
    {
        ObservationStreamWriter writer(stream_path);
        writer.write_frame(frame0);
        writer.write_frame(frame1);
        writer.finish();
    }
    const std::vector<char> bytes = read_bytes(stream_path);
    require(bytes.size() > 12, "v2 观测流过短");
    require(std::string(bytes.end() - 12, bytes.end() - 8) == "UEOF", "v2 流尾收据缺失");
    const std::string truncated_path = temp_path("v2_no_footer.umcobs");
    write_bytes(truncated_path, std::vector<char>(bytes.begin(), bytes.end() - 12));
    require_throws<std::runtime_error>([&]() {
        (void)ObservationStreamReader::load_all(truncated_path);
    }, "v2 整帧边界截断（缺失流尾）未拒绝");
    {
        PredictionEvalConfig config;
        config.warmup_frames = 0;
        ObservationFrameRecord duplicate = frame0;
        duplicate.stamp_ns = 10;
        require_throws<std::invalid_argument>([&]() {
            (void)HeldOutPredictionEvaluator(config).evaluate_stream({frame0, duplicate});
        }, "重复非零关键帧未拒绝");
    }
    {
        PredictionEvalConfig config;
        config.warmup_frames = 0;
        ObservationFrameRecord earlier = frame0;
        ObservationFrameRecord later = frame1;
        earlier.keyframe_id = 1;
        earlier.stamp_ns = 100;
        later.keyframe_id = 2;
        later.stamp_ns = 99;
        require_throws<std::invalid_argument>([&]() {
            (void)HeldOutPredictionEvaluator(config).evaluate_stream({earlier, later});
        }, "倒序时间戳未拒绝");
    }
    {
        PredictionEvalConfig config;
        config.warmup_frames = 0;
        std::vector<ObservationFrameRecord> one_frame{frame0};
        std::vector<Eigen::Isometry3d> wrong_size;
        require_throws<std::invalid_argument>([&]() {
            (void)HeldOutPredictionEvaluator(config).evaluate_stream(one_frame, &wrong_size);
        }, "参考位姿数量不一致未拒绝");
    }
    const std::string output_path = temp_path("cli_negative.log");
    const auto self = std::filesystem::absolute(argv0);
    const auto eval_exe = self.parent_path() / "eval_surface_prediction";
    require(std::filesystem::exists(eval_exe), "评测可执行文件不存在");
    const std::string command_warmup = "\"" + eval_exe.string() + "\" --stream \"" +
                                      stream_path + "\" --warmup -1 > \"" + output_path +
                                      "\" 2>&1";
    require(std::system(command_warmup.c_str()) != 0, "CLI 负号 warmup 未被拒绝");
    const std::string command_stride = "\"" + eval_exe.string() + "\" --stream \"" +
                                      stream_path + "\" --stride -2 > \"" + output_path +
                                      "\" 2>&1";
    require(std::system(command_stride.c_str()) != 0, "CLI 负号 stride 未被拒绝");
    const std::string command_gap = "\"" + eval_exe.string() + "\" --stream \"" +
                                    stream_path + "\" --max-ref-gap-s -1 > \"" + output_path +
                                    "\" 2>&1";
    require(std::system(command_gap.c_str()) != 0, "CLI 负号 max-ref-gap-s 未被拒绝");
    std::filesystem::remove(stream_path);
    std::filesystem::remove(truncated_path);
    std::filesystem::remove(output_path);
}

void check_surface_id_bijection() {
    constexpr int64_t k20 = 1LL << 20;
    constexpr int64_t k19 = 1LL << 19;
    for (uint8_t slot = 0; slot < 8; ++slot) {
        const int64_t limit = slot == 0 ? k20 : k19;
        const std::array<int64_t, 4> values{-limit, limit - 1, -17, 31};
        for (int64_t x : values) {
            for (int64_t y : values) {
                for (int64_t z : values) {
                    const uint64_t id = encode_surface_id(VoxelKey{x, y, z}, slot);
                    require(is_valid_surface_id(id), "编码结果不是有效表面编号");
                    if (slot == 0) {
                        require((id >> 63) == 1, "槽位 0 的 bit63 未置位");
                    } else {
                        require((id >> 60) == slot, "扩展槽位的高位槽位编码错误");
                    }
                    VoxelKey decoded{};
                    uint8_t decoded_slot = 255;
                    require(decode_surface_id(id, decoded, decoded_slot), "有效表面编号解码失败");
                    require(decoded == VoxelKey{x, y, z} && decoded_slot == slot,
                            "表面编号编解码不互逆");
                }
            }
        }
    }
    require_throws<std::out_of_range>([]() {
        (void)encode_surface_id(VoxelKey{k20, 0, 0}, 0);
    }, "槽位 0 正向越界未抛出 out_of_range");
    require_throws<std::out_of_range>([]() {
        (void)encode_surface_id(VoxelKey{0, -k20 - 1, 0}, 0);
    }, "槽位 0 负向越界未抛出 out_of_range");
    require_throws<std::out_of_range>([]() {
        (void)encode_surface_id(VoxelKey{0, 0, k19}, 7);
    }, "扩展槽位正向越界未抛出 out_of_range");
    require_throws<std::out_of_range>([]() {
        (void)encode_surface_id(VoxelKey{-k19 - 1, 0, 0}, 1);
    }, "扩展槽位负向越界未抛出 out_of_range");
    require_throws<std::out_of_range>([]() {
        (void)encode_surface_id(VoxelKey{0, 0, 0}, 8);
    }, "槽位大于 7 未抛出 out_of_range");
    VoxelKey decoded{};
    uint8_t decoded_slot = 0;
    require(!decode_surface_id(0, decoded, decoded_slot), "零表面编号未被判定无效");
    require(!is_valid_surface_id(0), "零表面编号应无效");
    for (double voxel_size : {0.25, 0.5, 1.0}) {
        for (int i = 0; i < 64; ++i) {
            const Vec point(0.137 * i - 6.0, 0.071 * i + 2.0, -0.053 * i + 1.5);
            const uint64_t id = encode_surface_id_from_point(point, voxel_size, 0);
            require(id == UnifiedReversibleMap::pack_grid_surface_id(point, voxel_size),
                    "槽位 0 与 pack_grid_surface_id 未逐位一致");
            const double inv_vs = 1.0 / std::max(1e-3, voxel_size);
            const VoxelKey expected{static_cast<int64_t>(std::floor(point.x() * inv_vs)),
                                    static_cast<int64_t>(std::floor(point.y() * inv_vs)),
                                    static_cast<int64_t>(std::floor(point.z() * inv_vs))};
            VoxelKey point_decoded{};
            uint8_t point_slot = 1;
            require(decode_surface_id(id, point_decoded, point_slot) && point_slot == 0 &&
                    point_decoded == expected,
                    "点编码表面编号解码结果错误");
        }
    }
    require_throws<std::invalid_argument>([]() {
        (void)encode_surface_id_from_point(Vec(std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0));
    }, "非有限点未抛出 invalid_argument");
    require_throws<std::invalid_argument>([]() {
        (void)encode_surface_id_from_point(Vec(0.0, std::numeric_limits<double>::infinity(), 0.0));
    }, "无穷点未抛出 invalid_argument");
    for (double bad : {0.0, -0.5, std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity()}) {
        require_throws<std::invalid_argument>([&]() {
            (void)encode_surface_id_from_point(Vec::Zero(), bad);
        }, "非法体素步长未抛出 invalid_argument");
    }
    require_throws<std::out_of_range>([]() {
        (void)encode_surface_id_from_point(Vec(1e9, 0.0, 0.0), 1.0);
    }, "超范围点未抛出 out_of_range");
}
void check_zero_exposure_passthrough() {
    // 零曝光直通下保留 1e8 与 1e-6 并存的先验信息，禁止舍入清理误削极小正特征值。
    PatchGram prior = PatchGram::Zero();
    prior(0, 0) = 1e8; prior(1, 1) = 1e-6; prior(2, 2) = 1.0;
    const PoseGram filtered = eliminate_exposure(prior); // 零曝光直通路径
    require_near(filtered(0, 0), 1e8, 1e-6, "零曝光直通破坏大尺度先验");
    require_near(filtered(1, 1), 1e-6, 1e-18, "零曝光直通误削极小正特征值");
}

} // 匿名命名空间

void run_unified_surface_observation_extra_tests(const std::string &argv0) {
    check_surface_id_bijection();
    check_wall_covariance_symmetry();
    check_visual_probe_independent_of_current_frame_patches();
    check_admission_excludes_dynamic_and_unadmitted();
    check_explicit_retire_immediate_and_ref_ray_reintersection();
    check_zero_exposure_passthrough();
    check_v2_stream_and_validation(argv0);
}
