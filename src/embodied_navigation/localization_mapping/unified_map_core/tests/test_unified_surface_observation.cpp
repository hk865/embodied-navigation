#include "embodied_navigation/unified_map_core/prediction_evaluator.hpp"
#include "embodied_navigation/unified_map_core/retractable_lag.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"
#include "embodied_navigation/unified_map_core/surface_observation.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace embodied_navigation::unified_map;
void run_unified_surface_observation_extra_tests(const std::string &argv0);
void run_unified_surface_observation_core_tests();
void run_unified_surface_observation_ledger_tests(const std::string &argv0);
void run_unified_surface_observation_eval_tests(const std::string &argv0);
void run_unified_surface_observation_guard_tests(const std::string &argv0);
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
        return "umc_obs_" + std::to_string(rd()) + "_" + std::to_string(rd()) + "_";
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
std::vector<Vec> voxel_plane_points() {
    std::vector<Vec> points;
    for (int y = 0; y < 5; ++y) {
        for (int x = 0; x < 5; ++x) {
            points.emplace_back(0.05 + 0.1 * x, 0.05 + 0.1 * y, 0.0);
        }
    }
    return points;
}
VisualPatchObservation make_test_patch(uint64_t surface_id, uint64_t visual_point_id,
                                       uint64_t keyframe_id, int64_t stamp_ns, float fill) {
    VisualPatchObservation patch;
    patch.surface_id = surface_id;
    patch.visual_point_id = visual_point_id;
    patch.keyframe_id = keyframe_id;
    patch.stamp_ns = stamp_ns;
    patch.point_W = Vec(0.25, 0.25, 0.0);
    patch.normal_W = Vec(0.0, 0.0, 1.0);
    patch.fx = 100.0;
    patch.fy = 100.0;
    patch.cx = 50.0;
    patch.cy = 50.0;
    patch.patch_side = 8;
    patch.ref_patch.assign(64, fill);
    return patch;
}
ObservationFrameRecord make_plane_frame(uint64_t keyframe_id, int64_t stamp_ns,
                                       const std::vector<Vec> &points, uint64_t surface_id) {
    ObservationFrameRecord frame;
    frame.scan_seq = keyframe_id;
    frame.keyframe_id = keyframe_id;
    frame.stamp_ns = stamp_ns;
    frame.T_W_I = Eigen::Isometry3d::Identity();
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
void check_ledger_lifecycle_and_persistence() {
    SurfaceLedgerConfig config;
    config.map_config.verify_span_ns = 0;
    config.map_config.verify_min_hits = 3;
    config.max_visual_obs_per_surface = 3;
    config.max_semantic_classes = 2;
    UnifiedSurfaceLedger ledger(config);
    const double voxel_size = config.map_config.voxel_size_m;
    const std::vector<Vec> points = voxel_plane_points();
    const uint64_t surface_id = encode_surface_id_from_point(Vec(0.25, 0.25, 0.0), voxel_size, 0);
    const auto add_lidar = [&](ObservationFrameRecord &frame) {
        for (const auto &point : points) {
            ObservationFrameRecord::LidarPointObs observation;
            observation.surface_id = surface_id;
            observation.point_I = point;
            observation.point_W = point;
            observation.is_static = true;
            frame.lidar_points.push_back(observation);
        }
    };
    ObservationFrameRecord frame1 = make_plane_frame(1, 1000000, {}, surface_id);
    add_lidar(frame1);
    frame1.visual_patches.push_back(make_test_patch(surface_id, 11, 1, frame1.stamp_ns, 1.0F));
    frame1.semantic_updates.emplace_back(surface_id, SemanticEvidence{1, -0.2F, 1});
    (void)ledger.ingest_observation_frame(frame1);
    FusedSurfaceEstimate surface;
    SurfaceRevisitRecord revisit;
    require(ledger.lookup_surface(surface_id, surface, &revisit), "首帧后表面应可查询");
    require(surface.state == LifecycleState::Candidate, "首帧应保持 Candidate");
    require(revisit.first_seen_ns == frame1.stamp_ns && revisit.last_seen_ns == frame1.stamp_ns &&
                revisit.observation_epochs == 1 && revisit.last_keyframe_id == 1,
            "首次重访记录错误");
    require(ledger.visual_observations_for_surface(surface_id).size() == 1,
            "首帧视觉块未入账");
    ObservationFrameRecord frame2 = make_plane_frame(2, 2000000, {}, surface_id);
    add_lidar(frame2);
    frame2.visual_patches.push_back(make_test_patch(surface_id, 21, 2, frame2.stamp_ns, 2.0F));
    frame2.visual_patches.push_back(make_test_patch(surface_id, 22, 2, frame2.stamp_ns, 2.5F));
    frame2.semantic_updates.emplace_back(surface_id, SemanticEvidence{1, -0.1F, 2});
    frame2.semantic_updates.emplace_back(surface_id, SemanticEvidence{2, -0.3F, 1});
    (void)ledger.ingest_observation_frame(frame2);
    require(ledger.lookup_surface(surface_id, surface, &revisit) &&
                surface.state == LifecycleState::Active,
            "第二帧应晋升 Active");
    require(revisit.observation_epochs == 2, "跨关键帧未累计观测轮次");
    require(ledger.visual_observations_for_surface(surface_id).size() == 3,
            "视觉块容量未按上限保留");
    ObservationFrameRecord frame3 = make_plane_frame(3, 3000000, {}, surface_id);
    add_lidar(frame3);
    frame3.visual_patches.push_back(make_test_patch(surface_id, 31, 3, frame3.stamp_ns, 3.0F));
    frame3.semantic_updates.emplace_back(surface_id, SemanticEvidence{3, -0.05F, 1});
    frame3.semantic_updates.emplace_back(surface_id, SemanticEvidence{1, -0.1F, 1});
    (void)ledger.ingest_observation_frame(frame3);
    require(ledger.lookup_surface(surface_id, surface, &revisit) &&
                surface.state == LifecycleState::Verified,
            "第三帧应晋升 Verified");
    require(ledger.lifecycle_summary().verified == 1, "生命周期统计未反映 Verified");
    const auto visual = ledger.visual_observations_for_surface(surface_id);
    require(visual.size() == 3 && visual.front().visual_point_id == 21 &&
                visual.back().visual_point_id == 31,
            "视觉块有界淘汰最旧记录错误");
    const auto semantic = ledger.semantic_evidence_for_surface(surface_id);
    require(semantic.size() == 2 && semantic[0].class_id == 3 && semantic[1].class_id == 1,
            "语义 top-K 排序或裁剪错误");
    require(semantic[1].hits == 4, "同类别语义 hits 未累加");
    require(revisit.observation_epochs == 3 && revisit.last_keyframe_id == 3,
            "第三帧重访记录错误");
    ObservationFrameRecord frame4 = make_plane_frame(4, 4000000, {}, surface_id);
    RawRayEvidence ray;
    ray.keyframe_id = 4;
    ray.surface_id = surface_id;
    ray.stamp_ns = frame4.stamp_ns;
    ray.origin_I = Vec(0.25, 0.25, -2.0);
    ray.hit_point_I = Vec(0.25, 0.25, 4.0);
    ray.is_hit = false;
    frame4.rays.push_back(ray);
    frame4.retired_surface_ids = {surface_id, surface_id};
    (void)ledger.ingest_observation_frame(frame4);
    require(ledger.lookup_surface(surface_id, surface, &revisit) &&
                surface.state == LifecycleState::Archived &&
                ledger.map().get_surface(surface_id)->state == LifecycleState::Disputed,
            "显式退役未即时生效或穿空未进入 Disputed");
    const auto drained4 = ledger.drain_retired_surface_ids();
    require(drained4.size() == 1 && drained4[0] == surface_id,
            "退役队列未按唯一 SurfaceId 出队一次");
    require(ledger.drain_retired_surface_ids().empty(), "退役队列排空后仍有残留");
    require(ledger.visual_observations_for_surface(surface_id).size() == 3 &&
                ledger.semantic_evidence_for_surface(surface_id).size() == 2,
            "生命周期迁移清空了视觉或语义证据");
    require(revisit.first_seen_ns == frame1.stamp_ns && revisit.last_seen_ns == frame3.stamp_ns &&
                revisit.free_pass_epochs == 1,
            "负穿空破坏正观测时间或未累计穿空轮次");
    ObservationFrameRecord frame5 = make_plane_frame(5, 5000000, {}, surface_id);
    frame5.rays.push_back(ray);
    frame5.rays.back().keyframe_id = 5;
    frame5.rays.back().stamp_ns = frame5.stamp_ns;
    (void)ledger.ingest_observation_frame(frame5);
    require(ledger.lookup_surface(surface_id, surface) &&
                surface.state == LifecycleState::Archived,
            "二次穿空后未归档");
    const auto drained5 = ledger.drain_retired_surface_ids();
    require(drained5.size() == 1 && drained5[0] == surface_id, "归档迁移未唯一入队");
    require(ledger.lifecycle_summary().archived == 1 && ledger.lifecycle_summary().disputed == 0,
            "归档后生命周期统计错误");
    const uint64_t other_id = encode_surface_id_from_point(Vec(2.25, 2.25, 0.0), voxel_size, 0);
    const size_t keyframes_before = ledger.lifecycle_summary().keyframes;
    ObservationFrameRecord frame6 = make_plane_frame(0, 6000000, {}, other_id);
    frame6.visual_patches.push_back(make_test_patch(other_id, 61, 0, frame6.stamp_ns, 6.0F));
    frame6.semantic_updates.emplace_back(other_id, SemanticEvidence{7, -0.7F, 2});
    frame6.retired_surface_ids = {other_id, other_id};
    (void)ledger.ingest_observation_frame(frame6);
    require(ledger.visual_observations_for_surface(other_id).size() == 1 &&
                ledger.semantic_evidence_for_surface(other_id).size() == 1,
            "静态帧视觉或语义更新未入账");
    require(ledger.lifecycle_summary().keyframes == keyframes_before,
            "静态帧错误改写地图关键帧计数");
    const auto drained6 = ledger.drain_retired_surface_ids();
    require(drained6.size() == 1 && drained6[0] == other_id, "显式退役编号未唯一入队");
}
ObservationFrameRecord make_rich_frame() {
    ObservationFrameRecord frame;
    frame.scan_seq = 7;
    frame.keyframe_id = 11;
    frame.stamp_ns = 123456789;
    frame.T_W_I.linear() = Eigen::AngleAxisd(0.4, Vec(1.0, 2.0, 3.0).normalized()).toRotationMatrix();
    frame.T_W_I.translation() = Vec(1.5, -2.25, 0.75);
    frame.T_C_W.linear() = Eigen::AngleAxisd(-0.7, Vec(-2.0, 1.0, 0.5).normalized()).toRotationMatrix();
    frame.T_C_W.translation() = Vec(-0.5, 3.25, 1.25);
    frame.fx = 120.5;
    frame.fy = 121.5;
    frame.cx = 80.25;
    frame.cy = 60.75;
    frame.has_camera = true;
    frame.map_lidar_admitted = false;
    frame.calibration_revision = 5;
    frame.exposure_a = 1.25;
    frame.exposure_b = -3.5;
    ObservationFrameRecord::LidarPointObs point;
    point.surface_id = 0x123456789ULL;
    point.point_I = Vec(0.1, 0.2, 0.3);
    point.point_W = Vec(0.4, 0.5, 0.6);
    point.is_static = true;
    frame.lidar_points.push_back(point);
    point.surface_id = 0x987654321ULL;
    point.point_I = Vec(-1.0, 2.0, -3.0);
    point.is_static = false;
    frame.lidar_points.push_back(point);
    RawRayEvidence ray;
    ray.keyframe_id = 11;
    ray.surface_id = 0x123456789ULL;
    ray.stamp_ns = 123456000;
    ray.origin_I = Vec(0.0, 0.0, -1.0);
    ray.hit_point_I = Vec(0.3, 0.4, 5.0);
    ray.is_hit = false;
    ray.pose_valid = true;
    ray.extrinsic_valid = true;
    ray.in_fov = false;
    ray.calibration_revision = 3;
    frame.rays.push_back(ray);
    VisualPatchObservation patch;
    patch.surface_id = 0x123456789ULL;
    patch.visual_point_id = 99;
    patch.keyframe_id = 11;
    patch.stamp_ns = frame.stamp_ns;
    patch.point_W = Vec(0.4, 0.5, 0.6);
    patch.normal_W = Vec(0.0, 0.0, 1.0);
    patch.uv_px = Vec2(41.5, 37.25);
    patch.grad_uv = Vec2(1.5, -2.5);
    patch.fx = 120.5;
    patch.fy = 121.5;
    patch.cx = 80.25;
    patch.cy = 60.75;
    patch.T_C_W = frame.T_C_W;
    patch.exposure_a = 1.1;
    patch.exposure_b = -2.0;
    patch.intensity_sigma = 3.5;
    patch.zncc_score = 0.87;
    patch.patch_side = 8;
    patch.ref_patch.resize(64);
    for (int i = 0; i < 64; ++i) {
        patch.ref_patch[static_cast<size_t>(i)] = static_cast<float>(10 + i);
    }
    frame.visual_patches.push_back(patch);
    frame.semantic_updates.emplace_back(0x123456789ULL, SemanticEvidence{3, -0.5F, 7});
    frame.retired_surface_ids = {0x1111111111111111ULL, 0x2222222222222222ULL};
    frame.heldout_gray_image.width = 9;
    frame.heldout_gray_image.height = 7;
    frame.heldout_gray_image.intensities.resize(63);
    for (size_t i = 0; i < 63; ++i) {
        frame.heldout_gray_image.intensities[i] = static_cast<float>(i * 3);
    }
    return frame;
}
void require_frame_equal(const ObservationFrameRecord &got, const ObservationFrameRecord &want) {
    require(got.scan_seq == want.scan_seq && got.keyframe_id == want.keyframe_id &&
                got.stamp_ns == want.stamp_ns && got.has_camera == want.has_camera &&
                got.map_lidar_admitted == want.map_lidar_admitted &&
                got.calibration_revision == want.calibration_revision &&
                std::abs(got.exposure_a - want.exposure_a) < 1e-12 &&
                std::abs(got.exposure_b - want.exposure_b) < 1e-12,
            "观测帧标量字段往返不一致");
    require((got.T_W_I.matrix() - want.T_W_I.matrix()).norm() < 1e-9 &&
                (got.T_C_W.matrix() - want.T_C_W.matrix()).norm() < 1e-9,
            "观测帧位姿往返不一致");
    require_near(got.fx, want.fx, 1e-12, "fx 往返不一致");
    require_near(got.fy, want.fy, 1e-12, "fy 往返不一致");
    require_near(got.cx, want.cx, 1e-12, "cx 往返不一致");
    require_near(got.cy, want.cy, 1e-12, "cy 往返不一致");
    require(got.lidar_points.size() == want.lidar_points.size(), "激光点数往返不一致");
    for (size_t i = 0; i < want.lidar_points.size(); ++i) {
        const auto &a = got.lidar_points[i];
        const auto &b = want.lidar_points[i];
        require(a.surface_id == b.surface_id && a.is_static == b.is_static &&
                    (a.point_I - b.point_I).norm() < 1e-12 &&
                    (a.point_W - b.point_W).norm() < 1e-12,
                "激光点字段往返不一致");
    }
    require(got.rays.size() == want.rays.size(), "射线数量往返不一致");
    for (size_t i = 0; i < want.rays.size(); ++i) {
        const auto &a = got.rays[i];
        const auto &b = want.rays[i];
        require(a.keyframe_id == b.keyframe_id && a.surface_id == b.surface_id &&
                    a.stamp_ns == b.stamp_ns && a.is_hit == b.is_hit &&
                    a.pose_valid == b.pose_valid && a.extrinsic_valid == b.extrinsic_valid &&
                    a.in_fov == b.in_fov && a.calibration_revision == b.calibration_revision &&
                    (a.origin_I - b.origin_I).norm() < 1e-12 &&
                    (a.hit_point_I - b.hit_point_I).norm() < 1e-12,
                "射线字段往返不一致");
    }
    require(got.visual_patches.size() == want.visual_patches.size(), "视觉块数量往返不一致");
    for (size_t i = 0; i < want.visual_patches.size(); ++i) {
        const auto &a = got.visual_patches[i];
        const auto &b = want.visual_patches[i];
        require(a.surface_id == b.surface_id && a.visual_point_id == b.visual_point_id &&
                    a.keyframe_id == b.keyframe_id && a.stamp_ns == b.stamp_ns &&
                    a.patch_side == b.patch_side && a.ref_patch == b.ref_patch &&
                    (a.point_W - b.point_W).norm() < 1e-12 &&
                    (a.normal_W - b.normal_W).norm() < 1e-12 &&
                    (a.uv_px - b.uv_px).norm() < 1e-12 &&
                    (a.grad_uv - b.grad_uv).norm() < 1e-12 &&
                    (a.T_C_W.matrix() - b.T_C_W.matrix()).norm() < 1e-9 &&
                    std::abs(a.fx - b.fx) < 1e-12 && std::abs(a.fy - b.fy) < 1e-12 &&
                    std::abs(a.cx - b.cx) < 1e-12 && std::abs(a.cy - b.cy) < 1e-12 &&
                    std::abs(a.exposure_a - b.exposure_a) < 1e-12 &&
                    std::abs(a.exposure_b - b.exposure_b) < 1e-12 &&
                    std::abs(a.intensity_sigma - b.intensity_sigma) < 1e-12 &&
                    std::abs(a.zncc_score - b.zncc_score) < 1e-12,
                "视觉块字段往返不一致");
    }
    require(got.semantic_updates.size() == want.semantic_updates.size(),
            "语义更新数量往返不一致");
    for (size_t i = 0; i < want.semantic_updates.size(); ++i) {
        require(got.semantic_updates[i].first == want.semantic_updates[i].first &&
                    got.semantic_updates[i].second.class_id == want.semantic_updates[i].second.class_id &&
                    got.semantic_updates[i].second.log_prob == want.semantic_updates[i].second.log_prob &&
                    got.semantic_updates[i].second.hits == want.semantic_updates[i].second.hits,
                "语义更新字段往返不一致");
    }
    require(got.retired_surface_ids == want.retired_surface_ids, "退役编号往返不一致");
    require(got.heldout_gray_image.width == want.heldout_gray_image.width &&
                got.heldout_gray_image.height == want.heldout_gray_image.height &&
                got.heldout_gray_image.intensities == want.heldout_gray_image.intensities,
            "灰度图往返不一致");
}
void check_observation_stream_roundtrip_and_corruption() {
    const std::string path = temp_path("roundtrip.umcobs");
    const ObservationFrameRecord rich = make_rich_frame();
    ObservationFrameRecord plain;
    plain.scan_seq = 8;
    plain.keyframe_id = 0;
    plain.stamp_ns = -5;
    {
        ObservationStreamWriter writer(path);
        require(writer.frames_written() == 0, "初始写入帧数应为零");
        writer.write_frame(rich);
        writer.write_frame(plain);
        writer.flush();
        require(!writer.is_finished(), "未调用 finish() 前不应标记为已完成");
        writer.finish();
        require(writer.is_finished(), "finish() 后应标记为已完成");
        require(writer.frames_written() == 2, "写入帧计数错误");
    }
    {
        ObservationStreamReader reader(path);
        ObservationFrameRecord frame;
        require(reader.read_next(frame), "首帧读取失败");
        require_frame_equal(frame, rich);
        require(reader.read_next(frame), "次帧读取失败");
        require_frame_equal(frame, plain);
        require(!reader.read_next(frame), "帧边界 EOF 未返回 false");
    }
    const auto loaded = ObservationStreamReader::load_all(path);
    require(loaded.size() == 2, "load_all 帧数错误");
    require_frame_equal(loaded[0], rich);
    require_frame_equal(loaded[1], plain);
    const std::vector<char> bytes = read_bytes(path);
    require(bytes.size() > 214, "样本观测流过短");
    const std::string bad_magic_path = temp_path("bad_magic.umcobs");
    auto bad_magic = bytes;
    bad_magic[0] = static_cast<char>(bad_magic[0] ^ 0x5A);
    write_bytes(bad_magic_path, bad_magic);
    require_throws<std::runtime_error>([&]() {
        (void)ObservationStreamReader::load_all(bad_magic_path);
    }, "错误魔数未抛出 runtime_error");
    const std::string bad_version_path = temp_path("bad_version.umcobs");
    auto bad_version = bytes;
    bad_version[8] = static_cast<char>(3);
    write_bytes(bad_version_path, bad_version);
    require_throws<std::runtime_error>([&]() {
        (void)ObservationStreamReader::load_all(bad_version_path);
    }, "不支持版本未抛出 runtime_error");
    const std::string truncated_path = temp_path("truncated.umcobs");
    write_bytes(truncated_path, std::vector<char>(bytes.begin(), bytes.end() - 5));
    require_throws<std::runtime_error>([&]() {
        (void)ObservationStreamReader::load_all(truncated_path);
    }, "截断文件未抛出 runtime_error");
    // 首帧激光点计数字段位于固定偏移 210 字节处，将其改为 0xFFFFFFFF 检验上限防护。
    const std::string huge_count_path = temp_path("huge_count.umcobs");
    auto huge_count = bytes;
    for (size_t i = 210; i < 214; ++i) {
        huge_count[i] = static_cast<char>(0xFF);
    }
    write_bytes(huge_count_path, huge_count);
    require_throws<std::runtime_error>([&]() {
        (void)ObservationStreamReader::load_all(huge_count_path);
    }, "超大数组计数未抛出 runtime_error");
    const std::string bad_flag_path = temp_path("bad_flag.umcobs");
    auto bad_flag = bytes;
    bad_flag[184] = static_cast<char>(2);
    write_bytes(bad_flag_path, bad_flag);
    require_throws<std::runtime_error>([&]() {
        (void)ObservationStreamReader::load_all(bad_flag_path);
    }, "损坏布尔标志未抛出 runtime_error");
    require_throws<std::runtime_error>([&]() {
        (void)ObservationStreamReader::load_all(temp_path("missing.umcobs"));
    }, "缺失文件未抛出 runtime_error");
    for (const auto &cleanup : {path, bad_magic_path, bad_version_path, truncated_path,
                                huge_count_path, bad_flag_path}) {
        std::filesystem::remove(cleanup);
    }
}
struct Plane {
    Vec point;
    Vec normal;
};
const std::array<Plane, 4> &corridor_planes() {
    static const std::array<Plane, 4> planes = {{
        {Vec(0.0, 1.5, 0.0), Vec(0.0, 1.0, 0.0)},
        {Vec(0.0, -1.5, 0.0), Vec(0.0, 1.0, 0.0)},
        {Vec(0.0, 0.0, 0.0), Vec(0.0, 0.0, 1.0)},
        {Vec(0.0, 0.0, 2.5), Vec(0.0, 0.0, 1.0)},
    }};
    return planes;
}
double corridor_texture(const Vec &point) {
    return 128.0 + 35.0 * std::sin(4.7 * point.x() + 2.9 * point.z() + 1.1 * point.y()) +
           28.0 * std::cos(3.3 * point.x() - 4.1 * point.z() + 1.7 * point.y()) +
           15.0 * std::sin(6.1 * point.y() + 1.3 * point.x());
}
bool inside_corridor(const Vec &point, const Plane &plane) {
    if (point.x() < 0.0 || point.x() > 9.0) {
        return false;
    }
    if (std::abs(plane.normal.y()) > 0.5) {
        return point.z() >= 0.0 && point.z() <= 2.5;
    }
    return point.y() >= -1.5 && point.y() <= 1.5;
}
bool ray_plane_intersection(const Vec &origin, const Vec &direction, const Plane &plane,
                            double &distance, Vec &hit) {
    const double denominator = plane.normal.dot(direction);
    if (std::abs(denominator) < 1e-9) {
        return false;
    }
    const double t = plane.normal.dot(plane.point - origin) / denominator;
    if (!(t > 1e-6) || !std::isfinite(t)) {
        return false;
    }
    distance = t;
    hit = origin + t * direction;
    return true;
}
Eigen::Matrix3d camera_rotation() {
    Eigen::Matrix3d rotation;
    rotation << 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0;
    return rotation;
}
Eigen::Isometry3d camera_pose(const Vec &center, const Eigen::Matrix3d &rotation) {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear() = rotation;
    pose.translation() = -rotation * center;
    return pose;
}
GrayImageView render_corridor_image(const Vec &center, const Eigen::Matrix3d &rotation,
                                    int width, int height, double fx, double fy, double cx,
                                    double cy, double gain, double bias) {
    GrayImageView image;
    image.width = width;
    image.height = height;
    image.intensities.resize(static_cast<size_t>(width) * height);
    const Eigen::Matrix3d world_rotation = rotation.transpose();
    for (int v = 0; v < height; ++v) {
        for (int u = 0; u < width; ++u) {
            const Vec direction_C((u - cx) / fx, (v - cy) / fy, 1.0);
            const Vec direction_W = world_rotation * direction_C;
            double best = std::numeric_limits<double>::infinity();
            Vec best_point = Vec::Zero();
            bool hit_any = false;
            for (const auto &plane : corridor_planes()) {
                double distance = 0.0;
                Vec hit;
                if (!ray_plane_intersection(center, direction_W, plane, distance, hit) ||
                    !inside_corridor(hit, plane)) {
                    continue;
                }
                if (distance < best) {
                    best = distance;
                    best_point = hit;
                    hit_any = true;
                }
            }
            image.intensities[static_cast<size_t>(v) * width + u] =
                hit_any ? static_cast<float>(gain * corridor_texture(best_point) + bias) : 0.0F;
        }
    }
    return image;
}
std::vector<float> make_reference_patch(const VisualPatchObservation &patch, const Plane &plane,
                                        double gain, double bias) {
    const int side = patch.patch_side;
    std::vector<float> out;
    out.reserve(static_cast<size_t>(side) * side);
    const Eigen::Isometry3d T_W_C = patch.T_C_W.inverse();
    const Vec origin = T_W_C.translation();
    const Eigen::Matrix3d R_W_C = T_W_C.linear();
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            const double dx = x - 0.5 * static_cast<double>(side - 1);
            const double dy = y - 0.5 * static_cast<double>(side - 1);
            const Vec ray_C((patch.uv_px.x() + dx - patch.cx) / patch.fx,
                            (patch.uv_px.y() + dy - patch.cy) / patch.fy, 1.0);
            const Vec ray_W = R_W_C * ray_C;
            const double t = plane.normal.dot(plane.point - origin) / plane.normal.dot(ray_W);
            const Vec point = origin + t * ray_W;
            out.push_back(static_cast<float>(gain * corridor_texture(point) + bias));
        }
    }
    return out;
}
void check_prediction_evaluator_corridor() {
    constexpr int kWidth = 160;
    constexpr int kHeight = 120;
    constexpr double kFx = 120.0;
    constexpr double kFy = 120.0;
    constexpr double kCx = 80.0;
    constexpr double kCy = 60.0;
    const Eigen::Matrix3d rotation = camera_rotation();
    std::vector<Vec> lidar_points;
    for (int ix = 0; ix < 48; ++ix) {
        const double x = 2.05 + 0.125 * ix;
        // 墙面高度刻意避开地面/天花板体素层，防止垂直墙与地面点落入同一体素。
        for (int iz = 0; iz < 14; ++iz) {
            const double z = 0.55 + 0.125 * iz;
            lidar_points.emplace_back(x, 1.5, z);
            lidar_points.emplace_back(x, -1.5, z);
        }
        for (int iy = 0; iy < 22; ++iy) {
            const double y = -1.30 + 0.125 * iy;
            lidar_points.emplace_back(x, y, 0.0);
            lidar_points.emplace_back(x, y, 2.5);
        }
    }
    struct Anchor {
        Vec point;
        Vec normal;
    };
    const std::vector<Anchor> anchors = {
        {Vec(4.6, 1.5, 0.8), Vec(0.0, 1.0, 0.0)},
        {Vec(5.4, 1.5, 1.7), Vec(0.0, 1.0, 0.0)},
        {Vec(4.6, -1.5, 1.7), Vec(0.0, 1.0, 0.0)},
        {Vec(5.4, -1.5, 0.8), Vec(0.0, 1.0, 0.0)},
        {Vec(4.6, 0.3, 0.0), Vec(0.0, 0.0, 1.0)},
        {Vec(5.4, -0.4, 0.0), Vec(0.0, 0.0, 1.0)},
        {Vec(4.6, 0.2, 2.5), Vec(0.0, 0.0, 1.0)},
        {Vec(5.4, -0.5, 2.5), Vec(0.0, 0.0, 1.0)},
    };
    constexpr size_t kFrameCount = 12;
    std::vector<ObservationFrameRecord> frames;
    frames.reserve(kFrameCount);
    for (size_t i = 0; i < kFrameCount; ++i) {
        const Vec center(0.12 * static_cast<double>(i), 0.0, 1.25);
        const double gain = 1.0 + 0.03 * static_cast<double>(i);
        const double bias = 20.0 + 2.0 * static_cast<double>(i);
        ObservationFrameRecord frame;
        frame.scan_seq = i;
        frame.keyframe_id = i + 1;
        frame.stamp_ns = static_cast<int64_t>(i) * 100000000LL;
        frame.T_W_I = Eigen::Isometry3d::Identity();
        frame.T_W_I.translation() = center;
        frame.T_C_W = camera_pose(center, rotation);
        frame.fx = kFx;
        frame.fy = kFy;
        frame.cx = kCx;
        frame.cy = kCy;
        frame.has_camera = true;
        frame.exposure_a = gain; frame.exposure_b = bias; frame.map_lidar_admitted = true;
        frame.heldout_gray_image =
            render_corridor_image(center, rotation, kWidth, kHeight, kFx, kFy, kCx, kCy, gain, bias);
        for (const auto &point : lidar_points) {
            ObservationFrameRecord::LidarPointObs observation;
            observation.surface_id = encode_surface_id_from_point(point, 0.5, 0);
            observation.point_I = point - center;
            observation.point_W = point;
            observation.is_static = true;
            frame.lidar_points.push_back(observation);
        }
        for (size_t anchor_index = 0; anchor_index < anchors.size(); ++anchor_index) {
            const auto &anchor = anchors[anchor_index];
            VisualPatchObservation patch;
            patch.surface_id = encode_surface_id_from_point(anchor.point, 0.5, 0);
            patch.visual_point_id = 1000 + anchor_index;
            patch.keyframe_id = frame.keyframe_id;
            patch.stamp_ns = frame.stamp_ns;
            patch.point_W = anchor.point;
            patch.normal_W = anchor.normal;
            patch.fx = kFx;
            patch.fy = kFy;
            patch.cx = kCx;
            patch.cy = kCy;
            patch.T_C_W = frame.T_C_W;
            patch.exposure_a = gain;
            patch.exposure_b = bias;
            patch.intensity_sigma = 4.0;
            patch.zncc_score = 1.0;
            patch.patch_side = 8;
            const Vec point_C = frame.T_C_W * anchor.point;
            patch.uv_px = Vec2(kFx * point_C.x() / point_C.z() + kCx,
                               kFy * point_C.y() / point_C.z() + kCy);
            patch.ref_patch = make_reference_patch(patch, Plane{anchor.point, anchor.normal},
                                                   gain, bias);
            frame.visual_patches.push_back(std::move(patch));
        }
        frames.push_back(std::move(frame));
    }
    PredictionEvalConfig config;
    config.warmup_frames = 4;
    const HeldOutPredictionEvaluator evaluator(config);
    const PredictionEvalMetrics good = evaluator.evaluate_stream(frames);
    const size_t evaluated = kFrameCount - config.warmup_frames;
    require(good.frames_evaluated == evaluated, "评估帧计数错误");
    require(good.lidar_total_probes == evaluated * lidar_points.size(), "激光探针计数错误");
    require(good.lidar_coverage_pct > 99.5, "真值位姿激光覆盖率过低");
    require(good.lidar_mae_m < 1e-3, "真值位姿激光平均绝对误差过大");
    require(good.visual_total_probes == evaluated * anchors.size(), "视觉探针计数错误");
    require(good.visual_coverage_pct > 95.0, "真值位姿视觉覆盖率过低");
    require(good.visual_mean_zncc > 0.95, "真值位姿视觉 ZNCC 过低");
    require(good.visual_photometric_rmse < 3.0, "真值位姿视觉光度误差过大");
    require(good.e_prediction_joint < 0.05, "真值位姿联合预测误差过大");
    // 在线漂移对照：固定参考位姿必须把在线世界系观测校正到参考世界系后再入账。
    std::vector<ObservationFrameRecord> drifted = frames;
    std::vector<Eigen::Isometry3d> reference_poses;
    reference_poses.reserve(frames.size());
    for (size_t i = 0; i < frames.size(); ++i) {
        Eigen::Isometry3d drift = Eigen::Isometry3d::Identity();
        drift.linear() = Eigen::AngleAxisd(0.01 * static_cast<double>(i), Vec(0, 0, 1))
                             .toRotationMatrix();
        drift.translation() = Vec(0.02 * static_cast<double>(i), -0.01 * static_cast<double>(i),
                                  0.005 * static_cast<double>(i));
        reference_poses.push_back(frames[i].T_W_I);
        auto &frame = drifted[i];
        frame.T_W_I = drift * frame.T_W_I;
        frame.T_C_W = frames[i].T_C_W * drift.inverse();
        for (auto &point : frame.lidar_points) {
            point.point_W = drift * point.point_W;
            point.surface_id = encode_surface_id_from_point(point.point_W, 0.5, 0);
        }
        for (auto &patch : frame.visual_patches) {
            patch.point_W = drift * patch.point_W;
            patch.normal_W = drift.linear() * patch.normal_W;
            patch.T_C_W = frame.T_C_W;
            patch.surface_id = encode_surface_id_from_point(patch.point_W, 0.5, 0);
        }
    }
    const PredictionEvalMetrics online_metrics = evaluator.evaluate_stream(drifted);
    const PredictionEvalMetrics reference_metrics =
        evaluator.evaluate_stream(drifted, &reference_poses);
    require(reference_metrics.lidar_rmse_m < online_metrics.lidar_rmse_m * 0.5,
            "参考位姿未显著降低在线漂移下的激光 RMSE");
    require(reference_metrics.visual_photometric_rmse <
                online_metrics.visual_photometric_rmse * 0.5,
            "参考位姿未显著降低在线漂移下的视觉光度 RMSE");
    require(reference_metrics.lidar_coverage_pct > online_metrics.lidar_coverage_pct,
            "参考位姿未提高在线漂移下的激光覆盖率");
}
void check_prediction_evaluator_causality_and_eviction() {
    const std::vector<Vec> points = voxel_plane_points();
    const uint64_t surface_id = encode_surface_id_from_point(Vec(0.25, 0.25, 0.0), 0.5, 0);
    {
        PredictionEvalConfig config;
        config.warmup_frames = 1;
        config.filter_mode = SurfaceFilterMode::VerifiedOrActive;
        config.ledger_config.map_config.verify_span_ns = 0;
        config.ledger_config.map_config.active_min_hits = 1;
        config.ledger_config.map_config.verify_min_hits = 1;
        ObservationFrameRecord empty;
        empty.scan_seq = 0;
        empty.keyframe_id = 1;
        empty.stamp_ns = 0;
        const ObservationFrameRecord frame1 =
            make_plane_frame(2, 1000000000LL, points, surface_id);
        const PredictionEvalMetrics metrics =
            HeldOutPredictionEvaluator(config).evaluate_stream({empty, frame1});
        require(metrics.frames_evaluated == 1, "因果评测帧计数错误");
        require(metrics.lidar_total_probes == points.size(), "因果帧激光探针计数错误");
        require(metrics.lidar_matched_probes == 0,
                "评测先于入库查询地图，破坏严格因果");
        require(metrics.final_lifecycle.verified == 1, "当前帧入库后未建立 Verified 表面");
        require_near(metrics.e_prediction_joint, 25.0, 1e-12, "未匹配探针惩罚错误");
    }
    {
        PredictionEvalConfig config;
        config.warmup_frames = 1;
        config.ledger_config.map_config.verify_span_ns = 0;
        config.ledger_config.map_config.active_min_hits = 1;
        config.ledger_config.map_config.verify_min_hits = 100;
        const ObservationFrameRecord frame0 = make_plane_frame(1, 0, points, surface_id);
        const ObservationFrameRecord frame1 =
            make_plane_frame(2, 100000000LL, points, surface_id);
        config.filter_mode = SurfaceFilterMode::VerifiedOrActive;
        const PredictionEvalMetrics or_metrics =
            HeldOutPredictionEvaluator(config).evaluate_stream({frame0, frame1});
        require(or_metrics.lidar_matched_probes == points.size(),
                "VerifiedOrActive 未匹配 Active 表面");
        config.filter_mode = SurfaceFilterMode::VerifiedOnly;
        const PredictionEvalMetrics verified_metrics =
            HeldOutPredictionEvaluator(config).evaluate_stream({frame0, frame1});
        require(verified_metrics.lidar_matched_probes == 0,
                "VerifiedOnly 错误匹配 Active 表面");
    }
    {
        PredictionEvalConfig config;
        config.warmup_frames = 4;
        config.filter_mode = SurfaceFilterMode::VerifiedOrActive;
        config.ledger_config.map_config.verify_span_ns = 0;
        config.ledger_config.map_config.verify_min_hits = 3;
        std::vector<ObservationFrameRecord> baseline;
        for (size_t i = 0; i < 7; ++i) {
            baseline.push_back(make_plane_frame(
                i + 1, static_cast<int64_t>(i) * 100000000LL, points, surface_id));
        }
        auto evicted = baseline;
        RawRayEvidence ray;
        ray.keyframe_id = 6;
        ray.surface_id = surface_id;
        ray.stamp_ns = evicted[5].stamp_ns;
        ray.origin_I = Vec(0.25, 0.25, -2.0);
        ray.hit_point_I = Vec(0.25, 0.25, 4.0);
        ray.is_hit = false;
        evicted[5].rays.push_back(ray);
        const HeldOutPredictionEvaluator evaluator(config);
        const PredictionEvalMetrics base_metrics = evaluator.evaluate_stream(baseline);
        const PredictionEvalMetrics evict_metrics = evaluator.evaluate_stream(evicted);
        require(base_metrics.lidar_total_probes == evict_metrics.lidar_total_probes,
                "动态逐出对照改变了探针总数");
        require(base_metrics.lidar_coverage_pct > 99.5, "动态逐出基线覆盖不足");
        require(evict_metrics.lidar_matched_probes + points.size() ==
                    base_metrics.lidar_matched_probes,
                "动态逐出未减少后续帧匹配探针");
        require(evict_metrics.e_prediction_joint > base_metrics.e_prediction_joint + 0.2,
                "动态逐出未提高联合预测误差");
    }
}
void check_ref_pose_support_centroid_slot_transform() {
    // 参考位姿下显式退役编号须借助在线支撑质心映射回参考世界并保留槽位，避免仅按在线体素中心落入错误体素。
    const std::vector<Vec> points_I = []() {
        std::vector<Vec> points;
        for (int iy = 0; iy < 5; ++iy) {
            for (int ix = 0; ix < 5; ++ix) {
                points.emplace_back(0.05 + 0.05 * ix, 0.05 + 0.05 * iy, 2.46);
            }
        }
        return points;
    }();
    Eigen::Isometry3d T_online = Eigen::Isometry3d::Identity();
    T_online.translation() = Vec(0.0, 0.0, 0.05);
    const uint64_t online_id = encode_surface_id_from_point(T_online * points_I.front(), 0.5, 1);
    const uint64_t reference_id = encode_surface_id_from_point(points_I.front(), 0.5, 1);
    require(online_id != reference_id, "测试前提：在线与参考表面编号应位于不同体素");
    const auto make_frame = [&](uint64_t kf, int64_t stamp, bool admitted) {
        ObservationFrameRecord frame = make_plane_frame(kf, stamp, points_I, online_id);
        frame.T_W_I = T_online;
        frame.map_lidar_admitted = admitted;
        for (auto &point : frame.lidar_points) {
            point.point_I = point.point_W;
            point.point_W = T_online * point.point_I;
        }
        return frame;
    };
    std::vector<ObservationFrameRecord> frames = {make_frame(1, 0, true),
                                                  make_frame(2, 100000000, true)};
    ObservationFrameRecord retire;
    retire.scan_seq = 3; retire.keyframe_id = 3; retire.stamp_ns = 200000000;
    retire.T_W_I = T_online; retire.map_lidar_admitted = false;
    retire.semantic_updates.emplace_back(online_id, SemanticEvidence{2, -0.1F, 1});
    frames.push_back(retire);
    ObservationFrameRecord probe;
    probe.scan_seq = 4; probe.keyframe_id = 4; probe.stamp_ns = 300000000;
    probe.T_W_I = T_online; probe.map_lidar_admitted = false;
    for (size_t i = 0; i < 16; ++i) {
        ObservationFrameRecord::LidarPointObs observation;
        observation.surface_id = online_id;
        observation.point_I = points_I[i];
        observation.point_W = T_online * points_I[i];
        probe.lidar_points.push_back(observation);
    }
    frames.push_back(probe);
    PredictionEvalConfig config;
    config.warmup_frames = 3; config.filter_mode = SurfaceFilterMode::VerifiedOrActive;
    config.ledger_config.map_config.active_min_hits = 1;
    config.ledger_config.map_config.verify_min_hits = 1;
    config.ledger_config.map_config.verify_span_ns = 0;
    std::vector<Eigen::Isometry3d> reference_poses(frames.size(), Eigen::Isometry3d::Identity());
    const PredictionEvalMetrics baseline =
        HeldOutPredictionEvaluator(config).evaluate_stream(frames, &reference_poses);
    require(baseline.lidar_total_probes == 16 && baseline.lidar_matched_probes == 16 &&
                baseline.e_prediction_joint < 1e-6,
            "参考位姿槽位 1 基线探针未全部命中");
    frames[2].retired_surface_ids = {online_id};
    const PredictionEvalMetrics retired =
        HeldOutPredictionEvaluator(config).evaluate_stream(frames, &reference_poses);
    require(retired.lidar_total_probes == 16 && retired.lidar_matched_probes == 0 &&
                retired.scorable && std::abs(retired.e_prediction_joint - 25.0) < 1e-9,
            "ref_pose 支撑质心映射的退役编号未命中参考表面或丢失槽位");
}
} // 匿名命名空间
int main(int argc, char **argv) {
    try {
        check_ledger_lifecycle_and_persistence();
        check_observation_stream_roundtrip_and_corruption();
        check_prediction_evaluator_corridor();
        check_prediction_evaluator_causality_and_eviction();
        check_ref_pose_support_centroid_slot_transform();
        run_unified_surface_observation_extra_tests(argc > 0 ? argv[0] : "");
        run_unified_surface_observation_core_tests();
        run_unified_surface_observation_ledger_tests(argc > 0 ? argv[0] : "");
        run_unified_surface_observation_eval_tests(argc > 0 ? argv[0] : "");
        run_unified_surface_observation_guard_tests(argc > 0 ? argv[0] : "");
        std::cout << "统一表面观测验收检查通过\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "统一表面观测验收失败：" << error.what() << '\n';
        return 1;
    }
}
