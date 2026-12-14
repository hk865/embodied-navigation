#include "embodied_navigation/unified_map_core/surface_id.hpp"
#include "embodied_navigation/unified_map_core/surface_observation.hpp"
#include "test_surface_observation_test_support.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace embodied_navigation::unified_map;

namespace {

using umc_test::make_plane_frame;
using umc_test::read_bytes;
using umc_test::require;
using umc_test::require_near;
using umc_test::require_throws;
using umc_test::temp_path;
using umc_test::write_bytes;
using Vec = Eigen::Vector3d;
using Vec2 = Eigen::Vector2d;

SurfaceLedgerConfig make_ledger_config(size_t max_surfaces = 0, size_t max_retired_queue = 4096) {
    SurfaceLedgerConfig config;
    config.map_config.verify_span_ns = 0;
    config.map_config.verify_min_hits = 3;
    config.map_config.active_min_hits = 2;
    config.map_config.max_surfaces = max_surfaces;
    config.max_retired_queue = max_retired_queue;
    return config;
}

std::vector<Vec> plane_points(double x0, double y0, double z) {
    std::vector<Vec> points;
    for (int iy = 0; iy < 5; ++iy) {
        for (int ix = 0; ix < 5; ++ix) {
            points.emplace_back(x0 + 0.1 * ix, y0 + 0.1 * iy, z);
        }
    }
    return points;
}

void add_lidar_points(ObservationFrameRecord &frame, const std::vector<Vec> &points,
                      uint64_t surface_id) {
    for (const auto &point : points) {
        ObservationFrameRecord::LidarPointObs observation;
        observation.surface_id = surface_id;
        observation.point_I = point;
        observation.point_W = point;
        observation.is_static = true;
        frame.lidar_points.push_back(observation);
    }
}

VisualPatchObservation make_patch(uint64_t surface_id, uint64_t keyframe_id, int64_t stamp_ns,
                                  uint64_t visual_point_id, float fill = 1.0F) {
    VisualPatchObservation patch;
    patch.surface_id = surface_id;
    patch.visual_point_id = visual_point_id;
    patch.keyframe_id = keyframe_id;
    patch.stamp_ns = stamp_ns;
    patch.point_W = Vec(0.25, 0.25, 0.0);
    patch.normal_W = Vec(0.0, 0.0, 1.0);
    patch.uv_px = Vec2(50.0, 50.0);
    patch.fx = 80.0;
    patch.fy = 80.0;
    patch.cx = 50.0;
    patch.cy = 50.0;
    patch.patch_side = 8;
    patch.ref_patch.resize(64);
    for (size_t i = 0; i < 64; ++i) patch.ref_patch[i] = fill + static_cast<float>(i);
    return patch;
}

ObservationFrameRecord make_retire_frame(uint64_t keyframe_id, int64_t stamp_ns,
                                         std::vector<uint64_t> retired_ids) {
    ObservationFrameRecord frame;
    frame.scan_seq = keyframe_id;
    frame.keyframe_id = keyframe_id;
    frame.stamp_ns = stamp_ns;
    frame.calibration_revision = 1;
    frame.retired_surface_ids = std::move(retired_ids);
    return frame;
}

ObservationFrameRecord make_empty_static_frame(uint64_t scan_seq, int64_t stamp_ns,
                                               uint64_t calibration_revision = 1) {
    ObservationFrameRecord frame;
    frame.scan_seq = scan_seq;
    frame.keyframe_id = 0;
    frame.stamp_ns = stamp_ns;
    frame.calibration_revision = calibration_revision;
    return frame;
}

LifecycleState surface_state(const UnifiedSurfaceLedger &ledger, uint64_t surface_id) {
    FusedSurfaceEstimate estimate;
    require(ledger.lookup_surface(surface_id, estimate), "预期表面存在但查询失败");
    return estimate.state;
}

bool same_lifecycle(const UnifiedReversibleMap::LifecycleSummary &a,
                    const UnifiedReversibleMap::LifecycleSummary &b) {
    return a.keyframes == b.keyframes && a.candidate == b.candidate && a.active == b.active &&
           a.verified == b.verified && a.disputed == b.disputed && a.archived == b.archived;
}

bool same_revisit(const SurfaceRevisitRecord &a, const SurfaceRevisitRecord &b) {
    return a.first_seen_ns == b.first_seen_ns && a.last_seen_ns == b.last_seen_ns &&
           a.observation_epochs == b.observation_epochs &&
           a.last_keyframe_id == b.last_keyframe_id && a.free_pass_epochs == b.free_pass_epochs;
}

std::string bytes_text(const std::vector<char> &bytes) {
    return std::string(bytes.begin(), bytes.end());
}

void append_u32(std::vector<char> &out, uint32_t value) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<char>((value >> (8 * i)) & 0xFFU));
}

void append_u64(std::vector<char> &out, uint64_t value) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<char>((value >> (8 * i)) & 0xFFU));
}

void append_f64(std::vector<char> &out, double value) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    append_u64(out, bits);
}

void append_identity_pose_v1(std::vector<char> &out) {
    for (int i = 0; i < 3; ++i) append_f64(out, 0.0);
    append_f64(out, 1.0);
    for (int i = 0; i < 3; ++i) append_f64(out, 0.0);
}

// 按 v1 布局手写观测帧：无 UFRM 帧标记、缺少 v2 新增的准入/标定/曝光字段。
void append_legacy_v1_frame(std::vector<char> &out, uint64_t scan_seq, uint64_t keyframe_id,
                            int64_t stamp_ns, bool has_camera, double fx) {
    append_u64(out, scan_seq);
    append_u64(out, keyframe_id);
    append_u64(out, static_cast<uint64_t>(stamp_ns));
    append_identity_pose_v1(out);
    append_identity_pose_v1(out);
    append_f64(out, fx);
    append_f64(out, fx);
    append_f64(out, 50.0);
    append_f64(out, 50.0);
    out.push_back(has_camera ? 1 : 0);
    for (int i = 0; i < 7; ++i) append_u32(out, 0); // 五个数组计数与灰度图宽高均为零
}

void check_calibration_revision_passthrough_and_rejection() {
    const std::vector<Vec> points = plane_points(0.05, 0.05, 0.0);
    const uint64_t surface_id = encode_surface_id_from_point(Vec(0.25, 0.25, 0.0), 0.5, 0);
    ObservationFrameRecord zero_frame = make_plane_frame(1, 1000000, points, surface_id, true, 0);
    zero_frame.visual_patches.push_back(make_patch(surface_id, 1, 1000000, 11));
    zero_frame.heldout_gray_image.width = 8;
    zero_frame.heldout_gray_image.height = 8;
    zero_frame.heldout_gray_image.intensities.assign(64, 1.0F);
    zero_frame.visual_patches.back().uv_px = Vec2(3.5, 3.5);
    zero_frame.semantic_updates.emplace_back(surface_id, SemanticEvidence{1, -0.2F, 1});
    zero_frame.retired_surface_ids = {surface_id};
    require(build_keyframe_batch(zero_frame).calibration_revision == 0,
            "calibration_revision=0 被隐式回退为 1");
    require(build_keyframe_batch(make_plane_frame(1, 1000000, points, surface_id, true, 7))
                    .calibration_revision == 7,
            "合法标定版本未原样透传");
    require(build_keyframe_batch(make_plane_frame(1, 1000000, points, surface_id))
                    .calibration_revision == 1,
            "默认标定版本未保持 1");
    UnifiedSurfaceLedger ledger(make_ledger_config());
    (void)ledger.ingest_observation_frame(zero_frame);
    FusedSurfaceEstimate estimate;
    require(ledger.lifecycle_summary().keyframes == 0 && ledger.lifecycle_summary().candidate == 0 &&
                !ledger.lookup_surface(surface_id, estimate) &&
                ledger.visual_observations_for_surface(surface_id).empty() &&
                ledger.semantic_evidence_for_surface(surface_id).empty() &&
                ledger.drain_retired_surface_ids().empty() &&
                ledger.surfaces_in_voxel(VoxelKey{0, 0, 0}).empty(),
            "calibration_revision=0 关键帧污染了底图或派生态");
    ObservationFrameRecord static_zero = make_empty_static_frame(2, 2000000, 0);
    static_zero.visual_patches.push_back(make_patch(surface_id, 0, 2000000, 12));
    static_zero.semantic_updates.emplace_back(surface_id, SemanticEvidence{2, -0.3F, 1});
    static_zero.retired_surface_ids = {surface_id};
    (void)ledger.ingest_observation_frame(static_zero);
    require(ledger.visual_observations_for_surface(surface_id).empty() &&
                ledger.semantic_evidence_for_surface(surface_id).empty() &&
                ledger.drain_retired_surface_ids().empty(),
            "calibration_revision=0 静态帧未被整帧拒收");
    ObservationFrameRecord mismatch = make_plane_frame(1, 1000000, points, surface_id, true, 2);
    mismatch.visual_patches.push_back(make_patch(surface_id, 1, 1000000, 13));
    mismatch.semantic_updates.emplace_back(surface_id, SemanticEvidence{3, -0.1F, 1});
    mismatch.retired_surface_ids = {surface_id};
    (void)ledger.ingest_observation_frame(mismatch);
    require(ledger.lifecycle_summary().keyframes == 0 &&
                ledger.visual_observations_for_surface(surface_id).empty() &&
                ledger.semantic_evidence_for_surface(surface_id).empty() &&
                ledger.drain_retired_surface_ids().empty() &&
                ledger.surfaces_in_voxel(VoxelKey{0, 0, 0}).empty(),
            "标定版本不匹配关键帧未被整帧拒收");
    UnifiedReversibleMap standalone_map;
    require(!standalone_map.ingest_keyframe(build_keyframe_batch(zero_frame)) &&
                !standalone_map.ingest_keyframe(build_keyframe_batch(mismatch)) &&
                standalone_map.lifecycle_summary().keyframes == 0,
            "底层地图未拒绝零版或错版批次");
    ObservationFrameRecord accepted = make_plane_frame(1, 1000000, points, surface_id, true, 1);
    accepted.visual_patches.push_back(make_patch(surface_id, 1, 1000000, 14));
    (void)ledger.ingest_observation_frame(accepted);
    require(surface_state(ledger, surface_id) == LifecycleState::Candidate &&
                ledger.visual_observations_for_surface(surface_id).size() == 1,
            "标定匹配关键帧未正常入账");
    const size_t keyframes_before = ledger.lifecycle_summary().keyframes;
    ObservationFrameRecord static_ok = make_empty_static_frame(3, 3000000, 1);
    static_ok.visual_patches.push_back(make_patch(surface_id, 0, 3000000, 15));
    static_ok.semantic_updates.emplace_back(surface_id, SemanticEvidence{4, -0.05F, 2});
    static_ok.retired_surface_ids = {surface_id};
    (void)ledger.ingest_observation_frame(static_ok);
    require(ledger.lifecycle_summary().keyframes == keyframes_before &&
                ledger.visual_observations_for_surface(surface_id).size() == 2 &&
                ledger.semantic_evidence_for_surface(surface_id).size() == 1 &&
                surface_state(ledger, surface_id) == LifecycleState::Archived,
            "标定匹配静态帧语义错误");
    const auto drained = ledger.drain_retired_surface_ids();
    require(drained.size() == 1 && drained[0] == surface_id, "静态帧显式退役未唯一入队");
}

void check_keyframe_rejection_isolation() {
    const std::vector<Vec> points_s = plane_points(0.05, 0.05, 0.0);
    const std::vector<Vec> points_r = plane_points(1.05, 0.05, 0.0);
    const std::vector<Vec> points_y = plane_points(0.05, 1.05, 0.0);
    const uint64_t surface_s = encode_surface_id_from_point(Vec(0.25, 0.25, 0.0), 0.5, 0);
    const uint64_t surface_r = encode_surface_id_from_point(Vec(1.25, 0.25, 0.0), 0.5, 0);
    const uint64_t surface_y = encode_surface_id_from_point(Vec(0.25, 1.25, 0.0), 0.5, 0);
    UnifiedSurfaceLedger ledger(make_ledger_config());
    for (uint64_t kf = 1; kf <= 3; ++kf) {
        ObservationFrameRecord frame =
            make_plane_frame(kf, static_cast<int64_t>(kf) * 1000000, points_s, surface_s, true, 1);
        add_lidar_points(frame, points_r, surface_r);
        frame.visual_patches.push_back(make_patch(surface_s, kf, frame.stamp_ns, 100 + kf));
        frame.visual_patches.push_back(make_patch(surface_r, kf, frame.stamp_ns, 200 + kf));
        frame.semantic_updates.emplace_back(surface_s, SemanticEvidence{1, -0.1F, 1});
        (void)ledger.ingest_observation_frame(frame);
    }
    require(surface_state(ledger, surface_s) == LifecycleState::Verified &&
                surface_state(ledger, surface_r) == LifecycleState::Verified,
            "前三帧未建立 Verified 表面");
    (void)ledger.ingest_observation_frame(make_retire_frame(4, 4000000, {surface_s}));
    require(ledger.map().get_surface(surface_s)->state == LifecycleState::Verified &&
                surface_state(ledger, surface_s) == LifecycleState::Archived,
            "第四帧显式退役未即时压制但保留底图状态");
    FusedSurfaceEstimate estimate;
    SurfaceRevisitRecord revisit_s{}, revisit_r{};
    require(ledger.lookup_surface(surface_s, estimate, &revisit_s) &&
                ledger.lookup_surface(surface_r, estimate, &revisit_r),
            "第四帧后表面查询失败");
    const auto summary_before = ledger.lifecycle_summary();
    const auto visual_s_before = ledger.visual_observations_for_surface(surface_s);
    const auto visual_r_before = ledger.visual_observations_for_surface(surface_r);
    const auto semantic_s_before = ledger.semantic_evidence_for_surface(surface_s);
    ObservationFrameRecord bad = make_plane_frame(5, 5000000, points_s, surface_s, true, 2);
    add_lidar_points(bad, points_y, surface_y);
    bad.visual_patches.push_back(make_patch(surface_s, 5, 5000000, 501));
    bad.semantic_updates.emplace_back(surface_s, SemanticEvidence{2, -0.01F, 9});
    bad.retired_surface_ids = {surface_r};
    (void)ledger.ingest_observation_frame(bad);
    SurfaceRevisitRecord revisit_s_after{}, revisit_r_after{};
    require(same_lifecycle(ledger.lifecycle_summary(), summary_before) &&
                ledger.map().get_surface(surface_s)->state == LifecycleState::Verified &&
                ledger.map().get_surface(surface_r)->state == LifecycleState::Verified &&
                ledger.lookup_surface(surface_s, estimate, &revisit_s_after) &&
                estimate.state == LifecycleState::Archived &&
                same_revisit(revisit_s, revisit_s_after) &&
                ledger.lookup_surface(surface_r, estimate, &revisit_r_after) &&
                estimate.state == LifecycleState::Verified &&
                same_revisit(revisit_r, revisit_r_after) &&
                ledger.visual_observations_for_surface(surface_s).size() == visual_s_before.size() &&
                ledger.visual_observations_for_surface(surface_r).size() == visual_r_before.size() &&
                ledger.semantic_evidence_for_surface(surface_s).size() == semantic_s_before.size() &&
                ledger.surfaces_in_voxel(VoxelKey{0, 2, 0}).empty(),
            "标定错误关键帧污染了底图或派生态");
    const auto drained = ledger.drain_retired_surface_ids();
    require(drained.size() == 1 && drained[0] == surface_s &&
                ledger.drain_retired_surface_ids().empty(),
            "标定错误关键帧污染了退役通知队列");
    // 未准入探针帧不写正几何，不能解除显式退役压制；模拟探针匹配应为 0。
    (void)ledger.ingest_observation_frame(make_plane_frame(6, 6000000, points_s, surface_s, false, 1));
    size_t probe_matches = 0;
    if (ledger.lookup_surface(surface_s, estimate) &&
        (estimate.state == LifecycleState::Active || estimate.state == LifecycleState::Verified)) {
        ++probe_matches;
    }
    require(probe_matches == 0 && surface_state(ledger, surface_s) == LifecycleState::Archived &&
                ledger.map().get_surface(surface_s)->state == LifecycleState::Verified,
            "拒收关键帧后探针仍匹配或显式退役被解除");
    // 真实准入的正几何命中可使 Verified 表面解除显式退役。
    (void)ledger.ingest_observation_frame(make_plane_frame(7, 7000000, points_s, surface_s, true, 1));
    require(surface_state(ledger, surface_s) == LifecycleState::Verified,
            "准入正命中未解除显式退役压制");
    FusedSurfaceEstimate revive_estimate;
    SurfaceRevisitRecord revisit_revive{};
    require(ledger.lookup_surface(surface_s, revive_estimate, &revisit_revive),
            "复活后表面查询失败");
    const auto summary_revive = ledger.lifecycle_summary();
    const size_t visual_revive = ledger.visual_observations_for_surface(surface_s).size();
    const size_t semantic_revive = ledger.semantic_evidence_for_surface(surface_s).size();
    ObservationFrameRecord zero = make_plane_frame(8, 8000000, points_s, surface_s, true, 0);
    add_lidar_points(zero, points_y, surface_y);
    zero.visual_patches.push_back(make_patch(surface_s, 8, 8000000, 801));
    zero.semantic_updates.emplace_back(surface_s, SemanticEvidence{5, 0.0F, 1});
    zero.retired_surface_ids = {surface_r};
    (void)ledger.ingest_observation_frame(zero);
    SurfaceRevisitRecord revisit_zero{};
    require(same_lifecycle(ledger.lifecycle_summary(), summary_revive) &&
                ledger.lookup_surface(surface_s, estimate, &revisit_zero) &&
                estimate.state == LifecycleState::Verified &&
                same_revisit(revisit_revive, revisit_zero) &&
                ledger.visual_observations_for_surface(surface_s).size() == visual_revive &&
                ledger.semantic_evidence_for_surface(surface_s).size() == semantic_revive &&
                ledger.drain_retired_surface_ids().empty() &&
                ledger.surfaces_in_voxel(VoxelKey{0, 2, 0}).empty(),
            "calibration_revision=0 帧未整帧拒收");
    require(!ledger.lookup_surface(surface_y, estimate), "零标定帧创建了新表面");
}

// 平面墙纹理与相机投影辅助，供有视差多视角法向精化构景。
double wall_texture(const Vec &point) {
    return 128.0 + 40.0 * std::sin(6.0 * point.x()) + 30.0 * std::cos(5.0 * point.y());
}

Eigen::Isometry3d camera_pose_at(const Vec &center) {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.translation() = -center;
    return pose;
}

GrayImageView render_plane_image(const Vec &camera_center, double plane_z) {
    GrayImageView image;
    image.width = 100;
    image.height = 100;
    image.intensities.resize(10000);
    for (int v = 0; v < 100; ++v) {
        for (int u = 0; u < 100; ++u) {
            const Vec ray((u - 50.0) / 80.0, (v - 50.0) / 80.0, 1.0);
            const Vec point = camera_center + ((plane_z - camera_center.z()) / ray.z()) * ray;
            image.intensities[static_cast<size_t>(v) * 100 + u] =
                static_cast<float>(wall_texture(point));
        }
    }
    return image;
}

VisualPatchObservation make_wall_patch(uint64_t surface_id, uint64_t keyframe_id,
                                       int64_t stamp_ns, uint64_t visual_point_id,
                                       const Vec &camera_center, const Vec &surface_point) {
    VisualPatchObservation patch;
    patch.surface_id = surface_id;
    patch.visual_point_id = visual_point_id;
    patch.keyframe_id = keyframe_id;
    patch.stamp_ns = stamp_ns;
    patch.point_W = surface_point;
    patch.normal_W = Vec(0.0, 0.0, 1.0);
    patch.fx = 80.0;
    patch.fy = 80.0;
    patch.cx = 50.0;
    patch.cy = 50.0;
    patch.T_C_W = camera_pose_at(camera_center);
    const Vec point_c = patch.T_C_W * surface_point;
    patch.uv_px = Vec2(patch.fx * point_c.x() / point_c.z() + patch.cx,
                       patch.fy * point_c.y() / point_c.z() + patch.cy);
    patch.patch_side = 8;
    for (int py = 0; py < 8; ++py) {
        for (int px = 0; px < 8; ++px) {
            const Vec ray_c((patch.uv_px.x() + px - 3.5 - patch.cx) / patch.fx,
                            (patch.uv_px.y() + py - 3.5 - patch.cy) / patch.fy, 1.0);
            patch.ref_patch.push_back(
                static_cast<float>(wall_texture(camera_center + surface_point.z() * ray_c)));
        }
    }
    return patch;
}

void check_build_keyframe_batch_roi() {
    const uint64_t surface_id = encode_surface_id_from_point(Vec(0.25, 0.25, 0.0), 0.5, 0);
    ObservationFrameRecord frame;
    frame.scan_seq = 1;
    frame.keyframe_id = 11;
    frame.stamp_ns = 123456;
    frame.calibration_revision = 5;
    frame.heldout_gray_image.width = 100;
    frame.heldout_gray_image.height = 80;
    frame.heldout_gray_image.intensities.resize(8000);
    for (size_t i = 0; i < 8000; ++i) {
        frame.heldout_gray_image.intensities[i] = static_cast<float>(i);
    }
    VisualPatchObservation patch;
    patch.surface_id = surface_id;
    patch.visual_point_id = 7;
    patch.uv_px = Vec2(50.0, 40.0);
    patch.cx = 50.0;
    patch.cy = 40.0;
    patch.fx = 80.0;
    patch.fy = 80.0;
    patch.patch_side = 8;
    patch.ref_patch.resize(64);
    for (int i = 0; i < 64; ++i) patch.ref_patch[static_cast<size_t>(i)] = static_cast<float>(100 + i);
    frame.visual_patches.push_back(patch);
    const KeyframeObservationBatch batch = build_keyframe_batch(frame);
    require(batch.calibration_revision == 5 && batch.visual_patches.size() == 1,
            "视觉批次标定版本或数量错误");
    const auto &evidence = batch.visual_patches[0].second;
    require(evidence.keyframe_id == 11 && evidence.stamp_ns == 123456,
            "视觉块缺省关键帧与时间戳回退错误");
    require(evidence.image.width == 48 && evidence.image.height == 48 &&
                evidence.image.valid() && evidence.image.intensities.size() == 2304,
            "居中 ROI 未裁剪为 48x48");
    require_near(evidence.cx, 24.0, 1e-12, "cx 未扣除 ROI 原点");
    require_near(evidence.cy, 24.0, 1e-12, "cy 未扣除 ROI 原点");
    require(evidence.image.intensities.front() == 16 * 100.0F + 26.0F &&
                evidence.image.intensities.back() == 63 * 100.0F + 73.0F,
            "ROI 像素未按有界窗口逐像素复制");
    bool same_intensities = evidence.sample_intensities.size() == patch.ref_patch.size();
    for (size_t i = 0; same_intensities && i < patch.ref_patch.size(); ++i) {
        same_intensities = evidence.sample_intensities[i] == static_cast<double>(patch.ref_patch[i]);
    }
    require(same_intensities, "sample_intensities 未保持 ref_patch");
    require(evidence.sample_uv.size() == 64, "8x8 采样网格数量应为 64");
    for (size_t py = 0; py < 8; ++py) {
        for (size_t px = 0; px < 8; ++px) {
            const auto &uv = evidence.sample_uv[py * 8 + px];
            require_near(uv.x(), 50.0 + static_cast<double>(px) - 3.5 - 26.0, 1e-12,
                         "sample_uv.x 相对 ROI 网格错误");
            require_near(uv.y(), 40.0 + static_cast<double>(py) - 3.5 - 16.0, 1e-12,
                         "sample_uv.y 相对 ROI 网格错误");
        }
    }
    // 左/上边界裁到 ROI 原点 0，右/下边界按 W-48 上限滑动。
    VisualPatchObservation edge = patch;
    edge.uv_px = Vec2(2.2, 1.7);
    ObservationFrameRecord edge_frame = frame;
    edge_frame.visual_patches = {edge};
    auto edge_batch = build_keyframe_batch(edge_frame);
    const auto &edge_ev = edge_batch.visual_patches[0].second;
    require(edge_ev.image.width == 48 && edge_ev.image.height == 48 &&
                edge_ev.image.intensities.front() == 0.0F &&
                edge_ev.image.intensities.back() == 47 * 100.0F + 47.0F,
            "左上边界 ROI 裁剪错误");
    require_near(edge_ev.cx, 50.0, 1e-12, "左上边界 cx 不应偏移");
    require_near(edge_ev.sample_uv.front().x(), 2.2 - 3.5, 1e-12, "左上边界 sample_uv 错误");
    VisualPatchObservation far_edge = patch;
    far_edge.uv_px = Vec2(98.9, 78.2);
    edge_frame.visual_patches = {far_edge};
    edge_batch = build_keyframe_batch(edge_frame);
    const auto &far_ev = edge_batch.visual_patches[0].second;
    require(far_ev.image.width == 48 && far_ev.image.height == 48 &&
                far_ev.image.intensities.front() == 32 * 100.0F + 52.0F &&
                far_ev.image.intensities.back() == 79 * 100.0F + 99.0F,
            "右下边界 ROI 裁剪错误");
    require_near(far_ev.cx, 50.0 - 52.0, 1e-12, "右下边界 cx 原点扣减错误");
    require_near(far_ev.cy, 40.0 - 32.0, 1e-12, "右下边界 cy 原点扣减错误");
    require_near(far_ev.sample_uv.front().x(), 98.9 - 3.5 - 52.0, 1e-12,
                 "右下边界 sample_uv.x 错误");
    require_near(far_ev.sample_uv.back().y(), 78.2 + 3.5 - 32.0, 1e-12,
                 "右下边界 sample_uv.y 错误");
    // 小于 48 像素的图像按整图有界裁剪并保持原投影主点。
    ObservationFrameRecord small_frame = frame;
    small_frame.heldout_gray_image.width = 20;
    small_frame.heldout_gray_image.height = 10;
    small_frame.heldout_gray_image.intensities.resize(200);
    for (size_t i = 0; i < 200; ++i) {
        small_frame.heldout_gray_image.intensities[i] = static_cast<float>(i);
    }
    VisualPatchObservation small_patch = patch;
    small_patch.uv_px = Vec2(10.0, 5.0);
    small_frame.visual_patches = {small_patch};
    const KeyframeObservationBatch small_batch = build_keyframe_batch(small_frame);
    const auto &small_ev = small_batch.visual_patches[0].second;
    require(small_ev.image.width == 20 && small_ev.image.height == 10 &&
                small_ev.image.valid() &&
                small_ev.image.intensities == small_frame.heldout_gray_image.intensities,
            "小图未按图像边界有界裁剪");
    require_near(small_ev.cx, 50.0, 1e-12, "小图 ROI 原点应为 0");
    // 无效图像与中心越界均输出空 ROI，并保留原坐标样本。
    ObservationFrameRecord invalid_frame = frame;
    invalid_frame.heldout_gray_image = GrayImageView{};
    invalid_frame.visual_patches = {patch};
    const KeyframeObservationBatch invalid_batch = build_keyframe_batch(invalid_frame);
    const auto &invalid_ev = invalid_batch.visual_patches[0].second;
    require(!invalid_ev.image.valid() && invalid_ev.image.width == 0 &&
                invalid_ev.image.height == 0 && invalid_ev.cx == 50.0 &&
                invalid_ev.cy == 40.0 && invalid_ev.sample_uv.size() == 64 &&
                invalid_ev.sample_uv.front().x() == 50.0 - 3.5,
            "无效图像未退化为空 ROI 并保留原坐标样本");
    VisualPatchObservation outside = patch;
    outside.uv_px = Vec2(100.0, 40.0);
    ObservationFrameRecord outside_frame = frame;
    outside_frame.visual_patches = {outside};
    const KeyframeObservationBatch outside_batch = build_keyframe_batch(outside_frame);
    const auto &outside_ev = outside_batch.visual_patches[0].second;
    require(outside_ev.image.width == 0 && outside_ev.image.height == 0 &&
                outside_ev.image.intensities.empty() && outside_ev.cx == 50.0 &&
                outside_ev.cy == 40.0 && outside_ev.sample_uv.size() == 64,
            "中心越界未退化为空 ROI 并保留原坐标样本");
    require_near(outside_ev.sample_uv.back().x(), 100.0 + 3.5, 1e-12,
                 "中心越界 sample_uv 未按原坐标填充");
    outside.uv_px = Vec2(-0.1, 40.0);
    outside_frame.visual_patches = {outside, make_patch(0, 11, 123456, 9)};
    const auto neg_batch = build_keyframe_batch(outside_frame);
    require(neg_batch.visual_patches.size() == 1 &&
                neg_batch.visual_patches[0].second.image.width == 0,
            "负中心越界或零表面编号视觉块处理错误");
}

void check_multiview_refine_via_ledger() {
    constexpr double kPlaneZ = 2.1;
    const std::vector<Vec> points = plane_points(0.05, 0.05, kPlaneZ);
    const Vec surface_point(0.25, 0.25, kPlaneZ);
    const uint64_t surface_id = encode_surface_id_from_point(surface_point, 0.5, 0);
    SurfaceLedgerConfig config = make_ledger_config();
    config.map_config.active_min_hits = 1;
    config.map_config.verify_min_hits = 100;
    UnifiedSurfaceLedger ledger(config);
    const std::vector<Vec> camera_centers = {Vec(0.0, 0.0, 0.0), Vec(0.3, 0.0, 0.0)};
    for (size_t i = 0; i < camera_centers.size(); ++i) {
        const uint64_t kf = static_cast<uint64_t>(i + 1);
        const int64_t stamp = static_cast<int64_t>(i) * 100000000LL;
        ObservationFrameRecord frame = make_plane_frame(kf, stamp, points, surface_id, true, 1);
        frame.T_C_W = camera_pose_at(camera_centers[i]);
        frame.fx = 80.0;
        frame.fy = 80.0;
        frame.cx = 50.0;
        frame.cy = 50.0;
        frame.has_camera = true;
        frame.heldout_gray_image = render_plane_image(camera_centers[i], kPlaneZ);
        frame.visual_patches.push_back(make_wall_patch(surface_id, kf, stamp, 200 + kf,
                                                        camera_centers[i], surface_point));
        const KeyframeObservationBatch batch = build_keyframe_batch(frame);
        require(batch.visual_patches.size() == 1 &&
                    batch.visual_patches[0].second.sample_uv.size() == 64 &&
                    batch.visual_patches[0].second.image.width == 48 &&
                    batch.visual_patches[0].second.image.height == 48,
                "多视角视觉块未带入 8x8 网格与 48x48 ROI");
        (void)ledger.ingest_observation_frame(frame);
    }
    require(ledger.map().get_surface(surface_id).has_value(), "多视角场景表面未建立");
    const auto refined = ledger.mutable_map().refine_surface_normal_multiview(surface_id);
    require(refined.reason != "empty_reference_samples", "多视角精化仍为空参考样本");
    require(refined.reason != "insufficient_views" && refined.reason != "insufficient_parallax" &&
                refined.reason != "insufficient_visible_samples",
            "多视角精化未进入视差光度最小二乘");
    require(refined.updated && refined.reason == "ok", "有视差多视角精化未成功推进");
}

void check_observation_stream_strict_semantics() {
    const std::string finished_path = temp_path("ledger", "finished.umcobs");
    const std::string unfinished_path = temp_path("ledger", "unfinished.umcobs");
    const std::string v1_path = temp_path("ledger", "legacy_v1.umcobs");
    const std::string no_footer_path = temp_path("ledger", "no_footer.umcobs");
    ObservationFrameRecord frame0 = make_plane_frame(1, 1000000, {}, 0, true, 1);
    frame0.scan_seq = 1;
    frame0.has_camera = true;
    ObservationFrameRecord frame1 = make_empty_static_frame(2, -5, 3);
    frame1.scan_seq = 2;
    {
        ObservationStreamWriter writer(finished_path);
        require(!writer.is_finished(), "新写入器不应标记完成");
        writer.write_frame(frame0);
        writer.write_frame(frame1);
        require(writer.frames_written() == 2 && !writer.is_finished(), "写入帧计数或状态错误");
        writer.finish();
        require(writer.is_finished(), "finish 后未标记完成");
        writer.finish();
        require(writer.is_finished(), "重复 finish 后状态错误");
        require_throws<std::runtime_error>([&]() { writer.write_frame(frame0); },
                                           "finish 后仍允许写帧");
    }
    const std::vector<char> finished_bytes = read_bytes(finished_path);
    const std::string finished_text = bytes_text(finished_bytes);
    require(finished_text.find("UFRM") != std::string::npos,
            "v2 流缺少 UFRM 帧标记");
    require(finished_text.rfind("UEOF") == finished_text.size() - 12,
            "UEOF 流尾收据缺失或位置错误");
    const auto loaded = ObservationStreamReader::load_all(finished_path);
    require(loaded.size() == 2 && loaded[0].scan_seq == 1 && loaded[0].keyframe_id == 1 &&
                loaded[0].has_camera && loaded[1].scan_seq == 2 && loaded[1].stamp_ns == -5 &&
                loaded[1].calibration_revision == 3,
            "完成流回读字段错误");
    // 未调用 finish() 的写入器析构时不得补写 UEOF，默认读取必须拒绝。
    {
        ObservationStreamWriter writer(unfinished_path);
        writer.write_frame(frame0);
        writer.write_frame(frame1);
        require(!writer.is_finished(), "未 finish 写入器状态错误");
    }
    require(bytes_text(read_bytes(unfinished_path)).find("UEOF") == std::string::npos,
            "未 finish 的流仍写出 UEOF");
    require_throws<std::runtime_error>([&]() {
        (void)ObservationStreamReader::load_all(unfinished_path);
    }, "缺 UEOF 的流未被 load_all 拒绝");
    require_throws<std::runtime_error>([&]() {
        ObservationStreamReader reader(unfinished_path);
        ObservationFrameRecord frame;
        while (reader.read_next(frame)) {}
    }, "缺 UEOF 的流未被逐帧读取拒绝");
    write_bytes(no_footer_path,
                std::vector<char>(finished_bytes.begin(), finished_bytes.end() - 12));
    require_throws<std::runtime_error>([&]() {
        (void)ObservationStreamReader::load_all(no_footer_path);
    }, "缺失流尾收据的 v2 流未拒绝");
    // 构造 v1 字节流（版本 1、无 UFRM/UEOF、无 v2 新增字段）校验默认拒绝与显式兼容。
    std::vector<char> v1_bytes = {'U', 'M', 'C', 'O', 'B', 'S', '0', '1'};
    append_u32(v1_bytes, 1);
    append_legacy_v1_frame(v1_bytes, 10, 20, 1000000, true, 80.0);
    append_legacy_v1_frame(v1_bytes, 11, 21, 2000000, false, 0.0);
    write_bytes(v1_path, v1_bytes);
    require_throws<std::runtime_error>([&]() {
        ObservationStreamReader reader(v1_path);
        ObservationFrameRecord frame;
        while (reader.read_next(frame)) {}
    }, "默认 reader 未拒绝 v1 流");
    require_throws<std::runtime_error>([&]() {
        (void)ObservationStreamReader::load_all(v1_path);
    }, "默认 load_all 未拒绝 v1 流");
    const auto legacy = ObservationStreamReader::load_all(v1_path, true);
    require(legacy.size() == 2 && legacy[0].scan_seq == 10 && legacy[0].keyframe_id == 20 &&
                legacy[0].stamp_ns == 1000000 && legacy[0].has_camera &&
                std::abs(legacy[0].fx - 80.0) < 1e-12 && legacy[0].map_lidar_admitted &&
                legacy[0].calibration_revision == 1 && !legacy[1].has_camera &&
                legacy[1].keyframe_id == 21 && legacy[1].stamp_ns == 2000000,
            "显式 allow_legacy_v1 回读字段错误");
    ObservationStreamReader legacy_reader(v1_path, true);
    ObservationFrameRecord streamed;
    size_t legacy_count = 0;
    while (legacy_reader.read_next(streamed)) ++legacy_count;
    require(legacy_count == 2, "显式 allow_legacy_v1 逐帧读取帧数错误");
    for (const auto &path : {finished_path, unfinished_path, v1_path, no_footer_path}) {
        std::filesystem::remove(path);
    }
}

void check_surface_pruning_and_retirement_queue() {
    const std::vector<Vec> points_a = plane_points(0.05, 0.05, 0.0);
    const std::vector<Vec> points_b = plane_points(1.05, 0.05, 0.0);
    const uint64_t surface_a = encode_surface_id_from_point(Vec(0.25, 0.25, 0.0), 0.5, 0);
    const uint64_t surface_b = encode_surface_id_from_point(Vec(1.25, 0.25, 0.0), 0.5, 0);
    const VoxelKey voxel_a{0, 0, 0};
    const VoxelKey voxel_b{2, 0, 0};
    // max_surfaces=1 下旧表面被 LRU 驱逐后，显式退役集合、退役队列与槽位台账同步裁剪。
    {
        UnifiedSurfaceLedger ledger(make_ledger_config(1));
        ObservationFrameRecord f1 = make_plane_frame(1, 1000000, points_a, surface_a, true, 1);
        f1.visual_patches.push_back(make_patch(surface_a, 1, 1000000, 11));
        (void)ledger.ingest_observation_frame(f1);
        require(surface_state(ledger, surface_a) == LifecycleState::Candidate &&
                    ledger.visual_observations_for_surface(surface_a).size() == 1 &&
                    ledger.surfaces_in_voxel(voxel_a) == std::vector<uint64_t>{surface_a},
                "首帧表面或槽位台账错误");
        (void)ledger.ingest_observation_frame(make_retire_frame(2, 2000000, {surface_a}));
        require(surface_state(ledger, surface_a) == LifecycleState::Archived,
                "显式退役未即时生效");
        (void)ledger.ingest_observation_frame(
            make_plane_frame(3, 3000000, points_b, surface_b, true, 1));
        FusedSurfaceEstimate estimate;
        require(!ledger.lookup_surface(surface_a, estimate) &&
                    ledger.visual_observations_for_surface(surface_a).empty() &&
                    ledger.surfaces_in_voxel(voxel_a).empty() &&
                    ledger.drain_retired_surface_ids().empty(),
                "旧表面被驱逐后显式退役、队列或槽位未同步裁剪");
        (void)ledger.ingest_observation_frame(
            make_plane_frame(4, 4000000, points_a, surface_a, true, 1));
        require(ledger.lookup_surface(surface_a, estimate) &&
                    estimate.state == LifecycleState::Candidate &&
                    ledger.surfaces_in_voxel(voxel_a) == std::vector<uint64_t>{surface_a} &&
                    ledger.surfaces_in_voxel(voxel_b).empty(),
                "同编号表面重建被旧退役状态误压或槽位未重建");
    }
    // 非显式退役产生的争议通知在表面被驱逐后同样从队列清理。
    {
        UnifiedSurfaceLedger ledger(make_ledger_config(1));
        for (uint64_t kf = 1; kf <= 3; ++kf) {
            (void)ledger.ingest_observation_frame(make_plane_frame(
                kf, static_cast<int64_t>(kf) * 1000000, points_a, surface_a, true, 1));
        }
        require(surface_state(ledger, surface_a) == LifecycleState::Verified,
                "三帧未建立 Verified 表面");
        ObservationFrameRecord clear = make_retire_frame(4, 4000000, {});
        clear.map_lidar_admitted = false;
        RawRayEvidence ray;
        ray.keyframe_id = 4;
        ray.surface_id = surface_a;
        ray.stamp_ns = 4000000;
        ray.origin_I = Vec(0.25, 0.25, -2.0);
        ray.hit_point_I = Vec(0.25, 0.25, 4.0);
        ray.is_hit = false;
        clear.rays.push_back(ray);
        (void)ledger.ingest_observation_frame(clear);
        require(ledger.map().get_surface(surface_a)->state == LifecycleState::Disputed,
                "穿空射线未使表面进入 Disputed");
        (void)ledger.ingest_observation_frame(
            make_plane_frame(5, 5000000, points_b, surface_b, true, 1));
        FusedSurfaceEstimate estimate;
        require(!ledger.lookup_surface(surface_a, estimate) &&
                    ledger.drain_retired_surface_ids().empty(),
                "被驱逐的争议表面仍留在退役通知队列中");
    }
    // 未消费退役队列在 max_retired_queue 上限内保留最近唯一编号，丢弃项可重新入队。
    {
        const uint64_t surface_c = encode_surface_id_from_point(Vec(2.25, 0.25, 0.0), 0.5, 0);
        const uint64_t surface_d = encode_surface_id_from_point(Vec(3.25, 0.25, 0.0), 0.5, 0);
        UnifiedSurfaceLedger ledger(make_ledger_config(0, 3));
        for (uint64_t kf = 1; kf <= 3; ++kf) {
            (void)ledger.ingest_observation_frame(make_plane_frame(
                kf, static_cast<int64_t>(kf) * 1000000, points_a, surface_a, true, 1));
        }
        (void)ledger.ingest_observation_frame(make_retire_frame(4, 4000000, {surface_a}));
        require(surface_state(ledger, surface_a) == LifecycleState::Archived,
                "退役 A 未生效");
        (void)ledger.ingest_observation_frame(
            make_plane_frame(5, 5000000, points_a, surface_a, true, 1));
        require(surface_state(ledger, surface_a) == LifecycleState::Verified,
                "正几何复活未解除 A 的显式退役");
        (void)ledger.ingest_observation_frame(make_retire_frame(6, 6000000, {surface_b}));
        (void)ledger.ingest_observation_frame(make_retire_frame(7, 7000000, {surface_c}));
        (void)ledger.ingest_observation_frame(make_retire_frame(8, 8000000, {surface_d}));
        (void)ledger.ingest_observation_frame(make_retire_frame(9, 9000000, {surface_a}));
        (void)ledger.ingest_observation_frame(
            make_retire_frame(10, 10000000, {surface_a, surface_c}));
        require(surface_state(ledger, surface_a) == LifecycleState::Archived,
                "再次显式退役 A 未即时生效");
        const auto drained = ledger.drain_retired_surface_ids();
        require(drained.size() == 3 && drained[0] == surface_c && drained[1] == surface_d &&
                    drained[2] == surface_a && ledger.drain_retired_surface_ids().empty(),
                "退役队列上限、最旧丢弃或唯一性语义错误");
        (void)ledger.ingest_observation_frame(make_retire_frame(11, 11000000, {surface_b}));
        const auto redrained = ledger.drain_retired_surface_ids();
        require(redrained.size() == 1 && redrained[0] == surface_b,
                "排空后重新入队或重新写入失败");
    }
    // max_retired_queue=0 按注释约定表示不裁剪；校验顺序与不丢项。
    {
        UnifiedSurfaceLedger ledger(make_ledger_config(0, 0));
        std::vector<uint64_t> expected;
        for (uint64_t i = 0; i < 5; ++i) {
            const uint64_t id = encode_surface_id(VoxelKey{static_cast<int64_t>(i), 0, 0}, 0);
            expected.push_back(id);
            (void)ledger.ingest_observation_frame(
                make_retire_frame(i + 1, static_cast<int64_t>(i + 1) * 1000, {id}));
        }
        require(ledger.drain_retired_surface_ids() == expected,
                "max_retired_queue=0 未按约定不裁剪队列");
    }
}

void check_reset_generation_clears_derived_state() {
    const std::vector<Vec> points = plane_points(0.05, 0.05, 0.0);
    const uint64_t surface_id = encode_surface_id_from_point(Vec(0.25, 0.25, 0.0), 0.5, 0);
    const VoxelKey voxel{0, 0, 0};
    UnifiedSurfaceLedger ledger(make_ledger_config(0, 8));
    for (uint64_t kf = 1; kf <= 3; ++kf) {
        ObservationFrameRecord frame = make_plane_frame(kf, static_cast<int64_t>(kf) * 1000000,
                                                        points, surface_id, true, 1);
        frame.visual_patches.push_back(make_patch(surface_id, kf, frame.stamp_ns, 300 + kf));
        frame.semantic_updates.emplace_back(surface_id, SemanticEvidence{1, -0.1F, 1});
        (void)ledger.ingest_observation_frame(frame);
    }
    (void)ledger.ingest_observation_frame(make_retire_frame(4, 4000000, {surface_id}));
    require(surface_state(ledger, surface_id) == LifecycleState::Archived &&
                !ledger.visual_observations_for_surface(surface_id).empty() &&
                !ledger.semantic_evidence_for_surface(surface_id).empty() &&
                ledger.surfaces_in_voxel(voxel) == std::vector<uint64_t>{surface_id},
            "重置前派生态未建立");
    ledger.mutable_map().trigger_reset();
    FusedSurfaceEstimate estimate;
    require(!ledger.lookup_surface(surface_id, estimate) &&
                ledger.visual_observations_for_surface(surface_id).empty() &&
                ledger.semantic_evidence_for_surface(surface_id).empty() &&
                ledger.surfaces_in_voxel(voxel).empty(),
            "reset_generation 递增后查询仍暴露旧派生态");
    (void)ledger.ingest_observation_frame(make_empty_static_frame(9, 9000000, 1));
    require(!ledger.lookup_surface(surface_id, estimate) &&
                ledger.visual_observations_for_surface(surface_id).empty() &&
                ledger.semantic_evidence_for_surface(surface_id).empty() &&
                ledger.surfaces_in_voxel(voxel).empty() &&
                ledger.drain_retired_surface_ids().empty() &&
                ledger.lifecycle_summary().keyframes == 0 &&
                ledger.lifecycle_summary().verified == 0,
            "reset_generation 递增后派生态、槽位或退役队列未清空");
}

void check_voxel_surfaces_all_slots() {
    const VoxelKey voxel{10, 20, 30};
    std::vector<uint64_t> ids;
    for (uint8_t slot = 0; slot < 8; ++slot) ids.push_back(encode_surface_id(voxel, slot));
    const std::vector<Vec> points = plane_points(5.05, 10.05, 15.25);
    UnifiedSurfaceLedger ledger(make_ledger_config());
    ObservationFrameRecord frame = make_plane_frame(1, 1000000, points, ids[0], true, 1);
    add_lidar_points(frame, points, ids[1]);
    add_lidar_points(frame, points, ids[6]);
    add_lidar_points(frame, points, ids[7]);
    RawRayEvidence ray;
    ray.keyframe_id = 1;
    ray.surface_id = ids[2];
    ray.stamp_ns = 1000000;
    ray.origin_I = Vec(5.25, 10.25, 14.0);
    ray.hit_point_I = Vec(5.25, 10.25, 16.0);
    ray.is_hit = false;
    frame.rays.push_back(ray);
    frame.visual_patches.push_back(make_patch(ids[3], 1, 1000000, 41));
    frame.visual_patches.push_back(make_patch(1, 1, 1000000, 42));
    frame.semantic_updates.emplace_back(ids[4], SemanticEvidence{5, -0.1F, 1});
    frame.retired_surface_ids = {ids[5]};
    (void)ledger.ingest_observation_frame(frame);
    std::vector<uint64_t> expected = ids;
    std::sort(expected.begin(), expected.end());
    for (size_t i = 1; i < expected.size(); ++i) {
        require(expected[i - 1] < expected[i], "槽位 0..7 编号应互异");
    }
    require(ledger.surfaces_in_voxel(voxel) == expected &&
                ledger.surfaces_in_voxel(VoxelKey{0, 0, 0}).empty(),
            "体素槽位 0..7 表面未全部登记或未按升序返回");
    const uint64_t other_id = encode_surface_id(VoxelKey{11, 21, 31}, 0);
    (void)ledger.ingest_observation_frame(
        make_plane_frame(2, 2000000, points, other_id, true, 2));
    require(ledger.surfaces_in_voxel(VoxelKey{11, 21, 31}).empty(),
            "被拒帧登记了体素槽位台账");
    ledger.mutable_map().trigger_reset();
    (void)ledger.ingest_observation_frame(make_empty_static_frame(3, 3000000, 1));
    require(ledger.surfaces_in_voxel(voxel).empty() &&
                ledger.visual_observations_for_surface(ids[3]).empty() &&
                ledger.drain_retired_surface_ids().empty(),
            "reset_generation 递增后槽位台账或视觉/退役队列未清空");
    // 淘汰时仅清理被驱逐编号，同体素剩余槽位保留。
    const uint64_t slot0 = encode_surface_id(voxel, 0);
    const uint64_t slot1 = encode_surface_id(voxel, 1);
    UnifiedSurfaceLedger evict_ledger(make_ledger_config(1));
    (void)evict_ledger.ingest_observation_frame(make_plane_frame(1, 1000000, points, slot0, true, 1));
    require(evict_ledger.surfaces_in_voxel(voxel) == std::vector<uint64_t>{slot0},
            "淘汰前槽位 0 登记错误");
    (void)evict_ledger.ingest_observation_frame(make_plane_frame(2, 2000000, points, slot1, true, 1));
    FusedSurfaceEstimate estimate;
    require(!evict_ledger.lookup_surface(slot0, estimate) &&
                evict_ledger.lookup_surface(slot1, estimate) &&
                evict_ledger.surfaces_in_voxel(voxel) == std::vector<uint64_t>{slot1},
            "旧表面淘汰后同体素槽位台账未同步清理");
}

} // 匿名命名空间

void run_unified_surface_observation_ledger_tests(const std::string &argv0) {
    (void)argv0;
    check_calibration_revision_passthrough_and_rejection();
    check_keyframe_rejection_isolation();
    check_build_keyframe_batch_roi();
    check_multiview_refine_via_ledger();
    check_observation_stream_strict_semantics();
    check_surface_pruning_and_retirement_queue();
    check_reset_generation_clears_derived_state();
    check_voxel_surfaces_all_slots();
}
