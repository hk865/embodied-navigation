#include "embodied_navigation/unified_map_core/multimodal_surface_motion.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"
#include "multimodal_motion_scene_render.hpp"
#include "multimodal_visual_checks.hpp"
#include "multimodal_causal_checks.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <unistd.h>
#include <vector>

using namespace embodied_navigation::unified_map;
using namespace embodied_navigation::unified_map::motion_eval;

namespace {

int g_failures = 0;

void check(bool condition, const std::string &message) {
    if (!condition) {
        std::cerr << "[FAIL] " << message << "\n";
        ++g_failures;
    }
}

template <typename T>
void check_near(T actual, T expected, T tolerance, const std::string &message) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::cerr << "[FAIL] " << message << " actual=" << actual << " expected=" << expected
                  << " tol=" << tolerance << "\n";
        ++g_failures;
    }
}

uint64_t voxel_sid(double x, double y, double z) {
    return encode_surface_id_from_point(Eigen::Vector3d(x, y, z), 0.5, 0);
}

bool is_moving_or_gone(SurfaceMotionState state) {
    return state == SurfaceMotionState::MovingForeground ||
           state == SurfaceMotionState::DisappearedStructure;
}

// 构造纯旋转测试用的静态墙面渲染图：相机绕 y 轴旋转，墙面固定于世界系 z=3.05。
GrayImageView render_rotation_wall(const Eigen::Isometry3d &T_C_W, double exposure_a,
                                   int width = 160, int height = 120, double fx = 250.0,
                                   double fy = 250.0, double cx = 80.0, double cy = 60.0) {
    GrayImageView image;
    image.width = width;
    image.height = height;
    image.intensities.resize(static_cast<size_t>(width) * height);
    const Eigen::Isometry3d T_W_C = T_C_W.inverse();
    for (int v = 0; v < height; ++v) {
        for (int u = 0; u < width; ++u) {
            const Eigen::Vector3d dir_C((static_cast<double>(u) - cx) / fx,
                                        (static_cast<double>(v) - cy) / fy, 1.0);
            const Eigen::Vector3d dir_W = T_W_C.linear() * dir_C;
            double intensity = 20.0;
            if (dir_W.z() > 1e-6) {
                const double t = (3.05 - T_W_C.translation().z()) / dir_W.z();
                const Eigen::Vector3d point_W = T_W_C.translation() + t * dir_W;
                if (std::abs(point_W.x()) <= 1.4 && std::abs(point_W.y()) <= 1.0) {
                    intensity = exposure_a * bench_texture(0, point_W.x(), point_W.y());
                }
            }
            image.intensities[static_cast<size_t>(v) * width + u] =
                static_cast<float>(std::max(0.0, std::min(255.0, intensity)));
        }
    }
    return image;
}

// 构造纯旋转场景单帧：静态墙面点固定于世界系，传感器/相机仅绕 y 轴旋转，不产生平移视差。
ObservationFrameRecord make_rotation_frame(int frame, int64_t stamp_ns) {
    const double angle = 0.02 * static_cast<double>(frame);
    const Eigen::Isometry3d T_W_I = Eigen::Isometry3d(Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitY()));
    const Eigen::Isometry3d T_C_W = T_W_I.inverse();
    const double exposure_a = 1.0;
    ObservationFrameRecord record;
    record.scan_seq = static_cast<uint64_t>(frame) + 1;
    record.keyframe_id = static_cast<uint64_t>(frame) + 1;
    record.stamp_ns = stamp_ns;
    record.T_W_I = T_W_I;
    record.T_C_W = T_C_W;
    record.fx = 250.0;
    record.fy = 250.0;
    record.cx = 80.0;
    record.cy = 60.0;
    record.has_camera = true;
    record.map_lidar_admitted = true;
    record.calibration_revision = 1;
    record.exposure_a = exposure_a;
    record.heldout_gray_image = render_rotation_wall(T_C_W, exposure_a);
    for (int iy = 0; iy < 15; ++iy) {
        for (int ix = 0; ix < 21; ++ix) {
            const Eigen::Vector3d point_W(-1.2 + 0.12 * ix, -0.84 + 0.12 * iy, 3.05);
            ObservationFrameRecord::LidarPointObs observation;
            observation.point_W = point_W;
            observation.point_I = T_W_I.inverse() * point_W;
            observation.surface_id = encode_surface_id_from_point(point_W, 0.5, 0);
            observation.is_static = true;
            record.lidar_points.push_back(observation);
        }
    }
    const Eigen::Vector3d patch_centers[3] = {Eigen::Vector3d(0.0, 0.0, 3.05),
                                              Eigen::Vector3d(0.4, 0.3, 3.05),
                                              Eigen::Vector3d(-0.4, -0.2, 3.05)};
    for (int index = 0; index < 3; ++index) {
        const Eigen::Vector3d point_W = patch_centers[index];
        const Eigen::Vector3d point_C = T_C_W * point_W;
        if (!(point_C.z() > 0.1)) {
            continue;
        }
        const double u = record.fx * point_C.x() / point_C.z() + record.cx;
        const double v = record.fy * point_C.y() / point_C.z() + record.cy;
        double center = 0.0;
        double gu = 0.0;
        double gv = 0.0;
        if (!record.heldout_gray_image.sample_bilinear(u, v, center, gu, gv)) {
            continue;
        }
        VisualPatchObservation patch;
        patch.surface_id = encode_surface_id_from_point(point_W, 0.5, 0);
        patch.visual_point_id = static_cast<uint64_t>(index + 1);
        patch.keyframe_id = record.keyframe_id;
        patch.stamp_ns = stamp_ns;
        patch.point_W = point_W;
        patch.normal_W = Eigen::Vector3d(0.0, 0.0, -1.0);
        patch.uv_px = Eigen::Vector2d(u, v);
        patch.grad_uv = Eigen::Vector2d(gu, gv);
        patch.fx = record.fx;
        patch.fy = record.fy;
        patch.cx = record.cx;
        patch.cy = record.cy;
        patch.T_C_W = T_C_W;
        patch.exposure_a = exposure_a;
        patch.exposure_b = 0.0;
        patch.intensity_sigma = 4.0;
        patch.patch_side = 8;
        bool valid = true;
        for (int py = 0; py < 8 && valid; ++py) {
            for (int px = 0; px < 8; ++px) {
                double intensity = 0.0;
                double gx = 0.0;
                double gy = 0.0;
                if (!record.heldout_gray_image.sample_bilinear(
                        u + px - 3.5, v + py - 3.5, intensity, gx, gy)) {
                    valid = false;
                    break;
                }
                patch.ref_patch.push_back(static_cast<float>(intensity));
            }
        }
        if (valid) {
            record.visual_patches.push_back(std::move(patch));
        }
    }
    return record;
}

std::string read_text(const std::filesystem::path &path) {
    std::ifstream input(path, std::ios::binary);
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

// 对受控场景逐帧运行并返回全部帧结果。
std::vector<SurfaceMotionFrameResult> run_scene(BenchScene scene, SurfaceMotionArm arm,
                                                int frame_count, size_t warmup = 5) {
    SurfaceMotionConfig config = make_surface_motion_config(arm);
    config.emit_decisions = true;
    config.evaluate_heldout = true;
    SurfaceMotionTracker tracker(config);
    std::vector<SurfaceMotionFrameResult> results;
    for (int frame = 0; frame < frame_count; ++frame) {
        BenchFrameGT gt;
        ObservationFrameRecord record = make_benchmark_frame(scene, frame, gt);
        results.push_back(tracker.process_frame(record));
    }
    (void)warmup;
    return results;
}

// ① 极慢亚体素运动：Arm 3 在体素边界跨越前 < 1 s 检出，Arm 1 明显滞后。
void test_slow_motion_detection() {
    const int frames = bench_scene_frame_count(BenchScene::SlowSubvoxelForeground);
    const uint64_t panel_voxel = voxel_sid(0.25, 0.25, 2.25);
    struct Outcome {
        int detect_frame = -1;
        int cross_frame = -1;
        size_t pre_total = 0;
        size_t pre_admitted = 0;
        size_t flow_evaluated = 0;
        size_t flow_reliable = 0;
    };
    const auto run_arm = [&](SurfaceMotionArm arm) {
        Outcome outcome;
        SurfaceMotionConfig config = make_surface_motion_config(arm);
        config.emit_decisions = true;
        SurfaceMotionTracker tracker(config);
        for (int frame = 0; frame < frames; ++frame) {
            BenchFrameGT gt;
            ObservationFrameRecord record = make_benchmark_frame(
                BenchScene::SlowSubvoxelForeground, frame, gt);
            const SurfaceMotionFrameResult result = tracker.process_frame(record);
            outcome.flow_evaluated += result.flow_patches_evaluated;
            outcome.flow_reliable += result.flow_patches_reliable;
            if (frame >= 10) {
                bool panel_points = false;
                bool initial_voxel_points = false;
                for (size_t i = 0; i < record.lidar_points.size(); ++i) {
                    if (gt.point_object_ids[i] == 1) {
                        panel_points = true;
                        if (record.lidar_points[i].surface_id == panel_voxel) {
                            initial_voxel_points = true;
                        }
                    }
                }
                if (panel_points && !initial_voxel_points && outcome.cross_frame < 0) {
                    outcome.cross_frame = frame;
                }
                const auto panel = tracker.lookup_surface(panel_voxel);
                if (panel && is_moving_or_gone(panel->state) && outcome.detect_frame < 0) {
                    outcome.detect_frame = frame;
                }
                if (outcome.cross_frame < 0 || frame < outcome.cross_frame) {
                    for (size_t i = 0; i < record.lidar_points.size(); ++i) {
                        if (gt.point_dynamic[i] == 0) {
                            continue;
                        }
                        ++outcome.pre_total;
                        const auto after = tracker.lookup_surface(record.lidar_points[i].surface_id);
                        if (after && after->admit_for_matching) {
                            ++outcome.pre_admitted;
                        }
                    }
                }
            }
        }
        return outcome;
    };
    const Outcome arm1 = run_arm(SurfaceMotionArm::LidarVoxelVisibilityOnly);
    const Outcome arm2 = run_arm(SurfaceMotionArm::LidarSubvoxelGeometryAndVisibility);
    const Outcome arm3 = run_arm(SurfaceMotionArm::FullMultimodalSurfaceMotion);
    check(arm3.cross_frame > 0, "场景 A 应观测到体素边界跨越帧");
    check(arm1.detect_frame > arm1.cross_frame,
          "Arm 1 应在体素跨越之后才检出（预期滞后）");
    for (const auto *outcome : {&arm2, &arm3}) {
        const double latency_s =
            outcome->detect_frame >= 10 ? 0.1 * (outcome->detect_frame - 10) : 99.0;
        check(outcome->detect_frame >= 0 && latency_s < 1.0,
              "Arm 2/3 应在 1.0 s 内检出慢速运动");
        check(outcome->detect_frame < outcome->cross_frame,
              "Arm 2/3 应在体素边界跨越前检出");
        check(outcome->pre_total > 0, "场景 A 应存在跨体素前动态点样本");
        const double admitted_ratio =
            static_cast<double>(outcome->pre_admitted) / static_cast<double>(outcome->pre_total);
        check(admitted_ratio < 0.05, "Arm 2/3 跨体素前动态点几乎不应泄漏进静态匹配");
    }
    check(arm1.pre_total > 0 && arm1.pre_admitted == arm1.pre_total,
          "Arm 1 跨体素前动态点应全部被当作静态匹配候选");
    check(arm3.flow_evaluated > 0 && arm3.flow_reliable > 0,
          "Arm 3 应实际评估并得到可靠亚像素流");
    (void)run_scene;
}

// ② 暂时遮挡：已验证静态墙进入 TemporaryOcclusion，后验冻结且零误删；遮挡解除后恢复静态。
void test_temporary_occlusion_protection() {
    SurfaceMotionConfig config = make_surface_motion_config(SurfaceMotionArm::FullMultimodalSurfaceMotion);
    config.emit_decisions = true;
    SurfaceMotionTracker tracker(config);
    const int frames = bench_scene_frame_count(BenchScene::TemporaryOcclusion);
    std::unordered_map<uint64_t, double> prev_q;
    std::unordered_map<uint64_t, double> frozen_q;
    std::unordered_set<uint64_t> verified_wall;
    std::unordered_set<uint64_t> occluded_wall_sids;
    std::unordered_set<uint64_t> false_deleted;
    bool any_protected_flag = false;
    for (int frame = 0; frame < frames; ++frame) {
        BenchFrameGT gt;
        ObservationFrameRecord record = make_benchmark_frame(
            BenchScene::TemporaryOcclusion, frame, gt);
        (void)tracker.process_frame(record);
        for (const auto &rec : tracker.records()) {
            if (gt.wall_voxel_total.count(rec.surface_id) == 0) {
                continue;
            }
            if (frame == 9 && rec.admit_for_matching) {
                verified_wall.insert(rec.surface_id);
            }
            if (frame >= 10 && verified_wall.count(rec.surface_id) != 0 &&
                (rec.state == SurfaceMotionState::MovingForeground ||
                 rec.state == SurfaceMotionState::DisappearedStructure ||
                 !rec.admit_for_matching)) {
                false_deleted.insert(rec.surface_id);
            }
            if (frame >= 10 && frame <= 29 &&
                rec.state == SurfaceMotionState::TemporaryOcclusion) {
                occluded_wall_sids.insert(rec.surface_id);
                any_protected_flag = any_protected_flag || rec.occlusion_protected;
                if (frozen_q.count(rec.surface_id) == 0) {
                    const auto it = prev_q.find(rec.surface_id);
                    if (it != prev_q.end()) {
                        frozen_q[rec.surface_id] = it->second;
                    }
                }
                const auto frozen = frozen_q.find(rec.surface_id);
                if (frozen != frozen_q.end()) {
                    check_near(rec.static_probability, frozen->second, 1e-9,
                               "TemporaryOcclusion 期间静态概率必须严格冻结");
                }
            }
            prev_q[rec.surface_id] = rec.static_probability;
        }
    }
    check(!occluded_wall_sids.empty(), "场景 B 应观测到墙面暂时遮挡");
    check(any_protected_flag, "TemporaryOcclusion 应标记 occlusion_protected");
    check(false_deleted.empty(), "场景 B 已验证静态墙不应被误删或丢失匹配资格");
    int recovered = 0;
    for (uint64_t sid : occluded_wall_sids) {
        const auto final_record = tracker.lookup_surface(sid);
        if (final_record && final_record->state == SurfaceMotionState::StaticBackground &&
            final_record->admit_for_matching) {
            ++recovered;
            const auto frozen = frozen_q.find(sid);
            if (frozen != frozen_q.end()) {
                check(final_record->static_probability + 1e-9 >= frozen->second,
                      "遮挡解除后静态后验不得低于遮挡前");
            }
        }
    }
    check(recovered == static_cast<int>(occluded_wall_sids.size()),
          "遮挡解除后全部受影响静态墙应恢复 StaticBackground");
}

// ③ 独立视角无遮挡穿空确认消失；同一视角重复穿空不得提前确认。
void test_independent_pass_disappearance() {
    SurfaceMotionConfig config = make_surface_motion_config(
        SurfaceMotionArm::LidarSubvoxelGeometryAndVisibility);
    config.emit_decisions = true;
    SurfaceMotionTracker tracker(config);
    const uint64_t chair_voxel = voxel_sid(0.2, 0.2, 2.25);
    int disappearance_frame = -1;
    bool early_disappearance = false;
    for (int frame = 0; frame < 35; ++frame) {
        BenchFrameGT gt;
        ObservationFrameRecord record = make_benchmark_frame(
            BenchScene::DisappearedStaticObject, frame, gt);
        const SurfaceMotionFrameResult result = tracker.process_frame(record);
        (void)result;
        const auto chair = tracker.lookup_surface(chair_voxel);
        check(chair.has_value(), "场景 C 应追踪到椅子表面");
        if (!chair) {
            break;
        }
        if (frame == 14) {
            check(chair->state == SurfaceMotionState::StaticBackground && chair->admit_for_matching,
                  "移除前椅子应为 StaticBackground 且参与匹配");
        }
        if (frame >= 15 && frame <= 18 && chair->state == SurfaceMotionState::DisappearedStructure) {
            early_disappearance = true;
        }
        if (chair->state == SurfaceMotionState::DisappearedStructure && disappearance_frame < 0) {
            disappearance_frame = frame;
        }
    }
    check(!early_disappearance, "首次穿空后不足独立视角间隔不应提前确认消失");
    check(disappearance_frame >= 20 && disappearance_frame <= 23,
          "多视角无遮挡穿空应在独立视角确认后进入 DisappearedStructure");
    const auto final_chair = tracker.lookup_surface(chair_voxel);
    check(final_chair && final_chair->state == SurfaceMotionState::DisappearedStructure &&
              !final_chair->admit_for_matching,
          "消失结构应移出匹配前门控");
}

// ④ 新位置停稳的箱子：NewlyAppearedForeground -> RelocatedStoppedObject，更新存在阶段。
void test_relocated_stopped_object() {
    SurfaceMotionConfig config = make_surface_motion_config(SurfaceMotionArm::FullMultimodalSurfaceMotion);
    config.emit_decisions = true;
    SurfaceMotionTracker tracker(config);
    const uint64_t new_box = voxel_sid(0.35, 0.25, 2.25);
    const uint64_t old_box = voxel_sid(-0.35, -0.25, 2.25);
    SurfaceMotionRecord newly_record;
    bool seen_newly = false;
    int relocation_frame = -1;
    int old_gone_frame = -1;
    bool prior_ghost = false;
    for (int frame = 0; frame < 32; ++frame) {
        BenchFrameGT gt;
        ObservationFrameRecord record = make_benchmark_frame(
            BenchScene::RelocatedStoppedObject, frame, gt);
        (void)tracker.process_frame(record);
        const auto box = tracker.lookup_surface(new_box);
        if (frame == 15 && box) {
            seen_newly = box->state == SurfaceMotionState::NewlyAppearedForeground;
            newly_record = *box;
            check(!box->admit_for_matching, "新现在已验证自由空间的箱子应暂隔离不参与匹配");
            check(box->appeared_in_verified_free_space,
                  "新位置箱子应标记为在已验证自由空间出现");
        }
        if (frame >= 15 && box && box->state == SurfaceMotionState::RelocatedStoppedObject &&
            relocation_frame < 0) {
            relocation_frame = frame;
            check(box->admit_for_matching, "停稳确认后的重定位物体应按配置恢复匹配");
            check(box->existence_first_seen_ns == record.stamp_ns,
                  "重定位静止物体应开启新的存在阶段");
        }
        const auto old = tracker.lookup_surface(old_box);
        if (old && old->state == SurfaceMotionState::DisappearedStructure && old_gone_frame < 0) {
            old_gone_frame = frame;
        }
        if (frame >= 21 && old && old->admit_for_matching) {
            prior_ghost = true;
        }
    }
    check(seen_newly, "场景 D 箱子应以 NewlyAppearedForeground 首次出现");
    check(relocation_frame == 18, "停稳观测窗后应在第 18 帧收敛为 RelocatedStoppedObject");
    check(old_gone_frame >= 20 && old_gone_frame <= 23,
          "旧位置箱子应通过独立视角穿空进入 DisappearedStructure");
    check(!prior_ghost, "旧位置箱子消失后不得残留为可匹配鬼影");
    (void)newly_record;
}

// ⑤ 纯旋转零视差：平面单应投影完全补偿旋转，不虚报动态。
void test_pure_rotation_no_false_motion() {
    SurfaceMotionConfig config = make_surface_motion_config(SurfaceMotionArm::FullMultimodalSurfaceMotion);
    config.emit_decisions = true;
    SurfaceMotionTracker tracker(config);
    const int64_t base = 1800000000000000000LL;
    double flow_sum = 0.0;
    size_t flow_count = 0;
    size_t moving_frames = 0;
    for (int frame = 0; frame < 12; ++frame) {
        ObservationFrameRecord record = make_rotation_frame(frame, base + frame * 100000000LL);
        const SurfaceMotionFrameResult result = tracker.process_frame(record);
        flow_sum += result.flow_abs_sum_px;
        flow_count += result.flow_patches_reliable;
        if (frame >= 4) {
            for (const auto &rec : tracker.records()) {
                if (rec.state == SurfaceMotionState::MovingForeground ||
                    rec.state == SurfaceMotionState::DisappearedStructure) {
                    ++moving_frames;
                }
            }
        }
    }
    check(moving_frames == 0, "纯旋转零视差不应产生任何 Moving/Disappeared 表面");
    check(flow_count > 0, "纯旋转场景应实际评估可靠视觉流");
    const double flow_mean = flow_count > 0 ? flow_sum / static_cast<double>(flow_count) : 1e9;
    check(flow_mean < 1.0, "纯旋转下经平面单应补偿后的残余像素流应接近零");
    for (const auto &rec : tracker.records()) {
        if (rec.observations >= 5) {
            check(rec.state == SurfaceMotionState::StaticBackground && rec.admit_for_matching,
                  "纯旋转下稳定静态表面应保持 StaticBackground 并参与匹配");
        }
    }
}

// ⑥ 严格因果性与遮挡冻结：未来帧篡改不影响当前帧前 q_j；遮挡帧 q_j 冻结。
void test_strict_causality_and_occlusion_freeze() {
    const int frame_count = 34;
    std::vector<ObservationFrameRecord> frames;
    std::vector<BenchFrameGT> gts;
    for (int frame = 0; frame < frame_count; ++frame) {
        BenchFrameGT gt;
        frames.push_back(make_benchmark_frame(BenchScene::TemporaryOcclusion, frame, gt));
        gts.push_back(gt);
    }
    // 选取一个第 12 帧可见、随后被行人完全遮挡的墙面体素。
    uint64_t occluded_sid = 0;
    for (const auto &entry : gts[16].wall_voxel_total) {
        const auto visible12 = gts[12].wall_voxel_visible.find(entry.first);
        const bool vis12 = visible12 != gts[12].wall_voxel_visible.end() && visible12->second > 0;
        if (!vis12) {
            continue;
        }
        bool occluded_later = false;
        for (int frame = 15; frame <= 20; ++frame) {
            const auto it = gts[static_cast<size_t>(frame)].wall_voxel_visible.find(entry.first);
            if (it == gts[static_cast<size_t>(frame)].wall_voxel_visible.end() || it->second == 0) {
                occluded_later = true;
                break;
            }
        }
        if (occluded_later) {
            occluded_sid = entry.first;
            break;
        }
    }
    check(occluded_sid != 0, "场景 B 应存在先可见后完全遮挡的墙面体素");
    if (occluded_sid == 0) {
        return;
    }
    const auto run_sequence = [&](const std::vector<int> &indices) {
        SurfaceMotionConfig config = make_surface_motion_config(
            SurfaceMotionArm::FullMultimodalSurfaceMotion);
        config.emit_decisions = true;
        SurfaceMotionTracker tracker(config);
        std::vector<SurfaceMotionRecord> history;
        for (int index : indices) {
            (void)tracker.process_frame(frames[static_cast<size_t>(index)]);
            const auto rec = tracker.lookup_surface(occluded_sid);
            history.push_back(rec.has_value() ? *rec : SurfaceMotionRecord{});
        }
        return history;
    };
    std::vector<int> clean_indices;
    for (int i = 0; i < frame_count; ++i) {
        clean_indices.push_back(i);
    }
    const auto clean = run_sequence(clean_indices);
    int freeze_start = -1;
    int recovered_frame = -1;
    double frozen_q = 0.0;
    for (int i = 0; i < frame_count; ++i) {
        const auto &rec = clean[static_cast<size_t>(i)];
        if (rec.state == SurfaceMotionState::TemporaryOcclusion) {
            if (freeze_start < 0) {
                freeze_start = i;
                frozen_q = rec.static_probability;
                check(i > 0 && clean[static_cast<size_t>(i - 1)].state ==
                                  SurfaceMotionState::StaticBackground,
                      "遮挡应发生在 StaticBackground 之后");
                check_near(clean[static_cast<size_t>(i - 1)].static_probability, frozen_q, 0.0,
                           "进入遮挡帧 q_j 必须与前一帧严格冻结一致");
            }
            check_near(rec.static_probability, frozen_q, 0.0, "遮挡期间 q_j 必须严格冻结");
            check(rec.admit_for_matching, "遮挡保护期间墙应保持匹配资格");
        }
        if (freeze_start >= 0 && recovered_frame < 0 &&
            rec.state == SurfaceMotionState::StaticBackground && rec.admit_for_matching) {
            recovered_frame = i;
            check(rec.static_probability + 1e-9 >= frozen_q,
                  "遮挡解除后静态后验不得低于冻结值");
        }
    }
    check(freeze_start >= 14, "所选墙面体素应在第 14 帧之后才被遮挡");
    check(recovered_frame > freeze_start, "遮挡解除后墙体素应恢复 StaticBackground 并可匹配");
    // 未来帧篡改：遮挡发生前的前缀帧状态/后验必须完全不变。
    std::vector<int> tampered_indices;
    for (int i = 0; i < freeze_start; ++i) {
        tampered_indices.push_back(i);
    }
    for (int i = freeze_start; i < frame_count; ++i) {
        tampered_indices.push_back(0);
    }
    const auto tampered = run_sequence(tampered_indices);
    for (int i = 0; i < freeze_start; ++i) {
        check(clean[static_cast<size_t>(i)].state == tampered[static_cast<size_t>(i)].state,
              "未来帧篡改不得改变当前帧前状态");
        check_near(clean[static_cast<size_t>(i)].static_probability,
                   tampered[static_cast<size_t>(i)].static_probability, 0.0,
                   "未来帧篡改不得影响当前帧前 q_j");
    }
    // 遮挡帧之后替换未来帧，不应改变遮挡帧及之前的 q_j。
    std::vector<int> diverged_indices;
    const int prefix_end = std::min(freeze_start + 2, frame_count - 1);
    for (int i = 0; i <= prefix_end; ++i) {
        diverged_indices.push_back(i);
    }
    for (int i = prefix_end + 1; i < frame_count; ++i) {
        diverged_indices.push_back(0);
    }
    const auto diverged = run_sequence(diverged_indices);
    for (int i = 0; i <= prefix_end; ++i) {
        check_near(clean[static_cast<size_t>(i)].static_probability,
                   diverged[static_cast<size_t>(i)].static_probability, 0.0,
                   "后续帧内容不得反向影响遮挡帧前 q_j");
    }
}

// ⑦ 三臂消融指标差异与评测工具 JSON 序列化完备性。
void test_arm_metrics_and_json_serialization(const std::string &argv0) {
    check(std::string(surface_motion_arm_name(SurfaceMotionArm::LidarVoxelVisibilityOnly)) ==
              "lidar_voxel_visibility_only",
          "Arm 1 名称应固定");
    check(std::string(surface_motion_arm_name(
                  SurfaceMotionArm::LidarSubvoxelGeometryAndVisibility)) ==
              "lidar_subvoxel_geometry_and_visibility",
          "Arm 2 名称应固定");
    check(std::string(surface_motion_arm_name(SurfaceMotionArm::FullMultimodalSurfaceMotion)) ==
              "full_multimodal_surface_motion",
          "Arm 3 名称应固定");
    check(std::string(surface_motion_state_name(SurfaceMotionState::TemporaryOcclusion)) ==
              "temporary_occlusion",
          "六态状态名称应固定");

    // 场景 A 前 22 帧：Arm 1 不报运动；Arm 2/3 检出 MovingForeground；Arm 3 有可靠流。
    struct ArmSummary {
        size_t moving = 0;
        size_t isolated = 0;
        size_t flow_reliable = 0;
        double motion_score_max = 0.0;
        size_t lidar_total = 0;
        size_t visual_total = 0;
    };
    const auto summarize = [&](SurfaceMotionArm arm) {
        ArmSummary summary;
        SurfaceMotionConfig config = make_surface_motion_config(arm);
        config.emit_decisions = true;
        SurfaceMotionTracker tracker(config);
        for (int frame = 0; frame < 22; ++frame) {
            BenchFrameGT gt;
            ObservationFrameRecord record = make_benchmark_frame(
                BenchScene::SlowSubvoxelForeground, frame, gt);
            const SurfaceMotionFrameResult result = tracker.process_frame(record);
            summary.moving += result.moving_foreground;
            summary.isolated += result.newly_appeared_foreground;
            summary.flow_reliable += result.flow_patches_reliable;
            summary.lidar_total += result.lidar_total_probes;
            summary.visual_total += result.visual_total_probes;
            for (const auto &decision : result.decisions) {
                summary.motion_score_max =
                    std::max(summary.motion_score_max, decision.inconsistency.plane);
            }
        }
        return summary;
    };
    const ArmSummary arm1 = summarize(SurfaceMotionArm::LidarVoxelVisibilityOnly);
    const ArmSummary arm2 = summarize(SurfaceMotionArm::LidarSubvoxelGeometryAndVisibility);
    const ArmSummary arm3 = summarize(SurfaceMotionArm::FullMultimodalSurfaceMotion);
    check(arm1.moving == 0, "Arm 1 仅体素可见性不应输出 MovingForeground");
    check(arm2.moving > 0 && arm3.moving > 0, "Arm 2/3 应检出运动前景");
    check(arm3.flow_reliable > 0, "Arm 3 应整合可靠视觉流证据");
    check(arm1.isolated == 0, "Arm 1 不做新现隔离");
    check(arm2.isolated > 0 && arm3.isolated > 0, "Arm 2/3 应隔离新现前景");
    check(arm3.visual_total > 0 && arm2.visual_total > 0, "留出视觉探针应被评估");
    check(arm3.lidar_total > 0, "留出激光探针应被评估");
    check(arm2.motion_score_max > 1.0, "Arm 2 亚体素平面速度应超过运动门限");

    // 通过评测二进制验证三臂四场景 JSON 序列化完整性（要求已构建 eval_multimodal_surface_motion）。
    const std::filesystem::path binary =
        std::filesystem::path(argv0).parent_path() / "eval_multimodal_surface_motion";
    if (!std::filesystem::exists(binary)) {
        check(false, "未找到 eval_multimodal_surface_motion 二进制: " + binary.string());
        return;
    }
    const std::filesystem::path output =
        std::filesystem::temp_directory_path() /
        ("umc_multimodal_motion_test_" + std::to_string(static_cast<long long>(::getpid())) + ".json");
    const std::string command = "\"" + binary.string() + "\" --scenes all --warmup 5 --out \"" +
                                output.string() + "\" > /dev/null 2>&1";
    const int status = std::system(command.c_str());
    check(status == 0, "评测二进制应成功运行受控四场景基准");
    const std::string payload = read_text(output);
    std::filesystem::remove(output);
    const std::vector<std::string> required = {
        "\"schema\":\"embodied_navigation.multimodal_surface_motion_core.v1\"",
        "\"controlled_benchmark\"", "\"dynamic01\":null", "\"dynamic03\":null",
        "\"lidar_voxel_visibility_only\"", "\"lidar_subvoxel_geometry_and_visibility\"",
        "\"full_multimodal_surface_motion\"", "\"slow_subvoxel_foreground\"",
        "\"temporary_occlusion\"", "\"disappeared_static_object\"",
        "\"relocated_stopped_object\"", "\"confusion_matrix\"",
        "\"macro_accuracy_pct\"", "\"overall_accuracy_pct\"",
        "\"residual_ghost_rate_pct\"", "\"pre_cross_detection_recall_pct\"",
        "\"temporary_occlusion_events\"", "\"relocation_latency_s\"",
        "\"state_names\"", "\"static_background\"", "\"relocated_stopped_object\""};
    for (const auto &token : required) {
        check(payload.find(token) != std::string::npos,
              "评测 JSON 缺少必要字段: " + token);
    }
    int braces = 0;
    int brackets = 0;
    bool in_string = false;
    bool escaped = false;
    for (char c : payload) {
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
        } else if (c == '{') {
            ++braces;
        } else if (c == '}') {
            --braces;
        } else if (c == '[') {
            ++brackets;
        } else if (c == ']') {
            --brackets;
        }
    }
    check(!in_string && braces == 0 && brackets == 0, "评测 JSON 括号应严格配平");
}

} // 命名空间

int main(int argc, char **argv) {
    const std::string argv0 = argc > 0 ? argv[0] : "test_multimodal_surface_motion";
    try {
        test_slow_motion_detection();
        test_temporary_occlusion_protection();
        test_independent_pass_disappearance();
        test_relocated_stopped_object();
        test_pure_rotation_no_false_motion();
        test_motion_visual_checks(check);
        test_motion_causal_checks(check);
        test_motion_visibility_checks(check);
        test_motion_settlement_checks(check);
        test_strict_causality_and_occlusion_freeze();
        test_arm_metrics_and_json_serialization(argv0);
    } catch (const std::exception &error) {
        std::cerr << "[FATAL] " << error.what() << "\n";
        return 2;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " checks failed\n";
        return 1;
    }
    std::cout << "multimodal_surface_motion: all checks passed\n";
    return 0;
}