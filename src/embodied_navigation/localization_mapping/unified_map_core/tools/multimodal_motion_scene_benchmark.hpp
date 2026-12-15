#pragma once

#include "embodied_navigation/unified_map_core/multimodal_surface_motion.hpp"
#include "multimodal_motion_data_io.hpp"
#include "multimodal_motion_scene_render.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace embodied_navigation::unified_map::motion_eval {

namespace {

constexpr size_t kStateCount = 6;
using Confusion = std::array<std::array<size_t, kStateCount>, kStateCount>;
using Decisions = std::unordered_map<uint64_t, SurfaceMotionDecision>;
using States = std::unordered_map<uint64_t, SurfaceMotionState>;

size_t state_index(SurfaceMotionState state) {
    return static_cast<size_t>(state);
}

// 真值只取渲染器提供的可见采样与物体事件，分母与跟踪器是否成功建档、何时确认无关。
struct SceneTruth {
    std::unordered_set<uint64_t> known_walls;
    std::unordered_set<uint64_t> observed_foreground;
    std::unordered_set<uint64_t> removed_object;

    States update(BenchScene scene, int frame, const BenchFrameGT &gt) {
        States states;
        for (const auto &[sid, object] : gt.voxel_object) {
            if (object == 0) {
                known_walls.insert(sid);
                states[sid] = SurfaceMotionState::StaticBackground;
            } else if (object == 3 || object == 4) {
                removed_object.insert(sid);
                states[sid] = SurfaceMotionState::StaticBackground;
            } else if (observed_foreground.insert(sid).second) {
                // 新位置仅首个可见帧记为新现，后续直接按物体运动真值计分，不豁免确认窗。
                states[sid] = SurfaceMotionState::NewlyAppearedForeground;
            } else {
                states[sid] = object == 5 ? SurfaceMotionState::RelocatedStoppedObject
                                          : SurfaceMotionState::MovingForeground;
            }
        }
        // 仅对曾可见且当前视场内采样点全部被前景挡住的墙面赋予遮挡真值。
        for (const auto &[sid, total] : gt.wall_voxel_total) {
            if (known_walls.count(sid) != 0 && gt.wall_voxel_visible.count(sid) == 0) {
                states[sid] = SurfaceMotionState::TemporaryOcclusion;
            }
        }
        if ((scene == BenchScene::DisappearedStaticObject ||
             scene == BenchScene::RelocatedStoppedObject) &&
            frame >= 15) {
            for (uint64_t sid : removed_object) {
                states[sid] = SurfaceMotionState::DisappearedStructure;
            }
        }
        return states;
    }
};

// 动态点的资格与被判运动分开计数。首次出现可获下帧候选资格，但无本帧先验可供匹配。
struct DynamicCounts {
    size_t total = 0;
    size_t admitted = 0;
    size_t matched = 0;
    size_t moving = 0;
    size_t with_prior = 0;
    size_t admitted_with_prior = 0;

    void add(const SurfaceMotionDecision &decision, bool has_prior) {
        ++total;
        admitted += decision.admit_for_matching;
        moving += decision.state == SurfaceMotionState::MovingForeground;
        if (has_prior) {
            ++with_prior;
            admitted_with_prior += decision.admit_for_matching;
        }
    }
};

struct SceneRunMetrics {
    int frames = 0;
    int moving_frame = -1;
    int first_cross_frame = -1;
    int full_exit_frame = -1;
    int disappearance_frame = -1;
    int relocation_frame = -1;
    DynamicCounts before_first_cross;
    DynamicCounts before_full_exit;
    DynamicCounts dynamic;
    size_t static_prior_total = 0;
    size_t static_prior_retained = 0;
    std::unordered_set<uint64_t> confirmed_walls;
    std::unordered_set<uint64_t> false_deleted_walls;
    std::unordered_set<uint64_t> occluded_walls;
    std::unordered_set<uint64_t> occluded_false_deleted;
    std::unordered_set<uint64_t> protected_walls;
    size_t temporary_occlusion_events = 0;
    double max_wall_q_drop = 0.0;
    double max_protected_wall_q_change = 0.0;
    size_t final_disappeared = 0;
    size_t final_relocated = 0;
    Confusion confusion{};
    size_t ghost_total = 0;
    size_t ghost_count = 0;
};

// 逐点统计使用本帧写图前产生的决策；不从处理完毕的几何地图反推是否准入。
void score_points(SceneRunMetrics &metrics, const ObservationFrameRecord &record,
                  const BenchFrameGT &gt, const Decisions &prior, const Decisions &current) {
    for (size_t index = 0; index < record.lidar_points.size(); ++index) {
        const uint64_t sid = record.lidar_points[index].surface_id;
        const auto &decision = current.at(sid);
        const auto previous = prior.find(sid);
        if (gt.point_dynamic[index] != 0) {
            const bool has_prior = previous != prior.end();
            metrics.dynamic.add(decision, has_prior);
            if (gt.point_object_ids[index] == 1) {
                if (metrics.first_cross_frame < 0) {
                    metrics.before_first_cross.add(decision, has_prior);
                }
                if (metrics.full_exit_frame < 0) {
                    metrics.before_full_exit.add(decision, has_prior);
                }
            }
        } else if (previous != prior.end() && previous->second.admit_for_matching) {
            ++metrics.static_prior_total;
            metrics.static_prior_retained += decision.admit_for_matching;
        }
    }
}

// 统计已确认墙面是否丢失匹配资格。遮挡保护仅在真值遮挡与算法保护同时成立时计入。
void score_walls(SceneRunMetrics &metrics, const SceneTruth &truth, const States &gt_states,
                 const Decisions &prior, const Decisions &current) {
    for (uint64_t sid : truth.known_walls) {
        const auto &decision = current.at(sid);
        if (decision.admit_for_matching) {
            metrics.confirmed_walls.insert(sid);
        } else if (metrics.confirmed_walls.count(sid) != 0) {
            metrics.false_deleted_walls.insert(sid);
        }
        const auto gt = gt_states.find(sid);
        if (gt == gt_states.end() || gt->second != SurfaceMotionState::TemporaryOcclusion ||
            metrics.confirmed_walls.count(sid) == 0) {
            continue;
        }
        metrics.occluded_walls.insert(sid);
        if (!decision.admit_for_matching) {
            metrics.occluded_false_deleted.insert(sid);
        }
        const double drop = prior.at(sid).static_probability - decision.static_probability;
        metrics.max_wall_q_drop = std::max(metrics.max_wall_q_drop, drop);
        if (decision.state == SurfaceMotionState::TemporaryOcclusion &&
            decision.occlusion_protected) {
            ++metrics.temporary_occlusion_events;
            metrics.protected_walls.insert(sid);
            metrics.max_protected_wall_q_change =
                std::max(metrics.max_protected_wall_q_change, std::abs(drop));
        }
    }
}

SceneRunMetrics run_scene_for_arm(SurfaceMotionArm arm, BenchScene scene, size_t warmup_frames,
                                  size_t visual_probe_cap, bool fixed_camera = false) {
    SceneRunMetrics metrics;
    metrics.frames = bench_scene_frame_count(scene);
    SurfaceMotionConfig config = make_surface_motion_config(arm);
    config.emit_decisions = true;
    config.evaluate_heldout = true;
    config.max_visual_probes_per_frame = visual_probe_cap;
    SurfaceMotionTracker tracker(config);
    const uint64_t initial =
        encode_surface_id_from_point(Eigen::Vector3d(0.25, 0.25, 2.25), config.voxel_size_m, 0);
    SceneTruth truth;
    Decisions prior;
    for (int frame = 0; frame < metrics.frames; ++frame) {
        BenchFrameGT gt;
        const auto record = make_benchmark_frame(scene, frame, gt, fixed_camera);
        const States gt_states = truth.update(scene, frame, gt);
        const auto frame_result = tracker.process_frame(record);
        Decisions current;
        for (const auto &decision : frame_result.decisions) {
            current.emplace(decision.surface_id, decision);
        }
        // 首点跨界与原体素完全腾空是两个事件；两者均相对板首次出现计时。
        if (scene == BenchScene::SlowSubvoxelForeground && frame >= 10) {
            bool panel_visible = false;
            for (const auto &[sid, object] : gt.voxel_object) {
                if (object == 1) {
                    panel_visible = true;
                    if (sid != initial && metrics.first_cross_frame < 0) {
                        metrics.first_cross_frame = frame;
                    }
                }
            }
            if (panel_visible && gt.voxel_object.count(initial) == 0 && metrics.full_exit_frame < 0) {
                metrics.full_exit_frame = frame;
            }
            if (current.at(initial).state == SurfaceMotionState::DisappearedStructure &&
                metrics.disappearance_frame < 0) {
                metrics.disappearance_frame = frame;
            }
        }
        for (const auto &[sid, object] : gt.voxel_object) {
            const auto state = current.at(sid).state;
            if ((object == 1 || object == 2) && state == SurfaceMotionState::MovingForeground &&
                metrics.moving_frame < 0) {
                metrics.moving_frame = frame;
            }
            if (object == 5 && state == SurfaceMotionState::RelocatedStoppedObject &&
                metrics.relocation_frame < 0) {
                metrics.relocation_frame = frame;
            }
        }

        const bool evaluated = static_cast<size_t>(frame) >= warmup_frames;
        if (evaluated) {
            score_points(metrics, record, gt, prior, current);
            const size_t matched = frame_result.matched_dynamic_flagged_points;
            metrics.dynamic.matched += matched;
            if (scene == BenchScene::SlowSubvoxelForeground) {
                if (metrics.first_cross_frame < 0) metrics.before_first_cross.matched += matched;
                if (metrics.full_exit_frame < 0) metrics.before_full_exit.matched += matched;
            }
        }
        // 墙面历史从建图开始累计，包括预热期已确认的墙面。
        score_walls(metrics, truth, gt_states, prior, current);
        for (const auto &[sid, actual] : gt_states) {
            const auto &prediction = current.at(sid);
            if (evaluated) {
                ++metrics.confusion[state_index(actual)][state_index(prediction.state)];
            }
            if (actual == SurfaceMotionState::DisappearedStructure) {
                if (prediction.state == SurfaceMotionState::DisappearedStructure &&
                    metrics.disappearance_frame < 0) {
                    metrics.disappearance_frame = frame;
                }
                // 混淆矩阵从移除当帧计分，残留鬼影率另按第 21 帧起的稳定窗口统计。
                if (evaluated && frame >= 21) {
                    ++metrics.ghost_total;
                    metrics.ghost_count += prediction.admit_for_matching;
                }
            }
        }
        prior = std::move(current);
    }
    for (const auto &[sid, decision] : prior) {
        metrics.final_disappeared += decision.state == SurfaceMotionState::DisappearedStructure;
        metrics.final_relocated += decision.state == SurfaceMotionState::RelocatedStoppedObject;
    }
    return metrics;
}

std::string latency_json(int event_frame, int start_frame) {
    if (event_frame < 0) {
        return "null";
    }
    return json_number(static_cast<double>((event_frame - start_frame) * kBenchFrameDtNs) * 1e-9);
}

// 各场景与整臂共用同一混淆矩阵计算，宏平均只覆盖场景中出现过的真值类别。
void write_confusion(std::ostringstream &out, const Confusion &confusion) {
    double recall_sum = 0.0;
    size_t classes = 0;
    size_t diagonal = 0;
    size_t total = 0;
    out << ",\"confusion_matrix\":[";
    for (size_t gt = 0; gt < kStateCount; ++gt) {
        size_t row = 0;
        out << (gt == 0 ? "[" : ",[");
        for (size_t pred = 0; pred < kStateCount; ++pred) {
            out << (pred == 0 ? "" : ",") << confusion[gt][pred];
            row += confusion[gt][pred];
        }
        out << "]";
        if (row > 0) {
            recall_sum += static_cast<double>(confusion[gt][gt]) / static_cast<double>(row);
            ++classes;
        }
        total += row;
        diagonal += confusion[gt][gt];
    }
    out << "]";
    out << ",\"confusion_total\":" << total;
    out << ",\"macro_accuracy_pct\":" << json_percent(recall_sum, classes);
    out << ",\"overall_accuracy_pct\":" << json_percent(diagonal, total);
}

void write_dynamic_counts(std::ostringstream &out, const DynamicCounts &counts) {
    out << ",\"dynamic_points\":" << counts.total;
    out << ",\"dynamic_points_admitted\":" << counts.admitted;
    out << ",\"dynamic_points_leaked\":" << counts.matched;
    out << ",\"dynamic_point_rejection_recall_pct\":"
        << json_percent(counts.total - counts.admitted, counts.total);
    out << ",\"dynamic_point_leakage_pct\":" << json_percent(counts.matched, counts.total);
    out << ",\"moving_points_detected\":" << counts.moving;
    out << ",\"moving_point_recall_pct\":" << json_percent(counts.moving, counts.total);
    out << ",\"dynamic_points_with_prior\":" << counts.with_prior;
    out << ",\"dynamic_points_admitted_with_prior\":" << counts.admitted_with_prior;
    out << ",\"dynamic_point_admission_with_prior_pct\":"
        << json_percent(counts.admitted_with_prior, counts.with_prior);
}

// 原体素消失属于可见性变化证据，单独列出，避免把它等同于对在场物体的运动分类。
void write_detection(std::ostringstream &out, const SceneRunMetrics &slow) {
    const int moving = slow.moving_frame;
    const int gone = slow.disappearance_frame;
    const int change = moving < 0 ? gone : (gone < 0 ? moving : std::min(moving, gone));
    out << ",\"first_change_latency_s\":" << latency_json(change, 10);
    out << ",\"dynamic_detection_latency_s\":" << latency_json(moving, 10);
    out << ",\"dynamic_detection_distance_m\":"
        << (moving < 0 ? "null" : json_number(0.1 * (moving - 10) * kBenchFrameDtNs * 1e-9));
    out << ",\"moving_foreground_latency_s\":" << latency_json(moving, 10);
    out << ",\"initial_voxel_disappearance_latency_s\":" << latency_json(gone, 10);
}

void write_scene(std::ostringstream &out, BenchScene scene, const SceneRunMetrics &metrics,
                 const SceneRunMetrics &fixed) {
    out << "\"" << bench_scene_name(scene) << "\":{\"frames\":" << metrics.frames;
    if (scene == BenchScene::SlowSubvoxelForeground || scene == BenchScene::TemporaryOcclusion) {
        write_dynamic_counts(out, metrics.dynamic);
        out << ",\"static_point_retention_pct\":"
            << json_percent(metrics.static_prior_retained, metrics.static_prior_total);
        out << ",\"static_wall_false_deletion_pct\":"
            << json_percent(metrics.false_deleted_walls.size(), metrics.confirmed_walls.size());
    }
    switch (scene) {
    case BenchScene::SlowSubvoxelForeground:
        write_detection(out, metrics);
        out << ",\"fixed_camera_control\":{\"frames\":" << fixed.frames;
        write_detection(out, fixed);
        out << "}";
        out << ",\"first_point_cross_latency_s\":" << latency_json(metrics.first_cross_frame, 10);
        out << ",\"voxel_cross_latency_s\":" << latency_json(metrics.full_exit_frame, 10);
        out << ",\"pre_cross_detection_recall_pct\":"
            << json_percent(metrics.before_first_cross.moving, metrics.before_first_cross.total);
        out << ",\"before_first_cross\":{\"frames\":" << metrics.first_cross_frame - 10;
        write_dynamic_counts(out, metrics.before_first_cross);
        out << "},\"before_full_exit\":{\"frames\":" << metrics.full_exit_frame - 10;
        write_dynamic_counts(out, metrics.before_full_exit);
        out << "}";
        break;
    case BenchScene::TemporaryOcclusion:
        out << ",\"pedestrian_detection_latency_s\":" << latency_json(metrics.moving_frame, 10);
        out << ",\"occluded_static_wall_false_deletion_pct\":"
            << json_percent(metrics.occluded_false_deleted.size(), metrics.occluded_walls.size());
        out << ",\"occluded_wall_surfaces\":" << metrics.occluded_walls.size();
        out << ",\"temporary_occlusion_events\":" << metrics.temporary_occlusion_events;
        out << ",\"protected_static_surfaces\":" << metrics.protected_walls.size();
        out << ",\"max_wall_q_drop\":" << json_number(metrics.max_wall_q_drop);
        out << ",\"max_protected_wall_q_change\":"
            << json_number(metrics.max_protected_wall_q_change);
        out << ",\"wall_q_during_occlusion_preserved\":"
            << (metrics.max_wall_q_drop <= 1e-6 && metrics.max_protected_wall_q_change <= 1e-6 &&
                        metrics.occluded_false_deleted.empty()
                    ? "true"
                    : "false");
        break;
    case BenchScene::DisappearedStaticObject:
    case BenchScene::RelocatedStoppedObject:
        out << ",\"disappearance_latency_s\":" << latency_json(metrics.disappearance_frame, 15);
        out << ",\"final_disappeared_surfaces\":" << metrics.final_disappeared;
        if (scene == BenchScene::RelocatedStoppedObject) {
            out << ",\"relocation_latency_s\":" << latency_json(metrics.relocation_frame, 15);
            out << ",\"final_relocated_surfaces\":" << metrics.final_relocated;
        }
        out << ",\"ghost_surface_frames\":" << metrics.ghost_count;
        out << ",\"ghost_window_surface_frames\":" << metrics.ghost_total;
        out << ",\"residual_ghost_rate_pct\":"
            << json_percent(metrics.ghost_count, metrics.ghost_total);
        break;
    }
    write_confusion(out, metrics.confusion);
    out << "}";
}

void write_state_names(std::ostringstream &out) {
    out << ",\"state_names\":[";
    for (size_t cls = 0; cls < kStateCount; ++cls) {
        out << (cls == 0 ? "\"" : ",\"")
            << surface_motion_state_name(static_cast<SurfaceMotionState>(cls)) << "\"";
    }
    out << "]";
}

} // 命名空间

// 运行受控四场景三臂基准并返回 JSON 对象字符串（不含外层键名）。
inline std::string run_controlled_benchmark(size_t warmup_frames, size_t visual_probe_cap) {
    const SurfaceMotionArm arms[3] = {
        SurfaceMotionArm::LidarVoxelVisibilityOnly,
        SurfaceMotionArm::LidarSubvoxelGeometryAndVisibility,
        SurfaceMotionArm::FullMultimodalSurfaceMotion,
    };
    const BenchScene scenes[4] = {
        BenchScene::SlowSubvoxelForeground,
        BenchScene::TemporaryOcclusion,
        BenchScene::DisappearedStaticObject,
        BenchScene::RelocatedStoppedObject,
    };
    std::ostringstream out;
    out << "{\"arms\":{";
    for (size_t arm_index = 0; arm_index < 3; ++arm_index) {
        const auto arm = arms[arm_index];
        if (arm_index > 0) {
            out << ",";
        }
        out << "\"" << surface_motion_arm_name(arm) << "\":{\"scenes\":{";
        Confusion combined{};
        size_t ghost_count = 0;
        size_t ghost_total = 0;
        // 固定相机是场景 A 的消融对照，不重复计入整臂混淆矩阵。
        const auto fixed = run_scene_for_arm(arm, BenchScene::SlowSubvoxelForeground,
                                             warmup_frames, visual_probe_cap, true);
        for (size_t index = 0; index < 4; ++index) {
            const auto scene = scenes[index];
            const auto metrics = run_scene_for_arm(arm, scene, warmup_frames, visual_probe_cap);
            if (index > 0) {
                out << ",";
            }
            write_scene(out, scene, metrics, fixed);
            ghost_count += metrics.ghost_count;
            ghost_total += metrics.ghost_total;
            for (size_t gt = 0; gt < kStateCount; ++gt) {
                for (size_t pred = 0; pred < kStateCount; ++pred) {
                    combined[gt][pred] += metrics.confusion[gt][pred];
                }
            }
        }
        out << "}";
        write_confusion(out, combined);
        write_state_names(out);
        out << ",\"residual_ghost_rate_pct\":" << json_percent(ghost_count, ghost_total);
        out << "}";
    }
    out << "}";
    write_state_names(out);
    out << ",\"scene_names\":[";
    for (size_t index = 0; index < 4; ++index) {
        out << (index == 0 ? "\"" : ",\"") << bench_scene_name(scenes[index]) << "\"";
    }
    out << "]";
    out << ",\"warmup_frames\":" << warmup_frames;
    out << "}";
    return out.str();
}

} // 命名空间 embodied_navigation::unified_map::motion_eval
