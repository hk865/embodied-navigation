"""导航、基元微调机动、楼梯通行与像素目标（PixelGoal）工具处理函数。"""

from __future__ import annotations

import math
from typing import Any, Sequence
from unittest.mock import NonCallableMock

import numpy as np

from embodied_navigation.agent.runtime import ToolCall, ToolResult
from embodied_navigation.agent.tools.embodied_tools.advisories import build_reminders
from embodied_navigation.agent.tools.embodied_tools.layout import navigate_layout, selector_error
from embodied_navigation.agent.tools.embodied_tools.context import ToolContext
from embodied_navigation.agent.tools.observation_views import (
    VIEW_BY_NAME,
    backproject_pixel_3d,
    build_compact_map_digest,
    capture_map_observation,
    resolve_pixel_in_view,
)
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
    is_frame_label_consistent_with_target,
    project_object_xy,
    viewpoint_standoff_m,
)

# 记忆对象引用、观测来源及导航几何的阈值。
ID_CONTRACT_NOTE = (
    "Prefer persistent object_id (stable primary key) over volatile candidate_rank "
    "M1/M2/M3 which re-sorts every turn."
)
_STRICT_SENSOR_PRODUCERS = frozenset(
    {
        "sam3",
        "sam3_depth_grounded",
        "sam3_deferred_depth_grounded",
        "gdino",
        "gdino_depth_grounded",
        "gdino_deferred_depth_grounded",
        "owlvit",
        "owlvit_depth_grounded",
        "yolo",
        "yolo_depth_grounded",
        "offline_room_sensor",
        "depth_sensor",
        "lidar",
        "rgbd",
        "semantic_sensor",
    }
)
_COORDINATE_DRIFT_WARN_M = 1.0
_FLOOR_HIT_HEIGHT_M = 0.08
_CEILING_HIT_HEIGHT_M = 2.20
_NEAR_WALL_HORIZ_DIST_M = 1.00
_FAR_WALL_HORIZ_DIST_M = 4.50
_MAX_MANEUVER_STEPS = 16


def _is_mock_obj(obj: Any) -> bool:
    """判断对象是否为单测替身 Mock，避免对其动态属性做误写或误判。"""
    return isinstance(obj, NonCallableMock)


def _is_sensor_producer(producer: Any, *, daemon: Any = None) -> bool:
    """按已知传感器名单判断单帧观测来源。"""
    if not isinstance(producer, str):
        return False
    norm = producer.strip().lower()
    if not norm:
        return False
    if norm in _STRICT_SENSOR_PRODUCERS:
        return True
    if norm == "vlm_depth_grounded":
        # 启用分割后端时，视觉语言模型的定位只计入猜测。
        if daemon is None or _is_mock_obj(daemon):
            return False
        is_sam3 = bool(
            getattr(daemon, "vision_has_seg", False)
            and str(getattr(daemon, "vision_backend", "")).strip().lower() == "sam3"
        )
        return not is_sam3
    return False


def _safe_xyz_list(raw: Any) -> list[float] | None:
    """尝试将三维坐标规整为保留三位小数的有限浮点列表。"""
    if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) < 3:
        return None
    try:
        vals = [float(raw[0]), float(raw[1]), float(raw[2])]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in vals):
        return None
    return [round(v, 3) for v in vals]


def _safe_agent_pose(daemon: Any) -> tuple[list[float] | None, float | None]:
    """安全读取机器人当前记忆坐标与偏航角，兼容轻量桩或 Mock 替身。"""
    if _is_mock_obj(daemon) or not hasattr(daemon, "agent_pose"):
        return None, None
    try:
        pose_res = daemon.agent_pose()
    except Exception:
        return None, None
    if not isinstance(pose_res, (list, tuple)) or len(pose_res) < 2:
        return None, None
    xyz = _safe_xyz_list(pose_res[0])
    try:
        yaw = float(pose_res[1])
        if not math.isfinite(yaw):
            yaw = None
    except (TypeError, ValueError):
        yaw = None
    return xyz, yaw


def get_object_verification_state(daemon: Any, object_id: str) -> str:
    """查询记忆对象当前的传感器与认知验证状态，区分当前帧实测、历史观测与未验证候选。"""
    oid = str(object_id or "").strip()
    if not oid or oid.startswith("kf:") or _is_mock_obj(daemon):
        return "unverified"
    memory = getattr(daemon, "memory", None)
    if memory is None or _is_mock_obj(memory):
        return "unverified"
    graph = getattr(memory, "graph", None)
    objects = getattr(graph, "objects", None)
    read_meta = getattr(memory, "object_metadata", None)
    if not isinstance(objects, dict) or oid not in objects:
        return "unverified"
    node = objects[oid]
    node_label = str(getattr(node, "label", "") or "").strip()
    meta = read_meta(oid) if callable(read_meta) else None
    if meta is None:
        return "sensor_verified" if _is_sensor_producer(getattr(node, "producer", ""), daemon=daemon) else "unverified"
    if str(getattr(meta, "epistemic_status", "")).strip().lower() == "refuted":
        return "refuted"
    range_source = str(getattr(meta, "range_source", "")).strip().lower()
    if range_source == "vlm_unverified_guess":
        return "unverified"
    kf_obs = getattr(meta, "keyframe_verified_obs", None)
    has_any_sensor_obs = False
    has_label_matched_sensor_obs = False
    if isinstance(kf_obs, dict) and kf_obs:
        for item in kf_obs.values():
            # 逐帧观测缺失来源字段时按未知处理，绝不回退对象级 producer
            prod = item[2] if isinstance(item, (list, tuple)) and len(item) >= 3 else ""
            lbl = str(item[0]).strip() if isinstance(item, (list, tuple)) and len(item) >= 1 else ""
            if _is_sensor_producer(prod, daemon=daemon):
                has_any_sensor_obs = True
                if not node_label or is_frame_label_consistent_with_target(node_label, lbl):
                    has_label_matched_sensor_obs = True
    else:
        obs_cnt = int(getattr(meta, "observation_count", 0) or 0)
        if _is_sensor_producer(getattr(meta, "producer", ""), daemon=daemon) and obs_cnt > 0:
            has_any_sensor_obs = True
            has_label_matched_sensor_obs = True
    if not has_any_sensor_obs:
        return "unverified"
    cur_kf = getattr(daemon, "current_kf_id", None)
    if isinstance(cur_kf, str) and cur_kf and isinstance(kf_obs, dict) and cur_kf in kf_obs:
        entry = kf_obs[cur_kf]
        prod = entry[2] if isinstance(entry, (list, tuple)) and len(entry) >= 3 else ""
        lbl = str(entry[0]).strip() if isinstance(entry, (list, tuple)) and len(entry) >= 1 else ""
        # 与 retrieval.py / verifiers.py 共用统一帧内标签与混淆反证判据，杜绝 bedside table 等混淆标签误报 current_frame_verified
        if _is_sensor_producer(prod, daemon=daemon) and (
            not node_label or is_frame_label_consistent_with_target(node_label, lbl)
        ):
            return "current_frame_verified"
    if not has_label_matched_sensor_obs:
        return "agent_relabeled_unverified"
    if str(getattr(meta, "epistemic_status", "")).strip().lower() == "confirmed":
        return "sensor_observed_agent_confirmed"
    return "sensor_verified"


def compute_object_distances(
    daemon: Any,
    object_id: str,
    robot_xyz: Sequence[float] | None,
    *,
    fallback_dist_m: float | None = None,
    waypoint_xy: Sequence[float] | None = None,
) -> dict[str, float | None]:
    """拆分并计算对象锚点距离、候选近表面距离与航点水平残差距离。"""
    anchor_dist: float | None = None
    surface_dist: float | None = None
    waypoint_dist: float | None = None

    r_xyz = _safe_xyz_list(robot_xyz)
    if r_xyz is not None and isinstance(waypoint_xy, (list, tuple)) and len(waypoint_xy) >= 2:
        try:
            wx, wy = float(waypoint_xy[0]), float(waypoint_xy[1])
            if math.isfinite(wx) and math.isfinite(wy):
                waypoint_dist = round(math.hypot(wx - r_xyz[0], wy - r_xyz[1]), 2)
        except (TypeError, ValueError):
            waypoint_dist = None

    oid = str(object_id or "").strip()
    node = None
    if oid and not _is_mock_obj(daemon):
        memory = getattr(daemon, "memory", None)
        graph = getattr(memory, "graph", None) if memory is not None else None
        objects = getattr(graph, "objects", None) if graph is not None else None
        if isinstance(objects, dict):
            node = objects.get(oid)

    if node is not None and r_xyz is not None:
        obj_xyz = _safe_xyz_list(getattr(node, "world_center_xyz", None))
        if obj_xyz is not None:
            dx = obj_xyz[0] - r_xyz[0]
            dy = obj_xyz[1] - r_xyz[1]
            dz = obj_xyz[2] - r_xyz[2]
            anchor_dist = round(math.sqrt(dx * dx + dy * dy + dz * dz), 2)
            ext = getattr(node, "local_extent_xyz", None)
            ex, ey = 0.0, 0.0
            if isinstance(ext, (list, tuple, np.ndarray)) and len(ext) >= 2:
                try:
                    cand_ex, cand_ey = abs(float(ext[0])), abs(float(ext[1]))
                    if math.isfinite(cand_ex) and math.isfinite(cand_ey):
                        ex, ey = cand_ex, cand_ey
                except (TypeError, ValueError):
                    ex, ey = 0.0, 0.0
            if max(ex, ey) > 0.0:
                # 复用带锚点关键帧朝向的有向二维包围盒距离，避免狭长物体短轴外误报 0m
                rx_rel = r_xyz[0] - obj_xyz[0]
                ry_rel = r_xyz[1] - obj_xyz[1]
                ux, uy = 1.0, 0.0
                anchor_kf = getattr(node, "anchor_keyframe_id", None)
                memory = getattr(daemon, "memory", None)
                kf_poses = getattr(getattr(memory, "graph", None), "keyframe_poses", None)
                if isinstance(kf_poses, dict) and anchor_kf in kf_poses:
                    pose_mat = kf_poses[anchor_kf]
                    try:
                        hx_ax, hy_ax = float(pose_mat[0, 0]), float(pose_mat[1, 0])
                        ax_norm = math.hypot(hx_ax, hy_ax)
                        if math.isfinite(ax_norm) and ax_norm > 1e-6:
                            ux, uy = hx_ax / ax_norm, hy_ax / ax_norm
                    except (TypeError, ValueError, IndexError):
                        ux, uy = 1.0, 0.0
                vx, vy = -uy, ux
                local_u = rx_rel * ux + ry_rel * uy
                local_v = rx_rel * vx + ry_rel * vy
                du = max(0.0, abs(local_u) - 0.5 * ex)
                dv = max(0.0, abs(local_v) - 0.5 * ey)
                surface_dist = round(math.hypot(du, dv), 2)

    if anchor_dist is None and isinstance(fallback_dist_m, (int, float)) and math.isfinite(float(fallback_dist_m)):
        anchor_dist = round(float(fallback_dist_m), 2)
    # 缺失近表面实测/足印尺寸时保持 candidate_surface_distance_m=None，绝不拿锚点距或他物检测距顶替
    return {
        "anchor_distance_m": anchor_dist,
        "candidate_surface_distance_m": surface_dist,
        "waypoint_residual_m": waypoint_dist,
    }


def enrich_detections_for_tool(detections: Any, *, max_items: int = 8) -> list[dict[str, Any]]:
    """为工具回执中的检测列表补充拆分的近表面距离与锚点三维距离字段。"""
    if not isinstance(detections, (list, tuple)):
        return []
    out: list[dict[str, Any]] = []
    for det in list(detections)[: max(1, int(max_items))]:
        if not hasattr(det, "to_prompt_dict"):
            continue
        row = dict(det.to_prompt_dict())
        surf = row.get("surface_dist_m")
        if isinstance(surf, (int, float)) and math.isfinite(float(surf)):
            row["candidate_surface_distance_m"] = round(float(surf), 2)
        local_xyz = _safe_xyz_list(getattr(det, "local_xyz", None))
        if local_xyz is not None:
            row["anchor_distance_m"] = round(
                math.sqrt(local_xyz[0] ** 2 + local_xyz[1] ** 2 + local_xyz[2] ** 2),
                2,
            )
        out.append(row)
    return out


def _ensure_binding_stores(daemon: Any) -> tuple[dict[str, dict[str, Any]] | None, dict[str, list[float]] | None]:
    """读取或懒初始化 daemon 上的实时已发布动态槽位绑定与对象坐标快照字典。"""
    if _is_mock_obj(daemon):
        return None, None
    rank_bindings = getattr(daemon, "_emitted_rank_bindings", None)
    obj_coords = getattr(daemon, "_emitted_object_coords", None)
    if not isinstance(rank_bindings, dict):
        try:
            rank_bindings = {}
            setattr(daemon, "_emitted_rank_bindings", rank_bindings)
        except Exception:
            rank_bindings = None
    if not isinstance(obj_coords, dict):
        try:
            obj_coords = {}
            setattr(daemon, "_emitted_object_coords", obj_coords)
        except Exception:
            obj_coords = None
    return rank_bindings, obj_coords


def extract_visible_rank_bindings_from_tool_result(result: Any) -> list[dict[str, Any]]:
    """从通用 after_tool_hook 裁剪后的最终可见工具回执中提取 candidates、available_candidates 与 objects_summary 绑定。"""
    payload = result.payload if hasattr(result, "payload") else result
    if not isinstance(payload, dict):
        return []
    # 若已被 default_after_tool_hook 替换为 raw preview 文本，则模型未见到结构化候选，绝不提取覆盖旧绑定
    if (
        payload.get("truncated") is True
        and "preview" in payload
        and "candidates" not in payload
        and "available_candidates" not in payload
        and "objects_summary" not in payload
    ):
        return []
    visible: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for field_name in ("candidates", "available_candidates", "objects_summary"):
        rows = payload.get(field_name)
        if not isinstance(rows, (list, tuple)):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            oid = str(row.get("object_id") or "").strip()
            if not oid:
                continue
            rank_id = str(row.get("candidate_rank") or row.get("id") or "").strip()
            dedup_key = (rank_id, oid)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            visible.append(dict(row))
    return visible


def freeze_candidate_rank_snapshot(daemon: Any) -> None:
    """冻结当前模型回复批次开始时可见的展示槽位快照，防同批前序调用覆盖后续调用绑定。"""
    rank_bindings, obj_coords = _ensure_binding_stores(daemon)
    if rank_bindings is None or obj_coords is None:
        return
    try:
        setattr(daemon, "_frozen_rank_bindings", {k: dict(v) for k, v in rank_bindings.items()})
        setattr(daemon, "_frozen_object_coords", {k: list(v) for k, v in obj_coords.items()})
        setattr(daemon, "_pending_rank_bindings", None)
        setattr(daemon, "_pending_object_coords", None)
    except Exception:
        return


def abort_candidate_rank_snapshot(daemon: Any) -> None:
    """批次在写入模型上下文前异常中止时释放冻结态并丢弃待提交缓存，绝不污染旧绑定。"""
    if _is_mock_obj(daemon):
        return
    try:
        setattr(daemon, "_frozen_rank_bindings", None)
        setattr(daemon, "_frozen_object_coords", None)
        setattr(daemon, "_pending_rank_bindings", None)
        setattr(daemon, "_pending_object_coords", None)
    except Exception:
        return


def commit_candidate_rank_snapshot(
    daemon: Any,
    *,
    delivered_results: Sequence[Any] | None = None,
) -> None:
    """在工具批次经通用 after_tool_hook 裁剪并写入模型上下文后提交最终可见展示槽位绑定。"""
    rank_bindings, obj_coords = _ensure_binding_stores(daemon)
    if rank_bindings is None or obj_coords is None:
        return
    try:
        if delivered_results is not None:
            # 交付边界模式：丢弃裁剪前暂存区，严格只从最终写入模型上下文的可见回执提取并提交绑定
            setattr(daemon, "_frozen_rank_bindings", None)
            setattr(daemon, "_frozen_object_coords", None)
            setattr(daemon, "_pending_rank_bindings", None)
            setattr(daemon, "_pending_object_coords", None)
            delivered_rows: list[dict[str, Any]] = []
            for res in delivered_results:
                delivered_rows.extend(extract_visible_rank_bindings_from_tool_result(res))
            if delivered_rows:
                record_emitted_rank_bindings(daemon, delivered_rows)
            return
        pending_ranks = getattr(daemon, "_pending_rank_bindings", None)
        pending_coords = getattr(daemon, "_pending_object_coords", None)
        if isinstance(pending_ranks, dict):
            rank_bindings.update(pending_ranks)
        if isinstance(pending_coords, dict):
            obj_coords.update(pending_coords)
    finally:
        try:
            setattr(daemon, "_frozen_rank_bindings", None)
            setattr(daemon, "_frozen_object_coords", None)
            setattr(daemon, "_pending_rank_bindings", None)
            setattr(daemon, "_pending_object_coords", None)
        except Exception:
            pass


def record_emitted_rank_bindings(daemon: Any, candidates: Sequence[dict[str, Any]]) -> None:
    """记录最终交付给模型的动态槽位 M* 到持久 object_id 与坐标映射；若处于批级冻结期则先暂存至待提交缓冲区。"""
    rank_bindings, obj_coords = _ensure_binding_stores(daemon)
    if rank_bindings is None or obj_coords is None:
        return
    is_frozen = isinstance(getattr(daemon, "_frozen_rank_bindings", None), dict)
    if is_frozen:
        target_ranks = getattr(daemon, "_pending_rank_bindings", None)
        target_coords = getattr(daemon, "_pending_object_coords", None)
        if not isinstance(target_ranks, dict):
            target_ranks = {}
            setattr(daemon, "_pending_rank_bindings", target_ranks)
        if not isinstance(target_coords, dict):
            target_coords = {}
            setattr(daemon, "_pending_object_coords", target_coords)
    else:
        target_ranks = rank_bindings
        target_coords = obj_coords

    memory = getattr(daemon, "memory", None)
    map_rev = int(getattr(memory, "map_revision", 0) or 0) if memory is not None and not _is_mock_obj(memory) else 0
    graph = getattr(memory, "graph", None) if memory is not None else None
    objects = getattr(graph, "objects", None) if graph is not None else None

    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        rank_id = str(cand.get("candidate_rank") or cand.get("id") or "").strip()
        oid = str(cand.get("object_id") or "").strip()
        if not oid:
            continue
        xy = cand.get("xy")
        goal_xyz = (
            [round(float(xy[0]), 3), round(float(xy[1]), 3), round(float(cand.get("z", 0.0)), 3)]
            if isinstance(xy, (list, tuple)) and len(xy) >= 2
            else None
        )
        world_xyz = None
        if isinstance(objects, dict) and oid in objects:
            world_xyz = _safe_xyz_list(getattr(objects[oid], "world_center_xyz", None))
        if world_xyz is None:
            world_xyz = goal_xyz
        if rank_id.startswith("M"):
            target_ranks[rank_id] = {
                "object_id": oid,
                "world_xyz": world_xyz,
                "goal_xyz": goal_xyz,
                "label": str(cand.get("label") or ""),
                "map_revision": map_rev,
            }
        if world_xyz is not None:
            target_coords[oid] = list(world_xyz)


def enrich_candidates_for_tool(
    daemon: Any,
    candidates: Any,
    *,
    robot_xyz: Sequence[float] | None = None,
    record_bindings: bool = True,
) -> Any:
    """为工具载荷中的候选列表补充持久 object_id 语义、展示槽位 candidate_rank 与拆分距离字段。"""
    if not isinstance(candidates, (list, tuple)):
        return candidates
    eff_robot_xyz = _safe_xyz_list(robot_xyz)
    if eff_robot_xyz is None:
        eff_robot_xyz, _ = _safe_agent_pose(daemon)

    enriched: list[dict[str, Any]] = []
    for raw_c in candidates:
        if not isinstance(raw_c, dict):
            continue
        row = dict(raw_c)
        rank_id = str(row.get("id") or "").strip()
        row["candidate_rank"] = rank_id
        row["rank_is_volatile"] = True
        oid = str(row.get("object_id") or "").strip()
        if oid:
            row["primary_id"] = oid
            row["id_stability"] = "persistent_object_id"
            row["verification_state"] = get_object_verification_state(daemon, oid)
            dists = compute_object_distances(
                daemon,
                oid,
                eff_robot_xyz,
                fallback_dist_m=row.get("dist_m"),
                waypoint_xy=row.get("xy"),
            )
            row["anchor_distance_m"] = dists["anchor_distance_m"]
            row["candidate_surface_distance_m"] = dists["candidate_surface_distance_m"]
            row["waypoint_residual_m"] = (
                dists["waypoint_residual_m"]
                if dists["waypoint_residual_m"] is not None
                else row.get("dist_m")
            )
        else:
            row["waypoint_residual_m"] = row.get("dist_m")
        enriched.append(row)

    if record_bindings:
        record_emitted_rank_bindings(daemon, enriched)
    return enriched


def _goal_for_memory_object(
    daemon: Any,
    *,
    object_id: str,
    candidate: dict[str, Any] | None,
    robot_mem: Sequence[float],
    target_label: str,
    approach_norm: str,
) -> list[float] | None:
    """为持久 object_id 或 M* 候选计算兼容精停/标准模式的站位三维坐标。"""
    goal_mem: list[float] | None = None
    if candidate is not None:
        xy = candidate.get("xy")
        if isinstance(xy, (list, tuple)) and len(xy) >= 2:
            goal_mem = [float(xy[0]), float(xy[1]), float(candidate.get("z", robot_mem[2]))]

    memory = getattr(daemon, "memory", None)
    graph = getattr(memory, "graph", None) if memory is not None and not _is_mock_obj(memory) else None
    objects = getattr(graph, "objects", None) if graph is not None else None
    node = objects.get(object_id) if isinstance(objects, dict) and object_id else None

    if (
        approach_norm in ("strict_viewpoint", "stretch_viewpoint")
        and memory is not None
        and not _is_mock_obj(memory)
        and hasattr(memory, "memory_goal_candidates")
    ):
        raw_obj_dist = candidate.get("dist_m") if candidate is not None else None
        if isinstance(raw_obj_dist, (int, float)) and math.isfinite(float(raw_obj_dist)):
            dist_to_obj = float(raw_obj_dist)
        elif node is not None:
            dist_to_obj = math.hypot(
                float(node.world_center_xyz[0]) - float(robot_mem[0]),
                float(node.world_center_xyz[1]) - float(robot_mem[1]),
            )
        elif goal_mem is not None:
            dist_to_obj = math.hypot(goal_mem[0] - float(robot_mem[0]), goal_mem[1] - float(robot_mem[1]))
        else:
            dist_to_obj = 1.0
        cand_standoff = viewpoint_standoff_m(approach_norm, dist_to_obj)
        tight_approach_fn = getattr(daemon, "_precise_approach_xy", None)
        tight_approach = tight_approach_fn() if callable(tight_approach_fn) else None
        if candidate is not None:
            tight_cands = memory.memory_goal_candidates(
                robot_mem,
                target_label=target_label,
                standoff_m=cand_standoff,
                approach_xy=tight_approach,
            )
            tid_s = str(candidate.get("id") or "")
            matched_tight = False
            for tc in tight_cands:
                # 已有持久 object_id 时严格仅按 object_id 匹配，杜绝精停重排后槽号撞上另一实例
                if object_id:
                    if tc.get("object_id") != object_id:
                        continue
                elif not tid_s or tc.get("id") != tid_s:
                    continue
                txy = tc.get("xy")
                if isinstance(txy, (list, tuple)) and len(txy) >= 2:
                    goal_mem = [
                        float(txy[0]),
                        float(txy[1]),
                        float(tc.get("z", goal_mem[2] if goal_mem is not None else robot_mem[2])),
                    ]
                    matched_tight = True
                break
            if not matched_tight and node is not None:
                eff_standoff = (
                    float(cand_standoff)
                    if cand_standoff is not None
                    else min(1.0, float(getattr(daemon, "stop_radius_m", 1.8)) * 0.5)
                )
                proj = project_object_xy(
                    node.world_center_xyz,
                    robot_mem,
                    standoff_m=eff_standoff,
                    approach_xy=tight_approach,
                )
                if proj is not None:
                    (gx, gy), _ = proj
                    support_z_fn = getattr(memory, "support_z_for_object", None)
                    gz = float(support_z_fn(node)) if callable(support_z_fn) else float(node.world_center_xyz[2])
                    goal_mem = [float(gx), float(gy), gz]
        elif node is not None:
            eff_standoff = (
                float(cand_standoff)
                if cand_standoff is not None
                else min(1.0, float(getattr(daemon, "stop_radius_m", 1.8)) * 0.5)
            )
            proj = project_object_xy(
                node.world_center_xyz,
                robot_mem,
                standoff_m=eff_standoff,
                approach_xy=tight_approach,
            )
            if proj is not None:
                (gx, gy), _ = proj
                support_z_fn = getattr(memory, "support_z_for_object", None)
                gz = float(support_z_fn(node)) if callable(support_z_fn) else float(node.world_center_xyz[2])
                goal_mem = [float(gx), float(gy), gz]

    if goal_mem is None and node is not None:
        standoff_m = min(1.0, float(getattr(daemon, "stop_radius_m", 1.8)) * 0.5)
        approach_fn = getattr(daemon, "_precise_approach_xy", None)
        approach_xy = approach_fn() if callable(approach_fn) else None
        proj = project_object_xy(
            node.world_center_xyz,
            robot_mem,
            standoff_m=standoff_m,
            approach_xy=approach_xy,
        )
        if proj is not None:
            (gx, gy), _ = proj
            support_z_fn = getattr(memory, "support_z_for_object", None)
            gz = float(support_z_fn(node)) if callable(support_z_fn) else float(node.world_center_xyz[2])
            goal_mem = [float(gx), float(gy), gz]
        else:
            goal_mem = [float(v) for v in node.world_center_xyz[:3]]
    return goal_mem


def resolve_target_reference(
    daemon: Any,
    *,
    object_id: str | None = None,
    target_id: str | None = None,
    target_label: str = "",
    candidates: Sequence[dict[str, Any]] | None = None,
    robot_mem: Sequence[float] | None = None,
    approach_norm: str = "standard",
    drift_threshold_m: float = _COORDINATE_DRIFT_WARN_M,
) -> dict[str, Any]:
    """统一解析持久 object_id 或兼容 M1/M2/F1/S1 引用，并检测槽位重排与坐标跳变。"""
    cands = list(candidates) if isinstance(candidates, (list, tuple)) else []
    eff_robot = _safe_xyz_list(robot_mem)
    if eff_robot is None:
        eff_robot, _ = _safe_agent_pose(daemon)
    if eff_robot is None:
        eff_robot = [0.0, 0.0, 0.0]

    memory = getattr(daemon, "memory", None)
    graph = getattr(memory, "graph", None) if memory is not None and not _is_mock_obj(memory) else None
    objects = getattr(graph, "objects", None) if graph is not None else None
    if not isinstance(objects, dict):
        objects = {}

    oid_arg = str(object_id or "").strip() if isinstance(object_id, str) else ""
    tid_arg = str(target_id or "").strip() if isinstance(target_id, str) else ""

    matched_cand: dict[str, Any] | None = None
    resolved_oid: str | None = None
    candidate_rank: str | None = None
    matched_via_slot: str | None = None

    def _find_by_oid(ref: str) -> tuple[dict[str, Any] | None, str | None, str | None]:
        for c in cands:
            if str(c.get("object_id") or "").strip() == ref:
                return c, ref, str(c.get("id") or "").strip() or None
        if ref in objects:
            return None, ref, None
        return None, None, None

    def _find_by_slot(ref: str) -> tuple[dict[str, Any] | None, str | None, str | None]:
        for c in cands:
            if str(c.get("id") or "").strip() == ref:
                c_oid = str(c.get("object_id") or "").strip() or None
                return c, c_oid, ref
        return None, None, None

    if oid_arg:
        # 优先按持久 object_id 解析；若调用方在 object_id 中传入了旧 M1/M2 槽位亦向后兼容
        matched_cand, resolved_oid, candidate_rank = _find_by_oid(oid_arg)
        if matched_cand is None and resolved_oid is None:
            matched_cand, resolved_oid, candidate_rank = _find_by_slot(oid_arg)
            if candidate_rank and candidate_rank.startswith("M"):
                matched_via_slot = candidate_rank
    elif tid_arg:
        # target_id 同样优先支持持久 object_id，其次回退到展示槽位 M*/F*/S*
        matched_cand, resolved_oid, candidate_rank = _find_by_oid(tid_arg)
        if matched_cand is None and resolved_oid is None:
            matched_cand, resolved_oid, candidate_rank = _find_by_slot(tid_arg)
            if candidate_rank and candidate_rank.startswith("M"):
                matched_via_slot = candidate_rank

    found = matched_cand is not None or resolved_oid is not None
    kind = str(matched_cand.get("kind") or "") if matched_cand is not None else ("memory_target" if resolved_oid else "")
    stair_dir: str | None = None
    stair_xy: list[float] | None = None
    goal_mem: list[float] | None = None

    if matched_cand is not None and kind in ("stair_down", "stair_up"):
        xy = matched_cand.get("xy")
        if isinstance(xy, (list, tuple)) and len(xy) >= 2:
            goal_mem = [float(xy[0]), float(xy[1]), float(matched_cand.get("z", eff_robot[2]))]
            stair_dir = "down" if kind == "stair_down" else "up"
            stair_xy = [float(xy[0]), float(xy[1])]
    elif resolved_oid is not None or (matched_cand is not None and (kind == "memory_target" or (candidate_rank or "").startswith("M"))):
        goal_mem = _goal_for_memory_object(
            daemon,
            object_id=(resolved_oid or ""),
            candidate=matched_cand,
            robot_mem=eff_robot,
            target_label=target_label,
            approach_norm=approach_norm,
        )
    elif matched_cand is not None:
        xy = matched_cand.get("xy")
        if isinstance(xy, (list, tuple)) and len(xy) >= 2:
            goal_mem = [float(xy[0]), float(xy[1]), float(matched_cand.get("z", eff_robot[2]))]

    node = objects.get(resolved_oid) if resolved_oid else None
    object_xyz = _safe_xyz_list(getattr(node, "world_center_xyz", None)) if node is not None else None
    if object_xyz is None and goal_mem is not None:
        object_xyz = [round(v, 3) for v in goal_mem]

    # 检测动态槽位 M* 重排或目标坐标跳变超阈值（>1.0m）
    id_reassigned_warning = False
    reassigned_from_object_id: str | None = None
    coordinate_drift_m: float | None = None
    warning: str | None = None

    # 批级冻结期间严格对照冻结快照（模型发出本批工具调用时实际看到的绑定）
    frozen_ranks = getattr(daemon, "_frozen_rank_bindings", None)
    frozen_coords = getattr(daemon, "_frozen_object_coords", None)
    rank_bindings = frozen_ranks if isinstance(frozen_ranks, dict) else getattr(daemon, "_emitted_rank_bindings", None)
    obj_coords = frozen_coords if isinstance(frozen_coords, dict) else getattr(daemon, "_emitted_object_coords", None)
    if matched_via_slot and isinstance(rank_bindings, dict) and matched_via_slot in rank_bindings:
        prev = rank_bindings[matched_via_slot]
        prev_oid = str(prev.get("object_id") or "").strip() or None
        prev_xyz = _safe_xyz_list(prev.get("world_xyz") or prev.get("goal_xyz"))
        cur_xyz = object_xyz or _safe_xyz_list(goal_mem)
        if prev_xyz is not None and cur_xyz is not None:
            coordinate_drift_m = round(
                math.sqrt(
                    (cur_xyz[0] - prev_xyz[0]) ** 2
                    + (cur_xyz[1] - prev_xyz[1]) ** 2
                    + (cur_xyz[2] - prev_xyz[2]) ** 2
                ),
                3,
            )
        if prev_oid and resolved_oid and prev_oid != resolved_oid:
            id_reassigned_warning = True
            reassigned_from_object_id = prev_oid
            drift_txt = f", coordinate_drift_m={coordinate_drift_m:.2f}m" if coordinate_drift_m is not None else ""
            warning = (
                f"Dynamic rank {matched_via_slot} was reassigned from {prev_oid} to {resolved_oid}"
                f"{drift_txt}. Use persistent object_id instead of volatile M* ranks."
            )
        elif coordinate_drift_m is not None and coordinate_drift_m > float(drift_threshold_m):
            id_reassigned_warning = True
            warning = (
                f"Dynamic rank {matched_via_slot} ({resolved_oid}) drifted by {coordinate_drift_m:.2f}m "
                f"(>{drift_threshold_m:.1f}m). Verify target identity before stopping."
            )
    elif resolved_oid and isinstance(obj_coords, dict) and resolved_oid in obj_coords:
        prev_xyz = _safe_xyz_list(obj_coords.get(resolved_oid))
        cur_xyz = object_xyz or _safe_xyz_list(goal_mem)
        if prev_xyz is not None and cur_xyz is not None:
            coordinate_drift_m = round(
                math.sqrt(
                    (cur_xyz[0] - prev_xyz[0]) ** 2
                    + (cur_xyz[1] - prev_xyz[1]) ** 2
                    + (cur_xyz[2] - prev_xyz[2]) ** 2
                ),
                3,
            )
            if coordinate_drift_m > float(drift_threshold_m):
                id_reassigned_warning = True
                warning = (
                    f"Persistent object {resolved_oid} coordinate drifted by {coordinate_drift_m:.2f}m "
                    f"(>{drift_threshold_m:.1f}m). Re-verify target before finishing."
                )

    return {
        "found": found,
        "resolved_object_id": resolved_oid,
        "candidate_rank": candidate_rank,
        "candidate": matched_cand,
        "node": node,
        "object_xyz": object_xyz,
        "goal_mem": goal_mem,
        "resolved_goal_xyz": ([round(float(v), 3) for v in goal_mem] if goal_mem is not None else None),
        "kind": kind,
        "stair_dir": stair_dir,
        "stair_xy": stair_xy,
        "id_reassigned_warning": id_reassigned_warning,
        "reassigned_from_object_id": reassigned_from_object_id,
        "coordinate_drift_m": coordinate_drift_m,
        "warning": warning,
    }


def _normalize_navigation_outcome(
    exec_info: dict[str, Any],
    *,
    requested_goal_xyz: Sequence[float] | None = None,
) -> dict[str, Any]:
    """标准化导航执行结果，显式区分 waypoint_reached 与 partial_progress/partial_stair_progress。"""
    out = dict(exec_info)
    status = str(out.get("status", "unknown"))
    reason = str(out.get("reason", ""))
    req_xyz = out.get("requested_goal_xyz")
    if req_xyz is None and requested_goal_xyz is not None:
        out["requested_goal_xyz"] = [round(float(v), 3) for v in requested_goal_xyz]
    if "snapped_goal_xyz" not in out:
        out["snapped_goal_xyz"] = None

    residual = out.get("waypoint_residual_m")
    if residual is None:
        rem_geo = out.get("remaining_geodesic_m")
        straight_rem = out.get("straight_line_to_goal_m")
        if isinstance(rem_geo, (int, float)) and math.isfinite(float(rem_geo)):
            residual = round(float(rem_geo), 3)
        elif isinstance(straight_rem, (int, float)) and math.isfinite(float(straight_rem)):
            residual = round(float(straight_rem), 3)
        out["waypoint_residual_m"] = residual

    if reason in ("partial_progress", "partial_stair_progress") or status == "partial_progress":
        outcome = "partial_stair_progress" if reason == "partial_stair_progress" else "partial_progress"
        out["status"] = "partial_progress"
        out["reached_goal"] = False
        out["outcome"] = outcome
        out["navigation_outcome"] = outcome
        if not out.get("warning"):
            rem_txt = f"{float(residual):.2f}m" if isinstance(residual, (int, float)) else "unknown"
            out["warning"] = (
                f"Goal NOT reached yet ({outcome}; waypoint_residual_m={rem_txt}). "
                "Continue navigating before assuming arrival or calling finish_task."
            )
    elif status == "completed":
        reached = bool(out.get("reached_goal", True))
        outcome = str(out.get("outcome") or reason or "waypoint_reached")
        out["reached_goal"] = reached
        out["outcome"] = outcome
        out["navigation_outcome"] = outcome
    else:
        outcome = str(out.get("outcome") or status)
        out["reached_goal"] = False
        out["outcome"] = outcome
        out["navigation_outcome"] = outcome
    return out


def _annotate_pixel_projection(
    projected: dict[str, Any],
    *,
    requested_view: str,
) -> dict[str, Any]:
    """为像素反投影结果补充视图解析字段、命中高度与地板/天花板/远墙防误导告警。"""
    resolved_view = str(projected.get("view") or "")
    resolved_px = list(projected.get("pixel_xy") or [])
    hit_h = round(float(projected.get("height_above_floor_m", 0.0)), 3)
    upward = bool(projected.get("upward_facing_surface", False))
    horiz_dist = float(projected.get("horizontal_dist_m", 0.0))
    normal = projected.get("surface_normal_world")
    vertical_wall = (not upward) and (
        isinstance(normal, (list, tuple)) and len(normal) >= 3 and abs(float(normal[2])) < 0.25
    )

    projected["requested_view"] = requested_view
    projected["resolved_view"] = resolved_view
    projected["resolved_pixel_xy"] = resolved_px
    projected["hit_height_m"] = hit_h
    projected["upward_facing_surface"] = upward
    projected["vertical_surface"] = bool(vertical_wall)

    surface_class = "object_or_surface"
    surface_warning: str | None = None
    if hit_h < _FLOOR_HIT_HEIGHT_M:
        surface_class = "floor"
        surface_warning = (
            f"Pixel hit floor/ground surface (hit_height_m={hit_h:.2f}m < {_FLOOR_HIT_HEIGHT_M:.2f}m). "
            "Do NOT treat floor hits as an elevated target object; click the object body itself unless "
            "navigating to walkable floor or a rug/carpet."
        )
    elif hit_h > _CEILING_HIT_HEIGHT_M:
        surface_class = "ceiling"
        surface_warning = (
            f"Pixel hit ceiling/upper wall surface (hit_height_m={hit_h:.2f}m > {_CEILING_HIT_HEIGHT_M:.2f}m). "
            "Do NOT treat ceiling hits as a target object."
        )
    elif horiz_dist > _FAR_WALL_HORIZ_DIST_M and (vertical_wall or not upward):
        surface_class = "far_wall_or_background"
        surface_warning = (
            f"Pixel hit a distant wall/background surface (horizontal_dist_m={horiz_dist:.2f}m, "
            f"hit_height_m={hit_h:.2f}m). Do NOT mistake distant wall depth for a target object; "
            "approach closer before measuring or finishing."
        )
    elif vertical_wall and horiz_dist <= _NEAR_WALL_HORIZ_DIST_M:
        surface_class = "near_vertical_wall"
        surface_warning = (
            f"Pixel hit a near vertical wall/planar surface (horizontal_dist_m={horiz_dist:.2f}m, "
            f"hit_height_m={hit_h:.2f}m). Verify visually that this is the target object rather than "
            "a blank wall or cabinet side; step back or turn to re-inspect if identity is ambiguous."
        )
    elif vertical_wall:
        surface_class = "vertical_surface"
        projected["surface_geometry_note"] = (
            "Vertical planar surface (geometric property only; semantic identity unknown until visually confirmed)."
        )

    projected["surface_class"] = surface_class
    if surface_warning is not None:
        projected["surface_warning"] = surface_warning
    return projected


def _add_navigation_reminders(
    ctx: ToolContext, tool: str, target: str, payload: dict[str, Any], *, evidence: dict[str, Any] | None = None,
) -> None:
    reminders = build_reminders(
        tool, target, payload if evidence is None else evidence,
        prior_object_ids=ctx.prior_object_ids, enable_pixel_goal=ctx.enable_pixel_goal,
    )
    if reminders:
        payload["reminders"] = reminders


def handle_navigate_to(ctx: ToolContext, call: ToolCall) -> ToolResult:
    """向持久 object_id、候选前沿/记忆物体/楼梯 ID 或三维航点导航。"""
    daemon = ctx.daemon
    error = selector_error(call)
    if error:
        return error
    if "doorway_id" in call.arguments or "room_id" in call.arguments:
        return navigate_layout(daemon, call, daemon.agent_pose()[0])
    target_label = ctx.active_target_getter()
    robot_mem, _yaw_rad, _ = daemon.agent_pose()
    oid_arg = call.arguments.get("object_id")
    tid_arg = call.arguments.get("target_id")
    raw_xyz = call.arguments.get("xyz")
    goal_mem: list[float] | None = None

    cands = daemon.current_candidates(target_label)
    selected_stair_dir: str | None = None
    selected_stair_xy: list[float] | None = None
    ref_info: dict[str, Any] = {
        "resolved_object_id": None,
        "candidate_rank": None,
        "id_reassigned_warning": False,
        "reassigned_from_object_id": None,
        "coordinate_drift_m": None,
        "warning": None,
    }

    has_id_ref = (isinstance(oid_arg, str) and bool(oid_arg.strip())) or (
        isinstance(tid_arg, str) and bool(tid_arg.strip())
    )
    if has_id_ref:
        ref_info = resolve_target_reference(
            daemon,
            object_id=(oid_arg if isinstance(oid_arg, str) else None),
            target_id=(tid_arg if isinstance(tid_arg, str) else None),
            target_label=target_label,
            candidates=cands,
            robot_mem=robot_mem,
            approach_norm=ctx.approach_norm,
        )
        goal_mem = ref_info["goal_mem"]
        selected_stair_dir = ref_info["stair_dir"]
        selected_stair_xy = ref_info["stair_xy"]
    elif raw_xyz is not None:
        # 严格校验三维 [x, y, z] 坐标，明确拦截 2D 列表或非有限数值
        if not isinstance(raw_xyz, (list, tuple)) or len(raw_xyz) != 3:
            enriched_avail = enrich_candidates_for_tool(daemon, cands, robot_xyz=robot_mem)
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={
                    "ok": False,
                    "status": "error",
                    "error": "invalid_xyz_dimension",
                    "reason": "xyz_must_be_3d_list",
                    "received_length": (len(raw_xyz) if isinstance(raw_xyz, (list, tuple)) else None),
                    "expected_format": "[x, y, z] (3 finite numbers in meters, e.g. [1.2, -0.5, 0.0])",
                    "available_candidates": enriched_avail,
                },
                is_error=True,
            )
        # 严格校验 JSON 真实数值类型，拒绝字符串/布尔隐式转换
        if any(
            isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating))
            for v in raw_xyz
        ):
            enriched_avail = enrich_candidates_for_tool(daemon, cands, robot_xyz=robot_mem)
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={
                    "ok": False,
                    "status": "error",
                    "error": "invalid_xyz_values",
                    "reason": "xyz_must_contain_3_finite_numbers",
                    "expected_format": "[x, y, z] (3 finite JSON numbers in meters, e.g. [1.2, -0.5, 0.0])",
                    "available_candidates": enriched_avail,
                },
                is_error=True,
            )
        vals = [float(v) for v in raw_xyz]
        if not all(math.isfinite(v) for v in vals):
            enriched_avail = enrich_candidates_for_tool(daemon, cands, robot_xyz=robot_mem)
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={
                    "ok": False,
                    "status": "error",
                    "error": "invalid_xyz_values",
                    "reason": "xyz_must_contain_3_finite_numbers",
                    "expected_format": "[x, y, z] (3 finite JSON numbers in meters, e.g. [1.2, -0.5, 0.0])",
                    "available_candidates": enriched_avail,
                },
                is_error=True,
            )
        if not daemon.is_within_observed_map(vals, max_margin_m=1.2):
            enriched_avail = enrich_candidates_for_tool(daemon, cands, robot_xyz=robot_mem)
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={
                    "status": "outside_observed_map",
                    "reason": "xyz_not_in_explored_region",
                    "requested_goal_xyz": [round(v, 3) for v in vals],
                    "available_candidates": enriched_avail,
                },
                is_error=False,
            )
        goal_mem = vals

    if goal_mem is None:
        enriched_avail = enrich_candidates_for_tool(daemon, cands, robot_xyz=robot_mem)
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={
                "ok": False,
                "status": "error",
                "reason": "unresolved_target_id_or_xyz",
                "hint": (
                    "Pass persistent object_id (preferred for memory targets), candidate target_id "
                    "(F*/S*/M*), or 3D xyz=[x, y, z]."
                ),
                "available_candidates": enriched_avail,
            },
            is_error=True,
        )

    if daemon.memory.match_blacklist(goal_mem):
        payload = {
            "status": "blocked_by_blacklist",
            "resolved_object_id": ref_info["resolved_object_id"],
            "resolved_goal_xyz": [round(float(v), 3) for v in goal_mem],
            "candidate_rank": ref_info["candidate_rank"],
            "available_candidates": enrich_candidates_for_tool(daemon, cands, robot_xyz=robot_mem),
        }
        _add_navigation_reminders(ctx, call.name, target_label, payload)
        return ToolResult(call.call_id, call.name, payload)

    if selected_stair_dir is not None and ctx.step_stairs_fn is not None:
        exec_info = ctx.step_stairs_fn(selected_stair_dir, selected_stair_xy)
    else:
        exec_info = ctx.actuator.submit_goto(goal_mem)
    norm_exec = _normalize_navigation_outcome(exec_info, requested_goal_xyz=goal_mem)
    daemon.memory.record_attempt(
        "goto",
        goal_mem,
        str(norm_exec.get("status", "unknown")),
        reason=str(norm_exec.get("reason", "")),
        keyframe_id=daemon.current_kf_id,
    )
    ing = daemon.ingest_sensor_frame(
        force_keyframe=True,
        run_baseline_vision=True,
        active_target=target_label,
    )
    cur_obs = ctx.sync_surround_occ()
    new_cands = enrich_candidates_for_tool(
        daemon,
        daemon.current_candidates(target_label),
        robot_xyz=ing["robot_mem"],
    )
    zero_step = (
        bool(norm_exec.get("reached_goal", False))
        and int(norm_exec.get("primitives", 0)) == 0
        and float(norm_exec.get("traveled_m", 0.0)) < 0.05
    )
    resolved_oid = ref_info["resolved_object_id"]
    obj_dists = (
        compute_object_distances(daemon, resolved_oid, ing["robot_mem"])
        if resolved_oid
        else {"anchor_distance_m": None, "candidate_surface_distance_m": None}
    )
    observation = capture_map_observation(daemon, (ing["robot_mem"], math.radians(ing["yaw_deg"])))
    payload: dict[str, Any] = {
        **norm_exec,
        "resolved_object_id": resolved_oid,
        "resolved_goal_xyz": [round(float(v), 3) for v in goal_mem],
        "candidate_rank": ref_info["candidate_rank"],
        "id_reassigned_warning": bool(ref_info["id_reassigned_warning"]),
        "coordinate_drift_m": ref_info["coordinate_drift_m"],
        "anchor_distance_m": obj_dists["anchor_distance_m"],
        "candidate_surface_distance_m": obj_dists["candidate_surface_distance_m"],
        "robot_xyz": ing["robot_mem"],
        "yaw_deg": ing["yaw_deg"],
        "region_id": ing["zone_id"],
        "region_label": ing.get("region_label", "open_area"),
        "keyframe_id": ing["keyframe_id"],
        "map_revision": daemon.memory.map_revision,
        "map_digest": build_compact_map_digest(daemon, target_label, observation=observation),
        "id_contract_note": ID_CONTRACT_NOTE,
        "candidates": new_cands,
        "detections": enrich_detections_for_tool(daemon.current_detections, max_items=8),
    }
    if resolved_oid:
        payload["resolved_target_label"] = (
            getattr(ref_info.get("node"), "label", None) or (ref_info.get("candidate") or {}).get("label")
        )
    if ref_info.get("reassigned_from_object_id"):
        payload["reassigned_from_object_id"] = ref_info["reassigned_from_object_id"]
    if ref_info.get("warning"):
        payload["id_warning"] = ref_info["warning"]
        if not payload.get("warning"):
            payload["warning"] = ref_info["warning"]
    if ing.get("zone_changed"):
        payload["global_regions_digest"] = daemon.region_memory.format_global_digest()
    if zero_step:
        payload["already_at_goal"] = True
        payload["hint"] = (
            "Already at goal (0 steps). Do NOT repeat this navigate_to; inspect/finish_task "
            "if visible or choose another frontier F*."
        )
    _add_navigation_reminders(ctx, call.name, target_label, payload)
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload=payload,
        images=ctx.obs_images(include_floorplan=True, target_label=target_label, obs=cur_obs, map_observation=observation),
    )


def handle_scan_surroundings(ctx: ToolContext, call: ToolCall) -> ToolResult:
    """原地旋转环视并吸收产生的视觉与空间观测，显式回显请求角度与实际量化角度。"""
    daemon = ctx.daemon
    target_label = ctx.active_target_getter()
    direction = str(call.arguments.get("direction", "left")).strip().lower()
    norm_dir = "right" if direction == "right" else "left"
    act = "turn_right" if norm_dir == "right" else "turn_left"
    try:
        angle = float(call.arguments.get("angle_deg", 60.0))
    except (TypeError, ValueError):
        angle = 60.0
    if not math.isfinite(angle):
        return ToolResult(call.call_id, call.name, {"error": "invalid_scan_angle"}, is_error=True)
    max_steps = math.floor(120.0 / ctx.turn_step_val)
    steps = max(1, min(max_steps, round(min(120.0, abs(angle)) / ctx.turn_step_val)))
    exec_info = ctx.step_primitives_fn(act, steps)
    ing = daemon.ingest_sensor_frame(
        force_keyframe=True,
        run_baseline_vision=True,
        active_target=target_label,
    )
    cur_obs = ctx.sync_surround_occ()
    raw_prims = exec_info.get("primitives")
    if isinstance(raw_prims, (int, np.integer)) and not isinstance(raw_prims, bool):
        executed_steps: int | None = int(raw_prims)
        executed_angle_deg: float | None = executed_steps * ctx.turn_step_val
        quantized = abs(abs(float(angle)) - float(executed_angle_deg)) > 1e-6
    else:
        executed_steps = None
        executed_angle_deg = None
        quantized = False
    observation = capture_map_observation(daemon, (ing["robot_mem"], math.radians(ing["yaw_deg"])))
    payload: dict[str, Any] = {
        **exec_info,
        "direction": norm_dir,
        "motion_type": "turn_in_place",
        "requested_steps": steps,
        "executed_steps": executed_steps,
        "requested_angle_deg": float(angle),
        "executed_angle_deg": executed_angle_deg,
        "turn_step_deg": float(ctx.turn_step_val),
        "angle_quantized": quantized,
        "robot_xyz": ing["robot_mem"],
        "yaw_deg": ing["yaw_deg"],
        "zone_id": ing["zone_id"],
        "keyframe_id": ing["keyframe_id"],
        "map_digest": build_compact_map_digest(daemon, target_label, observation=observation),
        "candidates": enrich_candidates_for_tool(
            daemon,
            daemon.current_candidates(target_label),
            robot_xyz=ing["robot_mem"],
        ),
        "detections": enrich_detections_for_tool(daemon.current_detections, max_items=8),
    }
    if quantized and executed_angle_deg is not None and executed_steps is not None:
        payload["angle_quantization_note"] = (
            f"Requested {angle:g} deg was quantized to {executed_angle_deg:g} deg "
            f"({executed_steps} steps x {ctx.turn_step_val:g} deg/step). "
            "Trust executed_angle_deg and yaw_deg for heading."
        )
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload=payload,
        images=ctx.obs_images(
            include_floorplan=bool(ing["zone_changed"]),
            target_label=target_label,
            obs=cur_obs,
            map_observation=observation,
        ),
    )


def handle_maneuver(ctx: ToolContext, call: ToolCall) -> ToolResult:
    """执行有界离散前进或原地转向步进，严格拦截非正 steps 并标注 motion_type。"""
    daemon = ctx.daemon
    target_label = ctx.active_target_getter()
    motion_raw = call.arguments.get("motion")
    steps_raw = call.arguments.get("steps")
    if not isinstance(motion_raw, str) or motion_raw.strip().lower() not in (
        "forward",
        "left",
        "right",
        "turn_left",
        "turn_right",
    ):
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={
                "ok": False,
                "error": "invalid_or_missing_motion",
                "expected": ["forward", "turn_left", "turn_right", "left", "right"],
            },
            is_error=True,
        )
    # 严格按 JSON integer 校验 steps，拒绝字符串、布尔与浮点隐式转换
    if isinstance(steps_raw, bool) or not isinstance(steps_raw, (int, np.integer)):
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={
                "ok": False,
                "error": "invalid_or_missing_steps",
                "hint": f"steps must be a JSON integer in [1, {_MAX_MANEUVER_STEPS}].",
            },
            is_error=True,
        )
    steps_int = int(steps_raw)
    if steps_int <= 0:
        # 严格拦截负数/零步数，防止 forward(steps=-3) 被静默钳制为向前走一步
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={
                "ok": False,
                "error": "invalid_steps_must_be_positive",
                "received_steps": steps_int,
                "motion": motion_raw.strip().lower(),
                "hint": (
                    f"steps must be a positive integer in [1, {_MAX_MANEUVER_STEPS}]. Reverse/negative steps are unsupported; "
                    "to back up, turn in place with turn_left/turn_right and then move forward."
                ),
            },
            is_error=True,
        )
    if steps_int > _MAX_MANEUVER_STEPS:
        # 超上限步数直接显式报错，绝不静默截断执行
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={
                "ok": False,
                "error": "invalid_steps_exceeds_maximum",
                "received_steps": steps_int,
                "max_steps": _MAX_MANEUVER_STEPS,
                "motion": motion_raw.strip().lower(),
                "hint": f"steps must be an integer in [1, {_MAX_MANEUVER_STEPS}]; received {steps_int}.",
            },
            is_error=True,
        )
    steps = steps_int
    motion = motion_raw.strip().lower()
    act = "move_forward"
    motion_type = "translate_forward"
    if motion in ("left", "turn_left"):
        act = "turn_left"
        motion_type = "turn_in_place"
    elif motion in ("right", "turn_right"):
        act = "turn_right"
        motion_type = "turn_in_place"
    exec_info = ctx.step_primitives_fn(act, steps)
    # 始终将 maneuver 完成状态绑定到一个新的 keyframe ID，避免旧视角的掩码被拿来背书
    ing = daemon.ingest_sensor_frame(
        force_keyframe=True,
        run_baseline_vision=True,
        active_target=target_label,
    )
    cur_obs = ctx.sync_surround_occ()
    # 缺实测 primitives 时显式标 executed_steps=None，绝不拿请求步数冒充已执行步数或完整转角
    raw_prims = exec_info.get("primitives")
    if isinstance(raw_prims, (int, np.integer)) and not isinstance(raw_prims, bool):
        executed_steps_m: int | None = int(raw_prims)
        executed_angle_deg_m: float | None = (
            round(float(executed_steps_m) * float(ctx.turn_step_val), 2)
            if motion_type == "turn_in_place"
            else 0.0
        )
    else:
        executed_steps_m = None
        executed_angle_deg_m = None if motion_type == "turn_in_place" else 0.0
    traveled_m = float(exec_info.get("traveled_m", 0.0))
    # 保留底层执行结果的失败状态，绝不用硬编码 ok=True 覆盖底层 failed/blocked/ok=False
    raw_exec_status = str(exec_info.get("status", "completed")).strip().lower()
    if "ok" in exec_info and isinstance(exec_info["ok"], bool):
        exec_ok = bool(exec_info["ok"])
    else:
        exec_ok = raw_exec_status not in ("failed", "blocked", "error", "stuck")
    observation = capture_map_observation(daemon, (ing["robot_mem"], math.radians(ing["yaw_deg"])))
    payload: dict[str, Any] = {
        **exec_info,
        "ok": exec_ok,
        "motion": motion,
        "motion_type": motion_type,
        "requested_steps": steps_int,
        "executed_steps": executed_steps_m,
        "executed_angle_deg": executed_angle_deg_m,
        "traveled_m": traveled_m,
        "robot_xyz": ing["robot_mem"],
        "yaw_deg": ing["yaw_deg"],
        "zone_id": ing["zone_id"],
        "keyframe_id": ing["keyframe_id"],
        "map_digest": build_compact_map_digest(daemon, target_label, observation=observation),
        "candidates": enrich_candidates_for_tool(
            daemon,
            daemon.current_candidates(target_label),
            robot_xyz=ing["robot_mem"],
        ),
        "detections": enrich_detections_for_tool(daemon.current_detections, max_items=8),
    }
    if motion_type == "turn_in_place":
        payload["motion_note"] = (
            "left/right rotates IN PLACE (turn_in_place); it does NOT laterally strafe."
        )
    _add_navigation_reminders(ctx, call.name, target_label, payload)
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload=payload,
        images=ctx.obs_images(include_floorplan=False, target_label=target_label, obs=cur_obs, map_observation=observation),
    )


def handle_traverse_stairs(ctx: ToolContext, call: ToolCall) -> ToolResult:
    """沿附近楼梯上行或下行至相邻楼层。"""
    if ctx.step_stairs_fn is None:
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"status": "unsupported", "reason": "stair_traversal_unavailable"},
            is_error=True,
        )
    daemon = ctx.daemon
    target_label = ctx.active_target_getter()
    direction = str(call.arguments.get("direction", "down")).strip().lower()
    if direction not in ("up", "down"):
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"error": "invalid_direction", "expected": ["up", "down"]},
            is_error=True,
        )
    raw_xy = call.arguments.get("xy")
    anchor_xy: list[float] | None = None
    if isinstance(raw_xy, (list, tuple)) and len(raw_xy) >= 2:
        try:
            vx, vy = float(raw_xy[0]), float(raw_xy[1])
            if math.isfinite(vx) and math.isfinite(vy):
                anchor_xy = [vx, vy]
        except (TypeError, ValueError):
            anchor_xy = None
    exec_info = ctx.step_stairs_fn(direction, anchor_xy)
    norm_exec = _normalize_navigation_outcome(exec_info)
    ing = daemon.ingest_sensor_frame(
        force_keyframe=True,
        run_baseline_vision=True,
        active_target=target_label,
    )
    cur_obs = ctx.sync_surround_occ()
    new_cands = enrich_candidates_for_tool(
        daemon,
        daemon.current_candidates(target_label),
        robot_xyz=ing["robot_mem"],
    )
    observation = capture_map_observation(daemon, (ing["robot_mem"], math.radians(ing["yaw_deg"])))
    payload: dict[str, Any] = {
        **norm_exec,
        "robot_xyz": ing["robot_mem"],
        "yaw_deg": ing["yaw_deg"],
        "region_id": ing["zone_id"],
        "region_label": ing.get("region_label", "open_area"),
        "keyframe_id": ing["keyframe_id"],
        "map_revision": daemon.memory.map_revision,
        "map_digest": build_compact_map_digest(daemon, target_label, observation=observation),
        "candidates": new_cands,
        "detections": enrich_detections_for_tool(daemon.current_detections, max_items=8),
    }
    if ing.get("zone_changed"):
        payload["global_regions_digest"] = daemon.region_memory.format_global_digest()
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload=payload,
        images=ctx.obs_images(include_floorplan=True, target_label=target_label, obs=cur_obs, map_observation=observation),
    )


def resolve_pixel_query(
    ctx: ToolContext,
    call: ToolCall,
) -> tuple[dict[str, Any] | None, ToolResult | None, Any]:
    """校验并将二维视图中的像素反投影至公制三维世界坐标，同时附带表面命中告警。"""
    daemon = ctx.daemon
    raw_px = call.arguments.get("pixel_xy")
    if raw_px is None:
        raw_px = call.arguments.get("uv")
    default_view = "auto" if ctx.frame_store is not None else "front"
    requested_view = str(call.arguments.get("view", default_view)).strip().lower() or default_view
    normalized = bool(call.arguments.get("normalized", False))

    if ctx.frame_store is not None:
        try:
            fid, frame, tile, x, y = ctx.frame_store.resolve(
                call.arguments.get("frame_id"), raw_px, call.arguments.get("view", "auto"), normalized
            )
            depth = np.load(tile.depth_path, mmap_mode="r", allow_pickle=False)
            h, w = depth.shape[:2]
            u, v = np.clip(x * w - 0.5, 0, w - 1), np.clip(y * h - 0.5, 0, h - 1)
            projected = backproject_pixel_3d(
                depth,
                (u, v),
                robot_xyz_mem=frame.robot_xyz,
                robot_yaw_rad=frame.yaw,
                view=tile.view,
                hfov_deg=ctx.cam_hfov_deg,
                sensor_pose=tile.sensor_pose,
                camera_height_m=float(getattr(daemon.occ_grid, "camera_height_m", 0.88)),
            )
        except (ValueError, TypeError, OSError) as exc:
            return (
                None,
                ToolResult(
                    call.call_id,
                    call.name,
                    {"valid": False, "requested_view": requested_view, "error": str(exc)},
                    is_error=True,
                ),
                None,
            )
        if projected is None:
            return (
                None,
                ToolResult(
                    call.call_id,
                    call.name,
                    {
                        "valid": False,
                        "frame_id": fid,
                        "requested_view": requested_view,
                        "resolved_view": tile.view,
                        "reason": "no_valid_depth_at_pixel",
                    },
                ),
                None,
            )
        projected.update(
            frame_id=fid,
            source_robot_xyz=frame.robot_xyz,
            source_keyframe_id=frame.keyframe_id,
            capture_monotonic_ns=frame.capture_monotonic_ns,
        )
        _annotate_pixel_projection(projected, requested_view=requested_view)
        return projected, None, None
    if call.arguments.get("frame_id") is not None:
        return (
            None,
            ToolResult(
                call.call_id,
                call.name,
                {"valid": False, "requested_view": requested_view, "error": "unknown_frame_id"},
                is_error=True,
            ),
            None,
        )

    obs = daemon.read_observation()
    base_depth = obs.get("depth_sensor") if isinstance(obs, dict) else None
    if base_depth is not None and hasattr(base_depth, "shape") and len(base_depth.shape) >= 2:
        img_h, img_w = int(base_depth.shape[0]), int(base_depth.shape[1])
    else:
        img_h, img_w = 512, 512

    try:
        resolved_view, u, v = resolve_pixel_in_view(
            raw_px,
            view=requested_view,
            img_width=img_w,
            img_height=img_h,
            normalized=normalized,
            surround_mode=ctx.surround_norm,
        )
    except ValueError as exc:
        return (
            None,
            ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={"valid": False, "requested_view": requested_view, "error": str(exc)},
                is_error=True,
            ),
            obs,
        )

    depth_uuid = VIEW_BY_NAME[resolved_view].depth_uuid
    depth_arr = obs.get(depth_uuid) if isinstance(obs, dict) else None
    if depth_arr is None:
        return (
            None,
            ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={
                    "valid": False,
                    "reason": "view_depth_unavailable",
                    "view": resolved_view,
                    "requested_view": requested_view,
                    "resolved_view": resolved_view,
                },
                is_error=False,
            ),
            obs,
        )

    robot_mem, yaw_rad, _ = daemon.agent_pose()
    cam_h = float(getattr(getattr(daemon, "occ_grid", None), "camera_height_m", 0.88))
    projected = backproject_pixel_3d(
        depth_arr,
        (u, v),
        robot_xyz_mem=robot_mem,
        robot_yaw_rad=yaw_rad,
        view=resolved_view,
        hfov_deg=ctx.cam_hfov_deg,
        camera_height_m=cam_h,
    )
    if projected is None:
        return (
            None,
            ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={
                    "valid": False,
                    "reason": "no_valid_depth_at_pixel",
                    "view": resolved_view,
                    "requested_view": requested_view,
                    "resolved_view": resolved_view,
                    "pixel_xy": [round(u, 1), round(v, 1)],
                    "resolved_pixel_xy": [round(u, 1), round(v, 1)],
                },
                is_error=False,
            ),
            obs,
        )
    _annotate_pixel_projection(projected, requested_view=requested_view)
    return projected, None, obs


def handle_query_pixel_3d(ctx: ToolContext, call: ToolCall) -> ToolResult:
    """在不执行运动步进的前提下，将像素 [x, y] 反投影至世界三维坐标。"""
    projected, err_res, _obs = resolve_pixel_query(ctx, call)
    if err_res is not None or projected is None:
        return err_res  # type: ignore[return-value]
    wxyz = projected["world_xyz"]
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload={
            "valid": True,
            **projected,
            "candidate_surface_distance_m": round(float(projected.get("horizontal_dist_m", 0.0)), 2),
            "within_observed_map": bool(ctx.daemon.is_within_observed_map(wxyz, max_margin_m=1.2)),
            "blacklisted": bool(ctx.daemon.memory.match_blacklist(wxyz)),
        },
    )


def _resolve_standoff_m(ctx: Any, call: ToolCall, current_dist_m: float, support_hit: bool) -> float:
    """解析本轮退让量：精停 profile 用同一自动上限并按上限裁剪显式值。"""
    limit = viewpoint_standoff_m(ctx.approach_norm, current_dist_m)
    default = 0.0 if support_hit else (0.60 if limit is None else limit)
    raw = call.arguments.get("standoff_m")
    if raw is None or isinstance(raw, bool):
        return default
    try:
        return max(0.0, min(2.0 if limit is None else limit, float(raw)))
    except (TypeError, ValueError):
        return default


def _analytic_standoff_xy(
    hit_xy: tuple[float, float],
    origin_xyz: Sequence[float],
    normal_xy: Sequence[float],
    standoff_m: float,
) -> tuple[float, float]:
    """沿表面法向解析后退 standoff_m 且不越过源相机位置；水平法向退化时原地不动。"""
    length = math.hypot(float(normal_xy[0]), float(normal_xy[1]))
    if length <= 0.0:
        return hit_xy
    reach = min(
        float(standoff_m),
        math.hypot(float(origin_xyz[0]) - hit_xy[0], float(origin_xyz[1]) - hit_xy[1]),
    )
    return (
        hit_xy[0] + float(normal_xy[0]) * reach / length,
        hit_xy[1] + float(normal_xy[1]) * reach / length,
    )


def handle_goto_pixel(ctx: ToolContext, call: ToolCall) -> ToolResult:
    """沿可通行 NavMesh 向反投影得到的像素目标位置导航。"""
    daemon = ctx.daemon
    target_label = ctx.active_target_getter()
    projected, err_res, _obs = resolve_pixel_query(ctx, call)
    if err_res is not None or projected is None:
        return err_res  # type: ignore[return-value]

    robot_mem, _, _ = daemon.agent_pose()
    wx, wy, wz = [float(v) for v in projected["world_xyz"]]
    rx, ry, rz = float(robot_mem[0]), float(robot_mem[1]), float(robot_mem[2])
    h_above = float(projected["height_above_floor_m"])

    current_dist = math.hypot(wx - rx, wy - ry)
    support_hit = h_above < 0.25 or projected["upward_facing_surface"]
    standoff = _resolve_standoff_m(ctx, call, current_dist, support_hit)
    projected["effective_standoff_m"] = round(float(standoff), 3)
    origin = projected["source_camera_xyz"]
    retreat = projected.get("surface_normal_world")
    projected["standoff_direction_source"] = "surface_normal" if retreat else "source_observer"
    ax, ay = retreat[:2] if retreat else (origin[0] - wx, origin[1] - wy)
    click_x, click_y = wx, wy
    if ctx.approach_norm in ("strict_viewpoint", "stretch_viewpoint") and current_dist <= 2.2:
        # 2.2 m 精停区内直接落到实测可通行足印，避免解析退让点落进家具实体内部；
        # 远距目标（>2.2 m）超出局部 1000 格 BFS 半径，沿用裁剪后退让量的解析投影直走（上限 5.5 m）。
        xy = daemon.occ_grid.nearest_approach_xy(robot_mem, (click_x, click_y), (ax, ay), standoff)
        if xy is None:
            # 栅格尚未观测到目标周边自由格（首帧/稀疏单测）：回退解析退让。
            xy = _analytic_standoff_xy((click_x, click_y), origin, (ax, ay), standoff)
        elif math.hypot(xy[0] - rx, xy[1] - ry) <= 1e-6:
            # 当前已是精停最近可达点：明确告知调用方不要再下发原地动作。
            near_payload: dict[str, Any] = {
                "status": "already_at_nearest_approach",
                "reason": "no_closer_standable_cell",
                "reached_goal": True,
                "outcome": "already_at_nearest_approach",
                "navigation_outcome": "already_at_nearest_approach",
                "requested_view": projected.get("requested_view"),
                "resolved_view": projected.get("resolved_view"),
                "resolved_pixel_xy": projected.get("resolved_pixel_xy"),
                "hit_height_m": projected.get("hit_height_m"),
                "upward_facing_surface": projected.get("upward_facing_surface"),
                "pixel_query": projected,
                "goal_xyz": [round(rx, 3), round(ry, 3), round(rz, 3)],
                "resolved_goal_xyz": [round(rx, 3), round(ry, 3), round(rz, 3)],
            }
            if projected.get("surface_warning"):
                near_payload["surface_warning"] = projected["surface_warning"]
            evidence = {
                "detections": enrich_detections_for_tool(daemon.current_detections),
                "candidates": enrich_candidates_for_tool(
                    daemon, daemon.current_candidates(target_label), robot_xyz=robot_mem, record_bindings=False,
                ),
            }
            _add_navigation_reminders(ctx, call.name, target_label, near_payload, evidence=evidence)
            return ToolResult(call.call_id, call.name, near_payload, is_error=False)
        wx, wy = xy
    else:
        wx, wy = _analytic_standoff_xy((click_x, click_y), origin, (ax, ay), standoff)
    dx, dy = wx - rx, wy - ry
    goal_dist = math.hypot(dx, dy)
    frac = min(1.0, 5.5 / goal_dist) if goal_dist else 1.0
    gx, gy = rx + frac * dx, ry + frac * dy
    projected["current_horizontal_dist_m"] = current_dist
    projected["waypoint_truncated"] = frac < 1.0
    measured_z = daemon.occ_grid.observed_support_height(gx, gy, rz)
    # 只有最终 XY 仍是原点击位置时，才沿用点击表面的高度。
    at_clicked_xy = math.hypot(gx - click_x, gy - click_y) <= 1e-6
    if measured_z is not None:
        gz = measured_z
        projected["goal_height_source"] = "observed_support_cell"
    elif support_hit and frac == 1.0 and standoff == 0.0 and abs(wz - rz) <= 1.5 and at_clicked_xy:
        gz = wz
        projected["goal_height_source"] = "clicked_surface"
    else:
        gz = rz
        projected["goal_height_source"] = "current_floor_snap_seed"
    goal_mem = [gx, gy, gz]

    if not daemon.is_within_observed_map(goal_mem, max_margin_m=1.2):
        out_payload: dict[str, Any] = {
            "status": "outside_observed_map",
            "reason": "pixel_goal_outside_observed_map",
            "reached_goal": False,
            "requested_view": projected.get("requested_view"),
            "resolved_view": projected.get("resolved_view"),
            "resolved_pixel_xy": projected.get("resolved_pixel_xy"),
            "hit_height_m": projected.get("hit_height_m"),
            "upward_facing_surface": projected.get("upward_facing_surface"),
            "pixel_query": projected,
            "goal_xyz": [round(v, 3) for v in goal_mem],
            "resolved_goal_xyz": [round(v, 3) for v in goal_mem],
        }
        if projected.get("surface_warning"):
            out_payload["surface_warning"] = projected["surface_warning"]
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload=out_payload,
            is_error=False,
        )
    if daemon.memory.match_blacklist(goal_mem):
        blk_payload: dict[str, Any] = {
            "status": "blocked_by_blacklist",
            "reached_goal": False,
            "requested_view": projected.get("requested_view"),
            "resolved_view": projected.get("resolved_view"),
            "resolved_pixel_xy": projected.get("resolved_pixel_xy"),
            "hit_height_m": projected.get("hit_height_m"),
            "upward_facing_surface": projected.get("upward_facing_surface"),
            "pixel_query": projected,
            "goal_xyz": [round(v, 3) for v in goal_mem],
            "resolved_goal_xyz": [round(v, 3) for v in goal_mem],
        }
        if projected.get("surface_warning"):
            blk_payload["surface_warning"] = projected["surface_warning"]
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload=blk_payload,
            is_error=False,
        )

    exec_info = ctx.actuator.submit_goto(goal_mem)
    norm_exec = _normalize_navigation_outcome(exec_info, requested_goal_xyz=goal_mem)
    daemon.memory.record_attempt(
        "goto_pixel",
        goal_mem,
        str(norm_exec.get("status", "unknown")),
        reason=str(norm_exec.get("reason", "")),
        keyframe_id=daemon.current_kf_id,
    )
    ing = daemon.ingest_sensor_frame(
        force_keyframe=True,
        run_baseline_vision=True,
        active_target=target_label,
    )
    cur_obs = ctx.sync_surround_occ()
    new_robot = ing["robot_mem"]
    surf_dist_after = round(
        math.hypot(click_x - float(new_robot[0]), click_y - float(new_robot[1])),
        2,
    )
    anchor_dist_after = round(
        math.sqrt(
            (click_x - float(new_robot[0])) ** 2
            + (click_y - float(new_robot[1])) ** 2
            + (wz - float(new_robot[2])) ** 2
        ),
        2,
    )
    observation = capture_map_observation(daemon, (ing["robot_mem"], math.radians(ing["yaw_deg"])))
    payload: dict[str, Any] = {
        **norm_exec,
        "requested_view": projected.get("requested_view"),
        "resolved_view": projected.get("resolved_view"),
        "resolved_pixel_xy": projected.get("resolved_pixel_xy"),
        "hit_height_m": projected.get("hit_height_m"),
        "upward_facing_surface": projected.get("upward_facing_surface"),
        "pixel_query": projected,
        "goal_xyz": [round(v, 3) for v in goal_mem],
        "resolved_goal_xyz": [round(v, 3) for v in goal_mem],
        "candidate_surface_distance_m": surf_dist_after,
        "anchor_distance_m": anchor_dist_after,
        "robot_xyz": new_robot,
        "yaw_deg": ing["yaw_deg"],
        "region_id": ing["zone_id"],
        "region_label": ing.get("region_label", "open_area"),
        "keyframe_id": ing["keyframe_id"],
        "map_revision": daemon.memory.map_revision,
        "map_digest": build_compact_map_digest(daemon, target_label, observation=observation),
        "candidates": enrich_candidates_for_tool(
            daemon,
            daemon.current_candidates(target_label),
            robot_xyz=new_robot,
        ),
        "detections": enrich_detections_for_tool(daemon.current_detections, max_items=8),
    }
    if projected.get("surface_warning"):
        payload["surface_warning"] = projected["surface_warning"]
    if ing.get("zone_changed"):
        payload["global_regions_digest"] = daemon.region_memory.format_global_digest()
    _add_navigation_reminders(ctx, call.name, target_label, payload)
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload=payload,
        images=ctx.obs_images(include_floorplan=True, target_label=target_label, obs=cur_obs, map_observation=observation),
    )
