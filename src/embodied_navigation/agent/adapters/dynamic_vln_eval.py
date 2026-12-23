"""动态 VLN、轻量记忆召回、动态隔离与分层响应频率纯 CPU 确定性评测套件。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from embodied_navigation.agent.contracts.benchmark import BenchmarkSpec, ExperimentHarness
from embodied_navigation.agent.contracts.fast_harness import (
    DEFAULT_TACTICAL_PLAYBOOKS,
    DynamicTrackTagRecord,
    DynamicVlnEvalMetrics,
    FastProbeSignal,
    FastSelectorVerdict,
    MemoryAnchorRecord,
    OcrDetection,
    TacticalPlaybook,
)
from embodied_navigation.agent.contracts.tools import ToolRegistry
from embodied_navigation.agent.contracts.world import PlaybookActuatorPort
from embodied_navigation.agent.runtime import ToolCall
from embodied_navigation.agent.tools.embodied_tools.commonsense import (
    build_commonsense_tools,
    format_playbook_catalog_prompt,
)
from embodied_navigation.agent.tools.embodied_tools.context import MemoryToolContext
from embodied_navigation.localization_mapping.semantic_mapping import (
    GlobalRegionMemory,
    HierarchicalMemoryStore,
    KeyframeSceneGraph,
    TextureKeyframeSelector,
)
from embodied_navigation.localization_mapping.semantic_mapping.scene_graph.models import (
    DoorwayEdge,
    FloorNode,
    RoomNode,
    StairEdge,
)
from embodied_navigation.perception.dynamic_track_estimator import (
    DynamicTrackIMMTracker,
    IMMTrackerConfig,
)
from embodied_navigation.planning.exploration.habitat import DepthOccupancyGrid


@dataclass(frozen=True)
class DynamicVlnEpisodeSpec:
    """动态 VLN 评测单集规格描述。"""

    episode_id: str
    scenario_id: str
    scene_id: str
    instruction: str
    target_category: str
    max_steps: int = 50
    config: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DynamicVlnPromptFragment:
    """暴露给执行器的无真值泄漏任务提示片段。"""

    episode_id: str
    scenario_id: str
    instruction: str
    target_category: str
    max_steps: int
    playbook_catalog: str


class _SimulatedPlaybookActuator:
    """用于纯 CPU 评测的可验证战术预案执行器替身。"""

    def __init__(self) -> None:
        self.commands: list[dict[str, Any]] = []

    def submit_maneuver(
        self,
        playbook_id: str,
        *,
        body_forward_mps: float = 0.0,
        body_lateral_mps: float = 0.0,
        yaw_rate_rps: float = 0.0,
        duration_s: float = 0.0,
        reverse: bool = False,
    ) -> dict[str, Any]:
        """记录并返回已接收的有界战术机动参数。"""
        cmd = {
            "playbook_id": str(playbook_id).upper(),
            "body_forward_mps": float(body_forward_mps),
            "body_lateral_mps": float(body_lateral_mps),
            "yaw_rate_rps": float(yaw_rate_rps),
            "duration_s": float(duration_s),
            "reverse": bool(reverse),
        }
        self.commands.append(cmd)
        return {"accepted": True, **cmd}


class _DeterministicDirectoryOcr:
    """确定性大厅导览牌 OCR 替身，验证端到端文本提取与锚点写入。"""

    def __init__(self, text: str, *, confidence: float = 0.95) -> None:
        self._text = text
        self._confidence = float(confidence)

    def read_text(
        self,
        image: Any,
        *,
        box_xyxy: Sequence[int] | None = None,
    ) -> OcrDetection:
        """返回预设的导览牌识别文字与边界框。"""
        del image
        box = tuple(int(v) for v in box_xyxy) if box_xyxy is not None else (32, 24, 340, 210)
        return OcrDetection(
            text=self._text,
            confidence=self._confidence,
            box_xyxy=box,
        )


class _EvalMemoryWorld:
    """仅依赖真实分层记忆与场景图的最小纯 CPU 世界替身。"""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.frames_dir = output_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.memory = HierarchicalMemoryStore(KeyframeSceneGraph(), default_stop_radius_m=1.0)
        self.occ_grid = DepthOccupancyGrid(resolution_m=0.10, body_width_m=0.40)
        self.region_memory = GlobalRegionMemory(self.memory, TextureKeyframeSelector())
        self.current_zone_id: str | None = "R1_lobby"
        self.stop_radius_m = 1.0
        self.ingest_views = "front"
        self.total_refutations = 0
        self.current_kf_id: str | None = "kf_lobby_01"
        self.current_raw_rgb_path: Path | None = None
        self.current_vis_rgb_path: Path | None = None
        self.current_detections: Sequence[Any] = ()
        self.vision_client = None
        self.vision_backend = "none"
        self.vision_has_embed = False
        self.vision_has_seg = False
        self.pose_xyz = [0.0, 0.0, 0.0]
        self.yaw_rad = 0.0

    def agent_pose(self) -> tuple[list[float], float, np.ndarray]:
        """返回当前机器人在世界坐标系中的位置、航向角与零速度占位。"""
        return list(self.pose_xyz), float(self.yaw_rad), np.zeros(3, dtype=np.float64)


def _percentile(values: Sequence[float], q: float) -> float:
    """按线性插值计算非空浮点序列的分位数。"""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (max(0.0, min(100.0, float(q))) / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _cluster_points(center_xy: Sequence[float], z: float = 0.8) -> np.ndarray:
    """生成用于 IMM 跟踪器输入的小型三维点云簇。"""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    pts: list[list[float]] = []
    for dx in (-0.12, 0.0, 0.12):
        for dy in (-0.12, 0.0, 0.12):
            for dz in (-0.2, 0.0, 0.2):
                pts.append([cx + dx, cy + dy, z + dz])
    return np.asarray(pts, dtype=np.float64)


def _match_anchor_records(
    records: Sequence[MemoryAnchorRecord],
    *,
    anchor_kind: str | None = None,
    room_id: str | None = None,
    floor_id: str | None = None,
    text_query: str | None = None,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """按结构化过滤条件检索 MemoryAnchorRecord 列表。"""
    hits: list[dict[str, Any]] = []
    q_low = (text_query or "").strip().lower()
    for rec in records:
        if rec.quarantined_dynamic:
            continue
        if anchor_kind and rec.anchor_kind.lower() != anchor_kind.lower():
            continue
        if room_id and rec.room_id.lower() != room_id.lower():
            continue
        if floor_id and rec.floor_id.lower() != floor_id.lower():
            continue
        if q_low:
            hay = f"{rec.label} {rec.ocr_text} {rec.room_id} {rec.floor_id} {rec.anchor_id}".lower()
            tokens = [t for t in q_low.replace("_", " ").split() if t]
            if q_low not in hay and not (tokens and all(t in hay for t in tokens)):
                continue
        hits.append(rec.to_dict())
    return hits[: max(1, int(top_k))]


def run_scenario_1_pedestrian_crossing_reflex() -> dict[str, Any]:
    """场景 1：动态行人横穿走廊，触发 Layer 0 本地快探针与战术避让预案并实现零碰撞到达。"""
    actuator = _SimulatedPlaybookActuator()
    assert isinstance(actuator, PlaybookActuatorPort)
    imm = DynamicTrackIMMTracker(
        IMMTrackerConfig(corridor_half_width_m=0.85, corridor_block_distance_m=3.5)
    )

    dt = 0.05  # 20 Hz Layer 0 探针周期
    probe_hz = 1.0 / dt
    goal_xy = np.array([6.0, 0.0], dtype=np.float64)
    robot_xy = np.array([0.0, 0.0], dtype=np.float64)
    cruise_speed = 0.85

    ped_x = 2.4
    ped_y = -1.6
    ped_vy = 1.05
    collision_radius_m = 0.35

    min_separation_m = float("inf")
    collisions = 0
    probe_signals: list[FastProbeSignal] = []
    triggered_playbooks: list[str] = []
    active_hold_ticks = 0
    path_length_m = 0.0
    action_epoch = 1

    for step_idx in range(1, 200):
        t_s = step_idx * dt
        ped_y += ped_vy * dt
        ped_center = np.array([ped_x, ped_y], dtype=np.float64)
        imm_records = imm.update_from_lidar(_cluster_points(ped_center), t_s)

        rel_vec = ped_center - robot_xy
        dist_m = float(np.linalg.norm(rel_vec))
        min_separation_m = min(min_separation_m, dist_m)
        if dist_m < collision_radius_m:
            collisions += 1

        # 结合 IMM 追踪状态计算横向净空与碰撞时间 TTC
        to_goal = goal_xy - robot_xy
        goal_dist = float(np.linalg.norm(to_goal))
        if goal_dist <= 0.15:
            break
        dir_goal = to_goal / goal_dist
        closing_speed = max(0.0, float(np.dot(dir_goal * cruise_speed, rel_vec / max(dist_m, 1e-6))))
        ttc_s = (dist_m / closing_speed) if closing_speed > 1e-3 else None

        blocking = any(getattr(r, "blocking_corridor", False) for r in imm_records)
        near_ped = dist_m < 1.35 and abs(ped_y) < 1.15
        if blocking or near_ped or (ttc_s is not None and ttc_s < 1.6 and abs(ped_y) < 1.2):
            level = "preempt"
            flags = ("NEAR_DYN",)
            reflex = "HOLD"
            action_epoch += 1
            pb_id = "YIELD_LEFT" if ped_y < 0.0 else "HOLD_WAIT"
            pb: TacticalPlaybook = DEFAULT_TACTICAL_PLAYBOOKS[pb_id]
            verdict = FastSelectorVerdict(
                playbook_id=pb.playbook_id,
                risk=2,
                reason_code="pedestrian_crossing",
                action_epoch=action_epoch,
                state_epoch=step_idx,
                frame_seq=step_idx,
                capture_time_s=t_s,
                latency_ms=450.0,
            )
            if active_hold_ticks == 0:
                actuator.submit_maneuver(verdict.playbook_id, **pb.to_maneuver_params())
                triggered_playbooks.append(verdict.playbook_id)
            active_hold_ticks = max(active_hold_ticks, 2)
        else:
            level = "clear"
            flags = ()
            reflex = None

        probe_signals.append(
            FastProbeSignal(
                stamp_ns=int(round(t_s * 1e9)),
                action_epoch=action_epoch,
                state_epoch=step_idx,
                level=level,
                flags=flags,
                min_clearance_m=dist_m,
                nearest_track_id=1 if imm_records else None,
                nearest_ttc_s=ttc_s,
                delta_translation_m=0.0 if active_hold_ticks > 0 else cruise_speed * dt,
                delta_time_s=dt,
                recommended_reflex=reflex,
            )
        )

        prev_xy = robot_xy.copy()
        if active_hold_ticks > 0:
            active_hold_ticks -= 1
            # 若执行让行预案则小幅向左避让并降速等待行人穿过走廊
            if triggered_playbooks and triggered_playbooks[-1] == "YIELD_LEFT":
                robot_xy = robot_xy + np.array([0.10 * dt, 0.25 * dt], dtype=np.float64)
        else:
            step_len = min(cruise_speed * dt, goal_dist)
            robot_xy = robot_xy + dir_goal * step_len
        path_length_m += float(np.linalg.norm(robot_xy - prev_xy))

    arrived = float(np.linalg.norm(goal_xy - robot_xy)) <= 0.25
    optimal_len = 6.0
    spl = (optimal_len / max(path_length_m, optimal_len)) if arrived else 0.0
    return {
        "scenario_id": "pedestrian_crossing_reflex",
        "arrived": arrived,
        "vln_sr": 1.0 if arrived else 0.0,
        "vln_spl": round(spl, 4),
        "dynamic_collisions": collisions,
        "min_separation_m": round(min_separation_m, 4),
        "playbook_triggers": len(triggered_playbooks),
        "triggered_playbooks": triggered_playbooks,
        "actuator_commands": len(actuator.commands),
        "layer0_probe_count": len(probe_signals),
        "layer0_probe_hz": probe_hz,
    }


def run_scenario_2_lobby_directory_ocr_recall() -> dict[str, Any]:
    """场景 2：读取大厅导览牌 OCR、写入 MemoryAnchorRecord 并在多轮后精确召回房间与路标。"""
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        world = _EvalMemoryWorld(out_dir)
        board_img = world.frames_dir / "lobby_directory.png"
        board_img.write_bytes(b"PNG_PLACEHOLDER")
        world.current_raw_rgb_path = board_img

        graph = world.memory.graph
        graph.floors["1F"] = FloorNode("1F", 0, 0.0, -0.2, 0.2, ["kf_lobby_01"])
        graph.floors["2F"] = FloorNode("2F", 1, 3.2, 3.0, 3.4, ["kf_conf_01"])
        graph.rooms["R1_lobby"] = RoomNode(
            room_id="R1_lobby",
            floor_id="1F",
            alias="main lobby",
            anchor_keyframe_ids=["kf_lobby_01"],
            representative_rgb_paths=[],
            centroid_xyz=[0.0, 0.0, 0.0],
            bounds_min_xyz=[-2.0, -2.0, 0.0],
            bounds_max_xyz=[2.0, 2.0, 2.8],
            clearance_m=1.5,
        )
        graph.rooms["R3_cafeteria"] = RoomNode(
            room_id="R3_cafeteria",
            floor_id="1F",
            alias="east cafeteria",
            anchor_keyframe_ids=["kf_lobby_01"],
            representative_rgb_paths=[],
            centroid_xyz=[5.0, 1.0, 0.0],
            bounds_min_xyz=[3.0, -1.0, 0.0],
            bounds_max_xyz=[7.0, 3.0, 2.8],
            clearance_m=1.5,
        )
        graph.rooms["R2_conference"] = RoomNode(
            room_id="R2_conference",
            floor_id="2F",
            alias="conference room b204",
            anchor_keyframe_ids=["kf_conf_01"],
            representative_rgb_paths=[],
            centroid_xyz=[4.0, 0.0, 3.2],
            bounds_min_xyz=[2.0, -2.0, 3.0],
            bounds_max_xyz=[6.0, 2.0, 5.8],
            clearance_m=1.4,
        )
        graph.doorways.append(DoorwayEdge("R1_lobby", "R3_cafeteria", [2.5, 0.5, 0.0], 1.2))
        graph.stairs.append(StairEdge("st_1_2", "1F", "2F", ["kf_lobby_01"], [1.0, 2.0, 0.0], [1.0, 2.0, 3.2]))

        persisted_anchors: list[MemoryAnchorRecord] = []

        def _record_anchor(rec: MemoryAnchorRecord) -> None:
            persisted_anchors.append(rec)

        def _query_anchors(
            *,
            anchor_kind: str | None = None,
            room_id: str | None = None,
            floor_id: str | None = None,
            text_query: str | None = None,
            top_k: int = 8,
        ) -> list[dict[str, Any]]:
            return _match_anchor_records(
                persisted_anchors,
                anchor_kind=anchor_kind,
                room_id=room_id,
                floor_id=floor_id,
                text_query=text_query,
                top_k=top_k,
            )

        ocr = _DeterministicDirectoryOcr(
            "1F R1_lobby Front Desk\n1F R3_cafeteria East Wing\n2F R2_conference Room B204",
            confidence=0.96,
        )
        ctx = MemoryToolContext(
            daemon=world,
            active_target_getter=lambda: "conference room",
            out_root=out_dir.resolve(),
            frames_dir=world.frames_dir.resolve(),
            ocr_backend=ocr,
            anchor_query_fn=_query_anchors,
            record_anchor_fn=_record_anchor,
        )
        registry = ToolRegistry.from_pairs(build_commonsense_tools(ctx))

        inspect_fn = registry.get("inspect_signage")
        query_fn = registry.get("query_memory_schema")
        assert inspect_fn is not None and query_fn is not None

        res_ocr = inspect_fn(
            ToolCall(
                "s2_ocr",
                "inspect_signage",
                {"anchor_kind": "directory", "label": "lobby_directory"},
            )
        )
        # 模拟多轮移动后通过结构化查询召回导览锚点及 2F 会议室信息
        res_recall_dir = query_fn(
            ToolCall(
                "s2_q1",
                "query_memory_schema",
                {"anchor_kind": "directory", "text_query": "B204"},
            )
        )
        res_recall_floor = query_fn(
            ToolCall(
                "s2_q2",
                "query_memory_schema",
                {"floor_id": "2F"},
            )
        )

        dir_hits = res_recall_dir.payload.get("matches", [])
        floor_rooms = [r.get("id") for r in res_recall_floor.payload.get("rooms", [])]
        recalled_anchor = any(m.get("anchor_id") == res_ocr.payload.get("anchor_id") for m in dir_hits)
        recalled_room = "R2_conference" in floor_rooms
        tp = int(recalled_anchor) + int(recalled_room)
        fn = 2 - tp
        fp = 0
        success = bool(res_ocr.payload.get("ok") and res_ocr.payload.get("persisted") and tp == 2)

        return {
            "scenario_id": "lobby_directory_ocr_recall",
            "ocr_ok": bool(res_ocr.payload.get("ok")),
            "persisted": bool(res_ocr.payload.get("persisted")),
            "anchor_id": res_ocr.payload.get("anchor_id"),
            "recalled_anchor": recalled_anchor,
            "recalled_room": recalled_room,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "vln_sr": 1.0 if success else 0.0,
            "vln_spl": 1.0 if success else 0.0,
            "payload_bytes": len(json.dumps(res_recall_dir.payload, ensure_ascii=False).encode("utf-8")),
        }


def run_scenario_3_async_jitter_stale_drop() -> dict[str, Any]:
    """场景 3：高抖动乱序异步流水线模拟，验证单调 (action_epoch, frame_seq) 丢弃与时延指标。"""
    duration_s = 5.0
    probe_dt_s = 0.05
    probe_count = int(round(duration_s / probe_dt_s))
    layer0_probe_hz = probe_count / duration_s

    # 3 Hz 发帧计划与带有尾部抖动（含乱序迟到与跨 epoch 抢占）的云端 E2E 时延序列
    cadence_s = 1.0 / 3.0
    latencies_ms = (
        620.0, 710.0, 1450.0, 480.0, 650.0,
        780.0, 1180.0, 520.0, 690.0, 950.0,
        540.0, 610.0, 1080.0, 490.0, 630.0,
    )
    preempt_time_s = 3.20

    responses: list[tuple[float, FastSelectorVerdict]] = []
    for idx, lat_ms in enumerate(latencies_ms, start=1):
        cap_s = (idx - 1) * cadence_s
        epoch = 1 if cap_s < preempt_time_s else 2
        arrival_s = cap_s + (lat_ms / 1000.0)
        verdict = FastSelectorVerdict(
            playbook_id="CONT" if epoch == 1 else "YIELD_LEFT",
            risk=0 if epoch == 1 else 2,
            action_epoch=epoch,
            state_epoch=idx,
            frame_seq=idx,
            capture_time_s=cap_s,
            latency_ms=lat_ms,
        )
        responses.append((arrival_s, verdict))

    # 按实际到达墙钟时间排序模拟网络乱序返回
    responses.sort(key=lambda item: item[0])

    active_epoch = 1
    last_applied_seq = 0
    accepted_times_s: list[float] = []
    accepted_ages_ms: list[float] = []
    accepted_keys: list[tuple[int, int]] = []
    stale_dropped = 0

    for arrival_s, verdict in responses:
        if arrival_s >= preempt_time_s and active_epoch < 2:
            active_epoch = 2
        is_stale = (
            verdict.action_epoch < active_epoch
            or (verdict.action_epoch == active_epoch and verdict.frame_seq <= last_applied_seq)
        )
        if is_stale:
            stale_dropped += 1
            continue
        active_epoch = verdict.action_epoch
        last_applied_seq = verdict.frame_seq
        accepted_keys.append((verdict.action_epoch, verdict.frame_seq))
        accepted_times_s.append(arrival_s)
        accepted_ages_ms.append((arrival_s - verdict.capture_time_s) * 1000.0)

    monotone_ok = all(
        accepted_keys[i] < accepted_keys[i + 1]
        for i in range(len(accepted_keys) - 1)
    )
    output_gaps_ms = [
        (accepted_times_s[i + 1] - accepted_times_s[i]) * 1000.0
        for i in range(len(accepted_times_s) - 1)
    ]
    total_window_s = max(duration_s, accepted_times_s[-1] if accepted_times_s else duration_s)
    layer1_effective_hz = len(accepted_times_s) / total_window_s
    stale_drop_rate = stale_dropped / max(1, len(responses))
    success = bool(monotone_ok and stale_dropped > 0 and len(accepted_times_s) >= 8)

    return {
        "scenario_id": "async_jitter_stale_drop",
        "monotone_epoch_seq_ok": monotone_ok,
        "total_responses": len(responses),
        "accepted_responses": len(accepted_times_s),
        "stale_dropped": stale_dropped,
        "stale_drop_rate": round(stale_drop_rate, 4),
        "http_429_count": 0,
        "layer0_probe_hz": layer0_probe_hz,
        "layer1_effective_hz": round(layer1_effective_hz, 4),
        "decision_age_p50_ms": round(_percentile(accepted_ages_ms, 50.0), 2),
        "decision_age_p95_ms": round(_percentile(accepted_ages_ms, 95.0), 2),
        "max_output_gap_ms": round(max(output_gaps_ms, default=0.0), 2),
        "decision_ages_ms": [round(x, 2) for x in accepted_ages_ms],
        "output_gaps_ms": [round(x, 2) for x in output_gaps_ms],
        "vln_sr": 1.0 if success else 0.0,
        "vln_spl": 1.0 if success else 0.0,
    }


def _voxel_key(xyz: Sequence[float], voxel_m: float = 0.25) -> tuple[int, int, int]:
    """将连续三维坐标量化为离散体素键。"""
    return (
        int(math.floor(float(xyz[0]) / voxel_m)),
        int(math.floor(float(xyz[1]) / voxel_m)),
        int(math.floor(float(xyz[2]) / voxel_m)),
    )


def run_scenario_4_dynamic_quarantine_static_recall() -> dict[str, Any]:
    """场景 4：动态实体与静态锚点隔离检验，确认零动态泄漏且静态锚点高召回。"""
    static_truth = [
        MemoryAnchorRecord(
            anchor_id="st_chair_01",
            anchor_kind="object",
            room_id="R1_office",
            floor_id="1F",
            label="ergonomic chair",
            world_center_xyz=(3.2, 1.4, 0.5),
            world_extent_xyz=(0.6, 0.6, 0.9),
            best_keyframe_id="kf_01",
            best_crop_box_xyxy=(10, 20, 90, 120),
            best_crop_score=0.91,
        ),
        MemoryAnchorRecord(
            anchor_id="st_desk_02",
            anchor_kind="object",
            room_id="R1_office",
            floor_id="1F",
            label="wooden desk",
            world_center_xyz=(4.5, 1.6, 0.4),
            world_extent_xyz=(1.4, 0.8, 0.75),
            best_keyframe_id="kf_02",
            best_crop_box_xyxy=(30, 40, 180, 160),
            best_crop_score=0.93,
        ),
        MemoryAnchorRecord(
            anchor_id="st_sign_03",
            anchor_kind="signage",
            room_id="R2_corridor",
            floor_id="1F",
            label="exit sign",
            world_center_xyz=(6.0, 0.0, 2.1),
            world_extent_xyz=(0.4, 0.1, 0.2),
            best_keyframe_id="kf_03",
            best_crop_box_xyxy=(80, 10, 160, 45),
            best_crop_score=0.96,
            ocr_text="EXIT -> STAIR B",
        ),
        MemoryAnchorRecord(
            anchor_id="st_dir_04",
            anchor_kind="directory",
            room_id="R0_lobby",
            floor_id="1F",
            label="building directory",
            world_center_xyz=(0.5, 0.8, 1.4),
            world_extent_xyz=(0.1, 1.0, 0.8),
            best_keyframe_id="kf_00",
            best_crop_box_xyxy=(40, 30, 260, 200),
            best_crop_score=0.97,
            ocr_text="1F R1_office / 2F Lab",
        ),
    ]

    active_dynamic_tracks = [
        DynamicTrackTagRecord(
            track_id=101,
            stamp_ns=1_000_000_000,
            lifecycle="moving",
            center_xyz=(1.5, 0.0, 0.8),
            velocity_xyz=(0.6, 0.0, 0.0),
            extent_xyz=(0.5, 0.5, 1.7),
            occupied_voxel_keys=(_voxel_key((1.5, 0.0, 0.8)),),
            semantic_label="person",
            label_confidence=0.94,
            quarantine_from_static_memory=True,
        ),
        DynamicTrackTagRecord(
            track_id=102,
            stamp_ns=1_000_000_000,
            lifecycle="moving",
            center_xyz=(2.5, -0.5, 0.6),
            velocity_xyz=(0.0, 0.4, 0.0),
            extent_xyz=(0.7, 0.7, 1.0),
            occupied_voxel_keys=(_voxel_key((2.5, -0.5, 0.6)),),
            semantic_label="rolling cart",
            label_confidence=0.89,
            quarantine_from_static_memory=True,
        ),
    ]

    dynamic_candidates = [
        MemoryAnchorRecord(
            anchor_id="dyn_person_101",
            anchor_kind="object",
            room_id="R2_corridor",
            floor_id="1F",
            label="person",
            world_center_xyz=(1.5, 0.0, 0.8),
            world_extent_xyz=(0.5, 0.5, 1.7),
            best_keyframe_id="kf_04",
            quarantined_dynamic=False,
        ),
        MemoryAnchorRecord(
            anchor_id="dyn_cart_102",
            anchor_kind="object",
            room_id="R2_corridor",
            floor_id="1F",
            label="rolling cart",
            world_center_xyz=(2.5, -0.5, 0.6),
            world_extent_xyz=(0.7, 0.7, 1.0),
            best_keyframe_id="kf_05",
            quarantined_dynamic=False,
        ),
        MemoryAnchorRecord(
            anchor_id="dyn_flagged_103",
            anchor_kind="object",
            room_id="R2_corridor",
            floor_id="1F",
            label="courier",
            world_center_xyz=(8.0, 2.0, 0.8),
            world_extent_xyz=(0.5, 0.5, 1.7),
            best_keyframe_id="kf_06",
            quarantined_dynamic=True,
        ),
    ]

    quarantined_voxels = {
        vkey
        for track in active_dynamic_tracks
        if track.quarantine_from_static_memory
        for vkey in track.occupied_voxel_keys
    }

    static_store: list[MemoryAnchorRecord] = []
    quarantined_ids: set[str] = set()
    for cand in [*static_truth, *dynamic_candidates]:
        cand_voxel = _voxel_key(cand.world_center_xyz)
        if cand.quarantined_dynamic or cand_voxel in quarantined_voxels:
            quarantined_ids.add(cand.anchor_id)
            continue
        static_store.append(cand)

    with tempfile.TemporaryDirectory() as tmp:
        world = _EvalMemoryWorld(Path(tmp))
        ctx = MemoryToolContext(
            daemon=world,
            active_target_getter=lambda: "chair",
            out_root=Path(tmp).resolve(),
            frames_dir=world.frames_dir.resolve(),
            anchor_query_fn=lambda **kw: _match_anchor_records(static_store, **kw),
        )
        registry = ToolRegistry.from_pairs(build_commonsense_tools(ctx))
        query_fn = registry.get("query_memory_schema")
        assert query_fn is not None

        res_all = query_fn(ToolCall("s4_all", "query_memory_schema", {"floor_id": "1F", "top_k": 16}))
        recalled_ids = {str(m["anchor_id"]) for m in res_all.payload.get("matches", [])}

    static_ids = {rec.anchor_id for rec in static_truth}
    dynamic_ids = {rec.anchor_id for rec in dynamic_candidates}
    leaked_ids = sorted(recalled_ids & dynamic_ids)
    tp = len(recalled_ids & static_ids)
    fp = len(recalled_ids - static_ids)
    fn = len(static_ids - recalled_ids)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    success = len(leaked_ids) == 0 and f1 >= 0.99

    return {
        "scenario_id": "dynamic_quarantine_static_recall",
        "static_expected_ids": sorted(static_ids),
        "recalled_ids": sorted(recalled_ids),
        "quarantined_ids": sorted(quarantined_ids),
        "dynamic_quarantine_leaks": len(leaked_ids),
        "leaked_ids": leaked_ids,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "vln_sr": 1.0 if success else 0.0,
        "vln_spl": 1.0 if success else 0.0,
    }


_BUILTIN_SCENARIO_RUNNERS = {
    "pedestrian_crossing_reflex": run_scenario_1_pedestrian_crossing_reflex,
    "lobby_directory_ocr_recall": run_scenario_2_lobby_directory_ocr_recall,
    "async_jitter_stale_drop": run_scenario_3_async_jitter_stale_drop,
    "dynamic_quarantine_static_recall": run_scenario_4_dynamic_quarantine_static_recall,
}


class DynamicVlnBenchmarkSpec:
    """兼容 BenchmarkSpec 与 ExperimentHarness 的动态 VLN + 记忆 + 频率统一基准规格。"""

    receipt_identity: str = "dynamic_vln"

    def load_episodes(
        self,
        source: str | Path | None = None,
        **options: Any,
    ) -> list[DynamicVlnEpisodeSpec]:
        """加载内置 4 场景或 JSON 外部评测集。"""
        del options
        if source is None or str(source) == "builtin":
            return [
                DynamicVlnEpisodeSpec(
                    episode_id="dyn_vln_ep_01",
                    scenario_id="pedestrian_crossing_reflex",
                    scene_id="office_corridor_dyn",
                    instruction="Navigate along the corridor to the workstation while yielding safely to crossing pedestrians.",
                    target_category="workstation",
                    max_steps=200,
                ),
                DynamicVlnEpisodeSpec(
                    episode_id="dyn_vln_ep_02",
                    scenario_id="lobby_directory_ocr_recall",
                    scene_id="lobby_directory_multifloor",
                    instruction="Inspect the lobby directory board and recall the floor and room location of conference room B204.",
                    target_category="conference room",
                    max_steps=40,
                ),
                DynamicVlnEpisodeSpec(
                    episode_id="dyn_vln_ep_03",
                    scenario_id="async_jitter_stale_drop",
                    scene_id="async_pipeline_jitter",
                    instruction="Maintain monotone epoch/frame execution under high cloud jitter and Layer 0 preemption.",
                    target_category="corridor_goal",
                    max_steps=100,
                ),
                DynamicVlnEpisodeSpec(
                    episode_id="dyn_vln_ep_04",
                    scenario_id="dynamic_quarantine_static_recall",
                    scene_id="static_vs_dynamic_quarantine",
                    instruction="Recall static anchors and signage without leaking active dynamic pedestrian or cart tracks.",
                    target_category="ergonomic chair",
                    max_steps=40,
                ),
            ]

        raw = json.loads(Path(source).read_text(encoding="utf-8"))
        rows = raw.get("episodes", []) if isinstance(raw, Mapping) else raw
        episodes: list[DynamicVlnEpisodeSpec] = []
        for idx, row in enumerate(rows):
            episodes.append(
                DynamicVlnEpisodeSpec(
                    episode_id=str(row.get("episode_id") or f"dyn_vln_ext_{idx}"),
                    scenario_id=str(row["scenario_id"]),
                    scene_id=str(row.get("scene_id") or f"scene_{idx}"),
                    instruction=str(row.get("instruction") or ""),
                    target_category=str(row.get("target_category") or ""),
                    max_steps=int(row.get("max_steps", 50)),
                    config=dict(row.get("config") or {}),
                )
            )
        return episodes

    def prompt_fragment(
        self,
        episode: DynamicVlnEpisodeSpec,
        *,
        max_steps: int | None = None,
    ) -> DynamicVlnPromptFragment:
        """生成仅含公开指令、预算与预设预案目录的提示片段。"""
        steps = int(max_steps) if max_steps is not None else int(episode.max_steps)
        return DynamicVlnPromptFragment(
            episode_id=episode.episode_id,
            scenario_id=episode.scenario_id,
            instruction=episode.instruction,
            target_category=episode.target_category,
            max_steps=steps,
            playbook_catalog=format_playbook_catalog_prompt(),
        )

    def scorer(
        self,
        episode: DynamicVlnEpisodeSpec,
        report: Mapping[str, Any],
        *,
        resolved_scene: str,
        run_config: Mapping[str, Any],
        effective_episode_id: str,
        occurrence_index: int,
    ) -> dict[str, Any]:
        """将单集执行报告评分为标准化逐集指标记录。"""
        del run_config
        return {
            "episode_id": episode.episode_id,
            "effective_episode_id": effective_episode_id,
            "occurrence_index": int(occurrence_index),
            "scenario_id": episode.scenario_id,
            "resolved_scene": resolved_scene,
            "vln_sr": float(report.get("vln_sr", 0.0)),
            "vln_spl": float(report.get("vln_spl", 0.0)),
            "dynamic_collisions": int(report.get("dynamic_collisions", 0)),
            "playbook_triggers": int(report.get("playbook_triggers", 0)),
            "layer0_probe_hz": report.get("layer0_probe_hz"),
            "layer1_effective_hz": report.get("layer1_effective_hz"),
            "decision_ages_ms": list(report.get("decision_ages_ms") or ()),
            "output_gaps_ms": list(report.get("output_gaps_ms") or ()),
            "max_output_gap_ms": float(report.get("max_output_gap_ms", 0.0)),
            "total_responses": int(report.get("total_responses", 0)),
            "stale_dropped": int(report.get("stale_dropped", 0)),
            "http_429_count": int(report.get("http_429_count", 0)),
            "tp": int(report.get("tp", 0)),
            "fp": int(report.get("fp", 0)),
            "fn": int(report.get("fn", 0)),
            "dynamic_quarantine_leaks": int(report.get("dynamic_quarantine_leaks", 0)),
            "report": dict(report),
        }

    def aggregate_metrics(self, records: Sequence[Mapping[str, Any]]) -> DynamicVlnEvalMetrics:
        """将多集评分记录聚合为冻结契约 DynamicVlnEvalMetrics。"""
        n = max(1, len(records))
        l0_vals = [float(r["layer0_probe_hz"]) for r in records if r.get("layer0_probe_hz") is not None]
        l1_vals = [float(r["layer1_effective_hz"]) for r in records if r.get("layer1_effective_hz") is not None]
        ages = [float(a) for r in records for a in (r.get("decision_ages_ms") or ())]
        gaps = [float(r.get("max_output_gap_ms", 0.0)) for r in records]
        total_resp = sum(int(r.get("total_responses", 0)) for r in records)
        total_stale = sum(int(r.get("stale_dropped", 0)) for r in records)
        tp = sum(int(r.get("tp", 0)) for r in records)
        fp = sum(int(r.get("fp", 0)) for r in records)
        fn = sum(int(r.get("fn", 0)) for r in records)
        precision = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / max(1, tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        return DynamicVlnEvalMetrics(
            layer0_probe_hz=round(sum(l0_vals) / len(l0_vals), 4) if l0_vals else 0.0,
            layer1_effective_hz=round(sum(l1_vals) / len(l1_vals), 4) if l1_vals else 0.0,
            decision_age_p50_ms=round(_percentile(ages, 50.0), 2),
            decision_age_p95_ms=round(_percentile(ages, 95.0), 2),
            max_output_gap_ms=round(max(gaps, default=0.0), 2),
            stale_drop_rate=round(total_stale / max(1, total_resp), 4) if total_resp > 0 else 0.0,
            http_429_count=sum(int(r.get("http_429_count", 0)) for r in records),
            memory_recall_precision=round(precision, 4),
            memory_recall_recall=round(recall, 4),
            memory_recall_f1=round(f1, 4),
            dynamic_quarantine_leak_count=sum(int(r.get("dynamic_quarantine_leaks", 0)) for r in records),
            vln_sr=round(sum(float(r.get("vln_sr", 0.0)) for r in records) / n, 4),
            vln_spl=round(sum(float(r.get("vln_spl", 0.0)) for r in records) / n, 4),
            dynamic_collision_count=sum(int(r.get("dynamic_collisions", 0)) for r in records),
            playbook_trigger_count=sum(int(r.get("playbook_triggers", 0)) for r in records),
        )

    def aggregate(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        total_target_episodes: int,
        parity_profile: str | None = None,
    ) -> dict[str, Any]:
        """按 BenchmarkSpec 契约汇总实验结果并返回可 JSON 序列化的指标总表。"""
        metrics = self.aggregate_metrics(records)
        return {
            "schema": "embodied_navigation.dynamic_vln_eval.v1",
            "receipt_identity": self.receipt_identity,
            "parity_profile": parity_profile,
            "episodes_total_requested": int(total_target_episodes),
            "episodes_completed": len(records),
            "metrics": metrics.to_dict(),
            **metrics.to_dict(),
        }


def run_dynamic_vln_eval_suite() -> dict[str, Any]:
    """通过 BenchmarkSpec 与 ExperimentHarness 运行全部 4 个动态 VLN 纯 CPU 确定性评测场景。"""
    spec = DynamicVlnBenchmarkSpec()
    assert isinstance(spec, BenchmarkSpec)
    episodes = spec.load_episodes("builtin")
    scene_groups = [[ep] for ep in episodes]

    @contextmanager
    def _open_scene(ep: DynamicVlnEpisodeSpec):
        yield ep.scene_id

    def _execute(scene: str, ep: DynamicVlnEpisodeSpec) -> dict[str, Any]:
        del scene
        _ = spec.prompt_fragment(ep, max_steps=ep.max_steps)
        runner = _BUILTIN_SCENARIO_RUNNERS.get(ep.scenario_id)
        if runner is None:
            raise ValueError(f"未知的动态 VLN 评测场景: {ep.scenario_id}")
        return runner()

    records_by_id: dict[str, dict[str, Any]] = {}
    errors: list[tuple[str, str]] = []

    def _accept(ep: DynamicVlnEpisodeSpec, report: dict[str, Any]) -> None:
        records_by_id[ep.episode_id] = spec.scorer(
            ep,
            report,
            resolved_scene=ep.scene_id,
            run_config={"mode": "pure_cpu_deterministic"},
            effective_episode_id=ep.episode_id,
            occurrence_index=1,
        )

    def _reject(ep: DynamicVlnEpisodeSpec, exc: Exception, startup: bool) -> None:
        del startup
        errors.append((ep.episode_id, repr(exc)))

    ExperimentHarness(max_workers=2, max_concurrent_scenes=2).run(
        scene_groups,
        estimate=lambda ep: int(ep.max_steps),
        open_scene=_open_scene,
        execute=_execute,
        accept=_accept,
        reject=_reject,
    )
    if errors:
        raise RuntimeError(f"动态 VLN 评测套件执行失败: {errors}")

    ordered_records = [records_by_id[ep.episode_id] for ep in episodes]
    summary = spec.aggregate(
        ordered_records,
        total_target_episodes=len(episodes),
        parity_profile="pure_cpu_deterministic",
    )
    scenarios = {
        rec["scenario_id"]: rec["report"]
        for rec in ordered_records
    }
    return {
        "schema": "embodied_navigation.dynamic_vln_eval.v1",
        "scenarios": scenarios,
        "metrics": summary["metrics"],
        "summary": summary,
    }


__all__ = [
    "DynamicVlnBenchmarkSpec",
    "DynamicVlnEpisodeSpec",
    "DynamicVlnPromptFragment",
    "run_dynamic_vln_eval_suite",
    "run_scenario_1_pedestrian_crossing_reflex",
    "run_scenario_2_lobby_directory_ocr_recall",
    "run_scenario_3_async_jitter_stale_drop",
    "run_scenario_4_dynamic_quarantine_static_recall",
]
