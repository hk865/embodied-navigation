"""具身 Agent 工具共享上下文与候选点格式化辅助模块。"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Collection, Sequence

from embodied_navigation.agent.contracts.fast_harness import (
    ExternalQueryPort,
    MemoryAnchorRecord,
    OcrBackend,
)
from embodied_navigation.agent.contracts.world import MemoryWorldPort, LocomotionActuatorPort, WaypointActuator
from embodied_navigation.agent.runtime import ImageAttachment
from embodied_navigation.agent.tools.observation_views import (
    ObservationFrameStore,
    render_map_attachments,
    render_surround_images,
    update_surround_occupancy,
)


def format_agent_candidates(candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """将空间记忆与前沿候选点格式化为紧凑的工具返回字典。"""
    compact: list[dict[str, Any]] = []
    for c in list(candidates)[:12]:
        if not isinstance(c, dict) or not c.get("id"):
            continue
        row: dict[str, Any] = {
            "id": c["id"],
            "kind": c.get("kind"),
            "xy": c.get("xy"),
            "z": c.get("z"),
            "dist_m": c.get("dist_m"),
        }
        if c.get("label"):
            row["label"] = c["label"]
        if c.get("object_id"):
            row["object_id"] = c["object_id"]
        if c.get("description"):
            row["description"] = c["description"]
        if c.get("observation_count") is not None:
            row["obs"] = c["observation_count"]
        if c.get("blacklisted"):
            row["blacklisted"] = True
        compact.append(row)
    return compact


_format_agent_candidates = format_agent_candidates


_CONTEXT_INIT = {"kw_only": True} if sys.version_info >= (3, 10) else {"init": False}


@dataclass(**_CONTEXT_INIT)
class MemoryToolContext:
    """跨执行平台共用的记忆检索、视觉与证据上下文。"""

    daemon: MemoryWorldPort
    active_target_getter: Callable[[], str]
    out_root: Path
    frames_dir: Path
    map_feed_norm: str = "global_only"
    approach_norm: str = "standard"
    cam_hfov_deg: float = 90.0
    record_zone_annotation_fn: Callable[[str, str], None] | None = None
    obs_seq: int = 0
    ocr_backend: OcrBackend | None = None
    external_query_port: ExternalQueryPort | None = None
    anchor_query_fn: Callable[..., list[dict[str, Any]]] | None = None
    record_anchor_fn: Callable[[MemoryAnchorRecord], Any] | None = None
    max_external_queries: int = 3
    external_queries_used: int = 0
    curation_ledger: Any | None = None

    if sys.version_info < (3, 10):
        def __init__(
            self, *, daemon, active_target_getter, out_root, frames_dir,
            map_feed_norm=map_feed_norm, approach_norm=approach_norm, cam_hfov_deg=cam_hfov_deg,
            record_zone_annotation_fn=record_zone_annotation_fn, obs_seq=obs_seq,
            ocr_backend=ocr_backend, external_query_port=external_query_port,
            anchor_query_fn=anchor_query_fn, record_anchor_fn=record_anchor_fn,
            max_external_queries=max_external_queries, external_queries_used=external_queries_used,
            curation_ledger=curation_ledger,
        ):
            self.daemon = daemon
            self.active_target_getter = active_target_getter
            self.out_root = out_root
            self.frames_dir = frames_dir
            self.map_feed_norm = map_feed_norm
            self.approach_norm = approach_norm
            self.cam_hfov_deg = cam_hfov_deg
            self.record_zone_annotation_fn = record_zone_annotation_fn
            self.obs_seq = obs_seq
            self.ocr_backend = ocr_backend
            self.external_query_port = external_query_port
            self.anchor_query_fn = anchor_query_fn
            self.record_anchor_fn = record_anchor_fn
            self.max_external_queries = max_external_queries
            self.external_queries_used = external_queries_used
            self.curation_ledger = curation_ledger

    @property
    def world(self) -> MemoryWorldPort:
        """提供与契约一致的只读世界端口别名。"""
        return self.daemon

    def next_seq(self) -> int:
        self.obs_seq += 1
        return self.obs_seq

    def resolve_contained_path(self, raw_path: Any) -> Path | None:
        if not raw_path:
            return None
        try:
            resolved = Path(raw_path).resolve()
            resolved.relative_to(self.out_root)
        except (OSError, ValueError):
            return None
        return resolved if resolved.is_file() else None


@dataclass(**_CONTEXT_INIT)
class ToolContext(MemoryToolContext):
    """在同一记忆上下文上提供运动和动作后图像采集。"""

    step_goal_fn: Callable[[Sequence[float]], dict[str, Any]]
    step_primitives_fn: Callable[[str, int], dict[str, Any]]
    step_stairs_fn: Callable[[str, Sequence[float] | None], dict[str, Any]] | None
    surround_norm: str
    turn_step_val: float
    prior_object_ids: Collection[str] = ()
    enable_pixel_goal: bool = True
    frame_store: ObservationFrameStore | None = None

    if sys.version_info < (3, 10):
        def __init__(
            self, *, step_goal_fn, step_primitives_fn, step_stairs_fn, surround_norm,
            turn_step_val, frame_store=frame_store, prior_object_ids=prior_object_ids,
            enable_pixel_goal=enable_pixel_goal, **memory_fields,
        ):
            super().__init__(**memory_fields)
            self.step_goal_fn = step_goal_fn
            self.step_primitives_fn = step_primitives_fn
            self.step_stairs_fn = step_stairs_fn
            self.surround_norm = surround_norm
            self.turn_step_val = turn_step_val
            self.prior_object_ids = prior_object_ids
            self.enable_pixel_goal = enable_pixel_goal
            self.frame_store = frame_store
            self.__post_init__()

    def __post_init__(self) -> None:
        self.actuator: LocomotionActuatorPort = WaypointActuator(self.step_goal_fn)

    def sync_surround_occ(self, obs: Any = None) -> Any:
        if self.surround_norm == "none":
            return obs
        cur_obs = obs if obs is not None else self.daemon.read_observation()
        if getattr(self.daemon, "ingest_views", "front") != "surround4":
            update_surround_occupancy(self.daemon, cur_obs)
        return cur_obs

    def obs_images(
        self,
        include_floorplan: bool,
        target_label: str,
        *,
        include_local_map: bool = False,
        force_floorplan: bool = False,
        obs: Any = None,
    ) -> tuple[ImageAttachment, ...]:
        seq = self.next_seq()
        cur_obs = obs
        if cur_obs is None and (self.frame_store is not None or self.surround_norm != "none"):
            cur_obs = self.daemon.read_observation()
        sensor_poses = None
        if self.frame_store is not None:
            sensor_poses = self.daemon.sensor_poses()
        imgs = render_surround_images(
            obs=cur_obs,
            frames_dir=self.frames_dir,
            seq=seq,
            surround_mode=self.surround_norm,
            front_vis_path=self.daemon.current_vis_rgb_path,
            front_raw_path=self.daemon.current_raw_rgb_path,
            prefix="tool",
            frame_store=self.frame_store,
            robot_pose=self.daemon.agent_pose()[:2],
            keyframe_id=self.daemon.current_kf_id,
            sensor_poses=sensor_poses,
        )
        imgs.extend(
            render_map_attachments(
                self.daemon,
                target_label,
                frames_dir=self.frames_dir,
                seq=seq,
                map_feed_mode=self.map_feed_norm,
                include_floorplan=include_floorplan,
                include_local_map=include_local_map,
                force_floorplan=force_floorplan,
                prefix="tool",
            )
        )
        return tuple(imgs)
