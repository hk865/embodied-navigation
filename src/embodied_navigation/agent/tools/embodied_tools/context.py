"""Shared context and candidate formatting helpers for embodied agent tools."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from embodied_navigation.agent.runtime import ImageAttachment
from embodied_navigation.agent.tools.observation_views import (
    ObservationFrameStore,
    render_map_attachments,
    render_surround_images,
    update_surround_occupancy,
)


def format_agent_candidates(candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Format spatial memory/frontier candidates into compact tool-response dicts."""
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


@dataclass
class _ToolContext:
    """Mutable per-episode wiring and configuration shared across tool handlers."""

    daemon: Any
    active_target_getter: Callable[[], str]
    step_goal_fn: Callable[[Sequence[float]], dict[str, Any]]
    step_primitives_fn: Callable[[str, int], dict[str, Any]]
    step_stairs_fn: Callable[[str, Sequence[float] | None], dict[str, Any]] | None
    record_zone_annotation_fn: Callable[[str, str], None] | None
    out_root: Path
    frames_dir: Path
    surround_norm: str
    map_feed_norm: str
    approach_norm: str
    cam_hfov_deg: float
    turn_step_val: float
    frame_store: ObservationFrameStore | None = None
    obs_seq: int = 0

    def next_seq(self) -> int:
        self.obs_seq += 1
        return self.obs_seq

    def sync_surround_occ(self, obs: Any = None) -> Any:
        if self.surround_norm == "none":
            return obs
        cur_obs = obs if obs is not None else self.daemon.sim.get_sensor_observations()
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
            cur_obs = self.daemon.sim.get_sensor_observations()
        sensor_poses = None
        if self.frame_store is not None:
            from embodied_navigation.agent.tools.capture_observation import capture_sensor_poses
            sensor_poses = capture_sensor_poses(self.daemon.sim)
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

    def resolve_contained_path(self, raw_path: Any) -> Path | None:
        if not raw_path:
            return None
        try:
            resolved = Path(raw_path).resolve()
            resolved.relative_to(self.out_root)
        except (OSError, ValueError):
            return None
        return resolved if resolved.is_file() else None
