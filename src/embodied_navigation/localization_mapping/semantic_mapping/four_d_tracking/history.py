"""在统一事件日志与四维跟踪的历史查询接口间转换。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..memory_ir import EntityObservationEvent, FourDTrackView, StateTransitionEvent
from .types import FourDStateEntry


def track_hint(entry: FourDStateEntry) -> dict:
    """补充实体测量未直接表达的关联、局部刚体姿态和运动学证据。"""
    return {
        "pose_revision": entry.pose_revision,
        "track": {
            "entry_id": entry.entry_id,
            "pose_revision": entry.pose_revision,
            "submap_id": entry.submap_id,
            "track_id": entry.track_id,
            "movable_class": entry.movable_class,
            "current_motion_evidence": entry.current_motion_evidence,
            "last_existence_evidence": entry.last_existence_evidence,
            "T_submap_obj": entry.T_submap_obj,
            "velocity_xyz_mps": entry.velocity_xyz_mps,
            "swapped_with_instance_id": entry.swapped_with_instance_id,
            "ambiguity_candidate_ids": entry.ambiguity_candidate_ids,
            "background_shift_xyz": entry.background_shift_xyz,
            "event_kind": entry.event_kind,
            "points_local": entry.points_local,
        },
    }


def track_transition(entry: FourDStateEntry, previous: FourDStateEntry | None = None):
    """记录存在状态及其依据；未产生新测量时引用前一条局部几何。"""
    status = entry.last_existence_evidence
    kind = {"observed_empty_at_old_pose": "ray_clear", "identity_swapped": "identity_swap"}.get(
        status, "existence"
    )
    flags = {"pose_revision": entry.pose_revision, "observation_id": entry.observation_id}
    if previous is not None:
        flags.update(
            previous_track_entry=previous.entry_id,
            current_motion_evidence=entry.current_motion_evidence,
            velocity_xyz_mps=entry.velocity_xyz_mps,
            confidence=entry.confidence,
            background_shift_xyz=entry.background_shift_xyz,
            ambiguity_candidate_ids=entry.ambiguity_candidate_ids,
        )
    return StateTransitionEvent(
        event_id=f"track:{entry.entry_id}", entity_id=entry.instance_id,
        ts_ns=entry.system_learned_ns, kind=kind, status=status,
        evidence_flags=flags, note=entry.event_kind,
    )


def track_entries(view: FourDTrackView, entity_id: str, pose_revision: int | None):
    """从同一因果切片还原测量与迁移；几何仅在实测帧中存储一份。"""
    entries = {}
    for event in view.history(entity_id):
        if isinstance(event, EntityObservationEvent):
            hint = event.kinematics_hint.get("track") if event.kinematics_hint else None
            if not hint or (pose_revision is not None and hint["pose_revision"] > pose_revision):
                continue
            payload = dict(hint)
            for key in ("T_submap_obj", "points_local"):
                if payload.get(key) is not None:
                    payload[key] = np.asarray(payload[key], dtype=np.float64)
            entry = FourDStateEntry(
                instance_id=event.entity_id, observation_id=event.observation_id,
                observation_time_ns=event.ts_ns, system_learned_ns=event.learned_ns,
                local_center_xyz=event.local_center_xyz, extent_xyz=event.local_extent_xyz,
                label=event.label, confidence=event.score, appearance_key=event.appearance_ref,
                **payload,
            )
        else:
            flags = event.evidence_flags
            if not flags or "previous_track_entry" not in flags:
                continue
            previous = entries.get(flags["previous_track_entry"])
            if previous is None or (pose_revision is not None and flags["pose_revision"] > pose_revision):
                continue
            entry = replace(
                previous, entry_id=event.event_id.removeprefix("track:"),
                observation_time_ns=event.ts_ns, system_learned_ns=event.ts_ns,
                pose_revision=flags["pose_revision"], last_existence_evidence=event.status,
                current_motion_evidence=flags["current_motion_evidence"],
                confidence=flags["confidence"], velocity_xyz_mps=flags["velocity_xyz_mps"],
                background_shift_xyz=flags["background_shift_xyz"],
                ambiguity_candidate_ids=flags["ambiguity_candidate_ids"],
                swapped_with_instance_id=None, points_local=None, event_kind=event.note,
            )
        entries[entry.entry_id] = entry
    return sorted(entries.values(), key=lambda e: (e.observation_time_ns, e.system_learned_ns, e.entry_id))


def handoff_entry(event, measurements):
    """沿用地图实例与存在段，逐出只证实旧位已空，速度仍待跟踪测量。"""
    obj = event.payload
    poses = [measurements[key] for key in event.source_event_ids if key in measurements]
    positive = max(poses, key=lambda m: (m.evidence.observed_ns, m.evidence.event_id))
    semantics = tuple(obj["semantic_p"])
    label, score = max(semantics, key=lambda item: item[1], default=("unknown", 0.0))
    pose = np.asarray(obj["T_K_object"], dtype=np.float64)
    return FourDStateEntry(
        entry_id=event.event_id, instance_id=event.target_id, observation_id=positive.evidence.observation_id,
        observation_time_ns=obj["last_positive_ns"], system_learned_ns=event.learned_ns,
        pose_revision=event.basis_pose_revision, submap_id=obj["anchor_id"], track_id=obj.get("track_ref"),
        label=label, movable_class="unknown", current_motion_evidence="unknown",
        last_existence_evidence="observed_empty_at_old_pose", local_center_xyz=tuple(pose[:3, 3]),
        extent_xyz=tuple(2 * a for a in obj["half_axes_m"]), T_submap_obj=pose,
        velocity_xyz_mps=(0.0, 0.0, 0.0), confidence=score, event_kind="map_handoff",
    )
