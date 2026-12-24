"""在同一因果切片上构建可丢弃的空间、检索、轨迹与离线视图。"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from math import floor, isfinite
from typing import Protocol

import numpy as np

from .events import (
    EntityObservationEvent, MemoryEvent, ObservationEvent, StateTransitionEvent,
    SubmapPoseEvent, TopologyEdgeEvent, available_ns,
)


class MemoryView(Protocol):
    def apply(self, events: Iterable[MemoryEvent]) -> None: ...

    def on_pose_revision(self, rev: int, poses: Mapping[str, SubmapPoseEvent]) -> None: ...


class EventView:
    """无世界几何的索引只需记录已应用的位姿版本。"""

    pose_revision = 0

    def on_pose_revision(self, rev, poses):
        self.pose_revision = rev


class FourDTrackView(EventView):
    def __init__(self):
        self._history = defaultdict(list)

    def apply(self, events):
        for event in events:
            if isinstance(event, (EntityObservationEvent, StateTransitionEvent)):
                self._history[event.entity_id].append(event)

    def entity_ids(self):
        return tuple(self._history)

    def history(self, entity_id):
        return tuple(sorted(self._history.get(entity_id, ()), key=available_ns))


class StopVerificationView(EventView):
    def __init__(self):
        self._states = {}

    def apply(self, events):
        for event in events:
            if isinstance(event, StateTransitionEvent):
                self.record(event.entity_id, event.kind, event.status, (event.ts_ns, 1))
                if event.kind in {"identity_swap", "ray_clear"}:
                    self.record(event.entity_id, "existence", event.status, (event.ts_ns, 1))
                if event.kind == "identity_swap":
                    self.record(event.entity_id, "belief", "refuted", (event.ts_ns, 0))

    def record(self, entity_id, kind, status, order):
        key = entity_id, kind
        previous = self._states.get(key)
        if previous is None or previous[0] <= order:
            self._states[key] = order, status

    def status(self, entity_id, kind="belief"):
        item = self._states.get((entity_id, kind))
        return None if item is None else item[1]


def is_positive_observation(event):
    hint = event.kinematics_hint or {}
    return hint.get("existence_status", "observed") in ("observed", "present_measured")


def is_dynamic_or_quarantined_event(event) -> bool:
    """判断事件是否带有动态代理（``dynamic_agent``）或静态隔离标记。"""
    if isinstance(event, EntityObservationEvent):
        hint = event.kinematics_hint or {}
        track = hint.get("track")
        movable = hint.get("movable_class") or (
            track.get("movable_class") if isinstance(track, Mapping) else None
        )
        if movable == "dynamic_agent":
            return True
        if hint.get("quarantined_dynamic") or hint.get("quarantine_from_static_memory"):
            return True
    elif isinstance(event, StateTransitionEvent):
        flags = event.evidence_flags
        if isinstance(flags, Mapping):
            if flags.get("movable_class") == "dynamic_agent":
                return True
            if flags.get("quarantined_dynamic") or flags.get("quarantine_from_static_memory"):
                return True
        if event.status == "quarantined_dynamic":
            return True
    return False


class RetrievalIndexView(FourDTrackView):
    def __init__(self, *, quarantined_entities: Iterable[str] = ()):
        super().__init__()
        self._labels = defaultdict(dict)
        self._beliefs = StopVerificationView()
        self._closed_at = {}
        self._quarantined = set(quarantined_entities)

    def quarantine_entity(self, entity_id: str) -> None:
        """将指定实体加入静态检索视图隔离集。"""
        self._quarantined.add(str(entity_id))

    def is_quarantined(self, entity_id: str) -> bool:
        """判断指定实体是否处于静态检索隔离集中。"""
        return str(entity_id) in self._quarantined

    def apply(self, events):
        for event in events:
            super().apply((event,))
            if is_dynamic_or_quarantined_event(event):
                self._quarantined.add(event.entity_id)
                if isinstance(event, StateTransitionEvent):
                    self._beliefs.apply((event,))
                continue
            if isinstance(event, StateTransitionEvent):
                self._beliefs.apply((event,))
                if event.kind in {"identity_swap", "ray_clear"}:
                    self._closed_at[event.entity_id] = max(self._closed_at.get(event.entity_id, -1), event.ts_ns)
            elif isinstance(event, EntityObservationEvent) and is_positive_observation(event):
                self._labels[event.label.strip().casefold()][event.event_id] = event

    def search(self, label):
        candidates = self._labels.get(label.strip().casefold(), {}).values()
        return tuple(sorted(
            (event for event in candidates
             if event.entity_id not in self._quarantined
             and self._beliefs.status(event.entity_id) != "refuted"
             and event.ts_ns > self._closed_at.get(event.entity_id, -1)),
            key=lambda event: (-event.score, event.event_id),
        ))


class TopologyRegionView(EventView):
    def __init__(self):
        self._latest = {}
        self._neighbors = defaultdict(dict)

    def apply(self, events):
        for edge in events:
            if not isinstance(edge, TopologyEdgeEvent):
                continue
            key = edge.kind, edge.payload.get("edge_id", edge.event_id)
            previous = self._latest.get(key)
            if previous is not None:
                if (previous.ts_ns, previous.pose_revision) > (edge.ts_ns, edge.pose_revision):
                    continue
                for endpoint in (previous.src_id, previous.dst_id):
                    self._neighbors[endpoint].pop(key, None)
            self._latest[key] = edge
            if edge.payload.get("active", True):
                for endpoint in (edge.src_id, edge.dst_id):
                    self._neighbors[endpoint][key] = edge

    def active_edges(self):
        return tuple(edge for edge in self._latest.values() if edge.payload.get("active", True))

    def edges(self, region_id):
        return tuple(self._neighbors.get(region_id, {}).values())


class OfflineMeshReconView(EventView):
    """保留局部几何和媒体引用，仅在导出指定观测时投影到世界系。"""

    def __init__(self):
        self._observations = {}
        self._poses = {}

    def apply(self, events):
        for event in events:
            if isinstance(event, ObservationEvent):
                self._observations[event.observation_id] = event

    def on_pose_revision(self, rev, poses):
        super().on_pose_revision(rev, poses)
        self._poses.update(poses)

    def observations(self):
        return tuple(self._observations.values())

    def world_pose(self, observation_id):
        obs = self._observations.get(observation_id)
        pose = self._poses.get(obs.submap_id) if obs is not None else None
        return None if pose is None else pose.T_world_submap @ obs.T_submap_obs

    def world_points(self, observation_id, local_points):
        pose = self.world_pose(observation_id)
        if pose is None:
            return None
        return np.asarray(local_points) @ pose[:3, :3].T + pose[:3, 3]


class OccupancyGridView(OfflineMeshReconView):
    """将最新实测实体中心落入水平占用栅格，已清空或换位的实体退出栅格。"""

    def __init__(self, resolution_m=0.1):
        super().__init__()
        if not isfinite(resolution_m) or resolution_m <= 0:
            raise ValueError("resolution_m must be finite and positive")
        self.resolution_m = resolution_m
        self._latest = {}

    def apply(self, events):
        for event in events:
            super().apply((event,))
            if isinstance(event, EntityObservationEvent) and is_positive_observation(event):
                sample = event
            elif isinstance(event, StateTransitionEvent) and (
                event.kind in {"identity_swap", "ray_clear"} or event.status == "observed_empty_at_old_pose"
            ):
                sample = None
            else:
                continue
            ts = event.ts_ns, sample is None, available_ns(event)
            previous = self._latest.get(event.entity_id)
            if previous is None or previous[0] <= ts:
                self._latest[event.entity_id] = ts, sample

    def occupied_cells(self):
        cells = set()
        for _, event in self._latest.values():
            if event is not None:
                point = self.world_points(event.observation_id, event.local_center_xyz)
                if point is not None:
                    cells.add(tuple(floor(axis / self.resolution_m) for axis in point[:2]))
        return frozenset(cells)
