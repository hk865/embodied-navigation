"""用于遮挡评测的已发布位姿快照与观测局部几何证据。"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from embodied_navigation.common.geometry import transform_points
from .core import validate_rigid_pose


@dataclass(frozen=True)
class CandidateOcclusionInput:
    """查询 Top-K 检索列表中的单个候选条目。"""

    candidate_id: str
    instance_id: str
    target_xyz_w: tuple[float, float, float]
    patch_score: float
    gt_visible: bool
    target_entity_id: str | None = None
    surface_points_w: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True)
class OcclusionPairSample:
    """单个冻结因果前缀 ``(query, viewpoint)`` 评测样本对。"""

    sample_id: str
    query_timestamp_ns: int
    viewpoint_origin_w: tuple[float, float, float]
    gt_instance_id: str
    candidates: tuple[CandidateOcclusionInput, ...]
    as_of_ns: int | None = None
    scene_id: str = ""
    query_id: str = ""
    viewpoint_id: str = ""
    snapshot_id: str = ""


def _frozen_array(value, dtype=np.float64):
    array = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=dtype).reshape(array.shape)


def _clock(value):
    if type(value) is not int or value < 0:
        raise ValueError("timestamps must be nonnegative integer nanoseconds")
    return value


def _points(value):
    points = np.asarray(value, dtype=np.float64)
    if points.size == 0:
        return _frozen_array(np.empty((0, 3)))
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("local geometry requires xyz triples")
    if not np.isfinite(points).all():
        raise ValueError("local geometry must be finite")
    return _frozen_array(points)


@dataclass(frozen=True)
class LocalObservation:
    timestamp_ns: int
    available_ns: int
    submap_id: str
    points: np.ndarray
    depth: np.ndarray | None
    hfov_deg: float
    camera_height_m: float


@dataclass(frozen=True)
class PoseSnapshot:
    published_ns: int
    poses: Mapping[str, np.ndarray]


@dataclass(frozen=True)
class FrozenScene:
    held_out: bool
    observations: Mapping[str, LocalObservation]
    snapshots: Mapping[str, PoseSnapshot]

    def prefix(self, snapshot_id, cutoff):
        snapshot = self.snapshots[snapshot_id]
        if snapshot.published_ns > cutoff:
            raise ValueError("pose snapshot was published after as_of_ns")
        return {
            oid: (self.observations[oid], pose) for oid, pose in snapshot.poses.items()
            if self.observations[oid].available_ns <= cutoff
        }


def _observation(oid, record):
    stamp, available = _clock(record["timestamp_ns"]), _clock(record["available_ns"])
    if available < stamp:
        raise ValueError("observation availability precedes capture")
    depth = None
    hfov, height = 90.0, 0.88
    if "depth_view" in record:
        view = record["depth_view"]
        cal = record["calibration"]
        if (view["observation_id"] != oid or view["timestamp_ns"] != stamp
                or view["calibration_id"] != cal["calibration_id"] or "T_world_body" in view):
            raise ValueError("depth source, capture time, calibration or pose mismatch")
        # 轴向（+body X）米制深度、正方形像素且相机与机体坐标系对齐。
        if cal["model"] != "body_forward_axial_depth_m":
            raise ValueError("unsupported depth calibration model")
        hfov, height = float(cal["hfov_deg"]), float(cal["camera_height_m"])
        depth = _frozen_array(view["depth_m"], np.float32)
        if (not 0 < hfov < 180 or not np.isfinite(height)
                or depth.shape != (cal["height"], cal["width"]) or min(depth.shape) < 2):
            raise ValueError("depth does not match source calibration")
    return LocalObservation(stamp, available, record["submap_id"],
                            _points(record["points_local"]), depth, hfov, height)


def load_frozen_scenes(raw: Mapping[str, Any]) -> Mapping[str, FrozenScene]:
    scenes = {}
    for scene_id, scene in raw.items():
        obs = {oid: _observation(oid, record) for oid, record in scene["observations"].items()}
        snapshots = {}
        for sid, record in scene["pose_snapshots"].items():
            poses = {oid: _frozen_array(validate_rigid_pose(np.asarray(matrix, dtype=float)))
                     for oid, matrix in record["obs_poses_world"].items()}
            if poses.keys() - obs.keys():
                raise ValueError("snapshot references an unknown observation")
            if any(record["published_ns"] < obs[oid].timestamp_ns for oid in poses):
                raise ValueError("pose snapshot publication precedes observation capture")
            snapshots[sid] = PoseSnapshot(_clock(record["published_ns"]), MappingProxyType(poses))
        if scene["split"] not in ("held_out", "development", "smoke"):
            raise ValueError("unknown scene split")
        scenes[scene_id] = FrozenScene(scene["split"] == "held_out", MappingProxyType(obs),
                                       MappingProxyType(snapshots))
    return MappingProxyType(scenes)


def resolve_local_sample(sample, scene):

    for key in ("scene_id", "query_id", "viewpoint_observation_id"):
        if not isinstance(sample[key], str) or not sample[key].strip():
            raise ValueError(f"missing pair identity {key}")
    cutoff = _clock(sample["as_of_ns"])
    query_time = _clock(sample["query_timestamp_ns"])
    if cutoff > query_time:
        raise ValueError("as_of_ns exceeds query_timestamp_ns")
    snapshot_id = sample["pose_snapshot_id"]
    prefix = scene.prefix(snapshot_id, cutoff)
    viewpoint_id = sample["viewpoint_observation_id"]
    if viewpoint_id not in prefix:
        raise ValueError("viewpoint unavailable in frozen prefix")
    origin = transform_points(prefix[viewpoint_id][1], _points([sample["viewpoint_origin_local"]]))[0]
    candidates = []
    for candidate in sample["candidates"]:
        oid = candidate["source_observation_id"]
        if oid not in scene.observations:
            raise ValueError("unknown candidate source")
        geom_time = _clock(candidate["geometry_available_ns"])
        feature_time = _clock(candidate["feature_available_ns"])
        if min(geom_time, feature_time) < scene.observations[oid].available_ns:
            raise ValueError("candidate availability precedes source")
        if oid not in prefix or max(geom_time, feature_time) > cutoff:
            continue
        local = _points(candidate["target_surface_points_local"])
        if len(np.unique(local, axis=0)) != len(local) or len(local) < 2:
            raise ValueError("target requires distinct local surface samples")
        targets = transform_points(prefix[oid][1], local)
        score = float(candidate["patch_score"])
        if not np.isfinite(score) or not isinstance(candidate["gt_visible"], bool):
            raise ValueError("invalid candidate score or visibility label")
        candidates.append(CandidateOcclusionInput(candidate["candidate_id"], candidate["instance_id"],
                          tuple(targets[0]), score, candidate["gt_visible"],
                          surface_points_w=tuple(map(tuple, targets))))
    return OcclusionPairSample(sample["sample_id"], query_time, tuple(origin), sample["gt_instance_id"],
                               tuple(candidates), cutoff, sample["scene_id"], sample["query_id"],
                               viewpoint_id, snapshot_id)


@dataclass(frozen=True)
class FrozenBenchmark:
    scenes: Mapping[str, FrozenScene]
    samples: tuple

    @classmethod
    def load(cls, raw):
        scenes = load_frozen_scenes(raw["scenes"])
        samples = tuple(resolve_local_sample(s, scenes[s["scene_id"]]) for s in raw["samples"])
        return cls(scenes, samples)
