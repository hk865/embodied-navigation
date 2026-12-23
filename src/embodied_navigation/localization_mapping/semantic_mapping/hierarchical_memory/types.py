"""Shared constants, pure helpers, and dataclasses for hierarchical memory."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping.anchor_contracts import (
    VALID_ANCHOR_KINDS,
)
from embodied_navigation.localization_mapping.semantic_mapping.scene_graph.models import (
    normalize_producer,
)

MEMORY_SCHEMA = "embodied_navigation.hierarchical_memory.v1"

FAILURE_OUTCOMES = frozenset(
    {"failed", "rejected", "timeout", "cancelled", "stuck", "dropped", "expired"}
)
GEOGRAPHIC_FAILURE_OUTCOMES = frozenset(
    {"failed", "timeout", "stuck", "dropped", "expired"}
)
GEOGRAPHIC_FAILURE_ACTIONS = frozenset(
    {"goto", "waypoint", "goto_candidate", "goto_xyz", "maneuver"}
)
NON_GEO_REJECTION_REASONS = frozenset(
    {
        "stale_action_epoch",
        "duplicate_or_stale_sequence",
        "run_id_mismatch",
        "pose_source_mismatch",
        "invalid_ttl",
        "unsupported_action",
        "run_terminal",
        "target_label_mismatch",
        "no_matching_target_in_memory",
        "unverified_self_reported_evidence",
        "target_evidence_stale",
        "different_floor_z_mismatch",
        "target_beyond_stop_radius",
        "requires_current_frame_visual_confirmation",
    }
)


SUPPORT_SURFACE_KEYWORDS = frozenset(
    {
        "table",
        "desk",
        "counter",
        "countertop",
        "nightstand",
        "shelf",
        "shelves",
        "dresser",
        "cabinet",
        "couch",
        "sofa",
        "bed",
        "bench",
        "island",
        "vanity",
        "sink",
        "mantel",
        "windowsill",
        "stand",
    }
)


def _normalize_embedding(vec: Sequence[float] | None) -> tuple[float, ...] | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return None
    return tuple(float(v) for v in (arr / norm))


def _cosine_similarity(
    a: Sequence[float] | None, b: Sequence[float] | None
) -> float | None:
    if a is None or b is None or len(a) != len(b) or len(a) == 0:
        return None
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-12 or nb <= 1e-12:
        return None
    return float(np.dot(va, vb) / (na * nb))


def _finite_xyz(values: Sequence[float], name: str = "xyz") -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 3-vector")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _tokenize_list(text: str | None) -> list[str]:
    if not text:
        return []
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in str(text))
    return [tok for tok in cleaned.split() if tok]


def _tokenize(text: str | None) -> set[str]:
    return set(_tokenize_list(text))


def _is_contiguous_token_subsequence(short: Sequence[str], long: Sequence[str]) -> bool:
    if not short or len(short) > len(long):
        return False
    n = len(short)
    for idx in range(len(long) - n + 1):
        if tuple(long[idx : idx + n]) == tuple(short):
            return True
    return False


_RETRIEVAL_STOPWORDS = frozenset(
    'a an the find locate look search for go navigate to of in on at near next '
    'with by from please me that is it which and'.split()
)

_RETRIEVAL_ALIASES = {
    'water heater': 'boiler',
    'sofa': 'couch',
    'pillow': 'cushion',
    'carpet': 'rug',
    'television': 'tv',
    'refrigerator': 'fridge',
    'bedside table': 'nightstand',
    'armchair': 'chair',
    'trash can': 'bin',
    'garbage can': 'bin',
    'garbage': 'bin',
    'basin': 'sink',
}


def _retrieval_tokens(text: str | None) -> list[str]:
    words = _tokenize_list(text)
    result: list[str] = []
    index = 0
    while index < len(words):
        word = words[index]
        index += 1
        if index < len(words):
            phrase = f'{word} {words[index]}'
            if phrase in _RETRIEVAL_ALIASES:
                result.append(_RETRIEVAL_ALIASES[phrase])
                index += 1
                continue
        if word not in _RETRIEVAL_STOPWORDS:
            result.append(_RETRIEVAL_ALIASES.get(word, word))
    return result


def _label_match_score(query: str | None, candidate_label: str) -> float:
    """Return semantic match specificity (>0 if matched, 0.0 if unrelated).

    Uses whole-token matching so partial character substrings (e.g. 'board' vs
    'cardboard') never produce false matches.
    """
    if not query:
        return 1.0
    q_list = _retrieval_tokens(query)
    c_list = _retrieval_tokens(candidate_label)
    if not q_list or not c_list:
        return 0.0
    if q_list == c_list:
        return 100.0
    if _is_contiguous_token_subsequence(q_list, c_list) or _is_contiguous_token_subsequence(
        c_list, q_list
    ):
        return 50.0 + 10.0 * (min(len(q_list), len(c_list)) / max(len(q_list), len(c_list)))
    q_toks = set(q_list)
    c_toks = set(c_list)
    overlap = len(q_toks & c_toks)
    if overlap == 0:
        return 0.0
    recall = overlap / len(q_toks)
    jaccard = overlap / len(q_toks | c_toks)
    return 20.0 * recall + 10.0 * jaccard


def _label_strict_match(
    target_label: str | None,
    candidate_label: str,
    allowed_aliases: Sequence[str] = (),
) -> bool:
    """Strict whole-token target acceptance matcher for STOP verification."""
    if not target_label:
        return False
    c_list = _tokenize_list(candidate_label)
    if not c_list:
        return False
    c_set = set(c_list)
    references = [target_label, *allowed_aliases]
    for ref in references:
        r_list = _tokenize_list(ref)
        if not r_list:
            continue
        if r_list == c_list:
            return True
        if set(r_list).issubset(c_set):
            return True
    return False


tokenize_list = _tokenize_list
tokenize = _tokenize
label_match_score = _label_match_score
label_strict_match = _label_strict_match


def _xy_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


@dataclass
class AttemptRecord:
    """One navigation or STOP attempt recorded in the episode ledger."""

    attempt_id: str
    action: str
    goal_xyz: tuple[float, float, float]
    outcome: str
    reason: str = ""
    floor_id: str | None = None
    room_id: str | None = None
    keyframe_id: str | None = None
    map_revision: int = 0
    wall_s: float = 0.0
    radius_m: float = 0.65
    stale: bool = False
    anchor_local_xyz: tuple[float, float, float] | None = None
    recorded_goal_xyz: tuple[float, float, float] | None = None
    blocks_location: bool | None = None

    def __post_init__(self) -> None:
        if self.recorded_goal_xyz is None:
            self.recorded_goal_xyz = self.goal_xyz
        if self.blocks_location is None:
            if self.action not in GEOGRAPHIC_FAILURE_ACTIONS:
                self.blocks_location = False
            elif self.outcome in GEOGRAPHIC_FAILURE_OUTCOMES:
                self.blocks_location = True
            elif self.outcome == "rejected":
                self.blocks_location = self.reason not in NON_GEO_REJECTION_REASONS
            else:
                self.blocks_location = False

    @property
    def is_failure(self) -> bool:
        return self.outcome in FAILURE_OUTCOMES

    @property
    def is_geographic_failure(self) -> bool:
        return bool(self.blocks_location)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "attempt_id": self.attempt_id,
            "action": self.action,
            "goal_xyz": [round(v, 3) for v in self.goal_xyz],
            "outcome": self.outcome,
            "reason": self.reason,
            "floor_id": self.floor_id,
            "room_id": self.room_id,
            "keyframe_id": self.keyframe_id,
            "map_revision": self.map_revision,
            "wall_s": round(self.wall_s, 3),
            "radius_m": round(self.radius_m, 3),
            "stale": self.stale,
            "blocks_location": self.is_geographic_failure,
        }
        if self.anchor_local_xyz is not None:
            out["anchor_local_xyz"] = [round(v, 4) for v in self.anchor_local_xyz]
        if self.recorded_goal_xyz is not None:
            out["recorded_goal_xyz"] = [round(v, 4) for v in self.recorded_goal_xyz]
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AttemptRecord:
        anchor_local = (
            _finite_xyz(data["anchor_local_xyz"], "anchor_local_xyz")
            if data.get("anchor_local_xyz") is not None
            else None
        )
        recorded_goal = (
            _finite_xyz(data["recorded_goal_xyz"], "recorded_goal_xyz")
            if data.get("recorded_goal_xyz") is not None
            else None
        )
        blocks_raw = data.get("blocks_location")
        return cls(
            attempt_id=str(data["attempt_id"]),
            action=str(data["action"]),
            goal_xyz=_finite_xyz(data["goal_xyz"], "goal_xyz"),
            outcome=str(data["outcome"]),
            reason=str(data.get("reason", "")),
            floor_id=data.get("floor_id"),
            room_id=data.get("room_id"),
            keyframe_id=data.get("keyframe_id"),
            map_revision=int(data.get("map_revision", 0)),
            wall_s=float(data.get("wall_s", 0.0)),
            radius_m=float(data.get("radius_m", 0.65)),
            stale=bool(data.get("stale", False)),
            anchor_local_xyz=anchor_local,
            recorded_goal_xyz=recorded_goal,
            blocks_location=(None if blocks_raw is None else bool(blocks_raw)),
        )


@dataclass
class KeyframeRichMeta:
    """Rich multi-faceted index attached to one SLAM keyframe for coarse-to-fine search."""

    keyframe_id: str
    room_type: str = ""
    scene_description: str = ""
    surfaces: tuple[str, ...] = ()
    embedding: tuple[float, ...] | None = None
    map_revision: int = 0
    observed_wall_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "keyframe_id": self.keyframe_id,
            "room_type": self.room_type,
            "scene_description": self.scene_description,
            "surfaces": list(self.surfaces),
            "map_revision": self.map_revision,
            "observed_wall_s": round(self.observed_wall_s, 3),
        }
        if self.embedding is not None:
            out["embedding"] = [round(v, 5) for v in self.embedding]
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KeyframeRichMeta:
        raw_surfaces = data.get("surfaces") or ()
        surfaces = tuple(str(s).strip() for s in raw_surfaces if str(s).strip())
        return cls(
            keyframe_id=str(data["keyframe_id"]),
            room_type=str(data.get("room_type", "")).strip(),
            scene_description=str(data.get("scene_description", "")).strip(),
            surfaces=surfaces,
            embedding=_normalize_embedding(data.get("embedding")),
            map_revision=int(data.get("map_revision", 0)),
            observed_wall_s=float(data.get("observed_wall_s", 0.0)),
        )


@dataclass
class ZoneCoverageMeta:
    """Semantic functional zone and positive/negative visual coverage metadata."""

    zone_id: str
    floor_id: str | None = None
    zone_type: str = "unknown"
    summary: str = ""
    center_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    radius_m: float = 3.2
    close_views: int = 0
    far_views: int = 0
    last_visited_seq: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "floor_id": self.floor_id,
            "zone_type": self.zone_type,
            "summary": self.summary,
            "center_xyz": [round(float(v), 3) for v in self.center_xyz],
            "radius_m": round(float(self.radius_m), 2),
            "close_views": int(self.close_views),
            "far_views": int(self.far_views),
            "last_visited_seq": int(self.last_visited_seq),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ZoneCoverageMeta:
        return cls(
            zone_id=str(data["zone_id"]),
            floor_id=data.get("floor_id"),
            zone_type=str(data.get("zone_type", "unknown")).strip() or "unknown",
            summary=str(data.get("summary", "")).strip(),
            center_xyz=_finite_xyz(data.get("center_xyz", (0.0, 0.0, 0.0)), "center_xyz"),
            radius_m=float(data.get("radius_m", 3.2)),
            close_views=max(0, int(data.get("close_views", 0))),
            far_views=max(0, int(data.get("far_views", 0))),
            last_visited_seq=max(0, int(data.get("last_visited_seq", 0))),
        )



@dataclass
class ObjectEvidenceMeta:
    """Revision, freshness, epistemic status, and rich indexing metadata for an object."""

    object_id: str
    map_revision: int = 0
    observed_wall_s: float = 0.0
    confidence: float = 1.0
    stale: bool = False
    stale_reason: str = ""
    producer: str = "hierarchical_memory"
    range_source: str = "memory_anchor"
    evidence_frame: str | None = None
    evidence_stamp_s: float | None = None
    recorded_world_xyz: tuple[float, float, float] | None = None
    description: str = ""
    attributes: tuple[str, ...] = ()
    spatial_context: str = ""
    embedding: tuple[float, ...] | None = None
    observation_count: int = 1
    last_observed_keyframe_id: str | None = None
    last_verified_label: str = ""
    last_verified_world_xyz: tuple[float, float, float] | None = None
    keyframe_local_obs: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    # 按观测关键帧 ID 记录已验证标签、世界坐标及逐帧来源 producer，避免多视角融合覆盖或借用身份
    keyframe_verified_obs: dict[str, tuple[str, tuple[float, float, float], str]] = field(
        default_factory=dict
    )
    instance_version: int = 1
    epistemic_status: str = "tentative"
    refuted_labels: tuple[str, ...] = ()
    label_scores: dict[str, float] = field(default_factory=dict)
    note: str = ""
    anchor_kind: str = "object"
    best_crop_box_xyxy: tuple[int, int, int, int] | None = None
    best_crop_path: str | None = None
    best_crop_score: float = 0.0
    ocr_text: str = ""

    def __post_init__(self) -> None:
        kind = str(self.anchor_kind or "object").strip() or "object"
        if kind not in VALID_ANCHOR_KINDS:
            raise ValueError(
                f"anchor_kind 必须属于 {VALID_ANCHOR_KINDS}，实际为 {self.anchor_kind!r}"
            )
        self.anchor_kind = kind
        if self.best_crop_box_xyxy is not None:
            if len(self.best_crop_box_xyxy) != 4:
                raise ValueError("best_crop_box_xyxy 长度必须为 4")
            self.best_crop_box_xyxy = (
                int(self.best_crop_box_xyxy[0]),
                int(self.best_crop_box_xyxy[1]),
                int(self.best_crop_box_xyxy[2]),
                int(self.best_crop_box_xyxy[3]),
            )
        self.best_crop_score = float(self.best_crop_score)
        self.ocr_text = str(self.ocr_text or "").strip()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "object_id": self.object_id,
            "map_revision": self.map_revision,
            "observed_wall_s": round(self.observed_wall_s, 3),
            "confidence": round(self.confidence, 3),
            "stale": self.stale,
            "stale_reason": self.stale_reason,
            "producer": normalize_producer(self.producer),
            "range_source": self.range_source,
            "evidence_frame": self.evidence_frame,
            "evidence_stamp_s": self.evidence_stamp_s,
            "observation_count": int(self.observation_count),
        }
        if self.recorded_world_xyz is not None:
            out["recorded_world_xyz"] = [round(v, 4) for v in self.recorded_world_xyz]
        if self.description:
            out["description"] = self.description
        if self.attributes:
            out["attributes"] = list(self.attributes)
        if self.spatial_context:
            out["spatial_context"] = self.spatial_context
        if self.embedding is not None:
            out["embedding"] = [round(v, 5) for v in self.embedding]
        if self.last_observed_keyframe_id is not None:
            out["last_observed_keyframe_id"] = self.last_observed_keyframe_id
        if self.last_verified_label:
            out["last_verified_label"] = self.last_verified_label
        if self.last_verified_world_xyz is not None:
            out["last_verified_world_xyz"] = [round(v, 4) for v in self.last_verified_world_xyz]
        if self.keyframe_local_obs:
            out["keyframe_local_obs"] = {
                kid: [round(v, 4) for v in xyz] for kid, xyz in self.keyframe_local_obs.items()
            }
        if self.keyframe_verified_obs:
            out["keyframe_verified_obs"] = {
                kid: {
                    "label": item[0],
                    "world_xyz": [round(v, 4) for v in item[1]],
                    "producer": (
                        normalize_producer(item[2])
                        if len(item) >= 3
                        else "unknown"
                    ),
                }
                for kid, item in self.keyframe_verified_obs.items()
            }
        if int(self.instance_version) != 1:
            out["instance_version"] = int(self.instance_version)
        if self.epistemic_status != "tentative":
            out["epistemic_status"] = self.epistemic_status
        if self.refuted_labels:
            out["refuted_labels"] = list(self.refuted_labels)
        if self.label_scores:
            out["label_scores"] = {
                str(k): round(float(v), 3) for k, v in self.label_scores.items()
            }
        if self.note:
            out["note"] = self.note
        if self.anchor_kind != "object":
            out["anchor_kind"] = self.anchor_kind
        if self.best_crop_box_xyxy is not None:
            out["best_crop_box_xyxy"] = [int(v) for v in self.best_crop_box_xyxy]
        if self.best_crop_path is not None:
            out["best_crop_path"] = self.best_crop_path
        if float(self.best_crop_score) != 0.0:
            out["best_crop_score"] = round(float(self.best_crop_score), 4)
        if self.ocr_text:
            out["ocr_text"] = self.ocr_text
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ObjectEvidenceMeta:
        rec_xyz = (
            _finite_xyz(data["recorded_world_xyz"], "recorded_world_xyz")
            if data.get("recorded_world_xyz") is not None
            else None
        )
        last_ver_xyz = (
            _finite_xyz(data["last_verified_world_xyz"], "last_verified_world_xyz")
            if data.get("last_verified_world_xyz") is not None
            else None
        )
        raw_kf_obs = data.get("keyframe_local_obs") or {}
        kf_obs: dict[str, tuple[float, float, float]] = {}
        if isinstance(raw_kf_obs, dict):
            for kid, xyz in raw_kf_obs.items():
                try:
                    kf_obs[str(kid)] = _finite_xyz(xyz, "keyframe_local_obs")
                except ValueError:
                    continue
        raw_kf_ver = data.get("keyframe_verified_obs") or {}
        kf_ver: dict[str, tuple[str, tuple[float, float, float], str]] = {}
        if isinstance(raw_kf_ver, dict):
            for kid, entry in raw_kf_ver.items():
                if not isinstance(entry, dict):
                    continue
                try:
                    lbl = str(entry.get("label", "")).strip()
                    xyz = _finite_xyz(entry.get("world_xyz", ()), "keyframe_verified_obs")
                    # 历史 JSON 缺省或无效三元组 producer 时禁止继承对象级传感器来源，统一记为 unknown
                    prod = normalize_producer(entry.get("producer"))
                    if lbl:
                        kf_ver[str(kid)] = (lbl, xyz, prod)
                except ValueError:
                    continue
        inst_ver = max(1, int(data.get("instance_version", 1)))
        stamp_raw = data.get("evidence_stamp_s")
        raw_attrs = data.get("attributes") or ()
        attrs = tuple(str(a).strip() for a in raw_attrs if str(a).strip())
        raw_refuted = data.get("refuted_labels") or ()
        refuted = tuple(str(r).strip() for r in raw_refuted if str(r).strip())
        raw_lscores = data.get("label_scores") or {}
        lscores: dict[str, float] = {}
        if isinstance(raw_lscores, dict):
            for k, v in raw_lscores.items():
                try:
                    fv = float(v)
                    if math.isfinite(fv):
                        lscores[str(k)] = fv
                except (TypeError, ValueError):
                    continue
        ep_status = str(data.get("epistemic_status", "tentative")).strip() or "tentative"
        if ep_status not in ("tentative", "confirmed", "refuted"):
            ep_status = "tentative"
        raw_crop_box = data.get("best_crop_box_xyxy")
        crop_box: tuple[int, int, int, int] | None = None
        if raw_crop_box is not None:
            if len(raw_crop_box) != 4:
                raise ValueError("best_crop_box_xyxy 长度必须为 4")
            crop_box = (
                int(raw_crop_box[0]),
                int(raw_crop_box[1]),
                int(raw_crop_box[2]),
                int(raw_crop_box[3]),
            )
        raw_crop_path = data.get("best_crop_path")
        anchor_kind = str(data.get("anchor_kind") or "object").strip() or "object"
        return cls(
            object_id=str(data["object_id"]),
            map_revision=int(data.get("map_revision", 0)),
            observed_wall_s=float(data.get("observed_wall_s", 0.0)),
            confidence=float(data.get("confidence", 1.0)),
            stale=bool(data.get("stale", False)),
            stale_reason=str(data.get("stale_reason", "")),
            producer=normalize_producer(data.get("producer", "hierarchical_memory")),
            range_source=str(data.get("range_source", "memory_anchor")),
            evidence_frame=data.get("evidence_frame"),
            evidence_stamp_s=(None if stamp_raw is None else float(stamp_raw)),
            recorded_world_xyz=rec_xyz,
            description=str(data.get("description", "")).strip(),
            attributes=attrs,
            spatial_context=str(data.get("spatial_context", "")).strip(),
            embedding=_normalize_embedding(data.get("embedding")),
            observation_count=max(1, int(data.get("observation_count", 1))),
            last_observed_keyframe_id=data.get("last_observed_keyframe_id"),
            last_verified_label=str(data.get("last_verified_label", "")).strip(),
            last_verified_world_xyz=last_ver_xyz,
            keyframe_local_obs=kf_obs,
            keyframe_verified_obs=kf_ver,
            instance_version=inst_ver,
            epistemic_status=ep_status,
            refuted_labels=refuted,
            label_scores=lscores,
            note=str(data.get("note", "")).strip(),
            anchor_kind=anchor_kind,
            best_crop_box_xyxy=crop_box,
            best_crop_path=(str(raw_crop_path) if raw_crop_path is not None else None),
            best_crop_score=float(data.get("best_crop_score", 0.0)),
            ocr_text=str(data.get("ocr_text", "")).strip(),
        )


@dataclass(frozen=True)
class StopVerificationResult:
    """Structured pre-STOP geometric & evidence verification verdict."""

    allowed: bool
    reason: str
    matched_object_id: str | None = None
    matched_room_id: str | None = None
    distance_m: float | None = None
    same_floor: bool = False
    evidence_stale: bool = False
    range_source: str | None = None
    evidence_frame: str | None = None
    evidence_stamp_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "matched_object_id": self.matched_object_id,
            "matched_room_id": self.matched_room_id,
            "distance_m": (None if self.distance_m is None else round(self.distance_m, 3)),
            "same_floor": self.same_floor,
            "evidence_stale": self.evidence_stale,
            "range_source": self.range_source,
            "evidence_frame": self.evidence_frame,
            "evidence_stamp_s": self.evidence_stamp_s,
        }
