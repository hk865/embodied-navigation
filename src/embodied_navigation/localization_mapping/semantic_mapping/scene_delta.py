"""Lightweight SceneDelta cross-mainline events and same-room instance reranker.

Pure CPU module providing:
1. ``SceneDelta`` & ``SceneDeltaStream``: versioned cross-mainline events
   (``place_discovered``, ``target_candidate``, ``target_stale``) carrying
   ``observation_id``, ``pose_revision``, causal timestamps, and strict
   separation between ``not_visible``, ``observed_empty_at_old_pose``, and
   ``identity_swapped``.
2. ``InstanceRerankerHead``: lightweight pure-NumPy linear/logistic reranker
   compatible with frozen ``SigLIP / DINO`` patch embeddings + pose-invariant
   process/topological features for same-room hard-negative disambiguation.
3. Paired CPU evaluators for ``persistent vs cleared`` memory delta (SR/SPL)
   and unseen-room instance Top-1 recall.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json

from .causal_memory import CausalMemoryLedger

SCENE_DELTA_SCHEMA = "embodied_navigation.scene_delta.v1"
VALID_DELTA_KINDS = frozenset({"place_discovered", "target_candidate", "target_stale"})
VALID_DELTA_REASONS = frozenset(
    {
        "new_region",
        "revisit_confirmed",
        "retrieval_hit",
        "not_visible",
        "observed_empty_at_old_pose",
        "moved_from_old_pose",
        "identity_swapped",
        "loop_reprojected",
        "agent_refuted",
    }
)


@dataclass(frozen=True)
class SceneDelta:
    """Lightweight cross-mainline memory event emitted for Mainline 1 consumption."""

    seq: int
    delta_kind: str  # place_discovered | target_candidate | target_stale
    entity_id: str
    label: str
    observation_id: str
    pose_revision: int
    timestamp_ns: int
    learned_ns: int
    confidence: float
    reason: str
    world_xyz: tuple[float, float, float] | None = None
    valid_until_ns: int | None = None
    action_epoch: int = 0

    def __post_init__(self) -> None:
        if self.delta_kind not in VALID_DELTA_KINDS:
            raise ValueError(f"invalid delta_kind: {self.delta_kind!r}")
        if self.reason not in VALID_DELTA_REASONS:
            raise ValueError(f"invalid delta reason: {self.reason!r}")
        if int(self.learned_ns) < int(self.timestamp_ns):
            raise ValueError("learned_ns must be >= timestamp_ns")
        conf = float(self.confidence)
        if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
            raise ValueError("confidence must be finite in [0, 1]")

    def is_valid_at(self, *, as_of_ns: int, pose_revision: int | None = None) -> bool:
        if self.timestamp_ns > int(as_of_ns) or self.learned_ns > int(as_of_ns):
            return False
        if self.valid_until_ns is not None and int(as_of_ns) > int(self.valid_until_ns):
            return False
        if pose_revision is not None and self.pose_revision > int(pose_revision):
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCENE_DELTA_SCHEMA,
            "seq": self.seq,
            "delta_kind": self.delta_kind,
            "entity_id": self.entity_id,
            "label": self.label,
            "observation_id": self.observation_id,
            "pose_revision": self.pose_revision,
            "timestamp_ns": self.timestamp_ns,
            "learned_ns": self.learned_ns,
            "confidence": round(float(self.confidence), 4),
            "reason": self.reason,
            "world_xyz": (
                [round(float(v), 4) for v in self.world_xyz]
                if self.world_xyz is not None
                else None
            ),
            "valid_until_ns": self.valid_until_ns,
            "action_epoch": self.action_epoch,
        }


class SceneDeltaStream:
    """Bounded causal event buffer publishing SceneDeltas for Mainline 1 arbitration."""

    def __init__(self, *, max_events: int = 2048) -> None:
        self._events: deque[SceneDelta] = deque(maxlen=max(16, int(max_events)))
        self._next_seq: int = 1
        self._lock = threading.RLock()

    def emit(
        self,
        *,
        delta_kind: str,
        entity_id: str,
        label: str,
        observation_id: str,
        pose_revision: int,
        timestamp_ns: int,
        learned_ns: int,
        confidence: float,
        reason: str,
        world_xyz: Sequence[float] | None = None,
        valid_until_ns: int | None = None,
        action_epoch: int = 0,
    ) -> SceneDelta:
        xyz = (
            (float(world_xyz[0]), float(world_xyz[1]), float(world_xyz[2]))
            if world_xyz is not None
            else None
        )
        with self._lock:
            delta = SceneDelta(
                seq=self._next_seq,
                delta_kind=delta_kind,
                entity_id=str(entity_id),
                label=str(label),
                observation_id=str(observation_id),
                pose_revision=int(pose_revision),
                timestamp_ns=int(timestamp_ns),
                learned_ns=int(learned_ns),
                confidence=float(confidence),
                reason=str(reason),
                world_xyz=xyz,
                valid_until_ns=valid_until_ns,
                action_epoch=int(action_epoch),
            )
            self._next_seq += 1
            self._events.append(delta)
            return delta

    def emit_absence_check(
        self,
        *,
        entity_id: str,
        label: str,
        observation_id: str,
        pose_revision: int,
        timestamp_ns: int,
        learned_ns: int,
        in_fov: bool,
        occluded: bool,
        within_range: bool,
        confidence: float = 0.85,
        world_xyz: Sequence[float] | None = None,
        action_epoch: int = 0,
    ) -> SceneDelta | None:
        """Emit ``target_stale`` ONLY when all 3 physical absence conditions hold."""
        verdict = CausalMemoryLedger.evaluate_negative_existence(
            in_fov=in_fov, occluded=occluded, within_range=within_range
        )
        if verdict != "observed_empty_at_old_pose":
            return None
        return self.emit(
            delta_kind="target_stale",
            entity_id=entity_id,
            label=label,
            observation_id=observation_id,
            pose_revision=pose_revision,
            timestamp_ns=timestamp_ns,
            learned_ns=learned_ns,
            confidence=confidence,
            reason="observed_empty_at_old_pose",
            world_xyz=world_xyz,
            action_epoch=action_epoch,
        )

    def poll_since(
        self,
        since_seq: int = 0,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        delta_kinds: Sequence[str] | None = None,
        skip_seqs: set[int] | None = None,
    ) -> list[SceneDelta]:
        allowed = set(delta_kinds) if delta_kinds is not None else None
        with self._lock:
            snapshot = list(self._events)
        out: list[SceneDelta] = []
        for ev in snapshot:
            if ev.seq <= int(since_seq):
                continue
            if skip_seqs is not None and ev.seq in skip_seqs:
                continue
            if allowed is not None and ev.delta_kind not in allowed:
                continue
            if as_of_ns is not None and not ev.is_valid_at(
                as_of_ns=as_of_ns, pose_revision=pose_revision
            ):
                continue
            if as_of_ns is None and pose_revision is not None and ev.pose_revision > int(pose_revision):
                continue
            out.append(ev)
        return out

    def poll_causal(
        self,
        *,
        since_seq: int = 0,
        seen_seqs: set[int] | None = None,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        delta_kinds: Sequence[str] | None = None,
    ) -> tuple[list[SceneDelta], int]:
        """Thread-safe causal poll returning (events, contiguous_safe_cursor).

        When an older seq has a larger ``learned_ns`` / ``pose_revision`` than a
        newer seq (out-of-order availability), ``contiguous_safe_cursor`` never
        advances past the unseen earlier seq, preventing permanent skip when
        advancing the cursor across causal queries.
        """
        allowed = set(delta_kinds) if delta_kinds is not None else None
        seen = seen_seqs if seen_seqs is not None else set()
        with self._lock:
            snapshot = list(self._events)

        emitted: list[SceneDelta] = []
        blocked_seq: int | None = None
        max_checked = int(since_seq)

        for ev in snapshot:
            if ev.seq <= int(since_seq):
                continue
            max_checked = max(max_checked, ev.seq)
            if ev.seq in seen:
                continue
            valid = True
            if as_of_ns is not None:
                valid = ev.is_valid_at(as_of_ns=as_of_ns, pose_revision=pose_revision)
            elif pose_revision is not None and ev.pose_revision > int(pose_revision):
                valid = False

            if not valid:
                # Future event (not yet causally readable) blocks contiguous cursor advancement.
                if (as_of_ns is not None and ev.learned_ns > int(as_of_ns)) or (
                    pose_revision is not None and ev.pose_revision > int(pose_revision)
                ):
                    if blocked_seq is None:
                        blocked_seq = ev.seq
                continue

            seen.add(ev.seq)
            if allowed is None or ev.delta_kind in allowed:
                emitted.append(ev)

        safe_cursor = (blocked_seq - 1) if blocked_seq is not None else max_checked
        if seen_seqs is not None:
            for s in list(seen_seqs):
                if s <= safe_cursor:
                    seen_seqs.discard(s)
        return emitted, max(int(since_seq), safe_cursor)


# ---------------------------------------------------------------------------
# Same-Room Hard-Negative Instance Reranker (Frozen SigLIP/DINO + Process/Topo)
# ---------------------------------------------------------------------------


FEATURE_NAMES: tuple[str, ...] = (
    "appearance_cosine",
    "label_match",
    "description_match",
    "process_proximity",
    "topo_relation_score",
    "extent_prior_match",
    "view_quality_score",
)


@dataclass(frozen=True)
class RerankCandidateFeatures:
    """Pose-invariant feature vector for same-room multi-instance disambiguation.

    Never stores or concatenates absolute world coordinates.
    """

    candidate_id: str
    appearance_cosine: float = 0.0
    label_match: float = 0.0
    description_match: float = 0.0
    process_proximity: float = 0.0
    topo_relation_score: float = 0.0
    extent_prior_match: float = 0.0
    view_quality_score: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array(
            [
                float(self.appearance_cosine),
                float(self.label_match),
                float(self.description_match),
                float(self.process_proximity),
                float(self.topo_relation_score),
                float(self.extent_prior_match),
                float(self.view_quality_score),
            ],
            dtype=np.float64,
        )


class InstanceRerankerHead:
    """Lightweight pure-CPU reranking head for same-room hard-negative instances."""

    DEFAULT_WEIGHTS: tuple[float, ...] = (2.6, 1.4, 2.0, 0.8, 1.1, 0.7, 0.6)

    def __init__(
        self,
        weights: Sequence[float] | None = None,
        bias: float = 0.0,
    ) -> None:
        w = np.asarray(
            self.DEFAULT_WEIGHTS if weights is None else weights, dtype=np.float64
        ).reshape(-1)
        if w.shape != (len(FEATURE_NAMES),) or not np.all(np.isfinite(w)):
            raise ValueError(f"weights must be a finite {len(FEATURE_NAMES)}-vector")
        self.weights = w
        self.bias = float(bias)

    def score_features(self, features: Sequence[RerankCandidateFeatures]) -> np.ndarray:
        if not features:
            return np.empty(0, dtype=np.float64)
        X = np.vstack([f.as_array() for f in features])
        return X @ self.weights + self.bias

    def rerank(
        self, features: Sequence[RerankCandidateFeatures]
    ) -> list[tuple[RerankCandidateFeatures, float]]:
        scores = self.score_features(features)
        paired = list(zip(features, scores.tolist()))
        paired.sort(key=lambda item: (-item[1], item[0].candidate_id))
        return paired

    def fit_pairwise_logistic(
        self,
        grouped_candidates: Sequence[tuple[Sequence[RerankCandidateFeatures], int]],
        *,
        lr: float = 0.25,
        l2_reg: float = 1e-3,
        epochs: int = 120,
    ) -> dict[str, float]:
        """Train linear head on same-room positive vs hard-negative candidate pairs."""
        pairs_diff: list[np.ndarray] = []
        for cands, pos_idx in grouped_candidates:
            if not cands or pos_idx < 0 or pos_idx >= len(cands):
                continue
            x_pos = cands[pos_idx].as_array()
            for j, c in enumerate(cands):
                if j != pos_idx:
                    pairs_diff.append(x_pos - c.as_array())
        if not pairs_diff:
            return {"pairs": 0, "loss": 0.0}

        D = np.vstack(pairs_diff)
        w = self.weights.copy()
        loss = 0.0
        for _ in range(max(1, int(epochs))):
            logits = np.clip(D @ w, -30.0, 30.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            loss = float(-np.mean(np.log(np.maximum(probs, 1e-12))) + 0.5 * l2_reg * np.sum(w * w))
            grad = -((1.0 - probs)[:, None] * D).mean(axis=0) + float(l2_reg) * w
            w -= float(lr) * grad
        self.weights = w
        return {"pairs": len(pairs_diff), "loss": round(loss, 5)}

    def save_weights(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            out,
            {
                "schema": "embodied_navigation.instance_reranker.v1",
                "feature_names": list(FEATURE_NAMES),
                "weights": [round(float(v), 6) for v in self.weights],
                "bias": round(self.bias, 6),
            },
        )
        return out

    @classmethod
    def load_weights(cls, path: str | Path) -> "InstanceRerankerHead":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(weights=data["weights"], bias=float(data.get("bias", 0.0)))


# ---------------------------------------------------------------------------
# Offline Paired Benchmarks (Same-Room Top-1 & Persistent vs Cleared Memory)
# ---------------------------------------------------------------------------


def evaluate_same_room_instance_rerank(
    cases: Sequence[tuple[Sequence[RerankCandidateFeatures], int]],
    reranker: InstanceRerankerHead,
) -> dict[str, Any]:
    """Compare label-only baseline vs reranker Top-1 accuracy on unseen same-room cases."""
    total = len(cases)
    if total == 0:
        return {"total": 0, "baseline_top1": 0.0, "rerank_top1": 0.0, "gain_pp": 0.0}
    base_hits = 0
    rerank_hits = 0
    for cands, pos_idx in cases:
        if not cands or pos_idx < 0 or pos_idx >= len(cands):
            continue
        pos_id = cands[pos_idx].candidate_id
        # Baseline: pure label_match + appearance_cosine without process/topo/description rerank
        base_best = max(cands, key=lambda c: (c.label_match, c.appearance_cosine))
        if base_best.candidate_id == pos_id:
            base_hits += 1
        ranked = reranker.rerank(cands)
        if ranked and ranked[0][0].candidate_id == pos_id:
            rerank_hits += 1

    b_acc = base_hits / float(total)
    r_acc = rerank_hits / float(total)
    return {
        "total": total,
        "baseline_top1": round(b_acc, 4),
        "rerank_top1": round(r_acc, 4),
        "gain_pp": round((r_acc - b_acc) * 100.0, 2),
    }


@dataclass(frozen=True)
class PairedEpisodeOutcome:
    """One paired start-state comparison between persistent vs cleared memory."""

    episode_id: str
    persistent_success: bool
    persistent_spl: float
    cleared_success: bool
    cleared_spl: float


def evaluate_persistent_vs_cleared_episodes(
    outcomes: Sequence[PairedEpisodeOutcome],
) -> dict[str, Any]:
    """Compute paired Delta-SR and Delta-SPL (persistent memory minus cleared memory)."""
    n = len(outcomes)
    if n == 0:
        return {
            "episodes": 0,
            "persistent_sr": 0.0,
            "cleared_sr": 0.0,
            "delta_sr": 0.0,
            "persistent_spl": 0.0,
            "cleared_spl": 0.0,
            "delta_spl": 0.0,
        }
    p_sr = sum(1 for o in outcomes if o.persistent_success) / float(n)
    c_sr = sum(1 for o in outcomes if o.cleared_success) / float(n)
    p_spl = sum(float(o.persistent_spl) for o in outcomes) / float(n)
    c_spl = sum(float(o.cleared_spl) for o in outcomes) / float(n)
    return {
        "episodes": n,
        "persistent_sr": round(p_sr, 4),
        "cleared_sr": round(c_sr, 4),
        "delta_sr": round(p_sr - c_sr, 4),
        "persistent_spl": round(p_spl, 4),
        "cleared_spl": round(c_spl, 4),
        "delta_spl": round(p_spl - c_spl, 4),
    }
