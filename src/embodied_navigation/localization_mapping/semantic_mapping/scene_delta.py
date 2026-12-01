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
from dataclasses import dataclass
import json
import math
from pathlib import Path
import threading
from typing import Any, Sequence

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json

from .causal_memory import CausalMemoryLedger

SCENE_DELTA_SCHEMA = "embodied_navigation.scene_delta.v1"
DELTA_REASONS_BY_KIND = {
    "place_discovered": frozenset({"new_region", "revisit_confirmed"}),
    "target_candidate": frozenset({"retrieval_hit", "loop_reprojected", "revisit_confirmed", "identity_swapped"}),
    "target_stale": frozenset(
        {"observed_empty_at_old_pose", "moved_from_old_pose", "identity_swapped", "agent_refuted"}
    ),
}
VALID_DELTA_KINDS = frozenset(DELTA_REASONS_BY_KIND)
VALID_DELTA_REASONS = frozenset.union(*DELTA_REASONS_BY_KIND.values())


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
    required_revision: int | None = None
    in_fov: bool | None = None
    occluded: bool | None = None
    within_range: bool | None = None
    appearance_observation_id: str | None = None

    def __post_init__(self) -> None:
        required = self.pose_revision if self.required_revision is None else int(self.required_revision)
        object.__setattr__(self, "required_revision", max(self.pose_revision, required))
        if self.delta_kind not in VALID_DELTA_KINDS:
            raise ValueError(f"invalid delta_kind: {self.delta_kind!r}")
        if self.reason not in DELTA_REASONS_BY_KIND[self.delta_kind]:
            raise ValueError(f"invalid reason {self.reason!r} for {self.delta_kind}")
        if self.reason == "observed_empty_at_old_pose" and not (
            self.in_fov is True and self.occluded is False and self.within_range is True
        ):
            raise ValueError("confirmed absence requires in_fov, unoccluded, within_range evidence")
        if int(self.learned_ns) < int(self.timestamp_ns):
            raise ValueError("learned_ns must be >= timestamp_ns")
        conf = float(self.confidence)
        if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
            raise ValueError("confidence must be finite in [0, 1]")

    @property
    def visibility_revision(self) -> int:
        return max(self.pose_revision, self.required_revision)

    def is_valid_at(self, *, as_of_ns: int, pose_revision: int | None = None) -> bool:
        if self.timestamp_ns > int(as_of_ns) or self.learned_ns > int(as_of_ns):
            return False
        if self.valid_until_ns is not None and int(as_of_ns) > int(self.valid_until_ns):
            return False
        if pose_revision is not None and self.visibility_revision > int(pose_revision):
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
            "appearance_observation_id": self.appearance_observation_id,
            "pose_revision": self.pose_revision,
            "required_revision": self.required_revision,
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
            "in_fov": self.in_fov,
            "occluded": self.occluded,
            "within_range": self.within_range,
        }


class SceneDeltaGapError(RuntimeError):
    """The stream evicted unacknowledged events. Rebuild state before resuming."""

    def __init__(self, missing_seq: int, first_retained_seq: int) -> None:
        self.missing_seq = missing_seq
        self.first_retained_seq = first_retained_seq
        self.resync_cursor = first_retained_seq - 1
        super().__init__(f"lost scene delta {missing_seq}; first retained seq is {first_retained_seq}")


class SceneDeltaStream:
    """Bounded causal event buffer publishing SceneDeltas for Mainline 1 arbitration."""

    def __init__(self, *, max_events: int = 2048) -> None:
        self._events: deque[SceneDelta] = deque(maxlen=max(1, int(max_events)))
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
        appearance_observation_id: str | None = None,
        required_revision: int | None = None,
        in_fov: bool | None = None,
        occluded: bool | None = None,
        within_range: bool | None = None,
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
                appearance_observation_id=appearance_observation_id,
                pose_revision=int(pose_revision),
                required_revision=required_revision,
                timestamp_ns=int(timestamp_ns),
                learned_ns=int(learned_ns),
                confidence=float(confidence),
                reason=str(reason),
                world_xyz=xyz,
                valid_until_ns=valid_until_ns,
                action_epoch=int(action_epoch),
                in_fov=in_fov,
                occluded=occluded,
                within_range=within_range,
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
            in_fov=in_fov,
            occluded=occluded,
            within_range=within_range,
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
        """Stateless replay over retained events, reporting any missing sequence."""
        events, _ = self.poll_causal(
            since_seq=since_seq,
            seen_seqs=set(skip_seqs) if skip_seqs else None,
            as_of_ns=as_of_ns,
            pose_revision=pose_revision,
            delta_kinds=delta_kinds,
        )
        return events

    def subscribe(
        self,
        *,
        since_seq: int = 0,
        delta_kinds: Sequence[str] | None = None,
        strict_contiguous: bool = False,
    ) -> SceneDeltaSubscription:
        """Start a stateful consumer from the last acknowledged sequence."""
        return SceneDeltaSubscription(self, since_seq, delta_kinds, strict_contiguous)

    def poll_causal(
        self,
        *,
        since_seq: int = 0,
        seen_seqs: set[int] | None = None,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        delta_kinds: Sequence[str] | None = None,
        strict_contiguous: bool = False,
    ) -> tuple[list[SceneDelta], int]:
        """Return events and the contiguous cursor. Persist seen_seqs for low-latency polls.

        Strict mode defers all delivery after the first future matching event.
        Either mode raises SceneDeltaGapError on eviction of an unacknowledged seq.
        """
        allowed = set(delta_kinds) if delta_kinds is not None else None
        seen = seen_seqs if seen_seqs is not None else set()
        with self._lock:
            snapshot = list(self._events)
        cursor = int(since_seq)
        if snapshot and cursor + 1 < snapshot[0].seq:
            # Only inspect acknowledged entries. Eviction may be arbitrarily far ahead.
            while cursor + 1 in seen:
                cursor += 1
            if cursor + 1 < snapshot[0].seq:
                raise SceneDeltaGapError(cursor + 1, snapshot[0].seq)
        emitted: list[SceneDelta] = []
        blocked = False
        for ev in snapshot:
            if ev.seq <= cursor:
                continue
            matches = allowed is None or ev.delta_kind in allowed
            expired = (ev.valid_until_ns is not None and as_of_ns is not None
                       and as_of_ns > ev.valid_until_ns)
            if matches and not expired and ev.seq not in seen:
                if ((as_of_ns is not None and ev.learned_ns > as_of_ns)
                        or (pose_revision is not None and ev.visibility_revision > pose_revision)):
                    blocked = True
                    if strict_contiguous:
                        break
                    continue
                emitted.append(ev)
            if blocked:
                seen.add(ev.seq)
            else:
                cursor = ev.seq
        seen.difference_update([seq for seq in seen if seq <= cursor])
        return emitted, cursor


class SceneDeltaSubscription:
    """Own delivery state for a fixed event filter as the causal horizon advances."""

    def __init__(
        self, stream: SceneDeltaStream, since_seq: int,
        delta_kinds: Sequence[str] | None, strict_contiguous: bool,
    ) -> None:
        self._stream = stream
        self._cursor = int(since_seq)
        self._kinds = tuple(delta_kinds) if delta_kinds is not None else None
        self._strict = strict_contiguous
        self._seen: set[int] = set()
        self._lock = threading.Lock()

    @property
    def cursor(self) -> int:
        return self._cursor

    def poll(
        self, *, as_of_ns: int | None = None, pose_revision: int | None = None,
    ) -> list[SceneDelta]:
        with self._lock:
            events, self._cursor = self._stream.poll_causal(
                since_seq=self._cursor, seen_seqs=self._seen, as_of_ns=as_of_ns,
                pose_revision=pose_revision, delta_kinds=self._kinds,
                strict_contiguous=self._strict,
            )
            return events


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
        values = np.array([getattr(self, name) for name in FEATURE_NAMES], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"non-finite reranker features for {self.candidate_id!r}")
        return values


class InstanceRerankerHead:
    """Lightweight pure-CPU reranking head for same-room hard-negative instances."""

    MODEL_SCHEMA = "embodied_navigation.instance_reranker.v2"
    PREPROCESSING = "normalized_label_v1"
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
        if not math.isfinite(self.bias):
            raise ValueError("bias must be finite")

    def score_features(self, features: Sequence[RerankCandidateFeatures]) -> np.ndarray:
        if not features:
            return np.empty(0, dtype=np.float64)
        X = np.vstack([f.as_array() for f in features])
        scores = X @ self.weights + self.bias
        if not np.all(np.isfinite(scores)):
            raise ValueError("non-finite reranker score")
        return scores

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
    ) -> dict[str, Any]:
        """Fit a query-balanced pairwise logistic objective and report its final value."""
        if not math.isfinite(lr) or lr <= 0 or not math.isfinite(l2_reg) or l2_reg < 0:
            raise ValueError("lr must be finite and positive, l2_reg finite and nonnegative")
        if epochs < 1:
            raise ValueError("epochs must be positive")
        groups = []
        effective_groups = 0
        for candidates, pos_idx in grouped_candidates:
            if len(candidates) < 2 or not 0 <= pos_idx < len(candidates):
                continue
            pos = candidates[pos_idx].as_array()
            diffs = np.vstack([pos - candidate.as_array()
                               for i, candidate in enumerate(candidates) if i != pos_idx])
            groups.append(diffs)
            effective_groups += int(np.any(diffs != 0))
        weights = self.weights.copy()
        regularization = float(0.5 * l2_reg * (weights @ weights))
        if not groups:
            return {"status": "no_pairs", "pairs": 0, "effective_groups": 0,
                    "zero_diff_ratio": 0.0, "regularization": regularization, "loss": regularization}
        differences = np.vstack(groups)
        pair_weights = np.concatenate([np.full(len(g), 1.0 / (len(groups) * len(g)))
                                       for g in groups])
        informative = np.any(differences != 0, axis=0)
        if effective_groups:
            for _ in range(int(epochs)):
                logits = differences @ weights
                # exp(-softplus(z)) = sigmoid(-z), including extreme margins.
                negative_prob = np.exp(-np.logaddexp(0.0, logits))
                gradient = -(pair_weights * negative_prob) @ differences + l2_reg * weights
                weights[informative] -= lr * gradient[informative]
        regularization = float(0.5 * l2_reg * (weights @ weights))
        loss = float(pair_weights @ np.logaddexp(0.0, -(differences @ weights)) + regularization)
        if not math.isfinite(loss) or not np.all(np.isfinite(weights)):
            raise ValueError("non-finite pairwise fit")
        self.weights = weights
        return {
            "constant_features": [name for name, varies in zip(FEATURE_NAMES, informative) if not varies],
            "status": "trained" if effective_groups else "no_ranking_signal",
            "pairs": len(differences),
            "effective_groups": effective_groups,
            "zero_diff_ratio": float(np.mean(np.all(differences == 0, axis=1))),
            "regularization": regularization,
            "loss": loss,
        }

    def save_weights(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            out,
            {
                "schema": self.MODEL_SCHEMA,
                "preprocessing": self.PREPROCESSING,
                "feature_names": list(FEATURE_NAMES),
                "weights": self.weights.tolist(),
                "bias": self.bias,
            },
        )
        return out

    @classmethod
    def load_weights(cls, path: str | Path) -> "InstanceRerankerHead":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if (data.get("schema") != cls.MODEL_SCHEMA
                or data.get("feature_names") != list(FEATURE_NAMES)
                or data.get("preprocessing") != cls.PREPROCESSING):
            raise ValueError("incompatible reranker schema, feature order, or preprocessing")
        return cls(weights=data["weights"], bias=data["bias"])


# ---------------------------------------------------------------------------
# Offline Paired Benchmarks (Same-Room Top-1 & Persistent vs Cleared Memory)
# ---------------------------------------------------------------------------


def evaluate_same_room_instance_rerank(
    cases: Sequence[tuple[Sequence[RerankCandidateFeatures], int]],
    reranker: InstanceRerankerHead,
) -> dict[str, Any]:
    """Compare label-only baseline vs reranker Top-1 accuracy on unseen same-room cases."""
    total = 0
    base_hits = 0
    rerank_hits = 0
    for cands, pos_idx in cases:
        if not cands or pos_idx < 0 or pos_idx >= len(cands):
            continue
        total += 1
        pos_id = cands[pos_idx].candidate_id
        # Baseline: pure label_match + appearance_cosine without process/topo/description rerank
        base_best = min(cands, key=lambda c: (-c.label_match, -c.appearance_cosine, c.candidate_id))
        if base_best.candidate_id == pos_id:
            base_hits += 1
        ranked = reranker.rerank(cands)
        if ranked and ranked[0][0].candidate_id == pos_id:
            rerank_hits += 1

    b_acc = base_hits / total if total else 0.0
    r_acc = rerank_hits / total if total else 0.0
    return {
        "total": total,
        "invalid_cases": len(cases) - total,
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
