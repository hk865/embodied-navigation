"""按独立捕获重放截断占据几率和静态支持的四态生命周期。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Literal, Optional, Tuple

from .types import EvidenceRef, LifecycleState


@dataclass(frozen=True)
class LifecycleConfig:
    """一个会话的投票、可见性和刚体关联参数。"""

    l_min: float = -3.5
    l_max: float = 3.5
    l_hit: float = 0.85
    l_clear: float = -1.20
    verify_hits: int = 5
    verify_span_ns: int = 500_000_000
    verify_odds: float = 2.0
    tentative_clears: int = 2
    tentative_odds: float = 1.5
    evict_clears: int = 4
    evict_odds: float = -1.0
    range_guard_m: float = 0.02
    range_sigma_factor: float = 3.0
    voxel_core_fraction: float = 0.90
    object_core_fraction: float = 0.75
    object_min_separation: float = 0.25
    object_position_tolerance_m: float = 0.15
    object_size_relative_tolerance: float = 0.25
    object_angle_tolerance_rad: float = 0.35


VoteKind = Literal["hit", "clear", "occluded", "unknown"]


@dataclass(frozen=True)
class Vote:
    kind: VoteKind
    evidence: EvidenceRef
    geometry_ok: bool = True


@dataclass(frozen=True)
class Transition:
    before: Optional[LifecycleState]
    after: LifecycleState
    evidence: EvidenceRef
    evidence_count: int


@dataclass(frozen=True)
class VoteHistory:
    state: Optional[LifecycleState]
    log_odds: float
    hit_captures: int
    clear_since_hit: int
    first_ns: Optional[int]
    last_hit_ns: Optional[int]
    last_clear_ns: Optional[int]
    first_clear_ns: Optional[int]
    closed_learned_ns: Optional[int]
    evidence: Tuple[EvidenceRef, ...]
    transitions: Tuple[Transition, ...]

    @property
    def occupancy(self):
        if self.log_odds > 0:
            return "occupied"
        return "free" if self.log_odds < 0 else "unknown"


class CaptureSeries:
    """仅供一次时间有序的重放使用，每次送入同一捕获对同一空间支持的全部票。"""

    def __init__(self, config):
        self.config = config
        self.state = None
        self.log_odds = 0.0
        self.hit_captures = self.clear_since_hit = 0
        self.first_ns = self.last_hit_ns = self.last_clear_ns = None
        self.first_clear_ns = self.closed_learned_ns = None
        self.window_start = None
        self.window_hits = 0
        self.learned_watermark = 0
        self.evidence = []
        self.transitions = []

    def accept(self, votes):
        hits = [vote for vote in votes if vote.kind == "hit"]
        chosen = hits or [vote for vote in votes if vote.kind == "clear"]
        if not chosen:
            return
        refs = {vote.evidence.event_id: vote.evidence for vote in chosen}
        ordered = sorted(refs.values(), key=lambda ref: (ref.learned_ns, ref.event_id))
        self.evidence.extend(ordered)
        self.learned_watermark = max(self.learned_watermark, ordered[-1].learned_ns)
        ref = ordered[0]
        stamp = ref.observed_ns
        cfg = self.config
        before = self.state
        if self.first_ns is None:
            self.first_ns = stamp
        if hits:
            if self.state == "evicted":
                self.state = "candidate"
                self.log_odds = 0.0
                self.hit_captures = 0
                self.closed_learned_ns = None
                self.first_ns = stamp
            self.log_odds = min(cfg.l_max, self.log_odds + cfg.l_hit)
            self.hit_captures += 1
            self.clear_since_hit = 0
            self.first_clear_ns = None
            self.last_hit_ns = stamp
            if self.state is None:
                self.state = "candidate"
            if any(vote.geometry_ok for vote in hits):
                if self.window_start is None:
                    self.window_start = stamp
                self.window_hits += 1
                if (self.window_hits >= cfg.verify_hits
                        and stamp - self.window_start >= cfg.verify_span_ns
                        and self.log_odds >= cfg.verify_odds):
                    self.state = "verified"
            else:
                self.window_start = None
                self.window_hits = 0
        else:
            self.log_odds = max(cfg.l_min, self.log_odds + cfg.l_clear)
            self.last_clear_ns = stamp
            self.window_hits = 0
            self.window_start = None
            if self.first_clear_ns is None:
                self.first_clear_ns = stamp
            self.clear_since_hit += 1
            if self.state == "verified" and (
                self.log_odds <= cfg.tentative_odds or self.clear_since_hit >= cfg.tentative_clears
            ):
                self.state = "tentative"
            if (self.state in ("tentative", "candidate")
                    and self.clear_since_hit >= cfg.evict_clears and self.log_odds <= cfg.evict_odds):
                self.state = "evicted"
                self.closed_learned_ns = self.learned_watermark
        if self.state != before:
            self.transitions.append(Transition(before, self.state, ref, len(self.evidence)))

    def freeze(self):
        return VoteHistory(
            self.state, self.log_odds, self.hit_captures, self.clear_since_hit,
            self.first_ns, self.last_hit_ns, self.last_clear_ns, self.first_clear_ns,
            self.closed_learned_ns, tuple(self.evidence), tuple(self.transitions),
        )


def replay_votes(votes: Iterable[Vote], config=LifecycleConfig()) -> VoteHistory:
    """按物理采样时刻重放当前可知的捕获，不受补录到达顺序影响。"""
    captures = defaultdict(list)
    for vote in votes:
        captures[vote.evidence.capture_id].append(vote)
    groups = sorted(captures.values(), key=lambda group: min(
        (vote.evidence.observed_ns, vote.evidence.learned_ns, vote.evidence.capture_id)
        for vote in group
    ))
    series = CaptureSeries(config)
    for group in groups:
        series.accept(group)
    return series.freeze()
