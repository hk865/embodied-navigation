"""快速响应具身导航 Harness 的冻结共享契约（Layer 0/1/2 与统一评测）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from embodied_navigation.localization_mapping.semantic_mapping.anchor_contracts import (
    VALID_ANCHOR_KINDS,
    DynamicTrackTagRecord,
    MemoryAnchorRecord,
    OcrBackend,
    OcrDetection,
)

VALID_PROBE_LEVELS: tuple[str, ...] = ("clear", "watch", "preempt", "escalate")


@dataclass(frozen=True)
class FastProbeSignal:
    """Layer 0 本地 10–30 Hz 快速探针输出信号。"""

    stamp_ns: int
    action_epoch: int
    state_epoch: int
    level: str
    flags: tuple[str, ...] = ()
    min_clearance_m: float | None = None
    nearest_track_id: int | None = None
    nearest_ttc_s: float | None = None
    stuck_duration_s: float = 0.0
    delta_translation_m: float = 0.0
    delta_time_s: float = 0.0
    recommended_reflex: str | None = None

    def __post_init__(self) -> None:
        if self.level not in VALID_PROBE_LEVELS:
            raise ValueError(
                f"probe level 必须属于 {VALID_PROBE_LEVELS}，实际为 {self.level!r}"
            )
        object.__setattr__(self, "stamp_ns", int(self.stamp_ns))
        object.__setattr__(self, "action_epoch", int(self.action_epoch))
        object.__setattr__(self, "state_epoch", int(self.state_epoch))
        object.__setattr__(self, "flags", tuple(str(flag) for flag in self.flags))
        if self.min_clearance_m is not None:
            object.__setattr__(self, "min_clearance_m", float(self.min_clearance_m))
        if self.nearest_track_id is not None:
            object.__setattr__(self, "nearest_track_id", int(self.nearest_track_id))
        if self.nearest_ttc_s is not None:
            object.__setattr__(self, "nearest_ttc_s", float(self.nearest_ttc_s))
        object.__setattr__(self, "stuck_duration_s", float(self.stuck_duration_s))
        object.__setattr__(self, "delta_translation_m", float(self.delta_translation_m))
        object.__setattr__(self, "delta_time_s", float(self.delta_time_s))

    def to_dict(self) -> dict[str, Any]:
        """导出为可 JSON 序列化的字典。"""
        return {
            "stamp_ns": self.stamp_ns,
            "action_epoch": self.action_epoch,
            "state_epoch": self.state_epoch,
            "level": self.level,
            "flags": list(self.flags),
            "min_clearance_m": self.min_clearance_m,
            "nearest_track_id": self.nearest_track_id,
            "nearest_ttc_s": self.nearest_ttc_s,
            "stuck_duration_s": self.stuck_duration_s,
            "delta_translation_m": self.delta_translation_m,
            "delta_time_s": self.delta_time_s,
            "recommended_reflex": self.recommended_reflex,
        }


@dataclass(frozen=True)
class TacticalPlaybook:
    """Layer 1 预设战术/应急预案（所有速度与时长均有界）。"""

    playbook_id: str
    description: str
    body_forward_mps: float = 0.0
    body_lateral_mps: float = 0.0
    yaw_rate_rps: float = 0.0
    duration_s: float = 0.0
    reverse: bool = False
    requires_clear_side: bool = False
    wakes_slow_brain: bool = False

    def __post_init__(self) -> None:
        if not self.playbook_id or not str(self.playbook_id).strip():
            raise ValueError("playbook_id 不能为空")
        if self.duration_s < 0.0:
            raise ValueError(f"duration_s 不能为负: {self.duration_s}")
        object.__setattr__(self, "playbook_id", str(self.playbook_id).strip().upper())
        object.__setattr__(self, "body_forward_mps", float(self.body_forward_mps))
        object.__setattr__(self, "body_lateral_mps", float(self.body_lateral_mps))
        object.__setattr__(self, "yaw_rate_rps", float(self.yaw_rate_rps))
        object.__setattr__(self, "duration_s", float(self.duration_s))

    def to_maneuver_params(self) -> dict[str, Any]:
        """转换为底层执行器可直接消费的有界机动参数字典。"""
        return {
            "body_forward_mps": self.body_forward_mps,
            "body_lateral_mps": self.body_lateral_mps,
            "yaw_rate_rps": self.yaw_rate_rps,
            "duration_s": self.duration_s,
            "reverse": self.reverse,
        }


DEFAULT_TACTICAL_PLAYBOOKS: dict[str, TacticalPlaybook] = {
    "NOOP": TacticalPlaybook(
        playbook_id="NOOP",
        description="保持当前执行状态，不打断底层平滑运动。",
    ),
    "CONT": TacticalPlaybook(
        playbook_id="CONT",
        description="当前路线安全，继续沿既有航点前进。",
    ),
    "YIELD_LEFT": TacticalPlaybook(
        playbook_id="YIELD_LEFT",
        description="左侧净空充足时低速向左转向并侧移让行（处于底层动作界限内）。",
        body_forward_mps=0.20,
        body_lateral_mps=0.05,
        yaw_rate_rps=0.15,
        duration_s=1.0,
        requires_clear_side=True,
    ),
    "YIELD_RIGHT": TacticalPlaybook(
        playbook_id="YIELD_RIGHT",
        description="右侧净空充足时低速向右转向并侧移让行（处于底层动作界限内）。",
        body_forward_mps=0.20,
        body_lateral_mps=-0.05,
        yaw_rate_rps=-0.15,
        duration_s=1.0,
        requires_clear_side=True,
    ),
    "HOLD_WAIT": TacticalPlaybook(
        playbook_id="HOLD_WAIT",
        description="原地减速停稳等待动态目标通过。",
        duration_s=1.0,
    ),
    "STEP_BACK": TacticalPlaybook(
        playbook_id="STEP_BACK",
        description="前方距离过近时小幅低速后退以拉开安全净空。",
        body_forward_mps=-0.20,
        duration_s=0.8,
        reverse=True,
    ),
    "DETOUR": TacticalPlaybook(
        playbook_id="DETOUR",
        description="切换到备选安全航点并由慢脑复核绕行。",
        wakes_slow_brain=True,
    ),
    "MARK_HAZARD": TacticalPlaybook(
        playbook_id="MARK_HAZARD",
        description="标记局部异常或危险区域并唤醒慢脑重规划。",
        duration_s=0.5,
        wakes_slow_brain=True,
    ),
    "ESCALATE_SLOW": TacticalPlaybook(
        playbook_id="ESCALATE_SLOW",
        description="超出快选预案范围，立刻唤醒 Layer 2 慢脑与工具链处理。",
        wakes_slow_brain=True,
    ),
}


@dataclass(frozen=True)
class FastSelectorVerdict:
    """Layer 1 异步快选通道的极短结构化输出契约。"""

    playbook_id: str
    risk: int
    target_id: str | None = None
    reason_code: str = ""
    action_epoch: int = 0
    state_epoch: int = 0
    frame_seq: int = 0
    capture_time_s: float = 0.0
    latency_ms: float = 0.0
    escalate: bool = False

    def __post_init__(self) -> None:
        normalized_id = str(self.playbook_id).strip().upper()
        if not normalized_id:
            raise ValueError("playbook_id 不能为空")
        risk_val = int(self.risk)
        if not 0 <= risk_val <= 3:
            raise ValueError(f"risk 必须落在 [0, 3] 区间，实际为 {risk_val}")
        object.__setattr__(self, "playbook_id", normalized_id)
        object.__setattr__(self, "risk", risk_val)
        object.__setattr__(self, "action_epoch", int(self.action_epoch))
        object.__setattr__(self, "state_epoch", int(self.state_epoch))
        object.__setattr__(self, "frame_seq", int(self.frame_seq))
        object.__setattr__(self, "capture_time_s", float(self.capture_time_s))
        object.__setattr__(self, "latency_ms", float(self.latency_ms))
        object.__setattr__(self, "escalate", bool(self.escalate))

    def to_dict(self) -> dict[str, Any]:
        """导出为可 JSON 序列化的字典。"""
        return {
            "playbook_id": self.playbook_id,
            "risk": self.risk,
            "target_id": self.target_id,
            "reason_code": self.reason_code,
            "action_epoch": self.action_epoch,
            "state_epoch": self.state_epoch,
            "frame_seq": self.frame_seq,
            "capture_time_s": self.capture_time_s,
            "latency_ms": self.latency_ms,
            "escalate": self.escalate,
        }


@dataclass(frozen=True)
class ThreeSegmentContextBundle:
    """面向前缀缓存优化的三段式 10K+5 图上下文包。"""

    prefix_a_frozen: str
    prefix_b_warm: str
    prefix_b_images: tuple[str, ...]
    delta_tail_text: str
    delta_tail_image: str | None = None
    prefix_revision: int = 0

    def __post_init__(self) -> None:
        imgs = tuple(str(path) for path in self.prefix_b_images)
        if len(imgs) > 4:
            raise ValueError(f"prefix_b_images 最多允许 4 张图，实际为 {len(imgs)}")
        object.__setattr__(self, "prefix_b_images", imgs)
        object.__setattr__(self, "prefix_revision", int(self.prefix_revision))


@dataclass(frozen=True)
class DynamicVlnEvalMetrics:
    """端到端动态 VLN + 记忆召回 + 响应频率统一评测指标。"""

    layer0_probe_hz: float
    layer1_effective_hz: float
    decision_age_p50_ms: float
    decision_age_p95_ms: float
    max_output_gap_ms: float
    stale_drop_rate: float
    http_429_count: int
    memory_recall_precision: float
    memory_recall_recall: float
    memory_recall_f1: float
    dynamic_quarantine_leak_count: int
    vln_sr: float
    vln_spl: float
    dynamic_collision_count: int
    playbook_trigger_count: int

    def to_dict(self) -> dict[str, Any]:
        """导出为可 JSON 序列化的指标字典。"""
        return {
            "layer0_probe_hz": float(self.layer0_probe_hz),
            "layer1_effective_hz": float(self.layer1_effective_hz),
            "decision_age_p50_ms": float(self.decision_age_p50_ms),
            "decision_age_p95_ms": float(self.decision_age_p95_ms),
            "max_output_gap_ms": float(self.max_output_gap_ms),
            "stale_drop_rate": float(self.stale_drop_rate),
            "http_429_count": int(self.http_429_count),
            "memory_recall_precision": float(self.memory_recall_precision),
            "memory_recall_recall": float(self.memory_recall_recall),
            "memory_recall_f1": float(self.memory_recall_f1),
            "dynamic_quarantine_leak_count": int(self.dynamic_quarantine_leak_count),
            "vln_sr": float(self.vln_sr),
            "vln_spl": float(self.vln_spl),
            "dynamic_collision_count": int(self.dynamic_collision_count),
            "playbook_trigger_count": int(self.playbook_trigger_count),
        }


@runtime_checkable
class ExternalQueryPort(Protocol):
    """可选的外部/人工常识询问接口（如 ask_human / 外部查询服务）。"""

    def query(
        self,
        question: str,
        *,
        context_hint: str = "",
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        """向外部或人工询问缺失常识并返回结构化回答。"""
        ...


__all__ = [
    "DEFAULT_TACTICAL_PLAYBOOKS",
    "DynamicTrackTagRecord",
    "DynamicVlnEvalMetrics",
    "ExternalQueryPort",
    "FastProbeSignal",
    "FastSelectorVerdict",
    "MemoryAnchorRecord",
    "OcrBackend",
    "OcrDetection",
    "TacticalPlaybook",
    "ThreeSegmentContextBundle",
    "VALID_ANCHOR_KINDS",
    "VALID_PROBE_LEVELS",
]
