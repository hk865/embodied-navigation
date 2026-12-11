"""停门策略分发与有界确认状态机。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol
import math
import secrets

from .types import freeze


@dataclass
class BoundedAttemptBudget:
    limit: int
    attempts: int = 0

    @property
    def exhausted(self):
        return self.attempts >= self.limit

    def consume(self):
        self.attempts = min(self.attempts + 1, self.limit)
        return self.exhausted


@dataclass(frozen=True)
class Challenge:
    subtask_id: str
    claim_key: str
    origin: tuple
    token: str
    issued_evidence: Mapping
    bound_object_id: str | None = None

    @property
    def object_id(self):
        return self.bound_object_id

    @classmethod
    def issue(cls, subtask_id, claim, origin, snapshot, *, claim_key=None):
        key = claim.object_id or claim_key
        if not key:
            raise ValueError("未绑定实例的挑战需要声明键")
        return cls(subtask_id, key, tuple(origin), secrets.token_urlsafe(24), freeze(snapshot), claim.object_id)

    def valid(self, subtask_id, key_or_oid, xyz):
        return (self.subtask_id == subtask_id and self.claim_key == key_or_oid and xyz is not None
                and math.dist(self.origin, xyz) <= 0.75)


class StopPolicy(Protocol):
    def evaluate(self, gate, call): ...


@dataclass(frozen=True)
class BoundStopPolicy:
    """绑定每回合独立的凭据状态，可直接注册为运行时停前钩子。"""

    policy: StopPolicy
    gate: object

    def __call__(self, call):
        return self.policy.evaluate(self.gate, call)


class BypassPolicy:
    def evaluate(self, gate, call):
        # 独立任务的严格成功判定沿用其自身的距离约束；顺序基准的无门臂直通。
        validate_task_success = gate.stop_gate_mode == "strict" and not gate.stop_advances_subtask
        return gate._strict_call(call, bypass=not validate_task_success)


class StrictPolicy:
    def evaluate(self, gate, call):
        return gate._strict_call(call)


class SoftConfirmPolicy:
    def evaluate(self, gate, call):
        return gate._soft_handler(call, self)

    def decide(self, gate, claim, snapshot, xyz, *, claim_key, has_risk):
        """先验证旧挑战与本次规范实例，再决定放行、发证或强制退出。"""
        challenge = gate._soft_challenge
        if challenge and not challenge.valid(gate.subtask_id, claim_key, xyz):
            challenge = gate._soft_challenge = None
        token_norm = (claim.claim.confirmation_token or "").strip()
        if claim.claim.confirm and challenge is not None and token_norm in ("", challenge.token):
            return "confirmed"
        if gate.soft_confirm_budget.exhausted:
            return "exhausted"
        if not has_risk and challenge is None and not token_norm:
            return "accept"
        if gate.soft_confirm_budget.consume():
            gate._soft_challenge = None
            return "exhausted"
        if challenge is None:
            gate._soft_challenge = Challenge.issue(gate.subtask_id, claim, xyz, snapshot, claim_key=claim_key)
            gate._soft_repeat_prompts = 0
        else:
            gate._soft_repeat_prompts += 1
        return "challenge"


def select_policy(pre_stop_sensor_gate: bool, stop_gate_mode: str) -> StopPolicy:
    if not pre_stop_sensor_gate:
        return BypassPolicy()
    if stop_gate_mode == "soft_confirm":
        return SoftConfirmPolicy()
    return StrictPolicy()
