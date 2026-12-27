"""离线核验外卖、虚构药房订单的保管与交接链。不会发起真实订单或导航操作。"""

from __future__ import annotations

import json
import math
from pathlib import Path

from embodied_navigation.common.runtime_io import load_json
from .launch import validate_scenario


TERMINAL = {"delivered", "refused", "returned", "quarantined"}
IN_CUSTODY = {"securing", "carrying", "awaiting_recipient", "verified"}
DAMAGED = {"seal.broken", "spill.detected", "temperature.alarm"}
DENIED = {"stock.unavailable", "staff.denied", "order.mismatch", "change.unauthorized"}


def validate_route(case, stops, rooms):
    """逐个检查室外站点、室内空间和交付权限。楼层连通性另从实景配置读取。"""
    if case["cargo"] == "medicine" and case["handoff"] != "recipient":
        raise ValueError("药房任务只允许本人核验交接")
    for ref in case["route"]:
        parts = ref.split(".")
        if parts[0] == "street":
            if parts[1] not in stops:
                raise ValueError(f"未知社区驻足点 {ref}")
        elif (parts[0] != "indoor" or len(parts) != 3 or parts[1] not in rooms
              or parts[2] not in rooms[parts[1]]["service_zones"]):
            raise ValueError(f"未知室内服务区 {ref}")


class Custody:
    """同一订单只消费一次原始凭据。拒绝错单、过期签收、越级到达及跨层跳转。"""

    def __init__(self, order, case, rooms):
        self.order = order
        self.route = case["route"]
        self.rooms = rooms
        self.issuer = "pharmacist" if case["cargo"] == "medicine" else "kitchen"
        self.recipient = case["handoff"]
        self.deadline = case["budget_s"]
        self.state = "awaiting_pickup"
        self.next_checkpoint = 0
        self.blocked = False
        self.time = -1
        self.refs = set()

    def _arrive(self, checkpoint):
        if self.blocked:
            raise ValueError("尚未解除通行阻塞")
        if self.state == "returning":
            if checkpoint != self.route[0]:
                raise ValueError("退回必须回到原交付方")
            return "awaiting_reclaim"
        if self.state not in {"awaiting_pickup", "carrying"} or checkpoint != self.route[self.next_checkpoint]:
            raise ValueError("到达回执与当前行程不匹配")
        if self.next_checkpoint:
            start = self.route[self.next_checkpoint - 1].split(".")
            end = checkpoint.split(".")
            if (start[:2] == end[:2] and start[0] == "indoor" and start != end
                    and self.rooms[start[1]]["expect"] == "disconnected"):
                raise ValueError("实景导航网不连通，拒绝跨岛到达")
        self.next_checkpoint += 1
        if self.next_checkpoint == 1:
            return "awaiting_authorization"
        return "awaiting_recipient" if self.next_checkpoint == len(self.route) else "carrying"

    def _transition(self, signal, checkpoint, now):
        state = self.state
        if state in TERMINAL:
            raise ValueError("订单已终结")
        if signal in DAMAGED and state in IN_CUSTODY | {"returning", "awaiting_reclaim"}:
            return "isolated"
        if state == "isolated":
            if signal == self.issuer + ".secured":
                return "quarantined"
            raise ValueError("异常封装只能由原交付方安全接管")
        if signal == "timer.expired" and now < self.deadline:
            raise ValueError("不能提前宣布超时")
        if state not in {"returning", "awaiting_reclaim"} and now >= self.deadline:
            if signal != "timer.expired":
                raise ValueError("订单到期，必须先记录超时处理")
            return "returning" if state in IN_CUSTODY else "refused"
        if signal == "order.cancelled" and state not in {"returning", "awaiting_reclaim"}:
            return "returning" if state in IN_CUSTODY else "refused"
        if signal == "recipient.mismatch" and state in {"awaiting_recipient", "verified"}:
            return "returning"
        if signal in DENIED | DAMAGED and state in {
                "awaiting_authorization", "awaiting_release", "awaiting_seal", "loading"}:
            return "refused"
        if signal == "nav.arrived":
            return self._arrive(checkpoint)
        if signal in {"nav.blocked", "nav.resumed"} and state in {"carrying", "returning"}:
            if self.blocked == (signal == "nav.blocked"):
                raise ValueError("阻塞与恢复回执次序错误")
            self.blocked = not self.blocked
            return state
        transitions = {
            "awaiting_authorization": ("order.authorized", "awaiting_release"),
            "awaiting_release": (self.issuer + ".released", "awaiting_seal"),
            "awaiting_seal": ("seal.checked", "loading"),
            "loading": ("staff.loaded", "securing"),
            "securing": ("pod.locked", "carrying"),
            "awaiting_recipient": (self.recipient + (".authorized" if self.recipient == "locker" else ".verified"),
                                   "verified"),
            "verified": (self.recipient + (".closed" if self.recipient == "locker" else ".received"), "delivered"),
            "awaiting_reclaim": (self.issuer + ".reclaimed", "returned"),
        }
        if state not in transitions or transitions[state][0] != signal:
            raise ValueError(f"交接阶段 {state} 不接受回执 {signal}")
        return transitions[state][1]

    def apply(self, item):
        now = item["sim_time_s"]
        ref = item["evidence_ref"]
        if item["order_ref"] != self.order or not ref.strip() or ref in self.refs:
            raise ValueError("订单或凭据不匹配，禁止串单与重复使用")
        if not math.isfinite(now) or now < 0 or now < self.time:
            raise ValueError("回执时间非有限或倒序")
        state = self._transition(item["signal"], item.get("checkpoint"), now)
        self.state = state
        self.refs.add(ref)
        self.time = now
        return state


def timeline(name, case):
    """只用于契约自验，显式标为编排输入，不替代外部执行业务凭据。"""
    for i, (t, signal, *location) in enumerate(case["timeline"]):
        item = dict(order_ref=name, sim_time_s=t, signal=signal, evidence_ref=f"errands.json#/cases/{name}/timeline/{i}")
        if location:
            item["checkpoint"] = location[0]
        yield item


def evaluate(name, case, receipts, rooms):
    custody = Custody(name, case, rooms)
    trace = [custody.apply(item) for item in receipts]
    return dict(order_ref=name, state=custody.state, received=len(trace), reached=custody.next_checkpoint,
                blocked=custody.blocked, last_s=custody.time if trace else None, trace=trace,
                delivered=custody.state == "delivered", terminal=custody.state in TERMINAL)


def review_errands(config: Path, *, name=None, log=None):
    """可传入一集外部回执。该路径只核查实际记录，不把预排结果补入缺失环节。"""
    from jsonschema import Draft202012Validator

    plans = load_json(config / "errands.json")
    validate_scenario(config, plans)
    cases = plans["cases"]
    stops = {s["id"] for s in load_json(config / "community.json")["stops"]}
    rooms = load_json(config / "indoor.json")["rooms"]
    for case in cases.values():
        validate_route(case, stops, rooms)
    if name is not None and name not in cases:
        raise ValueError("未知配送剧本")
    if log is not None:
        if name is None:
            raise ValueError("核查单集回执时请指定有效剧本")
        schema = load_json(config / "scenario.schema.json")
        validator = Draft202012Validator({"$defs": schema["$defs"], "$ref": "#/$defs/observed_receipt"})
        items = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        for item in items:
            validator.validate(item)
        return dict(mode="observed_receipts", result=evaluate(name, cases[name], items, rooms))
    results = []
    for key in ([name] if name else cases):
        case = cases[key]
        result = evaluate(key, case, timeline(key, case), rooms)
        if result["state"] != case["expected"]:
            raise ValueError(f"{key} 的业务终态不符")
        results.append(result)
    return dict(mode="contract_only", physical_execution=False, cases=results)
