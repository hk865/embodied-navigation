"""具身导航的异步哨兵、单轮决策传输与动作代次管理。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import inspect
import json
import math
from pathlib import Path
import socket
import threading
import time
from typing import Any, Callable, Iterable

from embodied_navigation.agent.contracts.fast_harness import FastSelectorVerdict
from embodied_navigation.agent.runtime.llm_transport import (
    DecisionCancelledError,
    DecisionHttpStatusError,
    JsonDecisionTransport,
    RequestCancelToken,
)
from embodied_navigation.common.llm_config import LlmClientConfig, encode_image_part, finite_float


VALID_SENTINEL_ACTS = ("CONT", "PREEMPT", "CANCEL", "STOP", "SPIN")
FAST_SELECTOR_MIN_MAX_TOKENS = 64

_EMPTY = object()

_SYSTEM_PROMPT = (
    "You are an embodied navigation safety sentinel. "
    "Decide CONT (keep course), PREEMPT (switch to a better F*/W* candidate), "
    "STOP (imminent collision or confirmed entrapment ONLY), or SPIN (in-place active SLAM loop spin). "
    "Never output STOP solely because nav.phase is brake/idle or candidates is empty; "
    "if turning_circle.safe is true and no imminent obstacle blocks the robot, output CONT. "
    "When two images are attached, image 1 is the front RGB view and image 2 is "
    "the local top-down occupancy map with F*/W* candidates. "
    'Reply ONLY with 1 compact JSON line: {"act":"CONT"|"PREEMPT"|"STOP"|"SPIN",'
    '"target_id":null|"F1"|"W1","reason":"short"}.'
)


@dataclass(frozen=True)
class SentinelVerdict:
    """记录哨兵动作、延迟、帧编号、动作代次和回退标志。"""

    act: str
    target_id: str | None = None
    reason: str = ""
    latency_ms: float = 0.0
    fallback: bool = False
    frame_seq: int | None = None
    action_epoch: int | None = None


class ActiveSlamSpinTracker:
    """在连续状态轮询中去重主动回环的原地旋转建议。"""

    def __init__(
        self,
        *,
        min_retry_travel_delta_m: float = 5.0,
        min_retry_keyframe_delta: int = 5,
        min_cooldown_s: float = 10.0,
    ) -> None:
        self.min_retry_travel_delta_m = finite_float(
            min_retry_travel_delta_m, "min_retry_travel_delta_m"
        )
        if self.min_retry_travel_delta_m < 0.0:
            raise ValueError("min_retry_travel_delta_m must be non-negative")
        if isinstance(min_retry_keyframe_delta, bool) or not isinstance(
            min_retry_keyframe_delta, int
        ) or min_retry_keyframe_delta < 0:
            raise ValueError("min_retry_keyframe_delta must be a non-negative integer")
        self.min_retry_keyframe_delta = min_retry_keyframe_delta
        self.min_cooldown_s = finite_float(min_cooldown_s, "min_cooldown_s")
        if self.min_cooldown_s < 0.0:
            raise ValueError("min_cooldown_s must be non-negative")

        self.in_flight_spin: bool = False
        self.last_spin_keyframe_count: int | None = None
        self.last_spin_loops: int | None = None
        self.last_spin_travel_m: float | None = None
        self.last_spin_time_s: float | None = None

    def mark_spin_started(
        self,
        *,
        keyframes: int | None = None,
        loops: int | None = None,
        travel_m: float | None = None,
        now_s: float | None = None,
    ) -> None:
        self.in_flight_spin = True
        if keyframes is not None and not isinstance(keyframes, bool):
            self.last_spin_keyframe_count = int(keyframes)
        if loops is not None and not isinstance(loops, bool):
            self.last_spin_loops = int(loops)
        self.last_spin_travel_m = _safe_optional_float(travel_m)
        self.last_spin_time_s = _safe_optional_float(now_s)

    def mark_spin_finished(self) -> None:
        self.in_flight_spin = False

    def assess(
        self,
        backend_status: dict[str, Any] | None,
        *,
        max_travel_since_loop_m: float = 20.0,
        max_loop_age_s: float = 180.0,
        now_s: float | None = None,
    ) -> dict[str, Any]:
        health = active_slam_health(
            backend_status,
            max_travel_since_loop_m=max_travel_since_loop_m,
            max_loop_age_s=max_loop_age_s,
        )
        status_dict = backend_status if isinstance(backend_status, dict) else {}
        keyframes = status_dict.get("keyframes")
        if isinstance(keyframes, bool) or not isinstance(keyframes, int):
            keyframes = None
        loops = status_dict.get("loops")
        if isinstance(loops, bool) or not isinstance(loops, int):
            loops = None
        travel_m = health["travel_since_last_loop_m"]

        if health["status"] != "needs_active_loop":
            if health["status"] == "healthy" and not self.in_flight_spin:
                self.last_spin_keyframe_count = None
                self.last_spin_loops = None
                self.last_spin_travel_m = None
                self.last_spin_time_s = None
            return dict(health, should_trigger_spin=False, suppressed_reason=None)

        if self.in_flight_spin:
            return dict(
                health,
                recommended_action="none",
                should_trigger_spin=False,
                suppressed_reason="spin_in_flight",
            )

        if (
            self.last_spin_keyframe_count is not None
            or self.last_spin_travel_m is not None
            or self.last_spin_time_s is not None
        ):
            kf_ok = (
                keyframes is not None
                and self.last_spin_keyframe_count is not None
                and (keyframes - self.last_spin_keyframe_count) >= self.min_retry_keyframe_delta
            )
            travel_ok = (
                travel_m is not None
                and self.last_spin_travel_m is not None
                and (travel_m - self.last_spin_travel_m) >= self.min_retry_travel_delta_m
            )
            time_ok = (
                now_s is not None
                and self.last_spin_time_s is not None
                and (float(now_s) - self.last_spin_time_s) >= self.min_cooldown_s
            )
            loop_changed = (
                loops is not None
                and self.last_spin_loops is not None
                and loops != self.last_spin_loops
            )
            if not (loop_changed or (kf_ok and travel_ok) or (time_ok and (kf_ok or travel_ok))):
                return dict(
                    health,
                    recommended_action="none",
                    should_trigger_spin=False,
                    suppressed_reason="duplicate_spin_state",
                )

        return dict(health, should_trigger_spin=True, suppressed_reason=None)


def active_slam_health(
    backend_status: dict[str, Any] | None,
    *,
    max_travel_since_loop_m: float = 20.0,
    max_loop_age_s: float = 180.0,
    spin_tracker: ActiveSlamSpinTracker | None = None,
    now_s: float | None = None,
) -> dict[str, Any]:
    """根据后端闭环的行程与时间判断当前健康状态。"""
    max_travel = finite_float(max_travel_since_loop_m, "max_travel_since_loop_m")
    max_age = finite_float(max_loop_age_s, "max_loop_age_s")
    if max_travel <= 0.0:
        raise ValueError("max_travel_since_loop_m must be positive")
    if max_age <= 0.0:
        raise ValueError("max_loop_age_s must be positive")

    if spin_tracker is not None:
        return spin_tracker.assess(
            backend_status,
            max_travel_since_loop_m=max_travel,
            max_loop_age_s=max_age,
            now_s=now_s,
        )

    status = backend_status if isinstance(backend_status, dict) else {}
    nested = status.get("stats")
    stats = nested if isinstance(nested, dict) else status

    mode = stats.get("mode") or status.get("mode")
    prior_map_declared = bool(
        mode == "prior_localization"
        or status.get("prior_map") is not None
        or (
            mode != "mapping"
            and "travel_m" in stats
            and stats.get("travel_m") is None
            and stats.get("travel_since_last_loop_m") is None
            and stats.get("last_loop_age_s") is None
            and "zupt_active" in stats
        )
    )

    raw_travel = stats.get("travel_since_last_loop_m")
    if raw_travel is None:
        raw_travel = status.get("travel_since_last_loop_m")
    raw_age = stats.get("last_loop_age_s")
    if raw_age is None:
        raw_age = status.get("last_loop_age_s")

    travel_m = _safe_optional_float(raw_travel)
    age_s = _safe_optional_float(raw_age)

    if prior_map_declared:
        health_status = "prior_localization"
        needs_loop = False
    elif travel_m is None and age_s is None:
        health_status = "unknown"
        needs_loop = False
    elif (travel_m is not None and travel_m > max_travel) or (
        age_s is not None and age_s > max_age
    ):
        health_status = "needs_active_loop"
        needs_loop = True
    else:
        health_status = "healthy"
        needs_loop = False

    return {
        "status": health_status,
        "needs_active_loop": bool(needs_loop),
        "recommended_action": "active_relocalize_spin" if needs_loop else "none",
        "travel_since_last_loop_m": travel_m,
        "last_loop_age_s": age_s,
    }


def _safe_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _round_seq(values: Any, digits: int = 2) -> list[float] | None:
    if not isinstance(values, (list, tuple)):
        return None
    rounded: list[float] = []
    for item in values:
        num = _safe_optional_float(item)
        if num is None:
            return None
        rounded.append(round(num, digits))
    return rounded


def _candidate_ids_from(candidates: Iterable[dict[str, Any]] | None) -> list[str]:
    if not candidates:
        return []
    ids: list[str] = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        cid = item.get("id")
        if isinstance(cid, str) and cid.strip():
            ids.append(cid.strip())
        if len(ids) >= 10:
            break
    return ids


def _compact_candidates(candidates: Iterable[dict[str, Any]] | None) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    if not candidates:
        return compact
    for item in candidates:
        if not isinstance(item, dict):
            continue
        cid = item.get("id")
        if not isinstance(cid, str) or not cid.strip():
            continue
        entry: dict[str, Any] = {"id": cid.strip()}
        if "kind" in item:
            entry["kind"] = item["kind"]
        xy = _round_seq(item.get("xy") or item.get("goal_xyz_m"), 2)
        if xy is not None:
            entry["xy"] = xy[:2]
        dist = _safe_optional_float(item.get("dist_m", item.get("distance_m")))
        if dist is not None:
            entry["d"] = round(dist, 2)
        clr = _safe_optional_float(item.get("clearance_m"))
        if clr is not None:
            entry["clr"] = round(clr, 2)
        compact.append(entry)
        if len(compact) >= 10:
            break
    return compact


def _compact_memory_l0(raw_l0: dict[str, Any]) -> dict[str, Any]:
    raw_rev = raw_l0.get("map_revision", raw_l0.get("rev", 0))
    if isinstance(raw_rev, bool) or not isinstance(raw_rev, (int, float)):
        rev = 0
    else:
        rev = int(raw_rev) if math.isfinite(float(raw_rev)) else 0

    floors: list[dict[str, Any]] = []
    raw_floors = raw_l0.get("floors")
    if isinstance(raw_floors, (list, tuple)):
        for fl in raw_floors[:4]:
            if not isinstance(fl, dict):
                continue
            entry: dict[str, Any] = {}
            fid = fl.get("id", fl.get("floor_id"))
            if isinstance(fid, str) and fid.strip():
                entry["id"] = fid.strip()[:32]
            z_val = _safe_optional_float(fl.get("z", fl.get("z_mean_m")))
            if z_val is not None:
                entry["z"] = round(z_val, 2)
            r_cnt = fl.get("rooms")
            if isinstance(r_cnt, int) and not isinstance(r_cnt, bool):
                entry["rooms"] = r_cnt
            floors.append(entry)

    rooms: list[dict[str, Any]] = []
    raw_rooms = raw_l0.get("rooms")
    if isinstance(raw_rooms, (list, tuple)):
        for rm in raw_rooms[:8]:
            if not isinstance(rm, dict):
                continue
            entry = {}
            rid = rm.get("id", rm.get("room_id"))
            if isinstance(rid, str) and rid.strip():
                entry["id"] = rid.strip()[:32]
            fid = rm.get("f", rm.get("floor_id"))
            if isinstance(fid, str) and fid.strip():
                entry["f"] = fid.strip()[:24]
            xy = _round_seq(rm.get("c", rm.get("centroid_xyz")), 1)
            if xy is not None:
                entry["c"] = xy[:2]
            obj_cnt = rm.get("o", rm.get("object_count"))
            if isinstance(obj_cnt, int) and not isinstance(obj_cnt, bool):
                entry["o"] = obj_cnt
            alias = rm.get("a", rm.get("alias"))
            if isinstance(alias, str) and alias.strip():
                entry["a"] = alias.strip()[:32]
            rooms.append(entry)

    compact: dict[str, Any] = {"rev": rev, "floors": floors, "rooms": rooms}
    fail_cnt = raw_l0.get("fail_cnt")
    if isinstance(fail_cnt, int) and not isinstance(fail_cnt, bool):
        compact["fail_cnt"] = fail_cnt

    def _encoded_size(obj: dict[str, Any]) -> int:
        return len(json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8"))

    while _encoded_size(compact) > 1024:
        if compact["rooms"]:
            compact["rooms"].pop()
        elif compact["floors"]:
            compact["floors"].pop()
        elif "fail_cnt" in compact:
            compact.pop("fail_cnt", None)
        else:
            break
    return compact


def build_visual_first_messages(
    observation_summary: dict[str, Any] | None,
    candidates: Iterable[dict[str, Any]] | None,
    backend_health: dict[str, Any] | None,
    *,
    rgb_path: str | Path | None = None,
    local_map_path: str | Path | None = None,
    supports_vision: bool = True,
    allowed_image_roots: Iterable[str | Path] | None = None,
) -> list[dict[str, Any]]:
    """为哨兵生成紧凑的提示词，按需附上观测图像与局部地图。"""
    obs = observation_summary if isinstance(observation_summary, dict) else {}
    pose = obs.get("pose") if isinstance(obs.get("pose"), dict) else {}
    waypoints = obs.get("waypoints") if isinstance(obs.get("waypoints"), dict) else {}
    turning = obs.get("turning_circle") if isinstance(obs.get("turning_circle"), dict) else {}

    pose_compact = {
        "xyz": _round_seq(pose.get("position_xyz_m") or obs.get("position_xyz_m"), 2),
        "yaw": _safe_optional_float(
            round(float(pose["yaw_rad"]), 2)
            if _safe_optional_float(pose.get("yaw_rad")) is not None
            else _safe_optional_float(obs.get("yaw_rad"))
        ),
    }
    nav_compact = {
        "seq": waypoints.get("active_seq"),
        "phase": waypoints.get("phase"),
        "dist_m": (
            round(float(waypoints["distance_to_goal_m"]), 2)
            if _safe_optional_float(waypoints.get("distance_to_goal_m")) is not None
            else None
        ),
    }
    tc_compact = {
        "safe": turning.get("safe"),
        "min_d": turning.get("min_obstacle_dist_m"),
        "obs": turning.get("obstacle_count"),
    }
    health = backend_health if isinstance(backend_health, dict) else {}
    slam_compact = {
        "status": health.get("status", "unknown"),
        "need_loop": bool(health.get("needs_active_loop", False)),
        "rec": health.get("recommended_action", "none"),
        "travel_m": health.get("travel_since_last_loop_m"),
        "age_s": health.get("last_loop_age_s"),
    }

    image_parts: list[dict[str, Any]] = []
    image_labels: list[str] = []
    if supports_vision:
        if rgb_path is not None:
            rgb_part = encode_image_part(rgb_path, allowed_roots=allowed_image_roots)
            if rgb_part is not None:
                image_parts.append(rgb_part)
                image_labels.append("front_rgb")
        if local_map_path is not None:
            map_part = encode_image_part(
                local_map_path, allowed_roots=allowed_image_roots
            )
            if map_part is not None:
                image_parts.append(map_part)
                image_labels.append("local_topdown_candidates")

    payload: dict[str, Any] = {
        "pose": pose_compact,
        "nav": nav_compact,
        "turning_circle": tc_compact,
        "candidates": _compact_candidates(candidates),
        "slam_health": slam_compact,
    }
    if isinstance(obs.get("memory_l0"), dict):
        payload["memory_l0"] = _compact_memory_l0(obs["memory_l0"])
    if obs.get("all_candidates_blacklisted") is True:
        payload["all_candidates_blacklisted"] = True
    if image_labels:
        payload["images"] = image_labels
    user_text = json.dumps(payload, separators=(",", ":"), allow_nan=False)

    if image_parts:
        user_content: Any = [{"type": "text", "text": user_text}, *image_parts]
    else:
        user_content = user_text

    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    for index, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(text[index:])
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def parse_sentinel_verdict(
    raw_text: str | None,
    *,
    latency_ms: float = 0.0,
    valid_candidate_ids: Iterable[str] | None = None,
    frame_seq: int | None = None,
    action_epoch: int | None = None,
) -> SentinelVerdict:
    """解析模型决策；无效目标或异常输出回退为继续当前动作。"""
    latency = float(latency_ms) if math.isfinite(float(latency_ms)) else 0.0
    if not isinstance(raw_text, str) or not raw_text.strip():
        return SentinelVerdict(
            act="CONT",
            target_id=None,
            reason="empty_response",
            latency_ms=latency,
            fallback=True,
            frame_seq=frame_seq,
            action_epoch=action_epoch,
        )
    obj = _extract_json_object(raw_text)
    if obj is None:
        return SentinelVerdict(
            act="CONT",
            target_id=None,
            reason="malformed_json",
            latency_ms=latency,
            fallback=True,
            frame_seq=frame_seq,
            action_epoch=action_epoch,
        )
    act = str(obj.get("act", "")).strip().upper()
    if act not in VALID_SENTINEL_ACTS:
        return SentinelVerdict(
            act="CONT",
            target_id=None,
            reason=f"invalid_act:{act or 'missing'}",
            latency_ms=latency,
            fallback=True,
            frame_seq=frame_seq,
            action_epoch=action_epoch,
        )

    raw_target = obj.get("target_id")
    if act == "PREEMPT":
        if not isinstance(raw_target, str) or not raw_target.strip():
            return SentinelVerdict(
                act="CONT",
                target_id=None,
                reason="invalid_preempt_target",
                latency_ms=latency,
                fallback=True,
                frame_seq=frame_seq,
                action_epoch=action_epoch,
            )
        target_id = raw_target.strip()
        if valid_candidate_ids is not None:
            allowed = {
                cid.strip()
                for cid in valid_candidate_ids
                if isinstance(cid, str) and cid.strip()
            }
            if target_id not in allowed:
                return SentinelVerdict(
                    act="CONT",
                    target_id=None,
                    reason=f"unknown_preempt_target:{target_id}",
                    latency_ms=latency,
                    fallback=True,
                    frame_seq=frame_seq,
                    action_epoch=action_epoch,
                )
    else:
        target_id = None

    reason = str(obj.get("reason", "")).strip()[:160]
    return SentinelVerdict(
        act=act,
        target_id=target_id,
        reason=reason,
        latency_ms=latency,
        fallback=False,
        frame_seq=frame_seq,
        action_epoch=action_epoch,
    )


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    reason = getattr(exc, "reason", None)
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return True
    if isinstance(reason, str) and "timed out" in reason.lower():
        return True
    return "timed out" in str(exc).lower()


class FastSentinelClient:
    """通过兼容 OpenAI 的接口获取低延迟哨兵决策。"""

    def __init__(
        self,
        config: LlmClientConfig,
        *,
        allowed_image_roots: Iterable[str | Path] | None = None,
    ) -> None:
        self.config = config
        self.transport = JsonDecisionTransport(config)
        self.allowed_image_roots = (
            tuple(Path(root) for root in allowed_image_roots)
            if allowed_image_roots is not None
            else None
        )
        self.last_request_modalities: dict[str, Any] = {
            "images": [],
            "has_memory_l0": False,
            "l0_rev": None,
        }

    def _record_modalities_from_messages(self, messages: list[dict[str, Any]]) -> None:
        images: list[str] = []
        has_memory_l0 = False
        l0_rev: int | None = None
        if messages and isinstance(messages[-1], dict):
            content = messages[-1].get("content")
            text_part = ""
            image_count = 0
            if isinstance(content, str):
                text_part = content
            elif isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "text" and not text_part:
                        text_part = str(block.get("text", ""))
                    elif btype == "image_url":
                        image_count += 1
            if text_part:
                try:
                    parsed = json.loads(text_part)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict):
                    raw_imgs = parsed.get("images")
                    if isinstance(raw_imgs, list):
                        images = [str(item) for item in raw_imgs if isinstance(item, str)]
                    l0 = parsed.get("memory_l0")
                    if isinstance(l0, dict):
                        has_memory_l0 = True
                        raw_rev = l0.get("rev")
                        if isinstance(raw_rev, int) and not isinstance(raw_rev, bool):
                            l0_rev = raw_rev
            if not images and image_count > 0:
                images = [f"image_{i}" for i in range(image_count)]
        self.last_request_modalities = {
            "images": images,
            "has_memory_l0": has_memory_l0,
            "l0_rev": l0_rev,
        }

    def build_request_body(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """构造哨兵单轮补全的请求体。"""
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "stream": self.config.stream,
        }
        if self.config.provider == "deepseek":
            body["thinking"] = {"type": "disabled"}
        elif self.config.provider in ("qwen", "qwen3.8-flash"):
            body["enable_thinking"] = False
        if self.config.extra_body:
            body.update(self.config.extra_body)
        return body

    def evaluate_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        valid_candidate_ids: Iterable[str] | None = None,
        frame_seq: int | None = None,
        action_epoch: int | None = None,
        deadline_monotonic: float | None = None,
        cancel_token: RequestCancelToken | None = None,
    ) -> SentinelVerdict:
        """发送预组装消息，传输失败时继续当前动作。"""
        self._record_modalities_from_messages(messages)
        t0 = time.perf_counter()
        deadline = deadline_monotonic if deadline_monotonic is not None else time.monotonic() + self.config.timeout_s
        try:
            text = self.transport.complete(
                self.build_request_body(messages), deadline=deadline, cancel_token=cancel_token,
                is_complete=lambda value: _extract_json_object(value) is not None,
            )
            return parse_sentinel_verdict(
                text, latency_ms=(time.perf_counter() - t0) * 1000.0,
                valid_candidate_ids=valid_candidate_ids, frame_seq=frame_seq, action_epoch=action_epoch,
            )
        except DecisionCancelledError:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return SentinelVerdict(
                act="CONT",
                target_id=None,
                reason="cancelled",
                latency_ms=latency_ms,
                fallback=True,
                frame_seq=frame_seq,
                action_epoch=action_epoch,
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if cancel_token is not None and cancel_token.is_cancelled:
                reason = "cancelled"
            elif isinstance(exc, DecisionHttpStatusError):
                reason = f"client_error:HTTP_{exc.status}"
            elif _is_timeout_error(exc):
                reason = f"timeout:{type(exc).__name__}"
            else:
                reason = f"client_error:{type(exc).__name__}"
            return SentinelVerdict(
                act="CONT",
                target_id=None,
                reason=reason,
                latency_ms=latency_ms,
                fallback=True,
                frame_seq=frame_seq,
                action_epoch=action_epoch,
            )

    def evaluate(
        self,
        observation_summary: dict[str, Any] | None,
        candidates: Iterable[dict[str, Any]] | None,
        backend_health: dict[str, Any] | None,
        *,
        rgb_path: str | Path | None = None,
        local_map_path: str | Path | None = None,
        frame_seq: int | None = None,
        action_epoch: int | None = None,
        deadline_monotonic: float | None = None,
        cancel_token: RequestCancelToken | None = None,
    ) -> SentinelVerdict:
        """根据服务的视觉能力组装观测与候选并执行评估。"""
        candidate_list = list(candidates) if candidates is not None else None
        candidate_ids = (
            _candidate_ids_from(candidate_list) if candidate_list is not None else None
        )
        messages = build_visual_first_messages(
            observation_summary,
            candidate_list,
            backend_health,
            rgb_path=rgb_path,
            local_map_path=local_map_path,
            supports_vision=bool(self.config.supports_vision),
            allowed_image_roots=self.allowed_image_roots,
        )
        return self.evaluate_messages(
            messages,
            valid_candidate_ids=candidate_ids,
            frame_seq=frame_seq,
            action_epoch=action_epoch,
            deadline_monotonic=deadline_monotonic,
            cancel_token=cancel_token,
        )

    def evaluate_fast_selector(
        self,
        messages: list[dict[str, Any]],
        *,
        playbooks: dict[str, Any] | None = None,
        fallback_playbook_id: str = "NOOP",
        action_epoch: int = 0,
        state_epoch: int = 0,
        frame_seq: int = 0,
        capture_time_s: float = 0.0,
        deadline_monotonic: float | None = None,
        cancel_token: RequestCancelToken | None = None,
    ) -> FastSelectorVerdict:
        """发送三段式快选消息，强制 `max_tokens >= FAST_SELECTOR_MIN_MAX_TOKENS` 防截断。"""
        from embodied_navigation.agent.contracts.fast_harness import DEFAULT_TACTICAL_PLAYBOOKS
        from embodied_navigation.agent.runtime.context_bundle import parse_fast_selector_verdict

        resolved_playbooks = (
            playbooks if playbooks is not None else DEFAULT_TACTICAL_PLAYBOOKS
        )
        body = self.build_request_body(messages)
        body["max_tokens"] = max(
            FAST_SELECTOR_MIN_MAX_TOKENS,
            int(body.get("max_tokens", self.config.max_tokens)),
        )
        deadline = (
            deadline_monotonic
            if deadline_monotonic is not None
            else time.monotonic() + self.config.timeout_s
        )
        t0 = time.perf_counter()
        try:
            raw_text = self.transport.complete(
                body,
                deadline=deadline,
                cancel_token=cancel_token,
                is_complete=lambda value: _extract_json_object(value) is not None,
            )
            return parse_fast_selector_verdict(
                raw_text,
                playbooks=resolved_playbooks,
                fallback_playbook_id=fallback_playbook_id,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                action_epoch=action_epoch,
                state_epoch=state_epoch,
                frame_seq=frame_seq,
                capture_time_s=capture_time_s,
            )
        except DecisionCancelledError:
            return FastSelectorVerdict(
                playbook_id=fallback_playbook_id,
                risk=0,
                reason_code="cancelled",
                action_epoch=action_epoch,
                state_epoch=state_epoch,
                frame_seq=frame_seq,
                capture_time_s=capture_time_s,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as exc:
            reason = (
                "timeout"
                if _is_timeout_error(exc)
                else f"err:{type(exc).__name__}"[:12]
            )
            return FastSelectorVerdict(
                playbook_id=fallback_playbook_id,
                risk=0,
                reason_code=reason,
                action_epoch=action_epoch,
                state_epoch=state_epoch,
                frame_seq=frame_seq,
                capture_time_s=capture_time_s,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )


def _percentile(sorted_vals: list[float], quantile: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(
        len(sorted_vals) - 1,
        max(0, int(math.ceil(quantile * len(sorted_vals)) - 1)),
    )
    return round(sorted_vals[idx], 3)


VALID_STALE_POLICIES = ("latest_submitted", "completed_watermark")


@dataclass(frozen=True)
class _QueuedDecisionJob:
    payload: Any
    frame_seq: int
    action_epoch: int | None
    candidate_ids: tuple[str, ...] | None
    deadline_monotonic: float | None
    capture_time_s: float | None = None


class AsyncDecisionRunner:
    """有界多路在飞（可配置并发）异步决策流水线，支持跨代次主动取消与乱序丢弃。"""

    def __init__(
        self,
        evaluator: FastSentinelClient | Callable[[Any], SentinelVerdict],
        *,
        stale_policy: str = "latest_submitted",
        max_verdict_age_s: float | None = None,
        max_future_skew_s: float = 0.05,
        clock_fn: Callable[[], float] | None = None,
        max_in_flight: int = 1,
    ) -> None:
        if stale_policy not in VALID_STALE_POLICIES:
            raise ValueError(
                f"stale_policy must be one of {VALID_STALE_POLICIES}, got {stale_policy!r}"
            )
        if isinstance(max_in_flight, bool) or not isinstance(max_in_flight, int) or max_in_flight < 1:
            raise ValueError("max_in_flight must be a positive integer")
        resolved_max_age: float | None = None
        if max_verdict_age_s is not None:
            resolved_max_age = finite_float(max_verdict_age_s, "max_verdict_age_s")
            if resolved_max_age <= 0.0:
                raise ValueError("max_verdict_age_s must be positive")
        resolved_future_skew = finite_float(max_future_skew_s, "max_future_skew_s")
        if resolved_future_skew < 0.0:
            raise ValueError("max_future_skew_s must be non-negative")
        self._evaluator = evaluator
        self._callable_accepts_cancel = False
        if not isinstance(evaluator, FastSentinelClient) and callable(evaluator):
            try:
                params = inspect.signature(evaluator).parameters
                self._callable_accepts_cancel = "cancel_token" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                self._callable_accepts_cancel = False
        self._stale_policy = stale_policy
        self._max_verdict_age_s = resolved_max_age
        self._max_future_skew_s = resolved_future_skew
        self._clock_fn = clock_fn if clock_fn is not None else time.monotonic
        self._max_in_flight = int(max_in_flight)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending_queue: deque[_QueuedDecisionJob] = deque()
        self._latest_verdict: SentinelVerdict | FastSelectorVerdict | None = None
        self._latest_verdict_capture_time_s: float | None = None
        self._latencies_ms: deque[float] = deque(maxlen=1000)
        self._decision_ages_ms: deque[float] = deque(maxlen=1000)
        self._output_gaps_ms: deque[float] = deque(maxlen=1000)
        self._max_output_gap_ms: float = 0.0
        self._last_output_time_s: float | None = None
        self._first_submit_time_s: float | None = None
        self._accepted_outputs: int = 0
        self._calls = 0
        self._timeouts = 0
        self._dropped_stale = 0
        self._stale_completed_dropped = 0
        self._stale_latest_dropped = 0
        self._expired_verdicts_dropped = 0
        self._future_verdicts_dropped = 0
        self._cancelled_stale_epochs = 0
        self._closed = False
        self._next_frame_seq = 0
        self._next_job_id = 0
        self._latest_submitted_frame_seq = 0
        self._latest_submitted_action_epoch: int | None = None
        self._latest_completed_frame_seq = 0
        self._latest_completed_action_epoch: int | None = None
        self._in_flight: dict[int, tuple[_QueuedDecisionJob, RequestCancelToken]] = {}
        self._threads: list[threading.Thread] = []
        for idx in range(self._max_in_flight):
            t_name = (
                "sentinel-async-runner"
                if self._max_in_flight == 1
                else f"sentinel-async-runner-{idx}"
            )
            thread = threading.Thread(
                target=self._worker_loop,
                name=t_name,
                daemon=True,
            )
            thread.start()
            self._threads.append(thread)
        self._thread = self._threads[0]

    def _run_one(
        self, job: _QueuedDecisionJob, cancel_token: RequestCancelToken
    ) -> SentinelVerdict:
        payload = job.payload
        t0 = time.perf_counter()
        try:
            if isinstance(self._evaluator, FastSentinelClient):
                if isinstance(payload, list):
                    return self._evaluator.evaluate_messages(
                        payload,
                        valid_candidate_ids=job.candidate_ids,
                        frame_seq=job.frame_seq,
                        action_epoch=job.action_epoch,
                        deadline_monotonic=job.deadline_monotonic,
                        cancel_token=cancel_token,
                    )
                if isinstance(payload, dict) and "messages" in payload:
                    return self._evaluator.evaluate_messages(
                        payload["messages"],
                        valid_candidate_ids=job.candidate_ids,
                        frame_seq=job.frame_seq,
                        action_epoch=job.action_epoch,
                        deadline_monotonic=job.deadline_monotonic,
                        cancel_token=cancel_token,
                    )
                if isinstance(payload, dict):
                    obs = payload.get("observation_summary")
                    if obs is None:
                        obs = payload.get("observation")
                    return self._evaluator.evaluate(
                        obs,
                        payload.get("candidates"),
                        payload.get("backend_health"),
                        rgb_path=payload.get("rgb_path"),
                        local_map_path=payload.get("local_map_path"),
                        frame_seq=job.frame_seq,
                        action_epoch=job.action_epoch,
                        deadline_monotonic=job.deadline_monotonic,
                        cancel_token=cancel_token,
                    )
                raise TypeError("unsupported sentinel payload type")
            if self._callable_accepts_cancel:
                result = self._evaluator(payload, cancel_token=cancel_token)
            else:
                result = self._evaluator(payload)
            if isinstance(result, FastSelectorVerdict):
                resolved_seq = job.frame_seq if result.frame_seq <= 0 else result.frame_seq
                resolved_epoch = (
                    job.action_epoch
                    if (result.action_epoch == 0 and job.action_epoch is not None)
                    else result.action_epoch
                )
                if resolved_seq != result.frame_seq or resolved_epoch != result.action_epoch:
                    return FastSelectorVerdict(
                        playbook_id=result.playbook_id,
                        risk=result.risk,
                        target_id=result.target_id,
                        reason_code=result.reason_code,
                        action_epoch=resolved_epoch,
                        state_epoch=result.state_epoch,
                        frame_seq=resolved_seq,
                        capture_time_s=(
                            result.capture_time_s
                            if result.capture_time_s > 0.0
                            else (job.capture_time_s or 0.0)
                        ),
                        latency_ms=result.latency_ms,
                        escalate=result.escalate,
                    )
                return result
            if not isinstance(result, SentinelVerdict):
                raise TypeError("evaluator must return SentinelVerdict or FastSelectorVerdict")
            if result.frame_seq is None or result.action_epoch is None:
                return SentinelVerdict(
                    act=result.act,
                    target_id=result.target_id,
                    reason=result.reason,
                    latency_ms=result.latency_ms,
                    fallback=result.fallback,
                    frame_seq=job.frame_seq if result.frame_seq is None else result.frame_seq,
                    action_epoch=(
                        job.action_epoch
                        if result.action_epoch is None
                        else result.action_epoch
                    ),
                )
            return result
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            prefix = "timeout" if _is_timeout_error(exc) else "runner_error"
            return SentinelVerdict(
                act="CONT",
                target_id=None,
                reason=f"{prefix}:{type(exc).__name__}",
                latency_ms=latency_ms,
                fallback=True,
                frame_seq=job.frame_seq,
                action_epoch=job.action_epoch,
            )

    def _record_accepted_output_locked(
        self,
        job: _QueuedDecisionJob,
        verdict: SentinelVerdict,
        now_check: float,
    ) -> None:
        """在持锁状态下登记有效输出并更新决策年龄与连续输出间隔统计。"""
        self._latest_verdict = verdict
        self._latest_verdict_capture_time_s = job.capture_time_s
        self._accepted_outputs += 1
        age_ms = (
            max(0.0, (now_check - job.capture_time_s) * 1000.0)
            if job.capture_time_s is not None
            else max(0.0, float(verdict.latency_ms))
        )
        self._decision_ages_ms.append(age_ms)
        if self._last_output_time_s is not None:
            gap_ms = max(0.0, (now_check - self._last_output_time_s) * 1000.0)
            self._output_gaps_ms.append(gap_ms)
            if gap_ms > self._max_output_gap_ms:
                self._max_output_gap_ms = gap_ms
        self._last_output_time_s = now_check

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._pending_queue and not self._closed:
                    self._cond.wait()
                if self._closed:
                    return
                job: _QueuedDecisionJob = self._pending_queue.popleft()
                self._next_job_id += 1
                job_id = self._next_job_id
                cancel_token = RequestCancelToken()
                self._in_flight[job_id] = (job, cancel_token)

            verdict = self._run_one(job, cancel_token)
            with self._cond:
                self._in_flight.pop(job_id, None)
                self._calls += 1
                is_fallback = bool(getattr(verdict, "fallback", False))
                verdict_reason = str(
                    getattr(verdict, "reason", getattr(verdict, "reason_code", "")) or ""
                )
                if is_fallback and "timeout" in verdict_reason.lower():
                    self._timeouts += 1
                self._latencies_ms.append(float(verdict.latency_ms))
                if self._closed:
                    return
                stale_epoch = (
                    job.action_epoch is not None
                    and self._latest_submitted_action_epoch is not None
                    and job.action_epoch < self._latest_submitted_action_epoch
                )
                now_check = float(self._clock_fn())
                future_capture = (
                    job.capture_time_s is not None
                    and job.capture_time_s > (now_check + self._max_future_skew_s)
                )
                expired_age = (
                    self._max_verdict_age_s is not None
                    and job.capture_time_s is not None
                    and (now_check - job.capture_time_s) > self._max_verdict_age_s
                )
                if self._stale_policy == "latest_submitted":
                    stale_frame = job.frame_seq < self._latest_submitted_frame_seq
                    if future_capture:
                        self._future_verdicts_dropped += 1
                    elif expired_age:
                        self._expired_verdicts_dropped += 1
                    elif stale_frame or stale_epoch:
                        self._stale_latest_dropped += 1
                    else:
                        self._record_accepted_output_locked(job, verdict, now_check)
                else:
                    eff_epoch = -1 if job.action_epoch is None else job.action_epoch
                    last_epoch = (
                        -1
                        if self._latest_completed_action_epoch is None
                        else self._latest_completed_action_epoch
                    )
                    if self._latest_completed_frame_seq == 0 and self._latest_completed_action_epoch is None:
                        stale_frame = False
                    else:
                        stale_frame = (eff_epoch, job.frame_seq) <= (
                            last_epoch,
                            self._latest_completed_frame_seq,
                        )
                    if not stale_epoch and not future_capture and not stale_frame:
                        self._latest_completed_frame_seq = job.frame_seq
                        if job.action_epoch is not None:
                            self._latest_completed_action_epoch = job.action_epoch
                    if future_capture:
                        self._future_verdicts_dropped += 1
                    elif expired_age:
                        self._expired_verdicts_dropped += 1
                    elif stale_frame or stale_epoch:
                        self._stale_completed_dropped += 1
                    else:
                        self._record_accepted_output_locked(job, verdict, now_check)

    def submit(
        self,
        payload: Any,
        *,
        frame_seq: int | None = None,
        action_epoch: int | None = None,
        candidate_ids: Iterable[str] | None = None,
        capture_time_s: float | None = None,
    ) -> bool:
        """将最新观测和动作代次提交至流水线槽位，并主动取消过期代次的在飞请求。"""
        resolved_candidates: tuple[str, ...] | None = None
        if candidate_ids is not None:
            resolved_candidates = tuple(
                cid.strip()
                for cid in candidate_ids
                if isinstance(cid, str) and cid.strip()
            )
        elif isinstance(payload, dict) and payload.get("candidates") is not None:
            resolved_candidates = tuple(_candidate_ids_from(payload.get("candidates")))

        resolved_capture_time = (
            finite_float(capture_time_s, "capture_time_s")
            if capture_time_s is not None
            else float(self._clock_fn())
        )
        deadline = (
            time.monotonic() + self._evaluator.config.timeout_s
            if isinstance(self._evaluator, FastSentinelClient)
            else None
        )

        tokens_to_cancel: list[RequestCancelToken] = []
        with self._cond:
            if self._closed:
                return False
            if resolved_capture_time > float(self._clock_fn()) + self._max_future_skew_s:
                self._future_verdicts_dropped += 1
                return False
            if frame_seq is None:
                self._next_frame_seq += 1
                resolved_seq = self._next_frame_seq
            else:
                if isinstance(frame_seq, bool) or not isinstance(frame_seq, int) or frame_seq <= 0:
                    raise ValueError("frame_seq must be a positive integer")
                if frame_seq < self._latest_submitted_frame_seq:
                    return False
                resolved_seq = frame_seq
                self._next_frame_seq = max(self._next_frame_seq, resolved_seq)

            epoch_advanced = False
            if action_epoch is not None:
                if (
                    isinstance(action_epoch, bool)
                    or not isinstance(action_epoch, int)
                    or action_epoch < 0
                ):
                    raise ValueError("action_epoch must be a non-negative integer")
                if (
                    self._latest_submitted_action_epoch is not None
                    and action_epoch < self._latest_submitted_action_epoch
                ):
                    return False
                if (
                    self._latest_submitted_action_epoch is None
                    or action_epoch > self._latest_submitted_action_epoch
                ):
                    epoch_advanced = True
                self._latest_submitted_action_epoch = action_epoch

            if self._first_submit_time_s is None:
                self._first_submit_time_s = float(self._clock_fn())

            self._latest_submitted_frame_seq = max(
                self._latest_submitted_frame_seq, resolved_seq
            )
            if epoch_advanced and action_epoch is not None:
                # 动作代次推进时，丢弃队列中旧代次待执行任务并主动取消仍在飞的旧代次请求套接字。
                if self._pending_queue:
                    kept: deque[_QueuedDecisionJob] = deque()
                    for queued in self._pending_queue:
                        if queued.action_epoch is not None and queued.action_epoch < action_epoch:
                            self._dropped_stale += 1
                        else:
                            kept.append(queued)
                    self._pending_queue = kept
                tokens_to_cancel = [
                    tok
                    for j, tok in self._in_flight.values()
                    if j.action_epoch is not None and j.action_epoch < action_epoch
                ]
                if tokens_to_cancel:
                    self._cancelled_stale_epochs += len(tokens_to_cancel)

            if self._stale_policy == "latest_submitted":
                # 提交新动作代次或新帧后，丢弃尚未消费的过期裁决。
                self._latest_verdict = None
                self._latest_verdict_capture_time_s = None
            elif (
                action_epoch is not None
                and self._latest_verdict is not None
                and self._latest_verdict.action_epoch is not None
                and self._latest_verdict.action_epoch < action_epoch
            ):
                self._latest_verdict = None
                self._latest_verdict_capture_time_s = None

            pending_cap = max(1, self._max_in_flight - len(self._in_flight))
            while len(self._pending_queue) >= pending_cap:
                self._pending_queue.popleft()
                self._dropped_stale += 1
            self._pending_queue.append(
                _QueuedDecisionJob(
                    payload=payload,
                    frame_seq=resolved_seq,
                    action_epoch=action_epoch,
                    candidate_ids=resolved_candidates,
                    deadline_monotonic=deadline,
                    capture_time_s=resolved_capture_time,
                )
            )
            self._cond.notify_all()

        for tok in tokens_to_cancel:
            tok.cancel()
        return True

    def poll_latest(self, *, now_s: float | None = None) -> SentinelVerdict | None:
        """非阻塞取出仍有效的最新决策。"""
        check_now = (
            finite_float(now_s, "now_s")
            if now_s is not None
            else float(self._clock_fn())
        )
        with self._lock:
            if self._closed:
                self._latest_verdict = None
                self._latest_verdict_capture_time_s = None
                return None
            verdict = self._latest_verdict
            capture_time = self._latest_verdict_capture_time_s
            self._latest_verdict = None
            self._latest_verdict_capture_time_s = None
            if verdict is None:
                return None
            if (
                verdict.action_epoch is not None
                and self._latest_submitted_action_epoch is not None
                and verdict.action_epoch < self._latest_submitted_action_epoch
            ):
                return None
            if capture_time is not None and capture_time > (check_now + self._max_future_skew_s):
                self._future_verdicts_dropped += 1
                return None
            if (
                self._max_verdict_age_s is not None
                and capture_time is not None
                and (check_now - capture_time) > self._max_verdict_age_s
            ):
                self._expired_verdicts_dropped += 1
                return None
            if self._stale_policy == "latest_submitted":
                if (
                    verdict.frame_seq is not None
                    and verdict.frame_seq < self._latest_submitted_frame_seq
                ):
                    return None
                return verdict

            if (
                verdict.frame_seq is not None
                and verdict.frame_seq < self._latest_completed_frame_seq
            ):
                self._stale_completed_dropped += 1
                return None
            return verdict

    def stats(self) -> dict[str, Any]:
        """返回延迟分位数、流水线输出频率、最坏盲窗与过期丢弃率等指标。"""
        with self._lock:
            sorted_lat = sorted(self._latencies_ms)
            sorted_ages = sorted(self._decision_ages_ms)
            stale_drops = (
                self._stale_completed_dropped
                + self._stale_latest_dropped
                + self._expired_verdicts_dropped
                + self._future_verdicts_dropped
            )
            stale_drop_rate = (
                round(min(1.0, stale_drops / self._calls), 4)
                if self._calls > 0
                else 0.0
            )
            effective_hz = 0.0
            if (
                self._accepted_outputs > 0
                and self._last_output_time_s is not None
                and self._first_submit_time_s is not None
            ):
                span_s = self._last_output_time_s - self._first_submit_time_s
                if span_s > 1e-9:
                    effective_hz = round(self._accepted_outputs / span_s, 3)
            result: dict[str, Any] = {
                "calls": self._calls,
                "timeouts": self._timeouts,
                "dropped_stale": self._dropped_stale,
                "stale_policy": self._stale_policy,
                "latest_completed_frame_seq": self._latest_completed_frame_seq,
                "latest_completed_action_epoch": self._latest_completed_action_epoch,
                "stale_completed_dropped": self._stale_completed_dropped,
                "stale_latest_dropped": self._stale_latest_dropped,
                "expired_verdicts_dropped": self._expired_verdicts_dropped,
                "future_verdicts_dropped": self._future_verdicts_dropped,
                "cancelled_stale_epochs": self._cancelled_stale_epochs,
                "max_in_flight": self._max_in_flight,
                "in_flight": len(self._in_flight),
                "accepted_outputs": self._accepted_outputs,
                "p50_ms": _percentile(sorted_lat, 0.50),
                "p95_ms": _percentile(sorted_lat, 0.95),
                "decision_age_p50_ms": _percentile(sorted_ages, 0.50),
                "decision_age_p95_ms": _percentile(sorted_ages, 0.95),
                "max_output_gap_ms": round(self._max_output_gap_ms, 3),
                "stale_drop_rate": stale_drop_rate,
                "effective_output_hz": effective_hz,
            }
            if isinstance(self._evaluator, FastSentinelClient):
                result["last_request_modalities"] = dict(
                    self._evaluator.last_request_modalities
                )
            return result

    def metrics(self) -> dict[str, Any]:
        """返回与 `stats()` 对齐的流水线延迟、输出间隔与过期丢弃指标字典。"""
        return self.stats()

    @property
    def latest_completed_frame_seq(self) -> int:
        with self._lock:
            return self._latest_completed_frame_seq

    @property
    def has_pending_or_active(self) -> bool:
        with self._lock:
            return bool(self._pending_queue) or bool(self._in_flight)

    @property
    def calls(self) -> int:
        with self._lock:
            return self._calls

    @property
    def timeouts(self) -> int:
        with self._lock:
            return self._timeouts

    @property
    def dropped_stale(self) -> int:
        with self._lock:
            return self._dropped_stale

    @property
    def p50_ms(self) -> float:
        return self.stats()["p50_ms"]

    @property
    def p95_ms(self) -> float:
        return self.stats()["p95_ms"]

    def shutdown(self, timeout_s: float = 2.0) -> bool:
        """停止所有工作线程并取消正在执行的请求。"""
        with self._cond:
            self._closed = True
            self._pending_queue.clear()
            self._latest_verdict = None
            active_cancels = [tok for _, tok in self._in_flight.values()]
            self._cond.notify_all()
        for active_cancel in active_cancels:
            active_cancel.cancel()
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        all_stopped = True
        for thread in self._threads:
            rem = max(0.0, deadline - time.monotonic())
            thread.join(timeout=rem)
            if thread.is_alive():
                all_stopped = False
        return all_stopped
