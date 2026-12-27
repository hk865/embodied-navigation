"""Layer 1 阶梯对冲并发派发器（First-Valid-Wins + 单调帧号淘汰 + Keep-Alive 长连接池）。

针对云端快脑的偶发长尾与 JSON 坏包风险，按 `stagger_ms` 阶梯错峰发起最多 `max_hedges`
路带新鲜帧的只读 Fork 请求；首个通过白名单与 schema 校验且 `frame_seq > last_executed_seq`
的响应立即胜出返回，同时取消/忽略同批次剩余慢包与迟到旧帧。绝不打印 API Key 或鉴权头。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import http.client
import json
import ssl
import threading
import time
from typing import Any
import urllib.parse

from embodied_navigation.agent.contracts.fast_harness import (
    DEFAULT_TACTICAL_PLAYBOOKS,
    FastSelectorVerdict,
    TacticalPlaybook,
)
from embodied_navigation.agent.runtime.context_bundle import parse_fast_selector_verdict
from embodied_navigation.common.llm_config import LlmClientConfig

_INVALID_REASONS = ("empty_response", "malformed_json", "unknown_playbook:")


def _is_schema_valid(verdict: FastSelectorVerdict) -> bool:
    """判定解析后的 `FastSelectorVerdict` 是否属于真实合法模型输出（而非错误回退）。"""
    rc = str(verdict.reason_code or "")
    for bad in _INVALID_REASONS:
        if rc == bad or rc.startswith(bad):
            return False
    return True


@dataclass(frozen=True)
class HedgedDispatchConfig:
    """S1 阶梯对冲并发派发配置。"""

    stagger_ms: float = 100.0
    max_hedges: int = 3
    disable_thinking: bool = True
    timeout_s: float = 4.0
    max_tokens: int = 64

    def __post_init__(self) -> None:
        if self.stagger_ms < 0.0:
            raise ValueError("stagger_ms 不能为负")
        if int(self.max_hedges) < 1:
            raise ValueError("max_hedges 至少为 1")
        if self.timeout_s <= 0.0:
            raise ValueError("timeout_s 必须为正")
        if int(self.max_tokens) < 1:
            raise ValueError("max_tokens 至少为 1")
        object.__setattr__(self, "stagger_ms", float(self.stagger_ms))
        object.__setattr__(self, "max_hedges", int(self.max_hedges))
        object.__setattr__(self, "disable_thinking", bool(self.disable_thinking))
        object.__setattr__(self, "timeout_s", float(self.timeout_s))
        object.__setattr__(self, "max_tokens", int(self.max_tokens))


@dataclass(frozen=True)
class HedgedDispatchOutcome:
    """单轮对冲派发的胜出决策与可观测诊断信息。"""

    verdict: FastSelectorVerdict | None
    winner_slot: int | None
    winner_frame_seq: int | None
    first_valid_ms: float
    overtook_slot0: bool
    dropped_stale_count: int
    slot_diagnostics: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        """导出为可 JSON 序列化的诊断字典。"""
        return {
            "verdict": self.verdict.to_dict() if self.verdict is not None else None,
            "winner_slot": self.winner_slot,
            "winner_frame_seq": self.winner_frame_seq,
            "first_valid_ms": round(self.first_valid_ms, 2),
            "overtook_slot0": self.overtook_slot0,
            "dropped_stale_count": self.dropped_stale_count,
            "slot_diagnostics": list(self.slot_diagnostics),
        }


class KeepAliveHttpsSlot:
    """单个并发槽位独占的 HTTPS Keep-Alive 长连接（仅依赖标准库）。"""

    def __init__(self, host: str, port: int, timeout_s: float) -> None:
        self.host = str(host)
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self._ctx = ssl.create_default_context()
        self._conn: http.client.HTTPSConnection | None = None
        self._lock = threading.Lock()

    def close(self) -> None:
        """安全关闭底层连接。"""
        with self._lock:
            self._reset_unlocked()

    def _reset_unlocked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def post_sse_text(
        self,
        path: str,
        headers: Mapping[str, str],
        body: bytes,
        cancel_event: threading.Event,
    ) -> str:
        """发送 SSE 流式 POST 请求并聚合正文；断连时自动重连 1 次。"""
        last_err: Exception | None = None
        for attempt in range(2):
            if cancel_event.is_set():
                return ""
            with self._lock:
                try:
                    if self._conn is None or self._conn.sock is None:
                        self._conn = http.client.HTTPSConnection(
                            self.host, self.port, timeout=self.timeout_s, context=self._ctx
                        )
                        self._conn.connect()
                    self._conn.request("POST", path, body=body, headers=dict(headers))
                    resp = self._conn.getresponse()
                    if resp.status != 200:
                        try:
                            resp.read()
                            resp.close()
                        except Exception:
                            pass
                        raise RuntimeError(f"http_status:{resp.status}")
                    parts: list[str] = []
                    aborted = False
                    for raw_line in resp:
                        if cancel_event.is_set():
                            aborted = True
                            break
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            evt = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        choices = evt.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            content = delta.get("content")
                            if content:
                                parts.append(str(content))
                    if aborted:
                        # 提前取消后重置连接，避免半截响应污染后续 Keep-Alive 复用
                        self._reset_unlocked()
                        return ""
                    try:
                        resp.read()
                    except Exception:
                        pass
                    resp.close()
                    return "".join(parts)
                except (
                    http.client.RemoteDisconnected,
                    http.client.CannotSendRequest,
                    http.client.ResponseNotReady,
                    BrokenPipeError,
                    ConnectionResetError,
                    OSError,
                ) as exc:
                    last_err = exc
                    self._reset_unlocked()
                    if attempt == 0 and not cancel_event.is_set():
                        continue
        if last_err is not None:
            raise last_err
        return ""


class KeepAliveHttpsPool:
    """为 S1 对冲并发槽位提供独立 Keep-Alive 连接池。"""

    def __init__(self, llm_config: LlmClientConfig, pool_size: int, timeout_s: float) -> None:
        self.llm_config = llm_config
        parsed = urllib.parse.urlparse(llm_config.base_url or "")
        if parsed.scheme != "https" or not parsed.hostname:
            raise ValueError("KeepAliveHttpsPool 仅支持合法的 https base_url")
        self._host = parsed.hostname
        self._port = int(parsed.port or 443)
        self._path = f"{parsed.path.rstrip('/')}/chat/completions"
        self._headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Authorization": f"Bearer {llm_config.api_key or ''}",
            "Connection": "keep-alive",
            "User-Agent": llm_config.user_agent,
        }
        self._slots = [
            KeepAliveHttpsSlot(self._host, self._port, timeout_s)
            for _ in range(max(1, int(pool_size)))
        ]

    def build_request_body(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        disable_thinking: bool,
    ) -> bytes:
        """构造 OpenAI 兼容流式请求体，并按模型关闭默认思考以压低首字延迟。"""
        payload: dict[str, Any] = {
            "model": self.llm_config.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(self.llm_config.temperature),
            "stream": True,
        }
        if self.llm_config.extra_body:
            payload.update(self.llm_config.extra_body)
        if disable_thinking:
            model_lower = str(self.llm_config.model or "").lower()
            if "qwen" in model_lower:
                payload.setdefault("enable_thinking", False)
            else:
                payload.setdefault("thinking", {"type": "disabled"})
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    def send(
        self,
        slot_idx: int,
        messages: list[dict[str, Any]],
        cancel_event: threading.Event,
        *,
        max_tokens: int,
        disable_thinking: bool,
    ) -> str:
        """在指定槽位的持久化长连接上发起 SSE 请求。"""
        slot = self._slots[slot_idx % len(self._slots)]
        body = self.build_request_body(
            messages, max_tokens=max_tokens, disable_thinking=disable_thinking
        )
        return slot.post_sse_text(self._path, self._headers, body, cancel_event)

    def close(self) -> None:
        """关闭连接池内全部槽位连接。"""
        for slot in self._slots:
            slot.close()


class HedgedFastDispatcher:
    """S1 阶梯对冲 Fork 调度器：首合法包胜出 + 单调 `frame_seq` 淘汰旧包。"""

    def __init__(
        self,
        *,
        config: HedgedDispatchConfig | None = None,
        llm_config: LlmClientConfig | None = None,
        request_fn: Callable[[list[dict[str, Any]], int, int, threading.Event], str] | None = None,
        playbooks: Mapping[str, TacticalPlaybook] = DEFAULT_TACTICAL_PLAYBOOKS,
    ) -> None:
        self.config = config or HedgedDispatchConfig()
        self.playbooks = dict(playbooks)
        self._request_fn = request_fn
        self._pool: KeepAliveHttpsPool | None = None
        if request_fn is None:
            if llm_config is None:
                raise ValueError("必须提供 llm_config 或自定义 request_fn")
            self._pool = KeepAliveHttpsPool(
                llm_config,
                pool_size=self.config.max_hedges,
                timeout_s=self.config.timeout_s,
            )
        self._seq_lock = threading.Lock()
        self._next_frame_seq = 0
        self._last_executed_seq = 0
        self.total_dropped_stale = 0

    @property
    def last_executed_seq(self) -> int:
        """返回最近一次已实际采纳执行的单调帧号。"""
        with self._seq_lock:
            return self._last_executed_seq

    def close(self) -> None:
        """释放底层连接池资源。"""
        if self._pool is not None:
            self._pool.close()

    def _allocate_frame_seq(self, base_frame_seq: int | None, slot_idx: int) -> int:
        with self._seq_lock:
            if base_frame_seq is not None:
                seq = int(base_frame_seq) + int(slot_idx)
                if seq > self._next_frame_seq:
                    self._next_frame_seq = seq
                return seq
            self._next_frame_seq += 1
            return self._next_frame_seq

    def dispatch_epoch(
        self,
        build_messages_fn: Callable[[int, int], list[dict[str, Any]]],
        *,
        action_epoch: int = 0,
        state_epoch: int = 0,
        base_frame_seq: int | None = None,
    ) -> HedgedDispatchOutcome:
        """发起一轮错峰对冲请求，首个合法且未过期的决策返回后立即截断并返回。"""
        epoch_t0 = time.perf_counter()
        winner_found = threading.Event()
        all_done = threading.Event()
        state_lock = threading.Lock()

        max_hedges = self.config.max_hedges
        stagger_s = self.config.stagger_ms / 1000.0

        winner_data: dict[str, Any] = {
            "verdict": None,
            "slot": None,
            "frame_seq": None,
            "first_valid_ms": 0.0,
        }
        dropped_stale = 0
        completed_count = 0
        diagnostics: list[dict[str, Any]] = []

        def _worker(slot_idx: int) -> None:
            nonlocal dropped_stale, completed_count
            launch_delay = slot_idx * stagger_s
            if launch_delay > 0.0:
                # 若更早槽位已胜出，后续阶梯槽位不再发出请求
                if winner_found.wait(timeout=launch_delay):
                    with state_lock:
                        diagnostics.append(
                            {
                                "slot": slot_idx,
                                "status": "skipped_after_win",
                                "offset_ms": round(launch_delay * 1000.0, 1),
                            }
                        )
                        completed_count += 1
                        if completed_count >= max_hedges:
                            all_done.set()
                    return

            if winner_found.is_set():
                with state_lock:
                    diagnostics.append({"slot": slot_idx, "status": "skipped_after_win"})
                    completed_count += 1
                    if completed_count >= max_hedges:
                        all_done.set()
                return

            frame_seq = self._allocate_frame_seq(base_frame_seq, slot_idx)
            req_t0 = time.perf_counter()
            diag: dict[str, Any] = {
                "slot": slot_idx,
                "frame_seq": frame_seq,
                "launch_ms": round((req_t0 - epoch_t0) * 1000.0, 1),
            }
            try:
                messages = build_messages_fn(slot_idx, frame_seq)
                if self._request_fn is not None:
                    raw_text = self._request_fn(messages, slot_idx, frame_seq, winner_found)
                else:
                    assert self._pool is not None
                    raw_text = self._pool.send(
                        slot_idx,
                        messages,
                        winner_found,
                        max_tokens=self.config.max_tokens,
                        disable_thinking=self.config.disable_thinking,
                    )
                req_ms = (time.perf_counter() - req_t0) * 1000.0
                wall_ms = (time.perf_counter() - epoch_t0) * 1000.0
                diag["req_ms"] = round(req_ms, 1)
                diag["wall_ms"] = round(wall_ms, 1)

                if winner_found.is_set():
                    diag["status"] = "cancelled_after_win"
                else:
                    verdict = parse_fast_selector_verdict(
                        raw_text,
                        playbooks=self.playbooks,
                        latency_ms=req_ms,
                        action_epoch=action_epoch,
                        state_epoch=state_epoch,
                        frame_seq=frame_seq,
                        capture_time_s=req_t0,
                    )
                    if not _is_schema_valid(verdict):
                        diag["status"] = f"invalid:{verdict.reason_code}"
                    else:
                        with self._seq_lock:
                            is_stale = frame_seq <= self._last_executed_seq
                            if not is_stale and not winner_found.is_set():
                                self._last_executed_seq = frame_seq
                                won = True
                            else:
                                won = False
                            if is_stale:
                                self.total_dropped_stale += 1
                        if is_stale:
                            with state_lock:
                                dropped_stale += 1
                            diag["status"] = "dropped_stale"
                        elif won:
                            with state_lock:
                                winner_data["verdict"] = verdict
                                winner_data["slot"] = slot_idx
                                winner_data["frame_seq"] = frame_seq
                                winner_data["first_valid_ms"] = wall_ms
                            diag["status"] = "winner"
                            winner_found.set()
                        else:
                            diag["status"] = "lost_race"
            except Exception as exc:
                diag["status"] = f"error:{type(exc).__name__}"
                diag["error"] = str(exc)[:160]
            finally:
                with state_lock:
                    diagnostics.append(diag)
                    completed_count += 1
                    if completed_count >= max_hedges:
                        all_done.set()

        threads = [
            threading.Thread(target=_worker, args=(i,), name=f"s1-hedge-{i}", daemon=True)
            for i in range(max_hedges)
        ]
        for th in threads:
            th.start()

        # 一旦胜出立即返回，绝不被慢槽位拖住；若全部未胜出则最多等到超时完成
        deadline = epoch_t0 + self.config.timeout_s + (max_hedges - 1) * stagger_s + 0.5
        while not winner_found.is_set() and not all_done.is_set():
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                break
            winner_found.wait(timeout=min(0.05, rem))

        # 若无人胜出，短等已完成线程汇总诊断；胜出路径直接零等待返回
        if not winner_found.is_set() and not all_done.is_set():
            all_done.wait(timeout=0.05)

        with state_lock:
            win_slot = winner_data["slot"]
            return HedgedDispatchOutcome(
                verdict=winner_data["verdict"],
                winner_slot=win_slot,
                winner_frame_seq=winner_data["frame_seq"],
                first_valid_ms=float(winner_data["first_valid_ms"]),
                overtook_slot0=bool(win_slot is not None and win_slot != 0),
                dropped_stale_count=int(dropped_stale),
                slot_diagnostics=tuple(diagnostics),
            )


__all__ = [
    "HedgedDispatchConfig",
    "HedgedDispatchOutcome",
    "HedgedFastDispatcher",
    "KeepAliveHttpsPool",
    "KeepAliveHttpsSlot",
]
