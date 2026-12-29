"""面向 EmbodiedAgentRuntime 的 OpenAI 兼容流式多轮工具调用与推理传输层。"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import http.client
import inspect
from itertools import chain
import json
import random
import re
import socket
import ssl
import threading
import time
from typing import Any, Callable, Sequence
import urllib.parse

from embodied_navigation.agent.runtime.types import (
    AssistantTurn,
    ToolCall,
    ToolSpec,
    TurnUsage,
)
from embodied_navigation.common.llm_config import LlmClientConfig, PROVIDER_PRESETS

_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_READ_CHUNK_BYTES = 16384
_VALID_FINISH_REASONS = frozenset({"stop", "tool_calls", "length", "end_turn", "function_call"})
_REFUSAL_FINISH_REASONS = frozenset({"content_filter", "refusal"})
_RESERVED_PAYLOAD_KEYS = frozenset({"model", "messages", "tools", "stream"})


def resolve_agent_thinking(
    model_id: str,
    mode: str,
    *,
    base_timeout_s: float = 60.0,
    base_max_tokens: int = 16384,
) -> tuple[dict[str, Any] | None, float, int]:
    """返回多轮工具调用模型所需的 ``(extra_body, timeout_s, max_tokens)``。

    与单轮 JSON 模式不同，``deepseek-v4.1-flash`` 在传入
    ``{"thinking": {"type": "enabled"}}`` 时可同时流式输出原生 ``reasoning_content``
    与 ``tool_calls``；在助手工具调用轮次中原样回传 ``reasoning_content``
    可获得很高的前缀 KV-cache 复用率。
    """
    m = str(model_id or "").lower()
    norm = str(mode or "default").strip().lower()
    if "deepseek" in m:
        if norm == "disabled":
            return (
                {"thinking": {"type": "disabled"}},
                max(45.0, float(base_timeout_s)),
                max(4096, int(base_max_tokens)),
            )
        return (
            {"thinking": {"type": "enabled"}},
            max(180.0, float(base_timeout_s)),
            max(16384, int(base_max_tokens)),
        )
    if "qwen" in m:
        if norm == "disabled":
            return (
                {"enable_thinking": False},
                max(180.0, float(base_timeout_s)),
                max(4096, int(base_max_tokens)),
            )
        return (
            {"enable_thinking": True},
            max(180.0, float(base_timeout_s)),
            max(16384, int(base_max_tokens)),
        )
    if m.startswith("step-") or "/step-" in m:
        if norm == "disabled":
            return (None, max(60.0, float(base_timeout_s)), max(4096, int(base_max_tokens)))
        if norm in ("medium", "high", "enabled"):
            effort = "medium" if norm == "enabled" else norm
            return (
                {"reasoning_effort": effort},
                max(180.0, float(base_timeout_s)),
                max(16384, int(base_max_tokens)),
            )
        return (None, max(120.0, float(base_timeout_s)), max(8192, int(base_max_tokens)))
    return (None, max(45.0, float(base_timeout_s)), max(4096, int(base_max_tokens)))


def build_default_deepseek_fallback(
    primary_cfg: LlmClientConfig,
    *,
    thinking_mode: str = "default",
    model: str = "deepseek-flash",
    timeout_s: float | None = None,
    supports_vision: bool | None = None,
) -> LlmClientConfig | None:
    """当存在可用凭据时，构建经过校验的 DSH / DeepSeek 官方备用路由。

    用于在 OpenCode Go 网关访问 ``deepseek-v4.1-flash`` 超时或返回 5xx/429 时
    无缝故障转移。若未配置 DeepSeek API key 则返回 ``None``。
    """
    extra_body, resolved_to, max_toks = resolve_agent_thinking(
        model,
        thinking_mode,
        base_timeout_s=(timeout_s if timeout_s is not None else primary_cfg.timeout_s),
        base_max_tokens=primary_cfg.max_tokens,
    )
    if supports_vision is None:
        m_low = str(model or "").strip().lower()
        preset_vis = bool(PROVIDER_PRESETS["deepseek_official"].get("supports_vision", False))
        resolved_vis = (
            False
            if any(tok in m_low for tok in ("deepseek-chat", "deepseek-reasoner"))
            else preset_vis
        )
    else:
        resolved_vis = bool(supports_vision)
    cfg = LlmClientConfig(
        provider="deepseek_official",
        model=model,
        timeout_s=resolved_to,
        max_tokens=max_toks,
        temperature=primary_cfg.temperature,
        supports_vision=resolved_vis,
        stream=primary_cfg.stream,
        extra_body=extra_body,
    )
    if not cfg.api_key:
        return None
    return cfg


_DEFAULT_SAME_ROUTE_BACKOFF_S: tuple[float, ...] = (0.5, 1.5)
# 仅使用带词边界的精确 TLS/证书错误正则，避免误杀 "http_503:unknown cache state" 等服务端错误
_NON_RETRYABLE_CERT_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat)
    for pat in (
        r"\bcertificate_verify_failed\b",
        r"\bcertificate\s+verify\s+failed\b",
        r"\bsslcertverificationerror\b",
        r"\bcert\s+verify\s+failed\b",
        r"\bhostname\s+mismatch\b",
        r"\bwrong_version_number\b",
        r"\bunknown_ca\b",
        r"\bunknown\s+ca\b",
        r"\bcertificate_expired\b",
        r"\bcertificate\s+expired\b",
        r"\bself[_ ]signed(?:\s+certificate)?\b",
        r"\buntrusted\s+(?:certificate|root)\b",
    )
)
_HTTP_5XX_RE = re.compile(r"(?:^|[^a-z0-9_])http_5\d\d(?:$|[^0-9])")
_HTTP_429_RE = re.compile(r"(?:^|[^a-z0-9_])http_429(?:$|[^0-9])")
# 先剥离前导 transport_error: 再判定紧跟的 http_NNN；绝不把 http_503: 误当作异常类名吞掉
_LEADING_HTTP_STATUS_RE = re.compile(r"^http_(\d{3})(?:$|[^0-9])")
_EXC_NAME_RE = re.compile(r"^[a-z_][a-z0-9_]*$")
_PROTOCOL_ERROR_HEADS: frozenset[str] = frozenset(
    {
        "cross_model_response_mismatch",
        "content_filter",
        "content_filter_refusal",
        "refusal",
        "invalid_request",
        "context_length",
        "circuit_open",
    }
)
# 仅在剥离外层传输/异常前缀后的精确前缀位置匹配异模型拒绝与策略拒绝，避免外层 5xx 正文子串抢占外层状态码
_CROSS_MODEL_MISMATCH_PREFIX_RE = re.compile(r"^cross_model_response_mismatch(?:$|[^a-z0-9_])")
_CONTENT_FILTER_PREFIX_RE = re.compile(
    r"^(?:http_400:)?(?:content_filter(?:_refusal)?|refusal)(?:$|[^a-z0-9_])"
)
_NON_RETRYABLE_PROTO_PREFIX_RE = re.compile(r"^(?:invalid_request|context_length)(?:$|[^a-z0-9_])")


class _TransportBoundaryError(RuntimeError):
    """在传输边界保留结构化 HTTP 状态码与 TLS 证书异常类别，避免二次字符串解析失真。"""

    def __init__(
        self,
        code: str,
        *,
        http_status: int | None = None,
        is_cert_error: bool = False,
    ) -> None:
        super().__init__(code)
        self.code = str(code)
        self.http_status = int(http_status) if http_status is not None else None
        self.is_cert_error = bool(is_cert_error)
# 仅允许剥离已知官方网关命名空间前缀以匹配核验同模型别名表；
# 未知组织/命名空间前缀绝不剥离，避免 org-a/model-x 与 org-b/model-x 误折叠。
_VERIFIED_GATEWAY_PREFIXES: frozenset[str] = frozenset({"opencode", "deepseek", "deepseek_official"})
# 经核验确认底层权重与推理参数完全一致的跨网关同模型别名等价类；
# 未列入核验表的不同版本或参数规模模型严禁模糊折叠为同一身份。
_VERIFIED_SAME_MODEL_ALIAS_GROUPS: tuple[tuple[str, frozenset[str]], ...] = (
    (
        "deepseek-v4.1-flash",
        frozenset({"deepseek-v4.1-flash", "deepseek-flash", "ds4.1-flash", "ds41-flash"}),
    ),
)


def _resolve_model_family(model_id: str) -> str:
    """将模型名归一化为经核验的底层模型身份标识；未知模型保留含命名空间的完整标识。"""
    raw = str(model_id or "").strip().lower()
    if not raw:
        return ""
    for canonical, aliases in _VERIFIED_SAME_MODEL_ALIAS_GROUPS:
        if raw in aliases:
            return canonical
    if "/" in raw:
        prefix, leaf = raw.split("/", 1)
        if prefix.strip() in _VERIFIED_GATEWAY_PREFIXES:
            leaf_norm = leaf.strip()
            for canonical, aliases in _VERIFIED_SAME_MODEL_ALIAS_GROUPS:
                if leaf_norm in aliases:
                    return canonical
    return raw


def is_same_model_family(primary_model: str, candidate_model: str) -> bool:
    """判断备用路由与主路由是否为精确同模型或经核验的同模型双网关别名。"""
    f1 = _resolve_model_family(primary_model)
    f2 = _resolve_model_family(candidate_model)
    return bool(f1) and f1 == f2


def _is_cert_error_text(text: str) -> bool:
    """用词边界正则判断文本是否属于明确的 TLS 证书校验/信任链错误。"""
    low = str(text or "").lower()
    if not low:
        return False
    return any(pat.search(low) is not None for pat in _NON_RETRYABLE_CERT_PATTERNS)


def _strip_outer_transport_prefix(error_reason: str) -> str:
    """先剥离前导 ``transport_error:``；按首冒号切分异常头（免疫多行正文换行），仅剥离非 ``http_NNN`` 非协议码的异常类名段。"""
    rest = str(error_reason or "").strip().lower()
    if not rest:
        return ""
    if rest.startswith("transport_error:"):
        rest = rest[len("transport_error:") :]
        if _LEADING_HTTP_STATUS_RE.match(rest) is not None:
            return rest
        seg, sep, tail = rest.partition(":")
        if sep and _EXC_NAME_RE.match(seg) is not None and seg not in _PROTOCOL_ERROR_HEADS:
            return tail
    return rest


def _extract_outer_http_status(error_reason: str) -> int | None:
    """剥离外层传输/异常前缀后提取最外层 ``http_NNN`` 状态码，不扫描正文内嵌状态码。"""
    head = _strip_outer_transport_prefix(error_reason)
    if not head:
        return None
    m = _LEADING_HTTP_STATUS_RE.match(head)
    if m is None:
        return None
    return int(m.group(1))


def _is_cross_model_mismatch_error(error_reason: str) -> bool:
    """仅按外层精确前缀判定严格同模型响应不匹配错误，避免外层 HTTP 5xx 正文子串误命中。"""
    head = _strip_outer_transport_prefix(error_reason)
    if not head:
        return False
    if _LEADING_HTTP_STATUS_RE.match(head) is not None:
        return False
    return _CROSS_MODEL_MISMATCH_PREFIX_RE.match(head) is not None


def _is_content_filter_error(
    error_reason: str,
    *,
    http_status: int | None = None,
) -> bool:
    """统一内容安全策略拒绝判定：外层 5xx/429 绝不被正文内嵌 content_filter 误判为策略终止。"""
    if http_status is not None:
        code = int(http_status)
        if code == 429 or (500 <= code <= 599):
            return False
    head = _strip_outer_transport_prefix(error_reason)
    if not head:
        return False
    m_http = _LEADING_HTTP_STATUS_RE.match(head)
    if m_http is not None:
        outer_status = int(m_http.group(1))
        if outer_status == 429 or (500 <= outer_status <= 599):
            return False
        if outer_status != 400:
            return False
    return _CONTENT_FILTER_PREFIX_RE.match(head) is not None


def _is_retryable_failover_error(
    error_reason: str,
    *,
    http_status: int | None = None,
    is_cert_error: bool | None = None,
) -> bool:
    """优先使用结构化 HTTP 状态码与 TLS 证书类别；兼容旧错误串时外层 HTTP 状态码绝对优先。"""
    if is_cert_error is True:
        return False
    if http_status is not None:
        code = int(http_status)
        return code == 429 or (500 <= code <= 599)
    err = str(error_reason or "").strip().lower()
    if not err:
        return False
    head = _strip_outer_transport_prefix(err)
    # 1) 识别到外层 HTTP 状态码后严格只按该状态码决策，绝不被正文内嵌的异模型或策略关键词抢占
    m_http = _LEADING_HTTP_STATUS_RE.match(head)
    if m_http is not None:
        outer_status = int(m_http.group(1))
        return outer_status == 429 or (500 <= outer_status <= 599)
    # 2) 非 HTTP 状态前缀的严格同模型拒绝、内容策略拒绝与客户端协议错误按精确前缀立返 False
    if (
        _CROSS_MODEL_MISMATCH_PREFIX_RE.match(head) is not None
        or _CONTENT_FILTER_PREFIX_RE.match(head) is not None
        or _NON_RETRYABLE_PROTO_PREFIX_RE.match(head) is not None
    ):
        return False
    # 3) 明确 TLS 证书校验错误立即 fail-fast 禁止重试
    if _is_cert_error_text(err):
        return False
    return any(
        tok in err
        for tok in (
            "timeout",
            "request_deadline_exceeded",
            "truncated_sse_stream",
            "corrupted_sse_stream",
            "sse_upstream_error",
            "connection",
            "connectionreset",
            "remotedisconnected",
            "brokenpipe",
            "eof",
            "unexpected eof",
            "eof occurred",
            "ssl",
            "sslzeroreturn",
            "incompleteread",
            "oserror",
            "gaierror",
        )
    )


def _classify_http_error(status: int, body_bytes: bytes) -> str:
    """根据 HTTP >= 400 状态码与响应体生成有界、脱敏的错误码；5xx/429 绝不被正文改写为 4xx。"""
    code = int(status)
    if code == 429 or (500 <= code <= 599):
        return f"http_{code}"
    snippet = body_bytes[:400].decode("utf-8", errors="replace").lower()
    if code == 413 or (
        code == 400
        and any(kw in snippet for kw in ("request too large", "payload too large", "body too large"))
    ):
        return "http_413:payload_too_large"
    if code == 400:
        if any(
            kw in snippet
            for kw in ("context_length", "maximum context", "too long", "token limit", "max_tokens")
        ):
            return "http_400:context_length"
        if any(kw in snippet for kw in ("content_filter", "policy", "safety", "refusal")):
            return "http_400:content_filter"
        if any(
            kw in snippet
            for kw in (
                "too many images",
                "image limit",
                "max images",
                "payload too large",
                "payload_too_large",
                "payload size",
                "payload limit",
                "payload exceeds",
                "size limit",
                "too large",
                "exceeds maximum",
            )
        ):
            return "http_400:invalid_request:payload_or_images"
        return "http_400:invalid_request"
    return f"http_{code}"


def _classify_sse_error(err_obj: dict[str, Any]) -> str:
    """将内联 SSE ``error`` JSON 对象分类为可重试或不可重试错误码。"""
    raw = json.dumps(err_obj, ensure_ascii=False)[:300].lower()
    if any(kw in raw for kw in ("content_filter", "policy", "safety", "refusal")):
        return "content_filter_refusal"
    if any(kw in raw for kw in ("request too large", "payload too large", "413")):
        return "http_413:payload_too_large"
    if any(
        kw in raw
        for kw in (
            "too many images",
            "image limit",
            "max images",
            "payload too large",
            "payload_too_large",
            "payload size",
            "payload limit",
            "payload exceeds",
            "size limit",
            "too large",
        )
    ):
        return "http_400:invalid_request:payload_or_images"
    if any(kw in raw for kw in ("context_length", "maximum context", "too long")):
        return "http_400:context_length"
    if any(kw in raw for kw in ("invalid_request", "authentication", "unauthorized", "invalid_api_key")):
        return "http_401:invalid_request"
    return "sse_upstream_error"


def _strip_images_for_text_only(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """当备用路由声明 ``supports_vision=False`` 时剥离 ``image_url`` 块。"""
    out: list[dict[str, Any]] = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            text_parts: list[str] = []
            img_count = 0
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    img_count += 1
                elif isinstance(part, dict) and isinstance(part.get("text"), str):
                    text_parts.append(part["text"])
            if img_count > 0:
                text_parts.append(f"[{img_count} image(s) omitted on text-only fallback route]")
            new_m = dict(m)
            new_m["content"] = "\n".join(text_parts)
            out.append(new_m)
        else:
            out.append(m)
    return out


def _parse_tool_arguments(raw_args: str) -> dict[str, Any]:
    text = str(raw_args or "").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except ValueError:
        return {"_parse_error": True, "_raw": text[:400]}
    if not isinstance(parsed, dict):
        return {"_parse_error": True, "_raw": text[:400]}
    return parsed


def _extract_usage(usage_obj: Any, *, latency_ms: float) -> TurnUsage:
    if not isinstance(usage_obj, dict):
        return TurnUsage(latency_ms=latency_ms)
    prompt_tok = int(usage_obj.get("prompt_tokens") or 0)
    comp_tok = int(usage_obj.get("completion_tokens") or 0)
    pt_details = usage_obj.get("prompt_tokens_details") or {}
    ct_details = usage_obj.get("completion_tokens_details") or {}
    oc_tokens = (usage_obj.get("opencode") or {}).get("tokens") or {}
    cached = int(
        pt_details.get("cached_tokens")
        or usage_obj.get("prompt_cache_hit_tokens")
        or oc_tokens.get("cache_read")
        or 0
    )
    reasoning_tok = int(
        ct_details.get("reasoning_tokens")
        or oc_tokens.get("reasoning")
        or 0
    )
    return TurnUsage(
        prompt_tokens=prompt_tok,
        completion_tokens=comp_tok,
        reasoning_tokens=reasoning_tok,
        cached_tokens=cached,
        latency_ms=latency_ms,
    )


def _read_chunk_with_deadline(
    resp: http.client.HTTPResponse,
    conn: Any,
    deadline: float,
    *,
    clock_fn: Callable[[], float] = time.monotonic,
) -> bytes:
    rem = deadline - clock_fn()
    if rem <= 0.0:
        raise TimeoutError("request_deadline_exceeded")
    if conn.sock is not None:
        conn.sock.settimeout(rem)
    try:
        chunk = resp.read1(_READ_CHUNK_BYTES)
    except (TimeoutError, socket.timeout) as exc:
        raise TimeoutError("request_deadline_exceeded") from exc
    if clock_fn() > deadline:
        raise TimeoutError("request_deadline_exceeded")
    return chunk


@dataclass(frozen=True)
class _CircuitLease:
    """单次主路由尝试的原子代次与半开探测所有权凭据。"""

    try_primary: bool
    is_half_open_probe: bool
    generation: int
    probe_token: int = 0


class _SharedCircuitState:
    """在克隆客户端间共享的线程安全三态（closed / open / half_open）带代次与探测所有权熔断器。"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.state: str = "closed"  # 状态取值："closed" | "open" | "half_open"
        self.generation: int = 0
        self.cooldown_until: float = 0.0
        self.probe_in_flight: bool = False
        self.active_probe_token: int = 0
        self._next_probe_token: int = 0
        self.consecutive_failures: int = 0

    def acquire_primary_lease(self, now: float) -> _CircuitLease:
        """在锁保护下原子签发本次主路由尝试的代次与探测凭据。"""
        with self.lock:
            if self.state == "closed":
                return _CircuitLease(True, False, self.generation, 0)
            if self.state == "open":
                if now >= self.cooldown_until:
                    self.state = "half_open"
                    self.generation += 1
                    self._next_probe_token += 1
                    self.probe_in_flight = True
                    self.active_probe_token = self._next_probe_token
                    return _CircuitLease(True, True, self.generation, self.active_probe_token)
                return _CircuitLease(False, False, self.generation, 0)
            # state == "half_open" 时仅允许一个探测请求在途；并发工作线程走备用路由或快失败
            if not self.probe_in_flight:
                self._next_probe_token += 1
                self.probe_in_flight = True
                self.active_probe_token = self._next_probe_token
                return _CircuitLease(True, True, self.generation, self.active_probe_token)
            return _CircuitLease(False, False, self.generation, 0)

    def acquire_primary_decision(self, now: float) -> tuple[bool, bool]:
        """兼容接口：返回 ``(try_primary, is_half_open_probe)``。"""
        lease = self.acquire_primary_lease(now)
        return lease.try_primary, lease.is_half_open_probe

    def _is_lease_valid_locked(self, lease: _CircuitLease) -> bool:
        """在已持有 ``self.lock`` 的前提下校验主路由凭据代次与探测令牌是否仍然有效。"""
        if not lease.try_primary:
            return False
        if lease.is_half_open_probe:
            return (
                self.state == "half_open"
                and self.generation == lease.generation
                and self.probe_in_flight
                and self.active_probe_token == lease.probe_token
            )
        return self.state == "closed" and self.generation == lease.generation

    def is_lease_still_valid(self, lease: _CircuitLease) -> bool:
        """在退避睡醒准备同路由重发前短暂持锁核验原主路由凭据是否依然有效。"""
        with self.lock:
            return self._is_lease_valid_locked(lease)

    def record_primary_success(self, lease: _CircuitLease | None = None) -> bool:
        """仅接受匹配当前代次或当前探测令牌的主路由成功结果，防止迟到旧请求误关熔断器。"""
        with self.lock:
            if lease is not None:
                if lease.is_half_open_probe:
                    if (
                        self.state != "half_open"
                        or self.generation != lease.generation
                        or not self.probe_in_flight
                        or self.active_probe_token != lease.probe_token
                    ):
                        return False
                    self.state = "closed"
                    self.generation += 1
                    self.cooldown_until = 0.0
                    self.probe_in_flight = False
                    self.active_probe_token = 0
                    self.consecutive_failures = 0
                    return True
                # 普通 closed 态发出的请求：若状态已切换或已换代，迟到成功不得关闭当前熔断
                if self.state != "closed" or self.generation != lease.generation:
                    return False
                self.consecutive_failures = 0
                return True
            self.state = "closed"
            self.generation += 1
            self.cooldown_until = 0.0
            self.probe_in_flight = False
            self.active_probe_token = 0
            self.consecutive_failures = 0
            return True

    def record_primary_failure(
        self,
        now: float,
        cooldown_s: float,
        *,
        failure_threshold: int = 3,
        lease: _CircuitLease | None = None,
        is_half_open_probe: bool = False,
    ) -> bool:
        """按代次与探测所有权记录主路由失败；仅当匹配当前代次且达阈值或真探测失败时拉闸。"""
        threshold = max(1, int(failure_threshold))
        with self.lock:
            if lease is not None:
                if lease.is_half_open_probe:
                    if (
                        self.state != "half_open"
                        or self.generation != lease.generation
                        or not self.probe_in_flight
                        or self.active_probe_token != lease.probe_token
                    ):
                        return False
                    self.probe_in_flight = False
                    self.active_probe_token = 0
                    self.consecutive_failures += 1
                    if cooldown_s > 0.0:
                        self.state = "open"
                        self.generation += 1
                        self.cooldown_until = now + cooldown_s
                        return True
                    self.state = "closed"
                    self.generation += 1
                    self.cooldown_until = 0.0
                    return False
                # 普通 closed 态请求迟到失败时不得干扰已进入 open / half_open 的熔断状态与真探测
                if self.state != "closed" or self.generation != lease.generation:
                    return False
                self.consecutive_failures += 1
                if cooldown_s > 0.0 and self.consecutive_failures >= threshold:
                    self.state = "open"
                    self.generation += 1
                    self.cooldown_until = now + cooldown_s
                    return True
                return False

            was_half_open = (self.state == "half_open") or bool(is_half_open_probe)
            self.probe_in_flight = False
            self.active_probe_token = 0
            self.consecutive_failures += 1
            if cooldown_s > 0.0 and (was_half_open or self.consecutive_failures >= threshold):
                self.state = "open"
                self.generation += 1
                self.cooldown_until = now + cooldown_s
                return True
            if cooldown_s <= 0.0:
                self.state = "closed"
                self.generation += 1
                self.cooldown_until = 0.0
            return False

    def release_half_open_probe(self, lease: _CircuitLease, *, close_circuit: bool = False) -> bool:
        """释放持有正确探测令牌的半开探测锁（用于客户端 4xx 证明服务端可达或异常收尾）。"""
        if not lease.is_half_open_probe:
            return False
        with self.lock:
            if (
                self.state != "half_open"
                or self.generation != lease.generation
                or not self.probe_in_flight
                or self.active_probe_token != lease.probe_token
            ):
                return False
            self.probe_in_flight = False
            self.active_probe_token = 0
            if close_circuit:
                self.state = "closed"
                self.generation += 1
                self.cooldown_until = 0.0
                self.consecutive_failures = 0
            return True


class _HttpConnectionPool:
    """按来源保留空闲连接，借出期间由一次请求独占。"""

    def __init__(
        self, max_idle_s: float = 10.0, clock_fn: Callable[[], float] = time.monotonic
    ) -> None:
        self.max_idle_s = max_idle_s
        self._clock_fn = clock_fn
        self.idle: dict[tuple[str, str, int], list[tuple[http.client.HTTPConnection, float]]] = {}
        self.lock = threading.Lock()

    def take(
        self, origin: tuple[str, str, int], timeout: float, *, fresh: bool = False
    ) -> tuple[http.client.HTTPConnection, bool]:
        if not fresh:
            with self.lock:
                bucket = self.idle.get(origin)
                while bucket:
                    conn, saved_at = bucket.pop()
                    if self._clock_fn() - saved_at > self.max_idle_s:
                        conn.close()
                        continue
                    return conn, True
        scheme, host, port = origin
        factory = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        return factory(host, port, timeout=timeout), False

    def put(self, origin: tuple[str, str, int], conn: http.client.HTTPConnection) -> None:
        with self.lock:
            bucket = self.idle.setdefault(origin, [])
            if self.max_idle_s > 0 and len(bucket) < 8:
                bucket.append((conn, self._clock_fn()))
                return
        conn.close()

    def close(self) -> None:
        with self.lock:
            idle, self.idle = self.idle, {}
        for bucket in idle.values():
            for conn, _ in bucket:
                conn.close()

    def __del__(self) -> None:
        self.close()


class OpenCodeToolChatClient:
    """支持原生 ``tools``、推理输出、同路由带抖动退避重试与阈值熔断的 SSE 流式 OpenAI 兼容客户端。"""

    def __init__(
        self,
        config: LlmClientConfig,
        *,
        fallback_configs: Sequence[LlmClientConfig] = (),
        circuit_open_s: float = 120.0,
        concurrency_semaphore: threading.Semaphore | None = None,
        circuit_failure_threshold: int = 3,
        max_same_route_retries: int = 2,
        same_route_backoff_schedule_s: Sequence[float] = _DEFAULT_SAME_ROUTE_BACKOFF_S,
        disallow_cross_model_fallback: bool = False,
        expected_model: str | None = None,
        sticky_session_route: bool = False,
        sleep_fn: Callable[[float], None] | None = None,
        jitter_fn: Callable[[float, float], float] | None = None,
        clock_fn: Callable[[], float] | None = None,
        pool_max_idle_s: float = 10.0,
        pool_clock_fn: Callable[[], float] = time.monotonic,
        _circuit_state: _SharedCircuitState | None = None,
    ) -> None:
        self.config = config
        self.sticky_session_route = sticky_session_route
        self._preferred_route = config
        self._connections = _HttpConnectionPool(pool_max_idle_s, pool_clock_fn)
        self.disallow_cross_model_fallback = bool(disallow_cross_model_fallback)
        self.expected_model: str = str(
            expected_model if expected_model is not None else (config.model or "")
        ).strip()
        if (
            self.disallow_cross_model_fallback
            and self.expected_model
            and not is_same_model_family(self.expected_model, config.model or "")
        ):
            raise ValueError(
                f"Primary model {config.model!r} does not match expected model {self.expected_model!r}"
            )
        target_model_anchor = self.expected_model or (config.model or "")
        allowed_fallbacks: list[LlmClientConfig] = []
        blocked_fallbacks: list[str] = []
        for fb in fallback_configs:
            if self.disallow_cross_model_fallback and not is_same_model_family(
                target_model_anchor, fb.model or ""
            ):
                blocked_fallbacks.append(f"{fb.provider}:{fb.model}")
                continue
            allowed_fallbacks.append(fb)
        self.fallback_configs: tuple[LlmClientConfig, ...] = tuple(allowed_fallbacks)
        self.blocked_cross_model_fallbacks: tuple[str, ...] = tuple(blocked_fallbacks)
        self.circuit_open_s = max(0.0, float(circuit_open_s))
        self.circuit_failure_threshold = max(1, int(circuit_failure_threshold))
        self.max_same_route_retries = max(0, int(max_same_route_retries))
        schedule = tuple(max(0.0, float(x)) for x in same_route_backoff_schedule_s)
        self.same_route_backoff_schedule_s: tuple[float, ...] = (
            schedule if schedule else _DEFAULT_SAME_ROUTE_BACKOFF_S
        )
        self._sleep_fn: Callable[[float], None] = sleep_fn if sleep_fn is not None else time.sleep
        self._jitter_fn: Callable[[float, float], float] = (
            jitter_fn if jitter_fn is not None else random.uniform
        )
        self._clock_fn: Callable[[], float] = clock_fn if clock_fn is not None else time.monotonic
        self._concurrency_semaphore = concurrency_semaphore
        self._circuit = _circuit_state if _circuit_state is not None else _SharedCircuitState()
        self._switch_lock = threading.Lock()
        self._boundary_tls = threading.local()
        self.fallback_switches: int = 0
        self.fallback_served_turns: int = 0
        self.same_route_retries: int = 0
        self.physical_requests: int = 0
        self.retry_backoff_ms_total: float = 0.0
        self.served_model_missing_turns: int = 0
        self.local_queue_timeouts: int = 0
        self.attempt_failures_by_error: dict[str, int] = {}

    @staticmethod
    def _is_local_queue_timeout(turn: AssistantTurn) -> bool:
        """判断该失败是否为本地并发信号量排队超时（未发网，不应污染远端共享熔断器）。"""
        return turn.error_reason == "transport_error:local_queue_timeout"

    def _record_boundary_error(
        self,
        turn: AssistantTurn,
        *,
        http_status: int | None,
        is_cert_error: bool,
    ) -> AssistantTurn:
        """在当前线程记录本次传输边界产生的结构化 HTTP 状态与 TLS 证书错误分类。"""
        self._boundary_tls.last_error = (turn, http_status, bool(is_cert_error))
        return turn

    def _is_turn_retryable(self, turn: AssistantTurn) -> bool:
        """优先读取当前线程传输边界记录的结构化分类，未命中时回退外层错误串解析。"""
        last = getattr(self._boundary_tls, "last_error", None)
        if isinstance(last, tuple) and len(last) == 3 and last[0] is turn:
            return _is_retryable_failover_error(
                turn.error_reason,
                http_status=last[1],
                is_cert_error=last[2],
            )
        return _is_retryable_failover_error(turn.error_reason)

    def _admit_physical_send(
        self,
        *,
        eff_deadline: float,
        lease: _CircuitLease | None,
        is_retry: bool,
    ) -> tuple[bool, float, str]:
        """在最终发送准入临界区内原子复核熔断凭据代次与当前时钟截止时间并登记发送，网络 I/O 留在锁外。"""
        if lease is not None:
            with self._circuit.lock:
                if not self._circuit._is_lease_valid_locked(lease):
                    return False, 0.0, "transport_error:circuit_open"
                with self._switch_lock:
                    rem = eff_deadline - self._clock_fn()
                    if rem <= 0.0:
                        return False, 0.0, "request_deadline_exceeded"
                    self.physical_requests += 1
                    if is_retry:
                        self.same_route_retries += 1
                    return True, rem, ""
        with self._switch_lock:
            rem = eff_deadline - self._clock_fn()
            if rem <= 0.0:
                return False, 0.0, "request_deadline_exceeded"
            self.physical_requests += 1
            if is_retry:
                self.same_route_retries += 1
            return True, rem, ""

    def clone_for_session(
        self,
        *,
        session_id: str | None = None,
        disallow_cross_model_fallback: bool | None = None,
        expected_model: str | None = None,
    ) -> OpenCodeToolChatClient:
        """创建一个共享熔断器状态但拥有独立会话 ID 的每会话客户端。"""
        import uuid

        def _clone_cfg(c: LlmClientConfig, explicit_sid: str | None = None) -> LlmClientConfig:
            needs_sid = bool(PROVIDER_PRESETS.get(c.provider, {}).get("requires_session_header"))
            sid = explicit_sid if (explicit_sid is not None and needs_sid) else (
                str(uuid.uuid4()) if needs_sid else None
            )
            return LlmClientConfig(
                provider=c.provider,
                model=c.model,
                base_url=c.base_url,
                api_key=c.api_key,
                timeout_s=c.timeout_s,
                max_tokens=c.max_tokens,
                temperature=c.temperature,
                supports_vision=c.supports_vision,
                stream=c.stream,
                extra_body=c.extra_body,
                session_id=sid,
                user_agent=c.user_agent,
            )

        eff_disallow = (
            bool(disallow_cross_model_fallback)
            if disallow_cross_model_fallback is not None
            else self.disallow_cross_model_fallback
        )
        eff_expected = (
            str(expected_model).strip()
            if expected_model is not None
            else self.expected_model
        )
        return OpenCodeToolChatClient(
            _clone_cfg(self.config, explicit_sid=session_id),
            fallback_configs=[_clone_cfg(fb) for fb in self.fallback_configs],
            circuit_open_s=self.circuit_open_s,
            concurrency_semaphore=self._concurrency_semaphore,
            circuit_failure_threshold=self.circuit_failure_threshold,
            max_same_route_retries=self.max_same_route_retries,
            same_route_backoff_schedule_s=self.same_route_backoff_schedule_s,
            disallow_cross_model_fallback=eff_disallow,
            expected_model=eff_expected,
            sticky_session_route=self.sticky_session_route,
            sleep_fn=self._sleep_fn,
            jitter_fn=self._jitter_fn,
            clock_fn=self._clock_fn,
            pool_max_idle_s=self._connections.max_idle_s,
            pool_clock_fn=self._connections._clock_fn,
            _circuit_state=self._circuit,
        )

    def with_concurrency_semaphore(
        self,
        semaphore: threading.Semaphore | None,
    ) -> OpenCodeToolChatClient:
        """返回绑定指定全局并发信号量且保留同模型与重试配置的客户端副本。"""
        return OpenCodeToolChatClient(
            self.config,
            fallback_configs=self.fallback_configs,
            circuit_open_s=self.circuit_open_s,
            concurrency_semaphore=semaphore,
            circuit_failure_threshold=self.circuit_failure_threshold,
            max_same_route_retries=self.max_same_route_retries,
            same_route_backoff_schedule_s=self.same_route_backoff_schedule_s,
            disallow_cross_model_fallback=self.disallow_cross_model_fallback,
            expected_model=self.expected_model,
            sticky_session_route=self.sticky_session_route,
            sleep_fn=self._sleep_fn,
            jitter_fn=self._jitter_fn,
            clock_fn=self._clock_fn,
            pool_max_idle_s=self._connections.max_idle_s,
            pool_clock_fn=self._connections._clock_fn,
            _circuit_state=self._circuit,
        )

    def _compute_retry_backoff_s(self, retry_index: int) -> float:
        """根据退避表与随机抖动计算第 ``retry_index`` 次同路由重试前的等待秒数。"""
        sched = self.same_route_backoff_schedule_s
        if retry_index < len(sched):
            base = sched[retry_index]
        else:
            overflow = retry_index - len(sched) + 1
            base = min(6.0, sched[-1] * (2 ** overflow))
        jitter = max(0.0, float(self._jitter_fn(0.75, 1.25)))
        return max(0.0, base * jitter)

    def _enforce_strict_served_model(self, turn: AssistantTurn) -> AssistantTurn:
        """在严格同模型模式下交付工具调用前校验响应实际报告的模型身份，不符则拒收报错。"""
        if turn.fallback:
            return turn
        served = str(turn.model_used or "").strip()
        if not served:
            with self._switch_lock:
                self.served_model_missing_turns += 1
            return turn
        expected = self.expected_model or (self.config.model or "")
        if self.disallow_cross_model_fallback and expected and not is_same_model_family(
            expected, served
        ):
            err_msg = (
                f"cross_model_response_mismatch:requested={expected}:served={served}"
            )
            with self._switch_lock:
                self.attempt_failures_by_error[err_msg] = (
                    int(self.attempt_failures_by_error.get(err_msg, 0)) + 1
                )
            return AssistantTurn(
                content="",
                reasoning_content="",
                tool_calls=(),
                usage=turn.usage,
                fallback=True,
                error_reason=err_msg,
                provider_used=turn.provider_used,
                model_used=served,
            )
        return turn

    def _complete_on_config_with_retries(
        self,
        cfg: LlmClientConfig,
        messages: list[dict[str, Any]],
        tools: Sequence[ToolSpec],
        *,
        max_retries: int | None = None,
        lease: _CircuitLease | None = None,
    ) -> AssistantTurn:
        """在单条路由上执行受总超时与熔断凭据约束的有界退避重试，仅在真实发网前计入物理请求与重试。"""
        eff_retries = self.max_same_route_retries if max_retries is None else max(0, int(max_retries))
        t_route_start = self._clock_fn()
        route_deadline = t_route_start + max(0.05, float(cfg.timeout_s))
        last_turn: AssistantTurn | None = None
        acc_attempt_latency_ms = 0.0
        for attempt in range(eff_retries + 1):
            if attempt > 0:
                # 退避睡醒后先核验剩余截止时间与熔断器凭据有效性，防止旧请求穿过已开路的熔断器
                if (route_deadline - self._clock_fn()) <= 0.05:
                    break
                if lease is not None and not self._circuit.is_lease_still_valid(lease):
                    return AssistantTurn(
                        fallback=True,
                        error_reason="transport_error:circuit_open",
                        usage=TurnUsage(latency_ms=max(0.0, (self._clock_fn() - t_route_start) * 1000.0)),
                        provider_used=cfg.provider,
                        model_used="",
                    )
            turn = self._complete_on_config(
                cfg,
                messages,
                tools,
                deadline=route_deadline,
                is_retry=(attempt > 0),
                lease=lease,
            )
            acc_attempt_latency_ms += max(0.0, float(turn.usage.latency_ms or 0.0))
            if not turn.fallback:
                checked = self._enforce_strict_served_model(turn)
                if checked.fallback:
                    return checked
                elapsed_ms = max(0.0, (self._clock_fn() - t_route_start) * 1000.0)
                total_ms = max(elapsed_ms, acc_attempt_latency_ms)
                if total_ms > float(checked.usage.latency_ms or 0.0):
                    return AssistantTurn(
                        content=checked.content,
                        reasoning_content=checked.reasoning_content,
                        tool_calls=checked.tool_calls,
                        usage=TurnUsage(
                            prompt_tokens=checked.usage.prompt_tokens,
                            completion_tokens=checked.usage.completion_tokens,
                            reasoning_tokens=checked.usage.reasoning_tokens,
                            cached_tokens=checked.usage.cached_tokens,
                            latency_ms=total_ms,
                        ),
                        fallback=False,
                        error_reason=checked.error_reason,
                        provider_used=checked.provider_used,
                        model_used=checked.model_used,
                        fallback_switched_from=checked.fallback_switched_from,
                        attachments_omitted=checked.attachments_omitted,
                    )
                return checked
            if turn.error_reason in ("transport_error:circuit_open", "transport_error:local_queue_timeout"):
                return turn
            last_turn = turn
            err_key = str(turn.error_reason or "unknown_transport_error").strip()
            with self._switch_lock:
                self.attempt_failures_by_error[err_key] = (
                    int(self.attempt_failures_by_error.get(err_key, 0)) + 1
                )
            if not self._is_turn_retryable(turn):
                return turn
            if attempt >= eff_retries:
                break
            rem = route_deadline - self._clock_fn()
            if rem <= 0.05:
                break
            delay = min(self._compute_retry_backoff_s(attempt), max(0.0, rem - 0.05))
            if delay > 0.0:
                self._sleep_fn(delay)
                acc_attempt_latency_ms += delay * 1000.0
                with self._switch_lock:
                    self.retry_backoff_ms_total += delay * 1000.0
        if last_turn is not None:
            elapsed_ms = max(0.0, (self._clock_fn() - t_route_start) * 1000.0)
            total_ms = max(elapsed_ms, acc_attempt_latency_ms)
            if total_ms > float(last_turn.usage.latency_ms or 0.0):
                return AssistantTurn(
                    content=last_turn.content,
                    reasoning_content=last_turn.reasoning_content,
                    tool_calls=last_turn.tool_calls,
                    usage=TurnUsage(
                        prompt_tokens=last_turn.usage.prompt_tokens,
                        completion_tokens=last_turn.usage.completion_tokens,
                        reasoning_tokens=last_turn.usage.reasoning_tokens,
                        cached_tokens=last_turn.usage.cached_tokens,
                        latency_ms=total_ms,
                    ),
                    fallback=last_turn.fallback,
                    error_reason=last_turn.error_reason,
                    provider_used=last_turn.provider_used,
                    model_used=last_turn.model_used,
                    fallback_switched_from=last_turn.fallback_switched_from,
                    attachments_omitted=last_turn.attachments_omitted,
                )
            return last_turn
        return AssistantTurn(fallback=True, error_reason="route_attempts_exhausted")

    def complete_turn(
        self,
        messages: list[dict[str, Any]],
        tools: Sequence[ToolSpec],
    ) -> AssistantTurn:
        """通过同路由重试、故障转移与带代次/所有权校验的连续失败阈值熔断器执行一轮补全请求。"""
        t_total = self._clock_fn()
        lease = self._circuit.acquire_primary_lease(self._clock_fn())

        # 单路由无备用网关时同样受共享熔断器保护，熔断开启期间快速失败避免雪崩冲击
        if not self.fallback_configs:
            if not lease.try_primary:
                return AssistantTurn(
                    fallback=True,
                    error_reason="transport_error:circuit_open",
                    provider_used=self.config.provider,
                    model_used=self.config.model or "",
                )
            settled = False
            try:
                turn = self._complete_on_config_with_retries(
                    self.config,
                    messages,
                    tools,
                    max_retries=(0 if lease.is_half_open_probe else self.max_same_route_retries),
                    lease=lease,
                )
                if not turn.fallback:
                    self._circuit.record_primary_success(lease)
                    settled = True
                    return turn
                if self._is_local_queue_timeout(turn):
                    # 本地排队超时未发送网络请求，不计入远端失败次数，仅释放半开探测锁。
                    if lease.is_half_open_probe:
                        self._circuit.release_half_open_probe(lease, close_circuit=False)
                        settled = True
                    return turn
                retryable = self._is_turn_retryable(turn)
                if retryable:
                    self._circuit.record_primary_failure(
                        self._clock_fn(),
                        self.circuit_open_s,
                        failure_threshold=self.circuit_failure_threshold,
                        lease=lease,
                    )
                    settled = True
                elif lease.is_half_open_probe:
                    self._circuit.release_half_open_probe(lease, close_circuit=True)
                    settled = True
                return turn
            finally:
                if lease.is_half_open_probe and not settled:
                    self._circuit.release_half_open_probe(lease, close_circuit=False)

        if lease.try_primary:
            attempt_order: list[tuple[bool, LlmClientConfig]] = [(True, self.config)] + [
                (False, fb) for fb in self.fallback_configs
            ]
        else:
            attempt_order = [(False, fb) for fb in self.fallback_configs]

        # 首轮从主路由开始，后续优先沿用本会话成功路由；半开探测仍由共享熔断器裁定。
        if self.sticky_session_route and not lease.is_half_open_probe:
            with self._switch_lock:
                preferred = self._preferred_route
            attempt_order.sort(key=lambda route: route[1] is not preferred)

        first_primary_err = ""
        last_turn: AssistantTurn | None = None
        probe_settled = False
        try:
            for is_primary, cfg in attempt_order:
                # 半开探测最多执行 1 次物理尝试，禁止在探测锁内做嵌套同路由重试
                route_retries = (
                    0 if (is_primary and lease.is_half_open_probe) else self.max_same_route_retries
                )
                turn = self._complete_on_config_with_retries(
                    cfg,
                    messages,
                    tools,
                    max_retries=route_retries,
                    lease=(lease if is_primary else None),
                )
                if not turn.fallback:
                    if is_primary:
                        if self.sticky_session_route:
                            with self._switch_lock:
                                self._preferred_route = cfg
                        self._circuit.record_primary_success(lease)
                        probe_settled = True
                        return turn
                    # 由备用路由提供服务：保留响应真实返回的 model_used，禁止无条件用 cfg.model 覆盖
                    total_ms = max(
                        (self._clock_fn() - t_total) * 1000.0,
                        float(turn.usage.latency_ms or 0.0),
                    )
                    with self._switch_lock:
                        self.fallback_served_turns += 1
                        previous = self.config
                        reason = first_primary_err or "circuit_open"
                        if self.sticky_session_route:
                            previous = self._preferred_route
                            switched = previous is not cfg
                            self._preferred_route = cfg
                            if previous is not self.config:
                                reason = "session_route_failed"
                            switched_note = f"{previous.provider}:{previous.model} ({reason})" if switched else ""
                        else:
                            switched = bool(lease.try_primary and first_primary_err)
                            switched_note = f"{previous.provider}:{previous.model} ({reason})"
                        if switched:
                            self.fallback_switches += 1
                    return AssistantTurn(
                        content=turn.content,
                        reasoning_content=turn.reasoning_content,
                        tool_calls=turn.tool_calls,
                        usage=TurnUsage(
                            prompt_tokens=turn.usage.prompt_tokens,
                            completion_tokens=turn.usage.completion_tokens,
                            reasoning_tokens=turn.usage.reasoning_tokens,
                            cached_tokens=turn.usage.cached_tokens,
                            latency_ms=total_ms,
                        ),
                        fallback=False,
                        error_reason="",
                        provider_used=turn.provider_used or cfg.provider,
                        model_used=turn.model_used,
                        fallback_switched_from=switched_note,
                        attachments_omitted=turn.attachments_omitted,
                    )

                # 当前路由经尝试后仍失败
                last_turn = turn
                # 若主路由在同路由退避期间因其他线程开路而提前中止，直接转入备用路由而不重复记失败
                if is_primary and turn.error_reason == "transport_error:circuit_open":
                    first_primary_err = "circuit_open"
                    continue
                if self._is_local_queue_timeout(turn):
                    if is_primary:
                        first_primary_err = turn.error_reason
                        if lease.is_half_open_probe:
                            self._circuit.release_half_open_probe(lease, close_circuit=False)
                            probe_settled = True
                    return turn
                retryable = self._is_turn_retryable(turn)
                if is_primary:
                    first_primary_err = turn.error_reason
                    if retryable:
                        self._circuit.record_primary_failure(
                            self._clock_fn(),
                            self.circuit_open_s,
                            failure_threshold=self.circuit_failure_threshold,
                            lease=lease,
                        )
                        probe_settled = True
                    elif lease.is_half_open_probe:
                        # 遇到不可重试的客户端错误时释放 half_open 探测锁，不触发熔断打开
                        self._circuit.release_half_open_probe(lease, close_circuit=True)
                        probe_settled = True
                if not retryable:
                    return turn
        finally:
            if lease.is_half_open_probe and not probe_settled:
                self._circuit.release_half_open_probe(lease, close_circuit=False)

        return last_turn or AssistantTurn(fallback=True, error_reason="all_routes_failed")

    def _complete_on_config(
        self,
        cfg: LlmClientConfig,
        messages: list[dict[str, Any]],
        tools: Sequence[ToolSpec],
        *,
        deadline: float | None = None,
        is_retry: bool = False,
        lease: _CircuitLease | None = None,
    ) -> AssistantTurn:
        """在指定的 ``LlmClientConfig`` 上执行一次流式多轮补全请求（按需受全局并发信号量约束）。"""
        sem = self._concurrency_semaphore
        if sem is None:
            return self._invoke_complete_unlocked(
                cfg, messages, tools, deadline=deadline, is_retry=is_retry, lease=lease
            )
        if hasattr(sem, "acquire") and hasattr(sem, "release"):
            t_wait = self._clock_fn()
            rem = (
                (float(deadline) - t_wait)
                if deadline is not None
                else max(0.05, float(cfg.timeout_s))
            )
            if rem <= 0.0 or not sem.acquire(timeout=rem):
                with self._switch_lock:
                    self.local_queue_timeouts += 1
                return AssistantTurn(
                    fallback=True,
                    error_reason="transport_error:local_queue_timeout",
                    usage=TurnUsage(latency_ms=max(0.0, (self._clock_fn() - t_wait) * 1000.0)),
                    provider_used=cfg.provider,
                    model_used="",
                )
            try:
                return self._invoke_complete_unlocked(
                    cfg, messages, tools, deadline=deadline, is_retry=is_retry, lease=lease
                )
            finally:
                sem.release()
        with sem:
            return self._invoke_complete_unlocked(
                cfg, messages, tools, deadline=deadline, is_retry=is_retry, lease=lease
            )

    def _invoke_complete_unlocked(
        self,
        cfg: LlmClientConfig,
        messages: list[dict[str, Any]],
        tools: Sequence[ToolSpec],
        *,
        deadline: float | None = None,
        is_retry: bool = False,
        lease: _CircuitLease | None = None,
    ) -> AssistantTurn:
        """兼容仅接受基础参数的内部替换实现，同时向正式实现透传截止时间与熔断凭据。"""
        try:
            params = inspect.signature(self._complete_on_config_unlocked).parameters
            accepts_kwargs = "deadline" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            accepts_kwargs = True
        if not accepts_kwargs:
            return self._complete_on_config_unlocked(cfg, messages, tools)
        return self._complete_on_config_unlocked(
            cfg,
            messages,
            tools,
            deadline=deadline,
            is_retry=is_retry,
            lease=lease,
        )

    def _complete_on_config_unlocked(
        self,
        cfg: LlmClientConfig,
        messages: list[dict[str, Any]],
        tools: Sequence[ToolSpec],
        *,
        deadline: float | None = None,
        is_retry: bool = False,
        lease: _CircuitLease | None = None,
    ) -> AssistantTurn:
        """在指定的 ``LlmClientConfig`` 上执行一次流式多轮补全请求。"""
        req_messages = messages if cfg.supports_vision else _strip_images_for_text_only(messages)
        payload: dict[str, Any] = {
            "model": cfg.model,
            "messages": req_messages,
            "tools": [t.to_openai_tool() for t in tools],
            "max_tokens": cfg.max_tokens,
            "temperature": cfg.temperature,
            "stream": cfg.stream,
        }
        if cfg.stream:
            payload["stream_options"] = {"include_usage": True}
        if cfg.extra_body:
            for ek, ev in cfg.extra_body.items():
                if ek not in _RESERVED_PAYLOAD_KEYS:
                    payload[ek] = ev

        body = json.dumps(payload, allow_nan=False, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
            "User-Agent": cfg.user_agent,
        }
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"
        if cfg.session_id and PROVIDER_PRESETS.get(cfg.provider, {}).get("requires_session_header"):
            headers["x-opencode-session"] = cfg.session_id

        parsed = urllib.parse.urlparse(cfg.base_url)
        req_path = f"{parsed.path.rstrip('/')}/chat/completions"
        default_port = 443 if parsed.scheme == "https" else 80
        origin = (parsed.scheme, parsed.hostname, default_port if parsed.port is None else parsed.port)
        t0 = time.perf_counter()
        eff_deadline = (
            float(deadline) if deadline is not None else (self._clock_fn() + cfg.timeout_s)
        )
        init_timeout = max(0.05, eff_deadline - self._clock_fn())
        conn, reused_conn = self._connections.take(origin, init_timeout)
        resp = None
        reusable = False
        try:
            for reconnect in (False, True):
                if eff_deadline <= self._clock_fn():
                    raise TimeoutError("request_deadline_exceeded")
                admitted, rem, reject_reason = self._admit_physical_send(
                    eff_deadline=eff_deadline, lease=lease, is_retry=is_retry or reconnect,
                )
                if not admitted:
                    if reject_reason == "transport_error:circuit_open":
                        return AssistantTurn(
                            usage=TurnUsage(latency_ms=(time.perf_counter() - t0) * 1000.0),
                            fallback=True, error_reason=reject_reason, provider_used=cfg.provider,
                        )
                    raise TimeoutError(reject_reason or "request_deadline_exceeded")
                try:
                    conn.timeout = rem
                    if conn.sock is not None:
                        conn.sock.settimeout(rem)
                    conn.request("POST", req_path, body=body, headers=headers)
                    if conn.sock is not None:
                        rem = eff_deadline - self._clock_fn()
                        if rem <= 0.0:
                            raise TimeoutError("request_deadline_exceeded")
                        conn.sock.settimeout(rem)
                    resp = conn.getresponse()
                    break
                except (http.client.RemoteDisconnected, http.client.BadStatusLine, EOFError,
                        BrokenPipeError, ConnectionResetError, ssl.SSLError) as exc:
                    if reconnect or (lease is not None and lease.is_half_open_probe):
                        raise
                    if isinstance(exc, ssl.SSLError):
                        if isinstance(exc, ssl.SSLCertVerificationError) or _is_cert_error_text(str(exc)):
                            raise
                        # 新连接沿用原有的意外 EOF 重连规则；其他 TLS 错误仅在复用时静默恢复。
                        if not reused_conn and not isinstance(exc, ssl.SSLEOFError):
                            raise
                    conn.close()
                    # 重连只在尚未收到响应头时发生。新连接仍须重新通过物理发送准入。
                    conn, reused_conn = self._connections.take(origin, init_timeout, fresh=True)
            if self._clock_fn() > eff_deadline:
                raise TimeoutError("request_deadline_exceeded")
            if resp.status >= 400:
                err_body = b""
                try:
                    err_body = resp.read(1024)
                except Exception:
                    err_body = b""
                raise _TransportBoundaryError(
                    _classify_http_error(resp.status, err_body),
                    http_status=int(resp.status),
                )
            ctype = (resp.getheader("Content-Type") or "").lower()

            if not cfg.stream or "text/event-stream" not in ctype:
                chunks: list[bytes] = []
                total_bytes = 0
                while True:
                    chunk = _read_chunk_with_deadline(
                        resp, conn, eff_deadline, clock_fn=self._clock_fn
                    )
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > _MAX_RESPONSE_BYTES:
                        raise RuntimeError("response_too_large")
                    chunks.append(chunk)
                data = json.loads(b"".join(chunks).decode("utf-8", errors="replace"))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                # 仅记录响应体实际报告的模型；缺失时保持空串绝不拿请求配置冒充服务模型
                served_model = str(data.get("model") or "").strip() if isinstance(data, dict) else ""
                reusable = True
                return self._parse_non_stream_response(
                    data,
                    latency_ms=dt_ms,
                    provider_used=cfg.provider,
                    model_used=served_model,
                    attachments_omitted=not cfg.supports_vision,
                )

            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tc_accum: dict[int, dict[str, str]] = {}
            usage_obj: dict[str, Any] | None = None
            sse_served_model = ""
            saw_done = False
            finish_reason: str | None = None
            stream_err = False
            buf = b""
            total_bytes = 0

            while True:
                chunk = _read_chunk_with_deadline(
                    resp, conn, eff_deadline, clock_fn=self._clock_fn
                )
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > _MAX_RESPONSE_BYTES:
                    raise RuntimeError("response_too_large")
                buf += chunk
                while b"\n" in buf:
                    raw_line, buf = buf.split(b"\n", 1)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        saw_done = True
                        break
                    try:
                        chunk_json = json.loads(data_str)
                    except ValueError:
                        stream_err = True
                        continue
                    if isinstance(chunk_json.get("error"), dict):
                        raise RuntimeError(_classify_sse_error(chunk_json["error"]))
                    if isinstance(chunk_json.get("model"), str) and chunk_json["model"].strip():
                        chunk_model = chunk_json["model"].strip()
                        sse_served_model = chunk_model
                        expected_anchor = self.expected_model or (self.config.model or "")
                        # 逐片核验流中每个非空模型身份，防止前序异模型工具分片被末尾同名分片覆盖放行
                        if (
                            self.disallow_cross_model_fallback
                            and expected_anchor
                            and not is_same_model_family(expected_anchor, chunk_model)
                        ):
                            dt_ms = (time.perf_counter() - t0) * 1000.0
                            return AssistantTurn(
                                content="",
                                reasoning_content="",
                                tool_calls=(),
                                usage=_extract_usage(usage_obj, latency_ms=dt_ms),
                                fallback=True,
                                error_reason=(
                                    f"cross_model_response_mismatch:"
                                    f"requested={expected_anchor}:served={chunk_model}"
                                ),
                                provider_used=cfg.provider,
                                model_used=chunk_model,
                            )
                    if isinstance(chunk_json.get("usage"), dict):
                        usage_obj = chunk_json["usage"]
                    choices = chunk_json.get("choices")
                    if not isinstance(choices, list) or not choices:
                        continue
                    first = choices[0]
                    if not isinstance(first, dict):
                        continue
                    fr = first.get("finish_reason")
                    if isinstance(fr, str) and fr.strip():
                        finish_reason = fr.strip()
                    delta = first.get("delta") or first.get("message") or {}
                    if not isinstance(delta, dict):
                        continue
                    c_delta = delta.get("content")
                    if isinstance(c_delta, str) and c_delta:
                        content_parts.append(c_delta)
                    r_delta = delta.get("reasoning_content") or delta.get("reasoning")
                    if isinstance(r_delta, str) and r_delta:
                        reasoning_parts.append(r_delta)
                    raw_tcs = delta.get("tool_calls")
                    if isinstance(raw_tcs, list):
                        for tc in raw_tcs:
                            if not isinstance(tc, dict):
                                continue
                            idx = int(tc.get("index", 0))
                            slot = tc_accum.setdefault(
                                idx, {"id": f"call_{idx}", "name": "", "arguments": ""}
                            )
                            if isinstance(tc.get("id"), str) and tc["id"]:
                                slot["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if isinstance(fn, dict):
                                if isinstance(fn.get("name"), str) and fn["name"]:
                                    slot["name"] += fn["name"]
                                if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                                    slot["arguments"] += fn["arguments"]
                if saw_done:
                    break

            dt_ms = (time.perf_counter() - t0) * 1000.0
            # 流式响应同样仅保留上游实际报告的模型名，缺失时不伪填请求模型
            resolved_served_model = sse_served_model
            if finish_reason in _REFUSAL_FINISH_REASONS:
                return AssistantTurn(
                    content="",
                    reasoning_content="",
                    tool_calls=(),
                    usage=_extract_usage(usage_obj, latency_ms=dt_ms),
                    fallback=True,
                    error_reason="content_filter_refusal",
                    provider_used=cfg.provider,
                    model_used=resolved_served_model,
                )
            if stream_err:
                return AssistantTurn(
                    content="",
                    reasoning_content="",
                    tool_calls=(),
                    usage=_extract_usage(usage_obj, latency_ms=dt_ms),
                    fallback=True,
                    error_reason="corrupted_sse_stream",
                    provider_used=cfg.provider,
                    model_used=resolved_served_model,
                )
            clean_termination = saw_done or (finish_reason in _VALID_FINISH_REASONS)
            if not clean_termination:
                return AssistantTurn(
                    content="",
                    reasoning_content="",
                    tool_calls=(),
                    usage=_extract_usage(usage_obj, latency_ms=dt_ms),
                    fallback=True,
                    error_reason="truncated_sse_stream",
                    provider_used=cfg.provider,
                    model_used=resolved_served_model,
                )

            calls: list[ToolCall] = []
            for idx in sorted(tc_accum):
                slot = tc_accum[idx]
                if not slot["name"].strip():
                    continue
                calls.append(
                    ToolCall(
                        call_id=slot["id"],
                        name=slot["name"].strip(),
                        arguments=_parse_tool_arguments(slot["arguments"]),
                        raw_arguments=slot["arguments"],
                    )
                )
            reusable = True
            return AssistantTurn(
                attachments_omitted=not cfg.supports_vision,
                content="".join(content_parts),
                reasoning_content="".join(reasoning_parts),
                tool_calls=tuple(calls),
                usage=_extract_usage(usage_obj, latency_ms=dt_ms),
                provider_used=cfg.provider,
                model_used=resolved_served_model,
            )
        except Exception as exc:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            http_status = exc.http_status if isinstance(exc, _TransportBoundaryError) else None
            is_cert_err = (
                exc.is_cert_error
                if isinstance(exc, _TransportBoundaryError)
                else (
                    isinstance(exc, ssl.SSLCertVerificationError)
                    or (isinstance(exc, ssl.SSLError) and _is_cert_error_text(str(exc)))
                )
            )
            if is_cert_err:
                safe_msg = "certificate_verify_failed"
                exc_name = type(exc).__name__
            elif isinstance(exc, _TransportBoundaryError):
                safe_msg = exc.code
                exc_name = "RuntimeError"
            elif isinstance(exc, (RuntimeError, TimeoutError)):
                safe_msg = str(exc)
                exc_name = type(exc).__name__
            else:
                safe_msg = type(exc).__name__
                exc_name = type(exc).__name__
            return self._record_boundary_error(
                AssistantTurn(
                    content="",
                    reasoning_content="",
                    tool_calls=(),
                    usage=TurnUsage(latency_ms=dt_ms),
                    fallback=True,
                    error_reason=f"transport_error:{exc_name}:{safe_msg[:64]}",
                    provider_used=cfg.provider,
                    model_used="",
                ),
                http_status=http_status,
                is_cert_error=is_cert_err,
            )
        finally:
            if isinstance(resp, http.client.HTTPResponse):
                if reusable and conn.sock is not None and resp.chunked and not resp.isclosed():
                    # 完整 SSE 常在 DONE 后紧跟 HTTP 结束块；限时读取它，拖延或多余数据均弃用连接。
                    rem = eff_deadline - self._clock_fn()
                    if rem > 0:
                        try:
                            conn.sock.settimeout(min(rem, 0.05))
                            reusable = not resp.read1(1)
                        except (OSError, http.client.HTTPException):
                            reusable = False
                elif reusable and conn.sock is not None and not resp.chunked and resp.length == 0 and not resp.isclosed():
                    # 定长正文读尽后，Python 3.9 的 read1 仍可能保留响应流。
                    try:
                        reusable = not resp.read(1)
                    except (OSError, http.client.HTTPException):
                        reusable = False
                reusable = reusable and not resp.will_close and resp.isclosed() and not resp.length
                resp.close()
            else:
                reusable = False
            if reusable and conn.sock is not None:
                self._connections.put(origin, conn)
            else:
                conn.close()

    def close(self) -> None:
        """释放本会话持有的空闲连接。"""
        self._connections.close()

    @staticmethod
    def _parse_non_stream_response(
        data: dict[str, Any],
        *,
        latency_ms: float,
        provider_used: str = "",
        model_used: str = "",
        attachments_omitted: bool = False,
    ) -> AssistantTurn:
        choices = data.get("choices") or []
        first = choices[0] if choices and isinstance(choices[0], dict) else {}
        fr = str(first.get("finish_reason") or "").strip().lower() if isinstance(first, dict) else ""
        if fr in _REFUSAL_FINISH_REASONS:
            return AssistantTurn(
                content="",
                reasoning_content="",
                tool_calls=(),
                usage=_extract_usage(data.get("usage"), latency_ms=latency_ms),
                fallback=True,
                error_reason="content_filter_refusal",
                provider_used=provider_used,
                model_used=model_used,
            )
        msg = first.get("message") if isinstance(first, dict) else {}
        if not isinstance(msg, dict):
            msg = {}
        content = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        calls: list[ToolCall] = []
        raw_tcs = msg.get("tool_calls")
        if isinstance(raw_tcs, list):
            for idx, tc in enumerate(raw_tcs):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                name = str(fn.get("name") or "").strip()
                if not name:
                    continue
                raw_args = str(fn.get("arguments") or "")
                calls.append(
                    ToolCall(
                        call_id=str(tc.get("id") or f"call_{idx}"),
                        name=name,
                        arguments=_parse_tool_arguments(raw_args),
                        raw_arguments=raw_args,
                    )
                )
        return AssistantTurn(
            attachments_omitted=attachments_omitted,
            content=content,
            reasoning_content=reasoning,
            tool_calls=tuple(calls),
            usage=_extract_usage(data.get("usage"), latency_ms=latency_ms),
            provider_used=provider_used,
            model_used=model_used,
        )


def _extract_text_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(
            str(block.get("text", ""))
            for block in value
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def _extract_choice_content(response_json: dict[str, Any]) -> str:
    choices = response_json.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("missing choices in chat completion response")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ValueError("missing message in chat completion choice")
    content = message.get("content")
    if isinstance(content, (str, list)):
        return _extract_text_value(content)
    raise ValueError("unsupported message content type")


def _extract_sse_delta_content(chunk_json: dict[str, Any]) -> str:
    choices = chunk_json.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    delta = first.get("delta")
    if isinstance(delta, dict):
        return _extract_text_value(delta.get("content"))
    message = first.get("message")
    if isinstance(message, dict):
        return _extract_text_value(message.get("content"))
    return ""


class RequestCancelToken:
    """通过关闭连接中的套接字取消当前请求。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = threading.Event()
        self._conn: http.client.HTTPConnection | None = None

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()

    def attach(self, conn: http.client.HTTPConnection) -> bool:
        with self._lock:
            if self._cancelled.is_set():
                return False
            self._conn = conn
            return True

    def detach(self) -> None:
        with self._lock:
            self._conn = None

    def cancel(self) -> None:
        self._cancelled.set()
        with self._lock:
            conn = self._conn
            sock = conn.sock if conn is not None else None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class DecisionDeadlineError(TimeoutError):
    """请求超过单调时钟截止时间。"""


class DecisionCancelledError(RuntimeError):
    """请求已取消。"""


class DecisionHttpStatusError(RuntimeError):
    def __init__(self, status: int) -> None:
        self.status = status
        super().__init__(f"http_{status}")


class JsonDecisionTransport:
    """按截止时间读取一次决策响应，支持 Keep-Alive 连接池复用并安全排空流。"""

    def __init__(
        self,
        config: LlmClientConfig,
        *,
        pool_max_idle_s: float = 10.0,
        pool_clock_fn: Callable[[], float] = time.monotonic,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self._clock_fn = clock_fn
        self._connections = _HttpConnectionPool(pool_max_idle_s, pool_clock_fn)
        self._stats_lock = threading.Lock()
        self.total_requests: int = 0
        self.reused_connections: int = 0
        self.last_usage: dict[str, int] = {}

    def close(self) -> None:
        """关闭并清理连接池中的所有空闲 HTTP/HTTPS 连接。"""
        self._connections.close()

    def complete(
        self,
        payload: dict[str, Any],
        *,
        is_complete: Callable[[str], bool],
        deadline: float,
        cancel_token: RequestCancelToken | None = None,
    ) -> str:
        """执行单次 JSON/SSE 决策请求；响应可复用且完整排空时归还连接池。"""
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
            "User-Agent": self.config.user_agent,
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        if self.config.session_id:
            headers["x-opencode-session"] = self.config.session_id

        parsed_url = urllib.parse.urlparse(self.config.base_url)
        base_path = parsed_url.path.rstrip("/")
        req_path = f"{base_path}/chat/completions"
        default_port = 443 if parsed_url.scheme == "https" else 80
        origin = (
            parsed_url.scheme,
            parsed_url.hostname or "",
            default_port if parsed_url.port is None else parsed_url.port,
        )

        init_timeout = self._remaining_timeout(deadline, cancel_token)
        conn, reused_conn = self._connections.take(origin, init_timeout)
        resp: http.client.HTTPResponse | None = None
        reusable = False
        try:
            for reconnect in (False, True):
                rem_timeout = self._remaining_timeout(deadline, cancel_token)
                if cancel_token is not None and not cancel_token.attach(conn):
                    raise DecisionCancelledError("request_cancelled")
                try:
                    conn.timeout = rem_timeout
                    if conn.sock is not None:
                        conn.sock.settimeout(rem_timeout)
                    conn.request("POST", req_path, body=body, headers=headers)
                    self._apply_sock_timeout(conn, deadline, cancel_token)
                    resp = conn.getresponse()
                    with self._stats_lock:
                        self.total_requests += 1
                        if reused_conn:
                            self.reused_connections += 1
                    break
                except (
                    http.client.RemoteDisconnected,
                    http.client.BadStatusLine,
                    EOFError,
                    BrokenPipeError,
                    ConnectionResetError,
                    ssl.SSLError,
                ) as exc:
                    if cancel_token is not None:
                        cancel_token.detach()
                    if cancel_token is not None and cancel_token.is_cancelled:
                        raise DecisionCancelledError("request_cancelled") from exc
                    if reconnect:
                        raise
                    if isinstance(exc, ssl.SSLError):
                        if isinstance(exc, ssl.SSLCertVerificationError) or _is_cert_error_text(str(exc)):
                            raise
                        if not reused_conn and not isinstance(exc, ssl.SSLEOFError):
                            raise
                    # 仅在发送或读取响应头阶段遇空闲连接断开时静默重连一次。
                    conn.close()
                    rem_timeout = self._remaining_timeout(deadline, cancel_token)
                    conn, reused_conn = self._connections.take(origin, rem_timeout, fresh=True)

            assert resp is not None
            if resp.status < 200 or resp.status >= 300:
                raise DecisionHttpStatusError(resp.status)

            content_type = (resp.getheader("Content-Type") or "").lower()
            if "text/event-stream" in content_type:
                text, saw_done = self._read_sse_text(
                    conn,
                    resp,
                    deadline=deadline,
                    cancel_token=cancel_token,
                    is_complete=is_complete,
                )
                reusable = self._drain_for_keepalive(
                    conn,
                    resp,
                    deadline=deadline,
                    cancel_token=cancel_token,
                    drain_budget_s=(0.05 if saw_done else 0.02),
                )
                return text

            text = self._read_json_text(
                conn, resp, deadline=deadline, cancel_token=cancel_token
            )
            reusable = self._drain_for_keepalive(
                conn,
                resp,
                deadline=deadline,
                cancel_token=cancel_token,
                drain_budget_s=0.05,
            )
            return text
        finally:
            if cancel_token is not None:
                cancel_token.detach()
            cancelled = cancel_token is not None and cancel_token.is_cancelled
            if isinstance(resp, http.client.HTTPResponse):
                reusable = (
                    reusable
                    and not cancelled
                    and not resp.will_close
                    and resp.isclosed()
                    and not resp.length
                )
                try:
                    resp.close()
                except Exception:
                    reusable = False
            else:
                reusable = False
            if reusable and conn is not None and conn.sock is not None:
                self._connections.put(origin, conn)
            elif conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _drain_for_keepalive(
        self,
        conn: http.client.HTTPConnection,
        resp: http.client.HTTPResponse,
        *,
        deadline: float,
        cancel_token: RequestCancelToken | None,
        drain_budget_s: float = 0.05,
    ) -> bool:
        """排空尾部块（如 chunked 结束标记 `0\\r\\n\\r\\n`），仅在安全闭合后允许连接回池。"""
        if cancel_token is not None and cancel_token.is_cancelled:
            return False
        if resp.will_close or conn.sock is None:
            return False
        if resp.isclosed() and not resp.length:
            return True

        drain_deadline = min(deadline, self._clock_fn() + max(0.005, float(drain_budget_s)))
        drained = 0
        try:
            if not resp.chunked and resp.length == 0 and not resp.isclosed():
                rem = drain_deadline - self._clock_fn()
                if rem <= 0.0:
                    return False
                conn.sock.settimeout(rem)
                if resp.read(1):
                    return False
                return resp.isclosed() and not resp.will_close and not resp.length

            while not resp.isclosed():
                if cancel_token is not None and cancel_token.is_cancelled:
                    return False
                rem = drain_deadline - self._clock_fn()
                if rem <= 0.0:
                    return False
                conn.sock.settimeout(rem)
                chunk = resp.read1(4096)
                if not chunk:
                    break
                drained += len(chunk)
                if drained > 65536:
                    return False
        except (OSError, TimeoutError, socket.timeout, http.client.HTTPException):
            return False
        return resp.isclosed() and not resp.will_close and not resp.length

    def _remaining_timeout(
        self, deadline: float, cancel_token: RequestCancelToken | None
    ) -> float:
        if cancel_token is not None and cancel_token.is_cancelled:
            raise DecisionCancelledError("request_cancelled")
        remaining = deadline - self._clock_fn()
        if remaining <= 0.0:
            raise DecisionDeadlineError("request_deadline_exceeded")
        return max(0.005, remaining)

    def _apply_sock_timeout(
        self,
        conn: http.client.HTTPConnection,
        deadline: float,
        cancel_token: RequestCancelToken | None,
    ) -> None:
        timeout = self._remaining_timeout(deadline, cancel_token)
        sock = conn.sock
        if sock is not None:
            sock.settimeout(timeout)

    def _response_chunks(self, conn, resp, deadline, cancel_token):
        """两个决策客户端沿用多轮传输的限时分块读取，并检查异步取消。"""
        while True:
            if cancel_token is not None and cancel_token.is_cancelled:
                raise DecisionCancelledError("request_cancelled")
            chunk = _read_chunk_with_deadline(resp, conn, deadline, clock_fn=self._clock_fn)
            if cancel_token is not None and cancel_token.is_cancelled:
                raise DecisionCancelledError("request_cancelled")
            if not chunk:
                break
            yield chunk

    def _read_sse_text(
        self,
        conn: http.client.HTTPConnection,
        resp: http.client.HTTPResponse,
        *,
        deadline: float,
        cancel_token: RequestCancelToken | None,
        is_complete: Callable[[str], bool],
    ) -> tuple[str, bool]:
        """读取 SSE 流直至 `[DONE]`、流结束或 `is_complete` 满足（顺带短暂捕获末尾 `usage`）。"""
        content = ""
        pending = b""
        saw_done = False
        complete_seen = False
        grace_deadline: float | None = None
        usage_found: dict[str, int] = {}
        self.last_usage = {}
        chunks = self._response_chunks(conn, resp, deadline, cancel_token)
        # 最后的换行也结算以连接关闭而非换行结束的末条 SSE 记录。
        try:
            for chunk in chain(chunks, (b"\n",)):
                lines = (pending + chunk).split(b"\n")
                pending = lines.pop()
                for line in lines:
                    data = line.strip()
                    if not data.startswith(b"data:"):
                        continue
                    payload = data[5:].strip()
                    if payload == b"[DONE]":
                        saw_done = True
                        self.last_usage = usage_found
                        return content, True
                    try:
                        chunk_obj = json.loads(payload.decode("utf-8", errors="replace"))
                    except ValueError:
                        continue
                    if isinstance(chunk_obj, dict):
                        if isinstance(chunk_obj.get("usage"), dict):
                            u = _extract_usage(chunk_obj.get("usage"), latency_ms=0.0)
                            usage_found = {
                                "prompt_tokens": int(u.prompt_tokens),
                                "completion_tokens": int(u.completion_tokens),
                                "cache_hit_tokens": int(u.cached_tokens),
                                "total_tokens": int(u.prompt_tokens + u.completion_tokens),
                            }
                        if not complete_seen:
                            content += _extract_sse_delta_content(chunk_obj)
                            if is_complete(content):
                                complete_seen = True
                                grace_deadline = min(deadline, self._clock_fn() + 0.12)
                if complete_seen:
                    if usage_found or saw_done or (grace_deadline is not None and self._clock_fn() >= grace_deadline):
                        self.last_usage = usage_found
                        return content, saw_done
                    if conn.sock is not None and grace_deadline is not None:
                        rem_grace = max(0.005, grace_deadline - self._clock_fn())
                        try:
                            conn.sock.settimeout(rem_grace)
                        except OSError:
                            self.last_usage = usage_found
                            return content, saw_done
        except (TimeoutError, socket.timeout, OSError, http.client.HTTPException):
            # 正文 JSON 已完整闭合时，仅宽容吞掉用于读取尾包 usage 的短暂超时/断流。
            if complete_seen:
                self.last_usage = usage_found
                return content, saw_done
            raise
        self.last_usage = usage_found
        return content, saw_done

    def _read_json_text(
        self,
        conn: http.client.HTTPConnection,
        resp: http.client.HTTPResponse,
        *,
        deadline: float,
        cancel_token: RequestCancelToken | None,
    ) -> str:
        raw = b"".join(self._response_chunks(conn, resp, deadline, cancel_token)).decode("utf-8")
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and isinstance(parsed.get("usage"), dict):
            u = _extract_usage(parsed.get("usage"), latency_ms=0.0)
            self.last_usage = {
                "prompt_tokens": int(u.prompt_tokens),
                "completion_tokens": int(u.completion_tokens),
                "cache_hit_tokens": int(u.cached_tokens),
                "total_tokens": int(u.prompt_tokens + u.completion_tokens),
            }
        else:
            self.last_usage = {}
        return _extract_choice_content(parsed)

_is_same_model_family = is_same_model_family
