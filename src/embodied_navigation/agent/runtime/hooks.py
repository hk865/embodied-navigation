"""Lifecycle hook interfaces and default safety hooks for EmbodiedAgentRuntime.

Agent hooks operate strictly on the cognitive/tool lifecycle (tail state delta
injection, tool payload sanitation/bounding, and task-level finish verification).
Perception/SLAM/memory updates remain asynchronous inside the world daemon.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Iterable, Protocol

from embodied_navigation.agent.runtime.types import (
    FinishCheckResult,
    ToolCall,
    ToolResult,
)


class BeforeTurnHook(Protocol):
    """Produces an append-only tail status delta string right before an observation."""

    def __call__(self, turn_index: int) -> str: ...


class AfterToolHook(Protocol):
    """Inspects, redacts, or bounds a tool result before entering conversation context."""

    def __call__(self, call: ToolCall, result: ToolResult) -> ToolResult: ...


class BeforeFinishHook(Protocol):
    """Validates whether ``finish_task`` satisfies the active task predicate."""

    def __call__(self, call: ToolCall) -> FinishCheckResult: ...


def strip_host_paths_recursive(
    value: Any, *, forbidden_keys: Iterable[str] = ("rgb_path", "local_map_path", "file_path")
) -> Any:
    """Recursively remove host filesystem path keys before tool payloads reach the LLM."""
    bad = set(forbidden_keys)
    if isinstance(value, dict):
        return {
            k: strip_host_paths_recursive(v, forbidden_keys=bad)
            for k, v in value.items()
            if str(k) not in bad
        }
    if isinstance(value, list):
        return [strip_host_paths_recursive(v, forbidden_keys=bad) for v in value]
    if isinstance(value, tuple):
        return [strip_host_paths_recursive(v, forbidden_keys=bad) for v in value]
    return value


_CONTROL_FIELDS = (
    "allowed", "reason", "reason_code", "resolved_object_id", "stop_decision", "advisory_only",
)
_HOST_PATH = re.compile(r"file://|(?<![\w/])/(?![/\s])|[A-Za-z]:[/\\]|\\\\[^\\\s]")


def default_after_tool_hook(
    max_payload_chars: int = 6000,
) -> Callable[[ToolCall, ToolResult], ToolResult]:
    """清理工具载荷；超长时保留可直接读取的标量控制字段与诊断预览。"""
    cap = max(512, int(max_payload_chars))

    def _hook(call: ToolCall, result: ToolResult) -> ToolResult:
        _ = call
        cleaned = strip_host_paths_recursive(result.payload)
        encoded = json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))
        if len(encoded) > cap:
            summary = {
                "truncated": True,
                "original_chars": len(encoded),
                "keys": list(cleaned)[:10] if isinstance(cleaned, dict) else [],
            }
            if isinstance(cleaned, dict):
                for key in _CONTROL_FIELDS:
                    if key not in cleaned:
                        continue
                    value = cleaned[key]
                    if isinstance(value, str) and (len(value) > 128 or _HOST_PATH.search(value)):
                        continue
                    if value is None or isinstance(value, (str, int, float, bool)):
                        summary[key] = value
                reminders = cleaned.get("reminders")
                if isinstance(reminders, list):
                    notes = [s for s in reminders[:3] if isinstance(s, str) and len(s) <= 160
                             and not _HOST_PATH.search(s)]
                    if notes:
                        summary["reminders"] = notes
            # 预览中的引号和反斜杠再次编码时会增长，按实际序列化长度截取。
            def size() -> int:
                return len(json.dumps(summary, ensure_ascii=False, separators=(",", ":")))

            summary["preview"] = ""
            if size() > cap:
                summary.pop("keys")
            if size() > cap:
                summary.pop("reminders", None)
            while size() > cap:
                del summary[next(key for key in reversed(summary) if key in _CONTROL_FIELDS)]
            lo, hi = 0, cap - size()
            while lo < hi:
                mid = (lo + hi + 1) // 2
                summary["preview"] = encoded[:mid]
                if size() <= cap:
                    lo = mid
                else:
                    hi = mid - 1
            summary["preview"] = encoded[:lo]
            cleaned = summary
        return ToolResult(
            call_id=result.call_id,
            name=result.name,
            payload=cleaned if isinstance(cleaned, dict) else {"value": cleaned},
            images=result.images,
            is_error=result.is_error,
        )

    return _hook
