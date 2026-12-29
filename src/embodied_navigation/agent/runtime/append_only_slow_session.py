"""S2 单条只追加（Append-Only）长程会话管理器。

绝不原地改写或滑动删除历史消息，确保服务端 KV-Cache 前缀字节级可复用；
仅在 `last_prompt_tokens >= compaction_threshold_tokens` 时执行一次显式检查点压缩。
同时维护可下发给 S1 的 `S1IntentContext` 意图偏置与供实验 Fork 的前缀快照导出。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import threading
from typing import Any

from embodied_navigation.agent.contracts.fast_harness import S1IntentContext


class AppendOnlySlowBrainSession:
    """严格只追加的 S2 长程多轮会话，支持前缀 Fork 快照与 S1 意图下发。"""

    def __init__(
        self,
        system_prompt: str = "",
        *,
        compaction_threshold_tokens: int = 96_000,
        initial_intent: S1IntentContext | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.system_prompt = str(system_prompt or "")
        self.compaction_threshold_tokens = max(1024, int(compaction_threshold_tokens))
        self._messages: list[dict[str, Any]] = []
        if self.system_prompt:
            self._messages.append({"role": "system", "content": self.system_prompt})
        self.last_prompt_tokens: int = 0
        self.last_cache_hit_tokens: int = 0
        self.total_prompt_tokens: int = 0
        self.total_cache_hit_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.usage_samples: int = 0
        self.turn_count: int = 0
        self.compaction_count: int = 0
        self._intent_context: S1IntentContext = (
            initial_intent if initial_intent is not None else S1IntentContext()
        )

    def ensure_system_prompt(self, system_prompt: str) -> None:
        """若会话尚未写入系统提示词，则补齐首条不可变 `system` 消息。"""
        clean_sys = str(system_prompt or "")
        if not clean_sys:
            return
        with self._lock:
            if not self.system_prompt and not self._messages:
                self.system_prompt = clean_sys
                self._messages.append({"role": "system", "content": clean_sys})

    @property
    def messages(self) -> list[dict[str, Any]]:
        """返回已提交消息历史的只读深拷贝快照，防止外部就地篡改破坏 KV-Cache 前缀。"""
        with self._lock:
            return copy.deepcopy(self._messages)

    def append_user_turn(
        self,
        text: str,
        image_parts: Sequence[dict[str, Any]] = (),
    ) -> dict[str, Any]:
        """追加一轮用户/传感器观测消息，绝不修改既有历史条目。"""
        clean_text = str(text or "")
        parts = [copy.deepcopy(dict(p)) for p in image_parts if isinstance(p, Mapping)]
        if parts:
            content: Any = [{"type": "text", "text": clean_text}, *parts]
        else:
            content = clean_text
        msg: dict[str, Any] = {"role": "user", "content": content}
        with self._lock:
            self._messages.append(msg)
            self.turn_count += 1
            return copy.deepcopy(msg)

    def append_assistant_and_tool_results(
        self,
        assistant_msg: Mapping[str, Any],
        tool_results: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        """按 OpenAI Function-Calling 顺序追加 assistant 与 tool 回执消息。"""
        with self._lock:
            self._messages.append(copy.deepcopy(dict(assistant_msg)))
            for tr in tool_results:
                self._messages.append(copy.deepcopy(dict(tr)))

    def record_usage(
        self,
        *,
        prompt_tokens: int | None = None,
        cache_hit_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> None:
        """记录最近一次与累计 LLM 上下文长度、输出与缓存命中 token 数。"""
        with self._lock:
            saw_prompt = False
            if prompt_tokens is not None and int(prompt_tokens) >= 0:
                p_tok = int(prompt_tokens)
                self.last_prompt_tokens = p_tok
                self.total_prompt_tokens += p_tok
                saw_prompt = True
            if cache_hit_tokens is not None and int(cache_hit_tokens) >= 0:
                c_tok = int(cache_hit_tokens)
                self.last_cache_hit_tokens = c_tok
                self.total_cache_hit_tokens += c_tok
            if completion_tokens is not None and int(completion_tokens) >= 0:
                self.total_completion_tokens += int(completion_tokens)
            if saw_prompt:
                self.usage_samples += 1

    def maybe_compact(self, summary_text: str) -> bool:
        """仅当超过阈值时执行一次性检查点压缩，返回是否实际触发压缩。"""
        with self._lock:
            if self.last_prompt_tokens < self.compaction_threshold_tokens:
                return False
            summary = str(summary_text or "").strip()
            if not summary:
                return False
            rebuilt: list[dict[str, Any]] = []
            if self.system_prompt:
                rebuilt.append({"role": "system", "content": self.system_prompt})
            rebuilt.append(
                {
                    "role": "user",
                    "content": f"[COMPACTION_CHECKPOINT #{self.compaction_count + 1}]\n{summary}",
                }
            )
            rebuilt.append(
                {
                    "role": "assistant",
                    "content": '{"ack":"checkpoint_loaded"}',
                }
            )
            self._messages = rebuilt
            self.compaction_count += 1
            self.last_prompt_tokens = 0
            self.last_cache_hit_tokens = 0
            return True

    def export_forkable_prefix_messages(self) -> list[dict[str, Any]]:
        """导出当前已提交前缀的深拷贝快照列表，供 S1 对冲请求只读 Fork。"""
        with self._lock:
            return copy.deepcopy(self._messages)

    def update_intent_context(
        self,
        *,
        mission_mode: str | None = None,
        intent_brief: str | None = None,
        goal_rel_m: Sequence[float] | None = None,
        clear_goal: bool = False,
        follow_track_id: str | None = None,
        watch_rules: Sequence[str] | None = None,
        target_hint: str | None = None,
        stop_dist_m: float | None = None,
        clear_stop_dist: bool = False,
        ignore_checked: Sequence[str] | None = None,
        append_ignore_checked: str | None = None,
    ) -> S1IntentContext:
        """更新 S2 下发给 S1 的低频意图偏置（不改动历史消息列表）。"""
        with self._lock:
            cur = self._intent_context
            if clear_goal:
                next_goal_rel_m = None
            elif goal_rel_m is not None:
                next_goal_rel_m = tuple(float(v) for v in goal_rel_m[:3])
            else:
                next_goal_rel_m = cur.goal_rel_m

            if clear_stop_dist:
                next_stop_dist_m = None
            elif stop_dist_m is not None:
                next_stop_dist_m = float(stop_dist_m)
            else:
                next_stop_dist_m = getattr(cur, "stop_dist_m", None)

            cur_ignore = tuple(getattr(cur, "ignore_checked", ()) or ())
            if ignore_checked is not None:
                base_ignore = tuple(str(item).strip() for item in ignore_checked if str(item).strip())
            else:
                base_ignore = cur_ignore
            if append_ignore_checked is not None:
                item_to_add = str(append_ignore_checked).strip()
                if item_to_add and item_to_add not in base_ignore:
                    next_ignore_checked = (*base_ignore, item_to_add)
                else:
                    next_ignore_checked = base_ignore
            else:
                next_ignore_checked = base_ignore

            ctx_kwargs: dict[str, Any] = {
                "mission_mode": cur.mission_mode if mission_mode is None else mission_mode,
                "intent_brief": cur.intent_brief if intent_brief is None else intent_brief,
                "goal_rel_m": next_goal_rel_m,
                "follow_track_id": cur.follow_track_id if follow_track_id is None else follow_track_id,
                "watch_rules": cur.watch_rules if watch_rules is None else tuple(watch_rules),
            }
            # 兼容并行演进中的 S1IntentContext 可选扩展字段
            supported_fields = getattr(S1IntentContext, "__dataclass_fields__", {})
            if "target_hint" in supported_fields:
                ctx_kwargs["target_hint"] = (
                    getattr(cur, "target_hint", None) if target_hint is None else target_hint
                )
            if "stop_dist_m" in supported_fields:
                ctx_kwargs["stop_dist_m"] = next_stop_dist_m
            if "ignore_checked" in supported_fields:
                ctx_kwargs["ignore_checked"] = next_ignore_checked

            updated = S1IntentContext(**ctx_kwargs)
            self._intent_context = updated
            return updated

    def export_intent_context(self) -> S1IntentContext:
        """获取当前冻结的 `S1IntentContext` 快照。"""
        with self._lock:
            return self._intent_context

    def stats(self) -> dict[str, Any]:
        """返回会话长度、累计/平均 token、缓存命中、意图摘要与压缩次数统计。"""
        with self._lock:
            hit_rate = (
                round(100.0 * self.last_cache_hit_tokens / self.last_prompt_tokens, 2)
                if self.last_prompt_tokens > 0
                else 0.0
            )
            avg_prompt = (
                round(self.total_prompt_tokens / self.usage_samples, 1)
                if self.usage_samples > 0
                else 0.0
            )
            overall_hit_rate = (
                round(100.0 * self.total_cache_hit_tokens / self.total_prompt_tokens, 2)
                if self.total_prompt_tokens > 0
                else 0.0
            )
            return {
                "message_count": len(self._messages),
                "turn_count": self.turn_count,
                "compaction_count": self.compaction_count,
                "last_prompt_tokens": self.last_prompt_tokens,
                "last_cache_hit_tokens": self.last_cache_hit_tokens,
                "cache_hit_rate_pct": hit_rate,
                "avg_prompt_tokens": avg_prompt,
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_cache_hit_tokens": self.total_cache_hit_tokens,
                "total_completion_tokens": self.total_completion_tokens,
                "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
                "overall_cache_hit_rate_pct": overall_hit_rate,
                "usage_samples": self.usage_samples,
                "mission_mode": self._intent_context.mission_mode,
                "target_hint": getattr(self._intent_context, "target_hint", None),
                "intent_brief_len": len(self._intent_context.intent_brief),
            }


__all__ = ["AppendOnlySlowBrainSession"]
