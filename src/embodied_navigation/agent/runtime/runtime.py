"""任务无关的多轮 ReAct / 工具调用 EmbodiedAgentRuntime。"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

from embodied_navigation.agent.contracts.tools import ToolPlugin, ToolRegistry
from embodied_navigation.agent.runtime.context import PrefixStableContextManager
from embodied_navigation.agent.runtime.hooks import (
    AfterToolHook,
    BeforeFinishHook,
    BeforeTurnHook,
    default_after_tool_hook,
)
from embodied_navigation.agent.runtime.llm_transport import (
    _extract_outer_http_status,
    _is_content_filter_error,
    _is_retryable_failover_error,
)
from embodied_navigation.agent.runtime.types import (
    AssistantTurn,
    FinishCheckResult,
    ImageAttachment,
    StrictIngestParityError,
    ToolCall,
    ToolResult,
    ToolSpec,
)

ToolHandler = Callable[[ToolCall], ToolResult]


@dataclass
class AgentRunResult:
    """单次任务的执行结果、工具调用历史以及完整的思维链/token 遥测信息。"""

    completed: bool
    termination_reason: str
    finish_metadata: dict[str, Any] = field(default_factory=dict)
    turns_used: int = 0
    tool_calls_count: int = 0
    traces: list[dict[str, Any]] = field(default_factory=list)
    context_metrics: dict[str, Any] = field(default_factory=dict)
    runtime_metrics: dict[str, Any] = field(default_factory=dict)


class EmbodiedAgentRuntime:
    """与具体任务解耦的通用多轮工具调用 Agent 运行时。"""

    def __init__(
        self,
        *,
        chat_client: Any,
        context: PrefixStableContextManager,
        before_turn_hook: BeforeTurnHook | None = None,
        after_tool_hook: AfterToolHook | None = None,
        before_finish_hook: BeforeFinishHook | None = None,
        world_milestone_fn: Callable[[str], str] | None = None,
        budget_exhausted_fn: Callable[[], bool] | None = None,
        motion_progress_fn: Callable[[], int] | None = None,
        max_consecutive_zero_motion_turns: int = 12,
        max_consecutive_transport_errors: int = 3,
        max_total_empty_fallbacks: int | None = None,
        transport_retry_backoff_base_s: float = 0.5,
        sleep_fn: Callable[[float], None] | None = None,
        before_tool_batch_hook: Callable[[], None] | None = None,
        after_tool_batch_hook: Callable[..., None] | None = None,
        abort_tool_batch_hook: Callable[[], None] | None = None,
        finish_tool_name: str = "finish_task",
    ) -> None:
        self.chat_client = chat_client
        self.context = context
        self.before_turn_hook = before_turn_hook
        self.after_tool_hook = after_tool_hook or default_after_tool_hook()
        self.before_finish_hook = before_finish_hook
        self.world_milestone_fn = world_milestone_fn
        self.budget_exhausted_fn = budget_exhausted_fn
        self.motion_progress_fn = motion_progress_fn
        self.max_consecutive_zero_motion_turns = max(3, int(max_consecutive_zero_motion_turns))
        self.max_consecutive_transport_errors = max(1, int(max_consecutive_transport_errors))
        # 两个上限独立执行：显式传入的总空轮上限绝不被连续失败上限抬高
        self.max_total_empty_fallbacks = (
            max(1, int(max_total_empty_fallbacks))
            if max_total_empty_fallbacks is not None
            else max(24, self.max_consecutive_transport_errors * 8)
        )
        self.transport_retry_backoff_base_s = max(0.0, float(transport_retry_backoff_base_s))
        self._sleep_fn: Callable[[float], None] = sleep_fn if sleep_fn is not None else time.sleep
        self.before_tool_batch_hook = before_tool_batch_hook
        self.after_tool_batch_hook = after_tool_batch_hook
        self.abort_tool_batch_hook = abort_tool_batch_hook
        self.finish_tool_name = str(finish_tool_name)
        self.tools = ToolRegistry()

    def register_tool(self, spec: ToolSpec, handler: ToolHandler) -> None:
        """注册一个可供 Agent 调用的工具及其 JSON schema 与处理函数。"""
        self.tools.register_pair(spec, handler)

    def register_plugin(self, plugin: ToolPlugin) -> None:
        self.tools.register(plugin)

    def _is_finish_call(self, call: ToolCall) -> bool:
        if call.name == self.finish_tool_name:
            return True
        plugin = self.tools.get(call.name)
        return self.finish_tool_name == "finish_task" and plugin is not None and "finish" in plugin.capabilities

    def _tool_specs_list(self) -> list[ToolSpec]:
        return [plugin.spec for plugin in self.tools]

    def _discover_daemon_batch_hooks(
        self,
        *,
        extra_owners: Sequence[Any] = (),
    ) -> tuple[
        Callable[[], None] | None,
        Callable[..., None] | None,
        Callable[[], None] | None,
    ]:
        """严格按“注册工具完整钩子 > 注册工具部分钩子 > 世界回调完整钩子 > 世界回调部分钩子 > 显式钩子绑定对象”定位真实 daemon。"""
        tool_owners: list[Any] = [
            getattr(handler, "_rank_snapshot_daemon", None)
            for _, handler in self.tools.pairs()
        ]
        world_owners: list[Any] = [
            getattr(self.world_milestone_fn, "__self__", None),
            getattr(self.before_finish_hook, "daemon", None),
        ]
        explicit_owners: list[Any] = list(extra_owners)

        def _extract_hooks(
            owner: Any,
        ) -> tuple[
            Callable[[], None] | None,
            Callable[..., None] | None,
            Callable[[], None] | None,
        ] | None:
            if owner is None:
                return None
            cls = type(owner)
            has_freeze = callable(getattr(cls, "freeze_candidate_rank_snapshot", None))
            has_commit = callable(getattr(cls, "commit_candidate_rank_snapshot", None))
            has_abort = callable(getattr(cls, "abort_candidate_rank_snapshot", None))
            if not (has_freeze or has_commit or has_abort):
                return None
            return (
                getattr(owner, "freeze_candidate_rank_snapshot") if has_freeze else None,
                getattr(owner, "commit_candidate_rank_snapshot") if has_commit else None,
                getattr(owner, "abort_candidate_rank_snapshot") if has_abort else None,
            )

        for owner_group in (tool_owners, world_owners, explicit_owners):
            # 组内优先具备完整冻结+提交能力的真实 daemon
            for owner in owner_group:
                hooks = _extract_hooks(owner)
                if hooks is not None and hooks[0] is not None and hooks[1] is not None:
                    return hooks
            # 组内次选具备任一冻结或提交能力的对象
            for owner in owner_group:
                hooks = _extract_hooks(owner)
                if hooks is not None and (hooks[0] is not None or hooks[1] is not None):
                    return hooks
        # 最后兜底仅实现回滚方法的对象
        for owner in (*tool_owners, *world_owners, *explicit_owners):
            hooks = _extract_hooks(owner)
            if hooks is not None:
                return hooks
        return None, None, None

    def _resolve_tool_batch_hooks(
        self,
    ) -> tuple[
        Callable[[], None] | None,
        Callable[..., None] | None,
        Callable[[], None] | None,
    ]:
        """先自动探测同一绑定 daemon 的冻结/提交/回滚三钩子，再按位应用显式传入的非 None 覆盖。"""
        auto_before, auto_after, auto_abort = self._discover_daemon_batch_hooks(
            extra_owners=(
                getattr(self.before_tool_batch_hook, "__self__", None),
                getattr(self.after_tool_batch_hook, "__self__", None),
                getattr(self.abort_tool_batch_hook, "__self__", None),
            )
        )
        before = (
            self.before_tool_batch_hook
            if self.before_tool_batch_hook is not None
            else auto_before
        )
        after = (
            self.after_tool_batch_hook
            if self.after_tool_batch_hook is not None
            else auto_after
        )
        abort = (
            self.abort_tool_batch_hook
            if self.abort_tool_batch_hook is not None
            else auto_abort
        )
        return before, after, abort

    @staticmethod
    def _invoke_after_batch_commit(
        after_batch: Callable[..., None], delivered_results: Sequence[ToolResult]
    ) -> None:
        """在写入模型上下文后提交批级可见绑定，兼容带 ``delivered_results`` 参数与无参两种签名。"""
        try:
            sig = inspect.signature(after_batch)
        except (TypeError, ValueError):
            after_batch()
            return
        params = sig.parameters
        if "delivered_results" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            after_batch(delivered_results=delivered_results)
            return
        positional = [
            p
            for p in params.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if positional or any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values()):
            after_batch(delivered_results)
            return
        after_batch()

    def _bind_after_hook(self, call: ToolCall, res: ToolResult) -> ToolResult:
        post = self.after_tool_hook(call, res)
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload=post.payload,
            images=post.images,
            is_error=post.is_error,
        )

    def _finish_observation_images(self, metadata: Mapping[str, Any]) -> tuple[ImageAttachment, ...]:
        """将完成拒绝凭据中的观测图转换为允许根内的本地附件。"""
        bundle = metadata.get("observation_bundle")
        if not isinstance(bundle, Mapping):
            return ()
        visual_evidence = bundle.get("visual_evidence")
        evidence = visual_evidence if isinstance(visual_evidence, Mapping) else bundle
        roots = getattr(self.context, "allowed_image_roots", None)
        if roots is None:
            return ()
        try:
            allowed_roots = tuple(Path(root).resolve() for root in roots)
        except (OSError, TypeError, ValueError):
            return ()
        labels = (
            ("front_rgb_path", "当前正面 RGB（完成确认）"),
            ("target_crop_path", "目标局部高清裁切（完成确认）"),
            ("reference_image_path", "目标参考图（完成确认）"),
        )
        images: list[ImageAttachment] = []
        seen_paths: set[Path] = set()
        for key, label in labels:
            raw_path = evidence.get(key)
            if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
                continue
            try:
                resolved = Path(raw_path).resolve()
                if not resolved.is_file() or resolved in seen_paths:
                    continue
                if not any(resolved.is_relative_to(root) for root in allowed_roots):
                    continue
            except (OSError, TypeError, ValueError):
                continue
            seen_paths.add(resolved)
            images.append(ImageAttachment(resolved, label))
        return tuple(images)

    def _run_tool(self, call: ToolCall) -> tuple[ToolResult, FinishCheckResult | None]:
        if call.arguments.get("_parse_error"):
            res = ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={
                    "error": "invalid_json_arguments",
                    "raw_preview": str(call.arguments.get("_raw", ""))[:180],
                    "hint": "Call the tool again with valid JSON arguments.",
                },
                is_error=True,
            )
            return self._bind_after_hook(call, res), None

        if self._is_finish_call(call) and self.before_finish_hook is not None:
            ver = self.before_finish_hook(call)
            if not ver.allowed:
                rej_payload = {"allowed": False, "reason": ver.reason, **ver.metadata}
                observation_images = self._finish_observation_images(ver.metadata)
                res = ToolResult(
                    call_id=call.call_id,
                    name=call.name,
                    payload=rej_payload,
                    images=observation_images,
                    is_error=False,
                )
                return self._bind_after_hook(call, res), ver
            ok_payload = {"allowed": True, "reason": ver.reason, **ver.metadata}
            res = ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload=ok_payload,
                is_error=False,
            )
            return self._bind_after_hook(call, res), ver

        handler = self.tools.get(call.name)
        if handler is None:
            res = ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={
                    "error": "unknown_tool",
                    "tool": call.name,
                    "available_tools": list(self.tools.names()),
                },
                is_error=True,
            )
            return self._bind_after_hook(call, res), None

        try:
            raw_res = handler(call)
        except StrictIngestParityError:
            raise
        except Exception as exc:
            raw_res = ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={"error": f"tool_execution_error:{type(exc).__name__}"},
                is_error=True,
            )
        return self._bind_after_hook(call, raw_res), None

    def run_task(
        self,
        *,
        task_label: str = "",
        initial_observation_text: str = "",
        initial_images: Sequence[ImageAttachment] = (),
        max_turns: int | None = None,
        append_transition: bool = False,
        transition_prompt: str = "",
    ) -> AgentRunResult:
        """运行多轮 Agent 循环，直至任务完成、原子预算耗尽或达到可选轮次上限。"""
        if append_transition:
            self.context.append_subtask_transition(
                transition_prompt,
                initial_images=initial_images,
                state_text=initial_observation_text,
            )
        elif initial_observation_text.strip() or initial_images:
            self.context.append_observation_turn(
                initial_observation_text.strip(), images=initial_images
            )

        traces: list[dict[str, Any]] = []
        tool_calls_count = 0
        consecutive_non_tool = 0
        consecutive_transport_errors = 0
        consecutive_zero_motion = 0
        last_motion_count = (
            int(self.motion_progress_fn()) if self.motion_progress_fn is not None else 0
        )
        completed = False
        turn_cap = int(max_turns) if (max_turns is not None and int(max_turns) > 0) else None
        termination_reason = "max_turns_reached" if turn_cap is not None else "environment_budget_exhausted"
        finish_meta: dict[str, Any] = {}

        def _client_int_counter(attr_name: str) -> int:
            raw = getattr(self.chat_client, attr_name, 0)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                return 0
            return int(raw)

        def _client_float_counter(attr_name: str) -> float:
            raw = getattr(self.chat_client, attr_name, 0.0)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                return 0.0
            return float(raw)

        def _client_failure_map() -> dict[str, int]:
            raw = getattr(self.chat_client, "attempt_failures_by_error", None)
            if not isinstance(raw, Mapping):
                return {}
            out: dict[str, int] = {}
            for k, v in raw.items():
                if not isinstance(v, bool) and isinstance(v, (int, float)):
                    out[str(k)] = int(v)
            return out

        # 记录本次任务期间的网关路由、空响应轮、传输重试与 LLM/工具耗时拆解
        client_retries_start = _client_int_counter("same_route_retries")
        client_fb_switches_start = _client_int_counter("fallback_switches")
        client_fb_served_start = _client_int_counter("fallback_served_turns")
        client_phys_start = _client_int_counter("physical_requests")
        client_backoff_ms_start = _client_float_counter("retry_backoff_ms_total")
        client_failures_start = _client_failure_map()
        client_cfg = getattr(self.chat_client, "config", None)
        requested_model = str(
            getattr(client_cfg, "model", "")
            or getattr(self.chat_client, "expected_model", "")
            or getattr(self.chat_client, "model", "")
            or ""
        ).strip()
        provider_counts: dict[str, int] = {}
        model_counts: dict[str, int] = {}
        served_model_missing_turns = 0
        failed_attempt_counts: dict[str, int] = {}
        fallback_empty_turns = 0
        runtime_transport_retries = 0
        pending_runtime_retry = False
        runtime_backoff_ms_total = 0.0
        llm_latency_ms_total = 0.0
        tool_latency_ms_total = 0.0
        # 独立分离连续失败上限与全任务总空轮上限
        max_total_empty_fallbacks = self.max_total_empty_fallbacks

        effective_turns = 0
        total_attempts = 0
        while turn_cap is None or effective_turns < turn_cap:
            if self.budget_exhausted_fn is not None and self.budget_exhausted_fn():
                termination_reason = "environment_budget_exhausted"
                break
            total_attempts += 1
            # 仅当通过轮次与预算检查、真正发起下一次 complete_turn 时才计入运行时重试次数
            if pending_runtime_retry:
                runtime_transport_retries += 1
                pending_runtime_retry = False

            compaction_receipt: dict[str, Any] | None = None
            image_offload_receipt: dict[str, Any] | None = None
            if self.context.needs_token_compaction():
                ms_text = (
                    self.world_milestone_fn(task_label)
                    if self.world_milestone_fn is not None
                    else f"Active task: {task_label or 'unspecified'}."
                )
                compaction_receipt = self.context.compact(ms_text)
            elif self.context.needs_image_offload():
                image_offload_receipt = self.context.offload_oldest_images()
                if self.context._exceeds_image_or_payload_limits() and len(self.context._turn_groups) > 1:
                    ms_text = (
                        self.world_milestone_fn(task_label)
                        if self.world_milestone_fn is not None
                        else f"Active task: {task_label or 'unspecified'}."
                    )
                    compaction_receipt = self.context.compact(ms_text)

            messages = self.context.build_messages()
            t_llm0 = time.perf_counter()
            turn: AssistantTurn = self.chat_client.complete_turn(
                messages, self._tool_specs_list()
            )
            measured_llm_ms = (time.perf_counter() - t_llm0) * 1000.0
            # 取实测总耗时与响应上报耗时的较大值，避免重试成功时漏计前序失败与退避时长
            turn_llm_ms = max(measured_llm_ms, float(turn.usage.latency_ms or 0.0))
            llm_latency_ms_total += max(0.0, turn_llm_ms)

            route_key = (
                f"{turn.provider_used}:{turn.model_used}"
                if (turn.provider_used or turn.model_used)
                else ""
            )
            self.context.record_usage(turn.usage, route_key=route_key)

            # 判定是否属于无内容、无工具调用、零推理 token 的纯传输失败空回执
            is_empty_fallback = bool(
                turn.fallback
                and not turn.tool_calls
                and not str(turn.content or "").strip()
                and int(turn.usage.reasoning_tokens or 0) == 0
            )
            if not is_empty_fallback:
                effective_turns += 1

            trace_row: dict[str, Any] = {
                "turn": effective_turns if not is_empty_fallback else (effective_turns + 1),
                "attempt": total_attempts,
                "reasoning_content": turn.reasoning_content,
                "content": turn.content,
                "tool_calls": [
                    {"id": tc.call_id, "name": tc.name, "arguments": tc.arguments}
                    for tc in turn.tool_calls
                ],
                "prompt_tokens": turn.usage.prompt_tokens,
                "cached_tokens": turn.usage.cached_tokens,
                "completion_tokens": turn.usage.completion_tokens,
                "reasoning_tokens": turn.usage.reasoning_tokens,
                "latency_ms": round(turn_llm_ms, 1),
                "fallback": turn.fallback,
            }
            if is_empty_fallback:
                trace_row["is_empty_fallback"] = True
            if turn.provider_used:
                trace_row["provider_used"] = turn.provider_used
            if turn.model_used:
                trace_row["model_used"] = turn.model_used
            elif not turn.fallback:
                trace_row["served_model_missing"] = True
            if turn.fallback_switched_from:
                trace_row["fallback_switched_from"] = turn.fallback_switched_from
            if turn.error_reason:
                trace_row["error_reason"] = turn.error_reason
            if compaction_receipt is not None:
                trace_row["compaction"] = compaction_receipt
            if image_offload_receipt is not None:
                trace_row["image_offload"] = image_offload_receipt

            if turn.fallback:
                consecutive_transport_errors += 1
                if is_empty_fallback:
                    fallback_empty_turns += 1
                err_key = str(turn.error_reason or "unknown_fallback_error").strip()
                failed_attempt_counts[err_key] = int(failed_attempt_counts.get(err_key, 0)) + 1
                traces.append(trace_row)
                if _is_content_filter_error(turn.error_reason):
                    termination_reason = turn.error_reason
                    break
                did_compact = False
                outer_http = _extract_outer_http_status(turn.error_reason)
                if (
                    (outer_http is None or outer_http in (400, 413))
                    and any(
                        tok in turn.error_reason
                        for tok in (
                            "context_length",
                            "http_413",
                            "http_400:invalid_request:payload_or_images",
                        )
                    )
                    and (
                        len(self.context._turn_groups) > 1 or self.context.active_image_count() > 0
                    )
                ):
                    ms_text = (
                        self.world_milestone_fn(task_label)
                        if self.world_milestone_fn is not None
                        else f"Active task: {task_label or 'unspecified'}."
                    )
                    comp_rec = self.context.compact(ms_text, force_shrink=True)

                    def _strict_reduced(rec: Mapping[str, Any], bk: str, ak: str) -> bool:
                        bv = rec.get(bk)
                        av = rec.get(ak)
                        return (
                            not isinstance(bv, bool)
                            and not isinstance(av, bool)
                            and isinstance(bv, (int, float))
                            and isinstance(av, (int, float))
                            and float(av) < float(bv)
                        )

                    # 仅在压缩收据同时给出合法 before/after 且确实缩减了负载、图像或消息组时才允许重试
                    did_compact = bool(
                        isinstance(comp_rec, Mapping)
                        and (
                            int(comp_rec.get("dropped_groups", 0) or 0) > 0
                            or int(comp_rec.get("downgraded_images", 0) or 0) > 0
                            or _strict_reduced(comp_rec, "before_images", "after_images")
                            or _strict_reduced(comp_rec, "before_payload_bytes", "after_payload_bytes")
                            or _strict_reduced(comp_rec, "before_tokens", "after_est_tokens")
                        )
                    )
                # 确定性不可重试错误（如证书校验失败、401/403、未实际缩减请求的 400/413）必须立即 fail-fast
                if not did_compact and not _is_retryable_failover_error(turn.error_reason):
                    termination_reason = turn.error_reason or "non_retryable_llm_error"
                    break
                if consecutive_transport_errors >= self.max_consecutive_transport_errors:
                    termination_reason = turn.error_reason or "repeated_transport_errors"
                    break
                if fallback_empty_turns >= max_total_empty_fallbacks:
                    termination_reason = "total_transport_error_budget_exhausted"
                    break
                # 标记待重发，实际计数推迟到下一轮通过轮次与预算门后即将调用 complete_turn 时
                pending_runtime_retry = True
                # 仅对可恢复的网络/网关瞬态错误执行有界短退避，避免毫秒级连撞与无谓等待
                if not did_compact and self.transport_retry_backoff_base_s > 0.0:
                    backoff_s = min(
                        4.0,
                        self.transport_retry_backoff_base_s
                        * (2 ** max(0, consecutive_transport_errors - 1)),
                    )
                    self._sleep_fn(backoff_s)
                    runtime_backoff_ms_total += backoff_s * 1000.0
                continue
            consecutive_transport_errors = 0
            if turn.provider_used:
                provider_counts[turn.provider_used] = int(provider_counts.get(turn.provider_used, 0)) + 1
            if turn.model_used:
                model_counts[turn.model_used] = int(model_counts.get(turn.model_used, 0)) + 1
            else:
                served_model_missing_turns += 1
            self.context.acknowledge_frame_delivery(messages, omitted=turn.attachments_omitted)

            if not turn.tool_calls:
                consecutive_non_tool += 1
                traces.append(trace_row)
                if consecutive_non_tool >= 3:
                    termination_reason = "no_tool_calls_after_nudges"
                    break
                self.context.append_nudge(
                    turn,
                    "Please act by calling one of the registered tools "
                    f"({', '.join(self.tools.names())}). Do not output plain prose without a tool call.",
                )
                continue
            consecutive_non_tool = 0

            results: list[ToolResult] = []
            finish_verdict: FinishCheckResult | None = None
            stop_batch_reason: str | None = None
            before_batch, after_batch, abort_batch = self._resolve_tool_batch_hooks()
            batch_committed = False
            if before_batch is not None:
                before_batch()
            try:
                for tc in turn.tool_calls:
                    if stop_batch_reason is not None:
                        results.append(
                            ToolResult(
                                call_id=tc.call_id,
                                name=tc.name,
                                payload={"skipped": True, "reason": stop_batch_reason},
                                is_error=False,
                            )
                        )
                        continue
                    tool_calls_count += 1
                    t_tool0 = time.perf_counter()
                    tr, fchk = self._run_tool(tc)
                    tool_latency_ms_total += max(0.0, (time.perf_counter() - t_tool0) * 1000.0)
                    results.append(tr)
                    if fchk is not None:
                        finish_verdict = fchk
                        if fchk.allowed:
                            stop_batch_reason = "task_finished"
                            continue
                    if self.budget_exhausted_fn is not None and self.budget_exhausted_fn():
                        stop_batch_reason = "environment_budget_exhausted"

                trace_row["tool_results"] = [
                    {"name": r.name, "is_error": r.is_error, "payload": r.payload}
                    for r in results
                ]
                traces.append(trace_row)

                tail_delta = (
                    self.before_turn_hook(effective_turns)
                    if self.before_turn_hook is not None
                    else ""
                )
                self.context.append_tool_exchange(
                    turn, results, followup_text=tail_delta
                )
                # 仅在整批裁剪后回执成功写入模型上下文后，才按最终可见结果提交下一轮绑定
                if after_batch is not None:
                    self._invoke_after_batch_commit(after_batch, results)
                batch_committed = True
            finally:
                if not batch_committed and abort_batch is not None:
                    # 上下文追加失败或工具抛错时严禁调用提交钩子，只要存在回滚钩子即执行独立回滚
                    abort_batch()

            if finish_verdict is not None and finish_verdict.allowed:
                completed = True
                termination_reason = finish_verdict.reason or "task_finished"
                finish_meta = dict(finish_verdict.metadata)
                break
            if self.budget_exhausted_fn is not None and self.budget_exhausted_fn():
                termination_reason = "environment_budget_exhausted"
                break
            if self.motion_progress_fn is not None:
                cur_motion = int(self.motion_progress_fn())
                if cur_motion > last_motion_count:
                    last_motion_count = cur_motion
                    consecutive_zero_motion = 0
                else:
                    consecutive_zero_motion += 1
                    if consecutive_zero_motion >= self.max_consecutive_zero_motion_turns:
                        termination_reason = "zero_motion_deadlock"
                        break

        client_same_route_retries = max(
            0, _client_int_counter("same_route_retries") - client_retries_start
        )
        client_fb_switches = max(
            0, _client_int_counter("fallback_switches") - client_fb_switches_start
        )
        client_fb_served = max(
            0, _client_int_counter("fallback_served_turns") - client_fb_served_start
        )
        client_physical_requests = max(
            0, _client_int_counter("physical_requests") - client_phys_start
        )
        client_retry_backoff_ms = max(
            0.0, _client_float_counter("retry_backoff_ms_total") - client_backoff_ms_start
        )
        client_failures_end = _client_failure_map()
        transport_attempt_failures: dict[str, int] = {}
        for err_k, cnt_end in client_failures_end.items():
            delta_cnt = cnt_end - int(client_failures_start.get(err_k, 0))
            if delta_cnt > 0:
                transport_attempt_failures[err_k] = delta_cnt
        # 若传输层记录了逐物理尝试失败分类（含单路由 503->200），以传输层细粒度计数为准；
        # 对未实现该计数器的轻量客户端回退到 runtime 侧观察到的失败分类。
        eff_failed_counts = (
            dict(transport_attempt_failures)
            if transport_attempt_failures
            else dict(failed_attempt_counts)
        )
        runtime_metrics = {
            "requested_model": requested_model,
            "provider_counts": dict(provider_counts),
            "model_counts": dict(model_counts),
            "served_model_missing_turns": int(served_model_missing_turns),
            "failed_attempt_counts": eff_failed_counts,
            "transport_attempt_failures": dict(transport_attempt_failures),
            "fallback_empty_turns": int(fallback_empty_turns),
            "transport_retry_count": int(client_same_route_retries + runtime_transport_retries),
            "client_same_route_retries": int(client_same_route_retries),
            "runtime_transport_retries": int(runtime_transport_retries),
            "client_physical_requests": int(client_physical_requests),
            "retry_backoff_ms_total": round(float(client_retry_backoff_ms + runtime_backoff_ms_total), 1),
            "llm_latency_ms_total": round(float(llm_latency_ms_total), 1),
            "tool_latency_ms_total": round(float(tool_latency_ms_total), 1),
            "effective_turns": int(effective_turns),
            "total_attempts": int(total_attempts),
            "provider_fallback_switches": int(client_fb_switches),
            "provider_fallback_served_turns": int(client_fb_served),
        }
        ctx_metrics = self.context.metrics_dict()
        ctx_metrics.update(runtime_metrics)
        return AgentRunResult(
            completed=completed,
            termination_reason=termination_reason,
            finish_metadata=finish_meta,
            turns_used=effective_turns,
            tool_calls_count=tool_calls_count,
            traces=traces,
            context_metrics=ctx_metrics,
            runtime_metrics=runtime_metrics,
        )
