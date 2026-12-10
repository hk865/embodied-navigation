"""独立第 7 层 EmbodiedAgentRuntime 的核心值类型定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


class StrictIngestParityError(RuntimeError):
    """严格四向环视入库缺视角或缓冲异常时的致命运行时异常，必须立即终止当前回合而不得被吞为普通工具错。"""

    def __init__(
        self,
        message: str,
        *,
        missing_views: tuple[str, ...] = (),
        observed_views: tuple[str, ...] = (),
        incomplete_frames: int = 1,
    ) -> None:
        super().__init__(message)
        self.missing_views: tuple[str, ...] = tuple(str(v) for v in missing_views)
        self.observed_views: tuple[str, ...] = tuple(str(v) for v in observed_views)
        self.incomplete_frames: int = max(1, int(incomplete_frames))


@dataclass(frozen=True)
class ToolSpec:
    """单个可由 Agent 调用的工具的 JSON-schema 定义。"""

    name: str
    description: str
    parameters: dict[str, Any]
    capabilities: frozenset[str] | None = None

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class ToolCall:
    """由 LLM 规划器发出的归一化工具调用请求。"""

    call_id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""


@dataclass(frozen=True)
class ImageAttachment:
    """附带简短语义标签的已校验本地图像路径，用于多轮多模态输入。"""

    path: Path
    label: str = ""
    frame_id: str = ""
    on_encoded: Callable[[int, int], tuple[str, Callable[[], None]]] | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class ToolResult:
    """工具处理函数返回的结果（及可选的新图像观测）。"""

    call_id: str
    name: str
    payload: dict[str, Any]
    images: tuple[ImageAttachment, ...] = ()
    is_error: bool = False


@dataclass(frozen=True)
class TurnUsage:
    """模型网关针对单轮对话上报的 token 与延迟统计。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    latency_ms: float = 0.0


@dataclass(frozen=True)
class AssistantTurn:
    """解析后的多轮模型响应，包含可选推理内容、文本与工具调用。"""

    content: str = ""
    reasoning_content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: TurnUsage = field(default_factory=TurnUsage)
    fallback: bool = False
    error_reason: str = ""
    provider_used: str = ""
    model_used: str = ""
    fallback_switched_from: str = ""
    attachments_omitted: bool = False


@dataclass(frozen=True)
class FinishCheckResult:
    """可插拔任务完成校验钩子返回的判定结果。"""

    allowed: bool
    reason: str
    metadata: dict[str, Any] = field(default_factory=dict)
