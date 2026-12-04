"""独立的第 7 层 EmbodiedAgentRuntime 包（支持多轮对话、KV-cache 友好且任务无关）。"""

from embodied_navigation.agent.runtime.context import (
    PrefixStableContextManager,
    deepseek_image_tokens,
)
from embodied_navigation.agent.runtime.hooks import (
    AfterToolHook,
    BeforeFinishHook,
    BeforeTurnHook,
    default_after_tool_hook,
    strip_host_paths_recursive,
)
from embodied_navigation.agent.runtime.llm_transport import (
    OpenCodeToolChatClient,
    build_default_deepseek_fallback,
    resolve_agent_thinking,
)
from embodied_navigation.agent.runtime.runtime import (
    AgentRunResult,
    EmbodiedAgentRuntime,
)
from embodied_navigation.agent.runtime.types import (
    AssistantTurn,
    FinishCheckResult,
    ImageAttachment,
    StrictIngestParityError,
    ToolCall,
    ToolResult,
    ToolSpec,
    TurnUsage,
)

__all__ = [
    "AfterToolHook",
    "AgentRunResult",
    "AssistantTurn",
    "BeforeFinishHook",
    "BeforeTurnHook",
    "EmbodiedAgentRuntime",
    "FinishCheckResult",
    "ImageAttachment",
    "OpenCodeToolChatClient",
    "PrefixStableContextManager",
    "StrictIngestParityError",
    "ToolCall",
    "ToolResult",
    "ToolSpec",
    "TurnUsage",
    "build_default_deepseek_fallback",
    "deepseek_image_tokens",
    "default_after_tool_hook",
    "resolve_agent_thinking",
    "strip_host_paths_recursive",
]
