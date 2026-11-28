"""Standalone Layer-7 EmbodiedAgentRuntime package (multi-turn, KV-cache friendly, task-agnostic)."""

from embodied_navigation.agent.runtime.arbiter import (
    ActiveTaskSegment,
    ArbiterDecision,
    DynamicOccupancy,
    EventDrivenTaskArbiter,
    LocalizationHealth,
    SceneDelta,
    TaskEvent,
)
from embodied_navigation.agent.runtime.context import PrefixStableContextManager
from embodied_navigation.agent.runtime.four_d_embodied_loop import (
    FourDEmbodiedLoop,
    FourDLoopStepInput,
    FourDLoopStepReport,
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
from embodied_navigation.agent.runtime.loop_clearance_gate import (
    LOOP_CLEARANCE_GATE_SCHEMA,
    FourDStopValidationResult,
    LoopClearanceDecision,
    LoopClearanceGate,
    pose_from_xyz_yaw,
    validate_stop_with_4d_memory,
)
from embodied_navigation.agent.runtime.runtime import (
    AgentRunResult,
    EmbodiedAgentRuntime,
)
from embodied_navigation.agent.runtime.types import (
    AssistantTurn,
    FinishCheckResult,
    ImageAttachment,
    ToolCall,
    ToolResult,
    ToolSpec,
    TurnUsage,
)

__all__ = [
    "ActiveTaskSegment",
    "AfterToolHook",
    "AgentRunResult",
    "ArbiterDecision",
    "AssistantTurn",
    "BeforeFinishHook",
    "BeforeTurnHook",
    "DynamicOccupancy",
    "EmbodiedAgentRuntime",
    "EventDrivenTaskArbiter",
    "FinishCheckResult",
    "FourDEmbodiedLoop",
    "FourDLoopStepInput",
    "FourDLoopStepReport",
    "FourDStopValidationResult",
    "ImageAttachment",
    "LOOP_CLEARANCE_GATE_SCHEMA",
    "LocalizationHealth",
    "LoopClearanceDecision",
    "LoopClearanceGate",
    "OpenCodeToolChatClient",
    "PrefixStableContextManager",
    "SceneDelta",
    "TaskEvent",
    "ToolCall",
    "ToolResult",
    "ToolSpec",
    "TurnUsage",
    "build_default_deepseek_fallback",
    "default_after_tool_hook",
    "pose_from_xyz_yaw",
    "resolve_agent_thinking",
    "strip_host_paths_recursive",
    "validate_stop_with_4d_memory",
]
