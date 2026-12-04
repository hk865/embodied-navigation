"""顶层具身 Agent 层（第 7 层）。

负责编排多轮 LLM 推理、前缀稳定的上下文与惰性压缩、
通用具身工具/校验器以及可插拔环境适配器，
并严格自上而下单向依赖 perception、localization_mapping、planning、
control/navigation、robot 与 simulation 层。
"""

from embodied_navigation.agent.adapters import (
    HabitatAgentRunner,
    HabitatSessionProxy,
    HabitatWorldDaemon,
    MotionFrameIndex,
    OFFICIAL_BENCHMARKS,
    OfficialEpisodeSpec,
    OfficialGoalObject,
    OfficialSubtaskGoal,
    SharedHabitatSceneHost,
    export_episodes_manifest,
    load_official_episodes,
    run_concurrent_scene_sessions,
    run_official_benchmark,
    sample_stratified_episodes,
    select_episodes_from_manifest,
)
from embodied_navigation.agent.prompts import (
    AGENT_RUNTIME_SYSTEM_PROMPT,
    build_vlm_region_summarizer,
)
from embodied_navigation.agent.runtime import (
    AfterToolHook,
    AgentRunResult,
    AssistantTurn,
    BeforeFinishHook,
    BeforeTurnHook,
    EmbodiedAgentRuntime,
    FinishCheckResult,
    ImageAttachment,
    OpenCodeToolChatClient,
    PrefixStableContextManager,
    ToolCall,
    ToolResult,
    ToolSpec,
    TurnUsage,
    build_default_deepseek_fallback,
    deepseek_image_tokens,
    default_after_tool_hook,
    resolve_agent_thinking,
)
from embodied_navigation.agent.tools import (
    ObjectNavFinishVerifier,
    ReportFinishVerifier,
    build_agent_tools,
    format_agent_candidates,
)

__all__ = [
    "AGENT_RUNTIME_SYSTEM_PROMPT",
    "AfterToolHook",
    "AgentRunResult",
    "AssistantTurn",
    "BeforeFinishHook",
    "BeforeTurnHook",
    "EmbodiedAgentRuntime",
    "FinishCheckResult",
    "HabitatAgentRunner",
    "HabitatSessionProxy",
    "HabitatWorldDaemon",
    "ImageAttachment",
    "MotionFrameIndex",
    "OFFICIAL_BENCHMARKS",
    "ObjectNavFinishVerifier",
    "OfficialEpisodeSpec",
    "OfficialGoalObject",
    "OfficialSubtaskGoal",
    "OpenCodeToolChatClient",
    "PrefixStableContextManager",
    "ReportFinishVerifier",
    "SharedHabitatSceneHost",
    "ToolCall",
    "ToolResult",
    "ToolSpec",
    "TurnUsage",
    "build_agent_tools",
    "build_default_deepseek_fallback",
    "build_vlm_region_summarizer",
    "deepseek_image_tokens",
    "default_after_tool_hook",
    "export_episodes_manifest",
    "format_agent_candidates",
    "load_official_episodes",
    "resolve_agent_thinking",
    "run_concurrent_scene_sessions",
    "run_official_benchmark",
    "sample_stratified_episodes",
    "select_episodes_from_manifest",
]
