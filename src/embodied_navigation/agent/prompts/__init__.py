"""用于顶层 Agent 编排的提示词模板与后台 VLM 摘要器。"""

from embodied_navigation.agent.prompts.embodied_prompts import (
    AGENT_RUNTIME_SYSTEM_PROMPT,
    _build_vlm_region_summarizer,
    build_agent_system_prompt,
    build_vlm_region_summarizer,
)

__all__ = [
    "AGENT_RUNTIME_SYSTEM_PROMPT",
    "_build_vlm_region_summarizer",
    "build_agent_system_prompt",
    "build_vlm_region_summarizer",
]
