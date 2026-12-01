"""注册到 EmbodiedAgentRuntime 上的通用具身工具契约与处理函数包。"""

from __future__ import annotations

from embodied_navigation.agent.tools.embodied_tools.builder import build_agent_tools
from embodied_navigation.agent.tools.embodied_tools.context import (
    _format_agent_candidates,
    format_agent_candidates,
)

__all__ = [
    "_format_agent_candidates",
    "build_agent_tools",
    "format_agent_candidates",
]
