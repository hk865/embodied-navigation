"""工具的声明式能力、插件和按注册顺序导出的工具集。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from embodied_navigation.agent.runtime.types import ToolCall, ToolResult, ToolSpec


_TOOL_CAPABILITIES = {
    "navigate_to": frozenset({"motion", "verify"}),
    "goto_pixel": frozenset({"motion", "verify"}),
    "maneuver": frozenset({"motion", "verify"}),
    "traverse_stairs": frozenset({"motion", "verify"}),
    "scan_surroundings": frozenset({"motion", "scan", "verify", "recheck"}),
    "inspect_vision": frozenset({"inspect", "contradiction", "verify", "recheck"}),
    "inspect_signage": frozenset({"inspect", "ocr", "landmark", "recheck", "commonsense"}),
    "query_pixel_3d": frozenset({"pixel", "contradiction", "verify", "recheck"}),
    "observe_landmark": frozenset({"landmark", "contradiction", "verify"}),
    "query_world": frozenset({"recheck"}),
    "query_memory_schema": frozenset({"recheck", "memory", "commonsense"}),
    "get_evidence": frozenset({"recheck"}),
    "ask_human": frozenset({"external", "commonsense"}),
    "update_belief": frozenset({"belief"}),
    "label_4d_entity": frozenset({"curate", "belief", "four_d"}),
    "flag_map_ghost": frozenset({"curate", "verify", "four_d"}),
    "log_4d_event": frozenset({"memory", "four_d"}),
    "query_4d_events": frozenset({"recheck", "memory", "four_d"}),
    "finish_task": frozenset({"finish"}),
}


def capabilities_for(name: str) -> frozenset[str]:
    return _TOOL_CAPABILITIES.get(name, frozenset())


ToolHandler = Callable[["ToolCall"], "ToolResult"]


class ToolPlugin(Protocol):
    @property
    def spec(self) -> ToolSpec: ...

    @property
    def capabilities(self) -> frozenset[str]: ...

    def __call__(self, call: ToolCall) -> ToolResult: ...


@dataclass(frozen=True)
class RegisteredTool:
    spec: ToolSpec
    handler: ToolHandler
    capabilities: frozenset[str]

    def __call__(self, call: ToolCall) -> ToolResult:
        return self.handler(call)


class ToolRegistry:
    """以工具名索引插件并保留稳定的提示词声明顺序。"""

    def __init__(self, plugins: Iterable[ToolPlugin] = ()) -> None:
        self._plugins: dict[str, ToolPlugin] = {}
        for plugin in plugins:
            self.register(plugin)

    def register(self, plugin: ToolPlugin) -> None:
        self._plugins[plugin.spec.name] = plugin

    def get(self, name: str) -> ToolPlugin | None:
        return self._plugins.get(name)

    def names(self) -> tuple[str, ...]:
        return tuple(self._plugins)

    def register_pair(self, spec: ToolSpec, handler: ToolHandler) -> None:
        capabilities = spec.capabilities if spec.capabilities is not None else capabilities_for(spec.name)
        self.register(RegisteredTool(spec, handler, capabilities))

    def __iter__(self) -> Iterator[ToolPlugin]:
        return iter(self._plugins.values())

    @classmethod
    def from_pairs(cls, tools: Iterable[tuple[ToolSpec, ToolHandler]]) -> ToolRegistry:
        registry = cls()
        for spec, handler in tools:
            registry.register_pair(spec, handler)
        return registry

    def pairs(self) -> list[tuple[ToolSpec, ToolHandler]]:
        pairs = []
        for plugin in self:
            spec = plugin.spec
            if plugin.capabilities != (spec.capabilities if spec.capabilities is not None else capabilities_for(spec.name)):
                spec = replace(spec, capabilities=plugin.capabilities)
            handler = plugin.handler if isinstance(plugin, RegisteredTool) else plugin
            pairs.append((spec, handler))
        return pairs
