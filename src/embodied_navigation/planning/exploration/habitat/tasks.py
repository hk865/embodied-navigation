"""定义 Habitat 连续评测子任务与步数预算。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HabitatSubtaskSpec:
    subtask_id: str
    target_category: str
    instruction: str
    stop_radius_m: float = 1.8
    max_steps: int | None = None
    max_primitive_steps: int = 500
