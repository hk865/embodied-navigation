"""官方导航数据集的执行器提示、逐集评分与汇总契约。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from embodied_navigation.planning.exploration.habitat import HabitatSubtaskSpec
from .habitat_official_episodes_data import (
    OfficialEpisodeSpec, build_episode_subtask_specs, load_official_episodes, normalize_benchmark_name,
)
from .habitat_official_episodes_metrics import enrich_episode_record, summarize_official_benchmark_records


@dataclass(frozen=True)
class HabitatBenchmarkSpec:
    """固定一个官方数据集身份，以相同的评分器服务单臂与多臂运行。"""

    benchmark: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "benchmark", normalize_benchmark_name(self.benchmark))

    @property
    def receipt_identity(self) -> str:
        return self.benchmark

    def load_episodes(self, source: str | Path, **options: Any) -> list[OfficialEpisodeSpec]:
        return load_official_episodes(source, benchmark=self.benchmark, **options)

    def prompt_fragment(
        self, episode: OfficialEpisodeSpec, *, max_steps: int | None,
    ) -> list[HabitatSubtaskSpec]:
        return build_episode_subtask_specs(episode, max_steps=max_steps)

    scorer = staticmethod(enrich_episode_record)

    def aggregate(
        self, records: Sequence[Mapping[str, Any]], *, total_target_episodes: int,
        parity_profile: str | None = None,
    ) -> dict[str, Any]:
        return summarize_official_benchmark_records(
            records, benchmark=self.benchmark, total_target_episodes=total_target_episodes,
            parity_profile=parity_profile,
        )
