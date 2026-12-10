"""将官方 episode 的锁、失败口径与原子收据接入通用场景池。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, Callable, Mapping, Sequence

from embodied_navigation.agent.contracts.benchmark import ExperimentHarness
from embodied_navigation.agent.runtime import StrictIngestParityError
from embodied_navigation.common.runtime_io import atomic_write_json
from .habitat_official_episodes_data import OfficialEpisodeSpec
from .habitat_scene_pool import SharedHabitatSceneHost


EpisodeKey = tuple[str, str, str, int]
PendingEpisode = tuple[EpisodeKey, OfficialEpisodeSpec, str, int, Path, dict[str, Any]]
EpisodeReceipt = tuple[EpisodeKey, dict[str, Any], Path]


@dataclass
class PreparedOfficialArm:
    """已完成目录认领、断点恢复与待跑任务分组的实验臂运行时上下文。"""

    arm_id: str
    out_root: Path
    scene_dataset_config: Path
    resolved_surround_mode: str
    ing_views: str
    turn_angle_deg: float
    gpu_device_id: int
    summary_lock: threading.Lock
    records_by_key: dict[EpisodeKey, dict[str, Any]]
    grouped_pending: dict[
        str, list[PendingEpisode]
    ]
    make_sim_factory: Callable[[str], Callable[[], Any]] | None
    run_episode_on_host: Callable[
        [SharedHabitatSceneHost, str, EpisodeKey, OfficialEpisodeSpec, str, int, Path, Mapping[str, Any]],
        EpisodeReceipt,
    ] | None
    record_failure: Callable[..., None] | None
    flush_summary_locked: Callable[[], dict[str, Any]]


@dataclass(frozen=True)
class OfficialEpisodeJob:
    """记录任务所属臂、场景与持久化收据身份。"""

    arm: PreparedOfficialArm
    scene: str
    pending: PendingEpisode

    def estimate(self) -> int:
        # 用数据集声明的子任务动作总预算估计耗时，不使用私有目标真值。
        return sum(sub.max_primitive_steps for sub in self.pending[1].subtasks)

    def execute(self, host: SharedHabitatSceneHost) -> EpisodeReceipt:
        return self.arm.run_episode_on_host(host, self.scene, *self.pending)

    def accept(self, receipt: EpisodeReceipt) -> None:
        key, record, path = receipt
        with self.arm.summary_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(path, record)
            self.arm.records_by_key[key] = record
            self.arm.flush_summary_locked()

    def reject(self, exc: Exception, startup: bool) -> None:
        _, episode, episode_id, occurrence, path, config = self.pending
        reason = f"scene_initialization_failed: {exc}" if startup else f"{type(exc).__name__}: {exc}"
        details = {}
        if isinstance(exc, StrictIngestParityError):
            details = dict(observed_views=exc.observed_views, missing_views=exc.missing_views,
                           incomplete_frames=exc.incomplete_frames)
        with self.arm.summary_lock:
            self.arm.record_failure(episode, episode_id, occurrence, path, config, reason, self.scene, **details)
            self.arm.flush_summary_locked()


def run_official_scene_groups(
    groups: Sequence[Sequence[OfficialEpisodeJob]], harness: ExperimentHarness,
    host_factory: Callable[..., SharedHabitatSceneHost],
) -> None:
    """将场景构造与逐集落盘交给同一并发、回收与错误处理路径。"""
    harness.run(
        groups, estimate=OfficialEpisodeJob.estimate,
        open_scene=lambda job: host_factory(
            sim_factory=job.arm.make_sim_factory(job.scene), target_categories=(), precompute_gt=False,
        ),
        execute=lambda host, job: job.execute(host),
        accept=OfficialEpisodeJob.accept,
        reject=OfficialEpisodeJob.reject,
    )
