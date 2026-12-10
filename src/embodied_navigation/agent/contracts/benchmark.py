"""跨平台基准的数据、提示、评分契约与共享场景执行器。"""

from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence, TypeVar, runtime_checkable


Episode = TypeVar("Episode")
Fragment = TypeVar("Fragment", covariant=True)
Job = TypeVar("Job")
Host = TypeVar("Host")
Receipt = TypeVar("Receipt")


@runtime_checkable
class BenchmarkSpec(Protocol[Episode, Fragment]):
    """将公开任务描述和私有评分留在各基准实现，执行器只负责资源调度。"""

    receipt_identity: str

    def load_episodes(self, source: str | Path, **options: Any) -> Sequence[Episode]: ...

    def prompt_fragment(self, episode: Episode, *, max_steps: int | None) -> Fragment: ...

    def scorer(
        self, episode: Episode, report: Mapping[str, Any], *, resolved_scene: str,
        run_config: Mapping[str, Any], effective_episode_id: str, occurrence_index: int,
    ) -> dict[str, Any]: ...

    def aggregate(
        self, records: Sequence[Mapping[str, Any]], *, total_target_episodes: int,
        parity_profile: str | None,
    ) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ExperimentHarness:
    """限定同时驻留场景与活动工作线程，按预计耗时降序派单并逐条交付收据。"""

    max_workers: int
    max_concurrent_scenes: int = 1

    def run(
        self,
        scene_groups: Sequence[Sequence[Job]],
        *,
        estimate: Callable[[Job], int],
        open_scene: Callable[[Job], AbstractContextManager[Host]],
        execute: Callable[[Host, Job], Receipt],
        accept: Callable[[Job, Receipt], None],
        reject: Callable[[Job, Exception, bool], None],
    ) -> None:
        if self.max_workers < 1 or self.max_concurrent_scenes < 1:
            raise ValueError("worker and scene limits must be positive")
        groups = [sorted(group, key=estimate, reverse=True) for group in scene_groups if group]
        groups.sort(key=lambda group: (estimate(group[0]), sum(map(estimate, group))), reverse=True)
        waiting = deque(enumerate(groups))
        ready = []
        sequence = count()
        active = {}
        remaining = {}
        running = {}
        # 异常退出时线程池先排空在途任务，再由外层上下文释放全部宿主。
        with ExitStack() as hosts, ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            while waiting or ready or running:
                while waiting and len(active) < self.max_concurrent_scenes:
                    scene, group = waiting.popleft()
                    lifetime = hosts.enter_context(ExitStack())
                    try:
                        host = lifetime.enter_context(open_scene(group[0]))
                    except Exception as exc:
                        for job in group:
                            reject(job, exc, True)
                        continue
                    active[scene] = lifetime
                    remaining[scene] = len(group)
                    for job in group:
                        heappush(ready, (-estimate(job), next(sequence), scene, host, job))
                while ready and len(running) < self.max_workers:
                    _, _, scene, host, job = heappop(ready)
                    running[pool.submit(execute, host, job)] = (scene, job)
                if running:
                    completed, _ = wait(running, return_when=FIRST_COMPLETED)
                    for future in completed:
                        scene, job = running.pop(future)
                        try:
                            result = future.result()
                        except Exception as exc:
                            reject(job, exc, False)
                        else:
                            accept(job, result)
                        remaining[scene] -= 1
                        if remaining[scene] == 0:
                            active.pop(scene).close()
                            del remaining[scene]
