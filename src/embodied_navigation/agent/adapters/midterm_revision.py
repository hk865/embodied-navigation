"""原生回放与具身运行时同步提交局部位姿修订，直接使用运行时的因果记忆账本。"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from embodied_navigation.agent import FourDLoopStepInput, LocalizationHealth, build_four_d_embodied_loop
from embodied_navigation.localization_mapping.midterm_map.revision_bridge import (
    HEADER, PoseRevision, RevisionLink as RevisionReceiver,
)
from embodied_navigation.localization_mapping.semantic_mapping.memory_ir import SubmapPoseEvent


SUBMAP = "odom"
SOURCE = "midterm_ba"


class RevisionLink(RevisionReceiver):
    """以只读修订快照驱动既有运行时，核对记忆、检索图和体素索引的提交。"""

    def __init__(self, output: Path):
        super().__init__(output, self._consume)
        self.loop = build_four_d_embodied_loop(output / "agent", pose_source=SOURCE, run_id=output.name)
        self.memory = self.loop.four_d_tracker.ledger.memory_log

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.loop.adapter.close()

    def _consume(self, packet: PoseRevision) -> tuple[int, ...]:
        """只用接收端的时钟向上舍入，保留原始曝光纳秒。"""
        revision, stamp = packet.pose_revision, packet.stamp_ns
        world_odom, world_body = packet.world_odom, packet.world_body
        # 绝对秒转双精度后可能早于相机整数戳。只在运行时的浮点步时钟向上舍入，
        # 子图事件保留原始整数纳秒，前缀同时受修订号约束。
        seconds = stamp / 1e9
        while round(seconds * 1e9) < stamp:
            seconds = math.nextafter(seconds, math.inf)
        report = self.loop.step(FourDLoopStepInput(
            step_time_s=seconds, pose_revision=revision, T_world_body=world_body, pose_source=SOURCE,
            submap_id=SUBMAP, submap_poses={SUBMAP: (revision, world_odom, stamp)},
            localization_health=LocalizationHealth(pose_revision=revision),
        ))

        # 从实际消费者回读，避免只把输入版本抄作成功回执。
        prefix = dict(as_of_ns=stamp, pose_revision=revision)
        event = self.memory.slice(**prefix).pose(SUBMAP)
        graph = self.loop.retriever.graph.resolve_submap_pose_with_meta(SUBMAP, **prefix)
        voxel = self.loop.retriever.voxel_index.resolve_submap_pose(SUBMAP, **prefix)
        if not isinstance(event, SubmapPoseEvent) or graph is None or voxel is None:
            raise RuntimeError("缺少本次子图修订的记忆或检索条目")
        transform, graph_revision, published = graph
        versions = event.pose_revision, report.bridge_sync["pose_revision"], report.pose_revision, graph_revision
        if (event.published_ns != stamp or published != stamp
                or self.memory.version != (stamp, revision)
                or not all(np.array_equal(p, world_odom) for p in (event.T_world_submap, transform, voxel))):
            raise RuntimeError("记忆、检索图与运行时的修订不一致")
        return versions
