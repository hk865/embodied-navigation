"""原生回放与具身运行时同步提交局部位姿修订，直接使用运行时的因果记忆账本。"""

from __future__ import annotations

import math
from pathlib import Path
import socket
from threading import Thread
from time import perf_counter_ns

import numpy as np

from embodied_navigation.agent import FourDLoopStepInput, LocalizationHealth, build_four_d_embodied_loop
from embodied_navigation.common.geometry.rigid import transform_from_position_quaternion
from embodied_navigation.localization_mapping.semantic_mapping.memory_ir import SubmapPoseEvent


SUBMAP = "odom"
SOURCE = "midterm_ba"
HEADER = ("pose_revision stamp_ns memory_revision bridge_revision agent_revision graph_revision "
          "elapsed_ns tx ty tz qx qy qz qw bx by bz bqx bqy bqz bqw\n")


class RevisionLink:
    """每个案例只建一个运行时。原生端逐条等确认，失败即关断，不缓存待处理版本。"""

    def __init__(self, output: Path):
        """隔离各臂的记忆与邮箱，不派发任何导航动作。"""
        self.output = output
        self.loop = build_four_d_embodied_loop(output / "agent", pose_source=SOURCE, run_id=output.name)
        self.memory = self.loop.four_d_tracker.ledger.memory_log
        self.count = 0
        self.error = None

    def __enter__(self):
        """仅把原生端文件描述符传给本案例子进程。"""
        self.sender, self.receiver = socket.socketpair()
        self.fd = self.sender.fileno()
        self.worker = Thread(target=self._serve, name="midterm-revision")
        self.worker.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """子进程结束后关闭本地副本，透传接收端异常，避免把断流当成成功。"""
        self.sender.close()
        self.worker.join()
        self.loop.adapter.close()
        if self.error is not None:
            raise self.error

    def _serve(self):
        """只在记忆、检索图、运行时均完成且收据落盘后才允许原生继续。"""
        try:
            with self.receiver, self.receiver.makefile("rb") as stream, (
                self.output / "agent_revisions.txt"
            ).open("x", encoding="ascii") as out:
                out.write(HEADER)
                while line := stream.readline(2048):
                    out.write(self._apply(line))
                    out.flush()
                    self.receiver.sendall(b"K")
        except Exception as error:
            self.error = error

    def _apply(self, line: bytes) -> str:
        """前一组位姿是固定起始里程计系到世界系，后一组是同一时刻的机身位姿。"""
        start = perf_counter_ns()
        fields = line.split()
        if len(fields) != 16 or not line.endswith(b"\n") or not all(f.isdigit() for f in fields[:2]):
            raise ValueError("原生位姿修订记录格式错误或截断")
        revision, stamp = map(int, fields[:2])
        if revision != self.count + 1 or not self.memory.version[0] < stamp < 2**64:
            raise ValueError("原生位姿修订版本跳号或时间戳未递增")
        world_odom = transform_from_position_quaternion(fields[2:5], fields[5:9])
        world_body = transform_from_position_quaternion(fields[9:12], fields[12:16])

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
        if (versions != (revision,) * 4 or event.published_ns != stamp or published != stamp
                or self.memory.version != (stamp, revision)
                or not all(np.array_equal(p, world_odom) for p in (event.T_world_submap, transform, voxel))):
            raise RuntimeError("记忆、检索图与运行时的修订不一致")
        self.count = revision
        columns = map(str, (revision, stamp, *versions, perf_counter_ns() - start))
        return " ".join(columns) + " " + b" ".join(fields[2:]).decode("ascii") + "\n"
