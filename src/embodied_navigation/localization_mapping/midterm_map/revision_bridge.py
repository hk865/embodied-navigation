"""接收因果位姿修订，由上层注入消费者，确认已落盘的有序前缀。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import socket
from threading import Thread
from time import perf_counter_ns
from typing import Callable

import numpy as np

from embodied_navigation.common.geometry.rigid import transform_from_position_quaternion


HEADER = ("pose_revision stamp_ns memory_revision bridge_revision agent_revision graph_revision "
          "elapsed_ns tx ty tz qx qy qz qw bx by bz bqx bqy bqz bqw\n")


@dataclass(frozen=True)
class PoseRevision:
    """不可变的同戳里程计修订与机身位姿，修订序号从一开始。"""

    pose_revision: int
    stamp_ns: int
    world_odom: np.ndarray
    world_body: np.ndarray


class RevisionLink:
    """原生端每次等待一次确认，失败即关闭连接，不缓存待处理版本。"""

    def __init__(self, output: Path, consume: Callable[[PoseRevision], tuple[int, ...]]):
        self.output = output
        self.consume = consume
        self.latest: PoseRevision | None = None
        self.error = None

    @property
    def count(self) -> int:
        """已确认前缀的末次修订号。"""
        return self.latest.pose_revision if self.latest else 0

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
                    packet, row = self._apply(line)
                    out.write(row)
                    out.flush()
                    self.latest = packet
                    self.receiver.sendall(b"K")
        except Exception as error:
            self.error = error

    def _apply(self, line: bytes) -> tuple[PoseRevision, str]:
        """冻结两组坐标变换，调用消费者并核实其各索引版本。"""
        start = perf_counter_ns()
        fields = line.split()
        if len(fields) != 16 or not line.endswith(b"\n") or not all(f.isdigit() for f in fields[:2]):
            raise ValueError("原生位姿修订记录格式错误或截断")
        revision, stamp = map(int, fields[:2])
        if revision != self.count + 1 or not (self.latest.stamp_ns if self.latest else 0) < stamp < 2**64:
            raise ValueError("原生位姿修订版本跳号或时间戳未递增")
        world_odom = transform_from_position_quaternion(fields[2:5], fields[5:9])
        world_body = transform_from_position_quaternion(fields[9:12], fields[12:16])

        # 使用不可写的字节缓冲，避免读者重新开启 NumPy 写标志。
        world_odom = np.frombuffer(world_odom.tobytes(), dtype=world_odom.dtype).reshape(4, 4)
        world_body = np.frombuffer(world_body.tobytes(), dtype=world_body.dtype).reshape(4, 4)
        packet = PoseRevision(revision, stamp, world_odom, world_body)
        versions = self.consume(packet)
        if versions != (revision,) * 4:
            raise RuntimeError("记忆、检索图与运行时的修订不一致")
        columns = map(str, (revision, stamp, *versions, perf_counter_ns() - start))
        return packet, " ".join(columns) + " " + b" ".join(fields[2:]).decode("ascii") + "\n"
