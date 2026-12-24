"""检验局部位姿修订经真实运行时、记忆日志和检索索引同步提交。"""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping.memory_ir import SubmapPoseEvent
from embodied_navigation.agent.adapters import midterm_revision as bridge


def packet(revision, stamp, x=1):
    """构造固定起始系变换及不同的机身位姿，前者绕垂轴旋转半周。"""
    return f"{revision} {stamp} {x} 2 3 0 0 1 0 9 8 7 0 0 0 1\n".encode()


class RevisionTests(unittest.TestCase):
    """每个样例独立实例化运行时，消息通过同一套接字协议交付。"""

    def setUp(self):
        """在临时目录中隔离每个案例的回执。"""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.receipt = self.root / "agent_revisions.txt"

    def test_child_waits_for_memory_and_runtime(self):
        """子进程收到确认时，内存和收据已经可见，时间不因浮点往返而截断。"""
        # 这一时刻的浮点秒即使向上移动一个可表示间距，转回纳秒仍少一纳秒。
        stamp = 1648450000000005121
        with bridge.RevisionLink(self.root) as link:
            child = """
import os, sys
fd = int(sys.argv[1])
os.write(fd, sys.stdin.buffer.read())
sys.stdout.buffer.write(os.read(fd, 1))
"""
            reply = subprocess.run(
                [sys.executable, "-B", "-c", child, str(link.fd)], input=packet(1, stamp),
                pass_fds=(link.fd,), stdout=subprocess.PIPE, check=True,
            )
            self.assertEqual(reply.stdout, b"K")
            snapshot = link.latest
            self.assertEqual((snapshot.pose_revision, snapshot.stamp_ns), (1, stamp))
            for pose in (snapshot.world_body, snapshot.world_odom):
                with self.assertRaises(ValueError):
                    pose.setflags(write=True)
            before = link.memory.slice()
            self.assertEqual(before.version, (stamp, 1))
            self.assertEqual(len(self.receipt.read_text().splitlines()), 2)
            os.write(link.fd, packet(2, stamp + 1, x=4))
            self.assertEqual(os.read(link.fd, 1), b"K")
        self.assertEqual(link.count, 2)
        self.assertEqual(snapshot.world_odom[0, 3], 1.)
        self.assertEqual(link.latest.world_odom[0, 3], 4.)
        self.assertEqual(len(link.memory), 2)
        first = before.pose(bridge.SUBMAP)
        self.assertIsInstance(first, SubmapPoseEvent)
        self.assertEqual((first.pose_revision, first.published_ns), (1, stamp))
        self.assertIsNone(link.memory.slice(as_of_ns=stamp - 1).pose(bridge.SUBMAP))
        self.assertEqual(link.memory.slice(as_of_ns=stamp).pose(bridge.SUBMAP), first)
        self.assertEqual(link.memory.slice(pose_revision=1).pose(bridge.SUBMAP), first)
        expected = np.diag([-1., -1., 1., 1.])
        expected[:3, 3] = [1, 2, 3]
        np.testing.assert_array_equal(first.T_world_submap, expected)
        for index in (link.loop.retriever.voxel_index, link.loop.retriever.graph):
            pose = index.resolve_submap_pose(bridge.SUBMAP, as_of_ns=stamp)
            np.testing.assert_array_equal(pose, expected)
            self.assertEqual(index.resolve_submap_pose(bridge.SUBMAP, pose_revision=2)[0, 3], 4.)
        rows = self.receipt.read_text().splitlines()
        self.assertEqual(rows[0].split(), bridge.HEADER.split())
        for i, line in enumerate(rows[1:], 1):
            fields = line.split()
            self.assertEqual(len(fields), 21)
            self.assertEqual(list(map(int, fields[:6])), [i, stamp + i - 1, i, i, i, i])
            self.assertEqual(fields[14:], "9 8 7 0 0 0 1".split())

    def test_bad_publications_close_link_without_ack(self):
        """跳号、回退、丢半行或两个坐标系的坏值都不能追加到已确认前缀。"""
        for i, invalid in enumerate((
            packet(1, 11), packet(3, 11), packet(2, 10), packet(2, 9), packet(2, 2**64),
            packet(2, 11, x="nan"), packet(2, 11).replace(b"0 0 0 1", b"0 0 0 0"),
            packet(2, 11)[:-1],
        )):
            path = self.root / str(i)
            path.mkdir()
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                with bridge.RevisionLink(path) as link:
                    os.write(link.fd, packet(1, 10))
                    self.assertEqual(os.read(link.fd, 1), b"K")
                    os.write(link.fd, invalid)
                    # 截断行需等本地端点关闭才暴露，退出上下文会验证异常。
                    if invalid.endswith(b"\n"):
                        self.assertEqual(os.read(link.fd, 1), b"")
            self.assertEqual(link.count, 1)
            self.assertEqual(link.memory.version, (10, 1))
            self.assertEqual(len((path / self.receipt.name).read_text().splitlines()), 2)

    def test_disagreeing_runtime_aborts_case(self):
        """让真实记忆桥完成工作后故意返回旧版本，原生端不得收到成功确认。"""
        link = bridge.RevisionLink(self.root)
        sync = link.loop.memory_bridge.sync_from_tracker

        def stale(*args, **kwargs):
            """只在测试内注入消费者错代。"""
            return {**sync(*args, **kwargs), "pose_revision": 0}

        with patch.object(link.loop.memory_bridge, "sync_from_tracker", side_effect=stale):
            with self.assertRaisesRegex(RuntimeError, "修订不一致"):
                with link:
                    os.write(link.fd, packet(1, 10))
                    self.assertEqual(os.read(link.fd, 1), b"")
        self.assertEqual(link.count, 0)
        self.assertEqual(self.receipt.read_text(), bridge.HEADER)

    def test_short_prefix_without_accepted_bundle(self):
        """配对回放短前缀可在首次有效优化前结束。"""
        with bridge.RevisionLink(self.root) as link:
            self.assertEqual(link.count, 0)
        self.assertEqual(len(link.memory), 0)
        self.assertEqual(self.receipt.read_text(), bridge.HEADER)
