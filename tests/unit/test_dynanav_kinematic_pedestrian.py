"""运动学动态行人配置、轨迹与后端 PlannerMapBridge 实况发布的单元测试。"""

from __future__ import annotations

import importlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from embodied_navigation.localization_mapping.backend.backend import BackendConfig, SlamBackend
from embodied_navigation.localization_mapping.backend.keyframes import Keyframe
from embodied_navigation.localization_mapping.backend.map_core_bridge import MapCoreBridge
from embodied_navigation.localization_mapping.backend.pose_health import PoseHealth
from embodied_navigation.localization_mapping.verified_map import VerifiedMapCore
from embodied_navigation.perception.dynamic_lidar_filter import Se3Trajectory
from embodied_navigation.localization_mapping.verified_map.types import (
    AnchorContribution,
    Coverage,
    EvidenceRef,
    SnapshotKey,
    VerifiedMapSnapshot,
    VerifiedSurfaceCluster,
)
from embodied_navigation.simulation.dynanav import capture_go2_rgbd
from embodied_navigation.simulation.dynanav.capture.pedestrian import (
    PedestrianPath,
    parse_pedestrians,
)
from embodied_navigation.simulation.dynanav.planner_map_bridge import PlannerMapBridge

NODE_MODULE = "embodied_navigation.localization_mapping.backend.node"


def _stub_ros_modules():
    """构造最小 ROS 桩模块，避免单测依赖外部 ROS 守护进程。"""
    rclpy_mod = SimpleNamespace(init=lambda **_: None, shutdown=lambda: None)
    node_mod = SimpleNamespace()
    executors_mod = SimpleNamespace(MultiThreadedExecutor=mock.Mock())
    cb_mod = SimpleNamespace(MutuallyExclusiveCallbackGroup=lambda: object())
    signals_mod = SimpleNamespace(SignalHandlerOptions=SimpleNamespace(NO="no"))
    qos_mod = SimpleNamespace(
        DurabilityPolicy=SimpleNamespace(TRANSIENT_LOCAL="tl"),
        HistoryPolicy=SimpleNamespace(KEEP_LAST="kl"),
        ReliabilityPolicy=SimpleNamespace(RELIABLE="rel"),
        QoSProfile=lambda **kw: kw,
    )

    class _FakeNode:
        def __init__(self, *_a, **_kw):
            self._logger = SimpleNamespace(info=lambda *_: None, warning=lambda *_: None)
            self._clock = SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: None))

        def create_publisher(self, *_a, **_kw):
            return SimpleNamespace(publish=lambda *_: None)

        def create_subscription(self, *_a, **_kw):
            return None

        def create_timer(self, *_a, **_kw):
            return None

        def get_clock(self):
            return self._clock

        def get_logger(self):
            return self._logger

    node_mod.Node = _FakeNode
    return {
        "rclpy": rclpy_mod,
        "rclpy.node": node_mod,
        "rclpy.executors": executors_mod,
        "rclpy.callback_groups": cb_mod,
        "rclpy.signals": signals_mod,
        "rclpy.qos": qos_mod,
        "geometry_msgs": SimpleNamespace(),
        "geometry_msgs.msg": SimpleNamespace(TransformStamped=mock.Mock()),
        "nav_msgs": SimpleNamespace(),
        "nav_msgs.msg": SimpleNamespace(Odometry=mock.Mock()),
        "std_msgs": SimpleNamespace(),
        "std_msgs.msg": SimpleNamespace(String=lambda data="": SimpleNamespace(data=data)),
        "tf2_ros": SimpleNamespace(TransformBroadcaster=mock.Mock()),
        "sensor_msgs": SimpleNamespace(),
        "sensor_msgs.msg": SimpleNamespace(PointCloud2=None, PointField=None),
    }


def _surface_snapshot(
    *,
    epoch: int = 0,
    end_offset: int = 1,
    as_of_ns: int = 2_000_000_000,
    pose_revision: int = 0,
    state: str = "verified",
) -> VerifiedMapSnapshot:
    """构造带单个地面平面的只读地图快照，用于验证桥接发布逻辑。"""
    key = SnapshotKey("m", "s", epoch, end_offset, as_of_ns, pose_revision, "cfg")
    ev = EvidenceRef("e1", "o1", "c1", "world", 1_000_000_000, as_of_ns, "lidar", "calib")
    ring = ((-2.0, -2.0, 0.0), (2.0, -2.0, 0.0), (2.0, 2.0, 0.0), (-2.0, 2.0, 0.0))
    ctr = AnchorContribution(
        contribution_id="ctr1",
        anchor_id="world",
        local_cell=(0, 0, 0),
        component_id="lidar_plane",
        moment10=(1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0),
        point_count=4,
        normal_K=(0.0, 0.0, 1.0),
        bounds_K=((-2.0, -2.0, 0.0), (2.0, 2.0, 0.0)),
        member_block="ctr1:m",
        evidence=ev,
    )
    surface = VerifiedSurfaceCluster(
        surface_id="surf_floor",
        physical_group_id="plane:floor",
        anchor_id="world",
        cell=(0, 0, 0),
        component_id="lidar_plane",
        contributions=(ctr,),
        center_W=(0.0, 0.0, 0.0),
        normal_W=(0.0, 0.0, 1.0),
        offset_W=0.0,
        scatter_eigenvalues=(1.0, 1.0, 0.0),
        plane_cov=None,
        support_bounds_W=((-2.0, -2.0, 0.0), (2.0, 2.0, 0.0)),
        local_polygon=ring,
        holes=(),
        role="floor",
        map_role="permanent",
        state=state,
        first_ns=1_000_000_000,
        last_hit_ns=as_of_ns,
        semantic_p=(),
        static_prior=1.0,
        evidence_ids=("e1",),
    )
    return VerifiedMapSnapshot(
        key=key,
        frame_id="map",
        clock_id="sensor",
        grid_origin_W=(0.0, 0.0, 0.0),
        voxel_m=0.25,
        anchors={"world": tuple(tuple(float(v) for v in row) for row in np.eye(4))},
        surfaces=(surface,),
        objects=(),
        voxels=(),
        rays=(),
        dynamic_tracks=(),
        changed_bounds_W=(),
        coverage=Coverage((((-2.0, -2.0, 0.0), (2.0, 2.0, 0.0)),), ("lidar",), end_offset, True, ()),
    )


class KinematicPedestrianTests(unittest.TestCase):
    """验证行人路径几何计算、配置检验及退役旧开关保留。"""

    def test_pedestrian_path_modes_and_validation(self):
        sine = PedestrianPath((0.0, 0.0, -3.3), (0.0, 4.0, -3.3), speed_mps=1.0, mode="sine")
        self.assertEqual(sine.pose(0.0)[0], (0.0, 0.0, -3.3))
        pos_half, h_half = sine.pose(math.pi * 2.0)
        self.assertAlmostEqual(pos_half[1], 4.0, places=5)
        self.assertAlmostEqual(h_half, math.pi / 2.0, places=5)

        linear = PedestrianPath((1.0, 0.0, -3.3), (3.0, 0.0, -3.3), speed_mps=1.0, mode="linear")
        self.assertAlmostEqual(linear.pose(1.0)[0][0], 2.0, places=6)
        self.assertAlmostEqual(linear.pose(3.0)[0][0], 2.0, places=6)
        self.assertAlmostEqual(linear.pose(3.0)[1], math.pi, places=6)

        one_way = PedestrianPath((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), speed_mps=1.0, mode="one_way")
        self.assertEqual(one_way.pose(10.0)[0], (2.0, 0.0, 0.0))

        with self.assertRaises(ValueError):
            PedestrianPath((0.0, 0.0, 0.0), (1.0, 0.0, 0.2))
        with self.assertRaises(ValueError):
            PedestrianPath((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            PedestrianPath((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), speed_mps=0.0)
        with self.assertRaises(ValueError):
            PedestrianPath((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), mode="teleport")

    def test_parse_pedestrians_and_capture_config_contract(self):
        specs = parse_pedestrians(
            [{"start": [-16.8, -8.8, -3.3], "end": [-16.8, -6.2, -3.3], "speed_mps": 0.55}]
        )
        self.assertEqual(len(specs), 1)
        self.assertEqual(specs[0].name, "pedestrian_0")
        with self.assertRaises(ValueError):
            parse_pedestrians(
                [
                    {"start": [0, 0, 0], "end": [1, 0, 0], "name": "dup"},
                    {"start": [0, 1, 0], "end": [1, 1, 0], "name": "dup"},
                ]
            )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            valid_exp = root / "exp_valid.json"
            valid_exp.write_text(
                json.dumps(
                    {
                        "control_mode": "interactive_waypoint_exploration",
                        "policy": "robogauge",
                        "point_cloud_source": "rtx_lidar",
                        "render_backend": "fabric",
                        "dynamic_pedestrians": [
                            {"start": [-16.8, -8.8, -3.3], "end": [-16.8, -6.2, -3.3]}
                        ],
                    }
                )
            )
            with mock.patch.dict(os.environ, {"DYNANAV_EXPERIMENT": str(valid_exp)}):
                cfg = capture_go2_rgbd.parse_config(["prog", str(root / "out_ok"), "scene.usd"])
                self.assertEqual(len(cfg.experiment["dynamic_pedestrians"]), 1)

            legacy_exp = root / "exp_legacy.json"
            legacy_exp.write_text(json.dumps({"pedestrian": True}))
            with mock.patch.dict(os.environ, {"DYNANAV_EXPERIMENT": str(legacy_exp)}):
                with self.assertRaises(ValueError):
                    capture_go2_rgbd.parse_config(["prog", str(root / "out_bad"), "scene.usd"])


class BackendPlannerSliceBridgeTests(unittest.TestCase):
    """验证后端节点在邮箱就绪后向 PlannerMapBridge 限频/修订发布切片。"""

    def test_publish_planner_slice_barrier_rate_limit_and_health_filter(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spool = root / "spool"
            spool.mkdir()
            mailbox = root / "run" / "interactive"
            stubs = _stub_ros_modules()
            with mock.patch.dict(sys.modules, stubs):
                sys.modules.pop(NODE_MODULE, None)
                node_mod = importlib.import_module(NODE_MODULE)
                args = node_mod.parse_args(
                    [
                        "--spool",
                        str(spool),
                        "--odometry-topic",
                        "/odom",
                        "--namespace",
                        "/dynanav/backend",
                        "--verified-map-dir",
                        str(root / "vmap"),
                        "--map-id",
                        "m",
                        "--session-id",
                        "s",
                        "--planner-mailbox",
                        str(mailbox),
                        "--planner-slice-interval-s",
                        "10.0",
                    ]
                )
                current_snap = {"value": _surface_snapshot(end_offset=1, pose_revision=0, state="candidate")}
                fake_bridge = SimpleNamespace(
                    reference=lambda: current_snap["value"],
                    evidence_view=SimpleNamespace(latest=lambda: current_snap["value"]),
                    local_id=lambda ident: ident,
                )
                fake_backend = SimpleNamespace(
                    config=BackendConfig(),
                    map_bridge=fake_bridge,
                    T_world_odom=np.eye(4),
                    pose_health=None,
                    loop_count=0,
                    graph_version=0,
                    last_error=None,
                    observability_stats=lambda: {},
                )
                node = node_mod.BackendNode(args, fake_backend)

                # 1. observation.json 尚未出现时不得提前创建 interactive 目录。
                self.assertFalse(node.publish_planner_slice())
                self.assertFalse(mailbox.exists())

                mailbox.mkdir(parents=True)
                (mailbox / "observation.json").write_text(json.dumps({"run_id": "run"}))

                # 2. 只有 candidate 表面、尚无 verified 地面时不覆盖/发布空规划片。
                self.assertFalse(node.publish_planner_slice())
                self.assertFalse((mailbox / "planner_map_slice.json").exists())

                # 3. 出现 verified 表面后，且无效 covariance_valid=False 的健康包会被过滤。
                current_snap["value"] = _surface_snapshot(end_offset=2, pose_revision=0, state="verified")
                fake_backend.pose_health = PoseHealth(
                    stamp_ns=2_000_000_000,
                    available_ns=2_000_000_000,
                    valid_until_ns=10_000_000_000,
                    epoch=0,
                    pose_revision=0,
                    frame_id="map",
                    T_world_body=np.eye(4),
                    covariance_valid=False,
                    covariance_6x6=None,
                )
                with mock.patch.object(node_mod.time, "monotonic", side_effect=[100.0, 101.0, 102.0, 120.0]):
                    self.assertTrue(node.publish_planner_slice())
                    slice_reader = PlannerMapBridge(mailbox)
                    published = slice_reader.refresh()
                    self.assertIsNotNone(published)
                    self.assertIsNone(slice_reader.pose_health)

                    # 4. 同 pose_revision 在时间窗内限频跳过，避免频繁重拉 SCAN 子进程。
                    current_snap["value"] = _surface_snapshot(
                        end_offset=3, as_of_ns=3_000_000_000, pose_revision=0, state="verified"
                    )
                    self.assertFalse(node.publish_planner_slice())

                    # 5. pose_revision 变更立即发布，并附带匹配且协方差有效的 PoseHealth。
                    current_snap["value"] = _surface_snapshot(
                        end_offset=4, as_of_ns=4_000_000_000, pose_revision=1, state="verified"
                    )
                    fake_backend.pose_health = PoseHealth(
                        stamp_ns=4_000_000_000,
                        available_ns=4_000_000_000,
                        valid_until_ns=12_000_000_000,
                        epoch=0,
                        pose_revision=1,
                        frame_id="map",
                        T_world_body=np.eye(4),
                        covariance_valid=True,
                        covariance_6x6=tuple(np.eye(6).ravel()),
                    )
                    self.assertTrue(node.publish_planner_slice())
                    published = slice_reader.refresh()
                    self.assertEqual(published.key.pose_revision, 1)
                    self.assertIsNotNone(slice_reader.pose_health)
                    self.assertTrue(slice_reader.pose_health.covariance_valid)
                    self.assertEqual(node._planner_publish_count, 2)


class VerifiedMapSeamIntegrationTests(unittest.TestCase):
    """验证带时标原始射线穿空、地面角色/多边形分类以及跨格切分面升级。"""

    def test_timed_keyframes_carve_free_voxels_and_verify_floor_surfaces(self):
        with tempfile.TemporaryDirectory() as td:
            core = VerifiedMapCore(
                "m", "s", storage_dir=Path(td) / "vmap", frame_id="map", clock_id="sensor"
            )
            bridge = MapCoreBridge.with_available_layout(core, core)
            backend = SlamBackend(BackendConfig(), map_bridge=bridge, frame_id="map")

            gx, gy = np.meshgrid(np.linspace(-1.0, 2.6, 36), np.linspace(-1.0, 1.0, 22))
            floor_pts = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, -0.34)]
            wy, wz = np.meshgrid(np.linspace(-1.0, 1.0, 14), np.linspace(0.0, 1.0, 8))
            wall_pts = np.c_[np.full(wy.size, 3.2), wy.ravel(), wz.ravel()]
            pts = np.vstack([floor_pts, wall_pts])

            for idx in range(6):
                stamp_ns = 1_000_000_000 + idx * 500_000_000
                t_s = stamp_ns * 1e-9
                point_times = np.linspace(t_s - 0.08, t_s, len(pts))
                t_start = np.eye(4)
                t_end = np.eye(4)
                t_end[0, 3] = 0.005
                trajectory = Se3Trajectory([(t_s - 0.1, t_start), (t_s, t_end)])
                kf = Keyframe(
                    key=(0, idx),
                    stamp_ns=stamp_ns,
                    T_odom_body=t_end.copy(),
                    points_lidar=pts,
                    T_body_lidar=np.eye(4),
                )
                backend.ingest(kf, available_ns=stamp_ns, point_times_s=point_times, trajectory=trajectory)

            snap = core.latest()
            free_voxels = [v for v in snap.voxels if v.occupancy == "free"]
            verified_floors = [
                s for s in snap.surfaces if s.state == "verified" and s.role == "floor" and s.local_polygon
            ]
            self.assertGreater(len(free_voxels), 0)
            self.assertGreater(len(verified_floors), 0)

