"""验证 VerifiedMapCore 单包打包持久化、标量射线/惰性索引、射线跳过发布及统一规划消费。"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

import numpy as np

from embodied_navigation.localization_mapping.backend.backend import BackendConfig, SlamBackend
from embodied_navigation.localization_mapping.backend.keyframes import Keyframe
from embodied_navigation.localization_mapping.backend.map_core_bridge import MapCoreBridge, open_runtime_map_bridge
from embodied_navigation.localization_mapping.semantic_mapping.memory_ir.events import ObservationEvent
from embodied_navigation.localization_mapping.semantic_mapping.memory_ir.map_events import (
    LocalRayBlockEvent,
    RaySample,
)
from embodied_navigation.localization_mapping.verified_map import (
    EvidenceRef,
    FrameEvidenceBatch,
    PoseRevisionBatch,
    VerifiedMapCore,
)
from embodied_navigation.localization_mapping.verified_map.evidence import WorldRay, ray_cells
from embodied_navigation.localization_mapping.verified_map.lifecycle import LifecycleConfig
from embodied_navigation.localization_mapping.verified_map.spatial_index import LazySpatialIndex, SpatialIndex
from embodied_navigation.planning.exploration.long_range_navigator import (
    LongRangeNavigator,
    NavigatorConfig,
    select_frontier_subgoal_from_slice,
)
from embodied_navigation.planning.map_view import PlannerMapView
from embodied_navigation.simulation.dynanav.planner_map_bridge import PlannerMapBridge


def _make_ray_batch(core: VerifiedMapCore, idx: int) -> FrameEvidenceBatch:
    """构造含真实发射源点与地面命中的测试射线批次。"""
    stamp_ns = 1_000_000_000 + idx * 500_000_000
    cid = f"kf:{idx}"
    anchor = f"kf:0:{idx}"
    ref = EvidenceRef(f"ray-{idx}", f"obs-{idx}", cid, anchor, stamp_ns, stamp_ns, "lidar", "calib")
    obs = ObservationEvent(f"obs-{idx}", stamp_ns, anchor, np.eye(4), "calib", (), 0)
    rays = (
        RaySample("s0", (0.0, 0.0, 0.4), (0.65, 0.0, 0.0), "hit", 0, 0.02),
        RaySample("s1", (0.0, 0.0, 0.4), (1.05, 0.2, 0.0), "hit", 0, 0.02),
    )
    return FrameEvidenceBatch(
        core.map_id,
        core.session_id,
        f"b:{idx}",
        cid,
        (obs,),
        (),
        (LocalRayBlockEvent(ref, rays),),
    )


class PackStorageAndLazyIndexTests(unittest.TestCase):
    """验证 pack / async_pack 连续单包持久化与损坏检测。"""

    def test_pack_and_async_pack_recover_identically_without_loose_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            loose = VerifiedMapCore("m", "s", storage_dir=root / "loose", storage_mode="loose")
            pack = VerifiedMapCore("m", "s", storage_dir=root / "pack", storage_mode="pack")
            apack = VerifiedMapCore("m", "s", storage_dir=root / "apack", storage_mode="async_pack")
            for idx in range(3):
                for core in (loose, pack, apack):
                    core.submit_frame(_make_ray_batch(core, idx))
                    T = tuple(tuple(float(v) for v in row) for row in np.eye(4))
                    core.publish_poses(
                        PoseRevisionBatch(f"p:{idx}", idx, idx + 1, 1_000_000_000 + idx * 500_000_000, {f"kf:0:{idx}": T}, "odom")
                    )
            apack.close()
            pack.close()
            loose.close()

            pack_files = sorted(p.name for p in (root / "pack").iterdir())
            apack_files = sorted(p.name for p in (root / "apack").iterdir())
            self.assertNotIn("blocks", pack_files)
            self.assertNotIn("blocks", apack_files)
            self.assertLessEqual(len(pack_files), 4)
            self.assertLessEqual(len(apack_files), 4)
            self.assertIn("blocks.pack", apack_files)

            loose_re = VerifiedMapCore("m", "s", storage_dir=root / "loose", storage_mode="loose")
            pack_re = VerifiedMapCore("m", "s", storage_dir=root / "pack", storage_mode="pack")
            apack_re = VerifiedMapCore("m", "s", storage_dir=root / "apack", storage_mode="async_pack")
            self.assertEqual(pack_re.latest(), loose_re.latest())
            self.assertEqual(apack_re.latest(), loose_re.latest())
            pack_re.close()
            apack_re.close()

            # 篡改 blocks.pack 数据负载时重开必须报 checksum 校验错。
            pack_bin = root / "apack" / "blocks.pack"
            raw = bytearray(pack_bin.read_bytes())
            raw[-1] ^= 0xFF
            pack_bin.write_bytes(bytes(raw))
            with self.assertRaisesRegex(ValueError, "checksum"):
                VerifiedMapCore("m", "s", storage_dir=root / "apack", storage_mode="async_pack")

    def test_lazy_spatial_index_and_scalar_ray_dda(self):
        ref = EvidenceRef("e", "o", "c", "kf:0:0", 1_000_000_000, 1_000_000_000, "lidar", "cal")
        ray = WorldRay(ref, "s0", (0.05, 0.05, 0.4), (0.95, 0.05, 0.0), "hit", 0.01)
        steps = list(ray_cells(ray, (0.0, 0.0, 0.0), 0.15, LifecycleConfig()))
        self.assertGreater(len(steps), 2)
        self.assertEqual(steps[-1][1], "hit")
        self.assertTrue(any(kind == "clear" for _, kind in steps[:-1]))

        called = {"n": 0}
        base = SpatialIndex([("a", ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)))])

        def _make():
            called["n"] += 1
            return base

        lazy = LazySpatialIndex(_make)
        self.assertEqual(called["n"], 0)
        self.assertEqual(lazy, base)
        self.assertEqual(base, lazy)
        self.assertEqual(called["n"], 1)
        self.assertEqual(lazy.within(((0.2, 0.2, 0.2), (0.5, 0.5, 0.5))), ("a",))

    def test_planner_bridge_publish_skips_lazy_rays_materialization(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mailbox = root / "run" / "interactive"
            mailbox.mkdir(parents=True)
            core = VerifiedMapCore("m", "s", storage_dir=root / "vmap", storage_mode="async_pack")
            try:
                core.submit_frame(_make_ray_batch(core, 0))
                T = tuple(tuple(float(v) for v in row) for row in np.eye(4))
                core.publish_poses(PoseRevisionBatch("p:0", 0, 1, 1_000_000_000, {"kf:0:0": T}, "odom"))
                snap = core.latest()
                self.assertIsNone(snap.rays._built)
                bridge = PlannerMapBridge(mailbox)
                view = bridge.publish(snap)
                # 发布切片绝不物化 rays 惰性索引，且写入文件 rays 为空列表。
                self.assertIsNone(snap.rays._built)
                self.assertIsNotNone(view)
                written = json.loads((mailbox / "planner_map_slice.json").read_text(encoding="utf-8"))
                self.assertEqual(written["rays"], [])
            finally:
                core.close()


class UnifiedPlannerLiveWiringTests(unittest.TestCase):
    """验证 BackendNode 关键帧晋升发布与 LongRangeNavigator 统一切片选点。"""

    def test_open_runtime_map_bridge_promotes_two_keyframes_and_publishes_slice(self):
        from tests.unit.test_dynanav_kinematic_pedestrian import NODE_MODULE, _stub_ros_modules
        import importlib
        import sys

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spool = root / "spool"
            spool.mkdir()
            vdir = root / "vmap"
            mailbox = root / "run" / "capture" / "interactive"
            mailbox.mkdir(parents=True)
            (mailbox / "observation.json").write_text(json.dumps({"run_id": "capture"}))

            gx, gy = np.meshgrid(np.linspace(-1.0, 4.0, 40), np.linspace(-1.0, 1.0, 20))
            pts = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, -0.34)]

            stubs = _stub_ros_modules()
            with mock.patch.dict(sys.modules, stubs):
                sys.modules.pop(NODE_MODULE, None)
                node_mod = importlib.import_module(NODE_MODULE)
                args = node_mod.parse_args([
                    "--spool", str(spool),
                    "--odometry-topic", "/odom",
                    "--namespace", "/dynanav/backend",
                    "--verified-map-dir", str(vdir),
                    "--map-id", "live",
                    "--session-id", "session_0",
                    "--planner-mailbox", str(mailbox),
                ])
                bridge = open_runtime_map_bridge(args, VerifiedMapCore)
                try:
                    backend = SlamBackend(BackendConfig(), map_bridge=bridge, frame_id="map")
                    node = node_mod.BackendNode(args, backend)
                    for idx in range(2):
                        kf_dir = spool / f"kf_0_{idx}"
                        kf_dir.mkdir()
                        stamp_ns = 1_000_000_000 + idx * 500_000_000
                        kf = Keyframe((0, idx), stamp_ns, np.eye(4), np.eye(4), pts)
                        meta = {
                            "schema": "livo_keyframe/v1",
                            "epoch": 0,
                            "sequence": idx,
                            "stamp_ns": stamp_ns,
                            "T_odom_body": np.eye(4).tolist(),
                            "T_body_lidar": np.eye(4).tolist(),
                        }
                        (kf_dir / "metadata.json").write_text(json.dumps(meta))
                        lines = [
                            "# .PCD v0.7 - Point Cloud Data file format",
                            "VERSION 0.7",
                            "FIELDS x y z",
                            "SIZE 4 4 4",
                            "TYPE F F F",
                            "COUNT 1 1 1",
                            f"WIDTH {len(pts)}",
                            "HEIGHT 1",
                            "VIEWPOINT 0 0 0 1 0 0 0",
                            f"POINTS {len(pts)}",
                            "DATA ascii",
                            *(f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in pts),
                        ]
                        (kf_dir / "points_lidar.pcd").write_text("\n".join(lines) + "\n")
                        self.assertTrue(node.ingest(kf_dir))

                    self.assertTrue(node.publish_planner_slice())
                    self.assertTrue((mailbox / "planner_map_slice.json").is_file())
                    snap_view = PlannerMapBridge(mailbox).refresh()
                    self.assertIsNotNone(snap_view)
                    self.assertGreater(len(snap_view.columns), 10)
                    self.assertEqual(asdict(snap_view.key)["pose_revision"], 2)

                    # 直接基于同一 PlannerSlice 选择百米走廊子目标，并验证 LongRangeNavigator 清空旧兜底点云。
                    goal, meta = select_frontier_subgoal_from_slice(
                        snap_view,
                        [0.0, 0.0, 0.0],
                        0.0,
                        [12.0, 0.0, 0.0],
                        body_support_offset_m=0.34,
                        min_step_m=1.5,
                        max_step_m=8.0,
                    )
                    self.assertIsNotNone(goal)
                    self.assertEqual(meta["map_source"], "verified_map_core")
                    self.assertGreater(goal[0], 1.5)

                    nav = LongRangeNavigator(NavigatorConfig(run_dir=mailbox.parent, mission_goals_xyz=[[12.0, 0.0, 0.0]]))
                    nav.cloud_cache.insert(np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]), stamp_s=1.0)
                    self.assertGreater(len(nav.cloud_cache), 0)
                    nav._refresh_unified_slice()
                    self.assertTrue(nav._using_unified_map)
                    self.assertEqual(len(nav.cloud_cache), 0)
                finally:
                    bridge.close()

    def test_sparse_voxel_slice_publish_compact_occupied_points_and_check_trajectory(self):
        """验证纯体素（无已验证表面列）切片压缩、occupied_points 提取、选点及轨迹体素碰撞检查。"""
        from embodied_navigation.localization_mapping.verified_map.types import (
            SnapshotKey,
            VerifiedMapSnapshot,
            VerifiedVoxelState,
        )
        from embodied_navigation.simulation.dynanav.planner_map_bridge import check_trajectory

        with tempfile.TemporaryDirectory() as td:
            mailbox = Path(td) / "run" / "capture" / "interactive"
            mailbox.mkdir(parents=True)
            pitch = 0.15
            origin = (-2.0, -2.0, -1.0)
            # 在 z=-0.34 地面放置连续占据体素，并在 x≈2.125、y≈0.175、机身高度放置障碍体素。
            iz_floor = int(round((-0.34 - origin[2]) / pitch - 0.5))
            voxels = []
            for ix in range(8, 56):  # x in [-0.8, 6.4)
                for iy in range(4, 24):  # y in [-1.4, 1.6)
                    voxels.append(
                        VerifiedVoxelState(
                            cell=(ix, iy, iz_floor),
                            component_id=None,
                            state="candidate",
                            occupancy="occupied",
                            log_odds=1.2,
                            hit_captures=1,
                            clear_since_hit=0,
                            first_ns=1_000_000_000,
                            last_hit_ns=1_000_000_000,
                            last_clear_ns=0,
                            recent_obstacle_until_ns=1_500_000_000,
                            evidence=("ray-cand",),
                        )
                    )
            voxels.append(
                VerifiedVoxelState(
                    cell=(27, 14, 5),  # x≈2.125, y≈0.175, z≈-0.175 (support + 0.165m -> covers +0.20m band)
                    component_id="comp:1",
                    state="verified",
                    occupancy="occupied",
                    log_odds=2.4,
                    hit_captures=3,
                    clear_since_hit=0,
                    first_ns=1_000_000_000,
                    last_hit_ns=1_000_000_000,
                    last_clear_ns=0,
                    recent_obstacle_until_ns=1_500_000_000,
                    evidence=("ray-keep",),
                )
            )
            snapshot = VerifiedMapSnapshot(
                key=SnapshotKey("live", "session_0", 0, 1, 1_000_000_000, 1, "cfg"),
                frame_id="W",
                clock_id="sensor",
                grid_origin_W=origin,
                voxel_m=pitch,
                anchors={},
                surfaces=(),
                objects=(),
                voxels=tuple(voxels),
                rays=("dummy-ray-should-be-stripped",),
                dynamic_tracks=(),
                changed_bounds_W=(),
                coverage={},
            )

            bridge = PlannerMapBridge(mailbox)
            bridge.publish(snapshot)
            raw = json.loads((mailbox / "planner_map_slice.json").read_text(encoding="utf-8"))
            self.assertEqual(raw["rays"], [])
            cand_ev = [v["evidence"] for v in raw["voxels"] if v["state"] == "candidate"]
            ver_ev = [v["evidence"] for v in raw["voxels"] if v["state"] == "verified"]
            self.assertTrue(cand_ev and all(ev == [] for ev in cand_ev))
            self.assertEqual(ver_ev, [["ray-keep"]])

            snap_view = bridge.refresh()
            self.assertIsNotNone(snap_view)
            self.assertEqual(len(snap_view.columns), 0)
            pts = snap_view.voxels.occupied_points([0.0, 0.0, 0.0], radius_m=5.0)
            self.assertGreater(len(pts), 50)
            self.assertTrue((np.abs(pts[:, 0]) <= 5.0).all())
            self.assertTrue((np.abs(pts[:, 1]) <= 5.0).all())

            # 统一导航即使 columns 为空，也能消费稀疏体素切片并清空旧点云。
            nav = LongRangeNavigator(NavigatorConfig(run_dir=mailbox.parent, mission_goals_xyz=[[10.0, 0.0, 0.0]]))
            nav.cloud_cache.insert(np.array([[1.0, 0.0, 0.0]]), stamp_s=1.0)
            nav._refresh_unified_slice()
            self.assertTrue(nav._using_unified_map)
            self.assertEqual(len(nav.cloud_cache), 0)

            goal, meta = select_frontier_subgoal_from_slice(
                snap_view,
                [0.0, 0.0, 0.0],
                0.0,
                [10.0, 0.0, 0.0],
                body_support_offset_m=0.34,
                min_step_m=1.5,
                max_step_m=6.0,
            )
            self.assertIsNotNone(goal)
            self.assertEqual(meta["map_source"], "verified_map_core")
            self.assertGreater(goal[0], 1.5)

            # 无障碍侧（y=-0.6）通过；穿过 (2.125, 0.175) 机身障碍体素时返回 static_obstacle。
            clear_reason = check_trajectory(
                snap_view,
                [[0.0, -0.6, 0.0], [3.0, -0.6, 0.0]],
                [0.0, 2.0],
                1_200_000_000,
                0.34,
                0.5,
            )
            self.assertIsNone(clear_reason)
            hit_reason = check_trajectory(
                snap_view,
                [[0.0, 0.175, 0.0], [3.0, 0.175, 0.0]],
                [0.0, 2.0],
                1_200_000_000,
                0.34,
                0.5,
            )
            self.assertEqual(hit_reason, "static_obstacle")

    def test_write_voxel_block_sparse_lidar_clears_beam_gaps_and_inflates_obstacles(self):
        """验证稀疏体素切片在 write_voxel_block 中保留未观测UNKNOWN、填充已测廊道射束缝并膨胀真实障碍。"""
        import struct
        from embodied_navigation.localization_mapping.verified_map.types import (
            SnapshotKey,
            VerifiedMapSnapshot,
            VerifiedVoxelState,
        )
        from embodied_navigation.simulation.dynanav.planner_map_bridge import write_voxel_block

        with tempfile.TemporaryDirectory() as td:
            box = Path(td) / "mailbox"
            box.mkdir()
            pitch = 0.15
            origin = (-5.0, -5.0, -1.0)
            iz_floor = int(np.floor((-0.34 - origin[2]) / pitch))  # z in [-0.40, -0.25) -> floor band
            voxels = []
            # 走廊 [-1.0, 3.0] x [-1.0, 1.0] 放置地面，模拟激光竖向间隙故不显式写机身带 FREE。
            for ix in range(27, 54):
                for iy in range(27, 40):
                    voxels.append(
                        VerifiedVoxelState(
                            cell=(ix, iy, iz_floor),
                            component_id=None,
                            state="candidate",
                            occupancy="occupied",
                            log_odds=1.2,
                            hit_captures=1,
                            clear_since_hit=0,
                            first_ns=1_000_000_000,
                            last_hit_ns=1_000_000_000,
                            last_clear_ns=0,
                            recent_obstacle_until_ns=1_500_000_000,
                            evidence=(),
                        )
                    )
            # 在 (2.0, 0.0, -0.025) 处放入机身高度真实障碍体素。
            obs_ix = int(np.floor((2.0 - origin[0]) / pitch))
            obs_iy = int(np.floor((0.0 - origin[1]) / pitch))
            obs_iz = int(np.floor((0.0 - origin[2]) / pitch))
            voxels.append(
                VerifiedVoxelState(
                    cell=(obs_ix, obs_iy, obs_iz),
                    component_id=None,
                    state="candidate",
                    occupancy="occupied",
                    log_odds=2.0,
                    hit_captures=2,
                    clear_since_hit=0,
                    first_ns=1_000_000_000,
                    last_hit_ns=1_000_000_000,
                    last_clear_ns=0,
                    recent_obstacle_until_ns=1_500_000_000,
                    evidence=(),
                )
            )
            snapshot = VerifiedMapSnapshot(
                key=SnapshotKey("live", "session_0", 0, 1, 1_000_000_000, 1, "cfg"),
                frame_id="map",
                clock_id="sim",
                grid_origin_W=origin,
                voxel_m=pitch,
                anchors={},
                surfaces=(),
                objects=(),
                voxels=tuple(voxels),
                rays=(),
                dynamic_tracks=(),
                changed_bounds_W=(),
                coverage={},
            )
            snap_view = PlannerMapBridge(box).publish(snapshot)
            out_bin = Path(td) / "scan_planner_voxels.bin"
            write_voxel_block(out_bin, snap_view, (0.0, 0.0, 0.0))

            data = out_bin.read_bytes()
            hdr_sz = struct.calcsize("<4s64s4d3I")
            magic, _, ox, oy, oz, step, sx, sy, sz = struct.unpack_from("<4s64s4d3I", data, 0)
            self.assertEqual(magic, b"PLVX")
            n = sx * sy * sz
            inflated = np.frombuffer(data, dtype=np.int8, count=n, offset=hdr_sz + n).reshape(sx, sy, sz)
            self.assertTrue(set(np.unique(inflated).tolist()).issubset({-1, 0, 1}))

            def _ijk(pt):
                return tuple(int(np.floor((pt[d] - [ox, oy, oz][d]) / step)) for d in range(3))

            self.assertEqual(int(inflated[_ijk((1.0, 0.0, 0.0))]), 0)
            self.assertEqual(int(inflated[_ijk((2.0, 0.0, 0.0))]), 1)
            self.assertEqual(int(inflated[_ijk((4.0, 4.0, 0.0))]), -1)

    def test_publish_planner_slice_rate_limits_normal_keyframes_but_flushes_on_loop_or_ba(self):
        """验证常规关键帧增长受时间节流限制（避免 map_slice_revoked），而回环/BA 提交立即刷新切片。"""
        from embodied_navigation.localization_mapping.verified_map.types import (
            SnapshotKey,
            VerifiedMapSnapshot,
            VerifiedVoxelState,
        )
        from tests.unit.test_dynanav_kinematic_pedestrian import NODE_MODULE, _stub_ros_modules
        import importlib
        import sys

        def _vox_snap(end_offset: int, pose_rev: int) -> VerifiedMapSnapshot:
            return VerifiedMapSnapshot(
                key=SnapshotKey("m", "s", 0, end_offset, end_offset * 1_000_000_000, pose_rev, "c"),
                frame_id="map",
                clock_id="sim",
                grid_origin_W=(0.0, 0.0, 0.0),
                voxel_m=0.15,
                anchors={},
                surfaces=(),
                objects=(),
                voxels=(
                    VerifiedVoxelState((0, 0, 0), None, "candidate", "occupied", 1.2, 1, 0, 1, 1, 0, 1, ()),
                ),
                rays=(),
                dynamic_tracks=(),
                changed_bounds_W=(),
                coverage={},
            )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spool = root / "spool"
            spool.mkdir()
            mailbox = root / "run" / "interactive"
            mailbox.mkdir(parents=True)
            (mailbox / "observation.json").write_text(json.dumps({"run_id": "run"}))
            stubs = _stub_ros_modules()
            with mock.patch.dict(sys.modules, stubs):
                sys.modules.pop(NODE_MODULE, None)
                node_mod = importlib.import_module(NODE_MODULE)
                args = node_mod.parse_args([
                    "--spool", str(spool),
                    "--odometry-topic", "/odom",
                    "--namespace", "/dynanav/backend",
                    "--verified-map-dir", str(root / "vmap"),
                    "--map-id", "m",
                    "--session-id", "s",
                    "--planner-mailbox", str(mailbox),
                    "--planner-slice-interval-s", "15.0",
                ])
                cur = {"snap": _vox_snap(1, 0)}
                fake_map = SimpleNamespace(keyframes=[object()])
                fake_backend = SimpleNamespace(
                    config=BackendConfig(),
                    map=fake_map,
                    map_bridge=SimpleNamespace(
                        reference=lambda: cur["snap"],
                        evidence_view=SimpleNamespace(latest=lambda: cur["snap"]),
                        local_id=lambda ident: ident,
                    ),
                    T_world_odom=np.eye(4),
                    pose_health=None,
                    loop_count=0,
                    stats={"planar_ba_committed": 0},
                    last_error=None,
                    observability_stats=lambda: {},
                )
                node = node_mod.BackendNode(args, fake_backend)
                with mock.patch.object(node_mod.time, "monotonic", side_effect=[100.0, 102.0, 104.0, 106.0, 107.0]):
                    self.assertTrue(node.publish_planner_slice())
                    # 常规新增关键帧（同时递增 pose_revision）在 15 s 内被节流跳过。
                    fake_map.keyframes.append(object())
                    cur["snap"] = _vox_snap(2, 1)
                    self.assertFalse(node.publish_planner_slice())
                    # 回环提交后即使间隔很短也立即发布。
                    fake_backend.loop_count = 1
                    cur["snap"] = _vox_snap(3, 2)
                    self.assertTrue(node.publish_planner_slice())
                    # 再次普通新增关键帧继续受节流保护。
                    fake_map.keyframes.append(object())
                    cur["snap"] = _vox_snap(4, 3)
                    self.assertFalse(node.publish_planner_slice())
                    # Planar BA 提交立即发布。
                    fake_backend.stats["planar_ba_committed"] = 1
                    cur["snap"] = _vox_snap(5, 4)
                    self.assertTrue(node.publish_planner_slice())

    def test_dynanav_deepseek_agent_loop_generates_unified_candidates_and_dispatches_goto(self):
        """验证实时 DeepSeek 导航闭环可从统一切片生成 F* 候选、附带实测图像并派发 goto 直至完赛。"""
        import struct
        import threading
        import zlib
        from embodied_navigation.agent.adapters.dynanav_live_agent import run_dynanav_deepseek_navigation
        from embodied_navigation.agent.runtime import AssistantTurn, ToolCall, TurnUsage
        from embodied_navigation.common.runtime_io import atomic_write_json
        from embodied_navigation.localization_mapping.verified_map.types import (
            SnapshotKey,
            VerifiedMapSnapshot,
            VerifiedVoxelState,
        )

        def _tiny_png_bytes() -> bytes:
            raw = b"\x00\xff\x00\x00"
            def _chunk(tag: bytes, payload: bytes) -> bytes:
                return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
            return (
                b"\x89PNG\r\n\x1a\n"
                + _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
                + _chunk(b"IDAT", zlib.compress(raw))
                + _chunk(b"IEND", b"")
            )

        with tempfile.TemporaryDirectory() as td:
            run_root = Path(td) / "run_demo"
            capture_dir = run_root / "capture"
            mailbox = capture_dir / "interactive"
            frames_dir = capture_dir / "interactive_frames"
            mailbox.mkdir(parents=True)
            frames_dir.mkdir(parents=True)
            (frames_dir / "rgb_000001.png").write_bytes(_tiny_png_bytes())

            pitch = 0.15
            origin = (-2.0, -2.0, -1.0)
            iz_floor = int(round((-0.34 - origin[2]) / pitch - 0.5))
            voxels = [
                VerifiedVoxelState((ix, iy, iz_floor), None, "candidate", "occupied", 1.2, 1, 0, 1, 1, 0, 1, ())
                for ix in range(8, 58)
                for iy in range(4, 24)
            ]
            snapshot = VerifiedMapSnapshot(
                key=SnapshotKey("run_demo", "session_0", 0, 1, 1_000_000_000, 1, "cfg"),
                frame_id="map",
                clock_id="sim",
                grid_origin_W=origin,
                voxel_m=pitch,
                anchors={},
                surfaces=(),
                objects=(),
                voxels=tuple(voxels),
                rays=(),
                dynamic_tracks=(),
                changed_bounds_W=(),
                coverage={},
            )
            PlannerMapBridge(mailbox).publish(snapshot)

            def _write_obs(pos, action_epoch=0):
                atomic_write_json(
                    mailbox / "observation.json",
                    {
                        "run_id": "capture",
                        "frame_id": "map",
                        "child_frame_id": "go2_imu",
                        "pose_source": "backend_corrected",
                        "current_sim_s": 2.0,
                        "odom_stamp_s": 2.0,
                        "aligned_position_xyz_m": pos,
                        "aligned_yaw_rad": 0.0,
                        "pose": {"source": "backend_corrected", "position_xyz_m": pos, "yaw_rad": 0.0},
                        "action_epoch": action_epoch,
                    },
                )

            _write_obs([0.0, 0.0, 0.0], action_epoch=0)

            stop_responder = threading.Event()

            def _sim_responder():
                handled_seq = 0
                while not stop_responder.is_set():
                    req_file = mailbox / "request.json"
                    if req_file.is_file():
                        try:
                            req = json.loads(req_file.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            req = None
                        if isinstance(req, dict) and int(req.get("seq", 0)) > handled_seq:
                            handled_seq = int(req["seq"])
                            epoch = int(req.get("action_epoch", handled_seq))
                            if req.get("action") in ("goto", "waypoint") and "goal_xyz_m" in req:
                                goal = list(req["goal_xyz_m"])
                                with (mailbox / "receipts.jsonl").open("a", encoding="utf-8") as fh:
                                    fh.write(json.dumps({
                                        "run_id": "capture",
                                        "seq": handled_seq,
                                        "action_epoch": epoch,
                                        "event": "waypoint_accepted",
                                        "goal_xyz_m": goal,
                                    }) + "\n")
                                    fh.write(json.dumps({
                                        "run_id": "capture",
                                        "seq": handled_seq,
                                        "action_epoch": epoch,
                                        "event": "waypoint_reached",
                                        "goal_xyz_m": goal,
                                        "position_xyz_m": goal,
                                    }) + "\n")
                                _write_obs(goal, action_epoch=epoch)
                            elif req.get("action") == "cancel":
                                with (mailbox / "receipts.jsonl").open("a", encoding="utf-8") as fh:
                                    fh.write(json.dumps({
                                        "run_id": "capture",
                                        "seq": handled_seq,
                                        "action_epoch": epoch,
                                        "event": "cancel_accepted",
                                    }) + "\n")
                    stop_responder.wait(0.02)

            responder = threading.Thread(target=_sim_responder, daemon=True)
            responder.start()

            class _FakeClient:
                def __init__(self):
                    self.turn = 0
                    self.seen_images = 0

                def complete_turn(self, messages, tool_specs):
                    self.turn += 1
                    for msg in messages:
                        content = msg.get("content")
                        if isinstance(content, list):
                            self.seen_images += sum(
                                1 for part in content if isinstance(part, dict) and part.get("type") == "image_url"
                            )
                    if self.turn == 1:
                        return AssistantTurn(
                            tool_calls=(ToolCall("call-1", "navigate_to", {"target_id": "F1"}),),
                            usage=TurnUsage(100, 20),
                            provider_used="deepseek_official",
                            model_used="deepseek-flash",
                        )
                    return AssistantTurn(
                        tool_calls=(ToolCall("call-2", "finish_task", {"summary": "explored corridor"}),),
                        usage=TurnUsage(120, 15),
                        provider_used="deepseek_official",
                        model_used="deepseek-flash",
                    )

            fake_client = _FakeClient()
            try:
                summary = run_dynanav_deepseek_navigation(
                    run_dir=capture_dir,
                    task="沿走廊探索前向通道",
                    max_turns=6,
                    ready_timeout_s=5.0,
                    chat_client=fake_client,
                )
            finally:
                stop_responder.set()
                responder.join(timeout=1.0)

            self.assertTrue(summary["completed"])
            self.assertEqual(summary["map_source"], "verified_map_core")
            self.assertGreater(summary["est_travel_m"], 2.0)
            self.assertGreater(fake_client.seen_images, 0)
            self.assertTrue((run_root / "deepseek_agent_trace.jsonl").is_file())
            self.assertTrue((run_root / "deepseek_agent_summary.json").is_file())
