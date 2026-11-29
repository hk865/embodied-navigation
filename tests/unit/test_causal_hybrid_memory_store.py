"""Pure-CPU unit tests for causal memory ledger, 16-bit depth PNG, hybrid store, and occlusion eval."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon
from embodied_navigation.localization_mapping.semantic_mapping import (
    CandidateOcclusionInput,
    CausalDepthView,
    CausalMemoryLedger,
    CausalOcclusionScene,
    CausalVoxelRaycaster,
    HybridSceneStore,
    ImmutableObservation,
    InstanceObservationLink,
    OcclusionPairSample,
    ReasoningPrior,
    backproject_depth_16bit_to_points,
    check_occlusion_depth_reprojection,
    check_occlusion_mesh_first_hit,
    evaluate_occlusion_rerank_benchmark,
    load_depth_16bit_png,
    run_occlusion_eval,
    save_depth_16bit_png,
)
from embodied_navigation.perception.vision_tools import VisionDetection


def _se3(xyz: tuple[float, float, float], yaw_rad: float = 0.0) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    T = np.eye(4, dtype=np.float64)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    T[:3, 3] = list(xyz)
    return T


def _sample_box(center: tuple[float, float, float], extent: tuple[float, float, float], step: float = 0.06) -> np.ndarray:
    cx, cy, cz = center
    lx, ly, lz = extent
    xs = np.arange(-lx / 2, lx / 2 + 1e-6, step)
    ys = np.arange(-ly / 2, ly / 2 + 1e-6, step)
    zs = np.arange(-lz / 2, lz / 2 + 1e-6, step)
    pts = []
    yy, zz = np.meshgrid(ys, zs)
    for sgn in (-1.0, 1.0):
        pts.append(np.column_stack([np.full(yy.size, cx + sgn * lx / 2), cy + yy.ravel(), cz + zz.ravel()]))
    xx, zz = np.meshgrid(xs, zs)
    for sgn in (-1.0, 1.0):
        pts.append(np.column_stack([cx + xx.ravel(), np.full(xx.size, cy + sgn * ly / 2), cz + zz.ravel()]))
    xx, yy = np.meshgrid(xs, ys)
    for sgn in (-1.0, 1.0):
        pts.append(np.column_stack([cx + xx.ravel(), cy + yy.ravel(), np.full(xx.size, cz + sgn * lz / 2)]))
    return np.vstack(pts)


class _DummyQuat:
    def __init__(self, w: float = 1.0, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
        self.w, self.x, self.y, self.z = w, x, y, z


class _DummyAgentState:
    def __init__(self, pos: tuple[float, float, float], rot: _DummyQuat) -> None:
        self.position = np.asarray(pos, dtype=np.float32)
        self.rotation = rot


class _DummyAgent:
    def __init__(self) -> None:
        self.pos = (0.0, 0.0, 0.0)
        self.rot = _DummyQuat()

    def get_state(self) -> _DummyAgentState:
        return _DummyAgentState(self.pos, self.rot)


class _DummySim:
    def __init__(self) -> None:
        self.agents = [_DummyAgent()]
        self.rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
        self.depth = np.full((64, 64), 2.5, dtype=np.float32)
        self.depth[20:44, 24:40] = 1.6

    def get_sensor_observations(self) -> dict[str, np.ndarray]:
        return {"color_sensor": self.rgb, "depth_sensor": self.depth}


class _DummyVisionClient:
    def health(self) -> dict[str, object]:
        return {"ok": True, "backend": "sam3", "embed_model": "siglip-test-v1"}

    def embed_text(self, text: str) -> tuple[float, ...]:
        val = float((sum(ord(c) for c in text) % 7) + 1)
        return (val, 1.0, 0.5, 0.25)

    def embed_image(self, image: object) -> tuple[float, ...]:
        return (0.6, 0.8, 0.0, 0.0)

    def segment_text(self, image: object, prompts: list[str], **kwargs: object) -> list[VisionDetection]:
        mask = np.zeros((64, 64), dtype=bool)
        mask[20:44, 24:40] = True
        return [
            VisionDetection(
                label=str(prompts[0]),
                score=0.91,
                box_xyxy=(24.0, 20.0, 40.0, 44.0),
                mask=mask,
                embedding=(0.1, 0.9, 0.2, 0.0),
                backend="sam3",
            )
        ]


class TestCausalMemoryLedger(unittest.TestCase):
    def test_idempotent_replay_late_vision_loop_reprojection_and_zero_future_leak(self) -> None:
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("submap_A", 0, _se3((0.0, 0.0, 0.0), 0.0), published_ns=0, source="odom")

        T1_local = _se3((1.0, 0.0, 0.0), 0.0)
        T2_local = _se3((2.5, 1.0, 0.0), math.pi / 4.0)
        T3_local = _se3((4.0, 1.5, 0.0), math.pi / 2.0)

        obs1 = ImmutableObservation(
            observation_id="obs_1",
            timestamp_ns=100,
            frame_id="cam_front:1",
            submap_id="submap_A",
            rgb_ref="frames/obs_1_rgb.png",
            depth_16bit_png_ref="frames/obs_1_depth.png",
            extrinsic_ver="ext_v1",
            feature_model_ver="siglip_v1",
            lighting_anchor="daylight_01",
            T_submap_obs=T1_local,
            action_epoch=1,
        )
        obs2 = ImmutableObservation(
            observation_id="obs_2",
            timestamp_ns=200,
            frame_id="cam_front:2",
            submap_id="submap_A",
            rgb_ref="frames/obs_2_rgb.png",
            depth_16bit_png_ref="frames/obs_2_depth.png",
            T_submap_obs=T2_local,
            action_epoch=1,
        )
        obs3 = ImmutableObservation(
            observation_id="obs_3",
            timestamp_ns=300,
            frame_id="cam_front:3",
            submap_id="submap_A",
            rgb_ref="frames/obs_3_rgb.png",
            depth_16bit_png_ref="frames/obs_3_depth.png",
            T_submap_obs=T3_local,
            action_epoch=2,
        )

        # Duplicate injection must be strictly idempotent
        self.assertTrue(ledger.record_observation(obs1))
        self.assertFalse(ledger.record_observation(obs1))
        self.assertTrue(ledger.record_observation(obs2))
        self.assertTrue(ledger.record_observation(obs3))

        # Conflicting payload for an existing immutable observation_id must fail
        with self.assertRaises(ValueError):
            ledger.record_observation(
                ImmutableObservation(
                    observation_id="obs_1",
                    timestamp_ns=100,
                    frame_id="cam_front:1",
                    submap_id="submap_A",
                    rgb_ref="frames/DIFFERENT.png",
                )
            )

        # SE(3) rigid-invariant episodic trajectory chain (default args must be idempotent)
        edge12, added12 = ledger.record_trajectory_step_from_poses(
            from_observation_id="obs_1",
            to_observation_id="obs_2",
            T_world_from=T1_local,
            T_world_to=T2_local,
        )
        self.assertTrue(added12)
        _, dup12 = ledger.record_trajectory_step_from_poses(
            from_observation_id="obs_1",
            to_observation_id="obs_2",
            T_world_from=T1_local,
            T_world_to=T2_local,
        )
        self.assertFalse(dup12)
        self.assertEqual(len(ledger._trajectory_chain), 1)

        # Global rigid SE(3) transform G must leave relative odometry step unchanged
        G = _se3((10.0, -5.0, 3.25), 1.1)
        edge12_rot, _ = ledger.record_trajectory_step_from_poses(
            from_observation_id="obs_1",
            to_observation_id="obs_2",
            T_world_from=G @ T1_local,
            T_world_to=G @ T2_local,
            visit_order=99,
            edge_id="edge_check_invariance",
        )
        self.assertAlmostEqual(edge12.delta_x_m, edge12_rot.delta_x_m, places=8)
        self.assertAlmostEqual(edge12.delta_y_m, edge12_rot.delta_y_m, places=8)
        self.assertAlmostEqual(edge12.delta_z_m, edge12_rot.delta_z_m, places=8)
        self.assertAlmostEqual(edge12.delta_yaw_rad, edge12_rot.delta_yaw_rad, places=8)

        # Appearance vector indexed by observation_id (pure visual vector, zero world coords)
        app_key, app_added = ledger.attach_appearance_embedding(
            "obs_1",
            "cam_front:1",
            "siglip_v1",
            [3.0, 4.0, 0.0],
            produced_ns=120,
            crop_id="chair_crop_0",
            source_label="chair",
        )
        self.assertTrue(app_added)
        _, app_dup = ledger.attach_appearance_embedding(
            "obs_1",
            "cam_front:1",
            "siglip_v1",
            [3.0, 4.0, 0.0],
            produced_ns=120,
            crop_id="chair_crop_0",
            source_label="chair",
        )
        self.assertFalse(app_dup)
        vec_before = ledger.get_appearance_vector(app_key)
        np.testing.assert_allclose(vec_before, [0.6, 0.8, 0.0], atol=1e-7)

        # Mismatched frame_id for late vision arrival must be rejected
        with self.assertRaises(ValueError):
            ledger.attach_appearance_embedding(
                "obs_1", "cam_front:2", "siglip_v1", [1.0, 0.0, 0.0], produced_ns=150
            )

        # Late vision result for obs_1 arrives at learned_ns=350 (after obs_3!)
        late_link = InstanceObservationLink(
            link_id="lnk_1",
            instance_id="inst_chair_1",
            observation_id="obs_1",
            frame_id="cam_front:1",
            timestamp_ns=100,
            learned_ns=350,
            local_center_xyz=(1.5, 0.5, 0.0),
            local_extent_xyz=(0.6, 0.6, 0.8),
            label="chair",
            confidence=0.92,
            feature_model_ver="siglip_v1",
            appearance_key=app_key,
            action_epoch=1,
        )
        self.assertTrue(ledger.attach_instance_observation(late_link))
        self.assertFalse(ledger.attach_instance_observation(late_link))  # idempotent!

        # Reasoning prior anchored on obs_2, learned at 220
        prior = ReasoningPrior(
            prior_id="prior_1",
            timestamp_ns=200,
            learned_ns=220,
            observation_id="obs_2",
            submap_id="submap_A",
            prior_kind="room_hypothesis",
            label="dining_room",
            score=0.85,
            rationale="table with chairs visible",
            action_epoch=1,
        )
        self.assertTrue(ledger.record_reasoning_prior(prior))
        self.assertFalse(ledger.record_reasoning_prior(prior))

        # Causal prefix at as_of_ns=250: zero future leakage!
        # obs_3 (ts=300) and late_link (learned_ns=350) MUST NOT appear!
        p250 = ledger.query_prefix(as_of_ns=250)
        self.assertEqual([o["observation_id"] for o in p250["observations"]], ["obs_1", "obs_2"])
        self.assertEqual(p250["instances"], [])
        self.assertEqual(len(p250["reasoning_priors"]), 1)

        # Causal prefix at as_of_ns=400 (pre-loop revision 0):
        # obs_1 is at (1,0,0) + local (1.5,0.5,0) = (2.5, 0.5, 0.0)
        p400_rev0 = ledger.query_prefix(as_of_ns=400, pose_revision=0)
        self.assertEqual(len(p400_rev0["instances"]), 1)
        np.testing.assert_allclose(p400_rev0["instances"][0]["world_center_xyz"], [2.5, 0.5, 0.0], atol=1e-6)
        self.assertEqual(p400_rev0["instances"][0]["existence_interval_ns"], [100, 100])

        # Loop closure at published_ns=450 upgrades submap_A to pose_revision=1
        ledger.publish_submap_pose(
            "submap_A",
            1,
            _se3((2.0, -1.0, 0.5), math.pi / 2.0),
            published_ns=450,
            source="slam_loop",
        )
        # Re-check prefix at as_of_ns=400 -> still uses pose_revision=0 (zero future pose leak!)
        p400_still_rev0 = ledger.query_prefix(as_of_ns=400)
        np.testing.assert_allclose(p400_still_rev0["instances"][0]["world_center_xyz"], [2.5, 0.5, 0.0], atol=1e-6)

        # Full query after loop closure (as_of_ns=500) reprojects instance rigidly:
        # T_world_submap(rev=1) @ [2.5, 0.5, 0.0, 1] = [2.0 - 0.5, -1.0 + 2.5, 0.5] = [1.5, 1.5, 0.5]
        p500_rev1 = ledger.query_prefix(as_of_ns=500)
        np.testing.assert_allclose(p500_rev1["instances"][0]["world_center_xyz"], [1.5, 1.5, 0.5], atol=1e-6)
        self.assertEqual(p500_rev1["instances"][0]["pose_revisions"]["submap_A"], 1)

        # Appearance vector remained bit-for-bit identical across loop closure (zero recomputation!)
        self.assertEqual(ledger.get_appearance_vector(app_key), vec_before)

        # 3-condition negative existence invariant
        self.assertEqual(
            CausalMemoryLedger.evaluate_negative_existence(in_fov=True, occluded=False, within_range=True),
            "observed_empty_at_old_pose",
        )
        self.assertEqual(
            CausalMemoryLedger.evaluate_negative_existence(in_fov=True, occluded=True, within_range=True),
            "not_visible",
        )
        self.assertEqual(
            CausalMemoryLedger.evaluate_negative_existence(in_fov=False, occluded=False, within_range=True),
            "not_visible",
        )

        # Persistence roundtrip
        with tempfile.TemporaryDirectory() as td:
            saved = ledger.save(Path(td) / "causal_ledger.json")
            reloaded = CausalMemoryLedger.load(saved)
            self.assertEqual(reloaded.query_prefix(as_of_ns=500), p500_rev1)


class TestDepth16BitAndHabitatDaemon(unittest.TestCase):
    def test_depth_16bit_png_roundtrip_and_backprojection(self) -> None:
        depth = np.full((32, 48), 2.345, dtype=np.float32)
        depth[0, 0] = np.nan
        depth[0, 1] = 0.0
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "depth_16.png"
            meta = save_depth_16bit_png(p, depth, scale_m_per_unit=0.001)
            self.assertEqual(meta["encoding"], "uint16_mm")
            self.assertEqual(meta["valid_pixels"], 32 * 48 - 2)
            loaded = load_depth_16bit_png(p, scale_m_per_unit=0.001)
            self.assertEqual(loaded.shape, (32, 48))
            self.assertEqual(float(loaded[0, 0]), 0.0)
            self.assertAlmostEqual(float(loaded[10, 10]), 2.345, places=3)

            pts_w = backproject_depth_16bit_to_points(loaded, _se3((1.0, 0.0, 0.0), 0.0), stride=4)
            self.assertGreater(len(pts_w), 20)
            np.testing.assert_allclose(pts_w[:, 0], 1.0 + 2.345, atol=0.002)

    def test_habitat_daemon_saves_16bit_depth_and_causal_ledger(self) -> None:
        sim = _DummySim()
        vis = _DummyVisionClient()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "run_01"
            daemon = HabitatWorldDaemon(sim=sim, output_dir=out_dir, vision_client=vis)

            r1 = daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="chair")
            self.assertIsNotNone(r1["depth_path"])
            dp1 = Path(r1["depth_path"])
            self.assertTrue(dp1.is_file())
            loaded1 = load_depth_16bit_png(dp1, scale_m_per_unit=r1["depth_scale_m_per_unit"])
            self.assertAlmostEqual(float(loaded1[30, 30]), 1.6, places=3)
            t1_ns = daemon.causal_ledger._observations[r1["observation_id"]].timestamp_ns

            # Move slightly and stay in same region while running baseline vision:
            # must NOT fail on repeated region prior, and must bind detections to new pose!
            sim.agents[0].pos = (0.15, 0.0, 0.0)
            r1b = daemon.ingest_sensor_frame(force_keyframe=False, run_baseline_vision=True, active_target="chair")
            self.assertIsNotNone(r1b["observation_id"])
            self.assertNotEqual(r1b["observation_id"], r1["observation_id"])

            # Move far into a new zone -> submap discovery timestamp must NOT be 0 (zero future submap leak)
            sim.agents[0].pos = (6.0, 0.0, 0.0)
            r2 = daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
            self.assertIsNotNone(r2["depth_path"])
            r2_obs = daemon.causal_ledger._observations[r2["observation_id"]]
            if r2_obs.submap_id != daemon.causal_ledger._observations[r1["observation_id"]].submap_id:
                pref_t1 = daemon.causal_prefix_query(as_of_ns=t1_ns)
                self.assertNotIn(r2_obs.submap_id, pref_t1["submap_poses"])

            # Same-pose run_contrastive_vision reuses bound RGB+16-bit depth without mixing a new frame
            sim.rgb = np.full((64, 64, 3), 255, dtype=np.uint8)
            sim.agents[0].pos = (6.0, 0.0, 0.0)
            grounded_same, _ = daemon.run_contrastive_vision(["chair"], active_target="chair")
            self.assertEqual(len(grounded_same), 1)
            self.assertEqual(len(daemon.causal_ledger._observations), 3)

            # Moving pose before run_contrastive_vision mints a fresh pose-accurate observation
            sim.agents[0].pos = (6.3, 0.0, 0.0)
            grounded_moved, _ = daemon.run_contrastive_vision(["chair"], active_target="chair")
            self.assertEqual(len(grounded_moved), 1)
            self.assertEqual(len(daemon.causal_ledger._observations), 4)

            pref = daemon.causal_prefix_query()
            self.assertEqual(len(pref["observations"]), 4)
            self.assertEqual(len(pref["trajectory_chain"]), 3)
            self.assertGreaterEqual(len(pref["instances"]), 1)

            ledger_path = daemon.export_causal_ledger(out_dir / "causal_ledger.json")
            self.assertTrue(ledger_path.is_file())
            self.assertEqual(len(CausalMemoryLedger.load(ledger_path)._observations), 4)


class TestHybridStoreAndOcclusionEval(unittest.TestCase):
    def _build_synthetic_room_cloud(self) -> tuple[np.ndarray, list[str], list[str], dict[str, np.ndarray]]:
        g = np.arange(-2.5, 2.51, 0.10)
        xx, yy = np.meshgrid(g, g)
        floor = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])
        ceil = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, 2.8)])
        wx, wz = np.meshgrid(g, np.arange(0.15, 2.65, 0.10))
        wall = np.column_stack([wx.ravel(), np.full(wx.size, 2.5), wz.ravel()])
        # Dividing wall along x=0.0 separating left (-1.5) and right (+1.5)
        wy, wz2 = np.meshgrid(np.arange(-2.5, 2.51, 0.10), np.arange(0.15, 2.65, 0.10))
        mid_wall = np.column_stack([np.zeros(wy.size), wy.ravel(), wz2.ravel()])

        table = _sample_box((-1.2, 0.0, 0.44), (1.1, 0.8, 0.68), step=0.06)
        chair_behind = _sample_box((1.4, 0.0, 0.45), (0.55, 0.55, 0.75), step=0.06)

        pts = np.vstack([floor, ceil, wall, mid_wall, table, chair_behind])
        obs_ids = ["obs_0"] * len(pts)
        submap_ids = ["submap_0"] * len(pts)
        poses = {"obs_0": _se3((0.0, 0.0, 0.95), 0.0)}
        return pts, obs_ids, submap_ids, poses

    def test_hybrid_store_compression_support_skeleton_reprojection_and_roundtrip(self) -> None:
        pts, obs_ids, submap_ids, poses = self._build_synthetic_room_cloud()
        store = HybridSceneStore.build_from_point_observations(
            points_world=pts,
            observation_ids=obs_ids,
            submap_ids=submap_ids,
            obs_poses_world=poses,
            pose_revision=0,
        )
        stats = store.compression_stats()
        self.assertGreaterEqual(stats["planar_patches"], 3)
        self.assertGreater(stats["plane_compression_ratio"], 10.0)
        self.assertGreaterEqual(stats["object_meshes"], 2)
        self.assertGreaterEqual(stats["support_surfaces"], 2)
        self.assertGreaterEqual(stats["skeleton_edges"], 2)

        # Raycast from left side (-1.5, 0, 0.8) toward right side (+1.4, 0, 0.8) must hit dividing wall at x=0
        hit = store.raycast_first_hit((-1.5, 0.0, 0.8), (1.0, 0.0, 0.0), max_range_m=5.0)
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit["distance_m"], 1.5, delta=0.25)

        # Reproject after loop closure shift (+3.0, -1.0, +0.5)
        old_center = np.asarray(store.objects[0].center_world_xyz)
        moved = store.reproject_poses({"obs_0": _se3((3.0, -1.0, 1.45), 0.0)}, pose_revision=1)
        self.assertGreater(moved, 0)
        np.testing.assert_allclose(store.objects[0].center_world_xyz, old_center + [3.0, -1.0, 0.5], atol=1e-4)

        # Raycast in shifted world coordinates hits moved dividing wall
        hit_shifted = store.raycast_first_hit((1.5, -1.0, 1.3), (1.0, 0.0, 0.0), max_range_m=5.0)
        self.assertIsNotNone(hit_shifted)
        self.assertAlmostEqual(hit_shifted["distance_m"], 1.5, delta=0.25)

        with tempfile.TemporaryDirectory() as td:
            store.save(Path(td) / "hybrid")
            reloaded = HybridSceneStore.load(Path(td) / "hybrid")
            self.assertEqual(reloaded.pose_revision, 1)
            self.assertEqual(len(reloaded.planar_patches), len(store.planar_patches))
            self.assertEqual(len(reloaded.objects), len(store.objects))
            self.assertEqual(len(reloaded.support_surfaces), len(store.support_surfaces))

    def test_hybrid_store_attach_scene_graph_and_reproject_from_ledger(self) -> None:
        from embodied_navigation.localization_mapping.semantic_mapping import KeyframeSceneGraph

        pts, obs_ids, submap_ids, poses = self._build_synthetic_room_cloud()
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("submap_0", 0, _se3((0.0, 0.0, 0.0)), published_ns=0)
        ledger.record_observation(
            ImmutableObservation(
                observation_id="obs_0",
                timestamp_ns=100,
                frame_id="cam:0",
                submap_id="submap_0",
                T_submap_obs=poses["obs_0"],
            )
        )
        store = HybridSceneStore.build_from_point_observations(
            points_world=pts,
            observation_ids=obs_ids,
            submap_ids=submap_ids,
            obs_poses_world=poses,
            pose_revision=0,
        )
        sg = KeyframeSceneGraph()
        sg.add_keyframe("obs_0", poses["obs_0"], clearance_m=0.6)
        from embodied_navigation.localization_mapping.semantic_mapping import DoorwayEdge, StairEdge

        sg.doorways.append(DoorwayEdge("R1", "R2", [0.0, 0.0, 0.0], 0.7, ["obs_0"]))
        sg.stairs.append(StairEdge("st_1", "F0", "F1", ["obs_0"], [0.0, 0.0, 0.0], [1.0, 0.0, 3.0]))
        added = store.attach_scene_graph_skeleton(sg)
        self.assertEqual(added, 2)
        rels = {e.relation for e in store.skeleton_edges}
        self.assertIn("doorway_pass", rels)
        self.assertIn("stair_link", rels)

        # Loop closure on ledger upgrades submap_0 -> pose_revision=1
        old_c = np.asarray(store.objects[0].center_world_xyz)
        ledger.publish_submap_pose("submap_0", 1, _se3((2.0, 1.0, 0.0)), published_ns=200)
        moved = store.reproject_from_ledger(ledger, as_of_ns=250)
        self.assertGreater(moved, 0)
        self.assertEqual(store.pose_revision, 1)
        np.testing.assert_allclose(store.objects[0].center_world_xyz, old_c + [2.0, 1.0, 0.0], atol=1e-4)

    def test_build_hybrid_store_from_causal_ledger_16bit_png(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            depth = np.full((48, 48), 2.5, dtype=np.float32)
            d_path = root / "kf_0_depth.png"
            save_depth_16bit_png(d_path, depth, scale_m_per_unit=0.001)

            ledger = CausalMemoryLedger()
            ledger.publish_submap_pose("sm0", 0, _se3((0.0, 0.0, 0.0)), published_ns=0)
            ledger.record_observation(
                ImmutableObservation(
                    observation_id="kf_0",
                    timestamp_ns=100,
                    frame_id="cam:0",
                    submap_id="sm0",
                    depth_16bit_png_ref=str(d_path),
                    T_submap_obs=_se3((0.0, 0.0, 0.0)),
                )
            )
            hybrid = HybridSceneStore.build_from_causal_ledger(ledger, as_of_ns=150, stride=4)
            self.assertGreater(hybrid.raw_points_count, 50)
            self.assertGreaterEqual(len(hybrid.planar_patches), 1)

            # Verify pinhole_optical requires explicit T_body_cam_optical and applies it;
            # also verify Mapping[str, np.ndarray] lookup does not trigger ndarray truth-value error.
            with self.assertRaises(ValueError):
                HybridSceneStore.build_from_causal_ledger(ledger, as_of_ns=150, convention="pinhole_optical", stride=4)

            K_mat = np.array([[24.0, 0.0, 24.0], [0.0, 24.0, 24.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            T_bc_opt = np.array(
                [[0.0, 0.0, 1.0, 0.2], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.5], [0.0, 0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            hybrid_opt = HybridSceneStore.build_from_causal_ledger(
                ledger,
                as_of_ns=150,
                K={"kf_0": K_mat},
                T_body_cam_optical={"kf_0": T_bc_opt},
                convention="pinhole_optical",
                stride=4,
            )
            self.assertGreater(hybrid_opt.raw_points_count, 50)
            pts_opt = backproject_depth_16bit_to_points(
                load_depth_16bit_png(d_path),
                _se3((0.0, 0.0, 0.0)),
                K=K_mat,
                T_body_cam_optical=T_bc_opt,
                convention="pinhole_optical",
                stride=8,
            )
            np.testing.assert_allclose(pts_opt[:, 0], 2.7, atol=0.01)

    def test_two_sided_y_wall_and_pitched_anchor_so3_reprojection(self) -> None:
        # Two-sided Y=2.0 wall with explicit opposing +Y and -Y normals (50/50)
        wx, wz = np.meshgrid(np.arange(-2.0, 2.01, 0.10), np.arange(0.1, 2.51, 0.10))
        wall_pts = np.column_stack([wx.ravel(), np.full(wx.size, 2.0), wz.ravel()])
        wall_nrm = np.tile([0.0, 1.0, 0.0], (len(wall_pts), 1))
        wall_nrm[1::2] *= -1.0  # alternating opposite sides!

        # 30-deg yaw table anchored to a pitched+rolled observation pose (like stairs/ramp)
        ang = math.radians(30.0)
        c, s = math.cos(ang), math.sin(ang)
        R_tbl = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        tbl = _sample_box((0.0, 0.0, 0.45), (1.8, 0.7, 0.70), step=0.06) @ R_tbl.T
        tbl_nrm = np.zeros_like(tbl)
        tbl_nrm[:, 2] = 1.0

        # Pitched (20 deg) + rolled (15 deg) anchor pose
        pitch, roll = math.radians(20.0), math.radians(15.0)
        Ry = np.array([[math.cos(pitch), 0.0, math.sin(pitch)], [0.0, 1.0, 0.0], [-math.sin(pitch), 0.0, math.cos(pitch)]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(roll), -math.sin(roll)], [0.0, math.sin(roll), math.cos(roll)]])
        T_tilted = np.eye(4, dtype=np.float64)
        T_tilted[:3, :3] = Ry @ Rx
        T_tilted[:3, 3] = [0.0, -1.0, 1.0]

        pts = np.vstack([wall_pts, tbl])
        nrm = np.vstack([wall_nrm, tbl_nrm])
        store = HybridSceneStore.build_from_point_observations(
            points_world=pts,
            normals_world=nrm,
            observation_ids=["obs_tilt"] * len(pts),
            submap_ids=["sm0"] * len(pts),
            obs_poses_world={"obs_tilt": T_tilted},
        )
        # Y=const two-sided wall must NOT cancel out to zero area!
        y_walls = [p for p in store.planar_patches if p.plane_kind == "wall"]
        self.assertGreaterEqual(len(y_walls), 1)
        self.assertGreater(sum(p.area_m2 for p in y_walls), 5.0)

        # Reproject with additional 90 deg world yaw -> 3D OBB direction must rotate cleanly by +90 deg
        table_surfs = [sf for sf in store.support_surfaces if sf.surface_kind == "tabletop"]
        self.assertEqual(len(table_surfs), 1)
        dir_before = np.asarray(table_surfs[0].obb_dir_world, dtype=np.float64)
        Rz90 = _se3((0.0, 0.0, 0.0), math.pi / 2.0)
        store.reproject_poses({"obs_tilt": Rz90 @ T_tilted}, pose_revision=1)
        dir_after = np.asarray(table_surfs[0].obb_dir_world, dtype=np.float64)
        expected_dir = (Rz90[:3, :3] @ dir_before)
        np.testing.assert_allclose(dir_after, expected_dir, atol=1e-4)

        with tempfile.TemporaryDirectory() as td:
            json_path = store.save(Path(td) / "hybrid_so3")
            manifest = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertTrue(manifest["geometry_file"].startswith("hybrid_geometry_rev1_"))
            reloaded = HybridSceneStore.load(Path(td) / "hybrid_so3")
            reloaded_tbl = [sf for sf in reloaded.support_surfaces if sf.surface_kind == "tabletop"][0]
            np.testing.assert_allclose(reloaded_tbl.obb_dir_world, table_surfs[0].obb_dir_world, atol=1e-6)

    def test_doorway_wall_stays_open_and_oriented_support_surface(self) -> None:
        # Dividing wall at x=0 with doorway opening y in [-0.6, 0.6], z in [0, 2.0), lintel z in [2.0, 2.6]
        wy, wz = np.meshgrid(np.arange(-2.5, 2.51, 0.10), np.arange(0.15, 2.65, 0.10))
        mask_open = (np.abs(wy) < 0.60) & (wz < 2.0)
        wall = np.column_stack([np.zeros(int((~mask_open).sum())), wy[~mask_open], wz[~mask_open]])

        # 45-deg rotated narrow table (2.2m x 0.6m, top at z=0.82) + small box resting on its rotated end (bottom z=0.99)
        yaw = math.radians(45.0)
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        tbl_local = _sample_box((0.0, 0.0, 0.48), (2.2, 0.6, 0.68), step=0.06)
        tbl = tbl_local @ R.T + np.array([1.5, 1.5, 0.0])
        box_on_end = _sample_box((1.5 + 0.8 * c, 1.5 + 0.8 * s, 1.11), (0.28, 0.28, 0.24), step=0.05)

        pts = np.vstack([wall, tbl, box_on_end])
        store = HybridSceneStore.build_from_point_observations(
            points_world=pts,
            observation_ids=["obs_0"] * len(pts),
            submap_ids=["sm0"] * len(pts),
            obs_poses_world={"obs_0": _se3((0.0, 0.0, 0.95))},
        )
        # Ray straight through the doorway at (x=-1.5 -> +1.5, y=0.0, z=1.0) must NOT hit wall
        hit_door = store.raycast_first_hit((-1.5, 0.0, 1.0), (1.0, 0.0, 0.0), max_range_m=3.0)
        self.assertIsNone(hit_door)
        # Ray into solid left wall at y=-1.5, z=1.0 MUST hit wall at x=0
        hit_wall = store.raycast_first_hit((-1.5, -1.5, 1.0), (1.0, 0.0, 0.0), max_range_m=3.0)
        self.assertIsNotNone(hit_wall)
        self.assertAlmostEqual(hit_wall["distance_m"], 1.5, delta=0.25)

        # Verify rotated tabletop support links box_on_end
        table_surfs = [sf for sf in store.support_surfaces if sf.surface_kind == "tabletop"]
        self.assertEqual(len(table_surfs), 1)
        self.assertGreaterEqual(len(table_surfs[0].supported_object_ids), 1)

    def test_occlusion_comparison_dda_causal_prefix_and_hole_unknown(self) -> None:
        # 1. Diagonal 3D DDA corner tie-breaking:
        # Ray from (0.05,0.05,1.05) -> (2.05,2.05,1.05) crosses exact voxel corner at t_max_x==t_max_y;
        # an adjacent side voxel (1,0,1) at x=0.15,y=0.05 must NOT block diagonal, while (1,1,1) MUST block!
        dda_side = CausalVoxelRaycaster(np.array([[1.05, 0.95, 1.05]]), voxel_m=0.10)
        self.assertNotEqual(dda_side.check_visibility((0.05, 0.05, 1.05), (2.05, 2.05, 1.05)), "occluded")
        dda = CausalVoxelRaycaster(np.array([[1.05, 1.05, 1.05]]), voxel_m=0.10)
        self.assertEqual(dda.check_visibility((0.05, 0.05, 1.05), (2.05, 2.05, 1.05)), "occluded")

        # 2. depth_reproj checks:
        # (a) out-of-FOV target returns "unknown";
        # (b) distant historical camera (>0.35m from orig) must NOT project target as orig's line-of-sight!
        view_ahead = CausalDepthView(
            observation_id="obs_0",
            timestamp_ns=100,
            T_world_body=_se3((-1.5, 0.0, 0.0), 0.0),
            depth_m=np.full((48, 48), 5.0, dtype=np.float32),
        )
        self.assertEqual(
            check_occlusion_depth_reprojection((-1.5, 0.0, 0.88), (-1.5, 4.0, 0.88), [view_ahead]),
            "unknown",
        )
        self.assertEqual(
            check_occlusion_depth_reprojection((-2.5, 0.0, 0.88), (0.5, 0.0, 0.88), [view_ahead]),
            "unknown",
        )

        # 3. Full CausalOcclusionScene benchmark with positive + negative timestamp assertions:
        # Viewpoint at (-2.0, 0, 0.88), visible target at (-1.2, 0, 0.78) (dist=0.806m),
        # future wall at x=-1.6 (ts=999, hit_dist=0.403m < 0.806 - 0.30 = 0.506m) strictly BETWEEN them!
        pts_past, obs_ids, submap_ids, poses = self._build_synthetic_room_cloud()
        wy_f, wz_f = np.meshgrid(np.arange(-1.0, 1.01, 0.10), np.arange(0.1, 1.8, 0.10))
        pts_future = np.column_stack([np.full(wy_f.size, -1.6), wy_f.ravel(), wz_f.ravel()])
        pts_all = np.vstack([pts_past, pts_future])
        pt_ts = np.concatenate(
            [np.full(len(pts_past), 100, dtype=np.int64), np.full(len(pts_future), 999, dtype=np.int64)]
        )
        scene = CausalOcclusionScene(
            points_world=pts_all,
            point_timestamps_ns=pt_ts,
            observation_ids=tuple(obs_ids + ["obs_future"] * len(pts_future)),
            submap_ids=tuple(submap_ids + ["submap_0"] * len(pts_future)),
            obs_poses_world={**poses, "obs_future": _se3((0.0, 0.0, 0.95))},
            obs_timestamps_ns={"obs_0": 100, "obs_future": 999},
            causal_views=(
                CausalDepthView(
                    observation_id="obs_0",
                    timestamp_ns=100,
                    T_world_body=_se3((-2.0, 0.0, 0.0), 0.0),
                    depth_m=np.full((48, 48), 0.85, dtype=np.float32),
                ),
                CausalDepthView(
                    observation_id="obs_future",
                    timestamp_ns=999,
                    T_world_body=_se3((-2.0, 0.0, 0.0), 0.0),
                    depth_m=np.full((48, 48), 0.35, dtype=np.float32),
                ),
            ),
        )
        # Pre-wall query (t_q=200): future wall at x=-1.6 MUST NOT leak!
        samples_pre = [
            OcclusionPairSample(
                sample_id="q_pre",
                query_timestamp_ns=200,
                viewpoint_origin_w=(-2.0, 0.0, 0.88),
                gt_instance_id="table_near",
                candidates=(
                    CandidateOcclusionInput("c_occ", "chair_behind", (1.4, 0.0, 0.88), 0.95, False),
                    CandidateOcclusionInput("c_vis", "table_near", (-1.2, 0.0, 0.78), 0.80, True),
                ),
            )
        ]
        rep_pre = evaluate_occlusion_rerank_benchmark(samples_pre, causal_scene=scene)
        for mname in ("voxel_ray", "depth_reproj", "mesh_first_hit"):
            m = rep_pre["methods"][mname]
            self.assertEqual(m["visible_top1"], 1.0, msg=f"{mname} failed causal visible_top1")
            self.assertEqual(m["occluded_false_keep_rate"], 0.0, msg=f"{mname} leaked occluded")
            self.assertEqual(m["visible_false_kill_rate"], 0.0, msg=f"{mname} leaked future wall at t=200")
        self.assertLess(rep_pre["methods"]["mesh_first_hit"]["p95_latency_ms"], 50.0)

        # Post-wall query (t_q=1200): now future wall IS in causal prefix and MUST block c_vis!
        samples_post = [
            OcclusionPairSample(
                sample_id="q_post",
                query_timestamp_ns=1200,
                viewpoint_origin_w=(-2.0, 0.0, 0.88),
                gt_instance_id="table_near",
                candidates=(
                    CandidateOcclusionInput("c_occ", "chair_behind", (1.4, 0.0, 0.88), 0.95, False),
                    CandidateOcclusionInput("c_vis", "table_near", (-1.2, 0.0, 0.78), 0.80, True),
                ),
            )
        ]
        rep_post = evaluate_occlusion_rerank_benchmark(samples_post, causal_scene=scene)
        for mname in ("voxel_ray", "depth_reproj", "mesh_first_hit"):
            self.assertEqual(
                rep_post["methods"][mname]["visible_false_kill_rate"],
                1.0,
                msg=f"{mname} did not block when future wall entered prefix at t=1200",
            )

        # Mixed-timestamp invariant: point_timestamp=100 owned by future obs_timestamp=999
        # must NOT crash or leak at t_q=200, and MUST appear at t_q=1000.
        pt_ts_mixed = np.concatenate(
            [np.full(len(pts_past), 100, dtype=np.int64), np.full(len(pts_future), 100, dtype=np.int64)]
        )
        scene_mixed = CausalOcclusionScene(
            points_world=pts_all,
            point_timestamps_ns=pt_ts_mixed,
            observation_ids=scene.observation_ids,
            submap_ids=scene.submap_ids,
            obs_poses_world=scene.obs_poses_world,
            obs_timestamps_ns={"obs_0": 100, "obs_future": 999},
            causal_views=scene.causal_views,
        )
        rep_mixed_pre = evaluate_occlusion_rerank_benchmark(samples_pre, causal_scene=scene_mixed)
        self.assertEqual(rep_mixed_pre["methods"]["mesh_first_hit"]["visible_top1"], 1.0)
        self.assertEqual(rep_mixed_pre["methods"]["voxel_ray"]["visible_top1"], 1.0)
        rep_mixed_post = evaluate_occlusion_rerank_benchmark(samples_post, causal_scene=scene_mixed)
        self.assertEqual(rep_mixed_post["methods"]["mesh_first_hit"]["visible_false_kill_rate"], 1.0)
        self.assertEqual(rep_mixed_post["methods"]["voxel_ray"]["visible_false_kill_rate"], 1.0)

        # Fail-closed dataset timestamp check
        with tempfile.TemporaryDirectory() as td:
            from embodied_navigation.localization_mapping.semantic_mapping import load_occlusion_dataset

            bad_ds = Path(td) / "bad.json"
            bad_ds.write_text(
                json.dumps(
                    {
                        "points_world": [[0.0, 0.0, 0.0]],
                        "observation_ids": ["obs_0"],
                        "submap_ids": ["sm0"],
                        "obs_poses_world": {"obs_0": np.eye(4).tolist()},
                        "samples": [],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_occlusion_dataset(bad_ds)

        # Verify hole handling & smoke CLI helper
        hybrid_past = HybridSceneStore.build_from_point_observations(
            points_world=pts_past,
            observation_ids=obs_ids,
            submap_ids=submap_ids,
            obs_poses_world=poses,
        )
        self.assertEqual(check_occlusion_mesh_first_hit((0.0, 0.0, 1.5), (0.0, -8.0, 1.5), hybrid_past), "unknown")
        smoke_rep = run_occlusion_eval(smoke=True)
        self.assertEqual(smoke_rep["methods"]["mesh_first_hit"]["visible_top1"], 1.0)

    def test_minus_pi_yaw_roundtrip_and_zero_baseline_occlusion_gate(self) -> None:
        import math
        from embodied_navigation.localization_mapping.semantic_mapping.occlusion_eval import (
            MethodEvalMetrics,
            check_adr0005_mesh_occlusion_gate,
        )

        ledger = CausalMemoryLedger()
        T_from = np.eye(4, dtype=np.float64)
        T_to = np.eye(4, dtype=np.float64)
        T_to[0, 0], T_to[1, 1] = -1.0, -1.0
        T_to[0, 3] = 1.0
        ledger.record_observation(
            ImmutableObservation(
                observation_id="obs_a",
                timestamp_ns=100,
                frame_id="f1",
                submap_id="s0",
                T_submap_obs=T_from,
            )
        )
        ledger.record_observation(
            ImmutableObservation(
                observation_id="obs_b",
                timestamp_ns=200,
                frame_id="f2",
                submap_id="s0",
                T_submap_obs=T_to,
            )
        )
        edge, _ = ledger.record_trajectory_step_from_poses(
            from_observation_id="obs_a",
            to_observation_id="obs_b",
            T_world_from=T_from,
            T_world_to=T_to,
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ledger.json"
            ledger.save(p)
            reloaded = CausalMemoryLedger.load(p)
            reloaded_edge = reloaded._trajectory_chain[edge.edge_id]
            self.assertEqual(
                edge.to_dict()["delta_yaw_rad"],
                reloaded_edge.to_dict()["delta_yaw_rad"],
            )
            self.assertTrue(math.isclose(edge.delta_yaw_rad, reloaded_edge.delta_yaw_rad, abs_tol=1e-12))

        gate_same = check_adr0005_mesh_occlusion_gate(
            {
                "voxel_ray": MethodEvalMetrics("voxel_ray", 10, 20, 0.9, 0.5, 0.0, 0.1, 0.0, 0.1, 0.2),
                "depth_reproj": MethodEvalMetrics("depth_reproj", 10, 20, 0.9, 0.48, 0.0, 0.1, 0.0, 0.2, 0.3),
                "mesh_first_hit": MethodEvalMetrics("mesh_first_hit", 10, 20, 0.95, 0.50, 0.0113, 0.05, 0.02, 1.0, 5.0),
            }
        )
        self.assertEqual(gate_same["occluded_false_keep_rel_drop"], -1.0)
        self.assertFalse(gate_same["enable_mesh_rerank"])
        gate_zero = check_adr0005_mesh_occlusion_gate(
            {
                "voxel_ray": MethodEvalMetrics("voxel_ray", 10, 20, 0.9, 0.5, 0.0, 0.1, 0.0, 0.1, 0.2),
                "depth_reproj": MethodEvalMetrics("depth_reproj", 10, 20, 0.9, 0.48, 0.0, 0.1, 0.0, 0.2, 0.3),
                "mesh_first_hit": MethodEvalMetrics("mesh_first_hit", 10, 20, 0.95, 0.50, 0.0, 0.05, 0.02, 1.0, 5.0),
            }
        )
        self.assertEqual(gate_zero["occluded_false_keep_rel_drop"], 0.0)

    def test_hybrid_store_geometric_clusters_use_geom_prefix(self) -> None:
        pts, obs_ids, submap_ids, poses = self._build_synthetic_room_cloud()
        store = HybridSceneStore.build_from_point_observations(
            points_world=pts,
            observation_ids=obs_ids,
            submap_ids=submap_ids,
            obs_poses_world=poses,
            pose_revision=0,
        )
        self.assertGreaterEqual(len(store.objects), 1)
        for obj in store.objects:
            self.assertTrue(
                obj.object_id.startswith("geom_"),
                f"Expected geom_ prefix on HybridSceneStore object, got {obj.object_id!r}",
            )
            self.assertFalse(obj.object_id.startswith("obj_"))

    def test_ledger_bit_exact_roundtrip_high_dim_vector_and_yaw(self) -> None:
        from embodied_navigation.localization_mapping.semantic_mapping.causal_memory import (
            EpisodicTrajectoryEdge,
        )

        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("s0", 0, _se3((0.0, 0.0, 0.0)), published_ns=0)
        ledger.record_observation(
            ImmutableObservation(
                observation_id="obs_0",
                timestamp_ns=100,
                frame_id="f0",
                submap_id="s0",
                T_submap_obs=_se3((0.0, 0.0, 0.0)),
            )
        )
        ledger.record_observation(
            ImmutableObservation(
                observation_id="obs_1",
                timestamp_ns=200,
                frame_id="f1",
                submap_id="s0",
                T_submap_obs=_se3((1.0, 0.0, 0.0)),
            )
        )
        exact_yaw = -0.04094549743997589
        delta_T = _se3((1.0, 0.0, 0.0))
        ledger.append_trajectory_step(
            EpisodicTrajectoryEdge(
                edge_id="edge:obs_0->obs_1",
                from_observation_id="obs_0",
                to_observation_id="obs_1",
                visit_order=1,
                timestamp_ns=200,
                dt_ns=100,
                delta_x_m=1.0,
                delta_y_m=0.0,
                delta_z_m=0.0,
                delta_yaw_rad=exact_yaw,
                delta_T=delta_T,
                submap_id="s0",
            )
        )
        rng = np.random.default_rng(7)
        raw_vec = rng.normal(size=768).tolist()
        ledger.attach_appearance_embedding(
            "obs_0",
            "f0",
            "siglip-base-patch16-224",
            raw_vec,
            produced_ns=100,
            crop_id="det_00001",
            source_label="chair",
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ledger.json"
            ledger.save(path)
            reloaded = CausalMemoryLedger.load(path)
            self.assertEqual(ledger.to_dict(), reloaded.to_dict())
            self.assertEqual(
                reloaded._appearance_index["obs_0::det_00001"].crop_id,
                "det_00001",
            )


if __name__ == "__main__":
    unittest.main()
