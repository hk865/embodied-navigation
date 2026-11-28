"""Pure-CPU unit tests for 4D object segmentation, cross-frame tracking, and causal evolution."""

from __future__ import annotations

import math
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.semantic_mapping import (
    CausalMemoryLedger,
    FourDObservationInput,
    FourDObjectTracker,
    FourDTrackingConfig,
    StaticAnchorObservation,
    evaluate_free_ray_visibility,
    fit_articulated_model_with_heldout_gate,
    fit_person_segmented_skeleton,
    fit_rigid_body_model,
    fit_rigid_se3_kabsch,
    ray_aabb_slab_intersect,
    run_4d_benchmark_suite,
)
from embodied_navigation.perception.dynamic_track_estimator import (
    DynamicTrackIMMTracker,
    IMMTrackerConfig,
)


def _se3(xyz: tuple[float, float, float], yaw_rad: float = 0.0) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler("z", yaw_rad).as_matrix()
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


def _person_cloud(*, include_legs: bool = True) -> np.ndarray:
    rng = np.random.default_rng(42)
    chunks = [
        rng.uniform([-0.10, -0.10, 1.48], [0.10, 0.10, 1.72], size=(8, 3)),
        rng.uniform([-0.14, -0.20, 0.80], [0.14, 0.20, 1.42], size=(20, 3)),
    ]
    if include_legs:
        chunks.append(rng.uniform([-0.08, 0.04, 0.02], [0.08, 0.16, 0.65], size=(10, 3)))
        chunks.append(rng.uniform([-0.08, -0.16, 0.02], [0.08, -0.04, 0.65], size=(10, 3)))
    return np.vstack(chunks)


class TestFourDObjectTracking(unittest.TestCase):
    def test_observation_id_bridge_single_pose_revision_and_causal_prefix(self) -> None:
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("sm_a", 0, _se3((0.0, 0.0, 0.0), 0.0), published_ns=0, source="odom")
        ledger.publish_submap_pose("sm_a", 1, _se3((2.0, -1.0, 0.0), 0.0), published_ns=500, source="loop")

        tracker = FourDObjectTracker(ledger=ledger)
        tracker.step_observations(
            [
                FourDObservationInput(
                    observation_id="obs_100",
                    observation_time_ns=100,
                    system_learned_ns=120,
                    submap_id="sm_a",
                    label="chair",
                    local_center_xyz=(1.0, 0.5, 0.4),
                    extent_xyz=(0.6, 0.6, 0.8),
                    movable_class="movable_furniture",
                    track_id="trk_01",
                    appearance_vector=(1.0, 0.2, 0.0),
                )
            ],
            pose_revision=0,
        )
        # Future observation with delayed learned timestamp
        tracker.step_observations(
            [
                FourDObservationInput(
                    observation_id="obs_600",
                    observation_time_ns=600,
                    system_learned_ns=800,
                    submap_id="sm_a",
                    label="chair",
                    local_center_xyz=(1.1, 0.5, 0.4),
                    extent_xyz=(0.6, 0.6, 0.8),
                    movable_class="movable_furniture",
                    track_id="trk_01",
                    appearance_vector=(1.0, 0.2, 0.0),
                )
            ],
            pose_revision=1,
        )

        iid = tracker.resolve_instance_id_for_track("trk_01")
        self.assertIsNotNone(iid)
        self.assertEqual(tracker.resolve_instance_id_for_observation("obs_100"), iid)

        # Query at as_of_ns=110 (after obs_100 measured at 100, BEFORE system_learned_ns=120) -> zero leak
        q_before_learn = tracker.query_state(as_of_ns=110, pose_revision=0)
        self.assertEqual(len(q_before_learn["instances"]), 0)

        # Query at as_of_ns=400, rev=0 -> obs_100 visible under rev=0, obs_600 excluded
        q_rev0 = tracker.query_state(as_of_ns=400, pose_revision=0)
        self.assertEqual(len(q_rev0["instances"]), 1)
        snap0 = q_rev0["instances"][0]
        self.assertEqual(snap0.observation_ids, ("obs_100",))
        self.assertAlmostEqual(snap0.world_center_xyz[0], 1.0, places=5)

        # Query at as_of_ns=700 (before obs_600 system_learned_ns=800), rev=1 -> pose revised, obs_600 still excluded!
        q_rev1_pre800 = tracker.query_state(as_of_ns=700, pose_revision=1)
        snap1 = q_rev1_pre800["instances"][0]
        self.assertEqual(snap1.observation_ids, ("obs_100",))
        self.assertAlmostEqual(snap1.world_center_xyz[0], 3.0, places=5)
        self.assertAlmostEqual(snap1.world_center_xyz[1], -0.5, places=5)

        # Query at as_of_ns=800 -> obs_600 now learned and visible
        q_rev1_800 = tracker.query_state(as_of_ns=800, pose_revision=1)
        self.assertEqual(q_rev1_800["instances"][0].observation_ids, ("obs_100", "obs_600"))

    def test_stopped_pedestrian_never_merges_into_static_structure(self) -> None:
        tracker = FourDObjectTracker()
        app = (0.2, 0.8, 0.5)
        # Moving at t=1
        tracker.step_observations(
            [
                FourDObservationInput(
                    "o1", 100_000_000, "sm", "person", (1.0, 0.0, 0.85), (0.6, 0.6, 1.7),
                    movable_class="dynamic_agent", track_id="p1", appearance_vector=app, velocity_xyz_mps=(0.8, 0.0, 0.0),
                )
            ]
        )
        # Completely stopped (v=0) at t=2, 3, 4 even if upstream mislabels movable_class="static_structure"
        for k in (2, 3, 4):
            tracker.step_observations(
                [
                    FourDObservationInput(
                        f"o{k}", k * 100_000_000, "sm", "person", (1.8, 0.0, 0.85), (0.6, 0.6, 1.7),
                        movable_class="static_structure", track_id="p1", appearance_vector=app, velocity_xyz_mps=(0.0, 0.0, 0.0),
                    )
                ]
            )
        st = tracker.query_state(as_of_ns=400_000_000)
        ped = st["instances"][0]
        self.assertEqual(ped.movable_class, "dynamic_agent")
        self.assertEqual(ped.current_motion_evidence, "stationary")
        self.assertEqual(ped.last_existence_evidence, "present_measured")
        self.assertEqual(tracker.query_static_structure(as_of_ns=400_000_000), [])

    def test_15cm_loop_shift_stripped_via_static_anchors(self) -> None:
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("sm_0", 0, _se3((0.0, 0.0, 0.0)), published_ns=0)
        ledger.publish_submap_pose("sm_1", 0, _se3((0.0, 0.0, 0.0)), published_ns=0)
        tracker = FourDObjectTracker(ledger=ledger)

        anchors0 = [
            StaticAnchorObservation("a1", "o0", "sm_0", (0.0, 3.0, 1.0), 100),
            StaticAnchorObservation("a2", "o0", "sm_0", (3.0, 0.0, 1.0), 100),
            StaticAnchorObservation("a3", "o0", "sm_0", (-3.0, 0.0, 1.0), 100),
        ]
        tracker.step_observations(
            [
                FourDObservationInput("o0", 100, "sm_0", "sofa", (2.0, 1.0, 0.45), (1.8, 0.9, 0.8), movable_class="movable_furniture", track_id="s1"),
            ],
            static_anchors=anchors0,
            pose_revision=0,
        )
        shift = (0.15, -0.02, 0.0)
        anchors1 = [
            StaticAnchorObservation(a.anchor_id, "o1", "sm_1", (a.local_xyz[0] + shift[0], a.local_xyz[1] + shift[1], a.local_xyz[2]), 200)
            for a in anchors0
        ]
        res = tracker.step_observations(
            [
                FourDObservationInput("o1", 200, "sm_1", "sofa", (2.0 + shift[0], 1.0 + shift[1], 0.45), (1.8, 0.9, 0.8), movable_class="movable_furniture", track_id="s1"),
            ],
            static_anchors=anchors1,
            pose_revision=0,
        )
        self.assertAlmostEqual(res["background_shift"]["translation_xyz"][0], 0.15, places=4)
        snap = tracker.query_state(as_of_ns=200)["instances"][0]
        self.assertEqual(snap.current_motion_evidence, "stationary")

    def test_slab_ray_aabb_free_clearing_vs_foreground_occlusion_and_fov(self) -> None:
        origins = np.zeros((5, 3), dtype=np.float64)
        # 1. Rays pass cleanly through box at (3, 0, 0.5) to back wall at x=6 -> observed_empty_at_old_pose
        hits_clear = np.array([[6.0, -0.1, 0.5], [6.0, 0.0, 0.5], [6.0, 0.1, 0.5], [6.0, 0.0, 0.4], [6.0, 0.0, 0.6]])
        ev_clear = evaluate_free_ray_visibility(
            instance_id="i1", observation_id="r1", observation_time_ns=10, system_learned_ns=10, pose_revision=0,
            box_center_world=(3.0, 0.0, 0.5), box_extent_xyz=(0.6, 0.6, 0.8),
            ray_origins_world=origins, ray_hits_world=hits_clear,
        )
        self.assertEqual(ev_clear.outcome, "observed_empty_at_old_pose")
        self.assertGreaterEqual(ev_clear.clearing_rays, 3)

        # 2. Rays hit foreground occluder at x=1.5 BEFORE box at x=3.0 -> strictly not_visible
        hits_occ = np.array([[1.5, -0.05, 0.25], [1.5, 0.0, 0.25], [1.5, 0.05, 0.25], [1.5, 0.0, 0.20], [1.5, 0.0, 0.30]])
        ev_occ = evaluate_free_ray_visibility(
            instance_id="i1", observation_id="r2", observation_time_ns=20, system_learned_ns=20, pose_revision=0,
            box_center_world=(3.0, 0.0, 0.5), box_extent_xyz=(0.6, 0.6, 0.8),
            ray_origins_world=origins, ray_hits_world=hits_occ,
        )
        self.assertEqual(ev_occ.outcome, "not_visible")
        self.assertGreater(ev_occ.occluded_before_box_rays, 0)

        # 3. Rays hit front surface of box at x=2.72 -> present_measured
        hits_hit = np.array([[2.72, 0.0, 0.5]] * 5)
        ev_hit = evaluate_free_ray_visibility(
            instance_id="i1", observation_id="r3", observation_time_ns=30, system_learned_ns=30, pose_revision=0,
            box_center_world=(3.0, 0.0, 0.5), box_extent_xyz=(0.6, 0.6, 0.8),
            ray_origins_world=origins, ray_hits_world=hits_hit,
        )
        self.assertEqual(ev_hit.outcome, "present_measured")

        # 4. Out-of-FOV frustum check -> strictly not_visible even if stray rays supplied
        ev_fov = evaluate_free_ray_visibility(
            instance_id="i1", observation_id="r4", observation_time_ns=40, system_learned_ns=40, pose_revision=0,
            box_center_world=(-3.0, 0.0, 0.5), box_extent_xyz=(0.6, 0.6, 0.8),
            ray_origins_world=origins, ray_hits_world=hits_clear,
            frustum={"origin_world": (0.0, 0.0, 0.5), "forward_world": (1.0, 0.0, 0.0), "hfov_deg": 90.0, "max_range_m": 8.0},
        )
        self.assertFalse(ev_fov.in_fov)
        self.assertEqual(ev_fov.outcome, "not_visible")

        # Direct slab check sanity
        hm, te, tx = ray_aabb_slab_intersect(
            np.array([[0.0, 0.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]), np.array([2.0, -1.0, -1.0]), np.array([4.0, 1.0, 1.0])
        )
        self.assertTrue(bool(hm[0]))
        self.assertAlmostEqual(float(te[0]), 2.0, places=6)
        self.assertAlmostEqual(float(tx[0]), 4.0, places=6)

    def test_crossing_ambiguity_and_paired_identity_swap_causality(self) -> None:
        tracker = FourDObjectTracker()
        tracker.step_observations(
            [
                FourDObservationInput("o0", 100, "sm", "chair", (-0.5, 0.1, 0.4), (0.5, 0.5, 0.8), appearance_vector=(1.0, 0.0, 0.0)),
                FourDObservationInput("o0", 100, "sm", "chair", (0.5, -0.1, 0.4), (0.5, 0.5, 0.8), appearance_vector=(0.0, 1.0, 0.0)),
            ]
        )
        # Crossing step at t=200 with overlapping geometry and no appearance -> pending_ambiguity
        tracker.step_observations(
            [
                FourDObservationInput("o1", 200, "sm", "chair", (0.02, 0.0, 0.4), (0.5, 0.5, 0.8)),
                FourDObservationInput("o1", 200, "sm", "chair", (-0.02, 0.0, 0.4), (0.5, 0.5, 0.8)),
            ]
        )
        st_amb = tracker.query_state(as_of_ns=200)
        self.assertTrue(all(s.last_existence_evidence == "pending_ambiguity" for s in st_amb["instances"]))

        # Paired swap resolved later at system_learned_ns=350 for observation at t=300
        tracker.submit_delayed_disambiguation(
            provisional_instance_id="inst_0001",
            true_instance_id="inst_0002",
            observation_id="o2_a",
            observation_time_ns=300,
            system_learned_ns=350,
            appearance_vector=(0.0, 1.0, 0.0),
        )
        tracker.submit_delayed_disambiguation(
            provisional_instance_id="inst_0002",
            true_instance_id="inst_0001",
            observation_id="o2_b",
            observation_time_ns=300,
            system_learned_ns=350,
            appearance_vector=(1.0, 0.0, 0.0),
        )

        # Before system_learned_ns=350 -> still pending_ambiguity (zero future leak)
        st_pre = tracker.query_state(as_of_ns=320)
        self.assertTrue(all(s.last_existence_evidence == "pending_ambiguity" for s in st_pre["instances"]))

        # At system_learned_ns=350 -> both record identity_swapped symmetrically
        st_post = tracker.query_state(as_of_ns=350)
        by_id = {s.instance_id: s for s in st_post["instances"]}
        self.assertEqual(by_id["inst_0001"].last_existence_evidence, "identity_swapped")
        self.assertEqual(by_id["inst_0001"].swapped_with_instance_id, "inst_0002")
        self.assertEqual(by_id["inst_0002"].last_existence_evidence, "identity_swapped")
        self.assertEqual(by_id["inst_0002"].swapped_with_instance_id, "inst_0001")

    def test_kabsch_rigid_and_articulated_heldout_gates(self) -> None:
        src = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.2, 0.4, 1.0]])
        T_gt = _se3((1.5, -0.8, 0.3), math.radians(42.0))
        dst = src @ T_gt[:3, :3].T + T_gt[:3, 3]
        T_fit, rms = fit_rigid_se3_kabsch(src, dst)
        self.assertLess(rms, 1e-10)
        self.assertTrue(np.allclose(T_fit, T_gt, atol=1e-9))

        rigid_m = fit_rigid_body_model([0, 1_000_000_000], [_se3((0.0, 0.0, 0.0), 0.0), _se3((1.0, 0.0, 0.0), 0.4)])
        pred_2s = rigid_m.predict_pose(2_000_000_000)
        self.assertAlmostEqual(float(pred_2s[0, 3]), 2.0, places=5)

        # Revolute door -> promoted
        hinge = np.array([1.0, 2.0, 1.0])
        leaf = np.array([0.45, 0.0, 0.0])
        door_ts = [i * 200_000_000 for i in range(9)]
        door_ps = []
        for i in range(9):
            R = Rotation.from_euler("z", math.radians(8.5 * i)).as_matrix()
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = hinge + R @ leaf
            door_ps.append(T)
        rev = fit_articulated_model_with_heldout_gate(door_ts, door_ps)
        self.assertIsNotNone(rev)
        self.assertTrue(rev.promoted)
        self.assertEqual(rev.model_kind, "articulated_revolute")
        self.assertLess(rev.heldout_rmse_m, rev.rigid_heldout_rmse_m)

        # Stationary half-open door (<15 deg) -> rejected
        stat_ps = [_se3((1.0, 2.0, 1.0), math.radians(32.0 + 0.5 * math.sin(i))) for i in range(8)]
        stat_m = fit_articulated_model_with_heldout_gate(door_ts[:8], stat_ps)
        self.assertFalse(stat_m is not None and stat_m.promoted)

    def test_person_skeleton_gating_and_imm_bridge(self) -> None:
        full = _person_cloud(include_legs=True)
        partial = _person_cloud(include_legs=False)
        self.assertIsNone(fit_person_segmented_skeleton(full, observation_id="o", observation_time_ns=1))
        self.assertIsNone(
            fit_person_segmented_skeleton(
                partial,
                observation_id="o",
                observation_time_ns=1,
                config=FourDTrackingConfig(enable_articulated_person_skeleton=True),
            )
        )
        sk = fit_person_segmented_skeleton(
            full,
            observation_id="o",
            observation_time_ns=1,
            config=FourDTrackingConfig(enable_articulated_person_skeleton=True),
        )
        self.assertIsNotNone(sk)
        self.assertIn("left_leg", sk.segments)
        self.assertIn("pelvis", sk.joint_centers_world)

        # Bridge with Mainline 3 DynamicTrackIMMTracker -> DynamicOccupancyRecord -> FourDObjectTracker
        imm = DynamicTrackIMMTracker(IMMTrackerConfig(min_cluster_points=4))
        tracker = FourDObjectTracker()
        for step in range(4):
            t_s = 0.1 * (step + 1)
            pts = _person_cloud(include_legs=True)
            pts[:, 0] += 1.0 + 0.15 * step
            recs = imm.update_from_lidar(pts, t_s)
            tracker.ingest_dynamic_occupancy_records(
                recs,
                observation_id=f"lidar_{step}",
                submap_id="sm_dyn",
            )
        st = tracker.query_state(as_of_ns=500_000_000)
        self.assertEqual(len(st["instances"]), 1)
        self.assertEqual(st["instances"][0].movable_class, "dynamic_agent")
        self.assertEqual(len(st["instances"][0].track_ids), 1)

    def test_4d_benchmark_suite_and_thin_cli(self) -> None:
        report = run_4d_benchmark_suite()
        summary = report["summary"]
        self.assertGreaterEqual(summary["stale_revisit_relative_reduction"], 0.25)
        self.assertEqual(summary["false_deletion_rate"], 0.0)
        self.assertEqual(summary["loop_shift_false_moves"], 0)
        self.assertLess(summary["causal_total_id_switches"], summary["naive_total_id_switches"])
        self.assertGreater(summary["causal_mean_idf1"], summary["naive_mean_idf1"])
        self.assertTrue(summary["swinging_door_promoted"])
        self.assertTrue(summary["stationary_door_rejected"])
        self.assertTrue(summary["wobbling_cart_rejected"])

        cli_path = Path(__file__).resolve().parents[2] / "scripts" / "eval_4d_object_tracking.py"
        self.assertLess(len(cli_path.read_text(encoding="utf-8").splitlines()), 300)

    def test_scene_deltas_and_background_shifted_ray_clearing_causality(self) -> None:
        tracker = FourDObjectTracker()
        anchors0 = [
            StaticAnchorObservation("w1", "o0", "sm", (0.0, 4.0, 1.0), 100),
            StaticAnchorObservation("w2", "o0", "sm", (4.0, 0.0, 1.0), 100),
        ]
        tracker.step_observations(
            [
                FourDObservationInput("o0", 100, "sm", "chair", (3.0, 0.0, 0.45), (0.5, 0.5, 0.7), movable_class="movable_furniture", confidence=0.90),
            ],
            static_anchors=anchors0,
            step_time_ns=100,
        )
        # At t=200, 15cm shift in +Y, and chair is gone so shifted free rays clear (3.0, 0.15, 0.45)
        anchors1 = [
            StaticAnchorObservation(a.anchor_id, "o1", "sm", (a.local_xyz[0], a.local_xyz[1] + 0.15, a.local_xyz[2]), 200)
            for a in anchors0
        ]
        origins = np.tile(np.array([[0.0, 0.15, 0.45]]), (5, 1))
        hits = np.array([[6.0, 0.15 + dy, 0.45] for dy in (-0.10, -0.05, 0.0, 0.05, 0.10)])
        tracker.step_observations(
            [],
            static_anchors=anchors1,
            free_ray_origins_w=origins,
            free_ray_hits_w=hits,
            step_time_ns=200,
        )
        st_pre = tracker.query_state(as_of_ns=150)
        self.assertEqual(st_pre["instances"][0].last_existence_evidence, "present_measured")
        self.assertAlmostEqual(st_pre["instances"][0].confidence, 0.90, places=5)

        st_post = tracker.query_state(as_of_ns=200)
        self.assertEqual(st_post["instances"][0].last_existence_evidence, "observed_empty_at_old_pose")
        self.assertLess(st_post["instances"][0].confidence, 0.5)
        deltas = tracker.to_scene_deltas(as_of_ns=200)
        self.assertEqual(len(deltas), 1)
        self.assertEqual(deltas[0]["delta_kind"], "target_stale")

    def test_prismatic_ref_consistency_and_3frame_cumulative_bg_shift(self) -> None:
        # 1. Prismatic T_world_ref must use denoised T_ref (not noisy frame 0 T0)
        rng = np.random.default_rng(11)
        ts = [(i + 1) * 200_000_000 for i in range(8)]
        poses = []
        for i in range(8):
            T = np.eye(4)
            if i == 0:
                # Deliberately perturb frame 0 off-axis by 0.04 m
                T[:3, 3] = np.array([1.0 + 0.04, 0.0, 0.6 - 0.03])
            else:
                T[:3, 3] = np.array([1.0, 0.08 * i, 0.6]) + (rng.normal(0.0, 0.002, size=3) if i < 5 else 0.0)
            poses.append(T)
        pri = fit_articulated_model_with_heldout_gate(ts, poses, extent_xyz=(0.6, 0.5, 0.25))
        self.assertIsNotNone(pri)
        self.assertTrue(pri.promoted)
        # Published T_world_ref must match the denoised anchor used for heldout_rmse_m (not noisy frame-0 T0)
        self.assertGreater(float(np.linalg.norm(pri.T_world_ref[:3, 3] - poses[0][:3, 3])), 0.02)
        held_preds = [pri.predict_pose(t) for t in ts[5:]]
        errs = [float(np.linalg.norm(hp[:3, 3] - gp[:3, 3])) for hp, gp in zip(held_preds, poses[5:])]
        self.assertLess(max(errs), 0.03)

        # 2. 3-frame cumulative bg shift 0 -> 0.30 -> 0.30 m: incremental delta_bg = 0 at frame 3
        tracker = FourDObjectTracker()
        a0 = [
            StaticAnchorObservation("a1", "f0", "sm", (0.0, 4.0, 1.0), 100),
            StaticAnchorObservation("a2", "f0", "sm", (4.0, 0.0, 1.0), 100),
        ]
        tracker.step_observations(
            [FourDObservationInput("f0", 100, "sm", "chair", (2.0, 0.0, 0.45), (0.6, 0.6, 0.8), movable_class="movable_furniture", track_id="c1")],
            static_anchors=a0, step_time_ns=100,
        )
        # Frame 1: +0.30 m room shift
        a1 = [StaticAnchorObservation(a.anchor_id, "f1", "sm", (a.local_xyz[0] + 0.30, a.local_xyz[1], a.local_xyz[2]), 200) for a in a0]
        tracker.step_observations(
            [FourDObservationInput("f1", 200, "sm", "chair", (2.30, 0.0, 0.45), (0.6, 0.6, 0.8), movable_class="movable_furniture", track_id="c1")],
            static_anchors=a1, step_time_ns=200,
        )
        # Frame 2: still +0.30 m room shift (incremental shift = 0.0, must NOT compute -0.30 m!)
        a2 = [StaticAnchorObservation(a.anchor_id, "f2", "sm", (a.local_xyz[0] + 0.30, a.local_xyz[1], a.local_xyz[2]), 300) for a in a0]
        tracker.step_observations(
            [FourDObservationInput("f2", 300, "sm", "chair", (2.30, 0.0, 0.45), (0.6, 0.6, 0.8), movable_class="movable_furniture", track_id="c1")],
            static_anchors=a2, step_time_ns=300,
        )
        snap = tracker.query_state(as_of_ns=300)["instances"][0]
        self.assertEqual(snap.current_motion_evidence, "stationary")

        # Frame 3: still +0.30 m, chair disappears and rays pass through (2.30, 0, 0.45) -> must NOT double-shift to 2.60!
        origins = np.array([[0.0, 0.0, 0.45]] * 4)
        hits = np.array([[5.0, dy, 0.45] for dy in (-0.06, -0.02, 0.02, 0.06)])
        res3 = tracker.step_observations([], static_anchors=a2, free_ray_origins_w=origins, free_ray_hits_w=hits, step_time_ns=400)
        self.assertEqual(res3["ray_evidences"][0]["outcome"], "observed_empty_at_old_pose")

        # Without static anchors, 0 -> 0.30 m (> 0.22 m) MUST trigger moving
        no_anchor_tracker = FourDObjectTracker()
        no_anchor_tracker.step_observations(
            [FourDObservationInput("f0", 100, "sm", "chair", (2.0, 0.0, 0.45), (0.6, 0.6, 0.8), movable_class="movable_furniture", track_id="c1")],
            step_time_ns=100,
        )
        no_anchor_tracker.step_observations(
            [FourDObservationInput("f1", 200, "sm", "chair", (2.30, 0.0, 0.45), (0.6, 0.6, 0.8), movable_class="movable_furniture", track_id="c1")],
            step_time_ns=200,
        )
        self.assertEqual(no_anchor_tracker.query_state(as_of_ns=200)["instances"][0].current_motion_evidence, "moving")

    def test_causal_deferral_anchor_learned_ns_and_disambiguation_appearance_gate(self) -> None:
        tracker = FourDObjectTracker()
        # Future-learned obs (obs_t=100, system_learned_ns=500) passed at step_time_ns=100 must be deferred
        res = tracker.step_observations(
            [FourDObservationInput("obs_fut", 100, "sm", "chair", (1.0, 0.0, 0.4), (0.5, 0.5, 0.8), system_learned_ns=500, appearance_vector=(1.0, 0.0))],
            step_time_ns=100,
        )
        self.assertEqual(res["deferred_observations"], 1)
        self.assertEqual(len(tracker.query_state(as_of_ns=300)["instances"]), 0)
        # Materializes at system_learned_ns=500
        self.assertEqual(len(tracker.query_state(as_of_ns=500)["instances"]), 1)

        # Future-learned static anchor (system_learned_ns=900) must not leak at as_of_ns=600
        tracker.register_static_anchor(StaticAnchorObservation("anc_fut", "obs_anc0", "sm", (1.0, 2.0, 0.0), 100, system_learned_ns=900))
        bg_600 = tracker.estimate_background_shift(
            [StaticAnchorObservation("anc_fut", "obs_anc1", "sm", (1.5, 2.0, 0.0), 600, system_learned_ns=600)],
            as_of_ns=600,
        )
        self.assertFalse(bg_600.is_valid)

        # Mismatched appearance disambiguation swap must raise ValueError
        t2 = FourDObjectTracker()
        t2.step_observations(
            [
                FourDObservationInput("o0", 100, "sm", "chair", (-0.4, 0.0, 0.4), (0.5, 0.5, 0.8), appearance_vector=(1.0, 0.0, 0.0)),
                FourDObservationInput("o0", 100, "sm", "chair", (0.4, 0.0, 0.4), (0.5, 0.5, 0.8), appearance_vector=(0.0, 1.0, 0.0)),
            ],
            step_time_ns=100,
        )
        self.assertEqual(t2.resolve_instances_for_observation("o0"), ("inst_0001", "inst_0002"))
        with self.assertRaises(ValueError):
            t2.submit_delayed_disambiguation(
                provisional_instance_id="inst_0001",
                true_instance_id="inst_0002",
                observation_id="o_bad",
                observation_time_ns=200,
                system_learned_ns=250,
                appearance_vector=(1.0, 0.0, 0.0),
            )

    def test_rotated_obb_slab_ray_check_and_occlusion_clock_and_ray_hit_recovery(self) -> None:
        # 0.9 x 0.1 x 2.0 door rotated 90 deg around Z -> core Y span is [-0.315, +0.315]
        R_90 = Rotation.from_euler("z", math.pi * 0.5).as_matrix()
        origins = np.array([[0.0, 0.25, 1.0]] * 4)
        # Ray along +X at y=0.25 pierces the rotated door core ([-0.315, +0.315])!
        hits_pass = np.array([[5.0, 0.25 + dz * 0.01, 1.0 + dz * 0.05] for dz in (-1, 0, 1, 2)])
        ev_rot = evaluate_free_ray_visibility(
            instance_id="door", observation_id="r1", observation_time_ns=10, system_learned_ns=10, pose_revision=0,
            box_center_world=(2.0, 0.0, 1.0), box_extent_xyz=(0.9, 0.1, 2.0),
            ray_origins_world=origins, ray_hits_world=hits_pass,
            box_rotation_world=R_90,
        )
        self.assertEqual(ev_rot.outcome, "observed_empty_at_old_pose")
        # Without rotation (unrotated 0.9 x 0.1), y=0.32 would MISS the 0.1 m Y-thickness completely -> not_visible!
        ev_unrot = evaluate_free_ray_visibility(
            instance_id="door", observation_id="r1", observation_time_ns=10, system_learned_ns=10, pose_revision=0,
            box_center_world=(2.0, 0.0, 1.0), box_extent_xyz=(0.9, 0.1, 2.0),
            ray_origins_world=origins, ray_hits_world=hits_pass,
            box_rotation_world=None,
        )
        self.assertEqual(ev_unrot.outcome, "not_visible")

        # Occlusion clock must NOT reset on occluded_predicted, and ray hit recovers present_measured
        tracker = FourDObjectTracker(config=FourDTrackingConfig(max_occlusion_gap_s=1.0))
        tracker.step_observations(
            [FourDObservationInput("o0", 1_000_000_000, "sm", "person", (2.0, 0.0, 0.85), (0.6, 0.6, 1.7), movable_class="dynamic_agent", velocity_xyz_mps=(1.0, 0.0, 0.0))],
            step_time_ns=1_000_000_000,
        )
        # Step with empty IMM records at state_time_s=1.5 -> occluded_predicted, last_measured_time_ns stays 1.0s
        tracker.ingest_dynamic_occupancy_records([], observation_id="imm_1", submap_id="sm", state_time_s=1.5)
        st_occ = tracker.query_state(as_of_ns=1_500_000_000)["instances"][0]
        self.assertEqual(st_occ.last_measured_time_ns, 1_000_000_000)
        self.assertEqual(st_occ.current_motion_evidence, "occluded_predicted")
        self.assertEqual(st_occ.last_existence_evidence, "not_visible")

        # Past max_occlusion_gap_s (at 2.5s > 1.0 + 1.0s) -> no longer stuck in occluded_predicted
        tracker.ingest_dynamic_occupancy_records([], observation_id="imm_2", submap_id="sm", state_time_s=2.5)
        st_expired = tracker.query_state(as_of_ns=2_500_000_000)["instances"][0]
        self.assertEqual(st_expired.last_measured_time_ns, 1_000_000_000)
        self.assertEqual(st_expired.current_motion_evidence, "unknown")

        # Ray hit confirming object at old pose recovers last_existence_evidence -> present_measured
        tracker.step_observations(
            [],
            free_ray_origins_w=np.array([[0.0, 0.0, 0.85]] * 3),
            free_ray_hits_w=np.array([[1.72, 0.0, 0.85]] * 3),
            step_time_ns=2_600_000_000,
        )
        st_hit = tracker.query_state(as_of_ns=2_600_000_000)["instances"][0]
        self.assertEqual(st_hit.last_existence_evidence, "present_measured")

    def test_deferred_flush_splits_obs_time_mixed_batch_tstep_and_furniture_occlusion_timeout(self) -> None:
        # 1. Two deferred observations of same chair (obs_t=100, 200) with same system_learned_ns=500 -> single instance
        t_def = FourDObjectTracker()
        t_def.step_observations(
            [FourDObservationInput("o100", 100, "sm", "chair", (1.0, 0.0, 0.4), (0.5, 0.5, 0.8), system_learned_ns=500, track_id="c1")],
            step_time_ns=100,
        )
        t_def.step_observations(
            [FourDObservationInput("o200", 200, "sm", "chair", (1.05, 0.0, 0.4), (0.5, 0.5, 0.8), system_learned_ns=500, track_id="c1")],
            step_time_ns=200,
        )
        st_500 = t_def.query_state(as_of_ns=500)
        self.assertEqual(len(st_500["instances"]), 1)
        self.assertEqual(st_500["instances"][0].observation_ids, ("o100", "o200"))

        # 2. Mixed batch with step_time_ns=None uses max(observation_time_ns)=100, deferring sys_t=500
        t_mix = FourDObjectTracker()
        res_mix = t_mix.step_observations(
            [
                FourDObservationInput("o_now", 100, "sm", "chair", (1.0, 0.0, 0.4), (0.5, 0.5, 0.8), system_learned_ns=100),
                FourDObservationInput("o_lat", 100, "sm", "table", (3.0, 0.0, 0.4), (1.0, 0.8, 0.8), system_learned_ns=500),
            ],
        )
        self.assertEqual(res_mix["step_time_ns"], 100)
        self.assertEqual(res_mix["deferred_observations"], 1)
        st_200 = t_mix.query_state(as_of_ns=200)
        self.assertEqual([s.label for s in st_200["instances"]], ["chair"])
        st_500m = t_mix.query_state(as_of_ns=500)
        self.assertEqual([s.label for s in st_500m["instances"]], ["chair", "table"])

        # 3. Non-dynamic_agent moving furniture in occluded_predicted must time out to unknown
        t_furn = FourDObjectTracker(config=FourDTrackingConfig(max_occlusion_gap_s=1.0))
        t_furn.step_observations(
            [FourDObservationInput("f0", 1_000_000_000, "sm", "chair", (2.0, 0.0, 0.4), (0.5, 0.5, 0.8), movable_class="movable_furniture", velocity_xyz_mps=(0.5, 0.0, 0.0))],
            step_time_ns=1_000_000_000,
        )
        t_furn.step_observations([], step_time_ns=1_500_000_000)
        self.assertEqual(t_furn.query_state(as_of_ns=1_500_000_000)["instances"][0].current_motion_evidence, "occluded_predicted")
        t_furn.step_observations([], step_time_ns=2_500_000_000)
        self.assertEqual(t_furn.query_state(as_of_ns=2_500_000_000)["instances"][0].current_motion_evidence, "unknown")


if __name__ == "__main__":
    unittest.main()
