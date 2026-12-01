"""Regression coverage for causal ledger ingestion, persistence and prefix boundaries."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from embodied_navigation.localization_mapping.semantic_mapping.causal_memory import (
    CausalMemoryLedger,
    ImmutableObservation,
    InstanceObservationLink,
    ReasoningPrior,
    load_depth_16bit_png,
    save_depth_16bit_png,
)


class CausalLedgerProvenance(unittest.TestCase):
    def setUp(self):
        self.ledger = CausalMemoryLedger()
        self.obs = ImmutableObservation("a", 10, "cam_a", "s", depth_16bit_png_ref="d.png",
                                        metadata={"nested": [{"revision": 1}]})
        self.ledger.record_observation(self.obs)
        self.link = InstanceObservationLink(
            "link", "chair", "a", "cam_a", 10, 12, (0.12345678, 0., 0.), (1., 1., 1.),
            "chair", 0.987654321, "model",
        )

    def observation(self, key, timestamp):
        self.ledger.record_observation(replace(self.obs, observation_id=key, timestamp_ns=timestamp))

    def test_prefix_survives_external_mutation_and_future_evidence(self):
        self.ledger.attach_instance_observation(self.link)
        prefix = self.ledger.query_prefix(as_of_ns=12)
        self.obs.metadata["nested"][0]["revision"] = 999
        self.obs.T_submap_obs.setflags(write=True)
        self.obs.T_submap_obs[0, 3] = 999.
        self.assertEqual(self.ledger.resolve_observation_world_pose("a"), (None, None))
        self.assertIsNone(prefix["instances"][0]["world_center_xyz"])
        self.ledger.publish_submap_pose("s", 1, np.eye(4), published_ns=13)
        key, _ = self.ledger.attach_appearance_embedding("a", "cam_a", "model", [1, 0], produced_ns=14)
        with self.assertRaises(ValueError):
            self.ledger.attach_instance_observation(replace(self.link, link_id="late", appearance_key=key))
        self.assertIsNone(self.ledger.get_appearance_vector(key, as_of_ns=12))
        self.assertEqual(self.ledger.get_appearance_vector(key, as_of_ns=14), (1., 0.))
        self.assertIsNone(self.ledger.get_appearance_vector(key, as_of_ns=14, feature_model_ver="other"))
        with self.assertRaisesRegex(ValueError, "model version"):
            self.ledger.attach_instance_observation(replace(
                self.link, link_id="wrong_model", appearance_key=key, learned_ns=14, feature_model_ver="other"))
        self.assertEqual(prefix, self.ledger.query_prefix(as_of_ns=12))
        self.assertEqual(self.ledger.resolve_observation_world_pose("a", pose_revision=0), (None, None))

    def test_concurrent_retries_and_detached_record(self):
        obs = replace(self.obs, observation_id="retry")
        with ThreadPoolExecutor(max_workers=4) as workers:
            inserted = list(workers.map(self.ledger.record_observation, [obs] * 16))
        self.assertEqual(sum(inserted), 1)
        detached = self.ledger.get_observation("retry")
        detached.metadata["nested"].clear()
        self.assertEqual(self.ledger.get_observation("retry").metadata, obs.metadata)
        self.ledger.publish_submap_pose("s", 0, np.eye(4), published_ns=10)
        pose = self.ledger.resolve_submap_pose("s").T_world_submap
        pose.setflags(write=True)
        pose[0, 3] = 15
        self.assertEqual(self.ledger.resolve_submap_pose("s").T_world_submap[0, 3], 0)

    def test_prior_pose_dependency_and_legacy_precision(self):
        self.ledger.publish_submap_pose("s", 1, np.eye(4), published_ns=11)
        prior = ReasoningPrior("p", 10, 12, "a", "s", "target_clue", "chair",
                               0.123456789, map_revision=9, pose_revision=1)
        self.ledger.record_reasoning_prior(prior)
        self.assertFalse(self.ledger.query_prefix(pose_revision=0)["reasoning_priors"])
        self.assertEqual(self.ledger.query_prefix(pose_revision=1)["reasoning_priors"][0]["map_revision"], 9)
        with self.assertRaises(ValueError):
            self.ledger.record_reasoning_prior(replace(prior, learned_ns=10))
        self.ledger.attach_instance_observation(self.link)
        data = self.ledger.to_dict()
        copy = CausalMemoryLedger.from_dict(data)
        self.assertFalse(copy.record_reasoning_prior(prior))
        self.assertFalse(copy.attach_instance_observation(self.link))
        # Rows written by the old encoder retain their original precision contract.
        data["schema"] = "embodied_navigation.causal_memory_ledger.v1"
        old_prior = data["reasoning_priors"][0]
        old_prior.pop("float_precision")
        old_prior["score"] = round(prior.score, 6)
        old_link = data["instance_links"][0]
        old_link.pop("float_precision")
        old_link["confidence"] = round(self.link.confidence, 6)
        old_link["local_center_xyz"][0] = round(self.link.local_center_xyz[0], 6)
        legacy = CausalMemoryLedger.from_dict(data)
        self.assertFalse(legacy.record_reasoning_prior(prior))
        self.assertFalse(legacy.attach_instance_observation(self.link))
        with self.assertRaises(ValueError):
            legacy.attach_instance_observation(replace(self.link, confidence=0.8))

    def test_legacy_late_reference_sets_earliest_defensible_availability(self):
        self.ledger.attach_instance_observation(self.link)
        key, _ = self.ledger.attach_appearance_embedding("a", "cam_a", "model", [1, 0], produced_ns=30)
        data = self.ledger.to_dict()
        data["schema"] = "embodied_navigation.causal_memory_ledger.v1"
        data["instance_links"][0]["appearance_key"] = key
        migrated = CausalMemoryLedger.from_dict(data)
        self.assertFalse(migrated.query_prefix(as_of_ns=29)["instances"])
        history = migrated.query_prefix(as_of_ns=30)["instances"][0]["history"]
        self.assertEqual(history[0]["learned_ns"], 30)
        self.assertEqual(history[0]["appearance_key"], key)

    def test_segment_requires_nondecreasing_time_and_consecutive_order(self):
        for key, ts in [("b", 20), ("c", 30), ("d", 30), ("e", 40)]:
            self.observation(key, ts)

        def step(src, dst, **kwargs):
            return self.ledger.record_trajectory_step_from_poses(
                from_observation_id=src, to_observation_id=dst,
                T_world_from=np.eye(4), T_world_to=np.eye(4), **kwargs)

        step("a", "b")
        for src, dst in [("a", "c"), ("b", "a"), ("c", "e")]:
            with self.subTest(src=src, dst=dst), self.assertRaises(ValueError):
                step(src, dst)
        with self.assertRaises(ValueError):
            step("b", "c", visit_order=3)
        step("b", "c")
        same_tick, _ = step("c", "d")
        self.assertEqual(same_tick.dt_ns, 0)
        with self.assertRaises(ValueError):
            step("d", "c")
        with self.assertRaises(ValueError):
            step("d", "d")
        step("d", "e", segment_id="respawn")
        data = self.ledger.to_dict()
        data["trajectory_chain"][0]["delta_yaw_rad"] = 1.5
        replay = CausalMemoryLedger.from_dict(data)
        self.assertEqual(replay.query_prefix()["trajectory_chain"][0]["delta_yaw_rad"], 0.)

    def test_negative_evidence_and_current_instance_interval(self):
        self.ledger.publish_submap_pose("s", 0, np.eye(4), published_ns=0)
        self.ledger.attach_instance_observation(self.link)

        def add(key, ts, **kwargs):
            self.observation(key, ts)
            self.ledger.attach_instance_observation(replace(
                self.link, link_id=key, observation_id=key, timestamp_ns=ts, learned_ns=ts, **kwargs))
            return self.ledger.query_prefix()["instances"][0]

        empty = "observed_empty_at_old_pose"
        self.assertEqual(add("b", 20, existence_status=empty)["existence_status"], "not_visible")
        self.assertEqual(add("c", 30, existence_status=empty, in_fov=True, occluded=False,
                             within_range=True)["existence_status"], empty)
        moved = add("d", 40, local_center_xyz=(4., 0., 0.), confidence=0.4)
        self.assertEqual(moved["world_center_xyz"], [4., 0., 0.])
        self.assertEqual(moved["confidence"], 0.4)
        self.assertEqual(moved["existence_interval_ns"], [40, 40])
        moved_again = add("e", 50, local_center_xyz=(8., 0., 0.))
        self.assertEqual(moved_again["world_center_xyz"], [8., 0., 0.])
        new_version = add("f", 60, local_center_xyz=(8.1, 0., 0.), instance_version=2)
        self.assertEqual(new_version["world_center_xyz"], [8.1, 0., 0.])
        self.assertEqual(len(new_version["history"]), 6)

    def test_png_contract_and_decoded_extrema(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "depth.png"
            meta = save_depth_16bit_png(path, np.array([[0.0001, 1.2346, 70.0, np.nan]]))
            self.assertEqual((meta["underflow_pixels"], meta["overflow_pixels"], meta["valid_pixels"]), (1, 1, 1))
            self.assertAlmostEqual(meta["min_depth_m"], 1.235)
            np.testing.assert_allclose(load_depth_16bit_png(path), [[0, 1.235, 0, 0]], atol=1e-6)
            save_depth_16bit_png(path, np.array([[2.0]]), scale_m_per_unit=0.01)
            np.testing.assert_allclose(load_depth_16bit_png(path), [[2.0]])
            with self.assertRaises(ValueError):
                load_depth_16bit_png(path, scale_m_per_unit=0.001)
            for mode in ["L", "RGB"]:
                Image.new(mode, (2, 2)).save(path)
                with self.assertRaises(ValueError):
                    load_depth_16bit_png(path)
