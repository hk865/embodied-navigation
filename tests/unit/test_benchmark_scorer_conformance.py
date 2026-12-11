"""验证官方基准评分、公共场景调度和跨臂视觉缓存契约。"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from embodied_navigation.agent.adapters.habitat_benchmark_spec import HabitatBenchmarkSpec
from embodied_navigation.agent.adapters.habitat_multi_arm_pool import OfficialBenchmarkArmSpec, run_multi_arm_official_benchmark
from embodied_navigation.agent.adapters.scene_vision_cache import SceneVisionCache, SceneVisionProvider, vision_at_pose
from embodied_navigation.agent.contracts.benchmark import BenchmarkSpec, ExperimentHarness
from embodied_navigation.perception.vision_tools import VisionDetection
from tests.unit.habitat_benchmark_fixtures import FakeBenchmarkChat, FakeSceneSim, fake_subtask_report, make_episode
from world_transport_fixtures import InMemoryFake


class BenchmarkScorerConformance(unittest.TestCase):
    def test_dataset_instruction_and_score_are_separate(self):
        goal = {
            "object_category": "chair", "object_id": "private_id", "position": [5, 0, 2],
            "view_points": [{"agent_state": {"position": [3, 0, 2]}}],
        }
        row = {
            "scene_id": "00824-test.basis.glb", "episode_id": "one", "object_category": "chair",
            "start_position": [0, 0, 0], "start_rotation": [0, 0, 0, 1],
            "goals": [goal], "tasks": [["chair", "object", "private_id"]],
        }
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.json"
            source.write_text(json.dumps({
                "episodes": [row], "goals_by_category": {"00824-test.basis.glb_chair": [goal]},
            }))
            for name in ("objectnav_v2", "hm3d_ovon", "goat"):
                with self.subTest(name=name):
                    spec = HabitatBenchmarkSpec(name)
                    self.assertIsInstance(spec, BenchmarkSpec)
                    ep, = spec.load_episodes(source)
                    task, = spec.prompt_fragment(ep, max_steps=13)
                    self.assertEqual(task.max_steps, 13)
                    self.assertIn("chair", task.instruction)
                    self.assertNotIn("private_id", task.instruction)
                    report = {
                        "status": "ok", "subtasks": [fake_subtask_report(task.subtask_id, "chair")],
                        "observed_ingest_view_names": ["front"], "missing_ingest_view_names": [],
                        "incomplete_surround_frames": 0,
                    }
                    record = spec.scorer(ep, report, resolved_scene=ep.scene_id, run_config={},
                                         effective_episode_id="one", occurrence_index=1)
                    summary = spec.aggregate([record], total_target_episodes=2, parity_profile=None)
                    self.assertEqual(summary["episodes_total_requested"], 2)
                    self.assertEqual(summary["episodes_completed_ok"], 1)
                    self.assertEqual(summary["vp_geo_0_25m"]["sr"], 1.0)
                    self.assertEqual(summary["vp_geo_0_25m"]["spl"], 1.0)

    def test_global_lpt_and_host_release_on_receipt_failure(self):
        resident = set()
        started = []
        failures = []

        @contextmanager
        def acquire(job):
            scene, _ = job
            if scene == "bad":
                raise RuntimeError("load")
            resident.add(scene)
            try:
                yield scene
            finally:
                resident.remove(scene)

        def execute(scene, job):
            self.assertEqual(scene, job[0])
            self.assertIn(scene, resident)
            started.append(job)
            return job[1]

        def accept(job, result):
            self.assertEqual(result, job[1])
            if result == 5:
                raise RuntimeError("receipt")

        with self.assertRaisesRegex(RuntimeError, "receipt"):
            ExperimentHarness(1, 2).run(
                [[("a", 2), ("a", 9)], [("b", 5), ("b", 7)], [("bad", 10)]],
                estimate=lambda job: job[1], open_scene=acquire, execute=execute, accept=accept,
                reject=lambda job, exc, startup: failures.append((job, str(exc), startup)),
            )
        self.assertEqual(failures, [(("bad", 10), "load", True)])
        self.assertEqual(started, [("a", 9), ("b", 7), ("b", 5)])
        self.assertEqual(resident, set())

    def test_shared_vision_is_private_to_scene_model_pixels_prompts_and_options(self):
        class MaskVision(InMemoryFake):
            def segment_text(self, rgb, prompts, **options):
                super().segment_text(rgb, prompts, **options)
                return [VisionDetection(prompts[0], 1.0, (0, 0, 1, 1), mask=rgb[:, :, 0].copy())]

        cache = SceneVisionCache()
        raw = MaskVision()
        client = SceneVisionProvider(raw, cache, "scene", "")
        view = vision_at_pose(client, (0, 0, 0), 0)
        near = vision_at_pose(client, (0.01, 0, 0), math.radians(5))
        image = np.ones((4, 4, 3), dtype=np.uint8)
        with ThreadPoolExecutor(8) as pool:
            copies = list(pool.map(lambda _: view.segment_text(image, ["table"]), range(16)))
        self.assertEqual(raw.calls["segment_text"], 1)
        copies[0][0].mask[0, 0] = 9
        self.assertEqual(near.segment_text(image, ["table"])[0].mask[0, 0], 1)
        self.assertEqual(copies[1][0].mask[0, 0], 1)
        near.segment_text(image * 2, ["table"])
        near.segment_text(image, ["chair"])
        near.segment_text(image, ["table"], score_threshold=0.45)
        vision_at_pose(client, (1, 0, 0), 0).segment_text(image, ["table"])
        vision_at_pose(client, (0, 0, 0), math.pi / 2).segment_text(image, ["table"])
        other = SceneVisionProvider(raw, cache, "other_scene", "")
        vision_at_pose(other, (0, 0, 0), 0).segment_text(image, ["table"])
        self.assertEqual(raw.calls["segment_text"], 7)
        second = MaskVision()
        vision_at_pose(SceneVisionProvider(second, cache, "scene", ""), (0, 0, 0), 0).segment_text(image, ["table"])
        self.assertEqual(second.calls["segment_text"], 1)

    def test_vision_retries_failed_request(self):
        class FlakyVision(InMemoryFake):
            def segment_text(self, rgb, prompts, **options):
                result = super().segment_text(rgb, prompts, **options)
                self.last_error = "deadline" if self.calls["segment_text"] == 1 else None
                return result

        for endpoint, expected_calls in (("session_endpoint", 2), ("", 3)):
            with self.subTest(endpoint=endpoint):
                client = FlakyVision()
                view = vision_at_pose(SceneVisionProvider(client, SceneVisionCache(), "s", endpoint), (0, 0, 0), 0)
                for _ in range(3):
                    self.assertEqual(view.segment_text(np.zeros((3, 3, 3)), ["chair"]), [])
                self.assertEqual(client.calls["segment_text"], expected_calls)

    def test_multi_arm_lpt_switches_and_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / "00824-test.basis.glb"
            scene.touch()
            cfg = root / "cfg.json"
            cfg.write_text("{}")
            raw = InMemoryFake()
            order = []
            short = make_episode(benchmark="goat", scene_id=scene.name, scene_code="00824", episode_id="short")
            long = replace(short, episode_id="long", subtasks=(replace(short.subtasks[0], max_primitive_steps=900),))
            chat = FakeBenchmarkChat()

            def sim_factory(_scene):
                return FakeSceneSim

            def runner_factory(**kwargs):
                class Runner:
                    def run_sequential_episode(self, tasks, **options):
                        arm = next(p for p in Path(kwargs["output_dir"]).parts if p in {"cached", "other", "off"})
                        order.append((arm, tasks[0].max_primitive_steps, kwargs["stop_gate_mode"]))
                        client = vision_at_pose(kwargs["vision_client"], (0, 0, 0), 0)
                        feature = client.embed_image(np.zeros((4, 4, 3), dtype=np.uint8))
                        received_features.append(feature)
                        return {
                            "status": "ok",
                            "subtasks": [fake_subtask_report(st.subtask_id, st.target_category) for st in tasks],
                            "observed_ingest_view_names": ["front"],
                            "missing_ingest_view_names": [], "incomplete_surround_frames": 0,
                        }
                return Runner()

            received_features = []
            base = OfficialBenchmarkArmSpec(
                arm_id="cached", episodes=[short, long], scene_dataset_config=cfg, scene_root=root,
                output_dir=root / "cached", chat_client=chat, benchmark="goat",
                vision_client=raw, sim_factory_override=sim_factory, runner_factory_override=runner_factory,
            )
            other = replace(base, arm_id="other", output_dir=root / "other", stop_gate_mode="soft_confirm")
            off = replace(base, arm_id="off", output_dir=root / "off", share_vision_cache=False)
            result = run_multi_arm_official_benchmark([base, other, off], max_workers=1)
            self.assertEqual(order, [(arm, budget, "advisory") for budget in (900, 500)
                                     for arm in ("cached", "other", "off")])
            self.assertEqual(received_features, [(1.0, 0.0)] * 6)
            self.assertEqual(raw.calls["embed_image"], 3)
            self.assertEqual([record["episodes_completed_ok"] for record in result.values()], [2, 2, 2])
            self.assertEqual(result["cached"]["headline_metrics"], result["off"]["headline_metrics"])
