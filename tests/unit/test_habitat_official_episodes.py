from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np

from embodied_navigation.agent.adapters.habitat_official_episodes import (
    evaluate_official_viewpoints_geodesic,
    load_official_episodes,
    official_subtask_to_private_gt,
    resolve_scene_path,
    run_official_benchmark,
)
from embodied_navigation.agent.prompts import build_agent_system_prompt
from embodied_navigation.agent.runtime import ToolCall
from embodied_navigation.agent.tools import (
    ObjectNavFinishVerifier,
    build_agent_tools,
    measure_detection_foreground_depth_m,
)
from embodied_navigation.localization_mapping.semantic_mapping import (
    GlobalRegionMemory,
    HierarchicalMemoryStore,
    KeyframeSceneGraph,
    TextureKeyframeSelector,
)
from embodied_navigation.perception.vision_tools import GroundedDetection
from embodied_navigation.planning.exploration.habitat import (
    DepthOccupancyGrid,
    mem_to_hab,
)


def _write_gz(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh)


class _StrictVerifierFakeSim:
    def __init__(self, depth_val: float) -> None:
        self.depth_val = float(depth_val)
        self.semantic_accessed = False

    def get_sensor_observations(self) -> dict[str, np.ndarray]:
        depth = np.full((64, 64), self.depth_val, dtype=np.float32)

        class _NoSemanticDict(dict):
            def get(self, k, default=None):  # type: ignore[override]
                if "semantic" in str(k):
                    raise AssertionError("GT semantic_sensor must never be read by verifier")
                return super().get(k, default)

            def __getitem__(self, k):
                if "semantic" in str(k):
                    raise AssertionError("GT semantic_sensor must never be read by verifier")
                return super().__getitem__(k)

        return _NoSemanticDict(
            {
                "color_sensor": np.zeros((64, 64, 3), dtype=np.uint8),
                "depth_sensor": depth,
            }
        )


class _StrictVerifierFakeDaemon:
    def read_observation(self):
        return self.sim.get_sensor_observations()

    def sensor_poses(self):
        from embodied_navigation.agent.tools.capture_observation import capture_sensor_poses
        return capture_sensor_poses(self.sim)

    def __init__(self, out_dir: Path, depth_val: float) -> None:
        self.sim = _StrictVerifierFakeSim(depth_val)
        self.output_dir = out_dir
        self.frames_dir = out_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.memory = HierarchicalMemoryStore(KeyframeSceneGraph(), default_stop_radius_m=1.2)
        self.occ_grid = DepthOccupancyGrid(resolution_m=0.10, max_depth_m=4.5)
        self.texture_selector = TextureKeyframeSelector()
        self.region_memory = GlobalRegionMemory(self.memory, self.texture_selector)
        self.vision_client = None
        self.vision_has_seg = True
        self.vision_has_embed = False
        self.vision_backend = "sam3"
        self.current_kf_id = "kf_0001"
        self.current_raw_rgb_path = None
        self.current_vis_rgb_path = None
        self.current_zone_id = "R1"
        self.latest_disambiguated_ok = False
        self.latest_disambiguated_kf = ""
        self.pose = [0.0, 0.0, 0.0]
        self.yaw = 0.0

        self.memory.graph.add_keyframe("kf_0001", np.eye(4, dtype=np.float64))
        mask = np.zeros((64, 64), dtype=bool)
        mask[16:48, 20:44] = True
        self.det = GroundedDetection(
            det_id="V1",
            label="chair",
            score=0.92,
            box_xyxy=(20.0, 16.0, 44.0, 48.0),
            local_xyz=(depth_val, 0.0, 0.0),
            extent_xyz_m=(0.5, 0.5, 0.6),
            surface_distance_m=depth_val,
            planar_depth_m=depth_val,
            bearing_deg=0.0,
            valid_pixels=int(mask.sum()),
            backend="sam3",
            mask=mask,
            abstain=False,
            candidate_scores={"chair": 0.92},
        )
        self.current_detections = [self.det]
        # Register an object within 1.2 m in memory so verify_stop_claim alone would pass;
        # the foreground depth gate must decide based on live sensor depth!
        self.memory.add_or_fuse_object(
            label="chair",
            keyframe_id="kf_0001",
            local_xyz=[0.95, 0.0, 0.3],
            confidence=0.92,
            producer="sam3",
        )

    def agent_pose(self) -> tuple[list[float], float, np.ndarray]:
        return list(self.pose), self.yaw, np.asarray(mem_to_hab(self.pose), dtype=np.float32)

    def current_candidates(self, target_label: str) -> list[dict]:
        return self.memory.memory_goal_candidates(
            self.pose, target_label=target_label, standoff_m=0.80
        )

    def is_within_observed_map(self, goal_mem, *, max_margin_m: float = 1.2) -> bool:
        return True

    def render_floorplan_if_needed(self, *_args, **_kwargs):
        return None

    def ingest_sensor_frame(self, **_kwargs) -> dict:
        return {
            "seq": 1,
            "robot_mem": list(self.pose),
            "yaw_deg": math.degrees(self.yaw),
            "zone_id": "R1",
            "region_label": "living_room",
            "keyframe_id": self.current_kf_id,
            "detections": 1,
            "fused_objects": 1,
            "deferred_hits": 0,
            "refuted_objects": 0,
            "map_revision": self.memory.map_revision,
        }


class TestTightApproachAndOfficialBenchmarks(unittest.TestCase):
    def test_strict_stop_uses_current_fallback_detection_without_segmentation(self):
        with tempfile.TemporaryDirectory() as td:
            daemon = _StrictVerifierFakeDaemon(Path(td), depth_val=0.68)
            daemon.vision_has_seg = False
            verifier = ObjectNavFinishVerifier(
                daemon=daemon, target_category="chair", stop_radius_m=1.2,
                max_surface_distance_m=0.92,
            )
            self.assertTrue(verifier(ToolCall("stop", "finish_task", {})).allowed)

    def test_first_valid_stop_freezes_batched_motion_and_serialized_distances(self):
        self.check_first_stop("finish_task")

    def test_registered_completion_plugin_uses_official_stop_pipeline(self):
        self.check_first_stop("arrived")

    def check_first_stop(self, tool_name):
        from embodied_navigation.agent.contracts import RegisteredTool
        from embodied_navigation.agent.runtime import ToolSpec
        from embodied_navigation.agent.adapters.habitat_runner import HabitatAgentRunner
        from embodied_navigation.agent.runtime import AssistantTurn
        from embodied_navigation.agent.tools import evaluate_subtask_parity
        from embodied_navigation.planning.exploration.habitat import (
            HabitatObjectGT, HabitatSubtaskSpec,
        )

        plugins = ()
        if tool_name != "finish_task":
            plugins = (RegisteredTool(
                ToolSpec(tool_name, "结束当前导航子任务", {"type": "object"}),
                mock.Mock(side_effect=AssertionError("completion must use the stop gate")),
                frozenset({"finish"}),
            ),)
        stop = ToolCall("stop", tool_name, {"target_label": "chair"})
        move = ToolCall("next", "maneuver", {"motion": "forward", "steps": 1})
        policy = mock.Mock()
        policy.config.to_safe_dict.return_value = {}
        policy.fallback_switches = policy.fallback_served_turns = 0
        policy.fallback_configs = ()
        policy.complete_turn.side_effect = [AssistantTurn(tool_calls=(stop, move))] * 2
        quat = types.SimpleNamespace(w=1.0, x=0.0, y=0.0, z=0.0)
        sensor = types.SimpleNamespace(position=(0, 0.88, 0), rotation=quat)
        state = types.SimpleNamespace(
            position=np.zeros(3), rotation=quat, sensor_states={"depth_sensor": sensor},
        )
        agent = mock.Mock()
        agent.get_state.return_value = state
        agent.agent_config.radius = 0.1
        sim = _StrictVerifierFakeSim(1.0)
        sim.agents = [agent]
        sim.pathfinder = mock.Mock()
        sim.pathfinder.snap_point.side_effect = lambda point: point
        sim.close = mock.Mock()
        sim.step = mock.Mock(side_effect=AssertionError("motion after official STOP"))
        goal = HabitatObjectGT("obj", "chair", (0, 0, 0), (0, 0, 0), ((0, 0, 0),))
        tasks = [HabitatSubtaskSpec(str(i), "chair", "Find chair.") for i in range(2)]
        with tempfile.TemporaryDirectory() as td:
            geodesic = mock.Mock(return_value=0.2499996)
            runner = HabitatAgentRunner(
                sim_factory=lambda **_: sim, geodesic_distance=geodesic, tool_plugins=plugins,
                scene_dataset_config="dataset", scene_id="00800", output_dir=td,
                chat_client=policy, enable_vlm_region_summary=False, stop_advances_subtask=True,
            )
            with mock.patch.dict(sys.modules, {"quaternion": types.SimpleNamespace(
                from_rotation_vector=lambda v: quat,
            )}):
                report = runner.run_sequential_episode(
                    tasks, start_hab=(0, 0, 0), private_gt_override={"chair": [goal]},
                )
            saved = json.loads((Path(td) / "habitat_eval_report.json").read_text())
        geodesic.assert_called_once()
        sim.step.assert_not_called()
        self.assertEqual(report["executor_mode"], "privileged_navmesh_follower")
        for index, row in enumerate(saved["subtasks"], 1):
            self.assertTrue(row["first_stop_attempted"])
            self.assertEqual(row["first_stop_status"], "reachable")
            self.assertEqual(row["first_stop_gt_geo_m"], 0.2499996)
            self.assertTrue(row["first_stop_reached_by_radius"]["vp_geo_0_25m"])
            self.assertEqual(row["primitives_used"], 0)
            self.assertEqual(row["official_parity"], evaluate_subtask_parity(
                row, scene_id="00800", subtask_index=index,
            )["metrics"])

    def test_measure_foreground_depth_and_strict_surface_stop_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            daemon = _StrictVerifierFakeDaemon(out_dir, depth_val=1.22)

            measured = measure_detection_foreground_depth_m(
                daemon.sim.get_sensor_observations()["depth_sensor"],
                daemon.det,
            )
            self.assertIsNotNone(measured)
            self.assertAlmostEqual(float(measured), 1.22, delta=0.05)

            verifier = ObjectNavFinishVerifier(
                daemon=daemon,
                target_category="chair",
                stop_radius_m=1.2,
                max_surface_distance_m=0.92,
                min_forward_clearance_m=0.40,
                allow_obstacle_surface_bypass=True,
            )
            # 1.22 m > 0.92 m with open walkable floor ahead -> rejected!
            r_far = verifier(ToolCall("f1", "finish_task", {"target_label": "chair"}))
            self.assertFalse(r_far.allowed)
            self.assertEqual(r_far.reason, "target_surface_too_far")
            self.assertIn("goto_pixel", r_far.metadata["hint"])

            # Move close (0.78 m <= 0.92 m) -> accepted!
            daemon.sim.depth_val = 0.78
            r_near = verifier(ToolCall("f2", "finish_task", {"target_label": "chair"}))
            self.assertTrue(r_near.allowed)

            # Edge guard: if immediate collision barrier exists at 0.20 m ahead, don't deadlock STOP
            daemon.sim.depth_val = 1.15
            daemon.occ_grid._grid_for(0.0)[(2, 0)] = 1
            r_blocked = verifier(ToolCall("f3", "finish_task", {"target_label": "chair"}))
            self.assertTrue(r_blocked.allowed)

    def test_strict_viewpoint_tightens_m_star_and_goto_pixel_standoff(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            daemon = _StrictVerifierFakeDaemon(out_dir, depth_val=2.5)
            # Re-anchor memory object at x=2.5 m so standoff effect is clear
            daemon.memory.graph.objects.clear()
            daemon.memory.add_or_fuse_object(
                label="chair",
                keyframe_id="kf_0001",
                local_xyz=[2.5, 0.0, 0.4],
                confidence=0.95,
                producer="sam3",
            )
            captured_goals: list[list[float]] = []

            def _step_goal(goal_mem):
                captured_goals.append([float(v) for v in goal_mem])
                return {"status": "completed", "traveled_m": 1.5, "primitives": 6}

            tools_strict = build_agent_tools(
                daemon=daemon,
                active_target_getter=lambda: "chair",
                step_goal_fn=_step_goal,
                step_primitives_fn=lambda a, c: {"status": "completed", "primitives": c},
                approach_profile="strict_viewpoint",
            )
            tmap = {sp.name: fn for sp, fn in tools_strict}
            # M1 should be pulled to 2.5 - 0.38 = 2.12 m (tighter than default 0.80 m -> 1.70 m)
            tmap["navigate_to"](ToolCall("n1", "navigate_to", {"target_id": "M1"}))
            self.assertAlmostEqual(captured_goals[-1][0], 2.12, delta=0.05)

            # Elevated goto_pixel under strict_viewpoint defaults to 0.40 m standoff (2.5 - 0.40 = 2.10 m)
            tmap["goto_pixel"](ToolCall("g1", "goto_pixel", {"pixel_xy": [32, 8], "view": "front"}))
            self.assertAlmostEqual(captured_goals[-1][0], 2.10, delta=0.08)

            prompt_strict = build_agent_system_prompt(approach_profile="strict_viewpoint")
            self.assertIn("Strict Viewpoint Approach", prompt_strict)

    def test_load_official_episodes_all_three_schemas_and_filters(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1) ObjectNav v2 single file
            obj_gz = root / "objectnav_v2" / "val.json.gz"
            _write_gz(
                obj_gz,
                {
                    "episodes": [
                        {
                            "episode_id": "10",
                            "scene_id": "hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb",
                            "start_position": [1.0, 0.1, 2.0],
                            "start_rotation": [0.0, 0.7071, 0.0, 0.7071],
                            "object_category": "chair",
                            "info": {"geodesic_distance": 3.5, "closest_goal_object_id": "12"},
                        },
                        {
                            "episode_id": "11",
                            "scene_id": "hm3d/val/00802-wcojb4TFT35/wcojb4TFT35.basis.glb",
                            "start_position": [0.0, 0.1, 0.0],
                            "start_rotation": [0.0, 0.0, 0.0, 1.0],
                            "object_category": "bed",
                            "info": {"geodesic_distance": 4.2},
                        },
                    ],
                    "goals_by_category": {
                        "TEEsavR23oF.basis.glb_chair": [
                            {
                                "object_id": "12",
                                "object_category": "chair",
                                "position": [4.0, 0.1, 2.0],
                                "view_points": [{"agent_state": {"position": [3.5, 0.1, 2.0]}}],
                            }
                        ],
                        "wcojb4TFT35.basis.glb_bed": [
                            {
                                "object_id": "22",
                                "position": [2.0, 0.1, 2.0],
                                "view_points": [{"position": [1.8, 0.1, 2.0]}],
                            }
                        ],
                    },
                },
            )
            eps_obj = load_official_episodes(obj_gz, benchmark="objectnav_v2", stop_radius_m=1.0)
            self.assertEqual(len(eps_obj), 2)
            self.assertEqual(eps_obj[0].scene_code, "00800")
            self.assertEqual(eps_obj[0].subtasks[0].target_category, "chair")
            self.assertEqual(eps_obj[0].subtasks[0].goals[0].view_points_hab, ((3.5, 0.1, 2.0),))
            self.assertEqual(eps_obj[0].subtasks[0].official_geodesic_m, 3.5)

            # Filter by scene & episodes_per_scene
            eps_filtered = load_official_episodes(
                obj_gz,
                benchmark="objectnav_v2",
                scenes=["00802-wcojb4TFT35"],
                max_episodes=1,
            )
            self.assertEqual(len(eps_filtered), 1)
            self.assertEqual(eps_filtered[0].episode_id, "11")

            # 2) HM3D-OVON sharded directory (shell val.json.gz + content/*.json.gz)
            ovon_dir = root / "hm3d_ovon"
            _write_gz(ovon_dir / "val.json.gz", {"episodes": [], "goals_by_category": {}})
            _write_gz(
                ovon_dir / "content" / "00800.json.gz",
                {
                    "episodes": [
                        {
                            "episode_id": "ov_1",
                            "scene_id": "00800-TEEsavR23oF/TEEsavR23oF.basis.glb",
                            "start_position": [0.5, 0.0, 0.5],
                            "start_rotation": [0.0, 0.0, 0.0, 1.0],
                            "object_category": "espresso machine",
                        }
                    ],
                    "goals_by_category": {
                        "TEEsavR23oF.basis.glb_espresso machine": [
                            {
                                "object_id": "88",
                                "position": [2.2, 0.0, 1.1],
                                "view_points": [{"agent_state": {"position": [1.8, 0.0, 1.1]}}],
                            }
                        ]
                    },
                },
            )
            eps_ovon = load_official_episodes(ovon_dir / "val.json.gz", benchmark="hm3d_ovon")
            self.assertEqual(len(eps_ovon), 1)
            self.assertEqual(eps_ovon[0].subtasks[0].target_category, "espresso machine")
            self.assertEqual(eps_ovon[0].subtasks[0].goals[0].object_id, "88")

            # 3) GOAT multi-subtask with mixed modalities and duplicate category names
            goat_gz = root / "goat" / "val.json.gz"
            _write_gz(
                goat_gz,
                {
                    "episodes": [
                        {
                            "episode_id": "gt_1",
                            "scene_id": "hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb",
                            "start_position": [0.0, 0.0, 0.0],
                            "start_rotation": [0.0, 0.0, 0.0, 1.0],
                            "tasks": [
                                ["chair", "object", "101"],
                                ["chair", "description", {"object_id": "102", "lang_desc": "blue wooden desk chair"}],
                                ["plant", "image", "205"],
                            ],
                        }
                    ],
                    "goals_by_category": {
                        "TEEsavR23oF.basis.glb_chair": [
                            {
                                "object_id": "101",
                                "position": [2.0, 0.0, 0.0],
                                "view_points": [{"agent_state": {"position": [1.6, 0.0, 0.0]}}],
                            },
                            {
                                "object_id": "102",
                                "position": [5.0, 0.0, 0.0],
                                "view_points": [{"agent_state": {"position": [4.6, 0.0, 0.0]}}],
                            },
                        ],
                        "TEEsavR23oF.basis.glb_plant": [
                            {
                                "object_id": "205",
                                "position": [3.0, 0.0, 3.0],
                                "view_points": [{"agent_state": {"position": [2.7, 0.0, 3.0]}}],
                            }
                        ],
                    },
                },
            )
            eps_goat = load_official_episodes(goat_gz, benchmark="goat", stop_radius_m=0.25)
            self.assertEqual(len(eps_goat), 1)
            subs = eps_goat[0].subtasks
            self.assertEqual(len(subs), 3)
            self.assertEqual(subs[0].goals[0].object_id, "101")
            self.assertEqual(subs[1].goal_type, "description")
            self.assertEqual(subs[1].goals[0].object_id, "102")
            self.assertIn("blue wooden desk chair", subs[1].instruction)
            self.assertEqual(subs[2].goal_type, "image")
            priv_gt = official_subtask_to_private_gt(subs)
            # Duplicate category "chair" subtasks stay separated under subtask_id!
            self.assertEqual(priv_gt[subs[0].subtask_id][0].object_id, "101")
            self.assertEqual(priv_gt[subs[1].subtask_id][0].object_id, "102")

    def test_evaluate_official_viewpoints_geodesic_strict_threshold(self) -> None:
        class _FakeSP:
            def __init__(self) -> None:
                self.requested_start = [0.0, 0.0, 0.0]
                self.requested_end = [0.0, 0.0, 0.0]
                self.geodesic_distance = float("inf")

        class _FakePF:
            def find_path(self, sp) -> bool:
                sp.geodesic_distance = float(
                    math.dist(sp.requested_start, sp.requested_end)
                )
                return True

        fake_hab = types.ModuleType("habitat_sim")
        fake_hab.ShortestPath = _FakeSP
        fake_sim = types.SimpleNamespace(pathfinder=_FakePF())

        goals = official_subtask_to_private_gt(
            load_official_episodes_inline := []  # dummy unused
        )
        _ = goals, load_official_episodes_inline
        from embodied_navigation.agent.adapters.habitat_official_episodes import (
            OfficialGoalObject,
        )

        goal = OfficialGoalObject(
            object_id="g1",
            category="chair",
            position_hab=(5.0, 0.0, 0.0),
            view_points_hab=((4.0, 0.0, 0.0), (4.24, 0.0, 0.0)),
        )
        with mock.patch.dict(sys.modules, {"habitat_sim": fake_hab}):
            r_exact = evaluate_official_viewpoints_geodesic(
                fake_sim, [3.99, 0.0, 0.0], [goal], radius_m=0.25
            )
            self.assertTrue(r_exact["reached"])
            self.assertAlmostEqual(r_exact["best_geodesic_m"], 0.01, places=4)

            # Strict `< 0.25`: boundary 0.25 is NOT reached; `< 1.0` IS reached
            r_boundary = evaluate_official_viewpoints_geodesic(
                fake_sim, [3.75, 0.0, 0.0], [goal], radius_m=0.25
            )
            self.assertFalse(r_boundary["reached"])
            r_1m = evaluate_official_viewpoints_geodesic(
                fake_sim, [3.75, 0.0, 0.0], [goal], radius_m=1.0
            )
            self.assertTrue(r_1m["reached"])

    def test_run_official_benchmark_5way_parallel_atomic_resume_and_crash_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds_path = root / "val.json.gz"
            scene_root = root / "scenes"
            (scene_root / "hm3d" / "val" / "00800-TEEsavR23oF").mkdir(parents=True)
            (scene_root / "hm3d" / "val" / "00800-TEEsavR23oF" / "TEEsavR23oF.basis.glb").write_text("glb")
            (scene_root / "hm3d" / "val" / "00855-xyzABC12345").mkdir(parents=True)
            (scene_root / "hm3d" / "val" / "00855-xyzABC12345" / "xyzABC12345.basis.glb").write_text("glb")

            eps_raw = []
            for i in range(6):
                eps_raw.append(
                    {
                        "episode_id": f"a_{i}",
                        "scene_id": "hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb",
                        "start_position": [0.0, 0.0, 0.0],
                        "start_rotation": [0.0, 0.0, 0.0, 1.0],
                        "object_category": "chair",
                        "info": {"geodesic_distance": 3.0},
                    }
                )
            for j in range(2):
                eps_raw.append(
                    {
                        "episode_id": f"b_{j}",
                        "scene_id": "hm3d/val/00855-xyzABC12345/xyzABC12345.basis.glb",
                        "start_position": [0.0, 0.0, 0.0],
                        "start_rotation": [0.0, 0.0, 0.0, 1.0],
                        "object_category": "bed",
                        "info": {"geodesic_distance": 2.5},
                    }
                )
            _write_gz(
                ds_path,
                {
                    "episodes": eps_raw,
                    "goals_by_category": {
                        "TEEsavR23oF.basis.glb_chair": [
                            {"object_id": "1", "position": [3.0, 0.0, 0.0], "view_points": [[2.6, 0.0, 0.0]]}
                        ],
                        "xyzABC12345.basis.glb_bed": [
                            {"object_id": "2", "position": [2.5, 0.0, 0.0], "view_points": [[2.1, 0.0, 0.0]]}
                        ],
                    },
                },
            )
            resolved_a = resolve_scene_path(
                "hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb",
                scene_dataset_config=scene_root / "hm3d.scene_dataset_config.json",
                scene_root=scene_root,
            )
            self.assertTrue(resolved_a.endswith("TEEsavR23oF.basis.glb"))

            episodes = load_official_episodes(ds_path, benchmark="objectnav_v2", stop_radius_m=1.0)
            self.assertEqual(len(episodes), 8)

            lock = threading.Lock()
            sim_creates: dict[str, int] = {}
            active_workers = [0]
            peak_workers = [0]
            executed_eps: list[str] = []
            fail_once = {"a_2": True}

            class _FakeChatClient:
                def clone_for_session(self):
                    return _FakeChatClient()

            class _FakeSimObj:
                def __init__(self) -> None:
                    self.agents = [
                        types.SimpleNamespace(
                            get_state=lambda: types.SimpleNamespace(
                                position=np.zeros(3, dtype=np.float32),
                                rotation=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                            )
                        )
                    ]

                def close(self) -> None:
                    pass

            def _sim_factory(scene_path: str):
                def _create():
                    with lock:
                        sim_creates[scene_path] = sim_creates.get(scene_path, 0) + 1
                    return _FakeSimObj()

                return _create

            class _FakeRunner:
                def __init__(self, **_kwargs) -> None:
                    pass

                def run_sequential_episode(
                    self,
                    subtasks,
                    *,
                    start_hab=None,
                    start_rot_xyzw=None,
                    private_gt_override=None,
                    shared_scene_host=None,
                    session_id=None,
                    eval_mode_label=None,
                ):
                    with lock:
                        active_workers[0] += 1
                        peak_workers[0] = max(peak_workers[0], active_workers[0])
                        executed_eps.append(str(session_id))
                    try:
                        time.sleep(0.03)
                        if session_id and "a_2" in session_id and fail_once.pop("a_2", False):
                            raise RuntimeError("transient_episode_crash")
                        st = subtasks[0]
                        self.assert_ok = (private_gt_override is not None and st.subtask_id in private_gt_override)
                        assert self.assert_ok
                        return {
                            "sr": 1.0,
                            "first_stop_sr": 1.0,
                            "osr": 1.0,
                            "spl": 0.8,
                            "false_stops": 0,
                            "total_traveled_m": 3.2,
                            "total_primitives": 12,
                            "subtasks": [
                                {
                                    "subtask_id": st.subtask_id,
                                    "target_category": st.target_category,
                                    "valid_gt": True,
                                    "stop_called": True,
                                    "optimal_geodesic_m": 3.0,
                                    "traveled_m": 3.2,
                                    "end_gt_geo_m": 0.20,
                                    "end_gt_euc_m": 0.55,
                                    "min_gt_geo_m": 0.20,
                                    "min_gt_euc_m": 0.55,
                                    "first_stop_sr": 1.0,
                                    "first_stop_gt_geo_m": 0.20,
                                    "first_stop_gt_euc_m": 0.55,
                                    "first_stop_traveled_m": 3.2,
                                    "reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True, "vp_geo_1_8m": True},
                                    "first_stop_reached_by_radius": {"vp_geo_0_25m": True, "vp_geo_1_0m": True, "vp_geo_1_8m": True},
                                    "official_parity": {
                                        "vp_geo_0_25m": {"sr": 1.0},
                                        "vp_geo_1_0m": {"sr": 1.0},
                                    },
                                }
                            ],
                        }
                    finally:
                        with lock:
                            active_workers[0] -= 1

            out_dir = root / "eval_out"
            summary1 = run_official_benchmark(
                episodes,
                scene_dataset_config=scene_root / "hm3d.scene_dataset_config.json",
                scene_root=scene_root,
                output_dir=out_dir,
                chat_client=_FakeChatClient(),
                benchmark="objectnav_v2",
                max_workers=5,
                resume=True,
                sim_factory_override=_sim_factory,
                runner_factory_override=lambda **kw: _FakeRunner(**kw),
            )
            # Only ONE SharedHabitatSceneHost created per scene!
            self.assertEqual(len(sim_creates), 2)
            self.assertTrue(all(v == 1 for v in sim_creates.values()))
            self.assertGreaterEqual(peak_workers[0], 2)
            self.assertEqual(summary1["episodes_total_requested"], 8)
            self.assertEqual(summary1["episodes_completed_ok"], 7)
            self.assertEqual(summary1["episodes_crashed"], 1)
            # Crashed episode counts as failure in denominator (7/8 = 0.875), not dropped!
            self.assertAlmostEqual(summary1["headline_metrics"]["sr"], 0.875, places=4)
            self.assertAlmostEqual(summary1["headline_metrics"]["completed_ok_sr"], 1.0, places=4)
            self.assertAlmostEqual(summary1["episode_all_subtasks_sr_1_0m"], 0.875, places=4)
            self.assertAlmostEqual(summary1["completed_ok_episode_sr_1_0m"], 1.0, places=4)
            # Split separation: 00800 is in dev_5scenes, 00855 is unseen
            self.assertIn("dev_5scenes", summary1["split_breakdown"])
            self.assertIn("unseen", summary1["split_breakdown"])
            self.assertTrue((out_dir / "summary.json").is_file())
            self.assertTrue((out_dir / "episodes" / "00800" / "a_0.json").is_file())

            # Resume: skips the 7 completed episodes, re-runs only crashed a_2!
            executed_eps.clear()
            sim_creates.clear()
            summary2 = run_official_benchmark(
                episodes,
                scene_dataset_config=scene_root / "hm3d.scene_dataset_config.json",
                scene_root=scene_root,
                output_dir=out_dir,
                chat_client=_FakeChatClient(),
                benchmark="objectnav_v2",
                max_workers=5,
                resume=True,
                sim_factory_override=_sim_factory,
                runner_factory_override=lambda **kw: _FakeRunner(**kw),
            )
            self.assertEqual(len(executed_eps), 1)
            self.assertIn("a_2", executed_eps[0])
            # Scene B had 0 pending episodes, so its sim wasn't even opened!
            self.assertEqual(len(sim_creates), 1)
            self.assertEqual(summary2["episodes_completed_ok"], 8)
            self.assertEqual(summary2["episodes_crashed"], 0)
            self.assertAlmostEqual(summary2["vp_geo_0_25m"]["sr"], 1.0, places=4)

            # Resume with changed approach_profile MUST invalidate cached results and re-run all 8!
            executed_eps.clear()
            run_official_benchmark(
                episodes,
                scene_dataset_config=scene_root / "hm3d.scene_dataset_config.json",
                scene_root=scene_root,
                output_dir=out_dir,
                chat_client=_FakeChatClient(),
                benchmark="objectnav_v2",
                max_workers=5,
                approach_profile="strict_viewpoint",
                resume=True,
                sim_factory_override=_sim_factory,
                runner_factory_override=lambda **kw: _FakeRunner(**kw),
            )
            self.assertEqual(len(executed_eps), 8)

            # 旧默认回执仍可续跑；启用新策略后必须按新指纹重做同一个已完成回合。
            executed_eps.clear()
            sticky = _FakeChatClient()
            sticky.sticky_session_route = True
            run_official_benchmark(
                episodes[:1],
                scene_dataset_config=scene_root / "hm3d.scene_dataset_config.json",
                scene_root=scene_root, output_dir=out_dir, chat_client=sticky,
                benchmark="objectnav_v2", max_workers=5, approach_profile="strict_viewpoint",
                resume=True, sim_factory_override=_sim_factory,
                runner_factory_override=lambda **kw: _FakeRunner(**kw),
            )
            self.assertEqual(len(executed_eps), 1)
            receipt = json.loads((out_dir / "episodes" / "00800" / "a_0.json").read_text())
            self.assertTrue(receipt["run_config"]["sticky_session_route"])

    def test_official_benchmark_cli_parse_args(self) -> None:
        import importlib.util

        cli_path = (
            Path(__file__).resolve().parents[2]
            / "scripts"
            / "run_habitat_official_benchmark.py"
        )
        self.assertLess(len(cli_path.read_text(encoding="utf-8").splitlines()), 300)
        spec = importlib.util.spec_from_file_location("cli_mod", cli_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ns = mod.parse_args(
            [
                "--benchmark",
                "goat",
                "--episodes",
                "val.json.gz",
                "--scene-dataset",
                "hm3d.scene_dataset_config.json",
                "--output-dir",
                "out",
                "--concurrent-workers",
                "5",
                "--approach-profile",
                "strict_viewpoint",
                "--resume",
                "--sticky-session-route",
            ]
        )
        self.assertEqual(ns.benchmark, "goat")
        self.assertEqual(ns.concurrent_workers, 5)
        self.assertEqual(ns.approach_profile, "strict_viewpoint")
        self.assertTrue(ns.resume)
        self.assertTrue(ns.sticky_session_route)

    def test_regression_fixes_appledouble_goat_goals_3dmask_and_subtask_mismatch(self) -> None:
        from embodied_navigation.agent.adapters.habitat_official_episodes import (
            enrich_episode_record,
            episode_artifact_path,
        )

        # 1) 3D (H, W, 1) mask in measure_detection_foreground_depth_m must not raise ValueError
        depth = np.full((64, 64), 0.85, dtype=np.float32)
        mask_3d = np.zeros((64, 64, 1), dtype=bool)
        mask_3d[20:44, 24:40, 0] = True
        det_3d = GroundedDetection(
            det_id="V1",
            label="chair",
            score=0.9,
            box_xyxy=(24.0, 20.0, 40.0, 44.0),
            local_xyz=(0.85, 0.0, 0.0),
            extent_xyz_m=(0.5, 0.5, 0.6),
            surface_distance_m=0.85,
            planar_depth_m=0.85,
            bearing_deg=0.0,
            valid_pixels=int(mask_3d.sum()),
            backend="sam3",
            mask=mask_3d,
        )
        m3d = measure_detection_foreground_depth_m(depth, det_3d)
        self.assertIsNotNone(m3d)
        self.assertAlmostEqual(float(m3d), 0.85, delta=0.05)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 2) AppleDouble ._* corrupted files must be skipped cleanly
            ovon_dir = root / "ovon_apple"
            (ovon_dir / "content").mkdir(parents=True)
            (ovon_dir / "content" / "._4ok3usBNeis.json.gz").write_bytes(b"\x00\x05\x16\x07AppleDouble")
            (ovon_dir / "._val_unseen.json.gz").write_bytes(b"corrupt")
            _write_gz(
                ovon_dir / "content" / "4ok3usBNeis.json.gz",
                {
                    "episodes": [
                        {
                            "episode_id": 0,
                            "scene_id": "hm3d/val/00877-4ok3usBNeis/4ok3usBNeis.basis.glb",
                            "start_position": [0.0, 0.0, 0.0],
                            "start_rotation": [0.0, 0.0, 0.0, 1.0],
                            "object_category": "chair",
                        }
                    ],
                    "goals_by_category": {
                        "4ok3usBNeis.basis.glb_chair": [
                            {
                                "object_id": "chair_1",
                                "position": [1.0, 0.0, 0.0],
                                "view_points": [{"agent_state": {"position": [0.8, 0.0, 0.0]}}],
                            }
                        ]
                    },
                },
            )
            eps_ov = load_official_episodes(ovon_dir, benchmark="hm3d_ovon")
            self.assertEqual(len(eps_ov), 1)
            self.assertEqual(eps_ov[0].episode_id, "0")
            self.assertEqual(eps_ov[0].subtasks[0].subtask_id, "ep_0_g01")

            # 3) Real GOAT top-level "goals", integer episode_id=0, string object_id in desc/image,
            # and NO silent widening when missing object_id is referenced
            goat_dir = root / "goat_real"
            _write_gz(
                goat_dir / "content" / "4ok3usBNeis.json.gz",
                {
                    "episodes": [
                        {
                            "episode_id": 0,
                            "scene_id": "hm3d/val/00877-4ok3usBNeis/4ok3usBNeis.basis.glb",
                            "start_position": [0.0, 0.0, 0.0],
                            "start_rotation": [0.0, 0.0, 0.0, 1.0],
                            "tasks": [
                                ["boiler", "description", "boiler_117"],
                                ["freezer", "image", "freezer_2", 24],
                                ["freezer", "object", "missing_freezer_999"],
                            ],
                        }
                    ],
                    "goals": {
                        "4ok3usBNeis.basis.glb_boiler": [
                            {
                                "object_id": "boiler_117",
                                "object_category": "boiler",
                                "lang_desc": "gas boiler below window",
                                "position": [2.0, 0.0, 1.0],
                                "view_points": [{"agent_state": {"position": [1.6, 0.0, 1.0]}}],
                            }
                        ],
                        "4ok3usBNeis.basis.glb_freezer": [
                            {
                                "object_id": "freezer_2",
                                "object_category": "freezer",
                                "position": [3.0, 0.0, 0.0],
                                "view_points": [{"agent_state": {"position": [2.7, 0.0, 0.0]}}],
                            }
                        ],
                    },
                },
            )
            eps_gt = load_official_episodes(goat_dir, benchmark="goat")
            self.assertEqual(len(eps_gt), 1)
            ep0 = eps_gt[0]
            self.assertEqual(ep0.episode_id, "0")
            self.assertEqual(ep0.subtasks[0].subtask_id, "ep_0_g01")
            self.assertEqual(ep0.subtasks[0].goals[0].object_id, "boiler_117")
            self.assertIn("gas boiler below window", ep0.subtasks[0].instruction)
            self.assertEqual(ep0.subtasks[1].goals[0].object_id, "freezer_2")
            # Missing object_id must NOT silently widen to freezer_2!
            self.assertEqual(len(ep0.subtasks[2].goals), 0)
            priv = official_subtask_to_private_gt(ep0.subtasks)
            self.assertEqual(priv["ep_0_g03"], [])

            # 4) Incomplete/mismatched subtask return marks crashed instead of ok
            bad_rec = enrich_episode_record(
                ep0,
                {"subtasks": [{"subtask_id": "ep_0_g01", "official_parity": {"vp_geo_1_0m": {"sr": 1.0}}}]},
                resolved_scene="scene.glb",
                run_config={"benchmark": "goat"},
            )
            self.assertEqual(bad_rec["status"], "crashed")
            self.assertEqual(bad_rec["episode_all_subtasks_sr_1_0m"], 0.0)

            # 5) Collision-free artifact paths for "a/b" vs "a_b"
            ep_slash = mock.Mock(scene_code="00877", scene_id="s", episode_id="a/b")
            ep_under = mock.Mock(scene_code="00877", scene_id="s", episode_id="a_b")
            self.assertNotEqual(
                episode_artifact_path(root, ep_slash),
                episode_artifact_path(root, ep_under),
            )

    def test_image_byte_compaction_http_413_recovery_jpeg_encode_goat_image_goals_and_transport_denom(
        self,
    ) -> None:
        from PIL import Image

        from embodied_navigation.agent.adapters.habitat_official_episodes import (
            summarize_official_benchmark_records,
        )
        from embodied_navigation.agent.adapters.habitat_runner import HabitatAgentRunner
        from embodied_navigation.agent.runtime import (
            AssistantTurn,
            EmbodiedAgentRuntime,
            FinishCheckResult,
            ImageAttachment,
            PrefixStableContextManager,
            TurnUsage,
        )
        from embodied_navigation.agent.runtime.llm_transport import (
            _classify_http_error,
            _is_retryable_failover_error,
        )
        from embodied_navigation.common.llm_config import encode_image_part

        # 1) HTTP 413 / invalid_request payload classification
        c413 = _classify_http_error(413, b"Request Entity Too Large")
        self.assertEqual(c413, "http_413:payload_too_large")
        self.assertFalse(_is_retryable_failover_error(c413))
        c400_img = _classify_http_error(400, b"too many images in request payload")
        self.assertEqual(c400_img, "http_400:invalid_request:payload_or_images")
        self.assertFalse(_is_retryable_failover_error(c400_img))
        # Plain schema/param 400 mentioning 'image' or bare 'payload' must NOT be misclassified as payload_or_images!
        c400_schema = _classify_http_error(400, b"invalid parameter in image_url detail enum")
        self.assertEqual(c400_schema, "http_400:invalid_request")
        c400_enum = _classify_http_error(400, b"invalid enum in request payload")
        self.assertEqual(c400_enum, "http_400:invalid_request")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 2) Large lossless PNG stays PNG by default, shrinks >3x as JPEG when enabled
            rng = np.random.default_rng(7)
            noisy_arr = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
            png_paths: list[Path] = []
            for idx in range(5):
                p = root / f"obs_{idx}.png"
                Image.fromarray(noisy_arr).save(p, format="PNG")
                png_paths.append(p)
            part_default = encode_image_part(png_paths[0], allowed_roots=[root])
            assert part_default is not None
            self.assertTrue(part_default["image_url"]["url"].startswith("data:image/png;base64,"))
            part_jpeg = encode_image_part(
                png_paths[0],
                allowed_roots=[root],
                compress_max_bytes=80_000,
                jpeg_quality=80,
            )
            assert part_jpeg is not None
            self.assertTrue(part_jpeg["image_url"]["url"].startswith("data:image/jpeg;base64,"))
            self.assertLess(
                len(part_jpeg["image_url"]["url"]),
                len(part_default["image_url"]["url"]) // 2,
            )

            # 3) PrefixStableContextManager dual image & byte gate triggers compaction below token line
            ctx = PrefixStableContextManager(
                system_prompt="sys",
                initial_task_prompt="find freezer",
                allowed_image_roots=[root],
                max_context_tokens=200_000,
                soft_compaction_tokens=155_000,
                keep_recent_groups=2,
                max_active_images=3,
                max_payload_bytes=10 * 1024 * 1024,
                image_compress_max_bytes=80_000,
            )
            for idx in range(5):
                ctx.append_observation_turn(
                    f"step {idx}", images=[ImageAttachment(png_paths[idx], f"v{idx}")]
                )
            self.assertEqual(ctx.active_image_count(), 5)
            self.assertTrue(ctx.needs_compaction())
            rec = ctx.compact("Global + Local milestone")
            self.assertLessEqual(ctx.active_image_count(), 3)
            self.assertLessEqual(rec["after_images"], 3)

            # Single-group force_shrink degrades ONLY excess unprotected images & protects TARGET_REFERENCE_IMAGE!
            ctx_single = PrefixStableContextManager(
                system_prompt="sys",
                initial_task_prompt="find chair",
                allowed_image_roots=[root],
                keep_recent_groups=1,
                max_active_images=2,
            )
            ctx_single.append_observation_turn(
                "init",
                images=[
                    ImageAttachment(png_paths[0], "TARGET_REFERENCE_IMAGE (find this exact target)"),
                    ImageAttachment(png_paths[1], "front"),
                    ImageAttachment(png_paths[2], "left"),
                    ImageAttachment(png_paths[3], "back"),
                ],
            )
            self.assertTrue(ctx_single.needs_compaction())
            ctx_single.compact("milestone", force_shrink=True)
            # 4 images trimmed cleanly down to 2 (not wiped to 0!), AND TARGET_REFERENCE_IMAGE survives!
            self.assertEqual(ctx_single.active_image_count(), 2)
            kept_urls = [
                pt["image_url"]["url"]
                for m in ctx_single.build_messages()
                if isinstance(m.get("content"), list)
                for pt in m["content"]
                if isinstance(pt, dict) and pt.get("type") == "image_url"
            ]
            ref_part = encode_image_part(png_paths[0], allowed_roots=[root])
            assert ref_part is not None
            self.assertIn(ref_part["image_url"]["url"], kept_urls)

            # Double-compaction ordinal invariance: Image 2 TARGET_REFERENCE_IMAGE stays pinned
            # even after Image 1 is replaced by placeholder on compaction #1!
            ctx_dup = PrefixStableContextManager(
                system_prompt="sys",
                initial_task_prompt="find freezer",
                allowed_image_roots=[root],
                keep_recent_groups=1,
                max_active_images=3,
            )
            ctx_dup.append_observation_turn(
                "init",
                images=[
                    ImageAttachment(png_paths[1], "front"),
                    ImageAttachment(png_paths[0], "TARGET_REFERENCE_IMAGE (freezer)"),
                    ImageAttachment(png_paths[2], "left"),
                    ImageAttachment(png_paths[3], "back"),
                ],
            )
            ctx_dup.compact("m1", force_shrink=True)  # drops Image 1 (front), leaves 3 images
            ctx_dup.max_active_images = 1
            ctx_dup.compact("m2", force_shrink=True)  # must drop Image 3 & 4, NEVER Image 2!
            self.assertEqual(ctx_dup.active_image_count(), 1)
            urls_after_2 = [
                pt["image_url"]["url"]
                for m in ctx_dup.build_messages()
                if isinstance(m.get("content"), list)
                for pt in m["content"]
                if isinstance(pt, dict) and pt.get("type") == "image_url"
            ]
            self.assertEqual(urls_after_2, [ref_part["image_url"]["url"]])

            # Plain schema 400 (http_400:invalid_request) must NOT trigger lossy compaction
            class _Schema400Client:
                def complete_turn(self, _messages, _specs):
                    return AssistantTurn(
                        fallback=True, error_reason="http_400:invalid_request", usage=TurnUsage()
                    )

            ctx_no_comp = PrefixStableContextManager(
                system_prompt="sys",
                initial_task_prompt="find chair",
                allowed_image_roots=[root],
                keep_recent_groups=2,
            )
            ctx_no_comp.append_observation_turn("t0", images=[ImageAttachment(png_paths[0], "a")])
            ctx_no_comp.append_observation_turn("t1", images=[ImageAttachment(png_paths[1], "b")])
            rt_schema400 = EmbodiedAgentRuntime(
                chat_client=_Schema400Client(),  # type: ignore[arg-type]
                context=ctx_no_comp,
            )
            res_400 = rt_schema400.run_task(task_label="chair")
            self.assertFalse(res_400.completed)
            self.assertEqual(ctx_no_comp.compaction_count, 0)

            # 4) Runtime recovers cleanly from http_400:invalid_request / http_413 via emergency compaction
            class _OversizeThenRecoverClient:
                def __init__(self) -> None:
                    self.calls = 0

                def complete_turn(self, messages, _specs):
                    self.calls += 1
                    imgs = sum(
                        1
                        for m in messages
                        if isinstance(m.get("content"), list)
                        for pt in m["content"]
                        if isinstance(pt, dict) and pt.get("type") == "image_url"
                    )
                    if imgs >= 3:
                        return AssistantTurn(
                            fallback=True,
                            error_reason="http_400:invalid_request:payload_or_images",
                            usage=TurnUsage(),
                        )
                    return AssistantTurn(
                        tool_calls=[
                            ToolCall("fin1", "finish_task", {"result_type": "arrived", "target_label": "chair"})
                        ],
                        usage=TurnUsage(prompt_tokens=120, completion_tokens=15),
                    )

            ctx_rt = PrefixStableContextManager(
                system_prompt="sys",
                initial_task_prompt="find chair",
                allowed_image_roots=[root],
                keep_recent_groups=2,
            )
            for idx in range(4):
                ctx_rt.append_observation_turn(
                    f"turn {idx}", images=[ImageAttachment(png_paths[idx], f"img{idx}")]
                )
            client_rt = _OversizeThenRecoverClient()
            rt = EmbodiedAgentRuntime(
                chat_client=client_rt,  # type: ignore[arg-type]
                context=ctx_rt,
                before_finish_hook=lambda _c: FinishCheckResult(allowed=True, reason="ok"),
                world_milestone_fn=lambda lbl: f"Milestone for {lbl}",
            )
            run_res = rt.run_task(task_label="chair")
            self.assertTrue(run_res.completed)
            self.assertGreaterEqual(ctx_rt.compaction_count, 1)
            self.assertEqual(client_rt.calls, 2)

            # 5) GOAT image_goals parsing + isolated reference image render preserves robot pose
            goat_dir = root / "goat_img"
            _write_gz(
                goat_dir / "content" / "4ok3usBNeis.json.gz",
                {
                    "episodes": [
                        {
                            "episode_id": 7,
                            "scene_id": "hm3d/val/00877-4ok3usBNeis/4ok3usBNeis.basis.glb",
                            "start_position": [0.0, 0.0, 0.0],
                            "start_rotation": [0.0, 0.0, 0.0, 1.0],
                            "tasks": [["freezer", "image", "freezer_2", 1]],
                        }
                    ],
                    "goals": {
                        "4ok3usBNeis.basis.glb_freezer": [
                            {
                                "object_id": "freezer_2",
                                "object_category": "freezer",
                                "position": [3.0, 0.0, 0.0],
                                "view_points": [{"agent_state": {"position": [2.7, 0.0, 0.0]}}],
                                "image_goals": [
                                    {"position": [9.0, 1.0, 9.0], "rotation": [0.0, 0.0, 0.0, 1.0], "hfov": 90},
                                    {"position": [1.5, 1.4, 2.5], "rotation": [0.0, 0.7071, 0.0, 0.7071], "hfov": 65},
                                ],
                            }
                        ]
                    },
                },
            )
            eps_img = load_official_episodes(goat_dir, benchmark="goat")
            st_img = eps_img[0].subtasks[0]
            self.assertEqual(st_img.image_goal_pos_hab, (1.5, 1.4, 2.5))
            self.assertEqual(st_img.image_goal_hfov_deg, 65.0)
            self.assertIn("TARGET_REFERENCE_IMAGE", st_img.instruction)
            self.assertNotIn("1.5", st_img.instruction)

            state_box = types.SimpleNamespace(
                position=np.array([4.0, 0.0, 4.0], dtype=np.float32),
                rotation=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                sensor_states={"color_sensor": types.SimpleNamespace(position=[4.0, 1.2, 4.0])},
            )
            seen_cam_positions: list[list[float]] = []
            seen_hfovs: list[float] = []
            restore_kwargs_seen: list[dict[str, object]] = []
            spec_obj = types.SimpleNamespace(hfov=90.0)

            class _FakeColorSensor:
                @property
                def fov(self):
                    return spec_obj.hfov

                @fov.setter
                def fov(self, val):
                    spec_obj.hfov = float(val)

            class _RefAgent:
                _sensors = {"color_sensor": _FakeColorSensor()}

                def get_state(self):
                    return types.SimpleNamespace(
                        position=np.array(state_box.position, copy=True),
                        rotation=state_box.rotation,
                        sensor_states=dict(state_box.sensor_states),
                    )

                def set_state(self, st, **kwargs):
                    state_box.position = np.array(st.position, copy=True)
                    state_box.rotation = st.rotation
                    state_box.sensor_states = dict(getattr(st, "sensor_states", {}))
                    if kwargs:
                        restore_kwargs_seen.append(kwargs)

            class _RefSim:
                agents = [_RefAgent()]

                def get_sensor_observations(self):
                    seen_cam_positions.append([round(float(v), 2) for v in state_box.position])
                    seen_hfovs.append(float(spec_obj.hfov))
                    return {"color_sensor": np.full((32, 32, 3), 200, dtype=np.uint8)}

            runner = HabitatAgentRunner(
                scene_dataset_config="d.json",
                scene_id="00877",
                chat_client=object(),  # type: ignore[arg-type]
                output_dir=root / "runner_out",
            )
            out_ref = runner._render_reference_goal_image(
                _RefSim(),
                cam_pos_hab=st_img.image_goal_pos_hab,
                cam_rot_xyzw=st_img.image_goal_rot_xyzw,
                hfov_deg=st_img.image_goal_hfov_deg,
                out_path=root / "runner_out" / "frames" / "goal_ref_ep_7_g01.jpg",
            )
            assert out_ref is not None and out_ref.is_file()
            self.assertEqual(len(seen_cam_positions), 1)
            self.assertEqual(seen_hfovs, [65.0])
            self.assertEqual(spec_obj.hfov, 90.0)
            self.assertEqual(
                restore_kwargs_seen[-1],
                {"reset_sensors": False, "infer_sensor_states": False},
            )
            # Robot pose strictly restored to [4.0, 0.0, 4.0]
            self.assertEqual([round(float(v), 2) for v in state_box.position], [4.0, 0.0, 4.0])

            # 6) transport_error subtasks strictly count in main denominator, with non_transport_error_sr
            recs = [
                {
                    "status": "ok",
                    "episode_id": str(i),
                    "scene_id": "00800",
                    "episode_all_subtasks_sr_0_25m": 1.0 if i < 2 else 0.0,
                    "episode_all_subtasks_sr_1_0m": 1.0 if i < 2 else 0.0,
                    "subtasks": [
                        {
                            "subtask_id": f"s_{i}",
                            "target_category": "chair",
                            "valid_gt": True,
                            "stop_called": (i < 2),
                            "optimal_geodesic_m": 2.0,
                            "traveled_m": 2.2,
                            "end_gt_geo_m": 0.2 if i < 2 else 3.0,
                            "end_gt_euc_m": 0.4 if i < 2 else 3.0,
                            "min_gt_geo_m": 0.2 if i < 2 else 3.0,
                            "min_gt_euc_m": 0.4 if i < 2 else 3.0,
                            "first_stop_sr": 1.0 if i < 2 else 0.0,
                            "first_stop_gt_geo_m": 0.2 if i < 2 else None,
                            "first_stop_traveled_m": 2.2 if i < 2 else None,
                            "reached_by_radius": {"vp_geo_0_25m": i < 2, "vp_geo_1_0m": i < 2, "vp_geo_1_8m": i < 2},
                            "first_stop_reached_by_radius": {"vp_geo_0_25m": i < 2, "vp_geo_1_0m": i < 2, "vp_geo_1_8m": i < 2},
                            "termination_reason": (
                                "verified_object_proximity"
                                if i < 2
                                else ("transport_error:http_400:invalid_request" if i == 2 else "http_413:payload_too_large")
                            ),
                        }
                    ],
                }
                for i in range(4)
            ]
            sm = summarize_official_benchmark_records(
                recs, benchmark="objectnav_v2", total_target_episodes=4
            )
            self.assertEqual(sm["n_transport_errors"], 2)
            self.assertEqual(sm["headline_metrics"]["n_denominator"], 4)
            self.assertAlmostEqual(sm["headline_metrics"]["sr"], 0.5, places=4)
            self.assertAlmostEqual(sm["headline_metrics"]["non_transport_error_sr"], 1.0, places=4)

    def test_dsh_two_layer_offload_30deg_turning_and_ref_preservation(self) -> None:
        import hashlib
        from PIL import Image

        from embodied_navigation.agent import deepseek_image_tokens as pkg_deepseek_image_tokens
        from embodied_navigation.agent.adapters.habitat_runner import HabitatAgentRunner
        from embodied_navigation.agent.runtime import (
            AssistantTurn,
            EmbodiedAgentRuntime,
            ImageAttachment,
            PrefixStableContextManager,
            ToolResult,
            ToolSpec,
            TurnUsage,
            deepseek_image_tokens,
        )

        self.assertIs(pkg_deepseek_image_tokens, deepseek_image_tokens)

        # 1) Exact DeepSeek v41 vision token formula + pure OpenAI JSON schema
        self.assertEqual(deepseek_image_tokens(512, 512), 184)
        self.assertEqual(deepseek_image_tokens(1024, 1024), 652)
        self.assertLessEqual(deepseek_image_tokens(2048, 2048), 1024)
        self.assertLessEqual(deepseek_image_tokens(4096, 2048), 1024)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)

            def _make_jpg(name: str, w: int, h: int, color: tuple[int, int, int] = (20, 40, 60)) -> Path:
                p = out_dir / f"{name}.jpg"
                Image.new("RGB", (w, h), color).save(p, format="JPEG", quality=85)
                return p

            p512 = _make_jpg("img512", 512, 512, (10, 20, 30))
            p1024 = _make_jpg("img1024", 1024, 1024, (40, 50, 60))
            ctx_tok = PrefixStableContextManager(
                system_prompt="SYS",
                initial_task_prompt="Inspect tokens",
                allowed_image_roots=[out_dir],
                max_context_tokens=1_000_000,
                soft_compaction_tokens=350_000,
                image_compress_max_bytes=None,
            )
            ctx_tok.append_observation_turn(
                "obs",
                images=[ImageAttachment(p512, "img512"), ImageAttachment(p1024, "img1024")],
            )
            msgs = ctx_tok.build_messages()
            img_parts = [p for p in msgs[1]["content"] if isinstance(p, dict) and p.get("type") == "image_url"]
            self.assertEqual(len(img_parts), 2)
            for p in img_parts:
                self.assertLessEqual(set(p["image_url"].keys()), {"url", "detail"})
            h512 = hashlib.sha1(img_parts[0]["image_url"]["url"].encode("ascii")).hexdigest()
            h1024 = hashlib.sha1(img_parts[1]["image_url"]["url"].encode("ascii")).hexdigest()
            self.assertEqual(ctx_tok._image_url_tokens.get(h512), 184)
            self.assertEqual(ctx_tok._image_url_tokens.get(h1024), 652)

            # 2) Layer 1 batch image offload preserves _turn_groups & text, compaction_count stays 0
            ctx = PrefixStableContextManager(
                system_prompt="SYS",
                initial_task_prompt="Explore hallway",
                allowed_image_roots=[out_dir],
                max_context_tokens=1_000_000,
                soft_compaction_tokens=350_000,
                max_active_images=25,
                image_offload_batch=20,
            )
            ctx.append_observation_turn("start obs")
            obs_paths = [_make_jpg(f"obs_{i}", 64, 64, ((i * 17) % 250, 80, 90)) for i in range(30)]
            for idx, p in enumerate(obs_paths):
                turn = AssistantTurn(
                    content=f"step {idx}",
                    tool_calls=(ToolCall(f"c_{idx}", "move", {"step": idx}),),
                    usage=TurnUsage(prompt_tokens=1000, completion_tokens=50),
                )
                ctx.record_usage(turn.usage)
                ctx.append_tool_exchange(
                    turn,
                    [
                        ToolResult(
                            call_id=f"c_{idx}",
                            name="move",
                            payload={"ok": True, "step": idx},
                            images=(ImageAttachment(p, f"OBS_{idx}"),),
                        )
                    ],
                )
            groups_before = len(ctx._turn_groups)
            self.assertEqual(groups_before, 31)
            self.assertFalse(ctx.needs_token_compaction())
            self.assertTrue(ctx.needs_image_offload())
            off_res = ctx.offload_oldest_images()
            self.assertEqual(off_res["offloaded_images"], 20)
            self.assertEqual(off_res["after_images"], 10)
            self.assertEqual(ctx.image_offload_count, 1)
            self.assertEqual(ctx.compaction_count, 0)
            self.assertEqual(len(ctx._turn_groups), groups_before)
            self.assertFalse(ctx.needs_image_offload())
            joined_text = json.dumps(ctx.build_messages(), ensure_ascii=False)
            self.assertIn("step 0", joined_text)
            self.assertIn("step 29", joined_text)

            # 3) EmbodiedAgentRuntime two-layer pre-LLM check triggers image offload without compact()
            look_imgs = [
                ImageAttachment(_make_jpg(f"v_{k}", 64, 64, (k * 45, 20, 20)), f"V{k}")
                for k in range(4)
            ]

            class _TwoLayerClient:
                def __init__(self) -> None:
                    self.calls = 0

                def complete_turn(self, messages, tools):
                    self.calls += 1
                    if self.calls == 1:
                        return AssistantTurn(
                            content="Looking around.",
                            tool_calls=(ToolCall("t1", "look", {}),),
                            usage=TurnUsage(prompt_tokens=1200, completion_tokens=40),
                        )
                    return AssistantTurn(
                        content="Finished.",
                        tool_calls=(ToolCall("t2", "finish_task", {"result_type": "arrived"}),),
                        usage=TurnUsage(prompt_tokens=1300, completion_tokens=30),
                    )

            rt_ctx = PrefixStableContextManager(
                system_prompt="SYS",
                initial_task_prompt="Look then finish",
                allowed_image_roots=[out_dir],
                max_context_tokens=1_000_000,
                soft_compaction_tokens=350_000,
                max_active_images=3,
                image_offload_batch=2,
            )
            rt = EmbodiedAgentRuntime(chat_client=_TwoLayerClient(), context=rt_ctx)
            rt.register_tool(
                ToolSpec("look", "Take 4 surround images", {"type": "object", "properties": {}}),
                lambda call: ToolResult(
                    call_id=call.call_id,
                    name="look",
                    payload={"ok": True},
                    images=tuple(look_imgs),
                ),
            )
            rt.register_tool(
                ToolSpec("finish_task", "Finish", {"type": "object", "properties": {"result_type": {"type": "string"}}}),
                lambda call: ToolResult(call_id=call.call_id, name="finish_task", payload={"allowed": True}),
            )
            run_res = rt.run_task(task_label="chair", initial_observation_text="start", max_turns=4)
            self.assertEqual(run_res.context_metrics["compactions_count"], 0)
            self.assertEqual(run_res.context_metrics["image_offload_count"], 1)
            self.assertEqual(rt_ctx.image_offload_count, 1)
            self.assertIn("image_offload", run_res.traces[1])
            self.assertEqual(run_res.traces[1]["image_offload"]["offloaded_images"], 2)

            # 4) Active TARGET_REFERENCE_IMAGE preserved across compact(), unpinned cleanly on subtask switch
            ref_path = _make_jpg("ref_goal", 256, 256, (210, 15, 15))
            ref_att = ImageAttachment(ref_path, "TARGET_REFERENCE_IMAGE")
            ctx_ref = PrefixStableContextManager(
                system_prompt="SYS",
                initial_task_prompt="Subtask 0",
                allowed_image_roots=[out_dir],
                max_context_tokens=1_000_000,
                soft_compaction_tokens=350_000,
                max_active_images=2,
                image_offload_batch=2,
                keep_recent_groups=1,
            )
            ctx_ref.append_observation_turn("initial obs")
            # Put one turn group before subtask 1 transition so ref_att sits inside _turn_groups[0].followup
            ctx_ref.append_tool_exchange(
                AssistantTurn(content="sub0", tool_calls=(ToolCall("s0", "move", {}),)),
                [ToolResult(call_id="s0", name="move", payload={"ok": True})],
            )
            ctx_ref.set_active_reference_images((ref_att,))
            ctx_ref.append_subtask_transition("Subtask 1: image goal", initial_images=[ref_att])
            msgs_with_ref = ctx_ref.build_messages()
            ref_urls = [
                p["image_url"]["url"]
                for m in msgs_with_ref
                if isinstance(m.get("content"), list)
                for p in m["content"]
                if isinstance(p, dict) and p.get("type") == "image_url"
            ]
            self.assertEqual(len(ref_urls), 1)
            ref_url = ref_urls[0]

            for i in range(3):
                ctx_ref.append_tool_exchange(
                    AssistantTurn(content=f"probe {i}", tool_calls=(ToolCall(f"r_{i}", "move", {"step": i}),)),
                    [
                        ToolResult(
                            call_id=f"r_{i}",
                            name="move",
                            payload={"ok": True},
                            images=(ImageAttachment(_make_jpg(f"r_{i}", 64, 64, (i * 50, 90, 90)), f"OBS_{i}"),),
                        )
                    ],
                )
            ctx_ref.compact("Milestone after subtask 1 exploration")
            post_msgs = ctx_ref.build_messages()
            self.assertGreaterEqual(len(post_msgs), 3)
            self.assertEqual(post_msgs[2]["role"], "assistant")
            self.assertIsNotNone(ctx_ref._milestone_msg)
            milestone_urls = [
                p["image_url"]["url"]
                for p in ctx_ref._milestone_msg["content"]
                if isinstance(p, dict) and p.get("type") == "image_url"
            ]
            self.assertIn(ref_url, milestone_urls)

            # Switch subtask: clear active refs -> old ref is unpinned & stripped from _milestone_msg
            ctx_ref.set_active_reference_images(())
            ctx_ref.append_subtask_transition("Subtask 2: category goal")
            post_sub2_json = json.dumps(ctx_ref.build_messages(), ensure_ascii=False)
            self.assertNotIn(ref_url, post_sub2_json)

            # 5) HabitatAgentRunner default turn_angle_deg == 30.0 & scan_surroundings(angle_deg=60) executes 2 steps
            runner = HabitatAgentRunner(
                scene_dataset_config="d.json",
                scene_id="00877",
                chat_client=object(),  # type: ignore[arg-type]
                output_dir=out_dir / "runner",
            )
            self.assertEqual(runner.turn_angle_deg, 30.0)
            self.assertEqual(runner.max_context_tokens, 1_000_000)
            self.assertEqual(runner.soft_compaction_tokens, 350_000)
            self.assertEqual(runner.max_active_images, 50)
            self.assertEqual(runner.image_offload_batch, 20)

            daemon = _StrictVerifierFakeDaemon(out_dir, depth_val=1.5)
            orig_ingest = daemon.ingest_sensor_frame
            daemon.ingest_sensor_frame = lambda **kw: {**orig_ingest(**kw), "zone_changed": False}  # type: ignore[method-assign]
            prim_calls: list[tuple[str, int]] = []
            tools = build_agent_tools(
                daemon=daemon,
                active_target_getter=lambda: "chair",
                step_goal_fn=lambda g: {"status": "completed", "traveled_m": 0.5, "primitives": 2},
                step_primitives_fn=lambda act, cnt: (
                    prim_calls.append((act, int(cnt)))
                    or {"status": "completed", "primitives": int(cnt), "traveled_m": 0.0}
                ),
                turn_step_deg=runner.turn_angle_deg,
            )
            tool_map = {sp.name: fn for sp, fn in tools}
            spec_scan = next(sp for sp, _ in tools if sp.name == "scan_surroundings")
            self.assertIn("30", spec_scan.description)
            tool_map["scan_surroundings"](ToolCall("sc1", "scan_surroundings", {"angle_deg": 60, "direction": "left"}))
            self.assertEqual(prim_calls, [("turn_left", 2)])

    def test_pre_stop_sensor_gate_under_stop_advances_subtask(self) -> None:
        """验证首停切题模式下停前纯感知门控会先拦截远距/易混淆误判，并在达上限后防死锁放行。"""
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            daemon = _StrictVerifierFakeDaemon(out_dir, depth_val=1.22)
            attempts: list[object] = []
            verifier = ObjectNavFinishVerifier(
                daemon=daemon,
                target_category="chair",
                stop_radius_m=1.2,
                max_surface_distance_m=0.92,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=True,
                max_pre_stop_rejects=2,
                on_attempt_cb=attempts.append,
            )
            # 1) 1.22 m 超出 0.92 m 且前方可走 -> 内部拦截，不触发 on_attempt_cb
            r1 = verifier(ToolCall("f1", "finish_task", {"target_label": "chair"}))
            self.assertFalse(r1.allowed)
            self.assertEqual(r1.reason, "target_surface_too_far")
            self.assertEqual(r1.metadata["pre_stop_reject_count"], 1)
            self.assertEqual(len(attempts), 0)

            # 2) 拉近到 0.78 m -> 放行并保持 reason='subtask_stop'，只触发 1 次 on_attempt_cb
            daemon.sim.depth_val = 0.78
            r2 = verifier(ToolCall("f2", "finish_task", {"target_label": "chair"}))
            self.assertTrue(r2.allowed)
            self.assertEqual(r2.reason, "subtask_stop")
            self.assertEqual(len(attempts), 1)

            # 3) 连续被拒停达到 max_pre_stop_rejects=2 上限后仍保持严格 fail-closed，
            # 仅记录 budget_exhausted=True，直到真实接近合格后才放行提交环境 STOP
            daemon_cap = _StrictVerifierFakeDaemon(out_dir / "cap", depth_val=1.22)
            cap_attempts: list[object] = []
            verifier_cap = ObjectNavFinishVerifier(
                daemon=daemon_cap,
                target_category="chair",
                stop_radius_m=1.2,
                max_surface_distance_m=0.92,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=True,
                max_pre_stop_rejects=2,
                on_attempt_cb=cap_attempts.append,
            )
            self.assertFalse(verifier_cap(ToolCall("c1", "finish_task", {"target_label": "chair"})).allowed)
            self.assertFalse(verifier_cap(ToolCall("c2", "finish_task", {"target_label": "chair"})).allowed)
            self.assertEqual(len(cap_attempts), 0)
            c3 = verifier_cap(ToolCall("c3", "finish_task", {"target_label": "chair"}))
            self.assertFalse(c3.allowed)
            self.assertEqual(c3.reason, "target_surface_too_far")
            self.assertEqual(c3.metadata.get("stop_decision"), "reject")
            self.assertTrue(c3.metadata.get("budget_exhausted"))
            self.assertEqual(c3.metadata.get("pre_stop_reject_count"), 3)
            self.assertEqual(len(cap_attempts), 0)
            daemon_cap.sim.depth_val = 0.78
            c4 = verifier_cap(ToolCall("c4", "finish_task", {"target_label": "chair"}))
            self.assertTrue(c4.allowed)
            self.assertEqual(c4.reason, "subtask_stop")
            self.assertEqual(c4.metadata.get("stop_decision"), "accept")
            self.assertEqual(len(cap_attempts), 1)

            # 4) mirror 遇到高分 confusor（如 window with daylight）应被拦截
            daemon_mirror = _StrictVerifierFakeDaemon(out_dir / "mirror", depth_val=0.80)
            daemon_mirror.det = GroundedDetection(
                det_id="V1",
                label="mirror",
                score=0.90,
                box_xyxy=(20.0, 16.0, 44.0, 48.0),
                local_xyz=(0.80, 0.0, 0.0),
                extent_xyz_m=(0.5, 0.5, 0.6),
                surface_distance_m=0.80,
                planar_depth_m=0.80,
                bearing_deg=0.0,
                valid_pixels=int(daemon_mirror.det.mask.sum()),  # type: ignore[union-attr]
                backend="sam3",
                mask=daemon_mirror.det.mask,
                abstain=False,
                candidate_scores={"mirror": 0.90, "window with daylight": 0.88},
            )
            daemon_mirror.current_detections = [daemon_mirror.det]
            verifier_mirror = ObjectNavFinishVerifier(
                daemon=daemon_mirror,
                target_category="mirror",
                stop_radius_m=1.2,
                max_surface_distance_m=0.92,
                stop_advances_subtask=True,
                pre_stop_sensor_gate=True,
            )
            rm = verifier_mirror(ToolCall("m1", "finish_task", {"target_label": "mirror"}))
            self.assertFalse(rm.allowed)
            self.assertEqual(rm.reason, "confusable_class_override")

            # 5) 同帧高分噪声 mirror (0.90) 与清晰干净 mirror (0.80) 共存时，不被高分噪声候选误杀
            clean_mirror = GroundedDetection(
                det_id="V2",
                label="mirror",
                score=0.80,
                box_xyxy=(24.0, 18.0, 40.0, 44.0),
                local_xyz=(0.75, 0.0, 0.0),
                extent_xyz_m=(0.5, 0.5, 0.6),
                surface_distance_m=0.75,
                planar_depth_m=0.75,
                bearing_deg=0.0,
                valid_pixels=int(daemon_mirror.det.mask.sum()),  # type: ignore[union-attr]
                backend="sam3",
                mask=daemon_mirror.det.mask,
                abstain=False,
                candidate_scores={"mirror": 0.80},
            )
            daemon_mirror.memory.add_or_fuse_object(
                label="mirror", keyframe_id="kf_0001", local_xyz=[0.75, 0.0, 0.0],
                confidence=0.80, producer="sam3",
            )
            daemon_mirror.current_detections = [daemon_mirror.det, clean_mirror]
            rm_clean = verifier_mirror(ToolCall("m2", "finish_task", {"target_label": "mirror"}))
            self.assertTrue(rm_clean.allowed)
            self.assertEqual(rm_clean.reason, "subtask_stop")

            # 6) target_label_mismatch 应附带明确的恢复提示 hint
            rm_lbl = verifier_mirror(ToolCall("m3", "finish_task", {"target_label": "chair"}))
            self.assertFalse(rm_lbl.allowed)
            self.assertEqual(rm_lbl.reason, "target_label_mismatch")
            self.assertIn("target_label", rm_lbl.metadata.get("hint", ""))

    def test_strict_two_stage_and_stretch_viewpoint_tight_approach(self) -> None:
        """验证 strict 二阶段近距收紧至 0.15 m 与 stretch_viewpoint 配置文件行为。"""
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            daemon = _StrictVerifierFakeDaemon(out_dir, depth_val=1.0)
            daemon.memory.graph.objects.clear()
            daemon.memory.add_or_fuse_object(
                label="chair",
                keyframe_id="kf_0001",
                local_xyz=[1.0, 0.0, 0.4],
                confidence=0.95,
                producer="sam3",
            )
            captured_goals: list[list[float]] = []

            def _step_goal(goal_mem):
                captured_goals.append([float(v) for v in goal_mem])
                return {"status": "completed", "traveled_m": 0.6, "primitives": 3}

            # 1) strict_viewpoint 在 <= 1.25 m 近距时自动收缩至 0.15 m standoff
            tools_strict = build_agent_tools(
                daemon=daemon,
                active_target_getter=lambda: "chair",
                step_goal_fn=_step_goal,
                step_primitives_fn=lambda a, c: {"status": "completed", "primitives": c},
                approach_profile="strict_viewpoint",
            )
            t_strict = {sp.name: fn for sp, fn in tools_strict}
            t_strict["navigate_to"](ToolCall("n_near", "navigate_to", {"target_id": "M1"}))
            self.assertAlmostEqual(captured_goals[-1][0], 0.85, delta=0.05)

            g_res = t_strict["goto_pixel"](ToolCall("g_near", "goto_pixel", {"pixel_xy": [32, 8], "view": "front"}))
            self.assertAlmostEqual(captured_goals[-1][0], 0.85, delta=0.05)
            self.assertAlmostEqual(g_res.payload["pixel_query"]["effective_standoff_m"], 0.15, delta=1e-6)

            # 2) stretch_viewpoint 的 M* 与 goto_pixel 在 1.8 m 处保持相同 0.25 m 远距分界
            daemon_far = _StrictVerifierFakeDaemon(out_dir / "far", depth_val=1.8)
            daemon_far.memory.graph.objects.clear()
            daemon_far.memory.add_or_fuse_object(
                label="chair",
                keyframe_id="kf_0001",
                local_xyz=[1.8, 0.0, 0.4],
                confidence=0.95,
                producer="sam3",
            )
            tools_stretch = build_agent_tools(
                daemon=daemon_far,
                active_target_getter=lambda: "chair",
                step_goal_fn=_step_goal,
                step_primitives_fn=lambda a, c: {"status": "completed", "primitives": c},
                approach_profile="stretch_viewpoint",
            )
            t_stretch = {sp.name: fn for sp, fn in tools_stretch}
            t_stretch["navigate_to"](ToolCall("n_stretch_far", "navigate_to", {"target_id": "M1"}))
            self.assertAlmostEqual(captured_goals[-1][0], 1.55, delta=0.05)

            g_far = t_stretch["goto_pixel"](ToolCall("g_far", "goto_pixel", {"pixel_xy": [32, 8], "view": "front"}))
            self.assertAlmostEqual(g_far.payload["pixel_query"]["effective_standoff_m"], 0.25, delta=1e-6)
            self.assertAlmostEqual(captured_goals[-1][0], 1.55, delta=0.08)

            self.assertIn("Stretch Viewpoint Approach", build_agent_system_prompt(approach_profile="stretch_viewpoint"))


if __name__ == "__main__":
    unittest.main()
