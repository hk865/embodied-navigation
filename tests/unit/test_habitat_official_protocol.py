from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
import gzip
import math
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from embodied_navigation.agent.adapters import habitat_official_episodes as official
from embodied_navigation.agent.adapters.habitat_runner.sim_helpers import eval_gt_proximity, record_accepted_viewpoint_stop
from embodied_navigation.agent.tools.habitat_scorer import replay_run_directory


class OfficialProtocolTests(unittest.TestCase):
    def load_goat(self, root, *, geometry=None, indexed=True, expand=False, mapping=False, inline=False):
        scene = 'hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb'
        goal = {'object_id': 'bed1', 'object_category': 'bed', 'position': [6., 0., 0.],
                'view_points': [{'agent_state': {'position': [0.1, 0., 0.]}}], **(geometry or {})}
        task = dict(goal, goal_type='object') if mapping else ['bed', 'object', goal]
        episode = {'episode_id': 'ep1', 'scene_id': scene, 'start_position': [0., 0., 0.],
                   'start_rotation': [0., 0., 0., 1.], 'tasks': [task]}
        if inline:
            episode['goals'] = [goal]
        data = {'episodes': [episode]}
        if indexed:
            data['goals_by_category'] = {Path(scene).name + '_bed': [goal, dict(goal, object_id='bed2')]}
        path = root / 'goat.json.gz'
        with gzip.open(path, 'wt', encoding='utf-8') as out:
            json.dump(data, out)
        return official.load_official_episodes(path, benchmark='goat', stop_radius_m=0.25,
                                              goat_object_category_pool=expand)

    def test_only_explicit_goal_geometry_produces_surface_samples(self):
        point = (4., 2., -3.)
        expected = tuple(official.hab_to_mem(point))
        box = {'min': list(point), 'max': [8., 4., -1.]}
        cases = [({}, False), ({'bbox': [0, 0, 100, 100]}, False),
                 ({'surface_points': [list(point)]}, True)]
        cases.extend(({key: box}, True) for key in ('bbox', 'bounding_box', 'object_bbox', 'aabb'))
        with tempfile.TemporaryDirectory() as tmp:
            for geometry, present in cases:
                with self.subTest(geometry=geometry):
                    st = self.load_goat(Path(tmp), geometry=geometry)[0].subtasks[0]
                    gt = official.official_subtask_to_private_gt([st])[st.subtask_id][0]
                    if present:
                        self.assertIn(expected, gt.surface_points_mem)
                    else:
                        self.assertEqual(gt.surface_points_mem, ())

    def test_distant_center_cannot_veto_an_official_viewpoint_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = self.load_goat(Path(tmp))[0].subtasks[0]
        goals = official.official_subtask_to_private_gt([st])[st.subtask_id]
        state = dict(stop_verified_gt=False, oracle_reached=False, first_stop_success=False, false_stops=0)
        euc, geo, _, _, _ = eval_gt_proximity(None, (0., 0., 0.), goals, 0.25,
                            on_sim_fn=lambda sim, fn: fn(sim), geodesic_dist_fn=lambda sim, a, b: math.dist(a, b))
        self.assertGreater(euc, 1.8)
        self.assertLess(geo, 0.25)
        record_accepted_viewpoint_stop(state, geo, 0.25, is_first=True)
        self.assertEqual(state, dict(stop_verified_gt=True, oracle_reached=True, first_stop_success=True, false_stops=0))
        for d in (0.26, math.inf):
            record_accepted_viewpoint_stop(state, d, 0.25, is_first=False)
        self.assertEqual(state['false_stops'], 2)

    def test_scene_pool_provenance_at_load_and_at_deferred_expansion(self):
        with tempfile.TemporaryDirectory() as tmp:
            for indexed in (False, True):
                for mapping in (False, True):
                    for inline in (False, True):
                        for expand in (False, True):
                            with self.subTest(indexed=indexed, mapping=mapping, inline=inline, expand=expand):
                                episodes = self.load_goat(Path(tmp), indexed=indexed, expand=expand,
                                                          mapping=mapping, inline=inline)
                                if not expand:
                                    self.assertEqual(episodes[0].subtasks[0].input_error, '')
                                    episodes = official.expand_goat_object_category_pool(episodes, enabled=True)
                                st = episodes[0].subtasks[0]
                                if indexed:
                                    self.assertEqual(st.input_error, '')
                                    self.assertEqual({g.object_id for g in st.goals}, {'bed1', 'bed2'})
                                else:
                                    self.assertEqual(st.input_error, 'missing_full_object_category_pool')
                                    self.assertIsNone(st.category_goal_pool)

    def _assert_invalid_frozen_profile(self, fields):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'episodes.json'
            manifest.write_text(json.dumps({'episodes': [], **fields}), encoding='utf-8')
            with patch.object(official, 'prepare_official_arm_locked', wraps=official.prepare_official_arm_locked) as execute:
                with self.assertRaisesRegex(ValueError, 'Invalid frozen parity profile'):
                    official.run_official_benchmark([], scene_dataset_config='scene.json',
                        output_dir=root / 'out', chat_client=None, episodes_manifest=manifest,
                        parity_profile='objectnav_v2_stretch')
                execute.assert_not_called()

    def test_manifest_rejects_string_instead_of_profile_object(self):
        self._assert_invalid_frozen_profile({'parity_profile': 'objectnav_v2_stretch'})

    def test_manifest_rejects_profile_object_without_name(self):
        self._assert_invalid_frozen_profile({'parity_profile': {}})

    def test_manifest_rejects_malformed_flat_profile_even_with_valid_nested_name(self):
        for key in ('official_profile_name', 'parity_profile_name'):
            for value in (None, 1, '  '):
                with self.subTest(key=key, value=value):
                    self._assert_invalid_frozen_profile({key: value, 'parity_profile': {'name': 'objectnav_v2_stretch'}})

    def test_manifest_controls_profile_before_run(self):
        frozen = 'objectnav_v2_stretch'
        other = 'hm3d_objectnav_v2'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'episodes.json'
            def run(fields, requested):
                manifest.write_text(json.dumps({'episodes': [], **fields}), encoding='utf-8')
                return official.run_official_benchmark([], scene_dataset_config='scene.json',
                           output_dir=root / 'out', chat_client=None, episodes_manifest=manifest,
                           parity_profile=requested)

            for fields in ({'official_profile_name': frozen}, {'parity_profile_name': frozen},
                           {'parity_profile': {'name': frozen}},
                           {'official_profile_name': frozen, 'parity_profile': {'name': frozen}}):
                for requested in (None, frozen):
                    with self.subTest(fields=fields, requested=requested), patch.object(official, 'prepare_official_arm_locked', wraps=official.prepare_official_arm_locked) as execute:
                        run(fields, requested)
                        self.assertEqual(execute.call_args.kwargs['parity_profile'], frozen)
                with patch.object(official, 'prepare_official_arm_locked', wraps=official.prepare_official_arm_locked) as execute:
                    with self.assertRaisesRegex(ValueError, 'conflicts with frozen profile'):
                        run(fields, other)
                    execute.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'conflicts with frozen profile'):
                run({'official_profile_name': frozen, 'parity_profile': {'name': other}}, None)
            with patch.object(official, 'prepare_official_arm_locked', wraps=official.prepare_official_arm_locked) as execute:
                run({}, None)
                self.assertIsNone(execute.call_args.kwargs['parity_profile'])

    def test_episode_sha256_preserves_legacy_fingerprint_and_hashes_surface_geometry(self):
        import hashlib
        from dataclasses import asdict

        goal_plain = official.OfficialGoalObject(
            object_id='o1',
            category='chair',
            position_hab=(1.0, 0.0, 2.0),
            view_points_hab=((0.5, 0.0, 1.5),),
        )
        ep_plain = official.OfficialEpisodeSpec(
            benchmark='objectnav_hm3d_v2',
            episode_id='ep1',
            scene_id='s.glb',
            scene_code='s',
            scene_dataset_config='cfg.json',
            start_position_hab=(0.0, 0.0, 0.0),
            start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
            subtasks=(
                official.OfficialSubtaskGoal(
                    subtask_index=1,
                    subtask_id='s1',
                    target_category='chair',
                    goal_type='object',
                    instruction='find chair',
                    goals=(goal_plain,),
                    stop_radius_m=0.25,
                    category_goal_pool=(goal_plain,),
                ),
            ),
        )
        legacy_payload = asdict(ep_plain)
        for st in legacy_payload['subtasks']:
            for key in ('goals', 'category_goal_pool'):
                for g in st[key]:
                    del g['surface_points_mem']
        legacy_sha = hashlib.sha256(
            json.dumps(legacy_payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
        ).hexdigest()
        self.assertEqual(official.episode_sha256(ep_plain), legacy_sha)

        goal_geom = official.OfficialGoalObject(
            object_id='o1',
            category='chair',
            position_hab=(1.0, 0.0, 2.0),
            view_points_hab=((0.5, 0.0, 1.5),),
            surface_points_mem=((1.0, 2.0, 0.5),),
        )
        ep_geom = official.OfficialEpisodeSpec(
            benchmark='objectnav_hm3d_v2',
            episode_id='ep1',
            scene_id='s.glb',
            scene_code='s',
            scene_dataset_config='cfg.json',
            start_position_hab=(0.0, 0.0, 0.0),
            start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
            subtasks=(
                official.OfficialSubtaskGoal(
                    subtask_index=1,
                    subtask_id='s1',
                    target_category='chair',
                    goal_type='object',
                    instruction='find chair',
                    goals=(goal_geom,),
                    stop_radius_m=0.25,
                    category_goal_pool=(goal_geom,),
                ),
            ),
        )
        self.assertNotEqual(official.episode_sha256(ep_geom), legacy_sha)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = self.root / "scenes" / "dataset.json"
        self.config.parent.mkdir()
        self.config.write_text("{}")
        self.scene = "00801-house/house.glb"
        self.episode = {
            "episode_id": "a", "scene_id": self.scene,
            "object_category": "seat", "start_position": [1, 0, 0],
            "start_rotation": [0, 0, 0, 1],
        }
        self.goal = {"object_id": 0, "position": [2, 0, 0], "view_points": [[1, 0, 0]]}

    def load(self, benchmark, *, episode=None, goals=None, **kwargs):
        path = self.root / "shard.json"
        path.write_text(json.dumps({
            "episodes": [self.episode if episode is None else episode],
            "goals_by_category": goals if goals is not None else {"seat": [self.goal]},
        }))
        return official.load_official_episodes(path, benchmark=benchmark, **kwargs)[0]

    def test_ovon_child_and_goat_modality_targets(self):
        targets = {"seat": [self.goal], "armchair": [dict(self.goal, object_id=1)]}
        ep = dict(self.episode, children_object_categories=["armchair"])
        ovon = self.load("hm3d_ovon", episode=ep, goals=targets)
        self.assertEqual([g.object_id for g in ovon.subtasks[0].goals], ["0", "1"])
        obj = self.load("objectnav_v2", episode=ep, goals=targets)
        self.assertEqual([g.object_id for g in obj.subtasks[0].goals], ["0"])

        camera = {"position": [1, 2, 3], "rotation": [0, 0, 0, 1], "hfov": 80}
        goals = {"seat": [dict(self.goal, image_goals=[camera, dict(camera, hfov=60)]),
                          dict(self.goal, object_id=1, lang_desc="padded")]}
        ep = dict(self.episode, tasks=[["seat", "object", 0], ["seat", "image", 0, 1],
                                       ["seat", "description", 1]])
        for pooled, expected in ((False, ["0"]), (True, ["0", "1"])):
            subs = self.load("goat", episode=ep, goals=goals, goat_object_category_pool=pooled).subtasks
            self.assertEqual([g.object_id for g in subs[0].goals], expected)
            self.assertEqual([g.object_id for g in subs[1].goals], ["0"])
            self.assertEqual(subs[1].image_goal_hfov_deg, 60)
            self.assertEqual([g.object_id for g in subs[2].goals], ["1"])
            self.assertTrue(all(not st.input_error for st in subs))
        for index in ("garbage", -1, 2):
            ep["tasks"] = [["seat", "image", 0, index]]
            sub = self.load("goat", episode=ep, goals=goals).subtasks[0]
            self.assertEqual(sub.input_error, "missing_or_invalid_image_index")
            self.assertIsNone(sub.image_goal_pos_hab)
        ep["tasks"] = [["seat", "image", 0, 0]]
        for invalid in (dict(camera, hfov=float("nan")), dict(camera, rotation=[0]*4)):
            goals["seat"][0]["image_goals"] = [invalid]
            self.assertEqual(self.load("goat", episode=ep, goals=goals).subtasks[0].input_error,
                             "invalid_reference_camera")

    def test_run_can_expand_category_pool_after_default_load(self):
        episode = dict(self.episode, tasks=[["seat", "object", 0]])
        goals = {"seat": [self.goal, dict(self.goal, object_id=1)]}
        ep = self.load("goat", episode=episode, goals=goals)
        self.assertEqual(len(ep.subtasks[0].goals), 1)
        seen = []

        class Runner:
            def run_sequential_episode(self, subtasks, *, private_gt_override, **kwargs):
                sid = subtasks[0].subtask_id
                seen.extend(g.object_id for g in private_gt_override[sid])
                return {"subtasks": [{"subtask_id": sid}]}

        with patch.object(official, "SharedHabitatSceneHost", return_value=nullcontext()):
            summary = official.run_official_benchmark(
                [ep], scene_dataset_config=self.config, output_dir=self.root / "run", chat_client=object(),
                benchmark="goat", max_workers=1, goat_object_category_pool=True,
                sim_factory_override=lambda scene: lambda: None, runner_factory_override=lambda **kw: Runner(),
            )
        self.assertTrue(summary["goat_object_category_pool"])
        self.assertEqual(seen, ["0", "1"])
        self.assertEqual(len(ep.subtasks[0].goals), 1)

    def test_invalid_coordinates_receive_receipts_without_starting_scene(self):
        goals = {"seat": [dict(self.goal, view_points=[[0, 0, float("nan")], ["broken", 1, 2]])]}
        bad = self.load("objectnav_v2", goals=goals)
        self.assertEqual(bad.subtasks[0].goals[0].view_points_hab, ())
        missing = self.load("objectnav_v2", episode=dict(self.episode, episode_id="b", start_position=None))
        self.assertIsNone(missing.start_position_hab)
        bad_center = self.load("objectnav_v2", goals={"seat": [dict(self.goal, position=[0, None, 0])]})
        self.assertEqual(bad_center.subtasks[0].input_error, "missing_or_invalid_object_position")
        out = self.root / "out"
        with patch.object(official, "SharedHabitatSceneHost") as host:
            summary = official.run_official_benchmark(
                [bad, missing], scene_dataset_config=self.config, output_dir=out,
                chat_client=object(), max_workers=1,
            )
            host.assert_not_called()
        self.assertEqual(summary["headline_metrics"]["n_denominator"], 2)
        self.assertEqual(self.receipt(out, bad)["subtasks"][0]["termination_reason"], "no_valid_official_viewpoints")
        self.assertEqual(self.receipt(out, missing)["error"], "invalid_episode_start")

    @staticmethod
    def receipt(out, ep):
        return json.loads(official.episode_artifact_path(out, ep).read_text())

    def test_scene_failure_manifest_resume_seed_and_profile(self):
        out = self.root / "out"
        a = self.load("objectnav_v2")
        b = replace(a, scene_code="00802", scene_id="00802-home/home.glb", episode_id="b")
        seeds = []

        class Client:
            model = "model-a"

        class Runner:
            def __init__(self, **kwargs):
                seeds.append(kwargs["seed"])

            def run_sequential_episode(self, subtasks, **kwargs):
                return {"subtasks": [{"subtask_id": subtasks[0].subtask_id, "valid_gt": True,
                                      "stop_called": True, "first_stop_gt_geo_m": 0.2,
                                      "first_stop_traveled_m": 3, "optimal_geodesic_m": 2}]}

        def sim(scene):
            if scene == a.scene_id:
                raise RuntimeError("bad scene")
            return lambda: None

        def run(episodes, **kwargs):
            with patch.object(official, "SharedHabitatSceneHost", return_value=nullcontext()):
                return official.run_official_benchmark(
                    episodes, scene_dataset_config=self.config, output_dir=out,
                    chat_client=client, max_workers=1, sim_factory_override=sim,
                    runner_factory_override=Runner, parity_profile="objectnav_v2_stretch", **kwargs,
                )

        client = Client()
        summary = run([a, b])
        self.assertEqual(summary["episodes_completed_ok"], 1)
        self.assertEqual(summary["executor_mode"], "privileged_navmesh_follower")
        self.assertEqual(summary["headline_column"], "vp_geo_0_1m")
        self.assertEqual(summary["headline_metrics"], summary["vp_geo_0_1m"])
        self.assertEqual(summary["headline_metrics"]["sr"], 0.0)
        self.assertEqual(summary["vp_geo_0_25m"]["sr"], 0.5)
        self.assertIn("scene_initialization_failed", self.receipt(out, a)["error"])
        receipt = self.receipt(out, b)
        self.assertEqual(receipt["subtasks"][0]["headline_metrics"], receipt["subtasks"][0]["official_parity"]["vp_geo_0_1m"])
        self.assertEqual(len(json.loads((out / "manifest.json").read_text())["planned_subtasks"]), 2)

        ledger = replay_run_directory(out)["denominator_reconciliation"]["subtask_receipts"]
        self.assertEqual({item["status"] for item in ledger}, {"read"})
        self.assertEqual({item["report_paths"][0] for item in ledger}, {
            "episodes/00801/a.json", "episodes/00802/b.json",
        })
        first_seed = seeds[0]
        run([b])
        self.assertEqual(seeds, [first_seed])
        client.model = "model-b"
        run([b])
        run([b], vision_score_threshold=0.65)
        changed = replace(b, subtasks=(replace(b.subtasks[0], max_primitive_steps=7),))
        run([changed], vision_score_threshold=0.65)
        self.assertEqual(seeds, [first_seed] * 4)
        run([changed], seed=43)
        self.assertNotEqual(seeds[-1], first_seed)

    def test_duplicate_scene_episode_ids_preserve_unique_files_and_replay_denominator(self):
        """验证同场景重复 episode_id 写盘不互相覆盖，且离线回放与断点续跑 100% 对账。"""
        out = self.root / "dup_out"
        ep1 = self.load("objectnav_v2")
        ep2 = replace(ep1, start_position_hab=(2.0, 0.0, 0.0))
        ep3 = replace(ep1, start_position_hab=(3.0, 0.0, 0.0))
        ran_starts: list[tuple[float, ...]] = []

        class Client:
            model = "model-dup"

        class Runner:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def run_sequential_episode(self, subtasks, *, start_hab, **kwargs):
                ran_starts.append(tuple(float(v) for v in start_hab))
                return {"subtasks": [{"subtask_id": subtasks[0].subtask_id, "valid_gt": True,
                                      "stop_called": True, "first_stop_gt_geo_m": 0.08,
                                      "first_stop_traveled_m": 2.0, "optimal_geodesic_m": 2.0}]}

        with patch.object(official, "SharedHabitatSceneHost", return_value=nullcontext()):
            summary = official.run_official_benchmark(
                [ep1, ep2, ep3],
                scene_dataset_config=self.config,
                output_dir=out,
                chat_client=Client(),
                benchmark="objectnav_v2",
                max_workers=1,
                pre_stop_sensor_gate=True,
                sim_factory_override=lambda scene: lambda: None,
                runner_factory_override=lambda **kw: Runner(**kw),
            )
        self.assertEqual(summary["episodes_completed_ok"], 3)
        self.assertFalse(summary["pre_stop_sensor_gate"])
        self.assertEqual(len(ran_starts), 3)
        self.assertTrue((out / "episodes/00801/a.json").is_file())
        self.assertTrue((out / "episodes/00801/a__dup2.json").is_file())
        self.assertTrue((out / "episodes/00801/a__dup3.json").is_file())

        replay = replay_run_directory(out)
        denom = replay["denominator_reconciliation"]
        self.assertEqual((denom["subtasks_planned"], denom["subtasks_read"], denom["subtasks_valid_gt"]), (3, 3, 3))
        self.assertEqual({r["status"] for r in denom["subtask_receipts"]}, {"read"})
        self.assertEqual(
            {r["report_paths"][0] for r in denom["subtask_receipts"]},
            {"episodes/00801/a.json", "episodes/00801/a__dup2.json", "episodes/00801/a__dup3.json"},
        )

        # 断点续跑时全部 3 个去重槽位均应命中缓存、零重跑
        with patch.object(official, "SharedHabitatSceneHost", return_value=nullcontext()):
            official.run_official_benchmark(
                [ep1, ep2, ep3],
                scene_dataset_config=self.config,
                output_dir=out,
                chat_client=Client(),
                benchmark="objectnav_v2",
                max_workers=1,
                pre_stop_sensor_gate=True,
                resume=True,
                sim_factory_override=lambda scene: lambda: None,
                runner_factory_override=lambda **kw: Runner(**kw),
            )
        self.assertEqual(len(ran_starts), 3)

        # 验证乱序后的 manifest 若尚未覆盖磁盘旧报告，或配置 run_config_sha256 变更时，replay_run_directory 均标为 stale
        man = json.loads((out / "manifest.json").read_text())
        swapped = list(man["planned_subtasks"])
        swapped[0]["episode_sha256"], swapped[1]["episode_sha256"] = (
            swapped[1]["episode_sha256"], swapped[0]["episode_sha256"]
        )
        swapped[2]["run_config_sha256"] = "cfg_changed_sha"
        (out / "manifest.json").write_text(json.dumps({"planned_subtasks": swapped}))
        stale_replay = replay_run_directory(out)
        stale_statuses = {r["episode_id"]: r["status"] for r in stale_replay["denominator_reconciliation"]["subtask_receipts"]}
        self.assertEqual(stale_statuses, {"a": "stale", "a__dup2": "stale", "a__dup3": "stale"})
        # 过期 stale 旧报告不得污染逐场景 per_scene 指标
        self.assertEqual(stale_replay["per_scene"]["episodes/00801/a.json"]["parity"]["n_included"], 0)
        self.assertEqual(stale_replay["per_scene"]["episodes/00801/a__dup3.json"]["parity"]["n_included"], 0)

        # 验证跨场景同分隔符 (a/b__c vs a__b/c) 与字面量 a_b__dup2 的会话目录和 session_id 严格隔离
        col_out = self.root / "col_out"
        ep_s1 = replace(ep1, episode_id="a/b", start_position_hab=(1.0, 0.0, 0.0))
        ep_s2 = replace(ep1, episode_id="a/b", start_position_hab=(2.0, 0.0, 0.0))
        ep_s3 = replace(ep1, episode_id="a_b__dup2", start_position_hab=(3.0, 0.0, 0.0))
        ep_s4 = replace(ep1, scene_code="a", scene_id="a-house/h.glb", episode_id="b__c")
        ep_s5 = replace(ep1, scene_code="a__b", scene_id="a__b-house/h.glb", episode_id="c")
        seen_sessions: list[tuple[str, str]] = []

        class SessRunner(Runner):
            def run_sequential_episode(self, subtasks, *, session_id=None, **kwargs):
                seen_sessions.append((str(self.kwargs["output_dir"].name), str(session_id)))
                return super().run_sequential_episode(subtasks, **kwargs)

        with patch.object(official, "SharedHabitatSceneHost", return_value=nullcontext()):
            official.run_official_benchmark(
                [ep_s1, ep_s2, ep_s3, ep_s4, ep_s5],
                scene_dataset_config=self.config,
                output_dir=col_out,
                chat_client=Client(),
                benchmark="objectnav_v2",
                max_workers=1,
                sim_factory_override=lambda scene: lambda: None,
                runner_factory_override=lambda **kw: SessRunner(**kw),
            )
        self.assertEqual(len({d for d, _ in seen_sessions}), 5)
        self.assertEqual(len({sid for _, sid in seen_sessions}), 5)
