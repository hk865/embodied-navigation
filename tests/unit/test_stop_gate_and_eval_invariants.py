from __future__ import annotations

import gzip
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from embodied_navigation.agent.adapters import habitat_official_episodes as official
from embodied_navigation.agent.adapters.habitat_runner.sim_helpers import (
    eval_gt_proximity, record_accepted_viewpoint_stop,
)
from embodied_navigation.agent.tools import verifiers


class StopGateTests(unittest.TestCase):
    def verifier(self, target='chair', *, enabled=True, limit=2):
        det = SimpleNamespace(label=target, surface_distance_m=0.4, score=0.9,
                              candidate_scores={}, local_xyz=(0.4, 0.0, 0.0), abstain=False)
        claim = SimpleNamespace(allowed=True, reason='verified', distance_m=0.4, to_dict=lambda: {})
        daemon = SimpleNamespace(agent_pose=lambda: ((0., 0., 0.), 0., (0., 0., 0.)),
                                 current_kf_id='kf', vision_has_seg=True, vision_backend='sam3',
                                 current_detections=[det], memory=SimpleNamespace(verify_stop_claim=Mock(return_value=claim)))
        callback = Mock()
        gate = verifiers.ObjectNavFinishVerifier(daemon=daemon, target_category=target,
                    stop_radius_m=1., max_surface_distance_m=0.6, stop_advances_subtask=True,
                    pre_stop_sensor_gate=enabled, max_pre_stop_rejects=limit, on_attempt_cb=callback)
        return gate, daemon, callback

    def test_budget_never_releases_a_far_or_unverified_stop(self):
        call = SimpleNamespace(arguments={})
        for limit in (0, 2):
            with self.subTest(limit=limit):
                gate, daemon, callback = self.verifier(limit=limit)
                with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(1.2, 0.)) as measure:
                    for count in range(1, 5):
                        result = gate(call)
                        self.assertFalse(result.allowed)
                        self.assertEqual(result.reason, 'target_surface_too_far')
                        self.assertEqual(result.metadata['stop_decision'], 'reject')
                        self.assertEqual(result.metadata['budget_exhausted'], count >= limit)
                        self.assertEqual(result.metadata['pre_stop_reject_count'], count)
                    daemon.current_kf_id = None
                    result = gate(call)
                    self.assertFalse(result.allowed)
                    self.assertEqual(result.reason, 'missing_current_keyframe')
                    self.assertTrue(result.metadata['budget_exhausted'])
                    callback.assert_not_called()
                    daemon.current_kf_id = 'new_kf'
                    measure.return_value = (0.4, 0.)
                    result = gate(call)
                    self.assertTrue(result.allowed)
                    self.assertEqual(result.metadata['stop_decision'], 'accept')
                    callback.assert_called_once_with(result)

    def test_disabled_gate_and_label_mismatch_have_distinct_decisions(self):
        gate, daemon, callback = self.verifier(enabled=False)
        wrong = gate(SimpleNamespace(arguments={'target_label': 'toilet'}))
        self.assertFalse(wrong.allowed)
        self.assertEqual(wrong.metadata['stop_decision'], 'reject')
        result = gate(SimpleNamespace(arguments={}))
        self.assertTrue(result.allowed)
        self.assertEqual(result.reason, 'subtask_stop')
        self.assertEqual(result.metadata['stop_decision'], 'bypassed_sensor_gate_disabled')
        daemon.memory.verify_stop_claim.assert_not_called()
        callback.assert_called_once_with(result)

    def test_competing_labels_respect_strict_category_identity(self):
        pairs = [('carpet', 'rug'), ('flower vase', 'vase'), ('flower vase', 'bowl'),
                 ('pillow', 'cushion'), ('boiler', 'water heater'), ('sofa', 'couch'),
                 ('tv', 'monitor'), ('television', 'monitor')]
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.4, 0.)):
            for left, right in pairs:
                for target, other in ((left, right), (right, left)):
                    for overlap in (False, True):
                        with self.subTest(target=target, other=other, overlap=overlap):
                            gate, daemon, _ = self.verifier(target)
                            candidate = daemon.current_detections[0]
                            if overlap:
                                daemon.current_detections.append(SimpleNamespace(**{**vars(candidate), 'label': other}))
                            else:
                                candidate.candidate_scores = {other: 0.92}
                            result = gate(SimpleNamespace(arguments={}))
                            self.assertEqual(result.allowed, verifiers.label_strict_match(target, other))
                            if not result.allowed:
                                self.assertEqual(result.reason, 'confusable_class_override')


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
                                    episodes = official._expand_goat_object_category_pool(episodes, enabled=True)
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
            with patch.object(official, '_run_official_benchmark_locked') as execute:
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
                    with self.subTest(fields=fields, requested=requested), patch.object(official, '_run_official_benchmark_locked') as execute:
                        run(fields, requested)
                        self.assertEqual(execute.call_args.kwargs['parity_profile'], frozen)
                with patch.object(official, '_run_official_benchmark_locked') as execute:
                    with self.assertRaisesRegex(ValueError, 'conflicts with frozen profile'):
                        run(fields, other)
                    execute.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'conflicts with frozen profile'):
                run({'official_profile_name': frozen, 'parity_profile': {'name': other}}, None)
            with patch.object(official, '_run_official_benchmark_locked') as execute:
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
        self.assertEqual(official._episode_sha256(ep_plain), legacy_sha)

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
        self.assertNotEqual(official._episode_sha256(ep_geom), legacy_sha)


if __name__ == '__main__':
    unittest.main()
