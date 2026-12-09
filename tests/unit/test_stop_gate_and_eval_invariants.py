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

    @staticmethod
    def _memory_store_with_keyframes(*kf_entries, same_floor_dz_m: float = 1.0):
        """构造带关键帧位姿（支持自定义偏航角）的真实层级记忆，用于分形态停前测距端到端单测。"""
        import numpy as np
        from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory import (
            HierarchicalMemoryStore,
        )
        from embodied_navigation.localization_mapping.semantic_mapping.scene_graph import (
            KeyframeSceneGraph,
        )

        graph = KeyframeSceneGraph()
        for entry in kf_entries:
            if len(entry) == 3:
                kf_id, xyz, yaw_rad = entry
            else:
                kf_id, xyz = entry
                yaw_rad = 0.0
            pose = np.eye(4, dtype=np.float64)
            c_y, s_y = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
            pose[0, 0], pose[0, 1] = c_y, -s_y
            pose[1, 0], pose[1, 1] = s_y, c_y
            pose[:3, 3] = [float(v) for v in xyz]
            graph.add_keyframe(kf_id, pose, rgb_path=f'{kf_id}.png')
        return HierarchicalMemoryStore(
            graph, default_stop_radius_m=0.9, same_floor_dz_m=same_floor_dz_m
        )

    def test_elevated_wall_mirror_passes_with_2d_horizontal_distance_and_rejects_wrong_floor_or_far(self):
        """墙镜水平 0.17m、高度差 1.33m 在 stop_radius_m=0.9 下正常通过；跨层、超 2m 硬上限或 3m 远距仍须拦截。"""
        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        store.add_or_fuse_object(
            label='mirror',
            keyframe_id='kf1',
            local_xyz=[0.17, 0.0, 1.33],
            local_extent_xyz=(0.1, 0.8, 1.0),
            confidence=0.91,
            producer='sam3',
        )
        det = SimpleNamespace(
            label='mirror',
            surface_distance_m=0.17,
            score=0.91,
            candidate_scores={'mirror': 0.91},
            local_xyz=(0.17, 0.0, 1.33),
            abstain=False,
        )
        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1',
            vision_has_seg=True,
            vision_backend='sam3',
            current_detections=[det],
            memory=store,
        )
        gate_attempts = []
        stop_attempts = []
        gate = verifiers.ObjectNavFinishVerifier(
            daemon=daemon,
            target_category='mirror',
            stop_radius_m=0.9,
            max_surface_distance_m=0.92,
            stop_advances_subtask=True,
            pre_stop_sensor_gate=True,
            max_pre_stop_rejects=2,
            on_attempt_cb=stop_attempts.append,
            on_gate_attempt_cb=gate_attempts.append,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.17, 0.0)):
            res_ok = gate(SimpleNamespace(arguments={'target_label': 'mirror'}))
        self.assertTrue(res_ok.allowed)
        self.assertEqual(res_ok.metadata['stop_decision'], 'accept')
        self.assertEqual(res_ok.metadata['distances']['metric_used'], 'horizontal_2d_elevated')
        self.assertAlmostEqual(res_ok.metadata['distances']['base_to_horizontal_2d_m'], 0.17, places=2)
        self.assertGreater(res_ok.metadata['distances']['base_to_anchor_3d_m'], 1.30)
        self.assertEqual(len(gate_attempts), 1)
        self.assertEqual(len(stop_attempts), 1)

        # P2-1 验证：同一 memory 紧接着在另一题触发 target_label_mismatch，绝不得泄漏上一题镜子的距离。
        gate_next = verifiers.ObjectNavFinishVerifier(
            daemon=daemon,
            target_category='chair',
            stop_radius_m=0.9,
            stop_advances_subtask=True,
            pre_stop_sensor_gate=True,
        )
        r_mismatch = gate_next(SimpleNamespace(arguments={'target_label': 'toilet'}))
        self.assertFalse(r_mismatch.allowed)
        self.assertEqual(r_mismatch.reason, 'target_label_mismatch')
        self.assertIsNone(r_mismatch.metadata['distances']['base_to_horizontal_2d_m'])
        self.assertIsNone(r_mismatch.metadata['distances']['base_to_anchor_3d_m'])
        self.assertIsNone(r_mismatch.metadata['distances']['base_to_footprint_2d_m'])

        # 负例 1（P1-2 非默认层差）：即便 same_floor_dz_m=3.5，高度差 2.3m > 2.0m 硬上限仍须拦截。
        store_loose_dz = self._memory_store_with_keyframes(
            ('kf_hi', (0.0, 0.0, 0.0)), same_floor_dz_m=3.5
        )
        store_loose_dz.add_or_fuse_object(
            label='mirror',
            keyframe_id='kf_hi',
            local_xyz=[0.17, 0.0, 2.3],
            confidence=0.9,
            producer='sam3',
        )
        ver_hi = store_loose_dz.verify_stop_claim(
            [0.0, 0.0, 0.0],
            target_label='mirror',
            stop_radius_m=0.9,
            require_current_keyframe_id='kf_hi',
        )
        self.assertFalse(ver_hi.allowed)
        self.assertEqual(ver_hi.reason, 'different_floor_z_mismatch')

        # 负例 2（P2-6 未舍入阈值比较）：0.9004m > 0.900m 绝不可因四舍五入绕过 0.900m 门控。
        store_eps = self._memory_store_with_keyframes(('kf_eps', (0.0, 0.0, 0.0)))
        store_eps.add_or_fuse_object(
            label='mirror',
            keyframe_id='kf_eps',
            local_xyz=[0.9004, 0.0, 1.2],
            confidence=0.9,
            producer='sam3',
        )
        ver_eps = store_eps.verify_stop_claim(
            [0.0, 0.0, 0.0],
            target_label='mirror',
            stop_radius_m=0.9,
            require_current_keyframe_id='kf_eps',
        )
        self.assertFalse(ver_eps.allowed)
        self.assertEqual(ver_eps.reason, 'target_beyond_stop_radius')

        # 负例 3：同层但水平距离 3.0m 远距墙镜必须被拦截，且达上限后输出强制重规划信号、0 次正式 STOP。
        store_far = self._memory_store_with_keyframes(('kf_far', (0.0, 0.0, 0.0)))
        store_far.add_or_fuse_object(
            label='mirror',
            keyframe_id='kf_far',
            local_xyz=[3.0, 0.0, 1.33],
            confidence=0.9,
            producer='sam3',
        )
        daemon_far = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf_far',
            vision_has_seg=True,
            vision_backend='sam3',
            current_detections=[],
            memory=store_far,
        )
        far_cb = Mock()
        gate_far = verifiers.ObjectNavFinishVerifier(
            daemon=daemon_far,
            target_category='mirror',
            stop_radius_m=0.9,
            max_surface_distance_m=0.92,
            stop_advances_subtask=True,
            pre_stop_sensor_gate=True,
            max_pre_stop_rejects=2,
            on_attempt_cb=far_cb,
        )
        for idx in range(1, 5):
            r_far = gate_far(SimpleNamespace(arguments={'target_label': 'mirror'}))
            self.assertFalse(r_far.allowed)
            self.assertEqual(r_far.reason, 'target_beyond_stop_radius')
            self.assertEqual(r_far.metadata['stop_decision'], 'reject')
            if idx >= 2:
                self.assertEqual(r_far.metadata['gate_state'], 'reject_exhausted')
                self.assertTrue(r_far.metadata['force_replan_or_abort'])
                self.assertEqual(r_far.metadata['terminal_guidance'], 'abort_or_replan')
        far_cb.assert_not_called()

    def test_flat_floor_carpet_true_intersection_vs_outside_and_confusor_and_rotated_footprint(self):
        """P1-1 & P1-2：地毯 0m 真实相交通过（保留独立实测表面距）、0.8m 未相交拦截、重叠 rug 拦截、旋转 90° 地毯按真实朝向算足印。"""
        store = self._memory_store_with_keyframes(
            ('kf_seen', (0.0, 0.0, 0.0)),
            ('kf_on', (0.8, 0.1, 0.0)),
            ('kf_outside', (-0.7, 0.0, 0.0)),
        )
        store.add_or_fuse_object(
            label='carpet',
            keyframe_id='kf_seen',
            local_xyz=[1.1, 0.0, 0.02],
            local_extent_xyz=(2.0, 1.6, 0.05),
            confidence=0.88,
            producer='sam3',
        )
        # 用例 1（0m 真重叠）：机器人踩在地毯内，平视前相机看不到脚下地毯 -> 放行。
        daemon_on = SimpleNamespace(
            agent_pose=lambda: ((0.8, 0.1, 0.0), 0.0, (0.8, 0.1, 0.0)),
            current_kf_id='kf_on',
            vision_has_seg=True,
            vision_backend='sam3',
            current_detections=[],
            memory=store,
        )
        stop_cb = Mock()
        gate_on = verifiers.ObjectNavFinishVerifier(
            daemon=daemon_on,
            target_category='carpet',
            stop_radius_m=0.9,
            max_surface_distance_m=0.92,
            stop_advances_subtask=True,
            pre_stop_sensor_gate=True,
            max_pre_stop_rejects=2,
            on_attempt_cb=stop_cb,
        )
        res_on = gate_on(SimpleNamespace(arguments={'target_label': 'carpet'}))
        self.assertTrue(res_on.allowed)
        self.assertTrue(res_on.metadata.get('floor_footprint_accepted'))
        self.assertEqual(res_on.metadata['distances']['base_to_footprint_2d_m'], 0.0)
        stop_cb.assert_called_once_with(res_on)

        # 用例 1b（真实踩上 + 前视仅见远端边缘 1.35m）：允许放行，且实测表面距 1.35m 与足印距 0.0m 独立保留不互盖。
        det_far_edge = SimpleNamespace(
            label='carpet',
            surface_distance_m=1.35,
            score=0.86,
            candidate_scores={'carpet': 0.86},
            local_xyz=(0.3, -0.1, 0.02),
            abstain=False,
        )
        daemon_on.current_detections = [det_far_edge]
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(1.35, 0.0)):
            res_edge = gate_on(SimpleNamespace(arguments={'target_label': 'carpet'}))
        self.assertTrue(res_edge.allowed)
        self.assertAlmostEqual(res_edge.metadata['measured_surface_m'], 1.35, places=2)
        self.assertEqual(res_edge.metadata['distances']['base_to_surface_m'], 1.35)
        self.assertEqual(res_edge.metadata['distances']['base_to_footprint_2d_m'], 0.0)

        # 用例 2（0.8m 不重叠）：距地毯边界 0.8m（虽 <= 0.9m 半径，但 > 0.15m 足印相交容差）且无当前帧检测 -> 必须拦截！
        daemon_out = SimpleNamespace(
            agent_pose=lambda: ((-0.7, 0.0, 0.0), 0.0, (-0.7, 0.0, 0.0)),
            current_kf_id='kf_outside',
            vision_has_seg=True,
            vision_backend='sam3',
            current_detections=[],
            memory=store,
        )
        gate_out = verifiers.ObjectNavFinishVerifier(
            daemon=daemon_out,
            target_category='carpet',
            stop_radius_m=0.9,
            max_surface_distance_m=0.92,
            stop_advances_subtask=True,
            pre_stop_sensor_gate=True,
            max_pre_stop_rejects=2,
        )
        res_out = gate_out(SimpleNamespace(arguments={'target_label': 'carpet'}))
        self.assertFalse(res_out.allowed)
        self.assertEqual(res_out.reason, 'requires_current_frame_visual_confirmation')

        # 用例 3（真重叠但当前帧出现同位置高分错物 rug）：历史足印绝不可覆盖当前帧反证 -> 拦截 confusable_class_override！
        daemon_on.current_detections = [
            SimpleNamespace(
                label='rug',
                surface_distance_m=0.35,
                score=0.91,
                candidate_scores={'rug': 0.91},
                local_xyz=(0.3, -0.1, 0.02),
                abstain=False,
            )
        ]
        res_rug = gate_on(SimpleNamespace(arguments={'target_label': 'carpet'}))
        self.assertFalse(res_rug.allowed)
        self.assertEqual(res_rug.reason, 'confusable_class_override')

        # 用例 4（P1-2 旋转 90° 狭长地毯）：局部尺寸 (3.0, 0.6, 0.05) 在 +90° 朝向下世界 X 跨度 0.6m、Y 跨度 3.0m。
        store_rot = self._memory_store_with_keyframes(
            ('kf_rot', (0.0, 0.0, 0.0), math.pi / 2.0),
            ('kf_short_out', (1.0, 0.0, 0.0), 0.0),
            ('kf_long_in', (0.0, 1.4, 0.0), 0.0),
        )
        store_rot.add_or_fuse_object(
            label='carpet',
            keyframe_id='kf_rot',
            local_xyz=[0.0, 0.0, 0.02],
            local_extent_xyz=(3.0, 0.6, 0.05),
            confidence=0.9,
            producer='sam3',
        )
        # 在世界 X=1.0（短轴外 0.7m）处必须拒绝，不得因轴向颠倒误判 0m！
        ver_short_out = store_rot.verify_stop_claim(
            [1.0, 0.0, 0.0],
            target_label='carpet',
            stop_radius_m=0.9,
            require_current_keyframe_id='kf_short_out',
        )
        self.assertFalse(ver_short_out.allowed)
        self.assertEqual(ver_short_out.reason, 'requires_current_frame_visual_confirmation')
        self.assertAlmostEqual(float(ver_short_out.distance_m), 0.7, places=2)
        # 在世界 Y=1.4（长轴内部 0m）处允许足印相交通过！
        ver_long_in = store_rot.verify_stop_claim(
            [0.0, 1.4, 0.0],
            target_label='carpet',
            stop_radius_m=0.9,
            require_current_keyframe_id='kf_long_in',
        )
        self.assertTrue(ver_long_in.allowed)
        self.assertEqual(ver_long_in.range_source, 'floor_footprint_overlap')

    def test_near_obstacle_with_far_surface_and_none_max_surface_still_rejects(self):
        """P1-2：内存判近但实测表面远超 stop_radius_m 时，即便前方有近障碍或 max_surface_distance_m=None 仍须拒停。"""
        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        store.add_or_fuse_object(
            label='chair',
            keyframe_id='kf1',
            local_xyz=[0.5, 0.0, 0.0],
            confidence=0.9,
            producer='sam3',
        )
        det = SimpleNamespace(
            label='chair',
            surface_distance_m=2.2,
            score=0.9,
            candidate_scores={'chair': 0.9},
            local_xyz=(0.5, 0.0, 0.0),
            abstain=False,
        )
        occ_blocked = SimpleNamespace(
            swept_clearance=lambda pos, hdg: {'obstacle_m': 0.20, 'verified_free_m': 0.15}
        )
        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1',
            vision_has_seg=True,
            vision_backend='sam3',
            current_detections=[det],
            occ_grid=occ_blocked,
            memory=store,
        )
        # 场景 A：前方 0.20m 有近障碍，但实测目标表面 2.2m > stop_radius_m=0.9m -> 报告不可达并拒停。
        gate_obs = verifiers.ObjectNavFinishVerifier(
            daemon=daemon,
            target_category='chair',
            stop_radius_m=0.9,
            max_surface_distance_m=0.6,
            min_forward_clearance_m=0.4,
            stop_advances_subtask=True,
            pre_stop_sensor_gate=True,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(2.2, 0.0)):
            r_obs = gate_obs(SimpleNamespace(arguments={'target_label': 'chair'}))
        self.assertFalse(r_obs.allowed)
        self.assertEqual(r_obs.reason, 'target_surface_unreachable_behind_obstacle')
        self.assertTrue(r_obs.metadata.get('blocked_by_obstacle'))

        # 场景 B：max_surface_distance_m=None 且无障碍，实测表面 2.2m > stop_radius_m=0.9m -> 同样拒停。
        daemon.occ_grid = None
        gate_none = verifiers.ObjectNavFinishVerifier(
            daemon=daemon,
            target_category='chair',
            stop_radius_m=0.9,
            max_surface_distance_m=None,
            stop_advances_subtask=True,
            pre_stop_sensor_gate=True,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(2.2, 0.0)):
            r_none = gate_none(SimpleNamespace(arguments={'target_label': 'chair'}))
        self.assertFalse(r_none.allowed)
        self.assertEqual(r_none.reason, 'target_surface_too_far')

    def test_extended_confusables_head_noun_and_morphology_invariants(self):
        """P1-8 & P2-6：验证复合词中心名词边界（拒 table lamp/mirror frame/floor mattress）、形态学词形与扩展高混淆对。"""
        from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
            classify_target_morphology,
            label_morphology_match,
            normalize_morphology_token,
        )

        # 合法复数与边界词形（photos/movies/mattresses/stoves/gloves/shelves）。
        self.assertTrue(label_morphology_match('mirror', 'mirrors'))
        self.assertTrue(label_morphology_match('shelf', 'shelves'))
        self.assertTrue(label_morphology_match('floor mat', 'floor mats'))
        self.assertTrue(label_morphology_match('photo', 'photos'))
        self.assertEqual(normalize_morphology_token('photos'), 'photo')
        self.assertEqual(normalize_morphology_token('movies'), 'movie')
        self.assertEqual(normalize_morphology_token('mattresses'), 'mattress')
        self.assertEqual(normalize_morphology_token('stoves'), 'stove')
        self.assertEqual(normalize_morphology_token('gloves'), 'glove')
        self.assertEqual(normalize_morphology_token('glass'), 'glass')
        self.assertEqual(normalize_morphology_token('clothes'), 'clothes')
        self.assertEqual(classify_target_morphology('photos'), 'elevated_wall')

        # P1-8 核心反例：同词复合名词与子串绝不可误匹配或误享足印豁免。
        self.assertFalse(label_morphology_match('table', 'table lamp'))
        self.assertFalse(label_morphology_match('mirror', 'mirror frame'))
        self.assertFalse(label_morphology_match('floor mat', 'floor mattress'))
        self.assertEqual(classify_target_morphology('floor mattress'), 'standard')
        self.assertEqual(classify_target_morphology('floor mat'), 'flat_floor')
        self.assertTrue(label_morphology_match('mirror', 'wall mirror'))
        self.assertTrue(label_morphology_match('mirror', 'mirror with silver frame'))
        self.assertFalse(label_morphology_match('mirror', 'window'))
        self.assertFalse(label_morphology_match('island', 'cabinet'))
        self.assertFalse(label_morphology_match('flower vase', 'decorative vase'))

        # 单个检测自身标签为混淆复合词（如 bedside table 冒充 table）即使无竞争分数也必须拦截。
        gate_tbl, daemon_tbl, _ = self.verifier('table', limit=2)
        daemon_tbl.current_detections[0].label = 'bedside table'
        daemon_tbl.current_detections[0].candidate_scores = {}
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.4, 0.0)):
            r_bedside = gate_tbl(SimpleNamespace(arguments={'target_label': 'table'}))
        self.assertFalse(r_bedside.allowed)
        self.assertEqual(r_bedside.reason, 'confusable_class_override')

        # 扩展高混淆对负例：重复 4 次均稳定拦截且不触发正式 STOP。
        confusable_cases = [
            ('mirror', 'window'),
            ('island', 'cabinet'),
            ('flower vase', 'decorative vase'),
            ('flowerpot', 'potted plant'),
            ('microwave', 'toaster'),
            ('microwave', 'small appliance'),
            ('carpet', 'rug'),
        ]
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.4, 0.0)):
            for target, confusor in confusable_cases:
                with self.subTest(target=target, confusor=confusor):
                    gate, daemon, cb = self.verifier(target, limit=2)
                    daemon.current_detections[0].candidate_scores = {target: 0.85, confusor: 0.88}
                    for attempt in range(1, 5):
                        res = gate(SimpleNamespace(arguments={'target_label': target}))
                        self.assertFalse(res.allowed)
                        self.assertEqual(res.reason, 'confusable_class_override')
                        self.assertEqual(res.metadata['next_action'], 'REACQUIRE_TARGET')
                        if attempt >= 2:
                            self.assertTrue(res.metadata['budget_exhausted'])
                            self.assertEqual(res.metadata['gate_state'], 'reject_exhausted')
                            self.assertTrue(res.metadata['force_replan_or_abort'])
                            self.assertEqual(res.metadata['terminal_guidance'], 'abort_or_replan')
                    cb.assert_not_called()

    def test_p0_1_fixed_evidence_never_auto_submits_stop_across_26_calls(self):
        """P0-1：固定缺失视觉证据连调 26 次，正式 STOP 回调必须为 0 且第 2 次起输出 reject_exhausted/force_replan_or_abort；仅真实新证据可解锁。"""
        store = self._memory_store_with_keyframes(
            ('kf1', (0.0, 0.0, 0.0)),
            ('kf2', (0.0, 0.0, 0.0)),
            ('kf3', (0.0, 0.0, 0.0)),
        )
        store.add_or_fuse_object(
            label='mirror',
            keyframe_id='kf1',
            local_xyz=[0.35, 0.1, 1.25],
            confidence=0.90,
            producer='sam3',
        )
        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf2',
            vision_has_seg=True,
            vision_backend='sam3',
            current_detections=[],
            memory=store,
        )
        stop_attempts = []
        all_attempts = []
        gate = verifiers.ObjectNavFinishVerifier(
            daemon=daemon,
            target_category='mirror',
            stop_radius_m=0.9,
            max_surface_distance_m=0.92,
            stop_advances_subtask=True,
            pre_stop_sensor_gate=True,
            max_pre_stop_rejects=2,
            on_attempt_cb=stop_attempts.append,
            on_gate_attempt_cb=all_attempts.append,
        )
        for idx in range(1, 27):
            res = gate(SimpleNamespace(arguments={'target_label': 'mirror'}))
            self.assertFalse(res.allowed)
            self.assertEqual(res.reason, 'requires_current_frame_visual_confirmation')
            self.assertEqual(res.metadata['stop_decision'], 'reject')
            self.assertEqual(res.metadata['same_evidence_reject_count'], idx)
            if idx == 1:
                self.assertEqual(res.metadata['gate_state'], 'reject_retry')
                self.assertFalse(res.metadata['force_replan_or_abort'])
                self.assertEqual(res.metadata['next_action'], 'TURN_TO_TARGET')
            else:
                self.assertEqual(res.metadata['gate_state'], 'reject_exhausted')
                self.assertTrue(res.metadata['reject_exhausted'])
                self.assertTrue(res.metadata['budget_exhausted'])
                self.assertTrue(res.metadata['force_replan_or_abort'])
                self.assertEqual(res.metadata['terminal_guidance'], 'abort_or_replan')
                self.assertEqual(res.metadata['next_action'], 'REACQUIRE_TARGET')
        # 26 次固定证据调用：正式 STOP 回调必须严格为 0，全量尝试审计准确记为 26。
        self.assertEqual(len(stop_attempts), 0)
        self.assertEqual(len(all_attempts), 26)
        self.assertEqual(gate.total_finish_attempts, 26)

        # 获取真正新的当前帧 kf3 实测验证后，才允许提交正式 STOP（仅触发 1 次 on_attempt_cb）。
        store.add_or_fuse_object(
            label='mirror',
            keyframe_id='kf3',
            local_xyz=[0.35, 0.1, 1.25],
            confidence=0.92,
            producer='sam3',
        )
        daemon.current_kf_id = 'kf3'
        daemon.current_detections = [
            SimpleNamespace(
                label='mirror',
                surface_distance_m=0.35,
                score=0.92,
                candidate_scores={'mirror': 0.92},
                local_xyz=(0.35, 0.1, 1.25),
                abstain=False,
            )
        ]
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.35, 0.0)):
            r_ok = gate(SimpleNamespace(arguments={'target_label': 'mirror'}))
        self.assertTrue(r_ok.allowed)
        self.assertEqual(r_ok.metadata['stop_decision'], 'accept')
        self.assertEqual(r_ok.metadata['gate_state'], 'accepted')
        self.assertEqual(len(stop_attempts), 1)
        self.assertIs(stop_attempts[0], r_ok)

    def test_p0_2_low_score_detection_never_bypasses_hard_preconditions_or_auto_accepts(self):
        """P0-2：近处低分同类检测绝不得绕过缺帧、未知 ID、跨层、远距或低分硬拦截，重复调用正式 STOP 回调恒为 0。"""
        low_det = SimpleNamespace(
            label='mirror',
            surface_distance_m=0.20,
            score=0.20,
            candidate_scores={'mirror': 0.20},
            local_xyz=(0.20, 0.0, 1.20),
            abstain=False,
        )
        # 1) kf_id is None + 低分近检 -> 必须先报 missing_current_keyframe。
        store_base = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        obj_near, _ = store_base.add_or_fuse_object(
            label='mirror', keyframe_id='kf1', local_xyz=[0.20, 0.0, 1.20], confidence=0.20, producer='sam3'
        )
        cb = Mock()
        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id=None,
            vision_has_seg=True,
            vision_backend='sam3',
            current_detections=[low_det],
            memory=store_base,
        )
        gate = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='mirror', stop_radius_m=0.9,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, max_pre_stop_rejects=2, on_attempt_cb=cb,
        )
        for _ in range(4):
            r = gate(SimpleNamespace(arguments={'target_label': 'mirror'}))
            self.assertFalse(r.allowed)
            self.assertEqual(r.reason, 'missing_current_keyframe')

        # 2) 不存在的 object_id + 低分近检 -> 必须报 unknown_target_object_id。
        daemon.current_kf_id = 'kf1'
        for _ in range(4):
            r = gate(SimpleNamespace(arguments={'target_label': 'mirror', 'object_id': 'missing_obj'}))
            self.assertFalse(r.allowed)
            self.assertEqual(r.reason, 'unknown_target_object_id')

        # 3) 跨楼层指定 ID + 低分近检 -> 必须报 different_floor_z_mismatch。
        store_up = self._memory_store_with_keyframes(('kf_up', (0.0, 0.0, 3.2)))
        obj_up, _ = store_up.add_or_fuse_object(
            label='mirror', keyframe_id='kf_up', local_xyz=[0.20, 0.0, 0.0], confidence=0.9, producer='sam3'
        )
        daemon.memory = store_up
        daemon.current_kf_id = 'kf_up'
        for _ in range(4):
            r = gate(SimpleNamespace(arguments={'target_label': 'mirror', 'object_id': obj_up.object_id}))
            self.assertFalse(r.allowed)
            self.assertEqual(r.reason, 'different_floor_z_mismatch')

        # 4) 远处指定 ID + 低分近检 -> 必须报 target_beyond_stop_radius。
        store_far = self._memory_store_with_keyframes(('kf_far', (0.0, 0.0, 0.0)))
        obj_far, _ = store_far.add_or_fuse_object(
            label='mirror', keyframe_id='kf_far', local_xyz=[3.0, 0.0, 1.2], confidence=0.9, producer='sam3'
        )
        daemon.memory = store_far
        daemon.current_kf_id = 'kf_far'
        for _ in range(4):
            r = gate(SimpleNamespace(arguments={'target_label': 'mirror', 'object_id': obj_far.object_id}))
            self.assertFalse(r.allowed)
            self.assertEqual(r.reason, 'target_beyond_stop_radius')

        # 5) 有效近处指定 ID 但仍低分 0.20 -> 报 low_confidence_target_detection，连调 4 次绝不软放行。
        daemon.memory = store_base
        daemon.current_kf_id = 'kf1'
        for _ in range(4):
            r = gate(SimpleNamespace(arguments={'target_label': 'mirror', 'object_id': obj_near.object_id}))
            self.assertFalse(r.allowed)
            self.assertEqual(r.reason, 'low_confidence_target_detection')
        cb.assert_not_called()

    def test_p0_3_instance_binding_rejects_unknown_conflicting_drifted_and_cross_instance_spoof(self):
        """P0-3：统一解析 object_id/target_object_id/target_id，拦截未知/冲突/漂移 ID，且禁止实例 B 替实例 A 作证。"""
        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        obj_a, _ = store.add_or_fuse_object(
            label='chair', keyframe_id='kf1', local_xyz=[0.5, 0.0, 0.0], confidence=0.9, producer='sam3'
        )
        obj_b, _ = store.add_or_fuse_object(
            label='chair', keyframe_id='kf1', local_xyz=[0.5, 2.2, 0.0], confidence=0.95, producer='sam3'
        )
        det_b = SimpleNamespace(
            label='chair',
            surface_distance_m=0.45,
            score=0.95,
            candidate_scores={'chair': 0.95},
            local_xyz=(0.5, 2.2, 0.0),
            abstain=False,
        )
        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1',
            vision_has_seg=True,
            vision_backend='sam3',
            current_detections=[det_b],
            current_candidates=lambda _t: [{'id': 'M1', 'object_id': obj_b.object_id}],
            _emitted_rank_bindings={'M1': {'object_id': obj_a.object_id, 'world_xyz': [0.5, 0.0, 0.0]}},
            _emitted_object_coords={obj_a.object_id: [0.5, 0.0, 0.0], obj_b.object_id: [0.5, 2.2, 0.0]},
            memory=store,
        )
        cb = Mock()
        gate = verifiers.ObjectNavFinishVerifier(
            daemon=daemon,
            target_category='chair',
            stop_radius_m=3.0,
            max_surface_distance_m=0.92,
            stop_advances_subtask=True,
            pre_stop_sensor_gate=True,
            on_attempt_cb=cb,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.45, 0.0)):
            # 1) 传未知 target_id，即使 B 完全有效也绝不退化为类别搜索。
            r_unk = gate(SimpleNamespace(arguments={'target_label': 'chair', 'target_id': 'nonexistent'}))
            self.assertFalse(r_unk.allowed)
            self.assertEqual(r_unk.reason, 'unknown_target_object_id')

            # 2) object_id 与 target_id 冲突 -> 立即拒绝。
            r_conf = gate(
                SimpleNamespace(arguments={'object_id': obj_a.object_id, 'target_id': obj_b.object_id})
            )
            self.assertFalse(r_conf.allowed)
            self.assertEqual(r_conf.reason, 'conflicting_target_references')

            # 3) 旧 M1 已重排（原指向 A，现指向 B）-> 拒绝并回显漂移信息。
            r_re = gate(SimpleNamespace(arguments={'target_id': 'M1'}))
            self.assertFalse(r_re.allowed)
            self.assertEqual(r_re.reason, 'target_reference_drifted_or_reassigned')
            self.assertTrue(r_re.metadata.get('id_reassigned_warning'))
            self.assertEqual(r_re.metadata.get('reassigned_from_object_id'), obj_a.object_id)

            # 4) 声称停在 A（记忆近但当前帧只有 2.2m 外实例 B 的检测）：B 绝不能替 A 提供表面检测！
            r_spoof = gate(SimpleNamespace(arguments={'object_id': obj_a.object_id}))
            self.assertFalse(r_spoof.allowed)
            self.assertEqual(r_spoof.reason, 'missing_current_detection_for_surface_gate')
            cb.assert_not_called()

            # 5) 显式声称 B（记忆与当前检测均绑定到 B）-> 正常通过。
            r_b = gate(SimpleNamespace(arguments={'object_id': obj_b.object_id}))
            self.assertTrue(r_b.allowed)
            self.assertEqual(r_b.metadata.get('resolved_object_id'), obj_b.object_id)
            cb.assert_called_once_with(r_b)

    def test_r3_close_twins_vertical_twins_and_pre_bypass_explicit_ref_validation(self):
        """P0-3 R3：水平间距 <0.75m 与同水平不同高度双同类实例均禁止跨实例顶替；显式非法 ID 在旁路前被拒。"""
        # 1) 水平间距仅 0.50m (<0.75m) 的两个 chair 实例 A 和 B。
        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        obj_a = store.add_object('chair_A', 'chair', 'kf1', [0.5, 0.0, 0.0], producer='sam3')
        obj_b = store.add_object('chair_B', 'chair', 'kf1', [0.5, 0.5, 0.0], producer='sam3')
        store._object_meta[obj_a.object_id].keyframe_verified_obs['kf1'] = ('chair', (0.5, 0.0, 0.0), 'sam3')
        store._object_meta[obj_b.object_id].keyframe_verified_obs['kf1'] = ('chair', (0.5, 0.5, 0.0), 'sam3')

        det_b = SimpleNamespace(
            det_id='det_B', label='chair', surface_distance_m=0.45, score=0.95,
            candidate_scores={'chair': 0.95}, local_xyz=(0.5, 0.5, 0.0), abstain=False,
        )
        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[det_b], memory=store,
        )
        cb = Mock()
        gate = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='chair', stop_radius_m=1.2, max_surface_distance_m=0.92,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, on_attempt_cb=cb,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.45, 0.0)):
            # B 的检测位于 B 处（离 B=0m < 离 A=0.5m）：声称 A 必须拒绝，绝不由 B 顶替！
            r_a = gate(SimpleNamespace(arguments={'object_id': obj_a.object_id}))
            self.assertFalse(r_a.allowed)
            self.assertEqual(r_a.reason, 'missing_current_detection_for_surface_gate')

            # 中间歧义检测（距 A 与距 B 均为 0.25m 且无显式 object_id）：声称 A 仍须拒停！
            det_mid = SimpleNamespace(
                det_id='det_mid', label='chair', surface_distance_m=0.45, score=0.92,
                candidate_scores={'chair': 0.92}, local_xyz=(0.5, 0.25, 0.0), abstain=False,
            )
            daemon.current_detections = [det_mid]
            r_mid = gate(SimpleNamespace(arguments={'object_id': obj_a.object_id}))
            self.assertFalse(r_mid.allowed)
            self.assertEqual(r_mid.reason, 'missing_current_detection_for_surface_gate')
            cb.assert_not_called()

            # 声称 B 且 det_B 唯一归属 B -> 正常通过并回显 measured_det_id='det_B' 与 resolved_object_id=B。
            daemon.current_detections = [det_b]
            r_b = gate(SimpleNamespace(arguments={'object_id': obj_b.object_id}))
            self.assertTrue(r_b.allowed)
            self.assertEqual(r_b.metadata.get('measured_det_id'), 'det_B')
            self.assertEqual(r_b.metadata.get('resolved_object_id'), obj_b.object_id)
            cb.assert_called_once_with(r_b)

        # 2) 同水平位置、不同高度的双实例（楼下 z=0.0 vs 楼上 z=3.0）：楼上检测绝不可绑定到楼下实例 A。
        store_z = self._memory_store_with_keyframes(('kf_z', (0.0, 0.0, 0.0)))
        obj_low = store_z.add_object('chair_low', 'chair', 'kf_z', [0.5, 0.0, 0.0], producer='sam3')
        store_z._object_meta[obj_low.object_id].keyframe_verified_obs['kf_z'] = ('chair', (0.5, 0.0, 0.0), 'sam3')
        det_up = SimpleNamespace(
            det_id='det_up', label='chair', surface_distance_m=0.5, score=0.96,
            candidate_scores={'chair': 0.96}, local_xyz=(0.5, 0.0, 3.0), abstain=False,
        )
        daemon_z = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf_z', vision_has_seg=True, vision_backend='sam3',
            current_detections=[det_up], memory=store_z,
        )
        cb_z = Mock()
        gate_z = verifiers.ObjectNavFinishVerifier(
            daemon=daemon_z, target_category='chair', stop_radius_m=1.2, max_surface_distance_m=0.92,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, on_attempt_cb=cb_z,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.5, 0.0)):
            r_z = gate_z(SimpleNamespace(arguments={'object_id': obj_low.object_id}))
        self.assertFalse(r_z.allowed)
        self.assertEqual(r_z.reason, 'missing_current_detection_for_surface_gate')
        cb_z.assert_not_called()

        # 3) 即使 pre_stop_sensor_gate=False（门控旁路），显式传入未知 object_id 仍须在旁路前被拒。
        cb_byp = Mock()
        gate_byp = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='chair', stop_radius_m=1.2,
            stop_advances_subtask=True, pre_stop_sensor_gate=False, on_attempt_cb=cb_byp,
        )
        r_byp_bad = gate_byp(SimpleNamespace(arguments={'object_id': 'nonexistent_id'}))
        self.assertFalse(r_byp_bad.allowed)
        self.assertEqual(r_byp_bad.reason, 'unknown_target_object_id')
        cb_byp.assert_not_called()

    def test_r3_p0_2_disambiguation_instance_binding_and_no_raw_detection_backdoor(self):
        """P0-2 R3：同帧 B 消歧不可豁免 A 的低分；类别级 STOP 选中混淆 A 时不可绕过质量门捞回 A。"""
        # 1) 同帧对 B 消歧成功，绝不能豁免低分实例 A。
        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        obj_a = store.add_object('table_A', 'table', 'kf1', [0.5, 0.0, 0.0], producer='sam3')
        obj_b = store.add_object('table_B', 'table', 'kf1', [0.5, 2.0, 0.0], producer='sam3')
        store._object_meta[obj_a.object_id].keyframe_verified_obs['kf1'] = ('table', (0.5, 0.0, 0.0), 'sam3')
        store._object_meta[obj_b.object_id].keyframe_verified_obs['kf1'] = ('table', (0.5, 2.0, 0.0), 'sam3')
        det_a_low = SimpleNamespace(
            det_id='det_A', label='table', surface_distance_m=0.5, score=0.25,
            candidate_scores={'table': 0.25}, local_xyz=(0.5, 0.0, 0.0), abstain=False,
        )
        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[det_a_low], memory=store,
            latest_disambiguated_ok=True, latest_disambiguated_kf='kf1',
            latest_disambiguated_target='table',
            latest_disambiguated_object_id=obj_b.object_id,
            latest_disambiguated_det_id='det_B',
        )
        cb1 = Mock()
        gate1 = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='table', stop_radius_m=1.2, max_surface_distance_m=0.92,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, on_attempt_cb=cb1,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.5, 0.0)):
            r_low = gate1(SimpleNamespace(arguments={'object_id': obj_a.object_id}))
        self.assertFalse(r_low.allowed)
        self.assertEqual(r_low.reason, 'low_confidence_target_detection')
        cb1.assert_not_called()

        # 2) 类别级 STOP：较近实例 A 被混淆类 toilet 压倒，较远实例 B 干净；记忆选中较近 A 后统一质量门必须拒停！
        store2 = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        ch_a = store2.add_object('chair_A', 'chair', 'kf1', [0.4, 0.0, 0.0], producer='sam3')
        ch_b = store2.add_object('chair_B', 'chair', 'kf1', [1.4, 0.0, 0.0], producer='sam3')
        store2._object_meta[ch_a.object_id].keyframe_verified_obs['kf1'] = ('chair', (0.4, 0.0, 0.0), 'sam3')
        store2._object_meta[ch_b.object_id].keyframe_verified_obs['kf1'] = ('chair', (1.4, 0.0, 0.0), 'sam3')
        det_a_bad = SimpleNamespace(
            det_id='det_A_bad', label='chair', surface_distance_m=0.4, score=0.80,
            candidate_scores={'chair': 0.80, 'toilet': 0.85}, local_xyz=(0.4, 0.0, 0.0), abstain=False,
        )
        det_b_clean = SimpleNamespace(
            det_id='det_B_clean', label='chair', surface_distance_m=1.4, score=0.95,
            candidate_scores={'chair': 0.95}, local_xyz=(1.4, 0.0, 0.0), abstain=False,
        )
        daemon2 = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[det_a_bad, det_b_clean], memory=store2,
        )
        cb2 = Mock()
        gate2 = verifiers.ObjectNavFinishVerifier(
            daemon=daemon2, target_category='chair', stop_radius_m=1.8, max_surface_distance_m=0.92,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, on_attempt_cb=cb2,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.4, 0.0)):
            r_cat = gate2(SimpleNamespace(arguments={'target_label': 'chair'}))
        self.assertFalse(r_cat.allowed)
        self.assertEqual(r_cat.reason, 'confusable_class_override')
        cb2.assert_not_called()

    def test_r3_p0_1_label_mismatch_exhaustion_and_per_claim_budget_isolation(self):
        """P0-1 R3：重复 target_label_mismatch 触发有界耗尽；更换新实例后首次拒绝不被旧实例耗尽。"""
        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        obj_a = store.add_object('chair_A', 'chair', 'kf1', [3.0, 0.0, 0.0], producer='sam3')
        obj_b = store.add_object('chair_B', 'chair', 'kf1', [3.2, 0.0, 0.0], producer='sam3')
        store._object_meta[obj_a.object_id].keyframe_verified_obs['kf1'] = ('chair', (3.0, 0.0, 0.0), 'sam3')
        store._object_meta[obj_b.object_id].keyframe_verified_obs['kf1'] = ('chair', (3.2, 0.0, 0.0), 'sam3')
        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[], memory=store,
        )
        cb = Mock()
        gate = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='chair', stop_radius_m=0.9,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, max_pre_stop_rejects=2, on_attempt_cb=cb,
        )
        # 1) 重复两次错误标签 -> 第 2 次收敛到 reject_exhausted + force_replan_or_abort=True。
        lm1 = gate(SimpleNamespace(arguments={'target_label': 'toilet'}))
        lm2 = gate(SimpleNamespace(arguments={'target_label': 'toilet'}))
        self.assertFalse(lm1.allowed)
        self.assertEqual(lm1.metadata['gate_state'], 'reject_retry')
        self.assertFalse(lm2.allowed)
        self.assertEqual(lm2.metadata['gate_state'], 'reject_exhausted')
        self.assertTrue(lm2.metadata['force_replan_or_abort'])

        # 2) 旧实例 A 拒停 2 次耗尽后，切到新实例 B 的首次拒停不得被 A 耗尽。
        gate_inst = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='chair', stop_radius_m=0.9,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, max_pre_stop_rejects=2, on_attempt_cb=cb,
        )
        ra1 = gate_inst(SimpleNamespace(arguments={'object_id': obj_a.object_id}))
        ra2 = gate_inst(SimpleNamespace(arguments={'object_id': obj_a.object_id}))
        self.assertFalse(ra1.metadata['force_replan_or_abort'])
        self.assertTrue(ra2.metadata['force_replan_or_abort'])
        rb1 = gate_inst(SimpleNamespace(arguments={'object_id': obj_b.object_id}))
        self.assertFalse(rb1.allowed)
        self.assertEqual(rb1.metadata['claim_reject_count'], 1)
        self.assertFalse(rb1.metadata['claim_budget_exhausted'])
        self.assertFalse(rb1.metadata['force_replan_or_abort'])
        self.assertEqual(rb1.metadata['gate_state'], 'reject_retry')
        cb.assert_not_called()

    def test_r3_p1_1_p1_2_p1_5_p1_8_residual_edge_cases(self):
        """P1-1/P1-2/P1-5/P1-8 R3：4m 长毯边缘 rug 拦截、弱窗口不压清晰镜子、GOAT 夹缝近障碍必拒、floor mat rack/bedside table/无像素提示。"""
        from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
            classify_target_morphology,
        )

        # P1-8：floor mat rack 绝不可命中 flat_floor。
        self.assertEqual(classify_target_morphology('floor mat rack'), 'standard')
        self.assertEqual(classify_target_morphology('large floor mats'), 'flat_floor')

        # P1-1a：4m 长地毯踩在边缘（距中心 1.8m > 0.65m），脚边出现高分 rug -> 必须拦截 confusable_class_override！
        store_big = self._memory_store_with_keyframes(
            ('kf_seen', (0.0, 0.0, 0.0)),
            ('kf_edge', (1.8, 0.0, 0.0)),
        )
        store_big.add_or_fuse_object(
            label='carpet', keyframe_id='kf_seen', local_xyz=[0.0, 0.0, 0.02],
            local_extent_xyz=(4.0, 1.4, 0.05), confidence=0.90, producer='sam3',
        )
        daemon_big = SimpleNamespace(
            agent_pose=lambda: ((1.8, 0.0, 0.0), 0.0, (1.8, 0.0, 0.0)),
            current_kf_id='kf_edge', vision_has_seg=True, vision_backend='sam3',
            current_detections=[
                SimpleNamespace(
                    label='rug', surface_distance_m=0.25, score=0.88,
                    candidate_scores={'rug': 0.88}, local_xyz=(0.1, 0.0, 0.02), abstain=False,
                )
            ],
            memory=store_big,
        )
        gate_big = verifiers.ObjectNavFinishVerifier(
            daemon=daemon_big, target_category='carpet', stop_radius_m=0.9, max_surface_distance_m=0.92,
            stop_advances_subtask=True, pre_stop_sensor_gate=True,
        )
        r_big_rug = gate_big(SimpleNamespace(arguments={'target_label': 'carpet'}))
        self.assertFalse(r_big_rug.allowed)
        self.assertEqual(r_big_rug.reason, 'confusable_class_override')

        # P1-1b：清晰 0.95 镜子旁出现弱 0.46 窗户 -> 相对置信度保护，不误杀清晰镜子！
        store_mir = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        store_mir.add_or_fuse_object(
            label='mirror', keyframe_id='kf1', local_xyz=[0.35, 0.0, 1.3], confidence=0.95, producer='sam3',
        )
        daemon_mir = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[
                SimpleNamespace(
                    det_id='m1', label='mirror', surface_distance_m=0.35, score=0.95,
                    candidate_scores={'mirror': 0.95}, local_xyz=(0.35, 0.0, 1.3), abstain=False,
                ),
                SimpleNamespace(
                    det_id='w1', label='window', surface_distance_m=0.55, score=0.46,
                    candidate_scores={'window': 0.46}, local_xyz=(0.45, 0.2, 1.3), abstain=False,
                ),
            ],
            memory=store_mir,
        )
        gate_mir = verifiers.ObjectNavFinishVerifier(
            daemon=daemon_mir, target_category='mirror', stop_radius_m=0.9, max_surface_distance_m=0.92,
            stop_advances_subtask=True, pre_stop_sensor_gate=True,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.35, 0.0)):
            r_mir = gate_mir(SimpleNamespace(arguments={'target_label': 'mirror'}))
        self.assertTrue(r_mir.allowed)

        # P1-2a：GOAT 1.0m / 表面代理 0.60m 夹缝（实测 0.80m）+ 前方近障碍 0.20m -> 绝不跳过表面门放行！
        store_goat = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        store_goat.add_or_fuse_object(
            label='chair', keyframe_id='kf1', local_xyz=[0.80, 0.0, 0.0], confidence=0.9, producer='sam3',
        )
        daemon_goat = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[
                SimpleNamespace(
                    label='chair', surface_distance_m=0.80, score=0.9,
                    candidate_scores={'chair': 0.9}, local_xyz=(0.80, 0.0, 0.0), abstain=False,
                )
            ],
            occ_grid=SimpleNamespace(swept_clearance=lambda p, h: {'obstacle_m': 0.20, 'verified_free_m': 0.15}),
            memory=store_goat,
        )
        gate_goat = verifiers.ObjectNavFinishVerifier(
            daemon=daemon_goat, target_category='chair', stop_radius_m=1.0, max_surface_distance_m=0.60,
            min_forward_clearance_m=0.40, stop_advances_subtask=True, pre_stop_sensor_gate=True,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.80, 0.0)):
            r_gap = gate_goat(SimpleNamespace(arguments={'target_label': 'chair'}))
        self.assertFalse(r_gap.allowed)
        self.assertEqual(r_gap.reason, 'target_surface_unreachable_behind_obstacle')
        self.assertTrue(r_gap.metadata.get('blocked_by_obstacle'))

        # P1-2b：普通 standard 对象自定义 same_floor_dz_m=3.0 不被 2.0m 误收紧。
        store_std = self._memory_store_with_keyframes(('kf_s', (0.0, 0.0, 2.4)), same_floor_dz_m=3.0)
        store_std.add_or_fuse_object(
            label='chair', keyframe_id='kf_s', local_xyz=[0.2, 0.0, 0.0], confidence=0.9, producer='sam3',
        )
        ver_std = store_std.verify_stop_claim(
            [0.0, 0.0, 0.0], target_label='chair', stop_radius_m=3.0, require_current_keyframe_id='kf_s',
        )
        self.assertTrue(ver_std.allowed)

        # P1-5：enable_pixel_goal=False 时拒停提示不得推荐 goto_pixel，且使用合法 motion= 参数名。
        daemon_goat.occ_grid = None
        gate_nopix = verifiers.ObjectNavFinishVerifier(
            daemon=daemon_goat, target_category='chair', stop_radius_m=1.0, max_surface_distance_m=0.60,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, enable_pixel_goal=False,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.80, 0.0)):
            r_nopix = gate_nopix(SimpleNamespace(arguments={'target_label': 'chair'}))
        self.assertFalse(r_nopix.allowed)
        self.assertEqual(r_nopix.reason, 'target_surface_too_far')
        self.assertNotIn('goto_pixel', r_nopix.metadata['hint'])
        self.assertIn("motion='forward'", r_nopix.metadata['hint'])

        # P1-8：省略 ID 时记忆选中 bedside table 冒充 table -> 节点标签反证拦截。
        store_bs = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        store_bs.add_or_fuse_object(
            label='bedside table', keyframe_id='kf1', local_xyz=[0.4, 0.0, 0.0], confidence=0.92, producer='sam3',
        )
        daemon_bs = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[], memory=store_bs,
        )
        gate_bs = verifiers.ObjectNavFinishVerifier(
            daemon=daemon_bs, target_category='table', stop_radius_m=1.2,
            stop_advances_subtask=True, pre_stop_sensor_gate=True,
        )
        r_bs = gate_bs(SimpleNamespace(arguments={'target_label': 'table'}))
        self.assertFalse(r_bs.allowed)
        self.assertEqual(r_bs.reason, 'confusable_class_override')

    def test_r4_p0_2_compound_category_inherits_base_confusors_and_strict_disambig_det_id(self):
        """R4 P0-2：复合目标继承基类混淆表与最低分，且消歧凭据缺 det_id 不得豁免、真实签发入口可恢复。"""
        from embodied_navigation.agent.adapters.habitat_runner.runner import (
            _evaluate_subtask_verification_tool,
        )

        # 1) dining table vs nightstand：显式 ID 与类别级 STOP 均必须拦截且正式回调为 0。
        store_dt = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        dt_id = store_dt.add_or_fuse_object(
            label='dining table', keyframe_id='kf1', local_xyz=[0.40, 0.0, 0.0], confidence=0.80, producer='sam3',
        )[0].object_id
        daemon_dt = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1',
            vision_has_seg=True,
            vision_backend='sam3',
            current_detections=[
                SimpleNamespace(
                    label='dining table', score=0.80, surface_distance_m=0.40, det_id='det_dt',
                    object_id=dt_id, local_xyz=(0.40, 0.0, 0.0), candidate_scores={'dining table': 0.80},
                    abstain=False,
                ),
                SimpleNamespace(
                    label='nightstand', score=0.98, surface_distance_m=0.40, det_id='det_ns',
                    local_xyz=(0.40, 0.0, 0.0), candidate_scores={'nightstand': 0.98}, abstain=False,
                ),
            ],
            memory=store_dt,
        )
        dt_attempts = []
        gate_dt = verifiers.ObjectNavFinishVerifier(
            daemon=daemon_dt, target_category='dining table', stop_radius_m=1.0,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, on_attempt_cb=dt_attempts.append,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.40, 0.0)):
            r_dt_exp = gate_dt(SimpleNamespace(arguments={'target_label': 'dining table', 'object_id': dt_id}))
            r_dt_cat = gate_dt(SimpleNamespace(arguments={'target_label': 'dining table'}))
        self.assertFalse(r_dt_exp.allowed)
        self.assertEqual(r_dt_exp.reason, 'confusable_class_override')
        self.assertFalse(r_dt_cat.allowed)
        self.assertEqual(r_dt_cat.reason, 'confusable_class_override')
        self.assertEqual(len(dt_attempts), 0)

        # 2) wall mirror vs window：显式 ID 与类别级 STOP 均必须拦截且正式回调为 0。
        store_wm = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        wm_id = store_wm.add_or_fuse_object(
            label='wall mirror', keyframe_id='kf1', local_xyz=[0.40, 0.0, 1.30], confidence=0.72, producer='sam3',
        )[0].object_id
        daemon_wm = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1',
            vision_has_seg=True,
            vision_backend='sam3',
            current_detections=[
                SimpleNamespace(
                    label='wall mirror', score=0.72, surface_distance_m=0.40, det_id='det_wm',
                    object_id=wm_id, local_xyz=(0.40, 0.0, 1.30), candidate_scores={'wall mirror': 0.72},
                    abstain=False,
                ),
                SimpleNamespace(
                    label='window', score=0.92, surface_distance_m=0.40, det_id='det_win',
                    local_xyz=(0.40, 0.0, 1.30), candidate_scores={'window': 0.92}, abstain=False,
                ),
            ],
            memory=store_wm,
        )
        wm_attempts = []
        gate_wm = verifiers.ObjectNavFinishVerifier(
            daemon=daemon_wm, target_category='wall mirror', stop_radius_m=1.0,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, on_attempt_cb=wm_attempts.append,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.40, 0.0)):
            r_wm_exp = gate_wm(SimpleNamespace(arguments={'target_label': 'wall mirror', 'object_id': wm_id}))
            r_wm_cat = gate_wm(SimpleNamespace(arguments={'target_label': 'wall mirror'}))
        self.assertFalse(r_wm_exp.allowed)
        self.assertEqual(r_wm_exp.reason, 'confusable_class_override')
        self.assertFalse(r_wm_cat.allowed)
        self.assertEqual(r_wm_cat.reason, 'confusable_class_override')
        self.assertEqual(len(wm_attempts), 0)

        # 3) dining table 继承 table 最低分 0.45；缺 det_id 的检测不可豁免；经真实签发入口绑定后可恢复。
        det_no_id = SimpleNamespace(
            label='dining table', score=0.40, surface_distance_m=0.40, det_id=None,
            object_id=dt_id, local_xyz=(0.40, 0.0, 0.0), candidate_scores={'dining table': 0.40},
            abstain=False,
        )
        daemon_low = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1',
            vision_has_seg=True,
            vision_backend='sam3',
            current_detections=[det_no_id],
            latest_disambiguated_ok=True,
            latest_disambiguated_kf='kf1',
            latest_disambiguated_target='dining table',
            latest_disambiguated_object_id=dt_id,
            latest_disambiguated_det_id='det_dt_real',
            memory=store_dt,
        )
        low_attempts = []
        gate_low = verifiers.ObjectNavFinishVerifier(
            daemon=daemon_low, target_category='dining table', stop_radius_m=1.0,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, on_attempt_cb=low_attempts.append,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.40, 0.0)):
            r_no_det_id = gate_low(SimpleNamespace(arguments={'target_label': 'dining table', 'object_id': dt_id}))
        self.assertFalse(r_no_det_id.allowed)
        self.assertEqual(r_no_det_id.reason, 'low_confidence_target_detection')
        self.assertAlmostEqual(float(r_no_det_id.metadata['min_required']), 0.45, places=3)
        self.assertEqual(len(low_attempts), 0)

        # 经真实 runner 签发函数为 inspect_vision(mode='disambiguate') 写入 object_id + det_id 后，真低分实例恢复通过。
        daemon_low.latest_disambiguated_object_id = None
        daemon_low.latest_disambiguated_det_id = None
        daemon_low.current_detections = [
            SimpleNamespace(
                label='dining table', score=0.40, surface_distance_m=0.40, det_id='det_dt_real',
                object_id=dt_id, local_xyz=(0.40, 0.0, 0.0), candidate_scores={'dining table': 0.40},
                abstain=False,
            )
        ]
        issued = _evaluate_subtask_verification_tool(
            tool_name='inspect_vision',
            tool_res=SimpleNamespace(
                is_error=False,
                payload={
                    'ok': True,
                    'mode': 'disambiguate',
                    'disambiguated': True,
                    'keyframe_id': 'kf1',
                    'disambiguated_object_id': dt_id,
                    'disambiguated_det_id': 'det_dt_real',
                    'detections': [
                        {'id': 'det_dt_real', 'label': 'dining table', 'score': 0.40, 'object_id': dt_id, 'abstain': False}
                    ],
                },
            ),
            target_category='dining table',
            prev_prims=0,
            cur_prims=0,
            prev_kf_id='kf1',
            cur_kf_id='kf1',
            subtask_observed_kf_ids={'kf1'},
            min_det_score=0.35,
            daemon=daemon_low,
            call_arguments={'mode': 'disambiguate', 'prompts': ['dining table', 'nightstand']},
        )
        self.assertIsNotNone(issued)
        self.assertEqual(daemon_low.latest_disambiguated_object_id, dt_id)
        self.assertEqual(daemon_low.latest_disambiguated_det_id, 'det_dt_real')
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.40, 0.0)):
            r_recovered = gate_low(SimpleNamespace(arguments={'target_label': 'dining table', 'object_id': dt_id}))
        self.assertTrue(r_recovered.allowed)
        self.assertEqual(len(low_attempts), 1)

    def test_r4_p0_3_stale_sibling_blocks_unowned_det_and_credential_object_consistency(self):
        """R4 P0-3：stale 同类 B 参与空间竞争拦截未绑定检测，且跨题凭据对象不一致在回调前拒停。"""
        # 1) 两把椅子 A(fresh) 与 B(stale, 距 A 0.50m)；重现的未绑定 det_B 落在 B 处，不得归属给 A。
        store_ab = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        chair_a = store_ab.add_object('chair_A', 'chair', 'kf1', [0.40, 0.0, 0.0], producer='sam3').object_id
        chair_b = store_ab.add_object('chair_B', 'chair', 'kf1', [0.90, 0.0, 0.0], producer='sam3').object_id
        store_ab._object_meta[chair_a].keyframe_verified_obs['kf1'] = ('chair', (0.40, 0.0, 0.0), 'sam3')
        store_ab._object_meta[chair_b].keyframe_verified_obs['kf1'] = ('chair', (0.90, 0.0, 0.0), 'sam3')
        store_ab._object_meta[chair_b].stale = True
        daemon_ab = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1',
            vision_has_seg=True,
            vision_backend='sam3',
            current_detections=[
                SimpleNamespace(
                    label='chair', score=0.92, surface_distance_m=0.90, det_id='det_b_reappear',
                    local_xyz=(0.90, 0.0, 0.0), candidate_scores={'chair': 0.92}, abstain=False,
                )
            ],
            memory=store_ab,
        )
        ab_attempts = []
        gate_ab = verifiers.ObjectNavFinishVerifier(
            daemon=daemon_ab, target_category='chair', stop_radius_m=1.0,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, on_attempt_cb=ab_attempts.append,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.50, 0.0)):
            r_stale_bind = gate_ab(SimpleNamespace(arguments={'target_label': 'chair', 'object_id': chair_a}))
        self.assertFalse(r_stale_bind.allowed)
        self.assertEqual(r_stale_bind.reason, 'missing_current_detection_for_surface_gate')
        self.assertEqual(len(ab_attempts), 0)

        # 2) 跨题凭据一致性：关闭表面门时以 target_id=B 冒充凭据 A 必须被拦且正式回调为 0。
        store_ab._object_meta[chair_b].stale = False
        bypass_attempts = []
        gate_bypass = verifiers.ObjectNavFinishVerifier(
            daemon=daemon_ab, target_category='chair', stop_radius_m=1.0,
            stop_advances_subtask=True, pre_stop_sensor_gate=False, on_attempt_cb=bypass_attempts.append,
        )
        gate_bypass.set_verified_credential_object_id(chair_a)
        r_bp_bad = gate_bypass(SimpleNamespace(arguments={'target_label': 'chair', 'target_id': chair_b}))
        self.assertFalse(r_bp_bad.allowed)
        self.assertEqual(r_bp_bad.reason, 'credential_object_mismatch')
        self.assertEqual(len(bypass_attempts), 0)
        r_bp_ok = gate_bypass(SimpleNamespace(arguments={'target_label': 'chair', 'target_id': chair_a}))
        self.assertTrue(r_bp_ok.allowed)
        self.assertEqual(len(bypass_attempts), 1)

        # 3) 开启传感器门且省略 ID 时：记忆选中更近的 B，但凭据属于 A -> 正式回调前拦截。
        store_close = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        oid_a = store_close.add_object('chair_far', 'chair', 'kf1', [0.70, 0.0, 0.0], producer='sam3').object_id
        oid_b = store_close.add_object('chair_near', 'chair', 'kf1', [0.35, 0.0, 0.0], producer='sam3').object_id
        store_close._object_meta[oid_a].keyframe_verified_obs['kf1'] = ('chair', (0.70, 0.0, 0.0), 'sam3')
        store_close._object_meta[oid_b].keyframe_verified_obs['kf1'] = ('chair', (0.35, 0.0, 0.0), 'sam3')
        daemon_close = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1',
            vision_has_seg=True,
            vision_backend='sam3',
            current_detections=[
                SimpleNamespace(
                    label='chair', score=0.95, surface_distance_m=0.35, det_id='det_b',
                    object_id=oid_b, local_xyz=(0.35, 0.0, 0.0), candidate_scores={'chair': 0.95}, abstain=False,
                )
            ],
            memory=store_close,
        )
        omit_attempts = []
        gate_omit = verifiers.ObjectNavFinishVerifier(
            daemon=daemon_close, target_category='chair', stop_radius_m=1.0,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, on_attempt_cb=omit_attempts.append,
        )
        gate_omit.set_verified_credential_object_id(oid_a)
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.35, 0.0)):
            r_omit_mismatch = gate_omit(SimpleNamespace(arguments={'target_label': 'chair'}))
        self.assertFalse(r_omit_mismatch.allowed)
        self.assertEqual(r_omit_mismatch.reason, 'credential_object_mismatch')
        self.assertEqual(r_omit_mismatch.metadata.get('verified_credential_object_id'), oid_a)
        self.assertEqual(r_omit_mismatch.metadata.get('matched_object_id'), oid_b)
        self.assertEqual(len(omit_attempts), 0)

    def test_r4_p0_1_consecutive_claim_budget_resets_on_claim_switch(self):
        """R4 P0-1：同一帧依次拒绝 A, A, B, B 时，切到 B 重置当前声明连续计数且第 3 次为 reject_retry。"""
        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        oid_a = store.add_object('chair_a', 'chair', 'kf1', [2.0, 0.0, 0.0], producer='sam3').object_id
        oid_b = store.add_object('chair_b', 'chair', 'kf1', [2.2, 1.5, 0.0], producer='sam3').object_id
        store._object_meta[oid_a].keyframe_verified_obs['kf1'] = ('chair', (2.0, 0.0, 0.0), 'sam3')
        store._object_meta[oid_b].keyframe_verified_obs['kf1'] = ('chair', (2.2, 1.5, 0.0), 'sam3')
        self.assertNotEqual(oid_a, oid_b)
        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[], memory=store,
        )
        attempts = []
        gate = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='chair', stop_radius_m=0.9,
            stop_advances_subtask=True, pre_stop_sensor_gate=True,
            max_pre_stop_rejects=2,
            on_attempt_cb=attempts.append,
        )
        r1 = gate(SimpleNamespace(arguments={'target_label': 'chair', 'object_id': oid_a}))
        r2 = gate(SimpleNamespace(arguments={'target_label': 'chair', 'object_id': oid_a}))
        r3 = gate(SimpleNamespace(arguments={'target_label': 'chair', 'object_id': oid_b}))
        r4 = gate(SimpleNamespace(arguments={'target_label': 'chair', 'object_id': oid_b}))

        self.assertEqual(r1.metadata['consecutive_claim_reject_count'], 1)
        self.assertEqual(r1.metadata['gate_state'], 'reject_retry')
        self.assertFalse(r1.metadata['budget_exhausted'])
        self.assertEqual(r2.metadata['consecutive_claim_reject_count'], 2)
        self.assertEqual(r2.metadata['gate_state'], 'reject_exhausted')
        self.assertTrue(r2.metadata['budget_exhausted'])
        self.assertEqual(r3.metadata['consecutive_claim_reject_count'], 1)
        self.assertEqual(r3.metadata['gate_state'], 'reject_retry')
        self.assertFalse(r3.metadata['budget_exhausted'])
        self.assertEqual(r3.metadata['pre_stop_reject_count'], 3)
        self.assertEqual(r4.metadata['consecutive_claim_reject_count'], 2)
        self.assertEqual(r4.metadata['gate_state'], 'reject_exhausted')
        self.assertTrue(r4.metadata['budget_exhausted'])
        self.assertFalse(r4.metadata['subtask_budget_exhausted'])
        self.assertEqual(r4.metadata['pre_stop_reject_count'], 4)
        self.assertEqual(len(attempts), 0)

    def test_r4_p1_2_default_surface_gate_rejects_behind_obstacle_even_when_pre_stop_gate_off(self):
        """R4 P1-2：stop_advances_subtask=False、pre_stop_sensor_gate=False、max_surface_distance_m=0.60 默认不得豁免近障碍。"""
        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        oid = store.add_or_fuse_object(
            label='chair', keyframe_id='kf1', local_xyz=[0.80, 0.0, 0.0], confidence=0.92, producer='sam3',
        )[0].object_id
        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[
                SimpleNamespace(
                    label='chair', score=0.92, surface_distance_m=0.80, det_id='det_c',
                    object_id=oid, local_xyz=(0.80, 0.0, 0.0), candidate_scores={'chair': 0.92}, abstain=False,
                )
            ],
            occ_grid=SimpleNamespace(swept_clearance=lambda p, h: {'obstacle_m': 0.20, 'verified_free_m': 0.15}),
            memory=store,
        )
        gate = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='chair', stop_radius_m=1.0,
            max_surface_distance_m=0.60, min_forward_clearance_m=0.40,
            stop_advances_subtask=False, pre_stop_sensor_gate=False,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.80, 0.0)):
            r = gate(SimpleNamespace(arguments={'target_label': 'chair'}))
        self.assertFalse(r.allowed)
        self.assertEqual(r.reason, 'target_surface_unreachable_behind_obstacle')
        self.assertTrue(r.metadata.get('blocked_by_obstacle'))

    def test_r4_p1_8_closer_confusable_node_filtered_before_valid_category_ranking(self):
        """R4 P1-8：类别级查询存在更近的 bedside table（0.35m）与半径内真 table（0.65m）时，先过滤混淆节点让真 table 通过。"""
        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        bedside_id = store.add_or_fuse_object(
            label='bedside table', keyframe_id='kf1', local_xyz=[-0.35, 0.0, 0.0], confidence=0.93, producer='sam3',
        )[0].object_id
        table_id = store.add_or_fuse_object(
            label='table', keyframe_id='kf1', local_xyz=[0.65, 0.0, 0.0], confidence=0.91, producer='sam3',
        )[0].object_id
        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[
                SimpleNamespace(
                    label='bedside table', score=0.93, surface_distance_m=0.35, det_id='det_bs',
                    object_id=bedside_id, local_xyz=(-0.35, 0.0, 0.0),
                    candidate_scores={'bedside table': 0.93}, abstain=False,
                ),
                SimpleNamespace(
                    label='table', score=0.91, surface_distance_m=0.65, det_id='det_tb',
                    object_id=table_id, local_xyz=(0.65, 0.0, 0.0),
                    candidate_scores={'table': 0.91}, abstain=False,
                ),
            ],
            memory=store,
        )
        gate = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='table', stop_radius_m=1.0,
            stop_advances_subtask=True, pre_stop_sensor_gate=True,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.65, 0.0)):
            r_cat = gate(SimpleNamespace(arguments={'target_label': 'table'}))
            r_exp_bad = gate(SimpleNamespace(arguments={'target_label': 'table', 'object_id': bedside_id}))
        self.assertTrue(r_cat.allowed)
        self.assertEqual(r_cat.metadata.get('matched_object_id'), table_id)
        self.assertFalse(r_exp_bad.allowed)

    def test_r4_p2_1_single_snapshot_distances_and_revision_exclude_unverified_kf_obs(self):
        """R4 P2-1：verify_stop_claim_with_snapshot 在同一快照返回距离与修订，绝不采信未校验或错类当前帧坐标。"""
        store = self._memory_store_with_keyframes(('kf0', (0.0, 0.0, 0.0)), ('kf1', (0.0, 0.0, 0.0)))
        oid = store.add_or_fuse_object(
            label='chair', keyframe_id='kf0', local_xyz=[2.0, 0.0, 0.0], confidence=0.90, producer='sam3',
        )[0].object_id
        # 1) 在 kf1 写入未校验来源 opencode_vlm 的极近假坐标（0.30m）-> 被拒且绝不返回 0.30m。
        store._object_meta[oid].keyframe_verified_obs['kf1'] = (
            'chair', (0.30, 0.0, 0.0), 'opencode_vlm',
        )
        ver_unv, snap_unv = store.verify_stop_claim_with_snapshot(
            [0.0, 0.0, 0.0],
            target_label='chair',
            stop_radius_m=1.0,
            require_current_keyframe_id='kf1',
            excluded_producers=('opencode_vlm', 'opencode_vlm_unverified', 'agent_relabeled', 'unknown'),
        )
        self.assertFalse(ver_unv.allowed)
        self.assertEqual(ver_unv.reason, 'unverified_self_reported_evidence')
        self.assertIsNone(snap_unv['distances'])

        # 2) 在 kf1 写入可信来源但标签不匹配的假坐标（table @ 0.30m）-> 回退至已验节点坐标 2.0m 而非 0.30m。
        store._object_meta[oid].keyframe_verified_obs['kf1'] = (
            'table', (0.30, 0.0, 0.0), 'sam3',
        )
        ver, snap = store.verify_stop_claim_with_snapshot(
            [0.0, 0.0, 0.0],
            target_label='chair',
            stop_radius_m=1.0,
            require_current_keyframe_id='kf1',
            excluded_producers=('opencode_vlm', 'opencode_vlm_unverified', 'agent_relabeled', 'unknown'),
        )
        self.assertFalse(ver.allowed)
        self.assertEqual(ver.reason, 'requires_current_frame_visual_confirmation')
        self.assertEqual(snap['map_revision'], store.map_revision)
        self.assertAlmostEqual(float(snap['distances']['base_to_anchor_3d_m']), 2.0, places=3)

        # 3) 验证 verifier 回执中的修订与距离严格来自同一快照，不受快照之后地图修订推进影响。
        snap_rev_expected = store.map_revision

        class _DriftingRevMemory:
            def __init__(self, inner):
                self._inner = inner
                self.graph = inner.graph
                self._object_meta = inner._object_meta
                self.map_revision = inner.map_revision

            def verify_stop_claim_with_snapshot(self, *args, **kwargs):
                res_v, res_s = self._inner.verify_stop_claim_with_snapshot(*args, **kwargs)
                # 模拟快照返回后并发/后续地图修订推进 +10
                self.map_revision = int(res_s['map_revision']) + 10
                return res_v, res_s

        drift_mem = _DriftingRevMemory(store)
        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[], memory=drift_mem,
        )
        gate = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='chair', stop_radius_m=1.0,
            stop_advances_subtask=True, pre_stop_sensor_gate=True,
        )
        r = gate(SimpleNamespace(arguments={'target_label': 'chair'}))
        self.assertFalse(r.allowed)
        self.assertEqual(r.metadata['distances']['evidence_map_revision'], snap_rev_expected)
        self.assertAlmostEqual(float(r.metadata['distances']['base_to_anchor_3d_m']), 2.0, places=3)
        self.assertEqual(r.metadata['evidence_version'][1], snap_rev_expected)

    def test_r5_p1_4_unified_frame_label_consistency_bedside_table_across_entries(self):
        """R5 P1-4：节点 table + 本帧 bedside table 在统一判据、显式 ID STOP 与类别级 STOP 全部拒绝。"""
        from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
            is_frame_label_consistent_with_target,
        )

        self.assertFalse(is_frame_label_consistent_with_target('table', 'bedside table'))
        self.assertTrue(is_frame_label_consistent_with_target('table', 'dining table'))
        self.assertTrue(is_frame_label_consistent_with_target('table', 'table'))

        store = self._memory_store_with_keyframes(('kf0', (0.0, 0.0, 0.0)), ('kf1', (0.0, 0.0, 0.0)))
        table_id = store.add_object('table_1', 'table', 'kf0', [0.50, 0.0, 0.0], producer='sam3').object_id
        # 本帧 kf1 传感器仅观察到混淆标签 bedside table（同一对象条目）
        store._object_meta[table_id].keyframe_verified_obs['kf1'] = (
            'bedside table', (0.50, 0.0, 0.0), 'sam3',
        )
        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[
                SimpleNamespace(
                    label='table', score=0.90, surface_distance_m=0.50, det_id='det_t',
                    object_id=table_id, local_xyz=(0.50, 0.0, 0.0), candidate_scores={'table': 0.90},
                    abstain=False,
                )
            ],
            memory=store,
        )
        attempts = []
        gate = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='table', stop_radius_m=1.0,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, on_attempt_cb=attempts.append,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.50, 0.0)):
            r_exp = gate(SimpleNamespace(arguments={'target_label': 'table', 'object_id': table_id}))
            r_cat = gate(SimpleNamespace(arguments={'target_label': 'table'}))
        self.assertFalse(r_exp.allowed)
        self.assertEqual(r_exp.reason, 'requires_current_frame_visual_confirmation')
        self.assertFalse(r_cat.allowed)
        self.assertEqual(r_cat.reason, 'requires_current_frame_visual_confirmation')
        self.assertEqual(len(attempts), 0)

    def test_r5_p0_3_credential_not_overridden_by_call_args_and_refuted_revokes_formal_stop(self):
        """R5 P0-3：工具参数塞入 _verified_credential_object_id 不可覆盖凭据；同帧反证后旁路/严格门均 0 正式回调。"""
        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        oid_a = store.add_object('chair_A', 'chair', 'kf1', [0.70, 0.0, 0.0], producer='sam3').object_id
        oid_b = store.add_object('chair_B', 'chair', 'kf1', [0.35, 0.0, 0.0], producer='sam3').object_id
        store._object_meta[oid_a].keyframe_verified_obs['kf1'] = ('chair', (0.70, 0.0, 0.0), 'sam3')
        store._object_meta[oid_b].keyframe_verified_obs['kf1'] = ('chair', (0.35, 0.0, 0.0), 'sam3')

        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[
                SimpleNamespace(
                    label='chair', score=0.95, surface_distance_m=0.35, det_id='det_b',
                    object_id=oid_b, local_xyz=(0.35, 0.0, 0.0), candidate_scores={'chair': 0.95},
                    abstain=False,
                )
            ],
            memory=store,
        )

        # 1) 省略公开 ID 时，call.arguments 塞入 _verified_credential_object_id=B 或空串均无法覆盖 runner 凭据 A。
        sensor_attempts = []
        gate_sensor = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='chair', stop_radius_m=1.0,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, on_attempt_cb=sensor_attempts.append,
        )
        gate_sensor.set_verified_credential_object_id(oid_a, keyframe_id='kf1')
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.35, 0.0)):
            r_smuggle_b = gate_sensor(SimpleNamespace(arguments={
                'target_label': 'chair', '_verified_credential_object_id': oid_b,
            }))
            r_smuggle_empty = gate_sensor(SimpleNamespace(arguments={
                'target_label': 'chair', '_verified_credential_object_id': '',
            }))
        self.assertFalse(r_smuggle_b.allowed)
        self.assertEqual(r_smuggle_b.reason, 'credential_object_mismatch')
        self.assertEqual(r_smuggle_b.metadata.get('verified_credential_object_id'), oid_a)
        self.assertFalse(r_smuggle_empty.allowed)
        self.assertEqual(r_smuggle_empty.reason, 'credential_object_mismatch')
        self.assertEqual(len(sensor_attempts), 0)

        # 2) 同帧核验 A 后执行 update_object_belief(A, refuted)（保留原标签 chair），关闭表面门旁路也必须拒停且 0 回调。
        store.update_object_belief(oid_a, status='refuted')
        bypass_attempts = []
        gate_bypass = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='chair', stop_radius_m=1.0,
            stop_advances_subtask=True, pre_stop_sensor_gate=False, on_attempt_cb=bypass_attempts.append,
        )
        gate_bypass.set_verified_credential_object_id(oid_a, keyframe_id='kf1')
        r_ref_exp = gate_bypass(SimpleNamespace(arguments={'target_label': 'chair', 'target_id': oid_a}))
        r_ref_omit = gate_bypass(SimpleNamespace(arguments={'target_label': 'chair'}))
        self.assertFalse(r_ref_exp.allowed)
        self.assertEqual(r_ref_exp.reason, 'target_object_refuted')
        self.assertFalse(r_ref_omit.allowed)
        self.assertEqual(r_ref_omit.reason, 'target_object_refuted')
        self.assertEqual(len(bypass_attempts), 0)

    def test_r5_p0_2_wall_mirror_not_self_confusable_with_base_mirror(self):
        """R5 P0-2：wall mirror 继承 mirror 竞争组时排除基类 mirror 自身，同实例高分 mirror 不误杀但 window 仍拦截。"""
        from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
            confusable_sets_for_target,
        )

        _, conf_set, competing = confusable_sets_for_target('wall mirror')
        self.assertNotIn('mirror', conf_set)
        self.assertNotIn('mirror', competing)
        self.assertIn('window', competing)

        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        wm_id = store.add_object('wm_1', 'wall mirror', 'kf1', [0.40, 0.0, 1.30], producer='sam3').object_id
        store._object_meta[wm_id].keyframe_verified_obs['kf1'] = ('wall mirror', (0.40, 0.0, 1.30), 'sam3')

        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[
                SimpleNamespace(
                    label='wall mirror', score=0.82, surface_distance_m=0.40, det_id='det_wm',
                    object_id=wm_id, local_xyz=(0.40, 0.0, 1.30),
                    candidate_scores={'wall mirror': 0.82, 'mirror': 0.91}, abstain=False,
                )
            ],
            memory=store,
        )
        gate = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='wall mirror', stop_radius_m=1.0,
            stop_advances_subtask=True, pre_stop_sensor_gate=True,
        )
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.40, 0.0)):
            r_exp = gate(SimpleNamespace(arguments={'target_label': 'wall mirror', 'object_id': wm_id}))
            r_cat = gate(SimpleNamespace(arguments={'target_label': 'wall mirror'}))
        self.assertTrue(r_exp.allowed)
        self.assertTrue(r_cat.allowed)

        # 但若同实例高分竞争类是 window，仍必须拦截为 confusable_class_override。
        daemon.current_detections = [
            SimpleNamespace(
                label='wall mirror', score=0.82, surface_distance_m=0.40, det_id='det_wm',
                object_id=wm_id, local_xyz=(0.40, 0.0, 1.30),
                candidate_scores={'wall mirror': 0.82, 'window': 0.90}, abstain=False,
            )
        ]
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.40, 0.0)):
            r_win = gate(SimpleNamespace(arguments={'target_label': 'wall mirror', 'object_id': wm_id}))
        self.assertFalse(r_win.allowed)
        self.assertEqual(r_win.reason, 'confusable_class_override')

    def test_r5_p1_5_can_arm_finish_latch_readonly_blocks_candidate_score_confusor(self):
        """R5 P1-5：can_arm_finish_latch 无副作用，拦截 candidate_scores 含高分 toilet 的近距 chair，干净正例返回 True。"""
        import numpy as np

        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        oid = store.add_object('chair_1', 'chair', 'kf1', [0.45, 0.0, 0.0], producer='sam3').object_id
        store._object_meta[oid].keyframe_verified_obs['kf1'] = ('chair', (0.45, 0.0, 0.0), 'sam3')
        sim = SimpleNamespace(
            get_sensor_observations=lambda: {'depth_sensor': np.full((64, 64), 0.45, dtype=np.float32)}
        )

        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[
                SimpleNamespace(
                    label='chair', score=0.80, surface_distance_m=0.45, det_id='det_c',
                    object_id=oid, local_xyz=(0.45, 0.0, 0.0), box_xyxy=(16.0, 16.0, 48.0, 48.0),
                    candidate_scores={'chair': 0.80, 'toilet': 0.85}, abstain=False,
                )
            ],
            memory=store,
            sim=sim,
        )
        attempts = []
        gate = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='chair', stop_radius_m=1.0, max_surface_distance_m=0.60,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, on_attempt_cb=attempts.append,
        )
        self.assertFalse(gate.can_arm_finish_latch(verified_object_id=oid, min_det_score=0.35, hard_limit_m=0.60))
        self.assertEqual(gate.total_finish_attempts, 0)
        self.assertEqual(gate.pre_stop_rejects, 0)
        self.assertEqual(store._premature_stop_rejects, 0)
        self.assertEqual(len(attempts), 0)

        # 干净正例：无竞争错物且经真实深度复测在表面距内 -> 允许武装，且依然零副作用。
        daemon.current_detections = [
            SimpleNamespace(
                label='chair', score=0.86, surface_distance_m=0.45, det_id='det_c',
                object_id=oid, local_xyz=(0.45, 0.0, 0.0), box_xyxy=(16.0, 16.0, 48.0, 48.0),
                candidate_scores={'chair': 0.86}, abstain=False,
            )
        ]
        info = gate.evaluate_finish_latch_readiness(verified_object_id=oid, min_det_score=0.35, hard_limit_m=0.60)
        self.assertTrue(info['can_arm'])
        self.assertEqual(info['matched_object_id'], oid)
        self.assertAlmostEqual(float(info['surface_m']), 0.45, delta=0.05)
        self.assertTrue(gate.can_arm_finish_latch(verified_object_id=oid, min_det_score=0.35, hard_limit_m=0.60))
        self.assertEqual(gate.total_finish_attempts, 0)
        self.assertEqual(len(attempts), 0)

    def test_r5_p2_1_verify_stop_claim_with_snapshot_retries_on_mid_read_revision_mutation(self):
        """R5 P2-1：快照读取中途遭遇修订推进时自动重取，绝不产生旧修订+新距离的撕裂快照；持续冲突安全拒停。"""
        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        oid = store.add_object('chair_m', 'chair', 'kf1', [2.0, 0.0, 0.0], producer='sam3').object_id
        store._object_meta[oid].keyframe_verified_obs['kf1'] = ('chair', (2.0, 0.0, 0.0), 'sam3')
        orig_once = store._verify_stop_claim_snapshot_once
        calls = {'n': 0}

        def _mutate_on_first_read(*args, **kwargs):
            calls['n'] += 1
            res = orig_once(*args, **kwargs)
            if calls['n'] == 1:
                # 模拟第 1 次读取期间并发更新坐标为 0.40m 并推进 map_revision
                store.graph.objects[oid].world_center_xyz = (0.40, 0.0, 0.0)
                store._object_meta[oid].keyframe_verified_obs['kf1'] = ('chair', (0.40, 0.0, 0.0), 'sam3')
                store.map_revision += 1
            return res

        with patch.object(store, '_verify_stop_claim_snapshot_once', side_effect=_mutate_on_first_read):
            ver, snap = store.verify_stop_claim_with_snapshot(
                [0.0, 0.0, 0.0], target_label='chair', stop_radius_m=1.0, require_current_keyframe_id='kf1',
            )
        self.assertEqual(calls['n'], 2)
        self.assertTrue(ver.allowed)
        self.assertEqual(snap['map_revision'], store.map_revision)
        self.assertAlmostEqual(float(snap['distances']['base_to_anchor_3d_m']), 0.40, places=3)
        self.assertEqual(store._premature_stop_rejects, 0)

        # 持续每次读取均被改写时安全返回 snapshot_revision_conflict，绝不返回撕裂距离。
        def _always_mutate(*args, **kwargs):
            res = orig_once(*args, **kwargs)
            store.map_revision += 1
            return res

        with patch.object(store, '_verify_stop_claim_snapshot_once', side_effect=_always_mutate):
            ver_c, snap_c = store.verify_stop_claim_with_snapshot(
                [0.0, 0.0, 0.0], target_label='chair', stop_radius_m=1.0, require_current_keyframe_id='kf1',
            )
        self.assertFalse(ver_c.allowed)
        self.assertEqual(ver_c.reason, 'snapshot_revision_conflict')
        self.assertIsNone(snap_c['distances'])

    def test_r6_p1_4_flat_floor_carpet_contradicted_by_rug_blocks_footprint_bypass(self):
        """R6 P1-4：历史 carpet 在本帧被可信记录为 rug（contradicted）时三入口全拒；真正无观测（missing）正例保留。"""
        from embodied_navigation.agent.tools.embodied_tools.navigation import get_object_verification_state

        store = self._memory_store_with_keyframes(('kf0', (0.0, 0.0, 0.0)), ('kf1', (0.0, 0.0, 0.0)))
        carpet_node = store.add_object(
            'carpet_1', 'carpet', 'kf0', [0.0, 0.0, 0.0], local_extent_xyz=(2.0, 2.0, 0.05), producer='sam3',
        )
        carpet_id = carpet_node.object_id
        store._object_meta[carpet_id].keyframe_verified_obs['kf0'] = ('carpet', (0.0, 0.0, 0.0), 'sam3')
        # 本帧 kf1 同一对象出现可信传感器矛盾记录 rug
        store._object_meta[carpet_id].keyframe_verified_obs['kf1'] = ('rug', (0.0, 0.0, 0.0), 'sam3')

        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[], memory=store,
        )
        # 1) 工具回执入口不得回显 current_frame_verified
        v_state = get_object_verification_state(daemon, carpet_id)
        self.assertNotEqual(v_state, 'current_frame_verified')

        # 2) 快照三态明确标为 contradicted 且 floor_overlap_ok=False
        ver_snap_res, snap = store.verify_stop_claim_with_snapshot(
            [0.0, 0.0, 0.0], target_label='carpet', stop_radius_m=0.9, require_current_keyframe_id='kf1',
        )
        self.assertFalse(ver_snap_res.allowed)
        self.assertEqual(snap.get('current_keyframe_obs_state'), 'contradicted')
        self.assertFalse(snap.get('floor_overlap_ok'))

        # 3) 显式 ID STOP 与类别级 STOP 均被拦截且正式回调为 0
        attempts = []
        gate = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='carpet', stop_radius_m=0.9,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, on_attempt_cb=attempts.append,
        )
        r_exp = gate(SimpleNamespace(arguments={'target_label': 'carpet', 'object_id': carpet_id}))
        r_cat = gate(SimpleNamespace(arguments={'target_label': 'carpet'}))
        self.assertFalse(r_exp.allowed)
        self.assertFalse(r_cat.allowed)
        self.assertEqual(len(attempts), 0)

        # 4) 正例：移除本帧记录后（真正脚下出画 missing），显式 ID 与类别级 STOP 均可经真实足印相交通过。
        del store._object_meta[carpet_id].keyframe_verified_obs['kf1']
        r_ok_exp = gate(SimpleNamespace(arguments={'target_label': 'carpet', 'object_id': carpet_id}))
        r_ok_cat = gate(SimpleNamespace(arguments={'target_label': 'carpet'}))
        self.assertTrue(r_ok_exp.allowed)
        self.assertTrue(r_ok_exp.metadata.get('floor_footprint_accepted'))
        self.assertTrue(r_ok_cat.allowed)
        self.assertEqual(len(attempts), 2)

    def test_r6_p0_3_empty_object_graph_rejects_and_credential_map_revision_enforced(self):
        """R6 P0-3：空图对象表指定对象必拒；签发修订变化或模态失效时旁路/严格门均 0 正式回调。"""
        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        oid_a = store.add_object('chair_A', 'chair', 'kf1', [0.50, 0.0, 0.0], producer='sam3').object_id
        store._object_meta[oid_a].keyframe_verified_obs['kf1'] = ('chair', (0.50, 0.0, 0.0), 'sam3')
        issued_rev = store.map_revision

        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[
                SimpleNamespace(
                    label='chair', score=0.92, surface_distance_m=0.50, det_id='det_a',
                    object_id=oid_a, local_xyz=(0.50, 0.0, 0.0), candidate_scores={'chair': 0.92},
                    abstain=False,
                )
            ],
            memory=store,
        )

        # 1) 签发修订推进后（map_revision 变化），旁路与严格门均必须以 credential_evidence_stale 拒停且 0 回调。
        store.map_revision = issued_rev + 1
        rev_attempts = []
        gate_bp = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='chair', stop_radius_m=1.0,
            stop_advances_subtask=True, pre_stop_sensor_gate=False, on_attempt_cb=rev_attempts.append,
        )
        gate_bp.set_verified_credential_object_id(oid_a, map_revision=issued_rev, keyframe_id='kf1')
        r_rev_bp = gate_bp(SimpleNamespace(arguments={'target_label': 'chair', 'target_id': oid_a}))
        self.assertFalse(r_rev_bp.allowed)
        self.assertEqual(r_rev_bp.reason, 'credential_evidence_stale')

        gate_sg = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='chair', stop_radius_m=1.0,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, on_attempt_cb=rev_attempts.append,
        )
        gate_sg.set_verified_credential_object_id(oid_a, map_revision=issued_rev, keyframe_id='kf1')
        with patch.object(verifiers, 'measure_detection_foreground_surface', return_value=(0.50, 0.0)):
            r_rev_sg = gate_sg(SimpleNamespace(arguments={'target_label': 'chair', 'target_id': oid_a}))
        self.assertFalse(r_rev_sg.allowed)
        self.assertEqual(r_rev_sg.reason, 'credential_evidence_stale')
        self.assertEqual(len(rev_attempts), 0)

        # 2) modality_matched=False 同样阻断正式回调。
        store.map_revision = issued_rev
        gate_bp.set_verified_credential_object_id(
            oid_a, map_revision=issued_rev, keyframe_id='kf1', modality_matched=False
        )
        r_mod = gate_bp(SimpleNamespace(arguments={'target_label': 'chair', 'target_id': oid_a}))
        self.assertFalse(r_mod.allowed)
        self.assertEqual(r_mod.reason, 'credential_evidence_stale')
        self.assertEqual(len(rev_attempts), 0)

        # 3) 最后一个对象从图中删除（空对象表 {}）时，旁路门不得放行。
        store.graph.objects.clear()
        gate_bp.set_verified_credential_object_id(oid_a, map_revision=issued_rev, keyframe_id='kf1')
        r_empty_omit = gate_bp(SimpleNamespace(arguments={'target_label': 'chair'}))
        r_empty_exp = gate_bp(SimpleNamespace(arguments={'target_label': 'chair', 'target_id': oid_a}))
        self.assertFalse(r_empty_omit.allowed)
        self.assertEqual(r_empty_omit.reason, 'unknown_target_object_id')
        self.assertFalse(r_empty_exp.allowed)
        self.assertEqual(r_empty_exp.reason, 'unknown_target_object_id')
        self.assertEqual(len(rev_attempts), 0)

    def test_r6_p1_5_finish_latch_uses_shared_depth_measurement_and_corrupt_frozen_depth_guard(self):
        """R6 P1-5：finish_latch 与正式门共用对齐深度复测与冻结深度完整性校验（0.45m 缓存 vs 0.80m 实测及损坏深度均不武装）。"""
        import numpy as np

        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        oid = store.add_object('chair_1', 'chair', 'kf1', [0.50, 0.0, 0.0], producer='sam3').object_id
        store._object_meta[oid].keyframe_verified_obs['kf1'] = ('chair', (0.50, 0.0, 0.0), 'sam3')

        class _DepthSim:
            def __init__(self, val):
                self.val = val

            def get_sensor_observations(self):
                return {'depth_sensor': np.full((64, 64), float(self.val), dtype=np.float32)}

        sim = _DepthSim(0.80)
        det = SimpleNamespace(
            label='chair', score=0.90, surface_distance_m=0.45, det_id='det_c',
            object_id=oid, local_xyz=(0.50, 0.0, 0.0), box_xyxy=(16.0, 16.0, 48.0, 48.0),
            candidate_scores={'chair': 0.90}, abstain=False,
        )
        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[det], memory=store, sim=sim,
        )
        attempts = []
        gate = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='chair', stop_radius_m=1.0, max_surface_distance_m=0.60,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, on_attempt_cb=attempts.append,
        )

        # 1) 检测缓存 0.45m，但深度图复测 0.80m > 0.60m 上限 -> latch 绝不武装，且与正式门结论一致，零副作用。
        latch_far = gate.evaluate_finish_latch_readiness(verified_object_id=oid, min_det_score=0.35, hard_limit_m=0.60)
        self.assertFalse(latch_far['can_arm'])
        self.assertEqual(latch_far['reason'], 'target_surface_too_far')
        self.assertAlmostEqual(float(latch_far['surface_m']), 0.80, delta=0.05)
        self.assertFalse(gate.can_arm_finish_latch(verified_object_id=oid, min_det_score=0.35, hard_limit_m=0.60))
        self.assertEqual(gate.total_finish_attempts, 0)
        self.assertEqual(len(attempts), 0)

        # 2) 深度图复测为 0.45m <= 0.60m -> latch 正常允许武装，仍零副作用。
        sim.val = 0.45
        latch_ok = gate.evaluate_finish_latch_readiness(verified_object_id=oid, min_det_score=0.35, hard_limit_m=0.60)
        self.assertTrue(latch_ok['can_arm'])
        self.assertAlmostEqual(float(latch_ok['surface_m']), 0.45, delta=0.05)
        self.assertEqual(gate.total_finish_attempts, 0)

        # 3) 冻结深度 PNG 损坏时，finish_latch 与正式门均报 corrupt_frozen_depth_for_surface_gate。
        with tempfile.TemporaryDirectory() as td:
            bad_png = Path(td) / 'corrupt_depth.png'
            bad_png.write_bytes(b'not-a-valid-png')
            daemon.sim = None
            daemon.causal_ledger = SimpleNamespace(
                get_observation=lambda _kf: SimpleNamespace(
                    depth_16bit_png_ref=str(bad_png),
                    depth_scale_m_per_unit=0.001,
                    metadata={'height': 64, 'width': 64},
                )
            )
            latch_corrupt = gate.evaluate_finish_latch_readiness(verified_object_id=oid, hard_limit_m=0.60)
            self.assertFalse(latch_corrupt['can_arm'])
            self.assertEqual(latch_corrupt['reason'], 'corrupt_frozen_depth_for_surface_gate')
            r_corrupt = gate(SimpleNamespace(arguments={'target_label': 'chair', 'object_id': oid}))
            self.assertFalse(r_corrupt.allowed)
            self.assertEqual(r_corrupt.reason, 'corrupt_frozen_depth_for_surface_gate')

    def test_r7_p1_4_verify_stop_claim_by_object_id_omitting_target_label_rejects_rug(self):
        """R7 P1-4：按 target_object_id 省略 target_label 调用 verify_stop_claim 时以对象自身标签校验，rug 判为 contradicted。"""
        from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
            compute_memory_stop_distances,
        )

        store = self._memory_store_with_keyframes(('kf0', (0.0, 0.0, 0.0)), ('kf1', (0.0, 0.0, 0.0)))
        carpet_id = store.add_object(
            'carpet_id_only', 'carpet', 'kf0', [2.0, 0.0, 0.0], local_extent_xyz=(0.5, 0.5, 0.05), producer='sam3',
        ).object_id
        store._object_meta[carpet_id].keyframe_verified_obs['kf0'] = ('carpet', (2.0, 0.0, 0.0), 'sam3')
        # 本帧 kf1 可信记录报告 rug 且给极近假坐标 0.10m
        store._object_meta[carpet_id].keyframe_verified_obs['kf1'] = ('rug', (0.10, 0.0, 0.0), 'sam3')

        ver, snap = store.verify_stop_claim_with_snapshot(
            [0.0, 0.0, 0.0],
            target_object_id=carpet_id,
            stop_radius_m=0.9,
            require_current_keyframe_id='kf1',
        )
        self.assertFalse(ver.allowed)
        self.assertEqual(ver.reason, 'requires_current_frame_visual_confirmation')
        self.assertEqual(snap.get('current_keyframe_obs_state'), 'contradicted')
        self.assertFalse(snap.get('floor_overlap_ok'))
        # 绝不采用被反证 rug 帧记录的 0.10m 坐标
        self.assertGreater(float(snap['distances']['base_to_horizontal_2d_m']), 1.5)

        ver_plain = store.verify_stop_claim(
            [0.0, 0.0, 0.0],
            target_object_id=carpet_id,
            stop_radius_m=0.9,
            require_current_keyframe_id='kf1',
        )
        self.assertFalse(ver_plain.allowed)
        md = compute_memory_stop_distances(
            store, [0.0, 0.0, 0.0], object_id=carpet_id, keyframe_id='kf1', target_label=None
        )
        self.assertGreater(float(md['base_to_horizontal_2d_m']), 1.5)

    def test_r7_p0_3_bypass_gate_enforces_detection_id_and_competing_group_contradiction(self):
        """R7 P0-3：旁路门与正式门共用完整凭据终检，复核 detection_id 存在性与竞争组（pillow vs cushion）反证。"""
        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        oid = store.add_object('pillow_1', 'pillow', 'kf1', [0.50, 0.0, 0.0], producer='sam3').object_id
        store._object_meta[oid].keyframe_verified_obs['kf1'] = ('pillow', (0.50, 0.0, 0.0), 'sam3')
        rev = store.map_revision

        det_competing = SimpleNamespace(
            label='pillow', score=0.80, surface_distance_m=0.50, det_id='det_p',
            object_id=oid, local_xyz=(0.50, 0.0, 0.0),
            candidate_scores={'pillow': 0.80, 'cushion': 0.85}, abstain=False,
        )
        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[det_competing], memory=store,
        )
        attempts = []
        gate_bp = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='pillow', stop_radius_m=1.0,
            stop_advances_subtask=True, pre_stop_sensor_gate=False, on_attempt_cb=attempts.append,
        )
        gate_bp.set_verified_credential_object_id(
            oid, map_revision=rev, keyframe_id='kf1', detection_id='det_p', modality_matched=True
        )
        # 1) 竞争标签组 cushion=0.85 压过 pillow=0.80 -> 旁路门必须拦截且 0 正式回调。
        r_comp = gate_bp(SimpleNamespace(arguments={'target_label': 'pillow', 'target_id': oid}))
        self.assertFalse(r_comp.allowed)
        self.assertEqual(r_comp.reason, 'confusable_class_override')
        self.assertEqual(len(attempts), 0)

        # 2) 签发检测 det_p 从本帧消失 -> 旁路门以 credential_evidence_stale 拦截且 0 正式回调。
        daemon.current_detections = []
        r_missing = gate_bp(SimpleNamespace(arguments={'target_label': 'pillow', 'target_id': oid}))
        self.assertFalse(r_missing.allowed)
        self.assertEqual(r_missing.reason, 'credential_evidence_stale')
        self.assertEqual(len(attempts), 0)

        # 3) 干净正检 det_p 存在且归属 oid -> 旁路门正常放行。
        daemon.current_detections = [
            SimpleNamespace(
                label='pillow', score=0.88, surface_distance_m=0.50, det_id='det_p',
                object_id=oid, local_xyz=(0.50, 0.0, 0.0),
                candidate_scores={'pillow': 0.88}, abstain=False,
            )
        ]
        r_ok = gate_bp(SimpleNamespace(arguments={'target_label': 'pillow', 'target_id': oid}))
        self.assertTrue(r_ok.allowed)
        self.assertEqual(len(attempts), 1)

    def test_r7_p1_5_finish_latch_disarms_on_revision_drift_and_matches_strict_depth_policy(self):
        """R7 P1-5：无关对象推进地图修订 r->r+1 导致凭据过期时 finish_latch 立即解除武装；无深度源时不回退缓存。"""
        import numpy as np

        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        oid_a = store.add_object('chair_A', 'chair', 'kf1', [0.45, 0.0, 0.0], producer='sam3').object_id
        store._object_meta[oid_a].keyframe_verified_obs['kf1'] = ('chair', (0.45, 0.0, 0.0), 'sam3')
        rev_r = store.map_revision

        sim = SimpleNamespace(
            get_sensor_observations=lambda: {'depth_sensor': np.full((64, 64), 0.45, dtype=np.float32)}
        )
        det_a = SimpleNamespace(
            label='chair', score=0.90, surface_distance_m=0.45, det_id='det_a',
            object_id=oid_a, local_xyz=(0.45, 0.0, 0.0), box_xyxy=(16.0, 16.0, 48.0, 48.0),
            candidate_scores={'chair': 0.90}, abstain=False,
        )
        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1', vision_has_seg=True, vision_backend='sam3',
            current_detections=[det_a], memory=store, sim=sim,
        )
        gate = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='chair', stop_radius_m=1.0, max_surface_distance_m=0.60,
            stop_advances_subtask=True, pre_stop_sensor_gate=True,
        )
        gate.set_verified_credential_object_id(
            oid_a, map_revision=rev_r, keyframe_id='kf1', detection_id='det_a', modality_matched=True
        )
        # 1) 修订号一致且深度实测 0.45m <= 0.60m -> 正常武装。
        self.assertTrue(gate.can_arm_finish_latch(hard_limit_m=0.60))

        # 2) 同帧更新无关对象 B 令地图修订推进 r -> r+1 -> 凭据过期，latch 必须立即解除武装！
        store.add_object('lamp_B', 'lamp', 'kf1', [3.0, 2.0, 0.0], producer='sam3')
        store.map_revision = rev_r + 1
        info_stale = gate.evaluate_finish_latch_readiness(
            verified_object_id=oid_a, credential_map_revision=rev_r, hard_limit_m=0.60
        )
        self.assertFalse(info_stale['can_arm'])
        self.assertEqual(info_stale['reason'], 'credential_evidence_stale')
        self.assertFalse(gate.can_arm_finish_latch(hard_limit_m=0.60))

        # 3) 恢复修订匹配后，将深度图置为全 NaN（缓存 surface_distance_m 仍为 0.45m）-> latch 与正式门严格一致均拒绝缓存回退。
        store.map_revision = rev_r
        daemon.sim = SimpleNamespace(
            get_sensor_observations=lambda: {'depth_sensor': np.full((64, 64), np.nan, dtype=np.float32)}
        )
        info_nan_depth = gate.evaluate_finish_latch_readiness(hard_limit_m=0.60)
        self.assertFalse(info_nan_depth['can_arm'])
        self.assertEqual(info_nan_depth['reason'], 'unmeasurable_surface_distance_for_gate')
        r_nan_depth = gate(SimpleNamespace(arguments={'target_label': 'chair', 'object_id': oid_a}))
        self.assertFalse(r_nan_depth.allowed)
        self.assertEqual(r_nan_depth.reason, 'unmeasurable_surface_distance_for_gate')

        # 4) 无 sim 且无冻结观测时，latch 与正式门复用同一底层函数，决策 100% 一致。
        daemon.sim = None
        info_no_sim = gate.evaluate_finish_latch_readiness(hard_limit_m=0.60)
        r_no_sim = gate(SimpleNamespace(arguments={'target_label': 'chair', 'object_id': oid_a}))
        self.assertEqual(info_no_sim['can_arm'], r_no_sim.allowed)

    def test_r8_p0_3_empty_detections_with_vision_seg_off_still_enforces_credential_det_id(self):
        """R8 P0-3：vision_has_seg=False 且 current_detections=[] 时，携带 detection_id 的凭据绝不跳过存在性终检（0 回调）。"""
        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        oid = store.add_object('chair_1', 'chair', 'kf1', [0.50, 0.0, 0.0], producer='sam3').object_id
        store._object_meta[oid].keyframe_verified_obs['kf1'] = ('chair', (0.50, 0.0, 0.0), 'sam3')
        rev = store.map_revision

        daemon = SimpleNamespace(
            agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)),
            current_kf_id='kf1',
            vision_has_seg=False,
            vision_backend='none',
            current_detections=[],
            memory=store,
        )
        attempts = []
        gate_bp = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='chair', stop_radius_m=1.0,
            stop_advances_subtask=True, pre_stop_sensor_gate=False, on_attempt_cb=attempts.append,
        )
        gate_bp.set_verified_credential_object_id(
            oid, map_revision=rev, keyframe_id='kf1', detection_id='det_c', modality_matched=True
        )
        r_bp_empty = gate_bp(SimpleNamespace(arguments={'target_label': 'chair', 'target_id': oid}))
        self.assertFalse(r_bp_empty.allowed)
        self.assertEqual(r_bp_empty.reason, 'credential_evidence_stale')
        self.assertEqual(len(attempts), 0)

        gate_sg = verifiers.ObjectNavFinishVerifier(
            daemon=daemon, target_category='chair', stop_radius_m=1.0,
            stop_advances_subtask=True, pre_stop_sensor_gate=True, on_attempt_cb=attempts.append,
        )
        gate_sg.set_verified_credential_object_id(
            oid, map_revision=rev, keyframe_id='kf1', detection_id='det_c', modality_matched=True
        )
        r_sg_empty = gate_sg(SimpleNamespace(arguments={'target_label': 'chair', 'target_id': oid}))
        self.assertFalse(r_sg_empty.allowed)
        self.assertEqual(r_sg_empty.reason, 'credential_evidence_stale')
        self.assertEqual(len(attempts), 0)

        # 恢复本帧有效检测 det_c 后旁路门正常放行。
        daemon.current_detections = [
            SimpleNamespace(
                label='chair', score=0.90, surface_distance_m=0.50, det_id='det_c',
                object_id=oid, local_xyz=(0.50, 0.0, 0.0), candidate_scores={'chair': 0.90},
                abstain=False,
            )
        ]
        r_bp_ok = gate_bp(SimpleNamespace(arguments={'target_label': 'chair', 'target_id': oid}))
        self.assertTrue(r_bp_ok.allowed)
        self.assertEqual(len(attempts), 1)

    def test_r8_p1_7_p2_1_native_store_rlock_reentrant_and_concurrent_belief_safe(self):
        """R8 P1-7/P2-1：生产原生 HierarchicalMemoryStore._lock 为可重入 RLock，重入与并发信念更新/快照读均无死锁。"""
        import threading

        store = self._memory_store_with_keyframes(('kf1', (0.0, 0.0, 0.0)))
        oid = store.add_object('chair_1', 'chair', 'kf1', [0.50, 0.0, 0.0], producer='sam3').object_id
        store._object_meta[oid].keyframe_verified_obs['kf1'] = ('chair', (0.50, 0.0, 0.0), 'sam3')

        self.assertTrue(hasattr(store, '_lock'))
        # 1) 可重入性验证：持 store._lock 时嵌套调用 allocate_step_seq / update_object_belief / verify_stop_claim_with_snapshot 无死锁。
        with store._lock:
            seq1 = store.allocate_step_seq()
            upd = store.update_object_belief(oid, status='confirmed')
            ver, snap = store.verify_stop_claim_with_snapshot(
                [0.0, 0.0, 0.0], target_label='chair', stop_radius_m=1.0, require_current_keyframe_id='kf1',
            )
        self.assertGreaterEqual(seq1, 1)
        self.assertEqual(upd['epistemic_status'], 'confirmed')
        self.assertTrue(ver.allowed)
        self.assertEqual(snap['map_revision'], store.map_revision)

        # 2) 多线程并发读写交错验证（Barrier 同步启动）：无死锁、无撕裂、序号严格唯一。
        barrier = threading.Barrier(2)
        errors = []
        seqs = []

        def _worker_update():
            try:
                barrier.wait(timeout=5.0)
                for _ in range(15):
                    seqs.append(store.allocate_step_seq())
                    store.update_object_belief(oid, status='tentative')
            except Exception as exc:  # pragma: no cover - 仅失败诊断
                errors.append(exc)

        def _worker_read():
            try:
                barrier.wait(timeout=5.0)
                for _ in range(15):
                    seqs.append(store.allocate_step_seq())
                    _, s_out = store.verify_stop_claim_with_snapshot(
                        [0.0, 0.0, 0.0], target_label='chair', stop_radius_m=1.0,
                        require_current_keyframe_id='kf1', readonly=True,
                    )
                    self.assertIsNotNone(s_out.get('map_revision'))
            except Exception as exc:  # pragma: no cover - 仅失败诊断
                errors.append(exc)

        t1 = threading.Thread(target=_worker_update)
        t2 = threading.Thread(target=_worker_read)
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
        self.assertFalse(t1.is_alive())
        self.assertFalse(t2.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(len(seqs), len(set(seqs)))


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
