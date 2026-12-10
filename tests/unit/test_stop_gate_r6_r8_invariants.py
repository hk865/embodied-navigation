"""停门与评测不变量 R6–R8 专项单元测试与官方评测协议用例。"""

from __future__ import annotations

import gzip
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from embodied_navigation.agent.adapters import habitat_official_episodes as official
from embodied_navigation.agent.adapters.habitat_runner.sim_helpers import (
    eval_gt_proximity,
    record_accepted_viewpoint_stop,
)
from embodied_navigation.agent.tools import verifiers

from stop_gate_test_fixtures import StopGateTestBase


class StopGateR6R8Tests(StopGateTestBase):
    """停门与评测不变量 R6–R8 专项单元测试与官方评测协议用例。"""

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
        with patch.object(gate_sg, 'surface_measurer', return_value=(0.50, 0.0)):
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
    """"""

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

if __name__ == "__main__":
    unittest.main()
