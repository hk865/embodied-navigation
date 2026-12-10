"""停门与评测不变量测试共用的校验器构造与关键帧记忆仓夹具。"""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from embodied_navigation.agent.tools import verifiers


class StopGateTestBase(unittest.TestCase):
    """提供停门校验器与关键帧记忆仓构造的测试基类。"""

    def verifier(self, target='chair', *, enabled=True, limit=2, surface_measurer=verifiers.measure_detection_foreground_surface):
        det = SimpleNamespace(label=target, surface_distance_m=0.4, score=0.9,
                              candidate_scores={}, local_xyz=(0.4, 0.0, 0.0), abstain=False)
        claim = SimpleNamespace(allowed=True, reason='verified', distance_m=0.4, to_dict=lambda: {})
        daemon = SimpleNamespace(agent_pose=lambda: ((0., 0., 0.), 0., (0., 0., 0.)),
                                 current_kf_id='kf', vision_has_seg=True, vision_backend='sam3',
                                 current_detections=[det], memory=SimpleNamespace(verify_stop_claim=Mock(return_value=claim)))
        callback = Mock()
        gate = verifiers.ObjectNavFinishVerifier(daemon=daemon, target_category=target,
                    stop_radius_m=1., max_surface_distance_m=0.6, stop_advances_subtask=True,
                    surface_measurer=surface_measurer,
                    pre_stop_sensor_gate=enabled, max_pre_stop_rejects=limit, on_attempt_cb=callback)
        return gate, daemon, callback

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
