"""视觉运动独立评分。验证全序列索引、相同分母和横穿延迟。"""

import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np


_PATH = Path(__file__).resolve().parents[2] / "experiments" / "slam-multiview-visual-surfaces" / "scoring.py"
_SPEC = importlib.util.spec_from_file_location("visual_surface_scoring", _PATH)
scoring = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(scoring)


def _frame(frame_id, offset, count, start_ms=3700):
    return dict(frame_id=frame_id, offset=offset, count=count,
                start_ns=start_ms * 10**6, release_ns=(start_ms + 200) * 10**6)


def _masks(n, **indices):
    masks = {key: np.zeros(n, dtype=bool) for key in ("valid", "visible", "checked", "motion", "lidar")}
    masks["valid"].fill(True)
    for key, selected in indices.items():
        masks[key][selected] = True
    return masks


class VisualSurfaceScoringTests(unittest.TestCase):
    def test_global_offset_and_shared_denominators(self):
        """预热、跳帧及疑点不改变其余点的对应关系，复核域外的漏检保留在全量中。"""
        labels = np.array([0, 1, 1, 1, -1, 0, 1, 1, 0, 1, 0, 1], dtype=np.int8)
        frames = [_frame(2, 2, 4), _frame(4, 7, 5, 3900)]
        masks = _masks(9, visible=[0, 1, 2, 3, 4, 5, 7], checked=[0, 1, 2, 3, 4, 5, 7],
                       motion=[0, 1, 2, 3, 4, 5, 7], lidar=[0, 1, 7])
        masks["valid"][8] = False
        result = scoring.score_sequence(labels, [1, 3, 6, 8], frames, masks)
        self.assertEqual(result["uncertain"], 2)
        self.assertEqual(result["raw_lidar"]["tp"], 2)
        self.assertEqual(result["all"]["total"], 5)
        self.assertEqual(result["visible"]["total"], 4)
        self.assertEqual(result["all"]["lidar"]["tp"], 1)
        self.assertEqual(result["all"]["union"]["tp"], 2)
        self.assertEqual(result["all"]["union"]["fn"], 1)
        self.assertEqual(result["all"]["union"]["fp"], 2)
        self.assertEqual(result["all"]["recovered"], 1)
        self.assertEqual(result["all"]["added_fp"], 1)
        self.assertEqual(result["all"]["recovery_rate"], 0.5)
        self.assertEqual(result["visible"]["recovery_rate"], 1.0)
        self.assertEqual(result["visible_coverage"], 4 / 5)
        self.assertEqual(result["all"]["coverage"], 4 / 5)
        self.assertEqual(labels[3], 1)
        json.dumps(result, allow_nan=False)

    def test_independent_events_use_first_ray_and_simulated_release(self):
        """首扫只有四个命中且未到 10%，次扫达到门槛。第二次横穿独立结算。"""
        frames = [_frame(1, 0, 41), _frame(2, 41, 40, 3800), _frame(9, 81, 5, 8300)]
        masks = _masks(86, visible=[4, 84], checked=[4, 84], motion=[4, 84],
                       lidar=[0, 1, 2, 3, 41, 42, 43, 44, 81, 82, 83])
        offsets = np.full(86, 25_000_000, dtype=np.int64)
        offsets[18] = 20_000_000
        score = scoring.score_sequence(np.ones(86, dtype="i1"), [], frames, masks, point_offsets_ns=offsets)
        first, second = score["events"]["first"], score["events"]["second"]
        self.assertEqual(first["lidar"]["first_frame"], 2)
        self.assertEqual(first["lidar"]["delay_ms"], 280.0)
        self.assertEqual(first["union"]["delay_ms"], 180.0)
        self.assertIsNone(second["lidar"]["delay_ms"])
        self.assertEqual(second["union"]["delay_ms"], 175.0)
        events = scoring.summarize_scores({"example": score})["events"]
        self.assertEqual(events["total"], 2)
        self.assertEqual(events["lidar"]["recall"], 0.5)
        self.assertEqual(events["union"]["mean_delay_ms"], 177.5)

    def test_empty_domain_static_and_pooled_counts(self):
        """静态段不伪造行人召回，汇总按点计数重算。"""
        static = scoring.score_sequence(np.zeros(10, dtype="i1"), [],
                                        [_frame(0, 0, 5), _frame(1, 5, 5, 3800)],
                                        _masks(10, lidar=[0, 1, 2, 3, 5, 6, 7]))
        self.assertEqual(static["all"]["lidar"]["valid_frames"], 2)
        self.assertEqual(static["all"]["lidar"]["false_frames"], 1)
        self.assertEqual(static["all"]["lidar"]["fp_ppm"], 700000)
        self.assertIsNone(static["all"]["lidar"]["recall"])
        self.assertIsNone(static["all"]["lidar"]["f1"])
        self.assertIsNone(static["visible"]["union"]["fp_ppm"])
        self.assertIsNone(static["visible"]["coverage"])
        self.assertEqual(static["events"], {})
        walk = scoring.score_sequence(np.array([0, 1], dtype="i1"), [], [_frame(0, 0, 2)],
                                      _masks(2, lidar=[1]))
        summary = scoring.summarize_scores(dict(static=static, walk=walk))
        self.assertAlmostEqual(summary["all"]["lidar"]["fp_ppm"], 7e6 / 11)
        self.assertEqual(summary["all"]["lidar"]["precision"], 1 / 8)
        self.assertIsNone(summary["all"]["recovery_rate"])
        self.assertEqual(summary["events"]["total"], 1)
        json.dumps(summary, allow_nan=False)

    def test_invalid_external_inputs_rejected(self):
        labels = np.zeros(4, dtype="i1")
        frames = [_frame(0, 0, 4)]
        with self.assertRaisesRegex(ValueError, "疑点"):
            scoring.score_sequence(labels, [-1], frames, _masks(4))
        with self.assertRaisesRegex(ValueError, "掩码"):
            scoring.score_sequence(labels, [], frames, _masks(3))
        with self.assertRaisesRegex(ValueError, "重叠"):
            scoring.score_sequence(labels, [], [_frame(0, 0, 2), _frame(1, 1, 2)], _masks(4))
        with self.assertRaisesRegex(ValueError, "束时"):
            scoring.score_sequence(labels, [], frames, _masks(4), point_offsets_ns=np.zeros(2))
        with self.assertRaisesRegex(ValueError, "复核"):
            scoring.score_sequence(labels, [], frames, _masks(4, motion=[1]))


class CandidateScoringTests(unittest.TestCase):
    def test_queries_preserve_unassigned_misses_and_background(self):
        masks = _masks(5, visible=[0, 1, 2, 3, 4], lidar=[0], checked=[1, 2, 3], motion=[1, 2, 3])
        masks.update(early=np.array([True, False, False, False, False]),
                     continuation=np.array([False, True, True, True, False]),
                     assigned=np.array([True, False, False, False, False]))
        args = [np.array([1, 1, 0, 1, 1]), [3], [_frame(0, 0, 5)], masks]
        score = scoring.score_sequence(*args)
        pooled = scoring.summarize_scores({"scene": score})["candidates"]
        self.assertEqual(pooled["continuation"], dict(
            visible=2, missed=1, background=1, checked_missed=1, checked_background=1,
            motion_missed=1, motion_background=1,
        ))
        self.assertEqual(pooled["assigned"]["missed"], 0)
        self.assertEqual(score["visible"]["lidar"]["fn"], 2)
        masks["checked"][4] = True
        with self.assertRaises(ValueError):
            scoring.score_sequence(*args)
