"""受控反例、时间窗口、版本和独立测距分母验证。"""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.localization_mapping.ghost_evidence.analysis import (
    decision, duration, geometry, summarize, window_summary,
)
from embodied_navigation.localization_mapping.ghost_evidence.events import (
    check_boxes, event_planes, event_summary, project, risk_cases, subsequent,
)
from embodied_navigation.localization_mapping.ghost_evidence.revisit import describe, pairs
from embodied_navigation.localization_mapping.ghost_evidence.holdout import compare, data_path
from embodied_navigation.localization_mapping.ghost_evidence.paired import paired_counts, region_rows
from embodied_navigation.localization_mapping.ghost_evidence.records import (
    HEADER, OFFSETS, UPDATE, Series, fingerprint, nearest, schedule,
)
from embodied_navigation.localization_mapping.ghost_evidence.visibility import (
    FREE, HIT, OCCLUDED, UNKNOWN, ScanIndex, classify, clusters, consensus, distinct_views,
    finite_surface,
)


def surface(x=2., radius=.04):
    """x 为常量的一块平面，世界系法向沿 x。"""
    return np.array([[x, 0, 0, 1, 0, 0, x, 0, 0, .25, radius, 20]], dtype="<f4")


class SyntheticScans:
    """一个扫描固定一组点，全部标记为未写图。"""

    def __init__(self, points):
        self.time = 20.+OFFSETS
        self.scan = np.zeros(len(points), dtype=UPDATE)
        self.scan["xyz"] = points

    def __getitem__(self, index):
        return self.scan


def observe(points, plane=None):
    scans = SyntheticScans(points)
    origins = np.zeros((len(scans.time), 3))
    replay = SimpleNamespace(lidar=origins, scans=scans)
    return ScanIndex(replay).evidence(surface() if plane is None else plane, 20., full=True)[0]


class VisibilityTests(unittest.TestCase):
    def test_margin_and_support_boundaries(self):
        np.testing.assert_array_equal(classify(np.array([np.nan, -.11, -.1, .1, .2, .30, .31])),
                                      [UNKNOWN, OCCLUDED, HIT, HIT, UNKNOWN, UNKNOWN, FREE])

    def test_unwritten_free_and_foreground(self):
        for points, expected in (([[4., 0, 0]], FREE), ([[2., 0, 0]], HIT),
                                 ([[1., 0, 0]], OCCLUDED), ([[4., 1., 0]], UNKNOWN)):
            result = observe(points)
            self.assertTrue((result["primary"] == expected).all())
            self.assertTrue((result["finite"] == expected).all())

    def test_static_edge_injects_false_free_nearest(self):
        """光束从薄边外掠过，最近邻误判为穿空。"""
        result = observe([[5., .05, 0]], surface(radius=.002))
        self.assertTrue((result["primary"] == FREE).all())
        self.assertTrue((result["finite"] == UNKNOWN).all())

    def test_mixed_cone_prefers_support(self):
        result = observe([[5., 0, 0], [2., .02, 0]])
        self.assertTrue((result["primary"] == FREE).all())
        self.assertTrue((result["cone"] == HIT).all())
        self.assertTrue((result["finite"] == HIT).all())
        occluder = observe([[5., 0, 0], [1., .01, 0]])
        self.assertTrue((occluder["cone"] == UNKNOWN).all())

    def test_grazing_or_reverse_normal(self):
        p = np.repeat(surface(), 2, axis=0)
        p[0, 3:6], p[1, 3] = [0., 1., 0.], -1.
        keep, depth = finite_surface(p, np.zeros(3), np.tile([1., 0, 0], (2, 1)))
        np.testing.assert_array_equal(keep, [False, True])
        self.assertAlmostEqual(depth[1], 2.)

    def test_static_sensor_is_not_six_viewpoints(self):
        votes = np.full((1, 6), FREE)
        repeated = distinct_views(votes, surface()[:, :3], np.zeros((6, 3)))
        self.assertEqual(np.count_nonzero(repeated), 1)
        origins = np.zeros((6, 3))
        origins[:, 1] = np.arange(6)*.2
        np.testing.assert_array_equal(distinct_views(votes, surface()[:, :3], origins), votes)
        np.testing.assert_array_equal(votes, np.full((1, 6), FREE))

    def test_common_shift_can_fool_all_ranges(self):
        """已知静态几何，整体平移引起的冲突会随共同修正消失。"""
        x = np.array([1., 2., 4., 5.])
        moved = x+.4
        np.testing.assert_array_equal(classify(moved-x), np.full(4, FREE))
        np.testing.assert_array_equal(classify(moved-.4-x), np.full(4, HIT))

    def test_mixed_window_and_single_hit_veto(self):
        votes = np.array([[1, 1, 1, 2, 0, 0], [1, 1, 1, 0, 0, 3], [2, 2, 2, 3, 0, 0],
                          [3, 3, 3, 0, 0, 0], [1, 0, 0, 0, 0, 0]])
        np.testing.assert_array_equal(consensus(votes), [4, FREE, HIT, OCCLUDED, UNKNOWN])
        summary = window_summary(votes)
        self.assertEqual(summary["informative"], 3)
        self.assertEqual(summary["observed"], 4)
        self.assertEqual(summary["any_hit"], 2)


class MapTests(unittest.TestCase):
    def test_future_votes_and_trees_cannot_change_proposal(self):
        same = np.ones(1, bool)
        votes = np.full((1, 18), FREE)
        first = decision(surface(), same, same, votes)
        changed = votes.copy()
        changed[:, 6:] = HIT
        second = decision(surface(), same, ~same, changed)
        np.testing.assert_array_equal(first["proposal"], second["proposal"])
        self.assertTrue(first["selected"][0])
        self.assertFalse(second["selected"][0])

    def test_connected_components_chain_and_omit(self):
        points = np.zeros((7, 3))
        points[:, 0] = np.arange(7)*.4
        active = np.ones(7, bool)
        active[5] = False
        _, sizes = clusters(points, active)
        np.testing.assert_array_equal(sizes, [5, 5, 5, 5, 5, 0, 1])
        labels, sizes = clusters(points, ~np.ones(7, bool))
        np.testing.assert_array_equal(labels, -np.ones(7))
        np.testing.assert_array_equal(sizes, np.zeros(7))

    def test_record_dedup_and_box_is_not_exact(self):
        p = np.repeat(surface(), 3, axis=0)
        p[2, -1] = 21
        self.assertEqual(len(np.unique(fingerprint(p))), 2)
        self.assertEqual(len(np.unique(fingerprint(p, "box"))), 1)
        self.assertEqual(len(np.unique(fingerprint(p, "rounded"))), 1)
        data = decision(p, np.ones(3, bool), np.ones(3, bool), np.ones((3, 18), "u1"))
        out = summarize(dict(planes=p, **data))["selected_detail"]
        self.assertEqual([out[k]["count"] for k in ("records", "versions", "boxes")], [3, 2, 1])
        self.assertAlmostEqual(geometry(surface(radius=.6))["area_m2"], .25)
        self.assertAlmostEqual(geometry(surface())["volume_m3"], .125)

    def test_file_header_and_truncation(self):
        with tempfile.TemporaryDirectory() as path:
            f = Path(path)/"scan.bin"
            records = np.zeros(2, dtype=UPDATE)
            records["flags"] = [0, 8]
            f.write_bytes(HEADER.pack(12.5, 2)+records.tobytes())
            frames = Series(f, UPDATE)
            self.assertEqual(frames.time[0], 12.5)
            np.testing.assert_array_equal(frames[0]["flags"], [0, 8])
            f.write_bytes(HEADER.pack(12.5, 3)+records.tobytes())
            with self.assertRaises(ValueError):
                Series(f, UPDATE)

    def test_nearest_tie_and_schedule(self):
        t = np.arange(101.)
        self.assertEqual(int(nearest(t, 2.5)), 2)
        np.testing.assert_array_equal(schedule(t, "deciles"), np.arange(10, 100, 10))
        np.testing.assert_array_equal(schedule(t, "all"), np.arange(3, 95))

    def test_continuity_is_not_two_endpoint_identity(self):
        class Maps:
            time = np.arange(14.)

            def __getitem__(self, k):
                return surface(3.) if k == 5 else surface()
        data = dict(selected=np.array([True]), planes=surface(), frame=np.array([9]),
                    votes=np.ones((1, 18), dtype="u1"))
        duration(SimpleNamespace(maps=Maps()), data, {9: OFFSETS+9})
        self.assertEqual(data["start"][0], 6)
        self.assertEqual(data["end"][0], 13)
        self.assertTrue(data["right"][0])
        self.assertAlmostEqual(data["retained_s"][0], 7.)


class HoldoutTests(unittest.TestCase):
    def test_no_into_holdout_sequence(self):
        with self.assertRaises(ValueError):
            data_path(Path(), "Dynamic02")

    def test_incomplete_coverage_and_non_matching_ids(self):
        z = np.array([2., 2., 2., 2.])
        mask = np.array([False, True, False, True])
        ref = dict(frame=np.ones(4), scan=np.ones(4), ray=np.arange(4), truth=z, proposal=mask,
                   selected=mask, clustered=mask, now=np.array([2., 1., 2., 1.]), later=z)
        other = dict(ref, now=np.array([np.nan, 2., 1., 1.]), later=np.array([2., 2., 1., 2.]))
        result = compare(ref, other)
        self.assertEqual(result["all"]["now"]["n"], 4)
        self.assertEqual(result["stable"]["now"]["missing"], 1)
        self.assertEqual(result["stable"]["now"]["inaccurate"], 1)
        self.assertEqual(result["selected_background"]["gained"], 1)
        self.assertEqual(result["clustered_background"]["now"]["hit"], 1)
        with self.assertRaises(ValueError):
            compare(ref, dict(other, ray=np.arange(4)[::-1]))


class PairedTests(unittest.TestCase):
    def test_asymmetry_and_frame_weight(self):
        z = np.full(6, 2.)
        ref = dict(frame=np.array([1, 2, 2, 2, 3, 3]), scan=np.ones(6), ray=np.arange(6),
                   truth=z, clustered=np.ones(6, bool), now=np.array([1., 1., 1., 1., 2., 2.]), later=z)
        trial = dict(ref, now=np.array([2., 1., 1., 1., 2., np.nan]))
        result = paired_counts(ref, trial)
        self.assertEqual(result["reference"], 2)
        self.assertEqual(result["trial"], 2)
        self.assertEqual(result["common"], 1)
        self.assertEqual(result["trial_missing"], 1)
        self.assertEqual(result["reference_missing"], 0)
        self.assertEqual(result["background"], 4)
        self.assertEqual(result["now_rays"], 1)
        self.assertEqual(result["now_balanced"], .5)
        self.assertEqual(result["densest_fraction"], .75)
        result = paired_counts(dict(ref, clustered=np.zeros(6, bool)), trial)
        self.assertIsNone(result["now_balanced"])

    def test_repeated_label_across_frames_is_not_one_component(self):
        p = np.repeat(surface(), 12, axis=0)
        p[:, 0] = np.arange(12)
        data = dict(frame=np.arange(12) % 2, label=np.ones(12, int),
                    size=np.full(12, 6), planes=p, later=np.full(12, FREE),
                    finite_votes=np.full((12, 18), FREE))
        groups = list(region_rows(data))
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["x_max"], 10.)
        self.assertEqual(groups[1]["x_min"], 1.)
        self.assertEqual(groups[1]["later_free"], 6)
        self.assertEqual(groups[0]["finite_all"], 6)


class EventTests(unittest.TestCase):
    def test_reconstruct_boxes_crosses_negative_coordinates(self):
        names = ("x", "y", "z", "nx", "ny", "nz", "half", "radius")
        rows = np.array([(-1.87, .63, -.10, 1, 0, 0, .25, .04)],
                        dtype=[(k, "f8") for k in names])
        p = event_planes(rows)
        np.testing.assert_array_equal(p[0, 6:9], [-1.75, .75, -.25])

        class Maps:
            time = np.array([1., 2., 3.])

            def __getitem__(self, k):
                current = p.astype("<f4")
                if k == 1:
                    current[0, 6] -= .5
                elif k == 2:
                    current[0, 0] += .001
                return current

        values = check_boxes(SimpleNamespace(maps=Maps()), np.repeat(p, 4, axis=0),
                             np.array([1., 2., 3., 4.]))
        np.testing.assert_array_equal(values, [-1, 1, 0, -1])

    def test_independent_support_at_edge_and_mixed_core(self):
        """外缘一条正好命中，中心光束穿空。两种半径结果应分离。"""
        rays = np.tile([1., 0, 0], (2, 1))
        origins = np.array([[0., .09, 0.], [0., 0., 0.]])
        full, core = project(surface(), np.array([2., 4.]), origins, rays)
        self.assertEqual(full[0], HIT)
        self.assertEqual(core[0], FREE)
        full, core = project(surface(), np.array([1., 4.]), origins, rays)
        self.assertEqual(full[0], UNKNOWN)
        self.assertEqual(core[0], FREE)

    def test_missing_scans_unchanged_denominator(self):
        source = SimpleNamespace(time=np.array([50.]))
        full, core, stamps = subsequent(surface(), np.array([3.]), source)
        self.assertTrue(np.isnan(stamps).all())
        self.assertTrue((full == 0).all() and (core == 0).all())
        report = event_summary(full)
        self.assertEqual(report["unknown_all"], 1)
        self.assertEqual(report["future"]["total"], 1)
        self.assertEqual(report["future_free"], 0)
        self.assertEqual(event_summary(np.empty((0, 18)))["future_hit"], 0)

    def test_same_box_and_time_inclusive_undirected_normal(self):
        events = np.repeat(surface(), 6, axis=0).astype(float)
        times = np.array([6., 0., .5, 1., 1., 1.])
        events[0, 3] = -1.
        events[2, 6] += .5
        events[3, 3:6] = [0., 0., 1.]
        events[4, 0] += .11
        times[2:5] = 0.
        links = pairs(events, times)
        np.testing.assert_array_equal(links, [[1, 0]])
        self.assertEqual(len(pairs(events, times, require_box=False)), 2)
        self.assertEqual(len(pairs(events, times, threshold=.2)), 2)
        votes = np.zeros((len(events), 18), "u1")
        votes[:2, :3] = HIT
        votes[:, -3:] = HIT
        risk = np.zeros(len(events), bool)
        risk[risk_cases(votes)] = True
        self.assertEqual(event_summary(votes)["static_risk"], 2)
        report = describe(events, links, risk, np.ones(len(events), bool))
        self.assertEqual(report["later"], 1)
        self.assertEqual(report["both_static"], 1)
        self.assertEqual(report["boxes"], 1)
        self.assertEqual(report["events"], 2)


if __name__ == "__main__":
    unittest.main()
