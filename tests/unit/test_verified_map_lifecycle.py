"""独立捕获、遮挡、穿空时限及重新验证窗口的确定性场景。"""

from dataclasses import replace
import unittest

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping.four_d_tracking.kinematics import ray_aabb_slab_intersect

from embodied_navigation.localization_mapping.verified_map.evidence import WorldRay, ray_cells
from embodied_navigation.localization_mapping.verified_map.lifecycle import LifecycleConfig, Vote, replay_votes
from embodied_navigation.localization_mapping.verified_map.types import EvidenceRef, planning_effect, static_gate_weight


def ref(index, prefix="capture", event="", source="lidar"):
    stamp = index * 125_000_000
    return EvidenceRef(f"{prefix}/{index}/{event}", f"obs/{index}", f"{prefix}/{index}", "scan",
                       stamp, stamp, source, "calib")


def vote(index, kind, valid=True):
    return Vote(kind, ref(index), valid)


class VerifiedMapLifecycleTest(unittest.TestCase):
    def test_capture_not_pixels_votes_and_hit_wins(self):
        many = [Vote("hit", ref(0, event=str(i))) for i in range(1024)]
        first = replay_votes(many + [vote(0, "clear")])
        self.assertEqual((first.state, first.hit_captures, first.log_odds), ("candidate", 1, 0.85))
        self.assertEqual(replay_votes([vote(0, "clear")] + many), first)
        self.assertEqual(len(first.evidence), 1024)
        self.assertEqual(static_gate_weight(first.state), 0)
        self.assertEqual(planning_effect(first.state), "immediate_obstacle_no_support")

    def test_independent_window_geometry_and_timestamps(self):
        base = [vote(i, "hit") for i in range(5)]
        self.assertEqual(replay_votes(reversed(base)).state, "verified")
        self.assertEqual(replay_votes(base[:-1]).state, "candidate")
        compact = [Vote(v.kind, replace(v.evidence, observed_ns=i)) for i, v in enumerate(base)]
        self.assertEqual(replay_votes(compact).state, "candidate")
        self.assertEqual(replay_votes([replace(v, geometry_ok=False) for v in base]).state, "candidate")
        self.assertEqual(replay_votes(base, LifecycleConfig(verify_hits=6)).state, "candidate")

    def test_saturated_demotion_eviction_and_interleaved_occlusion(self):
        base = [vote(i, "hit") for i in range(7)]
        self.assertEqual(replay_votes(base).log_odds, 3.5)
        for i, state in enumerate(("verified", "tentative", "tentative", "evicted")):
            base.extend((vote(8 + 2*i, "occluded"), vote(9 + 2*i, "clear")))
            history = replay_votes(base)
            self.assertEqual(history.state, state)
            self.assertEqual(history.clear_since_hit, i + 1)
        self.assertEqual(planning_effect(history.state), "revoke_old_static_handoff_4d")
        self.assertEqual(history.closed_learned_ns, ref(15).learned_ns)
        self.assertAlmostEqual(history.log_odds, -1.3)
        self.assertEqual(replay_votes(base + [vote(i, "clear") for i in range(16, 22)]).log_odds, -3.5)

    def test_recovery_requires_full_independent_window(self):
        restored = 0
        for trial in range(128):
            base = [Vote("hit", ref(i, str(trial))) for i in range(6)]
            base.extend((Vote("clear", ref(6, str(trial))), Vote("clear", ref(7, str(trial)))))
            self.assertEqual(replay_votes(base).state, "tentative")
            for i in range(8, 13):
                base.append(Vote("hit", ref(i, str(trial))))
                result = replay_votes(base)
                if i < 12:
                    self.assertEqual(result.state, "tentative")
            restored += result.state == "verified"
        self.assertEqual(restored, 128)

    def test_single_capture_pedestrian_never_enters_skeleton(self):
        count = 0
        for person in range(128):
            returns = [
                WorldRay(ref(person, "person"), str(i), None, (0.21 + 0.0008*i, 0.03, 0.07))
                for i in range(32)
            ]
            votes = [Vote(kind, ray.evidence) for ray in returns
                     for _, kind in ray_cells(ray, (0, 0, 0), 0.1)]
            count += static_gate_weight(replay_votes(votes).state)
        self.assertEqual(count, 0)

    def test_no_false_clear_from_blocked_invalid_unobserved_or_grazing_beams(self):
        target = (2, 0, 0)
        initial = [vote(i, "hit") for i in range(5)]
        seeds = [
            ((0.05, 0.05, 0.05), (0.18, 0.05, 0.05), "hit", "lidar"),
            ((0.05, 0.05, 0.05), (0.65, 0.05, 0.05), "saturated", "lidar"),
            ((0.05, 0.05, 0.05), (0.65, 0.05, 0.05), "no_return", "lidar"),
            (None, (0.65, 0.05, 0.05), "hit", "lidar"),
            ((0.05, 0.001, 0.05), (0.65, 0.001, 0.05), "hit", "lidar"),
            ((0.05, 0.05, 0.05), (0.65, 0.05, 0.05), "hit", "lio_deskewed_map"),
            ((0.05, 0.05, 0.05), (0.31, 0.05, 0.05), "hit", "lidar"),
            ((0.05, 0.15, 0.05), (0.65, 0.15, 0.05), "hit", "lidar"),
        ]
        for i in range(128):
            start, end, kind, source = seeds[i % len(seeds)]
            ray = WorldRay(ref(8+i, source=source), "ray", start, end, kind)
            for cell, observation in ray_cells(ray, (0, 0, 0), 0.1):
                if cell == target:
                    initial.append(Vote(observation, ray.evidence))
            self.assertEqual(replay_votes(initial).clear_since_hit, 0)
        self.assertEqual(replay_votes(initial).state, "verified")

    def test_signed_grid_tied_faces_and_no_invented_diagonal_neighbors(self):
        ray = WorldRay(ref(1), "diag", (-2.5, -2.5, -2.5), (2.5, 2.5, 2.5))
        expected = [((i, i, i), "clear") for i in (-2, -1, 0, 1)] + [((2, 2, 2), "hit")]
        self.assertEqual(list(ray_cells(ray, (0, 0, 0), 1.0)), expected)
        reverse = replace(ray, origin_W=ray.endpoint_W, endpoint_W=ray.origin_W)
        self.assertEqual(list(ray_cells(reverse, (0, 0, 0), 1.0)),
                         [((i, i, i), "clear") for i in (1, 0, -1, -2)] + [((-3, -3, -3), "hit")])
        self.assertEqual(replay_votes([]).occupancy, "unknown")

    def test_random_ray_traversals_against_independent_box_intersection(self):
        rng = np.random.default_rng(847)
        ticks = np.arange(-4, 5)
        cells = np.array(np.meshgrid(ticks, ticks, ticks)).reshape(3, -1).T
        size = 0.25
        for index in range(256):
            a, b = rng.uniform(-1, 1, (2, 3))
            ray = WorldRay(ref(index), "sample", tuple(a), tuple(b))
            actual = {cell for cell, kind in ray_cells(ray, (0, 0, 0), size) if kind == "clear"}
            delta = b - a
            length = np.linalg.norm(delta)
            directions = np.repeat([delta/length], len(cells), axis=0)
            origins = a - (cells + 0.5) * size
            hit, enter, leave = ray_aabb_slab_intersect(origins, directions, -np.ones(3)*size/2,
                                                        np.ones(3)*size/2)
            core, _, _ = ray_aabb_slab_intersect(origins, directions, -np.ones(3)*0.45*size,
                                                 np.ones(3)*0.45*size)
            expected = {tuple(row) for row in cells[hit & core & (enter > 0) & (leave < length - 0.02)]}
            self.assertEqual(actual, expected)
