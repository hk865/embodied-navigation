"""物体九自由度、存在区间、可分辨内芯穿越以及语义约束的验收。"""

from dataclasses import replace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from embodied_navigation.localization_mapping.semantic_mapping.memory_ir.map_events import LocalObjectMeasurementEvent
from embodied_navigation.localization_mapping.verified_map.evidence import WorldRay, object_ray_vote
from embodied_navigation.localization_mapping.verified_map.objects import project_objects, semantic_factors, semantic_posterior
from embodied_navigation.localization_mapping.verified_map.types import EvidenceRef


def ref(i, camera="front", anchor="a"):
    stamp = i * 125_000_000
    return EvidenceRef(f"e{i}/{camera}", f"obs{i}/{camera}", f"cap{i}", anchor, stamp, stamp, "depth", "calib")


def pose(angles=(0.3, -0.17, 0.4), center=(1, -2, 1)):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("xyz", angles).as_matrix()
    transform[:3, 3] = center
    return transform


def object_hit(i, host="a", anchors=None, shape="obb", axes=(0.7, 0.45, 0.3), center=(1, -2, 1)):
    world = pose(center=center)
    local = world if anchors is None else inverse_transform(anchors[host]) @ world
    return LocalObjectMeasurementEvent(ref(i, anchor=host), "instance", local, axes, shape,
                                       (("chair", 0.8), ("unknown", 0.2)))


def beams(i, ys=(-0.2, 0.2), far=1.5, origin=-1.5, kind="hit"):
    result = []
    for n, y in enumerate(ys):
        start, end = transform_points(pose(), np.array([(origin, y, 0), (far, y, 0)]))
        result.append(WorldRay(ref(i, f"ray{n}"), str(n), tuple(start), tuple(end), kind))
    return result


class VerifiedMapObjectsTest(unittest.TestCase):
    def test_two_anchors_full_orientation_and_symmetry(self):
        anchors = {"a": pose((0.1, 0, -1.0), (1, 0, 2)), "b": pose((-0.3, 0.2, 2), (-1, 0, 3))}
        for kind in ("obb", "ellipsoid"):
            records = [object_hit(i, "a" if i % 2 == 0 else "b", anchors, kind) for i in range(5)]
            obj, = project_objects(records, anchors, ())
            self.assertEqual((obj.state, obj.orientation_observable), ("verified", (True, True, True)))
            np.testing.assert_allclose(obj.T_W_object, pose(), atol=1e-12)
            np.testing.assert_allclose(anchors["a"] @ obj.T_K_object, obj.T_W_object, atol=1e-12)
            np.testing.assert_allclose(obj.half_axes_m, (0.7, 0.45, 0.3))
            moved = dict(anchors)
            moved["b"] = anchors["b"].copy()
            moved["b"][:3, 3] += (0.1, 0, 0)
            current, = project_objects(records, moved, ())
            self.assertAlmostEqual(np.asarray(current.T_W_object)[0, 3], 1.04)
        symmetric, = project_objects([object_hit(0, shape="ellipsoid", axes=(1, 1, 2))], {"a": np.eye(4)}, ())
        self.assertEqual(symmetric.orientation_observable, (True, True, False))
        sphere, = project_objects([object_hit(0, shape="ellipsoid", axes=(1, 1, 1))], {"a": np.eye(4)}, ())
        self.assertEqual(sphere.orientation_observable, (False, False, False))

    def test_partial_occlusion_and_near_edges_keep_old_object(self):
        measured = [object_hit(i) for i in range(5)]
        rays = []
        for i in range(128):
            trial = i + 5
            cases = (beams(trial, ys=(0.44,)), beams(trial, ys=(0.0,)*4),
                     beams(trial, far=-1.2), beams(trial, kind="no_return"),
                     beams(trial) + beams(trial, ys=(0,), far=0.4),
                     beams(trial) + [replace(beams(trial, ys=(0,), far=0.4)[0], origin_W=None)])
            sample = cases[i % len(cases)]
            self.assertNotEqual(object_ray_vote(sample, pose(), (0.7, 0.45, 0.3), "obb")[0], "clear")
            rays.extend(sample)
        obj, = project_objects(measured, {"a": np.eye(4)}, rays)
        self.assertEqual((obj.state, obj.first_clear_ns, obj.tau_last_ns), ("verified", None, None))

    def test_eviction_old_interval_reappearance_and_retry(self):
        measured = [object_hit(i) for i in range(5)]
        # 同帧测量压过内芯穿空，从下一次独立捕获起计数。
        rays = [ray for i in range(4, 9) for ray in beams(i)]
        rays[-1] = replace(rays[-1], evidence=replace(rays[-1].evidence, learned_ns=2_000_000_000))
        measured.append(object_hit(9))
        anchors = {"a": np.eye(4)}
        changes = []
        old, new = project_objects(measured, anchors, rays, transition_sink=changes)
        self.assertEqual([change.after for _, _, change, _ in changes],
                         ["candidate", "verified", "tentative", "evicted", "candidate"])
        identity, generation, eviction, sources = changes[-2]
        self.assertEqual((identity, generation, eviction.after, sources), ("instance", 0, "evicted", old.evidence))
        self.assertTrue(all(evidence.observed_ns <= ref(8).observed_ns for evidence in sources))
        self.assertEqual((old.state, old.generation, new.state, new.generation), ("evicted", 0, "candidate", 1))
        self.assertEqual(old.tau_last_ns, ref(4).observed_ns)
        self.assertEqual(old.first_clear_ns, ref(5).observed_ns)
        self.assertEqual(old.closed_learned_ns, 2_000_000_000)
        self.assertEqual(new.tau_first_ns, ref(9).observed_ns)
        self.assertIsNone(new.track_ref)
        self.assertIsNotNone(old.track_ref)
        self.assertEqual(project_objects(measured, anchors, list(reversed(rays)) + rays), (old, new))

    def test_move_observation_at_new_location_does_not_suppress_clear_at_old_location(self):
        measured = [object_hit(i) for i in range(5)]
        measured += [object_hit(i, center=(5, -2, 1)) for i in range(5, 10)]
        rays = [ray for i in range(5, 9) for ray in beams(i)]
        old, new = project_objects(measured, {"a": np.eye(4)}, rays)
        self.assertEqual((old.state, old.last_positive_ns, new.state), ("evicted", ref(4).observed_ns, "verified"))
        self.assertEqual(old.entity_id, new.entity_id)
        self.assertNotEqual(old.generation, new.generation)

    def test_ellipsoid_misses_box_corner_and_near_return_uncertainty(self):
        near = beams(1, far=0.72)
        high_sigma = [replace(ray, range_sigma_m=0.1) for ray in near]
        self.assertNotEqual(object_ray_vote(high_sigma, pose(), (0.7, 0.45, 0.3), "obb")[0], "clear")
        corners = []
        for beam in beams(1, ys=(-0.3, 0.3)):
            offset = pose()[:3, 2] * 0.28
            corners.append(replace(beam, origin_W=tuple(beam.origin_W + offset),
                                   endpoint_W=tuple(beam.endpoint_W + offset)))
        self.assertEqual(object_ray_vote(corners, pose(), (0.7, 0.45, 0.3), "ellipsoid")[0], "unknown")

    def test_stationarity_checks_size_and_orientation(self):
        measurements = [object_hit(i, axes=(0.7 if i % 2 else 1.5, 0.45, 0.3)) for i in range(12)]
        result, = project_objects(measurements, {"a": np.eye(4)}, ())
        self.assertEqual(result.state, "candidate")

    def test_semantic_capture_fusion_and_log_domain(self):
        samples = [("a", (("chair", 0.8), ("table", 0.1)), 0.5)] * 4
        single = semantic_posterior(samples[:1])
        self.assertEqual(single, semantic_posterior(samples))
        self.assertAlmostEqual(dict(single)["chair"] / dict(single)["table"], np.sqrt(8.0))
        delayed = ("b", (("chair", 0.05), ("table", 0.9)), 1.0)
        self.assertEqual(semantic_posterior(samples + [delayed]), semantic_posterior([delayed] + samples))
        self.assertGreater(dict(semantic_posterior(samples + [delayed]))["table"], dict(single)["table"])
        many = [(str(i), (("car", 0.02), ("bus", 0.98)), 1.0) for i in range(1024)]
        posterior = dict(semantic_posterior(many))
        self.assertGreater(posterior["unknown"], 0)
        self.assertEqual(sum(posterior.values()), 1.0)

    def test_parked_vehicle_axial_information(self):
        car = (("car", 1.0),)
        factors = semantic_factors("verified", car, car, 1.0)
        self.assertEqual((factors.gate, factors.static_prior, factors.agreement, factors.geometry), (1, 0.25, 1, 1))
        self.assertEqual(36 * factors.weight / 0.02**2, 22_500)
        self.assertEqual(36 * semantic_factors("tentative", car, car, 1.0).weight, 0)
        self.assertEqual(semantic_factors("verified", car, (), 0.5).agreement, 1.0)
        self.assertAlmostEqual(semantic_factors("verified", car, (("table", 1.0),), 0.5).agreement, 0.1)
