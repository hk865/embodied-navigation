"""在固定日志前缀上验证多锚反向回环、第三方射线与跨楼层重分桶。"""

from dataclasses import replace
from hashlib import sha256
import json
import unittest

import numpy as np

from embodied_navigation.common.geometry.rigid import inverse_transform, pose_from_xyz_yaw, transform_points
from embodied_navigation.localization_mapping.semantic_mapping.memory_ir.events import ObservationEvent
from embodied_navigation.localization_mapping.semantic_mapping.memory_ir.map_events import (
    LocalObjectMeasurementEvent, LocalRayBlockEvent, LocalSurfaceSupportEvent, RaySample,
)
from embodied_navigation.localization_mapping.verified_map import (
    AnchorContribution, EvidenceRef, FrameEvidenceBatch, PoseRevisionBatch, VerifiedMapCore,
)
from embodied_navigation.localization_mapping.verified_map.moments import accumulate_moments
from embodied_navigation.localization_mapping.verified_map.spatial_index import bounds_of_points, cell_of


VOXEL = .15
ORIGIN = (0., 0., 0.)


def source(anchor, capture, ts, kind):
    observation_id = "observation-" + capture
    ref = EvidenceRef(kind + "-" + capture, observation_id, capture, anchor, ts, ts, kind, "calibration")
    # 下游事实已经在宿主系。非零光心可发现被重复乘进局部点的外参。
    optical = pose_from_xyz_yaw((.05, -.03, .01), .17)
    observation = ObservationEvent(observation_id, ts, anchor, optical, ref.calib_ref, (), 0)
    return observation, ref


def surface_frame(anchor, capture, ts, points, normal, component, role):
    observation, ref = source(anchor, capture, ts, "lidar")
    points = np.asarray(points, dtype=float)
    members = tuple((str(i), tuple(p), 1.) for i, p in enumerate(points))
    digest = sha256(json.dumps(members, separators=(",", ":")).encode()).hexdigest()
    fact = LocalSurfaceSupportEvent(
        ref, AnchorContribution(ref.event_id, anchor, cell_of(points[0], ORIGIN, VOXEL),
                                component, accumulate_moments(points), len(points), normal,
                                bounds_of_points(points), digest, ref),
        members, role=role, physical_group_id=component,
    )
    return FrameEvidenceBatch("map", "session", "batch-" + capture, capture,
                              observations=(observation,), local_support=(fact,))


def shadow_frame(capture, ts):
    obs, ref = source("C", capture, ts, "lidar")
    ray = RaySample(capture, (.26, .075, .075), (.489, .075, .075))
    return FrameEvidenceBatch("map", "session", "batch-" + capture, capture, observations=(obs,),
                              ray_blocks=(LocalRayBlockEvent(ref, (ray,)),))


def pose_batch(poses, revision, stamp):
    return PoseRevisionBatch("pose-" + str(revision), revision - 1, revision, stamp, poses, "trajectory")


def observed_geometry(snapshot):
    return tuple(index.entries() for index in
                 (snapshot.surfaces, snapshot.voxels, snapshot.objects, snapshot.rays, snapshot.dynamic_tracks))


def geometry_digest(snapshot):
    return sha256(repr(observed_geometry(snapshot)).encode()).hexdigest()


class ReprojectionSuite(unittest.TestCase):
    def test_opposite_loop_closure_replays_unmoved_ray_and_preserves_prefix(self):
        identity = np.eye(4)
        poses = {"A": pose_from_xyz_yaw((-.15, 0., 0.)), "B": pose_from_xyz_yaw((.15, 0., 0.)),
                 "C": identity}
        core = VerifiedMapCore("map", "session", voxel_m=VOXEL)
        core.publish_poses(pose_batch(poses, 1, 1))
        frames = []
        for i in range(5):
            for j, anchor in enumerate(("A", "B")):
                points = [(.375, y, z) for y in (.052, .080, .100) for z in (.046, .075, .098)]
                frames.append(surface_frame(anchor, anchor + str(i), 10 + i * 140_000_000 + j,
                                            points, (1., 0., 0.), "panel", "wall"))
        frames.extend(shadow_frame("clear-" + str(i), 900_000_000 + i) for i in range(2))
        for frame in frames:
            core.submit_frame(frame)
        old = core.latest()
        old_digest = geometry_digest(old)
        np.testing.assert_allclose(sorted(p.center_W[0] for p in old.surfaces), [.225, .525], atol=1e-6)
        self.assertEqual([p.state for p in old.surfaces], ["verified", "verified"])

        core.publish_poses(pose_batch({"A": identity, "B": identity}, 2, 1_000_000_000))
        revised = core.latest()
        self.assertEqual(revised.anchors["C"], old.anchors["C"])
        self.assertEqual(len(revised.surfaces), 1)
        fused = revised.surfaces[0]
        np.testing.assert_allclose(fused.center_W, (.375, np.mean([.052, .080, .100]),
                                                   np.mean([.046, .075, .098])), atol=1e-6)
        self.assertEqual({c.anchor_id for c in fused.contributions}, {"A", "B"})
        self.assertEqual(fused.state, "tentative")
        target, = [v for v in revised.voxels if v.cell == (2, 0, 0) and v.component_id is not None]
        self.assertEqual(target.clear_since_hit, 2)
        self.assertAlmostEqual(target.log_odds, 1.10)
        self.assertEqual({e.capture_id for e in target.evidence if e.anchor_id == "C"}, {"clear-0", "clear-1"})

        fresh = VerifiedMapCore("map", "session", voxel_m=VOXEL)
        fresh.publish_poses(pose_batch({k: identity for k in poses}, 1, 1))
        for frame in frames:
            fresh.submit_frame(frame)
        self.assertEqual(observed_geometry(fresh.latest()), observed_geometry(revised))
        self.assertEqual(geometry_digest(old), old_digest)
        restored = core.slice(old.key.as_of_ns, old.key.pose_revision, end_offset=old.key.end_offset)
        self.assertEqual(geometry_digest(restored), old_digest)

    def test_rotated_split_retains_exact_local_members_at_both_heights(self):
        core = VerifiedMapCore("map", "session", voxel_m=VOXEL)
        core.publish_poses(pose_batch({"K": np.eye(4)}, 1, 1))
        grid = (.01, .03, .05, .07, .09, .11)
        local = {}
        for i, z in enumerate((.075, 3.075)):
            capture = "layer-" + str(i)
            pts = [(x, y, z) for x in grid for y in grid]
            frame = surface_frame("K", capture, 100 + i, pts, (0, 0, 1), "slab", "floor")
            ring = ((.01, .01, z), (.11, .01, z), (.11, .11, z), (.01, .11, z))
            core.submit_frame(replace(frame, local_support=(replace(frame.local_support[0], local_polygon=ring),)))
            local[capture] = np.asarray(pts)
        self.assertEqual(len(core.latest().surfaces), 2)
        rotated = np.array(((0., -1., 0., .19), (1., 0., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.)))
        core.publish_poses(pose_batch({"K": rotated}, 2, 200))
        snapshot = core.latest()
        self.assertEqual(len(snapshot.surfaces), 4)
        for center_z in (.075, 3.075):
            at_height = snapshot.surfaces.within(((-1, -1, center_z - .04), (1, 1, center_z + .04)))
            self.assertEqual(len(at_height), 2)
            for piece in at_height:
                sub, = piece.contributions
                points = local[sub.evidence.capture_id]
                world = transform_points(rotated, points)
                ids = [i for i, p in enumerate(world) if cell_of(p, ORIGIN, VOXEL) == piece.cell]
                self.assertEqual(sub.point_count, len(ids))
                self.assertEqual({sample for sample, _, _ in core.member_block(sub.member_block)}, set(map(str, ids)))
                np.testing.assert_allclose(sub.moment10, accumulate_moments(points[ids]), rtol=1e-10, atol=1e-9)
                np.testing.assert_allclose(piece.center_W, world[ids].mean(axis=0), atol=1e-6)
                np.testing.assert_allclose(piece.normal_W, (0., 0., 1.), atol=1e-6)
                ring_world = transform_points(rotated, np.asarray(piece.local_polygon))
                self.assertEqual(len(ring_world), 4)
                np.testing.assert_allclose(bounds_of_points(ring_world), bounds_of_points(world[ids]), atol=1e-9)

    def test_two_host_object_refit_uses_both_corrected_poses(self):
        correct = {"A": pose_from_xyz_yaw((.25, -.10, .3), .42),
                   "B": pose_from_xyz_yaw((-.45, .20, .9), -.59)}
        initial = {key: pose.copy() for key, pose in correct.items()}
        initial["A"][0, 3] += .075
        initial["B"][0, 3] -= .025
        world_object = pose_from_xyz_yaw((1.25, .60, .36), .3)
        # 加入倾角，避免仅支持平面航向的实现通过此例。
        pitch = .4
        world_object[:3, :3] = world_object[:3, :3] @ np.array(
            ((np.cos(pitch), 0, np.sin(pitch)), (0, 1, 0), (-np.sin(pitch), 0, np.cos(pitch))))
        core = VerifiedMapCore("map", "session", voxel_m=VOXEL)
        core.publish_poses(pose_batch(initial, 1, 1))
        for i in range(6):
            anchor = ("A", "B")[i % 2]
            capture = "view-" + str(i)
            obs, ref = source(anchor, capture, 100 + i * 125_000_000, "rgbd")
            measure = LocalObjectMeasurementEvent(
                ref, "table", inverse_transform(correct[anchor]) @ world_object,
                (.40, .24, .12), semantic_p=(("table", 1.),),
            )
            core.submit_frame(FrameEvidenceBatch("map", "session", "batch-" + capture, capture,
                                                  observations=(obs,), object_measurements=(measure,)))
        old = core.latest()
        old_object, = old.objects.history("table")
        self.assertEqual(old_object.state, "verified")
        self.assertAlmostEqual(old_object.T_W_object[0][3], 1.275)
        core.publish_poses(pose_batch(correct, 2, 1_000_000_000))
        revised, = core.latest().objects.history("table")
        self.assertEqual(revised.generation, old_object.generation)
        np.testing.assert_allclose(revised.T_W_object, world_object, rtol=0., atol=1e-6)
        np.testing.assert_allclose(revised.T_K_object, inverse_transform(correct["A"]) @ world_object,
                                   rtol=0., atol=1e-6)
        self.assertEqual({e.anchor_id for e in revised.evidence}, {"A", "B"})
        self.assertAlmostEqual(old.objects[0].T_W_object[0][3], 1.275)

    def test_observed_side_hit_only_protects_that_face(self):
        core = VerifiedMapCore("map", "session", voxel_m=VOXEL)
        core.publish_poses(pose_batch({"A": np.eye(4), "B": np.eye(4), "C": np.eye(4)}, 1, 1))
        for i in range(5):
            for anchor, x, normal in (("A", .07, (-.7, 0., 0.)), ("B", .081, (1., 0., 0.))):
                points = [(x, y, z) for y in (.04, .10) for z in (.04, .10)]
                core.submit_frame(surface_frame(anchor, anchor + str(i), 20 + 150_000_000*i,
                                                points, normal, "partition", "wall"))
        faces = {s.normal_W[0]: s for s in core.latest().surfaces}
        self.assertEqual({p.state for p in faces.values()}, {"verified"})
        for i in range(2):
            capture = "mixed-" + str(i)
            obs, ref = source("C", capture, 900_000_000 + i, "lidar")
            beams = (RaySample("near", (-.21, .075, .075), (.07, .075, .075)),
                     RaySample("far", (-.21, .083, .075), (.38, .083, .075)))
            core.submit_frame(FrameEvidenceBatch("map", "session", capture, capture, observations=(obs,),
                                                  ray_blocks=(LocalRayBlockEvent(ref, beams),)))
        faces = {s.normal_W[0]: s for s in core.latest().surfaces}
        self.assertEqual(faces[-1.].state, "verified")
        self.assertEqual(faces[1.].state, "tentative")
        back = faces[1.].surface_id
        core.publish_poses(pose_batch({"A": pose_from_xyz_yaw((.6, 0, 0))}, 2, 1_100_000_000))
        self.assertEqual(next(s for s in core.latest().surfaces if s.normal_W[0] > 0.).surface_id, back)

    def test_jittered_footprints_verify_without_inventing_support_inside_hole(self):
        core = VerifiedMapCore("map", "session", voxel_m=VOXEL)
        anchors = {"A": np.eye(4), "B": pose_from_xyz_yaw((.24, -.2, 0.), .0), "C": np.eye(4)}
        core.publish_poses(pose_batch(anchors, 1, 1))
        z = .075
        corners = ((.025, .025, z), (.125, .025, z), (.125, .125, z), (.025, .125, z))
        hole = ((.068, .068, z), (.082, .068, z), (.082, .082, z), (.068, .082, z))
        for i in range(5):
            capture = str(i)
            anchor = ("A", "B")[i % 2]
            world = np.asarray(corners) + (i*.001, 0., 0.)
            local = transform_points(inverse_transform(anchors[anchor]), world)
            local_hole = transform_points(inverse_transform(anchors[anchor]), np.asarray(hole))
            frame = surface_frame(anchor, capture, 20 + 150_000_000*i, local, (0., 0., .5), "slab", "floor")
            fact = replace(frame.local_support[0], local_polygon=tuple(map(tuple, local)),
                           holes=(tuple(map(tuple, local_hole)),))
            core.submit_frame(replace(frame, local_support=(fact,)))
        fused, = core.latest().surfaces
        self.assertEqual(fused.state, "verified")
        self.assertEqual({p.anchor_id for p in fused.contributions}, {"A", "B"})
        ring_W = transform_points(anchors[fused.anchor_id], np.asarray(fused.local_polygon))
        np.testing.assert_allclose(bounds_of_points(ring_W), ((.029, .025, z), (.125, .125, z)), atol=1e-9)
        self.assertEqual(len(fused.holes), 1)
        for i in range(4):
            capture = "hole-" + str(i)
            obs, ref = source("C", capture, 900_000_000 + i, "lidar")
            # 第一束穿过两宿主均看到的孔，第二束仅穿过某一次外环向外突出的部分。
            rays = (RaySample("hole", (.075, .075, -.3), (.075, .075, .4)),
                    RaySample("fringe", (.027, .075, -.3), (.027, .075, .4)))
            core.submit_frame(FrameEvidenceBatch("map", "session", capture, capture, observations=(obs,),
                                                  ray_blocks=(LocalRayBlockEvent(ref, rays),)))
        surface, = core.latest().surfaces
        self.assertEqual(surface.state, "verified")
        self.assertEqual(surface.evidence_ids, fused.evidence_ids)
