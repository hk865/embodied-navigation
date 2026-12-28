"""封存旁观镜头的道具、持有者和背景遮挡回归。"""

import unittest

import numpy as np

from embodied_navigation.simulation.street.living.perception import intersects
from embodied_navigation.visualization.living_shots import cameras, FOCAL_MM, IMAGE_SIZE


def scene(kind="box_drop", sign=1, n=51):
    """默认跟拍从背后看，道具在角色胸前。可在相反侧构造同样的遮挡。"""
    parts = ["Hip", "Waist", "Spine02", "Head"]
    item = {"box_drop": "box", "pick_self": "bottle"}.get(kind, "bag")
    owner = 1 if kind == "third_party_pickup" else 0
    director = dict(parts=parts, props=[dict(owner=owner, kind=item, size_xyz_m=[.24, .16, .18])])
    root = np.zeros((n, 2, 3))
    root[:, 1, :2] = [20., -20.]
    body = np.zeros((n, 2, len(parts), 7))
    body[..., :2] = root[:, :, None, :2]
    body[..., 2] = [.93, 1.03, 1.25, 1.58]
    body[..., 6] = 1.
    props = np.tile([.34 * sign, 0., 1., 0., 0., 0., 1.], (n, 1, 1))
    robot = np.tile([-4.8 * sign, 5.35 * sign, .36, 0., 0., 0., 1.], (n, 1))
    frames = dict(times=np.arange(n) / 10., robot=robot, root=root, props=props, bodies=body)
    event = dict(kind=kind, physical_onset_s=2., xyz_m=props[0, 0, :3].tolist(), index=0,
                 subject=owner, prop_index=0)
    return frames, director, dict(sight=[]), [event]


class PropShotTests(unittest.TestCase):
    def test_neither_side_is_hidden_behind_the_holder(self):
        for sign in (-1, 1):
            for kind in ("box_drop", "pick_self", "third_party_pickup"):
                with self.subTest(sign=sign, kind=kind):
                    case = scene(kind, sign)
                    eye, _, selected, sides = cameras(*case, False)
                    sl = selected == 0
                    self.assertTrue(sl.any())
                    rays = case[0]["props"][sl, 0, :3]
                    self.assertFalse(intersects(eye[sl], rays, [-.11, -.14, .91], [.11, .14, 1.52]).any())
                    self.assertEqual(len(np.unique(sides[sl])), 1)

    def test_index_owner_and_kind_keep_distinct_items_apart(self):
        for kind in ("own_place", "own_pickup", "left_bag", "third_party_pickup", "pick_self", "box_drop"):
            with self.subTest(kind=kind):
                frames, director, facts, events = scene(kind)
                actor = director["props"][0]
                other = dict(owner=actor["owner"], kind="bag" if actor["kind"] != "bag" else "bottle")
                director["props"] = [other, actor.copy(), actor]
                frames["props"] = np.repeat(frames["props"], 3, 1)
                frames["props"][:, :2, 0] = -2.
                frames["props"][:, 2, 0] = np.linspace(.34, 1.54, len(frames["times"]))
                events[0]["prop_index"] = 2
                before = {k: a.copy() for k, a in frames.items()}
                _, aim, selected, _ = cameras(frames, director, facts, events, False)
                first, last = np.flatnonzero(selected == 0)[[0, -1]]
                self.assertGreater(aim[last, 0] - aim[first, 0], .24)
                for key in frames:
                    np.testing.assert_array_equal(frames[key], before[key])

    def test_no_ledger_index_uses_owner_and_kind(self):
        frames, director, facts, events = scene("third_party_pickup")
        events[0].pop("prop_index")
        director["props"].insert(0, dict(owner=1, kind="bottle"))
        director["props"].insert(1, dict(owner=0, kind="bag"))
        frames["props"] = np.repeat(frames["props"], 3, 1)
        frames["props"][:, :2, 0] = -2.
        _, aim, _, _ = cameras(frames, director, facts, events, False)
        self.assertTrue((aim[:, 0] > 0.).all())

    def test_wall_and_other_actor_can_override_an_open_side(self):
        for wall in (False, True):
            with self.subTest(wall=wall):
                frames, director, facts, events = scene()
                eye, _, _, _ = cameras(frames, director, facts, events, False)
                target = frames["props"][:, 0, :3]
                center = .75 * target[0] + .25 * eye[0]
                if wall:
                    lo, hi = center - .16, center + .16
                    facts["sight"] = [[lo, hi]]
                else:
                    body = frames["bodies"][:, 1, :, :3]
                    body[:, :, :2] = center[:2]
                    body[:, :, 2] += center[2] - 1.25
                    lo, hi = body[0].min(0) - .09, body[0].max(0) + .09
                newer, _, _, _ = cameras(frames, director, facts, events, False)
                self.assertTrue(intersects(eye, target, lo, hi).all())
                self.assertFalse(intersects(newer, target, lo, hi).any())

    def test_nearby_robot_and_action_stay_in_frame(self):
        frames, director, facts, events = scene()
        frames["robot"][:, :2] = [-4., 1.8]
        eye, aim, _, sides = cameras(frames, director, facts, events, False)
        front = aim[0] - eye[0]
        front /= np.linalg.norm(front)
        horizontal = np.cross(front, [0., 0., 1.])
        horizontal /= np.linalg.norm(horizontal)
        vertical = np.cross(horizontal, front)
        targets = np.vstack((frames["robot"][0, :3], frames["props"][0, 0, :3],
                             frames["bodies"][0, 0, :, :3]))
        delta = targets - eye[0]
        depth = delta @ front
        offset = delta @ np.stack([horizontal, vertical]).T
        image = FOCAL_MM * IMAGE_SIZE[0] / 36. * offset / depth[:, None]
        self.assertTrue((depth > 0.).all())
        self.assertTrue((np.abs(image) < np.asarray(IMAGE_SIZE) / 2.).all())
        self.assertEqual(len(np.unique(sides)), 1)

    def test_indoor_ceiling_and_rerun(self):
        case = scene("pick_self")
        a = cameras(*case, True)
        b = cameras(*case, True)
        self.assertTrue(np.all(a[0][:, 2] <= 2.52))
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)

    def test_no_prop_event_does_not_track_unrelated_items(self):
        case = scene()
        case[3][0].update(kind="shoe", prop_index=None)
        old = cameras(*case, False)
        case[0]["props"][:, 0, :3] += 8.
        new = cameras(*case, False)
        for x, y in zip(old, new):
            np.testing.assert_array_equal(x, y)
