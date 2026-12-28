"""以间歇遮挡、近足障碍和同一物体二次坠落验证个体反应的因果边界。"""

import unittest

import numpy as np

from embodied_navigation.simulation.street.living.perception import Percept, Sense, StimulusBus, Visual
from embodied_navigation.simulation.street.living.reaction import witness
from embodied_navigation.simulation.street.living.world import limit_footstep
from living_fixtures import dog, world


class AttentionTests(unittest.TestCase):
    def test_fall_waits_for_free_swept_path(self):
        env = world(layout="ward")
        a, p, passer = env.activities, env.people[6], env.people[15]
        a.gates.add("fall")
        passer.xy = p.xy - [1., 0.]
        self.assertEqual(a.next(p, 60., Percept()).label, "winded")
        passer.xy = p.xy - [1., 1.]
        passer.velocity = np.array([0., 1.5])
        self.assertEqual(a.next(p, 61., Percept()).label, "winded")
        passer.velocity[:] = 0.
        self.assertEqual(a.next(p, 62., Percept()).label, "fallen")
        self.assertEqual(sum(r["kind"] == "person_fall" for r in env.log), 1)

    def test_foot_clearance_without_oracle_or_social_trigger(self):
        env = world()
        p = env.people[1]
        sense = Sense(env.cfg, 1)
        axis = np.array([[-1., 0., 0.]])
        hip = np.array([np.r_[p.xy, 1.]])
        for dist, direct, detected in ((1.5, True, False), (.86, False, False), (.86, True, True)):
            obj = dog(p.xy + [dist, 0.])
            out = sense.sample(0., [p], hip + [0, 0, .7], axis, hip, obj, StimulusBus(), lambda *_: direct)[0]
            self.assertEqual(out.leg_obstacle is not None, detected)
            self.assertFalse(out.startled)
            self.assertFalse(out.channel)
            self.assertIsNone(out.dog)
            if detected:
                np.testing.assert_allclose(out.leg_obstacle, obj.xyz[:2])
        self.assertEqual(sense.footing_ticks[0], 1)
        offset = np.array([.89, 0.])
        for v in (np.array([1.2, .2]), np.array([-1., 0]), np.array([0., 1.])):
            u = limit_footstep(v, offset, .1)
            self.assertGreaterEqual(np.linalg.norm(offset - .1*u), .84 - 1e-9)
            if v[0] <= 0:
                np.testing.assert_array_equal(v, u)

    def test_secondary_pulses_do_not_restart_a_glance(self):
        env = world()
        p = env.people[8]
        source = np.r_[p.xy + [1., 0.], 1.]
        crowd = Percept(visible=[Visual("gather", 7, source)])
        for i in range(80):
            obs = crowd if i % 2 == 0 else Percept()
            intent = witness(p, obs, i / 10, env.net, env.announce)
            if i < 8:
                self.assertEqual(intent.label, "rubberneck")
        self.assertEqual(sum(r["kind"] == "secondary_attention" for r in env.log), 1)
        p.start("shoe", 11., 5.)
        self.assertIsNone(witness(p, crowd, 11., env.net, env.announce))
        self.assertIsNone(p.incident)

    def test_animating_box_does_not_reset_social_attention(self):
        env = world()
        p = env.people[7]
        obj = np.r_[p.xy + [1., 0.], .44]
        for i in range(220):
            stim = Visual("box_down", -1, obj, onset=1.)
            current = witness(p, Percept(visible=[stim]), i/10, env.net, env.announce)
            if i > 150:
                self.assertIsNone(current)
        self.assertEqual(sum(r["kind"] == "witness_check" for r in env.log), 1)
        stim = Visual("box_down", -1, obj, onset=22.)
        self.assertEqual(witness(p, Percept(visible=[stim]), 23., env.net, env.announce).label, "kneel_check")
        self.assertEqual(sum(r["kind"] == "witness_check" for r in env.log), 2)
