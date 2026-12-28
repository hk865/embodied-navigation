"""用合成视线和连续物理增量核验语义延迟、近身惊扰及失衡的接触边界。"""

import unittest

import numpy as np

from embodied_navigation.simulation.street.living.perception import Sense, StimulusBus, Visual
from living_fixtures import dog, world


class ResponseTests(unittest.TestCase):
    def test_sound_does_not_identify_the_patient_or_remove_phone_latency(self):
        env = world()
        p = env.people[1]
        self.assertTrue(p.phone_active)
        p.reaction_s = .8
        hips = np.array([np.r_[p.xy, 1.]])
        target = dog(p.xy + [2.1, 0.])
        axis = np.array([[1., 0., 0.]])
        sense, bus = Sense(env.cfg, 1), StimulusBus()
        bus.emit(target.xyz, 12., 0.)

        def perceive(t, clear=True, onset=0.):
            bus.begin(t)
            bus.images.append(Visual("person_down", 4, target.xyz, onset=onset))
            return sense.sample(t, [p], hips, axis, hips, target, bus, lambda *_: clear)[0]

        first = perceive(0.)
        self.assertEqual(first.bearing, 0.)
        self.assertFalse(first.visible)
        self.assertFalse(perceive(.6).visible)
        self.assertFalse(perceive(.7, False).visible)
        self.assertFalse(perceive(.8).visible)
        self.assertFalse(perceive(1.5).visible)
        ready = perceive(1.6)
        self.assertIs(ready.dog, target)
        self.assertEqual([s.kind for s in ready.visible], ["person_down"])
        self.assertFalse(perceive(1.7, onset=1.7).visible)
        self.assertFalse(perceive(2.4, onset=1.7).visible)
        self.assertTrue(perceive(2.5, onset=1.7).visible)

    def test_urgent_footsteps_are_not_subject_to_semantic_latency(self):
        env = world()
        p = env.people[1]
        hips = np.array([np.r_[p.xy, 1.]])
        target = dog(p.xy + [.8, 0.], (-.6, 0.))
        bus = StimulusBus()
        bus.images.append(Visual("box_down", -1, target.xyz))
        result, = Sense(env.cfg, 1).sample(0., [p], hips, np.array([[1., 0., 0.]]), hips,
                                            target, bus, lambda *_: True)
        self.assertEqual(result.channel, "pressure")
        self.assertTrue(result.startled)
        self.assertFalse(result.visible)
