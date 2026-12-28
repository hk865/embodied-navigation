"""验证原生物理逐步取回结果。只有采用物理视图的在线人群可以合并曝光间的副本写入。"""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call

from embodied_navigation.simulation.dynanav.capture.physics import PhysicsStepper


def stepper(*, crowd=True, fabric=True, rtx=True):
    return PhysicsStepper(art=None, experiment={}, indices=[], use_fabric=fabric, imu_sensor=None,
                          receipts=SimpleNamespace(result={}), spawn=None, physical_speed_guard=None,
                          imu_mount=None, mount=None, sync_usd_for_camera=rtx, mirror_at_exposure=crowd)


class LivingRenderCadence(unittest.TestCase):
    def test_each_step_fetched_and_current_when_exposed(self):
        instance = stepper()
        physx = Mock()
        timeline = []
        sim = physx.get_physx_simulation_interface()
        usd = physx.get_physx_interface()
        for tick in range(1, 46):
            sim.fetch_results.side_effect = lambda: timeline.append(("fetch", tick))
            usd.update_transformations.side_effect = lambda *args: timeline.append(("write", tick))
            instance._sync_results(physx, not tick % 20)
        self.assertEqual(timeline, [(op, tick) for tick in range(1, 46)
                                    for op in (("fetch",) if tick % 20 else ("fetch", "write"))])
        self.assertEqual(instance.mirror, {"fetches": 45, "writes": 2})
        self.assertEqual(usd.update_transformations.call_args_list, [call(False, True, True, False)] * 2)

    def test_non_living_and_non_fabric_preserve_writes(self):
        for instance in (stepper(crowd=False), stepper(fabric=False), stepper(rtx=False)):
            with self.subTest(config=vars(instance)):
                physx = Mock()
                instance._sync_results(physx, False)
                instance._sync_results(physx, True)
                self.assertEqual(physx.get_physx_simulation_interface().fetch_results.call_count, 2)
                self.assertEqual(physx.get_physx_interface().update_transformations.call_count, 2)
                self.assertNotIn("usd_exposure_mirror", instance.receipts.result)
