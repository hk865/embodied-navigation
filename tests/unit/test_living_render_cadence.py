"""验证原生物理逐步取回结果。只有采用物理视图的在线人群可以合并曝光间的副本写入。"""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call

from embodied_navigation.simulation.dynanav.capture.physics import PhysicsStepper, exposure_step


def stepper(*, crowd=True, fabric=True, rtx=True):
    return PhysicsStepper(art=None, experiment={}, indices=[], use_fabric=fabric, imu_sensor=None,
                          receipts=SimpleNamespace(result={}), spawn=None, physical_speed_guard=None,
                          imu_mount=None, mount=None, sync_usd_for_camera=rtx, mirror_at_exposure=crowd)


class LivingRenderCadence(unittest.TestCase):
    def test_installation_phase_cannot_shift_exposure_or_readout_clock(self):
        for startup in (0, 1, 3, 8):
            for instance in (stepper(), stepper(crowd=False)):
                for stride in (10, 20):
                    stamps = []
                    for k in range(1, 121):
                        before = (startup + k - 1) / 200.
                        tick = exposure_step(k, before + .005, instance.mirror_at_exposure)
                        self.assertEqual(tick, exposure_step(k, (startup + k) / 200., instance.mirror_at_exposure))
                        if tick % stride == 0:
                            stamps.append(k + startup)
                    origin = 0 if instance.mirror_at_exposure else startup
                    self.assertEqual(stamps, list(range(stride + origin, 121 + origin, stride)))

    def test_synchronous_manager_owns_fetch_without_a_second_propagation(self):
        instance, manager, fabric, settings, physx = stepper(), Mock(), Mock(), Mock(), Mock()
        manager.get_physics_dt.return_value = .005
        calls = []
        manager.step.side_effect = lambda **kw: calls.append("physics")
        fabric.update.side_effect = lambda *args: calls.append("fabric")
        usd = physx.get_physx_interface()
        usd.update_transformations.side_effect = lambda *args: calls.append("usd")
        for step in range(1, 61):
            instance._advance_crowd(manager, fabric, settings, step, 20, step % 20 == 0, (step-1)*.005)
            instance._sync_results(physx, step % 20 == 0, results_ready=True)
        self.assertEqual(calls, (["physics", "fabric"] * 20 + ["usd"]) * 3)
        self.assertEqual(instance.mirror, {"fetches": 0, "writes": 3})
        physx.get_physx_simulation_interface().fetch_results.assert_not_called()

    def test_first_exposure_preserves_imu_bootstrap_and_each_step_preserves_motion_history(self):
        instance = stepper()
        manager, fabric, settings = Mock(), Mock(), Mock()
        manager.get_physics_dt.return_value = .005
        order = []
        manager.step.side_effect = lambda **kw: order.append(("step", kw))
        fabric.update.side_effect = lambda t, dt: order.append(("fabric", t, dt))
        for step in range(1, 64):
            instance._advance_crowd(manager, fabric, settings, step, 20, step % 20 == 0, step*.005)
        self.assertEqual(order, [op for i in range(1, 64) for op in (
            ("step", dict(steps=1, update_fabric=False)), ("fabric", i*.005, .005))])
        self.assertEqual(settings.set_bool.call_args_list,
                         [call("/physics/updateToUsd", flag) for flag in (False, True, False, True, False)])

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
