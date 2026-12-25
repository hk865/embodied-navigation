"""时序与并发加固回归单测：覆盖 7 项已确认的崩溃/卡死/超时/占用缺陷修复。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from embodied_navigation.agent.adapters.dynanav_adapter import DynaNavAdapter
from embodied_navigation.agent.adapters.habitat_scene_pool import SharedHabitatSceneHost
from embodied_navigation.agent.adapters.scene_vision_cache import SceneVisionCache
from embodied_navigation.agent.runtime.arbiter import EventDrivenTaskArbiter
from embodied_navigation.agent.runtime.llm_transport import OpenCodeToolChatClient
from embodied_navigation.common.llm_config import LlmClientConfig
from embodied_navigation.localization_mapping.fast_livo2_source import (
    FAST_LIVO2_BUILD_PATCHES,
    stage_fast_livo2_source,
)
from embodied_navigation.planning.exploration import waypoint_mailbox
from embodied_navigation.simulation.dynanav.capture.control import ControlLoop
from embodied_navigation.simulation.dynanav.native_waypoints import NativeWaypointTracker
from yaw_acceptance_fixtures import YawRig


class _FakeVec:
    """最小速度向量桩，模拟 Isaac Tensor.numpy() 返回。"""

    def __init__(self, xyz: list[float]) -> None:
        self._arr = np.asarray([xyz], dtype=float)

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeReceipts:
    """最小收据对象桩。"""

    def __init__(self) -> None:
        self.result: dict = {}
        self.saved = 0

    def save(self) -> None:
        self.saved += 1


class _FakeSim:
    """最小 Habitat 场景仿真桩。"""

    def __init__(self, *, block_on_call: threading.Event | None = None) -> None:
        class _State:
            position = np.zeros(3, dtype=np.float32)
            rotation = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        class _Agent:
            def __init__(self) -> None:
                self._st = _State()

            def get_state(self):
                return self._st

            def set_state(self, st) -> None:
                self._st = st

        self.agents = [_Agent()]
        self._block = block_on_call

    def close(self) -> None:
        if self._block is not None:
            self._block.set()


class TimingAndConcurrencyHardeningTest(unittest.TestCase):
    """验证 7 项高影响时序/并发加固修复。"""

    def test_yaw_space_max_sim_age_is_decoupled_from_pose_age(self) -> None:
        """独立配置 yaw_space_max_sim_age_s 时，0.35s 转向回执放行而不影响 0.25s 里程计门限。"""
        from embodied_navigation.simulation.dynanav.pct_scan_waypoints import PctScanWaypointTracker

        with tempfile.TemporaryDirectory() as directory:
            rig = YawRig(directory)
            rig.adapter = PctScanWaypointTracker(dict(
                slam_pose_source="livo_post_vio", speed_mps=0.5, motion_end_s=None,
                yaw_space_max_sim_age_s=0.40,
                interactive_mailbox=str(rig.mailbox),
            ))
            rig.request(delta_yaw_rad=0.3)
            rig.tick(10.0)
            old = rig.feedback()
            old["received_wall_s"] = 10.35
            rig.write_feedback(old)
            command, _ = rig.tick(10.35, odom_stamp_s=10.35)
            self.assertGreater(command[2], 0.0)
            # 超过 0.40s 仍必须拒收为 rotation_space_stale
            old["received_wall_s"] = 10.45
            rig.write_feedback(old)
            held, _ = rig.tick(10.45, odom_stamp_s=10.45)
            self.assertEqual(held, [0.0, 0.0, 0.0])

    def test_stop_park_wait_times_out_cleanly_instead_of_hanging(self) -> None:
        """机器人停令后持续抖动（‖w‖=0.175）时，到达 max_stop_park_wait_s 干净退出并标明超时。"""
        with tempfile.TemporaryDirectory() as directory:
            stop_file = Path(directory) / "stop_request.json"
            stop_file.write_text(json.dumps({"reason": "operator_stop"}), encoding="utf-8")
            receipts = _FakeReceipts()
            loop = ControlLoop(
                experiment={"max_stop_park_wait_s": 8.0},
                gt_diagnostic=False,
                interactive_control=True,
                robogauge=True,
                target_speed=0.9,
                indices=list(range(12)),
                target=None,
                tracker=None,
                policy=None,
                receipts=receipts,
                latest_nav=[None],
                latest_odom=[None],
            )
            jitter_v = _FakeVec([0.009, 0.0, 0.0])
            jitter_w = _FakeVec([0.0, 0.0, 0.175])
            with patch.dict("os.environ", {"NAV_STOP_REQUEST": str(stop_file)}):
                self.assertFalse(loop.check_termination(iteration=19, actual_time=10.0, v=jitter_v, w=jitter_w))
                self.assertFalse(loop.check_termination(iteration=39, actual_time=17.9, v=jitter_v, w=jitter_w))
                self.assertTrue(loop.check_termination(iteration=59, actual_time=18.0, v=jitter_v, w=jitter_w))
            self.assertEqual(receipts.result["end_reason"], "navigation_terminal_park_timeout")
            self.assertEqual(receipts.result["stop_park_timeout"]["max_wait_s"], 8.0)
            self.assertAlmostEqual(receipts.result["stop_park_timeout"]["angular_speed_rps"], 0.175, places=6)

    def test_llm_local_queue_timeout_does_not_trip_shared_circuit_breaker(self) -> None:
        """并发信号量满载导致本地排队超时时，按剩余预算返回且不计入远端 120s 共享熔断。"""
        sem = threading.Semaphore(0)
        cfg = LlmClientConfig(
            provider="deepseek",
            model="test-model",
            base_url="http://127.0.0.1:9/v1",
            api_key="k",
            timeout_s=0.08,
            max_tokens=32,
        )
        client = OpenCodeToolChatClient(
            cfg,
            concurrency_semaphore=sem,
            circuit_failure_threshold=2,
            circuit_open_s=120.0,
            max_same_route_retries=2,
        )
        # 连续 4 次本地排队超时都不应触发远端熔断开路
        for _ in range(4):
            t0 = time.monotonic()
            turn = client.complete_turn([{"role": "user", "content": "hi"}], ())
            dt = time.monotonic() - t0
            self.assertTrue(turn.fallback)
            self.assertEqual(turn.error_reason, "transport_error:local_queue_timeout")
            self.assertLess(dt, 0.5)
        self.assertEqual(client.local_queue_timeouts, 4)
        self.assertEqual(client.physical_requests, 0)
        lease = client._circuit.acquire_primary_lease(time.monotonic())
        self.assertTrue(lease.try_primary)

    def test_shared_scene_host_times_out_on_hung_rpc_and_startup(self) -> None:
        """SharedHabitatSceneHost 在启动或单次 RPC 卡死时按预算超时，不永久挂死调用线程。"""
        release_startup = threading.Event()
        try:
            with self.assertRaises(TimeoutError):
                SharedHabitatSceneHost(
                    sim_factory=lambda: (release_startup.wait(5.0), _FakeSim())[1],
                    precompute_gt=False,
                    startup_timeout_s=0.1,
                )
        finally:
            release_startup.set()

        release_rpc = threading.Event()
        host = SharedHabitatSceneHost(
            sim_factory=lambda: _FakeSim(block_on_call=release_rpc),
            precompute_gt=False,
            rpc_timeout_s=0.1,
        )
        try:
            with self.assertRaises(TimeoutError):
                host.execute_raw(lambda _sim: release_rpc.wait(5.0))
            with self.assertRaises(RuntimeError):
                host.execute_raw(lambda _sim: 123)
        finally:
            release_rpc.set()
            host.close()

    def test_fast_livo2_patch_0023_raises_sub_pcl_queue_depth_to_32(self) -> None:
        """0023 构建期补丁必须将 3 处激光订阅队列深度由 4 升至 32，并保持图像订阅为 4。"""
        self.assertIn("0023-complete-scan-queue-depth.patch", FAST_LIVO2_BUILD_PATCHES)
        repo_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as td:
            staged = stage_fast_livo2_source(repo_root / "third_party/fast_livo2", Path(td) / "stage")
            src = (staged / "fast_livo2_core/src/LIVMapper.cpp").read_text(encoding="utf-8")
            self.assertEqual(src.count("rclcpp::SensorDataQoS().keep_last(32)"), 3)
            self.assertEqual(src.count("rclcpp::SensorDataQoS().keep_last(4)"), 1)

    def test_arbiter_yaw_execution_ttl_exceeds_dispatch_ttl(self) -> None:
        """仲裁派发 TTL 为 5s 时，半圈 yaw 下发给控制器的执行 TTL 仍应充足（>=35s）。"""
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_yaw_ttl"
            mb = waypoint_mailbox.mailbox_for(run_dir)
            captured_ttls: list[float] = []
            tracker = NativeWaypointTracker(
                {
                    "slam_pose_source": "livo_post_vio",
                    "speed_mps": 0.6,
                    "motion_end_s": 200.0,
                    "interactive_mailbox": str(mb),
                }
            )
            sim_s = [10.0]

            def _tick_hook() -> None:
                sim_s[0] += 0.02
                now_w = time.perf_counter()
                tracker.tick(
                    current_sim_s=sim_s[0],
                    odom_stamp_s=sim_s[0],
                    position=[0.0, 0.0, 0.0],
                    quat_wxyz=[1.0, 0.0, 0.0, 0.0],
                    estimated_velocity=None,
                    measured_yaw_rate=0.0,
                    ready=True,
                    now_wall=now_w,
                    arrival_wall=now_w,
                    frame_id="camera_init",
                    child_frame_id="body",
                    pose_source="livo_post_vio",
                    imu_source_stamp_s=sim_s[0],
                    imu_arrival_wall_s=now_w,
                    imu_frame="go2_imu",
                    imu_valid=True,
                )

            arbiter = EventDrivenTaskArbiter(default_event_ttl_s=5.0)
            adapter = DynaNavAdapter(
                run_dir=run_dir,
                pose_source="livo_post_vio",
                arbiter=arbiter,
                ttl_s=5.0,
                poll_interval_s=0.005,
                step_timeout_s=0.5,
                tick_hook=_tick_hook,
            )
            self.addCleanup(adapter.close)
            orig_submit_yaw = adapter.submit_yaw

            def _spy_submit_yaw(*args, **kwargs):
                captured_ttls.append(float(kwargs["ttl_s"]))
                return orig_submit_yaw(*args, **kwargs)

            adapter.submit_yaw = _spy_submit_yaw  # type: ignore[method-assign]
            # 构造一个直接触发 yaw 的决策事件，验证执行 TTL 解耦。
            from embodied_navigation.agent.runtime.arbiter import ArbiterDecision, TaskEvent

            def _fake_eval(segment, **_kw):
                if not captured_ttls:
                    return ArbiterDecision(
                        task_event=TaskEvent(
                            run_id=adapter.run_id,
                            action_epoch=segment.action_epoch + 1,
                            active_seq=segment.active_seq,
                            action="yaw",
                            reason="needs_active_loop",
                            deadline_s=time.monotonic() + 5.0,
                            recoverable=True,
                            triggered_by="arbiter",
                        ),
                        wake_main_agent=True,
                    )
                return ArbiterDecision(
                    task_event=TaskEvent(
                        run_id=adapter.run_id,
                        action_epoch=segment.action_epoch,
                        active_seq=segment.active_seq,
                        action="continue",
                        reason="ok",
                        recoverable=True,
                        triggered_by="arbiter",
                    ),
                    wake_main_agent=False,
                )

            with patch.object(arbiter, "evaluate", side_effect=_fake_eval):
                payload = adapter.submit_goto([3.0, 0.0, 0.0])
                _tick_hook()
                adapter.wait_for_action_with_arbiter(payload, timeout_s=0.2)
            self.assertTrue(captured_ttls)
            self.assertGreaterEqual(captured_ttls[0], 35.0)

    def test_scene_vision_cache_shares_failure_within_concurrent_batch_only(self) -> None:
        """并发同键推理失败时只调用 1 次 infer；批次结束后再次调用仍会重试。"""
        cache = SceneVisionCache()
        entered = threading.Event()
        release = threading.Event()
        calls = [0]
        lock = threading.Lock()

        def _infer():
            with lock:
                calls[0] += 1
                idx = calls[0]
            if idx == 1:
                entered.set()
                release.wait(2.0)
                return {"ok": False, "attempt": idx}
            return {"ok": True, "attempt": idx}

        def _call():
            return cache.read(("s", "k"), _infer, lambda r: bool(r["ok"]))

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_call) for _ in range(4)]
            self.assertTrue(entered.wait(1.0))
            time.sleep(0.05)
            release.set()
            results = [f.result(timeout=2.0) for f in futs]
        self.assertEqual(calls[0], 1)
        self.assertTrue(all(not r["ok"] for r in results))
        # 失败未写入持久缓存，下一批次重新调用会成功。
        second = _call()
        self.assertEqual(calls[0], 2)
        self.assertTrue(second["ok"])


if __name__ == "__main__":
    unittest.main()
