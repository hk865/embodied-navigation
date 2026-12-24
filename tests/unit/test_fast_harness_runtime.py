"""Stream 1 快速响应 Harness 运行时单元测试（Keep-Alive、多路流水线、快探针、三段式上下文与仲裁）。"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np

from embodied_navigation.agent.adapters.dynanav_adapter import DynaNavAdapter
from embodied_navigation.agent.adapters.sentinel_coordinator import SentinelCoordinator
from embodied_navigation.agent.contracts.fast_harness import (
    DEFAULT_TACTICAL_PLAYBOOKS,
    DynamicTrackTagRecord,
    FastProbeSignal,
    FastSelectorVerdict,
)
from embodied_navigation.agent.runtime.arbiter import (
    ActiveTaskSegment,
    EventDrivenTaskArbiter,
    SceneDelta,
    TaskEvent,
    VALID_TASK_ACTIONS,
)
from embodied_navigation.agent.runtime.context_bundle import (
    ThreeSegmentContextBuilder,
    parse_fast_selector_verdict,
)
from embodied_navigation.agent.runtime.fast_probe import LocalFastProbe
from embodied_navigation.agent.runtime.four_d_embodied_loop import (
    FourDEmbodiedLoop,
    FourDLoopStepInput,
)
from embodied_navigation.agent.runtime.llm_transport import (
    DecisionCancelledError,
    DecisionHttpStatusError,
    JsonDecisionTransport,
    RequestCancelToken,
)
from embodied_navigation.agent.runtime.sentinel_transport import (
    AsyncDecisionRunner,
    SentinelVerdict,
)
from embodied_navigation.common.llm_config import LlmClientConfig
from embodied_navigation.localization_mapping.semantic_mapping import (
    FourDMemoryBridge,
    FourDObjectTracker,
)
from embodied_navigation.planning.exploration import waypoint_mailbox
from embodied_navigation.simulation.dynanav.native_waypoints import NativeWaypointTracker


class _FakeClock:
    """线程安全的确定性伪时钟。"""

    def __init__(self, initial: float = 100.0) -> None:
        self._lock = threading.Lock()
        self.now = float(initial)

    def __call__(self) -> float:
        with self._lock:
            return self.now

    def advance(self, delta_s: float) -> float:
        with self._lock:
            self.now += float(delta_s)
            return self.now


def _write_minimal_png(path: Path) -> Path:
    """写入合法的 1x1 RGB PNG 测试图像。"""
    import struct
    import zlib

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\xff\x00\x00")
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)
    return path


class _KeepAliveServer(ThreadingHTTPServer):
    """统计底层 TCP 连接建立次数的本地 HTTP/1.1 Keep-Alive 测试服务器。"""

    allow_reuse_address = True

    def __init__(self, server_address, handler_cls) -> None:
        self.accept_count = 0
        self.request_count = 0
        self.mode = "sse_done"
        self.delay_s = 0.0
        self.drop_next_keepalive = False
        self._lock = threading.Lock()
        super().__init__(server_address, handler_cls)

    def get_request(self):
        sock, addr = super().get_request()
        with self._lock:
            self.accept_count += 1
        return sock, addr


class _KeepAliveHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        _ = self.rfile.read(length) if length > 0 else b""
        srv: _KeepAliveServer = self.server  # type: ignore[assignment]
        with srv._lock:
            srv.request_count += 1
            req_idx = srv.request_count
            mode = srv.mode
            delay_s = srv.delay_s
            drop_ka = srv.drop_next_keepalive
            if drop_ka:
                srv.drop_next_keepalive = False

        if drop_ka:
            self.close_connection = True
            return

        if delay_s > 0.0:
            time.sleep(delay_s)

        if mode == "http_500":
            body = b'{"error":"upstream"}'
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            return

        if mode == "json":
            payload = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"playbook_id": "CONT", "risk": 0, "reason_code": f"req_{req_idx}"}
                            )
                        }
                    }
                ]
            }
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            return

        # SSE 流模式（chunked 编码）
        chunk_data = (
            b"data: "
            + json.dumps(
                {
                    "choices": [
                        {
                            "delta": {
                                "content": json.dumps(
                                    {"act": "CONT", "reason": f"sse_{req_idx}"}
                                )
                            }
                        }
                    ]
                }
            ).encode("utf-8")
            + b"\n\ndata: [DONE]\n\n"
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        if mode == "sse_will_close":
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        frame = f"{len(chunk_data):X}\r\n".encode("ascii") + chunk_data + b"\r\n0\r\n\r\n"
        try:
            self.wfile.write(frame)
            self.wfile.flush()
        except OSError:
            pass


class TestJsonDecisionTransportKeepAlive(unittest.TestCase):
    """验证 `JsonDecisionTransport` 接入连接池后的 Keep-Alive 复用与安全回收边界。"""

    def setUp(self) -> None:
        self.server = _KeepAliveServer(("127.0.0.1", 0), _KeepAliveHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]
        self.cfg = LlmClientConfig(
            provider="openai_compatible",
            model="qwen3.8-flash",
            base_url=f"http://127.0.0.1:{self.port}/v1",
            api_key="test-key",
            timeout_s=2.0,
        )

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def test_sse_and_json_reuse_keepalive_connection(self) -> None:
        transport = JsonDecisionTransport(self.cfg)
        self.addCleanup(transport.close)

        for idx in range(3):
            out = transport.complete(
                {"messages": [{"role": "user", "content": f"ping_{idx}"}]},
                is_complete=lambda txt: txt.strip().endswith("}"),
                deadline=time.monotonic() + 2.0,
            )
            self.assertIn("CONT", out)

        self.server.mode = "json"
        out_json = transport.complete(
            {"messages": [{"role": "user", "content": "ping_json"}]},
            is_complete=lambda txt: True,
            deadline=time.monotonic() + 2.0,
        )
        self.assertIn("CONT", out_json)

        self.assertEqual(self.server.accept_count, 1)
        self.assertEqual(transport.total_requests, 4)
        self.assertEqual(transport.reused_connections, 3)

    def test_will_close_error_and_cancel_discard_connection(self) -> None:
        transport = JsonDecisionTransport(self.cfg)
        self.addCleanup(transport.close)

        # 1) 服务端发送 Connection: close 时丢弃连接，下一次请求必须重建 TCP
        self.server.mode = "sse_will_close"
        transport.complete(
            {"messages": [{"role": "user", "content": "one"}]},
            is_complete=lambda txt: txt.strip().endswith("}"),
            deadline=time.monotonic() + 2.0,
        )
        self.server.mode = "sse_done"
        transport.complete(
            {"messages": [{"role": "user", "content": "two"}]},
            is_complete=lambda txt: txt.strip().endswith("}"),
            deadline=time.monotonic() + 2.0,
        )
        self.assertEqual(self.server.accept_count, 2)

        # 2) HTTP 500 错误丢弃连接
        self.server.mode = "http_500"
        with self.assertRaises(DecisionHttpStatusError):
            transport.complete(
                {"messages": [{"role": "user", "content": "err"}]},
                is_complete=lambda txt: True,
                deadline=time.monotonic() + 2.0,
            )

        # 3) 空闲池连接被服务端静默关闭时自动重连一次成功
        self.server.mode = "sse_done"
        transport.complete(
            {"messages": [{"role": "user", "content": "warm"}]},
            is_complete=lambda txt: txt.strip().endswith("}"),
            deadline=time.monotonic() + 2.0,
        )
        self.server.drop_next_keepalive = True
        out = transport.complete(
            {"messages": [{"role": "user", "content": "recover"}]},
            is_complete=lambda txt: txt.strip().endswith("}"),
            deadline=time.monotonic() + 2.0,
        )
        self.assertIn("CONT", out)

        # 4) 请求中取消触发 DecisionCancelledError 且不回池
        self.server.delay_s = 0.4
        tok = RequestCancelToken()
        timer = threading.Timer(0.05, tok.cancel)
        timer.start()
        self.addCleanup(timer.cancel)
        with self.assertRaises(DecisionCancelledError):
            transport.complete(
                {"messages": [{"role": "user", "content": "cancel_me"}]},
                is_complete=lambda txt: False,
                deadline=time.monotonic() + 2.0,
                cancel_token=tok,
            )


class TestAsyncDecisionRunnerPipelining(unittest.TestCase):
    """验证 `AsyncDecisionRunner` 有界多路流水线、代次取消、乱序丢弃与统计指标。"""

    def test_multi_in_flight_parallelism_and_metrics(self) -> None:
        clock = _FakeClock(100.0)
        active_lock = threading.Lock()
        active_cnt = 0
        max_concurrent = 0
        gate = threading.Event()

        def eval_fn(payload: dict) -> SentinelVerdict:
            nonlocal active_cnt, max_concurrent
            with active_lock:
                active_cnt += 1
                max_concurrent = max(max_concurrent, active_cnt)
            gate.wait(timeout=2.0)
            with active_lock:
                active_cnt -= 1
            return SentinelVerdict(act="CONT", reason=f"f{payload['idx']}", latency_ms=25.0)

        runner = AsyncDecisionRunner(
            eval_fn,
            stale_policy="completed_watermark",
            clock_fn=clock,
            max_in_flight=4,
        )
        self.addCleanup(gate.set)
        self.addCleanup(runner.shutdown)

        for idx in range(1, 5):
            self.assertTrue(runner.submit({"idx": idx}, frame_seq=idx, action_epoch=1))
        deadline = time.perf_counter() + 2.0
        while max_concurrent < 4 and time.perf_counter() < deadline:
            time.sleep(0.005)
        self.assertEqual(max_concurrent, 4)

        clock.advance(0.4)
        gate.set()
        deadline = time.perf_counter() + 2.0
        while runner.calls < 4 and time.perf_counter() < deadline:
            time.sleep(0.005)

        m = runner.metrics()
        self.assertEqual(m["max_in_flight"], 4)
        self.assertEqual(m["calls"], 4)
        self.assertGreaterEqual(m["decision_age_p50_ms"], 400.0)
        self.assertGreaterEqual(m["decision_age_p95_ms"], 400.0)
        self.assertGreater(m["effective_output_hz"], 0.0)
        self.assertIn("max_output_gap_ms", m)
        self.assertIn("stale_drop_rate", m)

    def test_epoch_advance_cancels_older_in_flight_tokens_and_drops_stale(self) -> None:
        clock = _FakeClock(50.0)
        started_1 = threading.Event()
        release_1 = threading.Event()
        observed_tokens: dict[int, RequestCancelToken] = {}

        def eval_fn(payload: dict, *, cancel_token: RequestCancelToken) -> FastSelectorVerdict:
            seq = payload["seq"]
            observed_tokens[seq] = cancel_token
            if seq == 1:
                started_1.set()
                release_1.wait(timeout=2.0)
                return FastSelectorVerdict(
                    playbook_id="HOLD_WAIT",
                    risk=2,
                    reason_code="old_epoch_1",
                    action_epoch=1,
                    frame_seq=1,
                )
            return FastSelectorVerdict(
                playbook_id="CONT",
                risk=0,
                reason_code="new_epoch_2",
                action_epoch=2,
                frame_seq=seq,
            )

        runner = AsyncDecisionRunner(
            eval_fn,
            stale_policy="completed_watermark",
            clock_fn=clock,
            max_in_flight=3,
        )
        self.addCleanup(release_1.set)
        self.addCleanup(runner.shutdown)

        self.assertTrue(runner.submit({"seq": 1}, frame_seq=1, action_epoch=1))
        self.assertTrue(started_1.wait(timeout=1.0))

        clock.advance(0.2)
        self.assertTrue(runner.submit({"seq": 2}, frame_seq=2, action_epoch=2))
        self.assertTrue(observed_tokens[1].is_cancelled)

        # 新代次快速完成后，再放行旧代次迟到结果：必须丢弃且计入 stale_drop_rate
        deadline = time.perf_counter() + 2.0
        while runner.calls < 1 and time.perf_counter() < deadline:
            time.sleep(0.005)
        clock.advance(0.2)
        release_1.set()
        deadline = time.perf_counter() + 2.0
        while runner.calls < 2 and time.perf_counter() < deadline:
            time.sleep(0.005)

        verdict = runner.poll_latest()
        self.assertIsNotNone(verdict)
        self.assertIsInstance(verdict, FastSelectorVerdict)
        self.assertEqual(verdict.action_epoch, 2)
        self.assertEqual(verdict.playbook_id, "CONT")
        m = runner.metrics()
        self.assertGreaterEqual(m["cancelled_stale_epochs"], 1)
        self.assertGreater(m["stale_drop_rate"], 0.0)


class TestThreeSegmentContextBuilderAndParser(unittest.TestCase):
    """验证三段式上下文组装器（Prefix A/B 稳定 + Delta Tail 增量）及快选输出解析器。"""

    def test_prefix_stability_and_delta_tail_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            anchor_imgs = [_write_minimal_png(root / f"anchor_{i}.png") for i in range(4)]
            front_img = _write_minimal_png(root / "front.png")

            builder = ThreeSegmentContextBuilder(allowed_image_roots=[root])
            probe1 = FastProbeSignal(
                stamp_ns=1_000_000_000,
                action_epoch=2,
                state_epoch=5,
                level="watch",
                flags=("NEAR_DYN",),
                min_clearance_m=0.85,
                nearest_track_id=7,
                nearest_ttc_s=2.1,
                stuck_duration_s=0.0,
                delta_translation_m=0.32,
                delta_time_s=0.35,
                recommended_reflex="SLOW",
            )
            track = DynamicTrackTagRecord(
                track_id=7,
                stamp_ns=1_000_000_000,
                lifecycle="confirmed",
                center_xyz=(1.5, 0.2, 0.0),
                velocity_xyz=(-0.6, 0.0, 0.0),
                extent_xyz=(0.5, 0.5, 1.7),
                semantic_label="pedestrian",
            )

            b1 = builder.build_bundle(
                topology_summary={"floors": ["F1"], "rooms": ["lobby", "hall"]},
                submap_summary={"submap_id": "submap:0", "frontiers": ["F1"]},
                prefix_b_images=anchor_imgs,
                delta_tail_image=front_img,
                probe_signal=probe1,
                track_deltas=[track],
                action_progress={"seq": 3, "dist_m": 2.4},
                prefix_revision=1,
            )
            msgs1 = builder.build_messages(b1, supports_vision=True)
            self.assertEqual(len(msgs1), 3)
            self.assertEqual(msgs1[0]["role"], "system")
            self.assertEqual(len(msgs1[1]["content"]), 5)  # 1 text + 4 images
            self.assertEqual(len(msgs1[2]["content"]), 2)  # 1 text + 1 fresh image
            self.assertIn("0.35", b1.delta_tail_text)
            self.assertIn("0.32", b1.delta_tail_text)
            self.assertIn("pedestrian", b1.delta_tail_text)

            # 第二帧仅变更 Delta Tail，Prefix A + Prefix B 必须字节级完全一致
            probe2 = FastProbeSignal(
                stamp_ns=1_330_000_000,
                action_epoch=2,
                state_epoch=5,
                level="clear",
                delta_translation_m=0.64,
                delta_time_s=0.68,
            )
            b2 = builder.build_bundle(
                topology_summary={"floors": ["F1"], "rooms": ["lobby", "hall"]},
                submap_summary={"submap_id": "submap:0", "frontiers": ["F1"]},
                prefix_b_images=anchor_imgs,
                delta_tail_image=front_img,
                probe_signal=probe2,
                prefix_revision=1,
            )
            msgs2 = builder.build_messages(b2, supports_vision=True)
            self.assertEqual(msgs1[0], msgs2[0])
            self.assertEqual(msgs1[1], msgs2[1])
            self.assertNotEqual(msgs1[2], msgs2[2])

            # 超过 4 张 Prefix B 图像应触发契约校验异常
            extra_img = _write_minimal_png(root / "extra.png")
            with self.assertRaises(ValueError):
                builder.build_bundle(prefix_b_images=[*anchor_imgs, extra_img])

    def test_parse_fast_selector_verdict_fallbacks_and_escalate(self) -> None:
        v_ok = parse_fast_selector_verdict(
            '```json\n{"playbook_id":"YIELD_LEFT","risk":2,"reason_code":"ped_right"}\n```',
            playbooks=DEFAULT_TACTICAL_PLAYBOOKS,
            action_epoch=3,
            frame_seq=9,
        )
        self.assertEqual(v_ok.playbook_id, "YIELD_LEFT")
        self.assertEqual(v_ok.risk, 2)
        self.assertFalse(v_ok.escalate)
        self.assertEqual(v_ok.action_epoch, 3)
        self.assertEqual(v_ok.frame_seq, 9)

        v_esc = parse_fast_selector_verdict(
            '{"playbook_id":"ESCALATE_SLOW","risk":3,"reason_code":"locked_door"}',
            playbooks=DEFAULT_TACTICAL_PLAYBOOKS,
        )
        self.assertEqual(v_esc.playbook_id, "ESCALATE_SLOW")
        self.assertTrue(v_esc.escalate)

        v_bad = parse_fast_selector_verdict("{broken json", fallback_playbook_id="CONT")
        self.assertEqual(v_bad.playbook_id, "CONT")
        self.assertEqual(v_bad.reason_code, "malformed_json")

        v_unk = parse_fast_selector_verdict('{"playbook_id":"FLY_AWAY","risk":1}')
        self.assertEqual(v_unk.playbook_id, "NOOP")
        self.assertTrue(v_unk.reason_code.startswith("unknown_playbook:"))

    def test_fast_selector_prompt_and_min_max_tokens(self) -> None:
        from embodied_navigation.agent.runtime.sentinel_transport import (
            FAST_SELECTOR_MIN_MAX_TOKENS,
            FastSentinelClient,
        )

        builder = ThreeSegmentContextBuilder()
        bundle = builder.build_bundle(
            topology_summary={"floors": ["F1"]},
            submap_summary={"submap_id": "s0"},
        )
        self.assertIn("ASCII<=12", bundle.prefix_a_frozen)

        cfg = LlmClientConfig(
            provider="openai_compatible",
            base_url="http://127.0.0.1:8000/v1",
            api_key="dummy-key",
            max_tokens=32,
        )
        client = FastSentinelClient(cfg)
        captured: dict[str, object] = {}

        def _fake_complete(body, deadline=None, cancel_token=None, is_complete=None):
            captured["max_tokens"] = body["max_tokens"]
            return '{"playbook_id":"CONT","risk":0,"reason_code":"clear"}'

        client.transport.complete = _fake_complete  # type: ignore[method-assign]
        verdict = client.evaluate_fast_selector(
            builder.build_messages(bundle, supports_vision=False),
            action_epoch=4,
            frame_seq=7,
        )
        self.assertEqual(captured["max_tokens"], max(64, FAST_SELECTOR_MIN_MAX_TOKENS))
        self.assertEqual(verdict.playbook_id, "CONT")
        self.assertEqual(verdict.action_epoch, 4)
        self.assertEqual(verdict.frame_seq, 7)


class TestLocalFastProbe(unittest.TestCase):
    """验证 Layer 0 本地快探针的 TTC、净空、卡滞、视觉突变与位移时间增量计算。"""

    def test_ttc_clearance_stuck_visual_and_dispatch_deltas(self) -> None:
        probe = LocalFastProbe(
            preempt_clearance_m=0.55,
            watch_clearance_m=1.10,
            preempt_ttc_s=1.50,
            watch_ttc_s=3.00,
            stuck_watch_s=1.20,
            stuck_escalate_s=2.50,
            visual_anomaly_threshold=0.30,
            robot_radius_m=0.30,
        )
        probe.mark_layer1_dispatched(stamp_ns=1_000_000_000, position_xyz=(0.0, 0.0, 0.0))

        # 1) 动态行人迎面接近：TTC 进入 watch -> preempt
        ped = DynamicTrackTagRecord(
            track_id=12,
            stamp_ns=1_500_000_000,
            lifecycle="confirmed",
            center_xyz=(2.0, 0.0, 0.0),
            velocity_xyz=(-1.2, 0.0, 0.0),
            extent_xyz=(0.4, 0.4, 1.7),
        )
        img_a = np.zeros((48, 64, 3), dtype=np.uint8)
        sig1 = probe.probe(
            stamp_ns=1_500_000_000,
            action_epoch=1,
            state_epoch=2,
            robot_xyz=(0.5, 0.0, 0.0),
            robot_velocity_xyz=(0.5, 0.0, 0.0),
            tracks=[ped],
            visual_frame=img_a,
        )
        self.assertEqual(sig1.level, "preempt")
        self.assertIn("NEAR_DYN", sig1.flags)
        self.assertEqual(sig1.nearest_track_id, 12)
        self.assertIsNotNone(sig1.nearest_ttc_s)
        self.assertLessEqual(sig1.nearest_ttc_s, 1.5)
        self.assertAlmostEqual(sig1.delta_translation_m, 0.5, places=3)
        self.assertAlmostEqual(sig1.delta_time_s, 0.5, places=3)

        # 2) 无障碍原地卡滞超过 stuck_escalate_s 触发 escalate，同时检测视觉突变
        probe.mark_layer1_dispatched(stamp_ns=2_000_000_000, position_xyz=(0.5, 0.0, 0.0))
        sig2 = probe.probe(
            stamp_ns=2_000_000_000,
            action_epoch=1,
            robot_xyz=(0.5, 0.0, 0.0),
            motion_active=True,
            visual_frame=img_a,
        )
        self.assertEqual(sig2.level, "clear")

        img_b = np.full((48, 64, 3), 255, dtype=np.uint8)
        sig3 = probe.probe(
            stamp_ns=4_800_000_000,
            action_epoch=1,
            robot_xyz=(0.51, 0.0, 0.0),
            motion_active=True,
            visual_frame=img_b,
        )
        self.assertEqual(sig3.level, "escalate")
        self.assertTrue(any(f.startswith("STUCK_") for f in sig3.flags))
        self.assertIn("VISUAL_ANOMALY", sig3.flags)
        self.assertGreaterEqual(sig3.stuck_duration_s, 2.5)
        self.assertGreater(probe.metrics()["layer0_probe_hz"], 0.0)


class TestArbiterAndAdapterIntegration(unittest.TestCase):
    """验证仲裁器优先级、DynaNav 预案执行/慢脑升级与 4D 闭环/协调器接线。"""

    def test_arbiter_strict_priority_layer0_over_layer1_over_layer2(self) -> None:
        self.assertIn("playbook", VALID_TASK_ACTIONS)
        self.assertIn("escalate", VALID_TASK_ACTIONS)
        ev = TaskEvent(
            run_id="r1",
            action_epoch=2,
            active_seq=1,
            action="playbook",
            reason="yield",
            playbook_id="YIELD_LEFT",
            maneuver_params=DEFAULT_TACTICAL_PLAYBOOKS["YIELD_LEFT"].to_maneuver_params(),
        )
        self.assertEqual(ev.to_dict()["playbook_id"], "YIELD_LEFT")

        arbiter = EventDrivenTaskArbiter()
        seg = ActiveTaskSegment(
            run_id="r1",
            action_epoch=2,
            active_seq=1,
            target_label="chair",
            goal_xyz_m=(3.0, 0.0, 0.0),
            robot_xyz_m=(0.0, 0.0, 0.0),
            turning_circle_safe=True,
        )
        l2_delta = SceneDelta(
            kind="target_candidate",
            observation_id="obs1",
            pose_revision=0,
            confidence=0.95,
            evidence_status="observed",
            target_id="M1",
            label="chair",
            goal_xyz_m=(5.0, 0.0, 0.0),
        )
        l1_verdict = FastSelectorVerdict(
            playbook_id="YIELD_LEFT",
            risk=2,
            reason_code="ped_ahead",
            action_epoch=2,
            frame_seq=5,
        )
        l0_preempt = FastProbeSignal(
            stamp_ns=1_000_000_000,
            action_epoch=2,
            state_epoch=0,
            level="preempt",
            flags=("NEAR_DYN",),
            min_clearance_m=0.20,
            nearest_ttc_s=0.35,
            recommended_reflex="STOP",
        )

        # Layer 0 preempt 必须压制 Layer 1 与 Layer 2
        d0 = arbiter.evaluate(
            seg,
            scene_deltas=[l2_delta],
            fast_verdict=l1_verdict,
            probe_signal=l0_preempt,
            now_s=10.0,
        )
        self.assertEqual(d0.task_event.action, "cancel")
        self.assertEqual(d0.task_event.triggered_by, "layer0_fast_probe")

        # 无 Layer 0 抢占时，最新代次 Layer 1 必须压制 Layer 2 SceneDelta
        d1 = arbiter.evaluate(
            seg,
            scene_deltas=[l2_delta],
            fast_verdict=l1_verdict,
            now_s=10.1,
        )
        self.assertEqual(d1.task_event.action, "playbook")
        self.assertEqual(d1.task_event.playbook_id, "YIELD_LEFT")
        self.assertEqual(d1.task_event.action_epoch, 3)

        # 同代次乱序旧 frame_seq 的 Layer 1 裁决必须被丢弃，退回 Layer 2
        stale_l1 = FastSelectorVerdict(
            playbook_id="STEP_BACK",
            risk=2,
            reason_code="late_frame",
            action_epoch=2,
            frame_seq=3,
        )
        d2 = arbiter.evaluate(
            seg,
            scene_deltas=[l2_delta],
            fast_verdict=stale_l1,
            now_s=10.2,
        )
        self.assertEqual(d2.task_event.action, "preempt")
        self.assertEqual(d2.task_event.triggered_by, "scene_delta")

    def test_dynanav_adapter_dispatches_playbook_and_escalate_without_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mb = waypoint_mailbox.mailbox_for(tmp)
            tracker = NativeWaypointTracker(
                {
                    "slam_pose_source": "livo_post_vio",
                    "speed_mps": 0.6,
                    "motion_end_s": 200.0,
                    "interactive_mailbox": str(mb),
                }
            )
            clock = _FakeClock(10.0)
            sim_state = {"sim_s": 0.0}
            verdict_queue: list[FastSelectorVerdict | None] = [
                FastSelectorVerdict(
                    playbook_id="YIELD_LEFT",
                    risk=2,
                    reason_code="yield_ped",
                    action_epoch=1,
                    frame_seq=1,
                ),
                None,
                FastSelectorVerdict(
                    playbook_id="ESCALATE_SLOW",
                    risk=3,
                    reason_code="need_slow_brain",
                    action_epoch=2,
                    frame_seq=2,
                    escalate=True,
                ),
            ]

            def _tick_mailbox() -> None:
                clock.advance(0.05)
                sim_state["sim_s"] += 0.05
                now_w = time.perf_counter()
                tracker.tick(
                    current_sim_s=sim_state["sim_s"],
                    odom_stamp_s=sim_state["sim_s"],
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
                    imu_source_stamp_s=sim_state["sim_s"],
                    imu_arrival_wall_s=now_w,
                    imu_frame="body",
                    imu_valid=True,
                )

            adapter = DynaNavAdapter(
                tmp,
                mailbox=mb,
                fast_verdict_provider=lambda _obs: verdict_queue.pop(0) if verdict_queue else None,
                tick_hook=_tick_mailbox,
                clock_fn=clock,
                sleep_fn=lambda dt: clock.advance(dt),
            )
            self.addCleanup(adapter.close)

            _tick_mailbox()
            payload = adapter.submit_goto([4.0, 0.0, 0.0])
            res = adapter.wait_for_action_with_arbiter(payload, target_label="sofa", timeout_s=5.0)

            self.assertEqual(res["status"], "escalated_to_slow_brain")
            self.assertTrue(res["wake_main_agent"])
            self.assertTrue(res["recoverable"])
            self.assertEqual(res["playbook_id"], "ESCALATE_SLOW")
            self.assertEqual(res["saved_goal_xyz_m"], [4.0, 0.0, 0.0])
            receipts = waypoint_mailbox.tail_receipts(mb, count=20)
            self.assertFalse(any(r.get("event") == "cancel_accepted" for r in receipts))
            self.assertTrue(any(r.get("event") == "maneuver_accepted" for r in receipts))
            actions_seen = [ev["action"] for ev in res["arbiter_events"]]
            self.assertEqual(actions_seen, ["playbook", "escalate"])

    def test_four_d_loop_and_sentinel_coordinator_backward_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mb = waypoint_mailbox.mailbox_for(tmp)
            tracker_hw = NativeWaypointTracker(
                {
                    "slam_pose_source": "livo_post_vio",
                    "speed_mps": 0.6,
                    "motion_end_s": 200.0,
                    "interactive_mailbox": str(mb),
                }
            )
            now_w = time.perf_counter()
            tracker_hw.tick(
                current_sim_s=0.0,
                odom_stamp_s=0.0,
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
                imu_source_stamp_s=0.0,
                imu_arrival_wall_s=now_w,
                imu_frame="body",
                imu_valid=True,
            )
            adapter = DynaNavAdapter(tmp, mailbox=mb)
            self.addCleanup(adapter.close)
            tracker = FourDObjectTracker()
            bridge = FourDMemoryBridge()
            loop = FourDEmbodiedLoop(
                tmp,
                mailbox=mb,
                four_d_tracker=tracker,
                memory_bridge=bridge,
                adapter=adapter,
            )
            adapter.submit_goto([2.0, 0.0, 0.0])
            loop._active_seq = 1
            loop._active_goal_xyz_m = (2.0, 0.0, 0.0)
            rep = loop.step(
                FourDLoopStepInput(
                    step_time_s=0.1,
                    pose_revision=0,
                    T_world_body=np.eye(4),
                    probe_signal=FastProbeSignal(
                        stamp_ns=100_000_000,
                        action_epoch=1,
                        state_epoch=0,
                        level="escalate",
                        flags=("STUCK_3.1s",),
                        stuck_duration_s=3.1,
                    ),
                )
            )
            self.assertEqual(rep.action_taken, "escalate")
            self.assertIsNotNone(rep.arbiter_decision)
            self.assertTrue(rep.arbiter_decision.wake_main_agent)

            runner = AsyncDecisionRunner(
                lambda _p: FastSelectorVerdict(
                    playbook_id="HOLD_WAIT",
                    risk=2,
                    reason_code="dynamic_wait",
                    action_epoch=0,
                    frame_seq=1,
                ),
                max_in_flight=2,
            )
            self.addCleanup(runner.shutdown)
            coord = SentinelCoordinator(mb, runner)
            sub = coord.submit_observation(
                observation={"pose": {"position_xyz_m": [0.0, 0.0, 0.0]}},
                candidates=[],
                probe_signal=FastProbeSignal(
                    stamp_ns=100_000_000,
                    action_epoch=0,
                    state_epoch=0,
                    level="watch",
                    flags=("NEAR_DYN",),
                ),
            )
            self.assertTrue(sub["submitted"])
            deadline = time.perf_counter() + 1.5
            disp = None
            while time.perf_counter() < deadline:
                disp = coord.poll_and_dispatch()
                if disp is not None:
                    break
                time.sleep(0.005)
            self.assertIsNotNone(disp)
            self.assertTrue(disp["dispatched"])
            self.assertEqual(disp["payload"]["action"], "maneuver")


if __name__ == "__main__":
    unittest.main()
