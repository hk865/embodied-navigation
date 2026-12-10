"""传输抗抖动重试、带代次阈值熔断、空响应轮治理与工具批钩子专项单测。"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import ssl
import tempfile
import threading
import unittest
from unittest import mock

from embodied_navigation.agent.adapters.habitat_official_episodes import (
    OfficialEpisodeSpec,
    OfficialGoalObject,
    OfficialSubtaskGoal,
)
from embodied_navigation.agent.runtime.context import PrefixStableContextManager
from embodied_navigation.agent.runtime.llm_transport import (
    OpenCodeToolChatClient,
    _is_retryable_failover_error,
)
from embodied_navigation.agent.runtime.runtime import EmbodiedAgentRuntime
from embodied_navigation.agent.runtime.types import (
    AssistantTurn,
    FinishCheckResult,
    ToolCall,
    ToolResult,
    ToolSpec,
    TurnUsage,
)

from llm_transport_test_fixtures import _make_cfg


class TestLlmTransportRetryAndCircuit(unittest.TestCase):
    """验证传输层错误分类、同路由退避重试、带代次所有权熔断与严格同模型别名校验。"""

    def test_retryable_error_classification_includes_ssl_and_excludes_cert_errors(self) -> None:
        """瞬态 TLS/断流错误必须可重试，而证书校验错误必须立即 fail-fast 不可重试。"""
        retryable_cases = (
            "transport_error:SSLZeroReturnError:SSLZeroReturnError",
            "transport_error:SSLError:SSLError",
            "transport_error:IncompleteRead:IncompleteRead",
            "transport_error:RemoteDisconnected:RemoteDisconnected",
            "transport_error:ConnectionResetError:ConnectionResetError",
            "transport_error:BrokenPipeError:BrokenPipeError",
            "transport_error:OSError:unexpected eof while reading",
            "transport_error:SSLError:eof occurred in violation of protocol",
            "http_429",
            "http_502",
            "http_503:uncertain upstream state",
            "http_503:unknown cache state",
            "http_504",
            "truncated_sse_stream",
        )
        for reason in retryable_cases:
            with self.subTest(retryable=reason):
                self.assertTrue(_is_retryable_failover_error(reason))

        non_retryable_cases = (
            "transport_error:SSLCertVerificationError:certificate_verify_failed",
            "transport_error:SSLError:certificate_verify_failed",
            "transport_error:SSLError:hostname mismatch",
            "transport_error:SSLError:cert verify failed",
            "transport_error:SSLError:self_signed certificate",
            "transport_error:SSLError:unknown_ca",
            "transport_error:SSLError:unknown ca",
            "http_400:invalid_request",
            "http_401",
            "http_403",
            "http_413:payload_too_large",
            "content_filter_refusal",
        )
        for reason in non_retryable_cases:
            with self.subTest(non_retryable=reason):
                self.assertFalse(_is_retryable_failover_error(reason))

    def test_same_route_backoff_retries_and_deadline_does_not_overcount_unissued_retry(self) -> None:
        """默认同路由最多重试 2 次（含前序失败与退避总耗时），且截止超限时绝不虚计未发出的重试。"""
        # 模拟真实发网入口（patch HTTPSConnection）验证物理请求计数、503->200 失败分类与响应真实 model_used
        # 同时验证非 mock 路径下同路由 2 次退避重试并成功恢复
        sleeps_e2e: list[float] = []
        clock_e2e = [500.0]

        def _sleep_e2e(dt: float) -> None:
            sleeps_e2e.append(dt)
            clock_e2e[0] += dt

        resp_seq = [503, 503, 200]
        hit_idx = [0]

        class _RetryThenOkHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                code = resp_seq[min(hit_idx[0], len(resp_seq) - 1)]
                hit_idx[0] += 1
                if code != 200:
                    self.send_response(code)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "model": "served-actual-flash-v4.1",
                            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                        }
                    ).encode("utf-8")
                )

        srv_r = ThreadingHTTPServer(("127.0.0.1", 0), _RetryThenOkHandler)
        threading.Thread(target=srv_r.serve_forever, daemon=True).start()
        try:
            cli = OpenCodeToolChatClient(
                _make_cfg(
                    base_url=f"http://127.0.0.1:{srv_r.server_address[1]}/v1",
                    timeout_s=10.0,
                ),
                sleep_fn=_sleep_e2e,
                jitter_fn=lambda lo, hi: 1.0,
                clock_fn=lambda: clock_e2e[0],
            )
            res = cli.complete_turn([{"role": "user", "content": "hi"}], [])
        finally:
            srv_r.shutdown()
            srv_r.server_close()

        self.assertFalse(res.fallback)
        self.assertEqual(res.content, "ok")
        # 响应体实际返回的 model 必须透传为 model_used，不被请求配置覆盖
        self.assertEqual(res.model_used, "served-actual-flash-v4.1")
        self.assertEqual(hit_idx[0], 3)
        self.assertEqual(cli.physical_requests, 3)
        self.assertEqual(cli.same_route_retries, 2)
        self.assertEqual(sleeps_e2e, [0.5, 1.5])
        self.assertGreaterEqual(res.usage.latency_ms, 2000.0)
        self.assertAlmostEqual(cli.retry_backoff_ms_total, 2000.0, places=1)
        self.assertEqual(
            cli.attempt_failures_by_error,
            {"transport_error:RuntimeError:http_503": 2},
        )

        # 临界点验证：退避耗尽截止预算（clock 推进至 deadline 处）时，不得再发物理请求也不得虚计重试
        clock2 = [200.0]
        capped_sleeps: list[float] = []
        phys_calls = [0]

        def _sleep_over_deadline(dt: float) -> None:
            capped_sleeps.append(dt)
            clock2[0] += dt + 0.06

        def _fail_once(cfg, messages, tools, *, deadline=None, is_retry=False, lease=None):
            phys_calls[0] += 1
            cli_short.physical_requests += 1
            if is_retry:
                cli_short.same_route_retries += 1
            clock2[0] += 0.1
            return AssistantTurn(
                fallback=True,
                error_reason="transport_error:SSLZeroReturnError:SSLZeroReturnError",
                usage=TurnUsage(latency_ms=100.0),
            )

        cli_short = OpenCodeToolChatClient(
            _make_cfg(timeout_s=0.3),
            max_same_route_retries=2,
            same_route_backoff_schedule_s=(0.5, 1.5),
            sleep_fn=_sleep_over_deadline,
            jitter_fn=lambda lo, hi: 1.0,
            clock_fn=lambda: clock2[0],
        )
        with mock.patch.object(cli_short, "_complete_on_config", side_effect=_fail_once):
            res_short = cli_short.complete_turn([{"role": "user", "content": "hi"}], [])
        self.assertTrue(res_short.fallback)
        self.assertEqual(phys_calls[0], 1)
        self.assertEqual(cli_short.physical_requests, 1)
        self.assertEqual(cli_short.same_route_retries, 0)
        self.assertEqual(len(capped_sleeps), 1)
        self.assertLessEqual(capped_sleeps[0], 0.2)

    def test_certificate_verify_failed_fails_fast_end_to_end_through_runtime(self) -> None:
        """经 EmbodiedAgentRuntime.run_task 注入证书错误：必须物理请求 1 次、重试 0、有效轮 0。"""
        sleeps: list[float] = []
        calls = [0]

        class _CertFailHTTPSConnection:
            def __init__(self, host, port=None, timeout=None) -> None:
                self.timeout = timeout
                self.sock = None

            def request(self, method, path, body=None, headers=None) -> None:
                calls[0] += 1
                raise ssl.SSLCertVerificationError(1, "CERTIFICATE_VERIFY_FAILED")

            def close(self) -> None:
                return

        primary = _make_cfg(provider="opencode", model="deepseek-v4.1-flash")
        fallback = _make_cfg(provider="deepseek_official", model="deepseek-flash")
        cli = OpenCodeToolChatClient(
            primary,
            fallback_configs=[fallback],
            sleep_fn=sleeps.append,
            jitter_fn=lambda lo, hi: 1.0,
        )
        ctx = PrefixStableContextManager(system_prompt="sys", initial_task_prompt="find chair")
        rt = EmbodiedAgentRuntime(chat_client=cli, context=ctx, sleep_fn=sleeps.append)
        with mock.patch("http.client.HTTPSConnection", _CertFailHTTPSConnection):
            res = rt.run_task(task_label="chair", initial_observation_text="obs", max_turns=5)

        self.assertFalse(res.completed)
        self.assertIn("certificate_verify_failed", res.termination_reason)
        self.assertEqual(calls[0], 1)
        self.assertEqual(cli.physical_requests, 1)
        self.assertEqual(cli.same_route_retries, 0)
        self.assertEqual(cli.fallback_switches, 0)
        self.assertEqual(res.turns_used, 0)
        self.assertEqual(res.runtime_metrics["transport_retry_count"], 0)
        self.assertEqual(res.runtime_metrics["client_physical_requests"], 1)
        self.assertEqual(sleeps, [])
        self.assertEqual(cli._circuit.state, "closed")

    def test_shared_circuit_requires_three_consecutive_failures_and_protects_single_route(self) -> None:
        """默认共享熔断器需连续 3 次失败才拉闸、成功清零，且无 fallback 单路由同样受熔断保护。"""
        primary_should_fail = [True]
        primary_calls = [0]
        fallback_calls = [0]

        class _PrimaryH(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                primary_calls[0] += 1
                if primary_should_fail[0]:
                    self.send_response(503)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {"choices": [{"finish_reason": "stop", "message": {"content": "primary"}}]}
                    ).encode("utf-8")
                )

        class _FallbackH(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                fallback_calls[0] += 1
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {"choices": [{"finish_reason": "stop", "message": {"content": "fallback"}}]}
                    ).encode("utf-8")
                )

        s1 = ThreadingHTTPServer(("127.0.0.1", 0), _PrimaryH)
        s2 = ThreadingHTTPServer(("127.0.0.1", 0), _FallbackH)
        threading.Thread(target=s1.serve_forever, daemon=True).start()
        threading.Thread(target=s2.serve_forever, daemon=True).start()
        try:
            p_cfg = _make_cfg(
                provider="opencode",
                model="deepseek-v4.1-flash",
                base_url=f"http://127.0.0.1:{s1.server_address[1]}/v1",
                timeout_s=5.0,
            )
            fb_cfg = _make_cfg(
                provider="deepseek_official",
                model="deepseek-flash",
                base_url=f"http://127.0.0.1:{s2.server_address[1]}/v1",
                timeout_s=5.0,
            )
            sleeps: list[float] = []
            cli = OpenCodeToolChatClient(
                p_cfg,
                fallback_configs=[fb_cfg],
                circuit_open_s=60.0,
                sleep_fn=sleeps.append,
                jitter_fn=lambda lo, hi: 1.0,
            )
            clone = cli.clone_for_session()

            # 第 1 次主路由失败：同路由重试 2 次后立刻 failover，但熔断器保持 closed
            r1 = cli.complete_turn([{"role": "user", "content": "1"}], [])
            self.assertFalse(r1.fallback)
            self.assertEqual(r1.provider_used, "deepseek_official")
            self.assertEqual(primary_calls[0], 3)
            self.assertEqual(cli._circuit.state, "closed")
            self.assertEqual(cli._circuit.consecutive_failures, 1)

            # 第 2 次失败：clone 仍尝试主路由，累计 2 次仍不拉闸
            r2 = clone.complete_turn([{"role": "user", "content": "2"}], [])
            self.assertEqual(r2.provider_used, "deepseek_official")
            self.assertEqual(primary_calls[0], 6)
            self.assertEqual(cli._circuit.state, "closed")

            # 主路由成功 1 次：清零连续失败计数
            primary_should_fail[0] = False
            r_ok = clone.complete_turn([{"role": "user", "content": "ok"}], [])
            self.assertEqual(r_ok.provider_used, "opencode")
            self.assertEqual(cli._circuit.consecutive_failures, 0)

            # 连续失败 3 次后拉闸 open
            primary_should_fail[0] = True
            for i in range(3):
                r_fail = cli.complete_turn([{"role": "user", "content": f"f{i}"}], [])
                self.assertEqual(r_fail.provider_used, "deepseek_official")
            self.assertEqual(cli._circuit.state, "open")

            # 拉闸后 clone 直接走备用路由，不再打主路由
            hits_before_open = primary_calls[0]
            r_open = clone.complete_turn([{"role": "user", "content": "after_open"}], [])
            self.assertEqual(r_open.provider_used, "deepseek_official")
            self.assertIn("circuit_open", r_open.fallback_switched_from)
            self.assertEqual(primary_calls[0], hits_before_open)

            # 无 fallback 单路由同样受共享熔断器保护
            clock_single = [10.0]
            cli_single = OpenCodeToolChatClient(
                p_cfg,
                fallback_configs=(),
                circuit_open_s=30.0,
                circuit_failure_threshold=2,
                max_same_route_retries=0,
                clock_fn=lambda: clock_single[0],
            )
            hits_single_start = primary_calls[0]
            self.assertTrue(cli_single.complete_turn([{"role": "user", "content": "s1"}], []).fallback)
            self.assertTrue(cli_single.complete_turn([{"role": "user", "content": "s2"}], []).fallback)
            self.assertEqual(cli_single._circuit.state, "open")
            self.assertEqual(primary_calls[0] - hits_single_start, 2)
            # 熔断期间直接返回 circuit_open，零物理请求
            r_fast = cli_single.complete_turn([{"role": "user", "content": "s3"}], [])
            self.assertTrue(r_fast.fallback)
            self.assertEqual(r_fast.error_reason, "transport_error:circuit_open")
            self.assertEqual(primary_calls[0] - hits_single_start, 2)
        finally:
            s1.shutdown()
            s2.shutdown()
            s1.server_close()
            s2.server_close()

    def test_circuit_generation_and_probe_ownership_under_concurrent_stale_results(self) -> None:
        """多线程屏障验证：挂起旧请求迟到成功/失败绝不破坏已开熔断或半开真探测，且半开仅 1 次物理尝试。"""
        clock = [100.0]
        stale_entered = threading.Event()
        release_stale = threading.Event()
        probe_entered = threading.Event()
        release_probe = threading.Event()
        stale_result_mode = ["fail"]
        probe_result_mode = ["ok"]
        probe_phys_calls = [0]

        p_cfg = _make_cfg(provider="opencode", model="deepseek-v4.1-flash", timeout_s=5.0)
        fb_cfg = _make_cfg(provider="deepseek_official", model="deepseek-flash", timeout_s=5.0)
        cli = OpenCodeToolChatClient(
            p_cfg,
            fallback_configs=[fb_cfg],
            circuit_open_s=10.0,
            circuit_failure_threshold=2,
            max_same_route_retries=2,
            sleep_fn=lambda _d: None,
            jitter_fn=lambda lo, hi: 1.0,
            clock_fn=lambda: clock[0],
        )

        def _scripted_complete(cfg, messages, tools, *, deadline=None, is_retry=False, lease=None):
            tag = str(messages[0]["content"])
            if cfg.provider == "deepseek_official":
                return AssistantTurn(content=f"fb:{tag}", provider_used=cfg.provider, model_used=cfg.model or "")
            if tag == "stale_req":
                stale_entered.set()
                release_stale.wait(timeout=3.0)
                if stale_result_mode[0] == "ok":
                    return AssistantTurn(content="stale_ok", provider_used=cfg.provider, model_used=cfg.model or "")
                return AssistantTurn(
                    fallback=True,
                    error_reason="transport_error:SSLZeroReturnError:SSLZeroReturnError",
                    provider_used=cfg.provider,
                    model_used=cfg.model or "",
                )
            if tag == "real_probe":
                probe_phys_calls[0] += 1
                probe_entered.set()
                release_probe.wait(timeout=3.0)
                if probe_result_mode[0] == "ok":
                    return AssistantTurn(content="probe_ok", provider_used=cfg.provider, model_used=cfg.model or "")
                return AssistantTurn(
                    fallback=True,
                    error_reason="transport_error:SSLZeroReturnError:SSLZeroReturnError",
                    provider_used=cfg.provider,
                    model_used=cfg.model or "",
                )
            return AssistantTurn(
                fallback=True,
                error_reason="transport_error:SSLZeroReturnError:SSLZeroReturnError",
                provider_used=cfg.provider,
                model_used=cfg.model or "",
            )

        with mock.patch.object(OpenCodeToolChatClient, "_complete_on_config", side_effect=_scripted_complete):
            c_stale = cli.clone_for_session()
            c_trip = cli.clone_for_session()
            c_probe = cli.clone_for_session()
            c_bystander = cli.clone_for_session()

            # 1) 旧请求在 closed(gen=0) 态发出并挂起
            stale_out: list[AssistantTurn] = []
            t_stale = threading.Thread(
                target=lambda: stale_out.append(c_stale.complete_turn([{"role": "user", "content": "stale_req"}], []))
            )
            t_stale.start()
            self.assertTrue(stale_entered.wait(timeout=2.0))

            # 2) 其他线程连续 2 次失败将熔断器拉至 open(gen=1)
            c_trip.complete_turn([{"role": "user", "content": "trip1"}], [])
            c_trip.complete_turn([{"role": "user", "content": "trip2"}], [])
            self.assertEqual(cli._circuit.state, "open")

            # 3) 推进时钟过冷却期，启动真正的半开探测 half_open(gen=2) 并挂起
            clock[0] += 12.0
            probe_out: list[AssistantTurn] = []
            t_probe = threading.Thread(
                target=lambda: probe_out.append(c_probe.complete_turn([{"role": "user", "content": "real_probe"}], []))
            )
            t_probe.start()
            self.assertTrue(probe_entered.wait(timeout=2.0))
            self.assertEqual(cli._circuit.state, "half_open")
            self.assertTrue(cli._circuit.probe_in_flight)
            active_token = cli._circuit.active_probe_token

            # 4) 释放挂起的旧请求（失败）：绝不能把 half_open 当作探测失败，更不能清掉 probe_in_flight！
            stale_result_mode[0] = "fail"
            release_stale.set()
            t_stale.join(timeout=2.0)
            self.assertEqual(cli._circuit.state, "half_open")
            self.assertTrue(cli._circuit.probe_in_flight)
            self.assertEqual(cli._circuit.active_probe_token, active_token)

            # 5) 此时并发旁观线程仍被挡在半开外走备用路由，证明探测锁未被旧失败误清
            r_byst = c_bystander.complete_turn([{"role": "user", "content": "bystander"}], [])
            self.assertEqual(r_byst.provider_used, "deepseek_official")

            # 6) 真探测失败：验证半开探测仅发了 1 次物理尝试（绝不做 2 次同路由重试），并立即重新开路
            probe_result_mode[0] = "fail"
            release_probe.set()
            t_probe.join(timeout=2.0)
            self.assertEqual(probe_phys_calls[0], 1)
            self.assertEqual(cli._circuit.state, "open")

            # 7) 额外验证迟到旧成功绝不关闭已打开的熔断器
            stale_entered.clear()
            release_stale.clear()
            clock[0] += 15.0
            # 先通过一次真探测恢复 closed
            probe_entered.clear()
            probe_result_mode[0] = "ok"
            release_probe.set()
            r_rec = c_probe.complete_turn([{"role": "user", "content": "real_probe"}], [])
            self.assertEqual(r_rec.provider_used, "opencode")
            self.assertEqual(cli._circuit.state, "closed")

            stale_result_mode[0] = "ok"
            t_stale_ok = threading.Thread(
                target=lambda: c_stale.complete_turn([{"role": "user", "content": "stale_req"}], [])
            )
            t_stale_ok.start()
            self.assertTrue(stale_entered.wait(timeout=2.0))
            c_trip.complete_turn([{"role": "user", "content": "trip3"}], [])
            c_trip.complete_turn([{"role": "user", "content": "trip4"}], [])
            self.assertEqual(cli._circuit.state, "open")
            release_stale.set()
            t_stale_ok.join(timeout=2.0)
            # 迟到的旧成功必须被代次校验忽略，熔断器仍保持 open
            self.assertEqual(cli._circuit.state, "open")

    def test_backoff_wakeup_rechecks_circuit_lease_and_aborts_before_crossing_open_circuit(self) -> None:
        """未超截止期但旧请求退避期间另一线程已开路：睡醒复核凭据失效，绝不再次打主路由。"""
        clock = [100.0]
        backoff_entered = threading.Event()
        release_backoff = threading.Event()
        old_primary_attempts = [0]

        p_cfg = _make_cfg(provider="opencode", model="deepseek-v4.1-flash", timeout_s=30.0)
        fb_cfg = _make_cfg(provider="deepseek_official", model="deepseek-flash", timeout_s=30.0)

        def _sleep_hook(dt: float) -> None:
            clock[0] += dt
            if threading.current_thread().name == "old_worker":
                backoff_entered.set()
                release_backoff.wait(timeout=3.0)

        cli = OpenCodeToolChatClient(
            p_cfg,
            fallback_configs=[fb_cfg],
            circuit_open_s=60.0,
            circuit_failure_threshold=2,
            max_same_route_retries=2,
            sleep_fn=_sleep_hook,
            jitter_fn=lambda lo, hi: 1.0,
            clock_fn=lambda: clock[0],
        )

        def _fake_complete(cfg, messages, tools, *, deadline=None, is_retry=False, lease=None):
            tag = str(messages[0]["content"])
            if cfg.provider == "deepseek_official":
                return AssistantTurn(
                    content=f"fb:{tag}",
                    provider_used=cfg.provider,
                    model_used="actual-fb-model",
                )
            if tag == "old_req":
                old_primary_attempts[0] += 1
            return AssistantTurn(
                fallback=True,
                error_reason="transport_error:SSLZeroReturnError:SSLZeroReturnError",
                provider_used=cfg.provider,
                model_used=cfg.model or "",
            )

        with mock.patch.object(OpenCodeToolChatClient, "_complete_on_config", side_effect=_fake_complete):
            c_old = cli.clone_for_session()
            c_trip = cli.clone_for_session()
            out_old: list[AssistantTurn] = []
            t_old = threading.Thread(
                name="old_worker",
                target=lambda: out_old.append(c_old.complete_turn([{"role": "user", "content": "old_req"}], [])),
            )
            t_old.start()
            # 旧请求首试失败并进入退避睡眠（此时仍在 30s 截止期内！）
            self.assertTrue(backoff_entered.wait(timeout=2.0))
            self.assertEqual(old_primary_attempts[0], 1)

            # 另一线程连续 2 次失败将共享熔断器拉闸进入 open
            c_trip.complete_turn([{"role": "user", "content": "t1"}], [])
            c_trip.complete_turn([{"role": "user", "content": "t2"}], [])
            self.assertEqual(cli._circuit.state, "open")

            # 唤醒旧请求：剩余截止时间仍充裕（~27s），但因复核 lease 失效，绝不可再发第 2 次主路由请求！
            release_backoff.set()
            t_old.join(timeout=2.0)

        self.assertEqual(old_primary_attempts[0], 1)
        self.assertEqual(len(out_old), 1)
        self.assertFalse(out_old[0].fallback)
        self.assertEqual(out_old[0].provider_used, "deepseek_official")
        self.assertEqual(out_old[0].model_used, "actual-fb-model")

    def test_final_send_admission_gate_blocks_primary_opened_during_request_prep(self) -> None:
        """请求体准备完毕后、物理 conn.request 前另一线程开路：最终准入锁必须拦截，零物理发送。"""
        prep_done = threading.Event()
        release_prep = threading.Event()
        primary_conn_requests = [0]
        fallback_conn_requests = [0]

        class _GateHTTPConnection:
            def __init__(self, host, port=None, timeout=None) -> None:
                self.host = host
                self.port = port
                self.timeout = timeout
                self.sock = None
                if host == "primary.local" and threading.current_thread().name == "prep_worker":
                    prep_done.set()
                    release_prep.wait(timeout=3.0)

            def request(self, method, path, body=None, headers=None) -> None:
                if self.host == "primary.local":
                    primary_conn_requests[0] += 1
                    raise ssl.SSLZeroReturnError("eof")
                fallback_conn_requests[0] += 1

            def getresponse(self):
                payload = json.dumps(
                    {
                        "model": "deepseek-flash",
                        "choices": [{"finish_reason": "stop", "message": {"content": "fb_ok"}}],
                    }
                ).encode("utf-8")

                class _Resp:
                    status = 200

                    def __init__(self) -> None:
                        self._sent = False

                    def getheader(self, name: str) -> str:
                        return "application/json" if name.lower() == "content-type" else ""

                    def read1(self, n: int) -> bytes:
                        if self._sent:
                            return b""
                        self._sent = True
                        return payload

                return _Resp()

            def close(self) -> None:
                return

        p_cfg = _make_cfg(
            provider="opencode",
            model="deepseek-v4.1-flash",
            base_url="https://primary.local/v1",
            timeout_s=30.0,
        )
        fb_cfg = _make_cfg(
            provider="deepseek_official",
            model="deepseek-flash",
            base_url="https://fallback.local/v1",
            timeout_s=30.0,
        )
        cli = OpenCodeToolChatClient(
            p_cfg,
            fallback_configs=[fb_cfg],
            circuit_open_s=60.0,
            circuit_failure_threshold=2,
            max_same_route_retries=0,
            sleep_fn=lambda _d: None,
        )
        c_prep = cli.clone_for_session()
        c_trip = cli.clone_for_session()
        out_prep: list[AssistantTurn] = []

        with mock.patch("http.client.HTTPSConnection", _GateHTTPConnection):
            t_prep = threading.Thread(
                name="prep_worker",
                target=lambda: out_prep.append(c_prep.complete_turn([{"role": "user", "content": "hi"}], [])),
            )
            t_prep.start()
            self.assertTrue(prep_done.wait(timeout=2.0))

            # 并发线程连续 2 次失败将熔断器拉闸进入 open
            c_trip.complete_turn([{"role": "user", "content": "trip1"}], [])
            c_trip.complete_turn([{"role": "user", "content": "trip2"}], [])
            self.assertEqual(cli._circuit.state, "open")
            hits_at_open = primary_conn_requests[0]
            self.assertEqual(hits_at_open, 2)

            # 放行已在连接准备阶段停住的旧请求：必须在 conn.request 前被最终准入锁拦下！
            release_prep.set()
            t_prep.join(timeout=2.0)

        self.assertEqual(primary_conn_requests[0], hits_at_open)
        self.assertEqual(c_prep.physical_requests, 1)  # 仅发往 fallback 的 1 次请求
        self.assertEqual(len(out_prep), 1)
        self.assertFalse(out_prep[0].fallback)
        self.assertEqual(out_prep[0].provider_used, "deepseek_official")
        self.assertEqual(out_prep[0].model_used, "deepseek-flash")

    def test_strict_mode_rejects_mismatched_served_model_and_never_fakes_missing_model(self) -> None:
        """严格模式下配置同模型但响应报告异模型必拒收且零工具执行；响应缺 model 不伪填配置名。"""
        mode = ["mismatch"]

        class _ModelReportHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                if mode[0] == "mismatch":
                    body = {
                        "model": "qwen3.8-flash",
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "tc1",
                                            "type": "function",
                                            "function": {"name": "danger_tool", "arguments": "{}"},
                                        }
                                    ],
                                },
                            }
                        ],
                    }
                else:
                    # 故意不返回 model 字段
                    body = {
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "tc2",
                                            "type": "function",
                                            "function": {"name": "finish_task", "arguments": "{}"},
                                        }
                                    ],
                                },
                            }
                        ],
                    }
                self.wfile.write(json.dumps(body).encode("utf-8"))

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _ModelReportHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            cfg = _make_cfg(
                provider="opencode",
                model="deepseek-v4.1-flash",
                base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
                timeout_s=5.0,
            )
            cli = OpenCodeToolChatClient(cfg, disallow_cross_model_fallback=True, max_same_route_retries=0)
            executed = [0]
            rt = EmbodiedAgentRuntime(
                chat_client=cli,
                context=PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task"),
            )
            rt.register_tool(
                ToolSpec("danger_tool", "d", {"type": "object", "properties": {}}),
                lambda c: (executed.__setitem__(0, executed[0] + 1) or ToolResult(c.call_id, c.name, {"ok": True})),
            )
            res_bad = rt.run_task(task_label="chair", initial_observation_text="obs", max_turns=3)
            self.assertFalse(res_bad.completed)
            self.assertEqual(executed[0], 0)
            self.assertIn("cross_model_response_mismatch", res_bad.termination_reason)

            # 响应缺 model 字段时绝不拿 cfg.model 伪填，必须显式记入 served_model_missing_turns
            mode[0] = "missing"
            rt2 = EmbodiedAgentRuntime(
                chat_client=cli,
                context=PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task"),
                before_finish_hook=lambda _c: FinishCheckResult(allowed=True, reason="ok"),
            )
            rt2.register_tool(
                ToolSpec("finish_task", "f", {"type": "object", "properties": {}}),
                lambda c: ToolResult(c.call_id, c.name, {"allowed": True}),
            )
            res_miss = rt2.run_task(task_label="chair", initial_observation_text="obs", max_turns=2)
            self.assertTrue(res_miss.completed)
            self.assertEqual(res_miss.runtime_metrics["model_counts"], {})
            self.assertEqual(res_miss.runtime_metrics["served_model_missing_turns"], 1)
            self.assertTrue(res_miss.traces[0]["served_model_missing"])
            self.assertEqual(cli.served_model_missing_turns, 1)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_disallow_cross_model_fallback_uses_strict_verified_aliases_only(self) -> None:
        """严格同模型校验仅放行核验等价别名，严禁将不同版本或不同参数规模模型折叠为同一身份。"""
        primary = _make_cfg(provider="opencode", model="deepseek-v4.1-flash")
        verified_alias = _make_cfg(provider="deepseek_official", model="deepseek-flash")
        other_version_flash = _make_cfg(provider="deepseek_official", model="deepseek-v3-flash")
        other_tier = _make_cfg(provider="deepseek_official", model="deepseek-v4-pro")
        other_family = _make_cfg(provider="opencode", model="qwen3.8-flash")

        cli_strict = OpenCodeToolChatClient(
            primary,
            fallback_configs=[verified_alias, other_version_flash, other_tier, other_family],
            disallow_cross_model_fallback=True,
        )
        self.assertEqual([c.model for c in cli_strict.fallback_configs], ["deepseek-flash"])
        self.assertEqual(
            cli_strict.blocked_cross_model_fallbacks,
            (
                "deepseek_official:deepseek-v3-flash",
                "deepseek_official:deepseek-v4-pro",
                "opencode:qwen3.8-flash",
            ),
        )
        cloned = cli_strict.clone_for_session()
        self.assertEqual([c.model for c in cloned.fallback_configs], ["deepseek-flash"])

        # 不同规模的 Qwen VL 与不同命名空间的未知模型严禁折叠
        qwen_7b = _make_cfg(provider="opencode", model="qwen2.5-vl-7b")
        qwen_72b = _make_cfg(provider="opencode", model="qwen3-vl-72b")
        cli_qwen = OpenCodeToolChatClient(
            qwen_7b, fallback_configs=[qwen_72b], disallow_cross_model_fallback=True
        )
        self.assertEqual(cli_qwen.fallback_configs, ())
        self.assertEqual(cli_qwen.blocked_cross_model_fallbacks, ("opencode:qwen3-vl-72b",))

        org_a = _make_cfg(provider="openai_compatible", model="org-a/model-x")
        org_b = _make_cfg(provider="openai_compatible", model="org-b/model-x")
        cli_ns = OpenCodeToolChatClient(
            org_a, fallback_configs=[org_b], disallow_cross_model_fallback=True
        )
        self.assertEqual(cli_ns.fallback_configs, ())
        self.assertEqual(cli_ns.blocked_cross_model_fallbacks, ("openai_compatible:org-b/model-x",))

        # 官方评测入口严格模式下，携带不可约束备用路由的自定义客户端必须在启动前显式抛 ValueError
        from embodied_navigation.agent.adapters.habitat_official_episodes import run_official_benchmark

        class _CustomClientWithForeignFallback:
            config = _make_cfg(provider="opencode", model="deepseek-v4.1-flash")
            fallback_configs = (_make_cfg(provider="opencode", model="qwen3.8-flash"),)

            def clone_for_session(self):
                return self

        goal = OfficialGoalObject("o1", "chair", (1.0, 0.0, 0.0), ((0.9, 0.0, 0.0),))
        ep = OfficialEpisodeSpec(
            benchmark="objectnav_v2",
            episode_id="ep1",
            scene_id="00800-a",
            scene_code="00800",
            scene_dataset_config="",
            start_position_hab=(0.0, 0.0, 0.0),
            start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
            subtasks=(
                OfficialSubtaskGoal(
                    subtask_index=1,
                    subtask_id="g1",
                    target_category="chair",
                    goal_type="object",
                    instruction="find chair",
                    goals=(goal,),
                    stop_radius_m=0.25,
                ),
            ),
        )
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                run_official_benchmark(
                    [ep],
                    scene_dataset_config="dummy.json",
                    output_dir=Path(td) / "out",
                    chat_client=_CustomClientWithForeignFallback(),
                    benchmark="objectnav_v2",
                    disallow_cross_model_fallback=True,
                )

            # 父客户端表面无 fallback，但 clone_for_session() 实际产出带异模型 fallback 的会话客户端时亦须拦截
            class _SneakyCloneParent:
                config = _make_cfg(provider="opencode", model="deepseek-v4.1-flash")
                fallback_configs = ()

                def clone_for_session(self):
                    return _CustomClientWithForeignFallback()

            fake_scene = Path(td) / "scene.glb"
            fake_scene.write_bytes(b"glb")
            ep_real = OfficialEpisodeSpec(
                benchmark="objectnav_v2",
                episode_id="ep2",
                scene_id=str(fake_scene),
                scene_code="00800",
                scene_dataset_config="",
                start_position_hab=(0.0, 0.0, 0.0),
                start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                subtasks=ep.subtasks,
            )
            class _FakeSim:
                def __init__(self) -> None:
                    self.agents = [mock.Mock()]

                def close(self) -> None:
                    return

            sm_sneaky = run_official_benchmark(
                [ep_real],
                scene_dataset_config="dummy.json",
                output_dir=Path(td) / "out_sneaky",
                chat_client=_SneakyCloneParent(),
                benchmark="objectnav_v2",
                max_workers=1,
                disallow_cross_model_fallback=True,
                sim_factory_override=lambda _s: _FakeSim,
                runner_factory_override=lambda **kw: mock.Mock(),
            )
            self.assertEqual(sm_sneaky["episodes_crashed"], 1)
            ep_doc = json.loads((Path(td) / "out_sneaky" / "episodes" / "00800" / "ep2.json").read_text(encoding="utf-8"))
            self.assertIn("cannot enforce same-model-only routing", ep_doc["error"])

class TestRuntimeEmptyFallbackAndMetrics(unittest.TestCase):
    """验证 runtime.py 对纯传输空回执的退避、预算分离、不可重试 fail-fast 与耗时统计。"""

    def test_empty_fallback_turns_do_not_consume_effective_turns_and_record_metrics(self) -> None:
        """在 max_turns=1 限制下，2 次纯 SSL 空回执不扣减决策轮次，第 3 次仍可正常完成任务。"""

        class _FlakyClient:
            def __init__(self) -> None:
                self.config = _make_cfg(provider="opencode", model="deepseek-v4.1-flash")
                self.calls = 0
                self.same_route_retries = 0
                self.fallback_switches = 0
                self.fallback_served_turns = 0
                self.physical_requests = 0
                self.retry_backoff_ms_total = 0.0

            def complete_turn(self, messages, tools) -> AssistantTurn:
                self.calls += 1
                self.physical_requests += 1
                if self.calls <= 2:
                    self.same_route_retries += 2
                    self.physical_requests += 2
                    self.retry_backoff_ms_total += 2000.0
                    return AssistantTurn(
                        content="",
                        reasoning_content="",
                        tool_calls=(),
                        usage=TurnUsage(latency_ms=40.0),
                        fallback=True,
                        error_reason="transport_error:SSLZeroReturnError:SSLZeroReturnError",
                        provider_used="opencode",
                        model_used="deepseek-v4.1-flash",
                    )
                self.fallback_switches += 1
                self.fallback_served_turns += 1
                return AssistantTurn(
                    content="arrived",
                    reasoning_content="confirmed target",
                    tool_calls=(ToolCall("c1", "finish_task", {"target_label": "chair"}),),
                    usage=TurnUsage(
                        prompt_tokens=200,
                        cached_tokens=150,
                        completion_tokens=20,
                        reasoning_tokens=10,
                        latency_ms=120.0,
                    ),
                    fallback=False,
                    provider_used="deepseek_official",
                    model_used="deepseek-flash",
                    fallback_switched_from="opencode:deepseek-v4.1-flash (SSLZeroReturnError)",
                )

        sleeps: list[float] = []
        ctx = PrefixStableContextManager(system_prompt="sys", initial_task_prompt="find chair")
        rt = EmbodiedAgentRuntime(
            chat_client=_FlakyClient(),
            context=ctx,
            before_finish_hook=lambda _c: FinishCheckResult(allowed=True, reason="arrived"),
            sleep_fn=sleeps.append,
        )
        rt.register_tool(
            ToolSpec("finish_task", "finish", {"type": "object", "properties": {}}),
            lambda c: ToolResult(c.call_id, c.name, {"allowed": True}),
        )

        res = rt.run_task(task_label="chair", initial_observation_text="obs", max_turns=1)

        self.assertTrue(res.completed)
        self.assertEqual(res.turns_used, 1)
        self.assertEqual(len(res.traces), 3)
        self.assertTrue(res.traces[0]["is_empty_fallback"])
        self.assertTrue(res.traces[1]["is_empty_fallback"])
        self.assertEqual(sleeps, [0.5, 1.0])
        rm = res.runtime_metrics
        self.assertEqual(rm["requested_model"], "deepseek-v4.1-flash")
        self.assertEqual(rm["provider_counts"], {"deepseek_official": 1})
        self.assertEqual(rm["model_counts"], {"deepseek-flash": 1})
        self.assertEqual(rm["fallback_empty_turns"], 2)
        self.assertEqual(rm["transport_retry_count"], 6)
        self.assertEqual(rm["client_physical_requests"], 7)
        self.assertAlmostEqual(rm["retry_backoff_ms_total"], 5500.0, places=1)
        self.assertAlmostEqual(rm["llm_latency_ms_total"], 200.0, places=1)
        self.assertGreaterEqual(rm["tool_latency_ms_total"], 0.0)
        self.assertEqual(
            rm["failed_attempt_counts"],
            {"transport_error:SSLZeroReturnError:SSLZeroReturnError": 2},
        )
        self.assertEqual(res.context_metrics["fallback_empty_turns"], 2)

    def test_consecutive_vs_total_transport_budget_and_non_retryable_401_fail_fast(self) -> None:
        """验证连续上限、总空轮上限分离，以及 401 不可重试错误立即终止零重试。"""

        class _Auth401Client:
            def __init__(self) -> None:
                self.calls = 0

            def complete_turn(self, messages, tools) -> AssistantTurn:
                self.calls += 1
                return AssistantTurn(fallback=True, error_reason="http_401", usage=TurnUsage(latency_ms=5.0))

        sleeps_401: list[float] = []
        cli_401 = _Auth401Client()
        rt_401 = EmbodiedAgentRuntime(
            chat_client=cli_401,
            context=PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task"),
            sleep_fn=sleeps_401.append,
        )
        res_401 = rt_401.run_task(task_label="chair", initial_observation_text="obs", max_turns=5)
        self.assertFalse(res_401.completed)
        self.assertEqual(res_401.termination_reason, "http_401")
        self.assertEqual(cli_401.calls, 1)
        self.assertEqual(res_401.turns_used, 0)
        self.assertEqual(res_401.runtime_metrics["transport_retry_count"], 0)
        self.assertEqual(sleeps_401, [])

        # 间歇偶发传输错误：每次失败 1 次后成功 1 次，达到总预算 4 次时返回独立终止原因
        class _AlternatingClient:
            def __init__(self) -> None:
                self.calls = 0

            def complete_turn(self, messages, tools) -> AssistantTurn:
                self.calls += 1
                if self.calls % 2 == 1:
                    return AssistantTurn(
                        fallback=True,
                        error_reason="transport_error:SSLZeroReturnError:SSLZeroReturnError",
                        usage=TurnUsage(latency_ms=10.0),
                    )
                return AssistantTurn(
                    content="step",
                    tool_calls=(ToolCall(f"c{self.calls}", "step_tool", {}),),
                    usage=TurnUsage(latency_ms=15.0),
                    provider_used="opencode",
                    model_used="deepseek-v4.1-flash",
                )

        rt_tot = EmbodiedAgentRuntime(
            chat_client=_AlternatingClient(),
            context=PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task"),
            max_consecutive_transport_errors=3,
            max_total_empty_fallbacks=4,
            sleep_fn=lambda _d: None,
        )
        rt_tot.register_tool(
            ToolSpec("step_tool", "step", {"type": "object", "properties": {}}),
            lambda c: ToolResult(c.call_id, c.name, {"ok": True}),
        )
        res_tot = rt_tot.run_task(task_label="chair", initial_observation_text="obs", max_turns=10)
        self.assertFalse(res_tot.completed)
        self.assertEqual(res_tot.termination_reason, "total_transport_error_budget_exhausted")
        self.assertEqual(res_tot.turns_used, 3)
        self.assertEqual(res_tot.runtime_metrics["fallback_empty_turns"], 4)

        # 未能缩减上下文的 http_413 必须立刻 fail-fast（不重试），且耗尽 max_turns 的非空失败不虚计运行时重试
        class _NoShrink413Client:
            def __init__(self) -> None:
                self.calls = 0

            def complete_turn(self, messages, tools) -> AssistantTurn:
                self.calls += 1
                return AssistantTurn(
                    fallback=True,
                    error_reason="http_413:payload_too_large",
                    usage=TurnUsage(latency_ms=5.0),
                )

        c413 = _NoShrink413Client()
        ctx_413 = PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task")
        rt_413 = EmbodiedAgentRuntime(chat_client=c413, context=ctx_413, sleep_fn=lambda _d: None)
        res_413 = rt_413.run_task(task_label="chair", initial_observation_text="tiny", max_turns=5)
        self.assertFalse(res_413.completed)
        self.assertEqual(c413.calls, 1)
        self.assertEqual(res_413.runtime_metrics["runtime_transport_retries"], 0)

        # 显式 max_total_empty_fallbacks < max_consecutive_transport_errors 必须独立生效不被抬高
        class _AlwaysErrClient:
            def __init__(self) -> None:
                self.calls = 0

            def complete_turn(self, messages, tools) -> AssistantTurn:
                self.calls += 1
                return AssistantTurn(
                    fallback=True,
                    error_reason="transport_error:SSLZeroReturnError:SSLZeroReturnError",
                    usage=TurnUsage(latency_ms=5.0),
                )

        c_cap = _AlwaysErrClient()
        rt_cap = EmbodiedAgentRuntime(
            chat_client=c_cap,
            context=PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task"),
            max_consecutive_transport_errors=3,
            max_total_empty_fallbacks=1,
            sleep_fn=lambda _d: None,
        )
        res_cap = rt_cap.run_task(task_label="chair", initial_observation_text="obs", max_turns=5)
        self.assertFalse(res_cap.completed)
        self.assertEqual(res_cap.termination_reason, "total_transport_error_budget_exhausted")
        self.assertEqual(c_cap.calls, 1)
        self.assertEqual(res_cap.runtime_metrics["runtime_transport_retries"], 0)

        # compact 收据缺失 after_* 时不得把缺失值当 0 误判为已缩减
        c413_missing = _NoShrink413Client()
        ctx_missing = PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task")
        ctx_missing.append_observation_turn("t1")
        ctx_missing.append_observation_turn("t2")
        rt_missing = EmbodiedAgentRuntime(
            chat_client=c413_missing, context=ctx_missing, sleep_fn=lambda _d: None
        )
        with mock.patch.object(
            ctx_missing,
            "compact",
            return_value={"before_tokens": 500, "before_payload_bytes": 1000},
        ):
            res_missing = rt_missing.run_task(task_label="chair", initial_observation_text="t3", max_turns=5)
        self.assertFalse(res_missing.completed)
        self.assertEqual(c413_missing.calls, 1)
        self.assertEqual(res_missing.runtime_metrics["runtime_transport_retries"], 0)

        # 批级展示槽快照钩子：验证在写入模型上下文后传递最终裁剪回执 delivered_results 给 commit
        events: list[str] = []
        committed_tool_names: list[list[str]] = []

        class _FakeSnapshotDaemon:
            def freeze_candidate_rank_snapshot(self) -> None:
                events.append("freeze")

            def commit_candidate_rank_snapshot(self, delivered_results=None) -> None:
                events.append("commit")
                if delivered_results is not None:
                    committed_tool_names.append([r.name for r in delivered_results])

        class _BatchTurnClient:
            def complete_turn(self, messages, tools) -> AssistantTurn:
                return AssistantTurn(
                    content="batch",
                    tool_calls=(
                        ToolCall("c1", "query_world", {}),
                        ToolCall("c2", "finish_task", {"target_label": "chair"}),
                    ),
                    usage=TurnUsage(latency_ms=10.0),
                )

        daemon_stub = _FakeSnapshotDaemon()

        def _qw(c: ToolCall) -> ToolResult:
            events.append("tool:query_world")
            return ToolResult(c.call_id, c.name, {"ok": True})

        _qw._rank_snapshot_daemon = daemon_stub  # type: ignore[attr-defined]
        rt_batch = EmbodiedAgentRuntime(
            chat_client=_BatchTurnClient(),
            context=PrefixStableContextManager(system_prompt="sys", initial_task_prompt="task"),
            before_finish_hook=lambda _c: (events.append("tool:finish_task") or FinishCheckResult(allowed=True, reason="ok")),
        )
        rt_batch.register_tool(ToolSpec("query_world", "qw", {"type": "object", "properties": {}}), _qw)
        rt_batch.register_tool(
            ToolSpec("finish_task", "fin", {"type": "object", "properties": {}}),
            lambda c: ToolResult(c.call_id, c.name, {"allowed": True}),
        )
        res_batch = rt_batch.run_task(task_label="chair", initial_observation_text="obs", max_turns=2)
        self.assertTrue(res_batch.completed)
        self.assertEqual(events, ["freeze", "tool:query_world", "tool:finish_task", "commit"])
        self.assertEqual(committed_tool_names, [["query_world", "finish_task"]])

if __name__ == "__main__":
    unittest.main()
