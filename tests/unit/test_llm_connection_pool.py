"""在本机套接字上验证连接复用、静默断连、并发独占与会话路由。"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import ssl
import threading
import unittest
from unittest import mock
from urllib.parse import urlsplit

from embodied_navigation.agent.runtime import OpenCodeToolChatClient
from embodied_navigation.common.llm_config import LlmClientConfig


@contextmanager
def serve():
    requests = []
    state = {"disconnect": False, "status": 200, "barrier": None}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            disconnect = state["disconnect"]
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            content = data["messages"][0]["content"]
            requests.append((self.client_address, content))
            if state["barrier"] is not None:
                state["barrier"].wait(timeout=2)
            if state["status"] is None:
                self.close_connection = True
                return
            self.send_response(state["status"])
            if data["stream"]:
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                event = {"choices": [{"delta": {"content": content}, "finish_reason": "stop"}]}
                chunk = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode()
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n0\r\n\r\n")
            else:
                event = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
                body = json.dumps(event).encode()
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            if disconnect:
                self.close_connection = True

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests, state
        finally:
            server.shutdown()
            thread.join()


def config(url, stream=False):
    return LlmClientConfig(
        provider="openai_compatible", base_url=url, model="model", api_key="test", stream=stream
    )


def ask(client, content):
    return client.complete_turn([{"role": "user", "content": content}], ())


class TestConnectionPool(unittest.TestCase):
    def test_reused_connection_recovers_before_response_headers(self):
        for stage, error in (
            ("request", ssl.SSLZeroReturnError("TLS connection closed")),
            ("getresponse", http.client.BadStatusLine("invalid status")),
            ("getresponse", ssl.SSLError("TLS read failed")),
        ):
            with self.subTest(stage=stage, error=type(error).__name__), serve() as (url, requests, _):
                endpoint = urlsplit(url)
                origin = ("https", endpoint.hostname, endpoint.port)
                client = OpenCodeToolChatClient(
                    config(endpoint._replace(scheme="https").geturl()),
                    fallback_configs=[config(url)], circuit_failure_threshold=1, max_same_route_retries=0,
                )
                self.addCleanup(client.close)
                spare = mock.Mock()
                stale = mock.Mock()
                getattr(stale, stage).side_effect = error
                client._connections.put(origin, spare)
                client._connections.put(origin, stale)
                # 在回环服务上完成重连后的请求，TLS 异常由池中连接确定性触发。
                with mock.patch("http.client.HTTPSConnection", side_effect=http.client.HTTPConnection) as connect:
                    self.assertEqual(ask(client, "ok").content, "ok")
                connect.assert_called_once()
                stale.close.assert_called_once_with()
                spare.request.assert_not_called()
                self.assertEqual([msg for _, msg in requests], ["ok"])
                self.assertEqual(client.physical_requests, 2)
                self.assertEqual(client.same_route_retries, 1)
                self.assertEqual(client.attempt_failures_by_error, {})
                self.assertEqual(client.retry_backoff_ms_total, 0)
                self.assertEqual(client.fallback_switches, 0)
                self.assertEqual(client._circuit.state, "closed")

    def test_reused_connection_certificate_failure_stops_after_one_send(self):
        origin = ("https", "primary.invalid", 443)
        for error in (
            ssl.SSLCertVerificationError("verification failed"),
            ssl.SSLError("CERTIFICATE_VERIFY_FAILED"),
        ):
            with self.subTest(error=type(error).__name__):
                client = OpenCodeToolChatClient(config("https://primary.invalid"), sleep_fn=self.fail)
                self.addCleanup(client.close)
                conn = mock.Mock()
                conn.request.side_effect = error
                client._connections.put(origin, conn)
                with mock.patch("http.client.HTTPSConnection") as connect:
                    turn = ask(client, "fail")
                reason = f"transport_error:{type(error).__name__}:certificate_verify_failed"
                self.assertTrue(turn.fallback)
                self.assertEqual(turn.error_reason, reason)
                self.assertEqual(client.attempt_failures_by_error, {reason: 1})
                conn.request.assert_called_once()
                connect.assert_not_called()
                self.assertEqual(client.physical_requests, 1)
                self.assertEqual(client.same_route_retries, 0)

    def test_idle_timeout_closes_socket_before_next_send(self):
        with serve() as (url, requests, _):
            now = [0.0]
            client = OpenCodeToolChatClient(config(url), pool_max_idle_s=10.0, pool_clock_fn=lambda: now[0])
            self.addCleanup(client.close)
            self.assertEqual(ask(client, "warm").content, "warm")
            endpoint = urlsplit(url)
            origin = (endpoint.scheme, endpoint.hostname, endpoint.port)
            now[0] = 10.0
            conn, reused = client._connections.take(origin, 1.0)
            self.assertTrue(reused)
            sock = conn.sock
            self.assertIsNotNone(sock)
            client._connections.put(origin, conn)
            self.assertEqual(ask(client, "reuse").content, "reuse")
            now[0] += 10.01
            self.assertEqual(ask(client, "new").content, "new")
            self.assertEqual(sock.fileno(), -1)
            self.assertEqual(requests[0][0], requests[1][0])
            self.assertNotEqual(requests[1][0], requests[2][0])
            self.assertEqual(client.physical_requests, 3)
            self.assertEqual(client.same_route_retries, 0)

    def test_json_and_chunked_sse_reuse_then_recover_stale_socket(self):
        for stream in (False, True):
            with self.subTest(stream=stream), serve() as (url, requests, state):
                client = OpenCodeToolChatClient(config(url, stream), max_same_route_retries=0)
                self.addCleanup(client.close)
                self.assertEqual(ask(client, "a").content, "a")
                state["disconnect"] = True
                self.assertEqual(ask(client, "b").content, "b")
                self.assertEqual(requests[0][0], requests[1][0])
                self.assertEqual(ask(client, "c").content, "c")
                self.assertNotEqual(requests[1][0], requests[2][0])
                self.assertEqual(client.physical_requests, 4)
                self.assertEqual(client.same_route_retries, 1)

    def test_parallel_turns_have_exclusive_sockets(self):
        with serve() as (url, requests, state):
            client = OpenCodeToolChatClient(config(url), max_same_route_retries=0)
            self.addCleanup(client.close)
            self.assertEqual(ask(client, "warm").content, "warm")
            state["barrier"] = threading.Barrier(2)
            with ThreadPoolExecutor(2) as workers:
                turns = list(workers.map(lambda name: ask(client, name), ["left", "right"]))
            self.assertEqual([t.content for t in turns], ["left", "right"])
            self.assertNotEqual(requests[1][0], requests[2][0])

    def test_session_sticks_to_healthy_route_and_new_session_starts_on_primary(self):
        with serve() as (primary, primary_log, state), serve() as (backup, backup_log, _):
            client = OpenCodeToolChatClient(
                config(primary), fallback_configs=[config(backup)], sticky_session_route=True,
                max_same_route_retries=0,
            )
            self.addCleanup(client.close)
            self.assertEqual(ask(client, "a").content, "a")
            self.assertEqual(ask(client, "b").content, "b")
            state["status"] = 503
            self.assertEqual(ask(client, "c").content, "c")
            state["status"] = 200
            self.assertEqual(ask(client, "d").content, "d")
            clone = client.clone_for_session()
            self.addCleanup(clone.close)
            self.assertEqual(ask(clone, "e").content, "e")
            self.assertEqual([s for _, s in primary_log], ["a", "b", "c", "e"])
            self.assertEqual([s for _, s in backup_log], ["c", "d"])
            self.assertEqual(client.fallback_switches, 1)

    def test_switch_between_backups_counts_only_real_changes(self):
        with serve() as (main, main_log, main_state), serve() as (first, _, first_state), serve() as (second, _, _):
            main_state["status"] = 503
            client = OpenCodeToolChatClient(
                config(main), fallback_configs=[config(first), config(second)], sticky_session_route=True,
                max_same_route_retries=0, circuit_failure_threshold=1,
            )
            self.addCleanup(client.close)
            self.assertTrue(ask(client, "a").fallback_switched_from)
            self.assertFalse(ask(client, "b").fallback_switched_from)
            first_state["status"] = 503
            self.assertTrue(ask(client, "c").fallback_switched_from)
            self.assertFalse(ask(client, "d").fallback_switched_from)
            self.assertEqual(len(main_log), 1)
            self.assertEqual(client.fallback_served_turns, 4)
            self.assertEqual(client.fallback_switches, 2)


    def test_reconnect_is_bounded_and_half_open_keeps_single_send(self):
        with serve() as (url, requests, state):
            now = [0.0]
            client = OpenCodeToolChatClient(
                config(url), circuit_failure_threshold=1, max_same_route_retries=0,
                circuit_open_s=10, clock_fn=lambda: now[0],
            )
            self.addCleanup(client.close)
            state["status"] = None
            self.assertTrue(ask(client, "trip").fallback)
            self.assertEqual(client.physical_requests, 2)
            self.assertEqual(ask(client, "open").error_reason, "transport_error:circuit_open")
            self.assertEqual(client.physical_requests, 2)
            now[0] = 11.0
            self.assertTrue(ask(client, "probe").fallback)
            self.assertEqual(client.physical_requests, 3)
            self.assertEqual([s for _, s in requests], ["trip", "trip", "probe"])
