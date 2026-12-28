"""不拉起原生程序，独立覆盖旁录提前终止、漏片、刷盘失败和双重中断。"""

from contextlib import ExitStack, nullcontext, redirect_stdout
import io
import json
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.simulation.street import launch, native
from embodied_navigation.simulation.street.living import launch as living_launch, telemetry
from embodied_navigation.simulation.street.living.evidence import FILES, ledger_receipt, verify_seal


class EstimateLifecycleTests(unittest.TestCase):
    def test_graceful_shutdown_does_not_silently_accept_timeout(self):
        with TemporaryDirectory() as tmp:
            for i, mode in enumerate(("退出", "强停", "超时", "中断")):
                with self.subTest(mode=mode), patch.object(launch.subprocess, "Popen") as popen:
                    child = popen.return_value
                    child.poll.return_value = 0 if mode == "退出" else None
                    if mode == "强停":
                        child.wait.side_effect = [subprocess.TimeoutExpired("record", 30), 0]
                    elif mode == "超时":
                        child.wait.side_effect = [subprocess.TimeoutExpired("record", 30),
                                                  subprocess.TimeoutExpired("record", 5), -9]
                    elif mode == "中断":
                        child.wait.side_effect = [KeyboardInterrupt(), 0]
                    expected = (nullcontext() if mode == "退出" else
                                self.assertRaises(KeyboardInterrupt if mode == "中断" else RuntimeError))
                    with expected, launch.managed_child(["record"], Path(tmp)/str(i), {}, signal.SIGINT):
                        pass
                    if mode == "退出":
                        child.send_signal.assert_not_called()
                    else:
                        child.send_signal.assert_called_once_with(signal.SIGINT)
                        self.assertTrue(all("timeout" in call.kwargs for call in child.wait.call_args_list))
                        self.assertEqual(child.kill.call_count, int(mode == "超时"))
                        self.assertEqual(child.terminate.call_count, int(mode in ("强停", "超时")))

    def test_original_error_survives_failed_cleanup(self):
        with TemporaryDirectory() as tmp, patch.object(launch.subprocess, "Popen") as popen:
            child = popen.return_value
            child.poll.return_value = None
            child.wait.side_effect = [subprocess.TimeoutExpired("record", 30), 0]
            with self.assertRaisesRegex(ValueError, "先发异常"):
                with launch.managed_child(["record"], Path(tmp)/"child", {}, signal.SIGINT):
                    raise ValueError("先发异常")
            child.terminate.assert_called_once()

    def run_capture(self, result):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        stage = root / "scene"
        stage.touch()
        observer = MagicMock()
        observer.poll.return_value = 0 if result == "早退" else None
        observer.returncode = 17 if result == "进程失败" else 0
        holders = []

        def freeze(folder):
            (folder / "config").mkdir()
            (folder / "config/hospital_go2.json").write_text("{}")
            return {}

        def pair(folder, *args, **kwargs):
            holders.append(folder)
            path = folder / "private/online"
            path.mkdir()
            if result != "没有分片":
                (path / "sample.mcap").write_bytes(b"sample")
                (path / "metadata.yaml").write_text("index")
            if result == "中断":
                raise KeyboardInterrupt
            # 旁录失败时七路主录与私卷仍可独立封存。提供原生采集端关闭时的最小文件集。
            for name in FILES:
                target = folder / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
            ledgers = ledger_receipt(folder / "private", (0, 0))
            (folder / "private/episode.json").write_text(json.dumps(dict(ledgers=ledgers)))

        def run(command, **kwargs):
            if any("import audit_online" in word for word in command):
                if result == "核验失败":
                    return SimpleNamespace(returncode=1, stderr="三路未齐")
                (holders[0] / "private/online.audit.json").write_text('{"paired": 10}')
            sensor = dict(complete=True, payload_errors={}, stamps={native.SCAN: dict(exact=True),
                                                                   native.DEPTH: dict(exact=True)})
            return SimpleNamespace(returncode=0, stdout=json.dumps(sensor))

        with ExitStack() as stack, redirect_stdout(io.StringIO()):
            stack.enter_context(patch.object(native, "signal", SimpleNamespace(
                signal=MagicMock(), SIGINT=signal.SIGINT, SIGTERM=signal.SIGTERM)))
            stack.enter_context(patch.object(native.subprocess, "run", side_effect=run))
            stack.enter_context(patch.object(native, "_run_pair", side_effect=pair))
            stack.enter_context(patch.object(native, "freeze", side_effect=freeze))
            stack.enter_context(patch.object(telemetry, "memory_samples", return_value=nullcontext()))
            stack.enter_context(patch.object(living_launch, "prepare", return_value=stage))
            navigation = dict(stopped_and_parked_reported=True, terminal_request_failure=False)
            for key, value in dict(data_root=root, check_volume=None, require_free_domain=None,
                                   recorder_environment={}, select_stage=("hospital", stage),
                                   managed_child=nullcontext(observer),
                                   review_native_motion=dict(navigation=navigation, stop_ack=None)).items():
                stack.enter_context(patch.object(native, key, return_value=value))

            returned = None
            with self.assertRaises(KeyboardInterrupt) if result == "中断" else nullcontext():
                returned = native.run_go2(domain=7, seconds=20, speed=.4, scan_prefix=root, lio_prefix=root,
                                          living="control", bank=root)
        receipt = json.loads((holders[0]/"manifest.json").read_text())
        if result != "中断":
            self.assertTrue(verify_seal(holders[0], receipt))
        else:
            self.assertNotIn("capture_seal", receipt)
        if result != "没有分片":
            expected = sha256_file(holders[0]/"private/online/sample.mcap")
            self.assertEqual(receipt["online_estimates"]["files"], {"online/sample.mcap": expected})
        return receipt, returned

    def test_sidecar_failure_is_separate_from_seven_sensor_success(self):
        for result in ("完整", "早退", "进程失败", "没有分片", "核验失败"):
            with self.subTest(result=result):
                record, ok = self.run_capture(result)
                passed = result == "完整"
                self.assertTrue(record["bag_complete"])
                self.assertTrue(record["online_estimates_required"])
                self.assertEqual(record["online_estimates_complete"], passed)
                self.assertEqual(record["status"], "recorded" if passed else "incomplete_online_estimates")
                self.assertEqual(ok, passed)

    def test_interrupt_preserves_completed_recorder_receipt_without_success(self):
        record, ok = self.run_capture("中断")
        self.assertIsNone(ok)
        self.assertEqual(record["status"], "incomplete")
        self.assertEqual(record["online_estimates"]["exit"], 0)
        self.assertFalse(record["online_estimates_complete"])
