"""后台视觉变化策展器、S1 子目标锚点对比与 S2 快速重试的离线单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from embodied_navigation.agent.adapters.backend_change_curator import (
    BackendChangeCurator,
    compute_patch_change_metrics,
    parse_curator_finding,
    render_change_strip,
)
from embodied_navigation.agent.adapters.dynanav_phase5_runner import Phase5EmbodiedLiveRunner
from embodied_navigation.agent.adapters.dynanav_streaming import OpenCodeTaskPlanner, TaskDecision
from embodied_navigation.agent.contracts.fast_harness import FastSelectorVerdict
from embodied_navigation.agent.tools.embodied_tools.four_d_curation import FourDCurationLedger
from embodied_navigation.common.llm_config import LlmClientConfig
from embodied_navigation.planning.exploration import waypoint_mailbox


class _MockTransport:
    """记录请求并按预设响应列表返回结果的离线模拟传输层。"""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self._lock = threading.Lock()
        self.payloads: list[dict] = []

    def complete(self, payload: dict, *, deadline: float, is_complete=None, cancel_token=None) -> str:
        del deadline, is_complete, cancel_token
        with self._lock:
            self.payloads.append(payload)
            if not self._responses:
                return json.dumps({"change_kind": "none", "confidence": 0.0})
            return self._responses.pop(0)


class _StubPlanner:
    """最小慢脑桩，用于构造 Phase5 运行器。"""

    def __init__(self) -> None:
        self.allowed_image_roots = None

    def decide(self, **_kw) -> TaskDecision:
        return TaskDecision(action="stop_claim", reason="done", latency_ms=1.0)


def _save_solid_with_patch(
    path: Path,
    *,
    bg: int = 80,
    patch_box: tuple[int, int, int, int] | None = None,
    patch_val: int = 240,
) -> Path:
    """生成 192×108 RGB 图像，可选在指定像素框写入高亮斑块。"""
    arr = np.full((108, 192, 3), bg, dtype=np.uint8)
    if patch_box is not None:
        x0, y0, x1, y1 = patch_box
        arr[y0:y1, x0:x1, :] = patch_val
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    return path


def _append_index_line(index_path: Path, frame_idx: int, stamp_s: float, img_path: Path, *, gt: bool = False) -> None:
    """向 `interactive_frames/index.jsonl` 追加单条帧索引记录。"""
    index_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "frame": frame_idx,
        "stamp_s": stamp_s,
        "source_time_s": stamp_s,
        "path": str(img_path),
        "pose_included": False,
        "ground_truth_included": gt,
    }
    with index_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")


class BackendChangeCuratorTests(unittest.TestCase):
    """覆盖斑块变化检测、四帧拼图、GT 过滤、去重落盘、S1 锚点与 S2 重试。"""

    def test_patch_salience_metrics_positive_and_negatives(self) -> None:
        base = np.full((54, 96), 0.30, dtype=np.float32)

        # 正例：局部 2 个斑块突变 -> top2>=0.055 且 ratio>=6.0。
        localized = base.copy()
        localized[9:18, 12:36] = 0.85
        top2_pos, _mean_pos, ratio_pos = compute_patch_change_metrics(base, localized)
        self.assertGreaterEqual(top2_pos, 0.055)
        self.assertGreaterEqual(ratio_pos, 6.0)

        # 负例 1：全图均匀亮度变化 -> ratio≈1.0，不得误触发。
        bright = np.clip(base + 0.25, 0.0, 1.0)
        _top2_b, _mean_b, ratio_b = compute_patch_change_metrics(base, bright)
        self.assertLess(ratio_b, 6.0)

        # 负例 2：微小随机噪声 -> top2<0.055。
        rng = np.random.default_rng(7)
        noisy = np.clip(base + rng.uniform(-0.015, 0.015, size=base.shape).astype(np.float32), 0.0, 1.0)
        top2_n, _mean_n, _ratio_n = compute_patch_change_metrics(base, noisy)
        self.assertLess(top2_n, 0.055)

        # 负例 3：全局匀速平移（周期纹理整体移位）-> 全图广泛变化，ratio<6.0。
        yy, xx = np.meshgrid(np.arange(54), np.arange(96), indexing="ij")
        tex = (0.5 + 0.4 * np.sin(xx * 0.45) * np.cos(yy * 0.45)).astype(np.float32)
        shifted = np.roll(tex, shift=4, axis=1)
        _top2_s, _mean_s, ratio_s = compute_patch_change_metrics(tex, shifted)
        self.assertLess(ratio_s, 6.0)

    def test_warmup_gt_filter_strip_async_analysis_dedup_and_flush(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            capture_dir = run_dir / "capture"
            frames_dir = capture_dir / "interactive_frames"
            index_path = frames_dir / "index.jsonl"
            mailbox = waypoint_mailbox.mailbox_for(capture_dir)
            mailbox.mkdir(parents=True, exist_ok=True)
            (mailbox / "observation.json").write_text(
                json.dumps(
                    {
                        "sim_s": 10.0,
                        "poses": {"livo_post_vio": {"position_xyz_m": [1.5, -2.0, 0.3], "yaw_rad": 0.0}},
                    }
                ),
                encoding="utf-8",
            )

            f0 = _save_solid_with_patch(frames_dir / "rgb_000000.png", bg=80)
            f1 = _save_solid_with_patch(frames_dir / "rgb_000001.png", bg=80, patch_box=(0, 0, 48, 36), patch_val=245)
            f2 = _save_solid_with_patch(frames_dir / "rgb_000002.png", bg=80, patch_box=(0, 0, 48, 36), patch_val=245)
            f3 = _save_solid_with_patch(frames_dir / "rgb_000003.png", bg=80, patch_box=(0, 0, 48, 36), patch_val=245)
            f4 = _save_solid_with_patch(frames_dir / "rgb_000004.png", bg=80)
            f5 = _save_solid_with_patch(frames_dir / "rgb_000005.png", bg=80, patch_box=(96, 36, 144, 72), patch_val=245)
            f6 = _save_solid_with_patch(frames_dir / "rgb_000006.png", bg=80, patch_box=(96, 36, 144, 72), patch_val=245)
            f7 = _save_solid_with_patch(frames_dir / "rgb_000007.png", bg=80)
            f8 = _save_solid_with_patch(frames_dir / "rgb_000008.png", bg=80, patch_box=(120, 0, 168, 36), patch_val=245)
            f9 = _save_solid_with_patch(frames_dir / "rgb_000009.png", bg=80)
            f10 = _save_solid_with_patch(frames_dir / "rgb_000010.png", bg=80, patch_box=(20, 54, 68, 90), patch_val=245)

            # 预热期 t < 7.5 不得触发；GT 帧必须被严格忽略。
            _append_index_line(index_path, 0, 4.0, f0)
            _append_index_line(index_path, 1, 6.0, f1)
            _append_index_line(index_path, 2, 8.0, f2, gt=True)
            # 窗 1（t=10.0s）：触发 person_fall（AFTER 仍倒地 -> request_safety_hold=true）。
            _append_index_line(index_path, 3, 9.0, f0)
            _append_index_line(index_path, 4, 10.0, f1)
            _append_index_line(index_path, 5, 11.0, f2)
            _append_index_line(index_path, 6, 12.0, f3)
            # 窗 2（t=18.0s）：冷却 6s 后再次 person_fall，但落在 20s 派单去重窗内。
            _append_index_line(index_path, 7, 17.0, f4)
            _append_index_line(index_path, 8, 18.0, f5)
            _append_index_line(index_path, 9, 19.0, f6)
            _append_index_line(index_path, 10, 20.0, f6)
            # 窗 3（t=26.0s）：研判为 none，不写事件与派单。
            _append_index_line(index_path, 11, 25.0, f7)
            _append_index_line(index_path, 12, 26.0, f8)
            _append_index_line(index_path, 13, 27.0, f8)
            _append_index_line(index_path, 14, 28.0, f8)
            # 窗 4（t=34.0s）：尾窗仅到 ONSET，依赖 flush_and_close 落盘（item_removed_or_displaced）。
            _append_index_line(index_path, 15, 33.0, f9)
            _append_index_line(index_path, 16, 34.0, f10)

            transport = _MockTransport(
                [
                    json.dumps(
                        {
                            "change_kind": "person_fall",
                            "severity": "critical",
                            "summary": "Person fell near corridor entrance",
                            "signage_text": "HALL A",
                            "contact_channel": "medical_emergency",
                            "contact_message": "Person remains down near HALL A",
                            "request_safety_hold": True,
                            "confidence": 0.93,
                        }
                    ),
                    json.dumps(
                        {
                            "change_kind": "person_fall",
                            "severity": "critical",
                            "summary": "Same person remains on ground",
                            "signage_text": "HALL A",
                            "contact_channel": "medical_emergency",
                            "contact_message": "Duplicate alert check",
                            "request_safety_hold": True,
                            "confidence": 0.90,
                        }
                    ),
                    json.dumps(
                        {
                            "change_kind": "none",
                            "severity": "info",
                            "summary": "Lighting flicker",
                            "contact_channel": "operator",
                            "request_safety_hold": True,
                            "confidence": 0.20,
                        }
                    ),
                    json.dumps(
                        {
                            "change_kind": "item_removed_or_displaced",
                            "severity": "warning",
                            "summary": "Box displaced from counter",
                            "signage_text": "DESK 2",
                            "contact_channel": "security_dispatch",
                            "contact_message": "Box no longer on counter",
                            "request_safety_hold": False,
                            "confidence": 0.86,
                        }
                    ),
                ]
            )
            ledger = FourDCurationLedger()
            out_dir = run_dir / "backend_curation"
            curator = BackendChangeCurator(
                capture_dir,
                out_dir=out_dir,
                run_dir=run_dir,
                transport=transport,
                curation_ledger=ledger,
                poll_interval_s=0.05,
            )
            curator.start()
            stats = curator.flush_and_close(timeout_s=5.0)

            self.assertEqual(stats["gt_frames_skipped"], 1)
            self.assertEqual(stats["windows_triggered"], 4)
            self.assertEqual(stats["strips_rendered"], 4)
            self.assertEqual(stats["analyses_completed"], 4)
            self.assertEqual(stats["events_written"], 3)
            self.assertEqual(stats["dispatches_written"], 2)
            self.assertEqual(stats["dispatches_deduped"], 1)

            # 校验 2×2 1024×1024 拼图与 high detail / thinking disabled 请求体。
            strip1 = out_dir / "change_strip_001.jpg"
            self.assertTrue(strip1.is_file())
            with Image.open(strip1) as img:
                self.assertEqual(img.size, (1024, 1024))
            req_img_part = transport.payloads[0]["messages"][1]["content"][1]
            self.assertEqual(req_img_part["image_url"]["detail"], "high")
            self.assertEqual(transport.payloads[0]["thinking"], {"type": "disabled"})

            # 校验 JSONL 契约与 producer / evidence_ref 字段。
            ev_lines = [
                json.loads(line)
                for line in (run_dir / "agent_4d_events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(ev_lines), 3)
            self.assertEqual(ev_lines[0]["producer"], "backend_change_curator")
            self.assertTrue(ev_lines[0]["evidence_ref"].endswith("change_strip_001.jpg"))
            self.assertTrue(ev_lines[0]["request_safety_hold"])
            self.assertEqual(ev_lines[2]["change_kind"], "item_removed_or_displaced")
            self.assertEqual(ev_lines[2]["signage_text"], "DESK 2")

            disp_lines = [
                json.loads(line)
                for line in (run_dir / "agent_dispatch_calls.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(disp_lines), 2)
            self.assertEqual(disp_lines[0]["channel"], "medical_emergency")
            self.assertEqual(disp_lines[1]["channel"], "security_dispatch")
            self.assertIn("DESK 2", disp_lines[1]["message"])

            queried = ledger.query_events(max_results=50)
            self.assertEqual(queried["counts"]["events"], 3)

            # 单独校验 render_change_strip 与 parse_curator_finding 守卫逻辑。
            direct_strip = render_change_strip((f0, f1, f2, f3), (1.0, 2.0, 3.0, 4.0), out_dir / "direct.jpg")
            with Image.open(direct_strip) as d_img:
                self.assertEqual(d_img.size, (1024, 1024))
            parsed_none = parse_curator_finding(
                json.dumps({"change_kind": "routine_pedestrian", "contact_channel": "operator", "request_safety_hold": True})
            )
            self.assertIsNone(parsed_none["contact_channel"])
            self.assertFalse(parsed_none["request_safety_hold"])

    def test_s1_subgoal_anchor_freeze_reuse_refresh_and_anomaly_hint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox = waypoint_mailbox.mailbox_for(run_dir / "capture")
            mailbox.mkdir(parents=True, exist_ok=True)
            obs_path = mailbox / "observation.json"
            obs_path.write_text(
                json.dumps(
                    {
                        "sim_s": 12.5,
                        "poses": {"backend_corrected": {"position_xyz_m": [0.0, 0.0, 0.3], "yaw_rad": 0.0}},
                    }
                ),
                encoding="utf-8",
            )
            rgb_path = _save_solid_with_patch(run_dir / "rgb.jpg", bg=90)
            hints: list[tuple[str, float]] = []

            class _FakeCurator:
                def attach_runner_sinks(self, **_kw) -> None:
                    return None

                def notify_external_hint(self, reason: str, sim_s: float) -> None:
                    hints.append((reason, sim_s))

            captured_bundles = []
            runner = Phase5EmbodiedLiveRunner(
                run_dir,
                task_instruction="Patrol lobby",
                planner=_StubPlanner(),  # type: ignore[arg-type]
                run_yield_drill=False,
                stop_on_exit=False,
                enable_fast_preemption=True,
                fast_action_schema="direction12",
                backend_curator=_FakeCurator(),
            )
            orig_build = runner.context_builder.build_bundle

            def _spy_build(**kwargs):
                b = orig_build(**kwargs)
                captured_bundles.append((kwargs, b))
                return b

            class _CaptureRunner:
                def submit(self, *_args, **_kw) -> bool:
                    return True

            runner._fast_runner = _CaptureRunner()  # type: ignore[assignment]
            runner._current_robot_state = "GOTO_F1"
            with mock.patch.object(runner.context_builder, "build_bundle", side_effect=_spy_build):
                runner._action_epoch = 3
                runner._pump_fast_selector_once(fallback_rgb=rgb_path)
                anchor_ep3 = run_dir / "phase5_frames" / "anchor_ep_0003.jpg"
                self.assertTrue(anchor_ep3.is_file())
                mtime_first = anchor_ep3.stat().st_mtime_ns

                # 同一 epoch 再次 tick 应复用原锚点文件，且携带 action_progress 与 subgoal_start。
                obs_path.write_text(
                    json.dumps(
                        {
                            "sim_s": 13.5,
                            "poses": {"backend_corrected": {"position_xyz_m": [1.0, 0.0, 0.3], "yaw_rad": 0.0}},
                        }
                    ),
                    encoding="utf-8",
                )
                time.sleep(0.02)
                runner._pump_fast_selector_once(fallback_rgb=rgb_path)
                self.assertEqual(anchor_ep3.stat().st_mtime_ns, mtime_first)

                # 新 epoch 应刷新为新的锚点文件。
                runner._action_epoch = 4
                runner._pump_fast_selector_once(fallback_rgb=rgb_path)
                anchor_ep4 = run_dir / "phase5_frames" / "anchor_ep_0004.jpg"
                self.assertTrue(anchor_ep4.is_file())

            kw1, b1 = captured_bundles[0]
            kw2, b2 = captured_bundles[1]
            kw3, _b3 = captured_bundles[2]
            self.assertEqual(kw1["prefix_b_images"], (anchor_ep3,))
            self.assertEqual(kw1["prefix_revision"], 3)
            self.assertEqual(kw1["submap_summary"]["subgoal_start"]["epoch"], 3)
            self.assertEqual(kw1["submap_summary"]["subgoal_start"]["sim_s"], 12.5)
            self.assertEqual(kw2["prefix_b_images"], (anchor_ep3,))
            self.assertEqual(kw2["submap_summary"]["subgoal_start"]["sim_s"], 12.5)
            self.assertAlmostEqual(kw2["action_progress"]["disp_from_start_m"], 1.0, places=2)
            self.assertGreater(kw2["action_progress"]["elapsed_s"], 0.0)
            self.assertEqual(b1.prefix_b_warm, b2.prefix_b_warm)
            self.assertEqual(kw3["prefix_b_images"], (anchor_ep4,))
            self.assertEqual(kw3["prefix_revision"], 4)

            # 验证 ANOMALY 触发 notify_external_hint。
            verdict = FastSelectorVerdict(
                playbook_id="HOLD_WAIT",
                risk=2,
                direction_act="HOLD",
                signal="ANOMALY",
                signal_note="person_down",
                frame_seq=9,
                capture_time_s=time.monotonic(),
            )
            self.assertTrue(runner._record_s1_signal(verdict))
            self.assertEqual(len(hints), 1)
            self.assertIn("ANOMALY", hints[0][0])
            self.assertAlmostEqual(hints[0][1], 13.5, places=2)

            verdict_inspect = FastSelectorVerdict(
                playbook_id="HOLD_WAIT",
                risk=1,
                direction_act="HOLD",
                signal="NEED_INSPECT",
                signal_note="box_moved",
                frame_seq=10,
                capture_time_s=time.monotonic(),
            )
            self.assertTrue(runner._record_s1_signal(verdict_inspect))
            self.assertEqual(len(hints), 2)
            self.assertIn("NEED_INSPECT", hints[1][0])

    def test_planner_decide_retries_once_on_timeout_then_falls_back(self) -> None:
        cfg = LlmClientConfig(
            provider="deepseek_official",
            api_key="sk-test",
            timeout_s=15.0,
            supports_vision=False,
        )
        planner = OpenCodeTaskPlanner(cfg)

        # 场景 1：首次 TimeoutError 后快速重试 1 次并成功。
        with mock.patch.object(
            planner,
            "stream_completion",
            side_effect=[TimeoutError("timed out"), json.dumps({"action": "scan", "reason": "ok"})],
        ) as m_call:
            dec_ok = planner.decide(
                task_instruction="patrol",
                step_index=1,
                robot_xyz=[0.0, 0.0, 0.0],
                yaw_rad=0.0,
                candidates=[],
            )
        self.assertEqual(m_call.call_count, 2)
        self.assertEqual(dec_ok.action, "scan")
        self.assertFalse(dec_ok.fallback)
        self.assertEqual(planner.retry_count, 1)
        self.assertEqual(planner.fallback_count, 0)

        # 场景 2：连续两次 TimeoutError -> 最多 2 次尝试后回退 noop。
        planner2 = OpenCodeTaskPlanner(cfg)
        with mock.patch.object(
            planner2,
            "stream_completion",
            side_effect=[TimeoutError("t1"), TimeoutError("t2")],
        ) as m_call2:
            dec_fb = planner2.decide(
                task_instruction="patrol",
                step_index=2,
                robot_xyz=[0.0, 0.0, 0.0],
                yaw_rad=0.0,
                candidates=[],
            )
        self.assertEqual(m_call2.call_count, 2)
        self.assertEqual(dec_fb.action, "noop")
        self.assertTrue(dec_fb.fallback)
        self.assertEqual(planner2.retry_count, 1)
        self.assertEqual(planner2.fallback_count, 1)

        # 场景 3：非瞬时逻辑错误绝不被吞掉。
        planner3 = OpenCodeTaskPlanner(cfg)
        with mock.patch.object(planner3, "stream_completion", side_effect=ValueError("logic_bug")):
            with self.assertRaises(ValueError):
                planner3.decide(
                    task_instruction="patrol",
                    step_index=3,
                    robot_xyz=[0.0, 0.0, 0.0],
                    yaw_rad=0.0,
                    candidates=[],
                )


if __name__ == "__main__":
    unittest.main()
