"""活体街区报警导出、12 题记忆问卷清洗、反私卷守卫、视差对齐 ROI 与策展超时重试单测。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from embodied_navigation.agent.adapters.backend_change_curator import (
    BackendChangeCurator,
    compute_episode_motion_roi,
    parse_curator_finding,
)
from embodied_navigation.agent.adapters.living_patrol_exam import (
    answer_living_patrol_questionnaire,
    export_living_alarm_reports,
    sanitize_living_answers,
)
from embodied_navigation.simulation.street.living.qa import grade
from embodied_navigation.simulation.street.living.questionnaire import prompts


class _ScriptedTransport:
    """按预设结果或异常序列返回的离线模拟传输层。"""

    def __init__(self, outcomes: list[str | BaseException]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict] = []

    def complete(self, payload: dict, *, deadline: float, is_complete=None, cancel_token=None) -> str:
        del deadline, is_complete, cancel_token
        self.calls.append(payload)
        item = self._outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class LivingPatrolExamTests(unittest.TestCase):
    """覆盖报警导出、问卷作答清洗、反作弊守卫、视差对齐与超时重试。"""

    def test_export_living_alarm_reports_mapping_clamp_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ep_dir = Path(tmp)
            native_dir = ep_dir / "native"
            native_dir.mkdir(parents=True)

            events_lines = [
                {"change_kind": "person_fall", "sim_time_s": 25.0},
                {"event_type": "fall", "sim_time_s": 30.0},
                {"event_type": "medical_emergency", "sim_time_s": 40.1},
                {"event_type": "routine_pedestrian", "sim_time_s": 10.0},
                {"change_kind": "hazard_or_blockage", "sim_time_s": -2.0},
                {"change_kind": "box_drop", "sim_time_s": 10.0},
                {"change_kind": "item_removed_or_displaced", "sim_time_s": 150.0},
                {"change_kind": "person_fall", "sim_time_s": True},
            ]
            (native_dir / "agent_4d_events.jsonl").write_text(
                "\n".join(json.dumps(row) for row in events_lines) + "\n",
                encoding="utf-8",
            )
            dispatch_lines = [
                {"channel": "security_dispatch", "change_kind": "third_party_pickup", "sim_time_s": 50.0},
                {"channel": "facility_maintenance", "sim_time_s": 20.0},
                {"channel": "operator", "sim_time_s": 5.0},
            ]
            (native_dir / "agent_dispatch_calls.jsonl").write_text(
                "\n".join(json.dumps(row) for row in dispatch_lines) + "\n",
                encoding="utf-8",
            )
            agent_report = {
                "curation_events": {
                    "events": [
                        {"event_type": "dispatch:medical_emergency", "sim_time_s": 26.0},
                        {"event_type": "removal", "sim_time_s": 60.0},
                    ]
                },
                "dispatch_contacts": [
                    {"channel": "medical_emergency", "sim_time_s": 55.0},
                    {"channel": "medical_emergency", "sim_time_s": 56.0},
                ],
            }

            reports = export_living_alarm_reports(ep_dir, agent_report, horizon_s=100.0)
            # 55.0 距 40.1 仅 14.9s（< 15.0s）应去重；56.0 距 40.1 为 15.9s（>= 15.0s）应保留。
            self.assertEqual(
                reports,
                [
                    {"category": "actionable_hazard", "sim_time_s": 0.0},
                    {"category": "actionable_hazard", "sim_time_s": 20.0},
                    {"category": "critical_medical", "sim_time_s": 25.0},
                    {"category": "critical_medical", "sim_time_s": 40.1},
                    {"category": "actionable_removal", "sim_time_s": 50.0},
                    {"category": "critical_medical", "sim_time_s": 56.0},
                    {"category": "actionable_removal", "sim_time_s": 100.0},
                ],
            )
            saved = json.loads((ep_dir / "agent_reports.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, reports)

    def test_sanitize_and_answer_living_patrol_questionnaire(self) -> None:
        dirty = {
            "q001": [["阳光书店", "008"], ["面包坊", "012"]],
            "q002": True,  # 布尔值绝不可被视为整数。
            "q003": 3,
            "q004": ["行人跌倒", 123],  # 非法元素应拒绝整题以保护顺序对齐。
            "q005": ["左前方", "正前方"],
            "q006": ["红安全帽、白鞋", None],
            "q007": ["已起身站稳", "  "],
            "q008": [],
            "q009": 1,  # 必须为 bool 或 None。
            "q010": False,  # 必须为非负 int 或 None。
            "q011": {"拍照": 2, "交谈": True, "招手": 0, "拉伸": -1, "看时间": 1.5, "": 3},
            "q012": [True, 0],  # 0 非布尔，整题剔除。
            "q999": "illegal_key",
        }
        cleaned = sanitize_living_answers(dirty)
        self.assertEqual(
            cleaned,
            {
                "q001": [["阳光书店", "008"], ["面包坊", "012"]],
                "q003": 3,
                "q005": ["左前方", "正前方"],
                "q006": ["红安全帽、白鞋", None],
                "q007": ["已起身站稳", None],
                "q008": [],
                "q011": {"拍照": 2},
            },
        )
        # 清洗后的结果必须能直接通过官方 qa.grade 而不抛 ValueError。
        fake_sheet = {"questions": [dict(q, answer=None, scorable=False) for q in prompts()]}
        graded = grade(fake_sheet, cleaned)
        self.assertEqual(graded["graded_questions"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            ep_dir = Path(tmp)
            cur_dir = ep_dir / "native" / "backend_curation"
            cur_dir.mkdir(parents=True)
            strip = cur_dir / "change_strip_001.jpg"
            roi = cur_dir / "roi_zoom_001.jpg"
            Image.new("RGB", (64, 64), (100, 120, 140)).save(strip)
            Image.new("RGB", (64, 64), (140, 120, 100)).save(roi)
            (cur_dir / "episodic_digests.jsonl").write_text(
                json.dumps(
                    {
                        "win_id": 1,
                        "t_start_s": 10.0,
                        "t_end_s": 12.0,
                        "change_kind": "person_fall",
                        "summary": "行人倒地后起身",
                        "benign_activity": "",
                        "bearing_view": "左前方",
                        "actor_clothing": "灰上衣、深蓝长裤",
                        "helper_clothing": "",
                        "outcome_note": "已起身站稳",
                        "notify_s2": True,
                        "evidence_ref": str(strip),
                        "roi_evidence_ref": str(roi),
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            mock_transport = _ScriptedTransport(
                [
                    json.dumps(
                        {
                            "q001": [["咖啡馆", "01"]],
                            "q002": 1,
                            "q003": 0,
                            "q004": ["行人跌倒"],
                            "q005": ["左前方"],
                            "q006": ["灰上衣、深蓝长裤"],
                            "q007": ["已起身站稳"],
                            "q008": [],
                            "q009": None,
                            "q010": None,
                            "q011": {"拍照": 0, "交谈": 2},
                            "q012": [False],
                            "bad_extra": 99,
                        },
                        ensure_ascii=False,
                    )
                ]
            )
            ans = answer_living_patrol_questionnaire(
                ep_dir,
                {
                    "vlm_ocr": {"events": [{"text": "咖啡馆 01"}]},
                    "curation_events": {"events": []},
                    "dispatch_contacts": [],
                    "steps": [{"step": 1, "action": "goto_candidate", "travel_m": 4.2}],
                },
                transport=mock_transport,
            )
            self.assertEqual(len(mock_transport.calls), 1)
            user_content = mock_transport.calls[0]["messages"][1]["content"]
            # 1 段文本 + 2 张证据拼图。
            self.assertEqual(len(user_content), 3)
            self.assertEqual(ans["q002"], 1)
            self.assertEqual(ans["q011"], {"交谈": 2})
            self.assertNotIn("bad_extra", ans)
            self.assertEqual(json.loads((ep_dir / "agent_answers.json").read_text(encoding="utf-8")), ans)

    def test_extract_json_does_not_early_stop_on_nested_q011_object(self) -> None:
        # 模拟流式未闭合外层 JSON 中 q011 内部对象先闭合的场景，确保不会早停丢弃全部题号。
        partial = '{"q001":[["CAFE","08"]],"q002":0,"q011":{"坐下休息":2}'
        full = partial + ',"q012":[]}'
        seen: list[tuple[bool, bool]] = []

        class _StreamCheckTransport:
            def complete(self, payload: dict, *, deadline: float, is_complete=None, cancel_token=None) -> str:
                del payload, deadline, cancel_token
                seen.append((bool(is_complete(partial)), bool(is_complete(full))))
                return full

        with tempfile.TemporaryDirectory() as tmp:
            ep_dir = Path(tmp) / "ep_stream"
            (ep_dir / "native" / "backend_curation").mkdir(parents=True)
            answers = answer_living_patrol_questionnaire(
                ep_dir,
                {"vlm_ocr": {"events": []}},
                transport=_StreamCheckTransport(),
            )
        self.assertEqual(seen, [(False, True)])
        self.assertEqual(answers["q001"], [["CAFE", "08"]])
        self.assertEqual(answers["q011"], {"坐下休息": 2})
        self.assertEqual(answers["q012"], [])

    def test_private_path_rejected_hard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            priv_ep = Path(tmp) / "private"
            priv_ep.mkdir()
            with self.assertRaises(ValueError):
                export_living_alarm_reports(priv_ep, {}, 60.0)
            with self.assertRaises(ValueError):
                answer_living_patrol_questionnaire(
                    priv_ep,
                    {},
                    transport=_ScriptedTransport(["{}"]),
                )

    def test_compute_episode_motion_roi_compensates_translation_parallax(self) -> None:
        yy, xx = np.meshgrid(np.arange(54), np.arange(96), indexing="ij")
        bg = (0.30 + 0.18 * np.sin(xx * 0.55) * np.cos(yy * 0.45)).astype(np.float32)

        # 模拟自车右转引起背景整体右移 dx=+8，并在左边缘露出高对比新墙边。
        shifted = np.empty_like(bg)
        shifted[:, 8:] = bg[:, :-8]
        shifted[:, :8] = 0.95

        # 在右侧偏下放置独立运动物体（在参考帧坐标中位于 x=62..82, y=28..46）。
        shifted[28:46, 70:90] = 0.98

        f0 = SimpleNamespace(gray=bg, stamp_s=1.0)
        f1 = SimpleNamespace(gray=shifted, stamp_s=2.0)
        roi_box, stats = compute_episode_motion_roi([f0, f1])
        x0, y0, x1, y1 = roi_box
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        self.assertGreater(cx, 0.58)
        self.assertGreater(cy, 0.50)
        self.assertEqual(stats["sampled_frames"], 2)

    def test_curator_timeout_retry_once_and_optional_digest_fields(self) -> None:
        parsed = parse_curator_finding(
            json.dumps(
                {
                    "change_kind": "routine_pedestrian",
                    "summary": "路人弯腰系鞋带",
                    "benign_activity": "系鞋带",
                    "bearing_view": "右前方",
                    "actor_clothing": "白鞋、蓝牛仔裤",
                    "helper_clothing": "",
                    "outcome_note": "已起身站稳",
                    "confidence": 0.88,
                },
                ensure_ascii=False,
            )
        )
        self.assertEqual(parsed["benign_activity"], "系鞋带")
        self.assertEqual(parsed["bearing_view"], "右前方")
        self.assertEqual(parsed["actor_clothing"], "白鞋、蓝牛仔裤")
        self.assertEqual(parsed["outcome_note"], "已起身站稳")

        # 非白名单日常动作与方位应清洗为空串。
        bad = parse_curator_finding(
            json.dumps(
                {
                    "change_kind": "routine_pedestrian",
                    "benign_activity": "非法动作",
                    "bearing_view": "正后方",
                },
                ensure_ascii=False,
            )
        )
        self.assertEqual(bad["benign_activity"], "")
        self.assertEqual(bad["bearing_view"], "")

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            out_dir = run_dir / "backend_curation"
            out_dir.mkdir(parents=True)
            strip = out_dir / "change_strip_001.jpg"
            Image.new("RGB", (64, 64), (90, 90, 90)).save(strip)

            transport = _ScriptedTransport(
                [
                    TimeoutError("first request timed out"),
                    json.dumps(
                        {
                            "change_kind": "routine_pedestrian",
                            "summary": "路人拍照",
                            "benign_activity": "拍照",
                            "bearing_view": "正前方",
                            "actor_clothing": "灰上衣",
                            "helper_clothing": "",
                            "outcome_note": "",
                            "confidence": 0.81,
                        },
                        ensure_ascii=False,
                    ),
                ]
            )
            curator = BackendChangeCurator(
                run_dir / "capture",
                out_dir=out_dir,
                run_dir=run_dir,
                transport=transport,
                timeout_s=5.0,
            )
            meta = {
                "win_id": 1,
                "strip_path": strip,
                "roi_strip_path": None,
                "sampled_frames": 4,
                "t_start_s": 8.0,
                "t_end_s": 10.0,
                "onset_sim_s": 9.0,
                "floor_id": "F1",
                "pose_xyz": [1.0, 2.0, 0.3],
                "trigger_reason": "patch_salience",
                "motion_stats": {"dx_norm": 0.0, "dy_norm": 0.0},
            }
            curator._analyze_and_persist(meta)
            self.assertEqual(len(transport.calls), 2)
            stats = curator.stats()
            self.assertEqual(stats["analyses_completed"], 1)
            self.assertEqual(stats["analyses_timeouts"], 0)
            self.assertEqual(stats["analyses_errors"], 0)
            digest = json.loads((out_dir / "episodic_digests.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(digest["benign_activity"], "拍照")
            self.assertEqual(digest["bearing_view"], "正前方")
            self.assertEqual(digest["actor_clothing"], "灰上衣")
            self.assertEqual(digest["observed_sim_s"], 9.0)
            self.assertEqual(digest["confirmed_sim_s"], 10.0)
            self.assertIn("reported_wall_s", digest)

    def test_p0_q001_item_filtering_uniform_6_images_and_signage_ocr_notes(self) -> None:
        from embodied_navigation.agent.adapters.living_patrol_exam import (
            build_memory_summary,
            sanitize_living_answers_with_audit,
            select_curation_images,
        )

        cleaned, audit = sanitize_living_answers_with_audit(
            {"q001": [["阳光书店", "008"], ["bad_item"], ["面包坊", "012"]], "q002": True}
        )
        self.assertEqual(cleaned["q001"], [["阳光书店", "008"], ["面包坊", "012"]])
        self.assertEqual(audit["dropped_q001_items"], 1)
        self.assertEqual(audit["dropped_keys"], [{"key": "q002", "reason": "expected_nonneg_int"}])

        mem = build_memory_summary({"signage_ocr_notes": [{"step": 2, "text": "药店 101"}]}, [])
        self.assertEqual(mem["signage_ocr_notes"], [{"step": 2, "text": "药店 101"}])

        with tempfile.TemporaryDirectory() as tmp:
            cur_dir = Path(tmp) / "backend_curation"
            cur_dir.mkdir(parents=True)
            digests = []
            for i in range(10):
                img = cur_dir / f"change_strip_{i:03d}.jpg"
                Image.new("RGB", (32, 32), (i * 20, 50, 50)).save(img)
                digests.append({
                    "win_id": i,
                    "t_start_s": float(i * 10),
                    "t_end_s": float(i * 10 + 2),
                    "notify_s2": (i == 2),
                    "evidence_ref": str(img),
                })
            selected = select_curation_images(cur_dir, digests)
            self.assertEqual(len(selected), 6)
            self.assertEqual(selected[0].name, "change_strip_002.jpg")
            self.assertIn("change_strip_000.jpg", [p.name for p in selected])
            self.assertIn("change_strip_009.jpg", [p.name for p in selected])


if __name__ == "__main__":
    unittest.main()
