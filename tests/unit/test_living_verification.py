"""同场私卷验收不得混淆缺证、单轴改善、二次评分和正式停车。"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.simulation.street.living.verification import (
    verify_files, read_receipt, score_directory, precision, summarize, verify_ports, verify_submission,
)
from embodied_navigation.simulation.street.living.verification_records import check_series, verify_shots
from embodied_navigation.simulation.street.rtx_audit import RGB, DEPTH, LIDAR


def sample(shift=.0, turn=.0, raw_shift=.0, raw_turn=.0):
    metrics = {}
    stages = {}
    for name, x, r in (("post_vio", shift, turn), ("lio", raw_shift, raw_turn)):
        for source, a, b in (("online", .02, .5), ("replay", .02+x, .5+r)):
            metrics[source+"_"+name] = dict(ate_3d_m=dict(rmse=a), aoe_deg=dict(rmse=b))
        stages[name] = dict(ate_delta_m=.02+x-.02, aoe_delta_deg=.5+r-.5, pairwise_base={})
    return dict(dense=dict(metrics=metrics, stages=stages, comparable=True, matched=34, changed_updates_ns=[10]))


class PrecisionTests(unittest.TestCase):
    def test_dense_only(self):
        self.assertIsNone(precision({"matched": {"comparable": True}}, True, 34)["preserved"])
        self.assertIsNone(precision(sample(), False, 34)["preserved"])
        record = sample()
        record["dense"]["comparable"] = False
        self.assertIsNone(precision(record, True, 34)["preserved"])
        with self.assertRaises(ValueError):
            precision(sample(), True, 35)

    def test_rotation_or_lio_regression_cannot_hide_under_improved_translation(self):
        for args in ((-.002, 1.e-8), (-.002, 0., .0001), (-.002, 0., 0., .1), (.00001, -.01)):
            row = precision(sample(*args), True, 34)
            self.assertTrue(row["verified"])
            self.assertFalse(row["preserved"])
        row = precision(sample(-.002, 0., 0., .1), True, 34)
        self.assertTrue(row["stages"]["post_vio"]["preserved"])
        self.assertFalse(row["stages"]["lio"]["preserved"])

    def test_equal_or_improved_does_not_imply_identical_updates(self):
        for args in ((), (-.001, -.02, -.002, 0.)):
            row = precision(sample(*args), True, 34)
            self.assertTrue(row["preserved"])
            self.assertEqual(row["changed_updates"], 1)

    def test_deltas_must_match_signed_full_precision(self):
        for value in (.2, float("nan"), -.004):
            row = sample()
            row["dense"]["metrics"]["online_post_vio"]["ate_3d_m"]["rmse"] = value
            with self.assertRaises(ValueError):
                precision(row, True, 34)


class ReceiptTests(unittest.TestCase):
    def test_film_selects_the_score_it_used(self):
        run = Path("source")
        key = "private/score-b/scorecard.json"
        self.assertEqual(score_directory(run, {key: "a"}), run / "private/score-b")
        for paths in ([], [key, "private/score/scorecard.json"], ["measured/scorecard.json"],
                      ["private/../scorecard.json"]):
            with self.assertRaises(ValueError):
                score_directory(run, paths)

    def test_no_path_alias_or_omission(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            f = base / "entry"
            f.write_bytes(b"1")
            valid = sha256_file(f)
            verify_files(base, {"entry": valid}, sha256_file, ("entry",))
            (base / "nested").mkdir()
            (base / "alias").symlink_to(f)
            for key in ("nested/../entry", str(f), "alias"):
                with self.assertRaises(ValueError):
                    verify_files(base, {key: valid}, sha256_file)
            with self.assertRaises(ValueError):
                verify_files(base, {"entry": valid}, sha256_file, ("index",))
            f.write_bytes(b"2")
            with self.assertRaises(ValueError):
                verify_files(base, {"entry": valid}, sha256_file)

    def test_source_commit_and_parent_both_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            folder = base / "film"
            folder.mkdir()
            (folder / "manifest.json").write_text('{"status":"done","source_commit":"ab"}')
            self.assertEqual(read_receipt(folder, base, "done", "ab")["status"], "done")
            for parent, status, sha in ((base.parent, "done", "ab"), (base, "done", "cd"), (base, "pending", "ab")):
                with self.assertRaises(ValueError):
                    read_receipt(folder, parent, status, sha)

    def test_no_report_no_false_alarm_claim_or_route_credit(self):
        visit = dict(first_return_s=None, reached_all_in_order=False)
        route = dict(visit=visit, path_m=94., route_m=80., coverage=.2, return_gap_m=7.)
        execution = dict(accepted=[1], reached=[], unresolved=[], parking_confirmed=False, stop_ack=True)
        card = dict(route=route, execution=execution, startle_count=1, safety_gate_passed=False,
                    contacts=dict(evidence_available=True, consistent=True, collision_free=True, collision_count=0),
                    proximity=dict(min_clearance_m=.01, ttc_min_s=.2), counts={}, emergencies=0, visible_emergencies=0,
                    revisit=[], reports=dict(submitted=False, false_positive=0))
        meta = dict(commit="ab", stop_ack=True, parking_confirmed=True)
        det = dict(exact=True, coverage=8, same_commit=True, source_clean=False, engine_commit="ab")
        args = (card, dict(seed=1, population=15, episode="example"), dict(start_s=.2, end_s=1., frames=8, rtf=.2),
                det, {}, meta)
        row = summarize(*args)
        self.assertFalse(row["parked"])
        self.assertFalse(row["fixed_input_exact"])
        self.assertFalse(row["safety_gate_passed"])
        self.assertIsNone(row["observations"]["false_positives"])
        self.assertFalse(row["observations"]["complete_in_order"])
        self.assertEqual(row["observations"]["coverage"], .2)
        meta.update(changes="")
        det.update(source_clean=True, archived=False, changes="本地修改", commit="ab")
        self.assertFalse(summarize(*args)["fixed_input_exact"])
        det.update(archived=True)
        self.assertTrue(summarize(*args)["fixed_input_exact"])
        meta.update(changes="本地修改")
        self.assertFalse(summarize(*args)["fixed_input_exact"])
        card["safety_gate_passed"] = True
        with self.assertRaises(ValueError):
            summarize(*args)

    def test_recheck_public_inventory_including_missing_channel(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp).resolve()
            capture = run / "native/capture"
            files = ("interactive/observation.json", "interactive_frames/a.png")
            for rel in files:
                path = capture / rel
                path.parent.mkdir(parents=True)
                path.write_bytes(b"1")
            public = dict(mail_files={k: sha256_file(capture / k) for k in files}, pose_source="estimate",
                          absent=["interactive_ring"], topics={RGB: 1}, egoview=dict(enabled=False))
            args = run, public, "estimate", {RGB: 1}
            verify_ports(*args)
            for change in ("link", "replace", "add", "missing"):
                target = path if change != "add" else path.parent / "extra.png"
                target.unlink(missing_ok=True)
                if change == "link":
                    target.symlink_to(capture / files[0])
                elif change != "missing":
                    target.write_bytes(b"2")
                with self.assertRaises(ValueError):
                    verify_ports(*args)
                target.unlink(missing_ok=True)
                path.write_bytes(b"1")
            ring = capture / "interactive_ring"
            ring.mkdir()
            with self.assertRaises(ValueError):
                verify_ports(*args)
            ring.rmdir()
            ego = run / "measured/egoview"
            (ego / "samples").mkdir(parents=True)
            names = ("summary.json", "latest.json", "samples/101.npz")
            for key in names:
                (ego / key).write_bytes(b"1")
            with self.assertRaises(ValueError):
                verify_ports(*args)
            public["egoview"] = dict(enabled=True, files={key: sha256_file(ego / key) for key in names})
            verify_ports(*args)
            (ego / names[-1]).write_bytes(b"0")
            with self.assertRaises(ValueError):
                verify_ports(*args)

    def test_submitted_bytes_must_match_no_implicit_private_or_other_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp).resolve() / "scene"
            (run / "private").mkdir(parents=True)
            verify_submission(run, {"reproduce": []}, False, "reports")
            for key, content in (("reports", "[]"), ("answers", "{}")):
                current = run / (key + ".json")
                current.write_text(content)
                recorded = {"reproduce": ["--" + key, str(current)], key + "_sha256": sha256_file(current)}
                verify_submission(run, recorded, True, key)
                with self.assertRaises(ValueError):
                    verify_submission(run, recorded, False, key)
                current.write_text(content + " ")
                with self.assertRaises(ValueError):
                    verify_submission(run, recorded, True, key)
                for path in (run / "private" / current.name, run.parent / current.name):
                    path.write_text(content)
                    recorded["reproduce"][-1] = str(path)
                    with self.assertRaises(ValueError):
                        verify_submission(run, recorded, True, key)
                verify_submission(run, recorded, True, key, path)


class TimeAndErrorTests(unittest.TestCase):
    def test_rmse_from_actual_series_and_exact_replay_indices(self):
        ticks = np.array([10, 20])
        values = {"d": {"rmse": 2.}, "a": {"rmse": .3}}
        base = dict(err_3d_m=[2., 2.], aoe_deg=[.3, .3], stamp_ns=ticks, replay_index=[0, 1])
        check_series(base, values, ("d", "a"), ticks)
        for k, v in (("err_3d_m", [1., 3.]), ("aoe_deg", [.3]), ("aoe_deg", [-.3, .3]),
                     ("stamp_ns", [10, 19]), ("replay_index", [1, 0])):
            with self.assertRaises(ValueError):
                check_series({**base, k: v}, values, ("d", "a"), ticks)

    def test_film_stamp_uses_original_headers_including_nanosecond_offset(self):
        film = dict(first_ns=10, last_ns=10, count=1, quantized_headers=1, max_header_delta_ns=1)
        shots = [dict(index=0, physics_ns=10)]
        row = dict(**shots[0], video_index=0, source_ns={RGB: 9, DEPTH: 9, LIDAR: 10})
        verify_shots(film, shots, [row], [9], [10], [10])
        for field, value in (("index", -1), ("video_index", 1), ("physics_ns", 9),
                             ("source_ns", {RGB: 10, DEPTH: 10, LIDAR: 10})):
            with self.assertRaises(ValueError):
                verify_shots(film, shots, [{**row, field: value}], [9], [10], [10])
        with self.assertRaises(ValueError):
            verify_shots(film, shots, [], [9], [10], [10])
