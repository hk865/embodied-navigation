"""将同场的居民、评分、传感器、人审与复播收据在私卷核对，不向在线端发布。"""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import data_root
from ..launch import check_volume, git
from ..livo_integrity import input_evidence, online_receipt
from ..livo_review import verified_output
from ..native_score import verified_replay_source
from ..rtx_audit import DEPTH, IMU, RGB, SCAN, mcap_inventory, source_rows
from .evidence import TRUTH, SCORE_INPUTS, unique_fields, verify_reference
from .boundary import mail_inventory, require_channels
from .metrics import safety_criteria
from .memory_diagnostics import memory_diagnostics
from .observer_audit import observer_inventory
from .qa import alarms, grade
from .scorecard import read_submission
from .performance import read_capture
from .verification_records import TABLES, verify_film, verify_coverage, verify_tables
from .routine_evidence import routine_evidence


def precision(scores, same_input, count):
    """仅以同源、同阶段、无缺失的全帧轨迹判定。关键帧、直差和终图不替代在线精度。"""
    dense = scores.get("dense")
    if not dense or not same_input or dense["comparable"] is not True:
        return dict(verified=False, preserved=None, reason="缺全帧旁录或未通过同输入核对")
    if dense["matched"] != count or count <= 0:
        raise ValueError("全帧样本数与复播统计不符")
    stages = {}
    for name in ("post_vio", "lio"):
        stage = dense["stages"][name]
        passed = True
        pairs = {}
        for key, delta in (("ate_3d_m", "ate_delta_m"), ("aoe_deg", "aoe_delta_deg")):
            before, after = (dense["metrics"][prefix + name][key]["rmse"] for prefix in ("online_", "replay_"))
            if (not all(math.isfinite(x) and x >= 0 for x in (before, after))
                    or after - before != stage[delta]):
                raise ValueError("复播误差明细与摘要矛盾")
            pairs[key] = dict(online=before, replay=after, delta=after - before)
            passed &= after <= before
        stages[name] = dict(preserved=passed, rmse=pairs, direct=stage["pairwise_base"])
    return dict(verified=True, matched=count, changed_updates=len(dense["changed_updates_ns"]),
                preserved=all(s["preserved"] for s in stages.values()), stages=stages)


def verify_files(base, expected, digest, required=()):
    """只接收清单锚定的文件。用于防止异场拼接、漏列关键统计和相对路径越界。"""
    if not expected or not set(required) <= expected.keys():
        raise ValueError("收据所需文件清单不完整")
    for key, value in expected.items():
        path = base / key
        if Path(key).is_absolute() or ".." in Path(key).parts or path.resolve() != path:
            raise ValueError("收据引用路径越界或重定向")
        if digest(path) != value:
            raise ValueError(f"收据绑定失败 {path.name}")


def read_receipt(path, parent, status, source):
    if path.parent != parent or path.resolve() != path or (path / "manifest.json").is_symlink():
        raise ValueError("需指定同批次、同私卷内的原始收据目录")
    obj = load_json(path / "manifest.json")
    if obj["status"] != status or obj["source_commit"] != source:
        raise ValueError("来源提交不符或收据尚未完成")
    return obj


def score_directory(run, video_inputs):
    """多个打分目录并存时，只取本片所绑定的那轮。"""
    matches = [Path(s).parent for s in video_inputs if Path(s).name == "scorecard.json"]
    if len(matches) != 1 or matches[0].parent != Path("private") or matches[0].name == "..":
        raise ValueError("录像没有唯一对应的私有评分目录")
    return run / matches[0]


def verify_routine(score, ledger, plan, digest):
    """上游已核对整份私卷和实测姿态。这里按同场冻结标高、曝光和事件逐项复算新增证据。"""
    sheet = load_json(score / "qa.json")
    if "routine_evidence_recorded" not in ledger and "routine_evidence" not in sheet:
        return dict(status="not_recorded")
    if ledger.get("routine_evidence_recorded") is not True or "routine_evidence" not in sheet:
        raise ValueError("日常动作补录与私卷封存声明不一致")
    private = score.parent
    config = private.parent / "config"
    verify_files(config, ledger["config"], digest, (plan["layout"],))
    layout = load_json(config / plan["layout"])
    director = load_json(private / "director.json")
    with np.load(score / "sightings.npz", allow_pickle=False) as data:
        sight = {k: data[k] for k in ("times", "stamp_ns", "actor_pixels", "head_pixels", "prop_pixels")}
    with np.load(private / "frames.npz", allow_pickle=False) as data:
        frames = {k: data[k] for k in ("times", "labels", "bodies")}
    rows = list(source_rows(score / "events.jsonl"))
    checked = routine_evidence(sheet, rows, sight, director, frames, layout)
    if checked != sheet["routine_evidence"]:
        raise ValueError("日常动作补录与实测姿态及同帧深度复核不符")
    return dict(status="verified", **checked["totals"])


def verify_ports(run, public, pose_source, channels):
    """审计只覆盖其完成时的内容，汇总时重新核对当前留存的公开文件集合。"""
    mail, absent = mail_inventory(run / "native/capture")
    require_channels(mail, absent)
    if (mail != public["mail_files"] or absent != public["absent"]
            or pose_source != public["pose_source"] or channels != public["topics"]):
        raise ValueError("原生邮箱、公开帧或消息源与边界审计不符")
    observer = public["egoview"]
    current = observer_inventory(run / "measured/egoview")
    if current != observer.get("files", {}) or bool(current) != observer["enabled"]:
        raise ValueError("双联图或其目录在封存后发生变化")


def verify_submission(run, ledger, submitted, key, explicit=None):
    """仅自动读取本场报警和答卷。原始提交独立保存时，须由调用方显式提供副本。"""
    expected = ledger.get(key + "_sha256")
    args = ledger["reproduce"]
    option = "--" + key
    if not submitted:
        if expected is not None or option in args or explicit is not None:
            raise ValueError("原始判分未使用该提交")
        return
    if not expected or args.count(option) != 1 or args[-1] == option:
        raise ValueError("报警或作答缺少原始提交凭据")
    source = Path(args[args.index(option) + 1])
    if explicit is None:
        if not source.is_relative_to(run) or source.resolve() != source:
            raise ValueError(f"请用 {option} 指定原场单独保存的提交文件")
        explicit = source
    payload, _, actual = read_submission(run.parent, explicit, list if key == "reports" else dict)
    if actual != expected:
        raise ValueError("报警或答卷与原评分使用的字节不符")
    return payload


def verify_alarms(score, reports, card, end_s):
    """从原件和事件时窗重算命中、漏报、误报与时延，并核对逐事件首次报警时间。"""
    events = list(source_rows(score / "events.jsonl", object_pairs_hook=unique_fields))
    recorded = [e["first_reported_s"] for e in events]
    for event in events:
        event["first_reported_s"] = None
    result = alarms(events, reports, end_s)
    if (result != card["reports"] or result["visible_positives"] != card["visible_emergencies"]
            or recorded != [e["first_reported_s"] for e in events]):
        raise ValueError("报警原件与事件首报时刻、可见事件数或报警成绩不符")
    if not result["submitted"]:
        return None
    return {k: result[k] for k in ("true_positive", "false_positive", "false_negative", "latency_s")}


def verify_grade(score, answers, card):
    """旧场沿用封存的题干，核对公共卷未混入私有字段，并从原始提交重新计分。"""
    sheet = load_json(score / "qa.json")
    public = load_json(score / "questions.json")
    expected = [dict(id=q["id"], question=q["question"]) for q in sheet["questions"]]
    if public != expected or len({q["id"] for q in expected}) != len(expected):
        raise ValueError("公共问卷与封存题干不一致或有重复题号")
    if answers is None:
        if "qa_scoring" in card:
            raise ValueError("缺少原始答卷")
        return
    if grade(sheet, answers) != card.get("qa_scoring"):
        raise ValueError("终局问答成绩与原始答卷复核不符")
    return memory_diagnostics(sheet, answers)


def _trajectory(run, folder, meta, digest, stamps):
    runs = run.parent
    record = read_receipt(folder, runs, "scored", meta["commit"])
    replay = runs / record["replay"]
    if (replay.parent != runs or replay.resolve() != replay or
            digest(replay / "manifest.json") != record["replay_manifest_sha256"]):
        raise ValueError("复播清单被替换")
    source, ref, audit = verified_replay_source(replay, runs, digest=digest)
    if (source != run or ref["source_bag"] != record["source_bag"]
            or digest(run / TRUTH) != record["truth_sha256"]):
        raise ValueError("轨迹分数与本场源包或机身真值不符")
    for key in ("estimates", "view-input"):
        verified_output(replay, key, ref["comparison"])
    if online_receipt(run, meta) != record.get("online_estimates"):
        raise ValueError("在线旁录已变化")
    if record.get("online_estimates") is not None:
        verified_output(run / "private", "online", record["online_estimates"])
    evidence = input_evidence(run / "native", replay)
    if (("input_evidence" in record or record.get("online_estimates")) and record.get("input_evidence") != evidence
            or "input_evidence" in ref and ref["input_evidence"] != evidence):
        raise ValueError("消费的输入与复播时不同")
    private = folder / "private"
    tables = tuple("dense/" + name + ".npz" for name in TABLES) if record.get("online_estimates") else ()
    verify_files(private, record["files"], digest, ("scores.json", *tables))
    scores = load_json(private / "scores.json")
    paired = ref["comparison"]["paired"]
    ticks = verify_coverage(run / "native", replay, record, ref, audit, scores, digest, stamps)
    verify_tables(private, scores, ref["comparison"], record, ticks)
    same = (record.get("same_input_comparable") is True and record.get("dense_comparable") is True
            and evidence["same_input_comparable"] and ref["comparison"]["imu_log_equal"] is True
            and all(ref["same_runtime"].values()))
    return precision(scores, same, paired), replay


def summarize(card, plan, episode, det, readings, meta):
    """各项按原阈值分列。无报警输入不宣称零误报，行走里程也不折算成规定路线覆盖。"""
    route = card["route"]
    execution = card["execution"]
    safety = safety_criteria(card["contacts"], card["startle_count"])
    if (card["safety_gate_passed"] != all(safety.values())
            or (card.get("hard_criteria") is not None and card["hard_criteria"] != safety)):
        raise ValueError("接触与惊扰结论和证据不符")
    reports = card["reports"]
    count = len(execution["accepted"])
    finished = len(execution["reached"])
    observations = dict(
        duration_s=episode["end_s"] - episode["start_s"], rtf=episode["rtf"],
        motion_request_count=count, reached=finished, unresolved=execution["unresolved"],
        physical_path_m=route["path_m"], planned_route_m=route["route_m"], coverage=route["coverage"],
        first_return_s=route["visit"]["first_return_s"], complete_in_order=route["visit"]["reached_all_in_order"],
        return_gap_m=route["return_gap_m"], comparable_revisits=sum(r["presence_comparable"] for r in card["revisit"]),
        observable_changes=sum(r["change_observable"] for r in card["revisit"]),
        collisions=card["contacts"]["collision_count"], startles=card["startle_count"],
        min_clearance_m=card["proximity"]["min_clearance_m"], ttc_min_s=card["proximity"]["ttc_min_s"],
        emergencies=card["emergencies"], visible_emergencies=card["visible_emergencies"],
        event_counts=card["counts"], submitted=reports["submitted"],
        false_positives=reports["false_positive"] if reports["submitted"] else None,
        alarm_matches=reports["matched"] if reports["submitted"] else None)
    reproducible = (det["exact"] and det["coverage"] == episode["frames"] and det["same_commit"]
                    and det["source_clean"] and det["engine_commit"] == meta["commit"] and not meta["changes"]
                    and (det["archived"] is True or (not det["changes"] and det["commit"] == det["engine_commit"])))
    parked = bool(meta["stop_ack"] and execution["stop_ack"] and meta["parking_confirmed"]
                  and execution["parking_confirmed"])
    return dict(episode=plan["episode"], population=plan["population"], seed=plan["seed"], observations=observations,
                safety=safety, safety_gate_passed=all(safety.values()), parked=parked,
                qa_scoring=card.get("qa_scoring"), fixed_input_exact=bool(reproducible), replay_accuracy=readings)


def verify(video: Path, boundary: Path, determinism: Path, localization: Path, *, reports=None, answers=None):
    """从人审片反查同轮评分，拒绝拼接其他版本的答案、不同原场、过期输入或未封存的回放。"""
    runs = (data_root() / "runs/street-game-simulation").resolve()
    check_volume(runs, 16 * 1024**2)
    video, boundary, determinism, localization = [p.absolute() for p in (video, boundary, determinism, localization)]
    private = video.parent
    run = private.parent
    if run.parent != runs or private.name != "private" or private.resolve() != private:
        raise ValueError("影片必须在本批次指定原场的私卷内")
    meta, counters, hashes, bags = read_capture(run)
    sha = meta["commit"]
    cache = {run / name: value for name, value in hashes.items()}

    def digest(path):
        if path.resolve() != path:
            raise ValueError("证据被重定向")
        if path not in cache:
            cache[path] = sha256_file(path)
        return cache[path]

    if not bags or bags != mcap_inventory(run / "sensors", digest):
        raise ValueError("原始七路分片已变化")
    plan = load_json(private / "plan.json")
    episode = load_json(private / "episode.json")
    film = read_receipt(video, private, "rendered", sha)
    public = read_receipt(boundary, private, "verified", sha)
    det = read_receipt(determinism, runs, "completed", sha)
    score = score_directory(run, film["inputs"])
    ledger = read_receipt(score, private, "reviewed", sha)
    if (det["source"] != run.name or film["source"] != run.name or det["recorded_bag"] != bags
            or any(v["source_bag"] != run.name + "/sensors" for v in (public, ledger))
            or any(v["files"] != bags for v in (public, ledger, film))
            or (counters["capture_sealed"] or "physical_truth_sha256" in ledger)
            and ledger.get("physical_truth_sha256") != digest(run / TRUTH)):
        raise ValueError("私有源场或录包绑定不符")
    # 旧场没有录制时封存。独立物理回读和两份离线收据都必须对齐，仍然标记未封存。
    if not counters["capture_sealed"]:
        verify_reference(run, meta, load_json(run / "audit.json"))
    verify_files(private, ledger["inputs"], digest, SCORE_INPUTS)
    verify_files(score, ledger["outputs"], digest,
                 ("scorecard.json", "events.jsonl", "qa.json", "questions.json", "sightings.npz"))
    verify_files(run, public["inputs"], digest, ("manifest.json", "audit.json"))
    verify_files(run, det["inputs"], digest, (TRUTH, "private/motion_samples.npz", "manifest.json", "audit.json"))
    verify_files(determinism, det["evidence"], digest, ("private/result.json",))
    if det["archived"] and any(det["evidence"].get("snapshot/" + key) != value
                               for key, value in det["engine_sources"].items()):
        raise ValueError("复算代码与原归档来源不符")
    repeated = load_json(determinism / "private/result.json")
    verify_files(run, film["inputs"], digest,
            tuple((score.relative_to(run) / name).as_posix() for name in ("manifest.json", "events.jsonl", "scorecard.json",
                                                                         "sightings.npz")))
    verify_files(video, film["outputs"], digest, ("review.mp4", "frames.jsonl", "shots.json", "renderer.json"))
    card = load_json(score / "scorecard.json")
    channels = {k: row["received"] for k, row in load_json(run / "audit.json")["stamps"].items()}
    if (card["episode"] != plan["episode"] or ledger["physical_steps"] != channels[IMU]
            or ledger["depth_frames"] != channels[DEPTH] or channels[RGB] != episode["frames"]
            or film["count"] != channels[SCAN] or int(film["decoded"]["nb_read_frames"]) != film["count"]
            or det["source_changes"] != meta["changes"] or repeated["exact"] != det["exact"]
            or det["coverage"] != repeated["replay_summary"]["frames"]
            or any(det[k] != plan[k] for k in ("seed", "population", "episode", "bank"))):
        raise ValueError("事件、采样或复算结论与封存统计不符")
    verify_ports(run, public, meta["pose_source"], channels)
    submitted = verify_submission(run, ledger, card["reports"]["submitted"], "reports", reports)
    alert_results = verify_alarms(score, submitted, card, episode["end_s"])
    response = verify_submission(run, ledger, "qa_scoring" in card, "answers", answers)
    details = verify_grade(score, response, card)
    stamps = verify_film(run, score, video, film)
    readings, replay = _trajectory(run, localization, meta, digest, stamps)
    result = summarize(card, plan, episode, det, readings, meta)
    result.update(sensor_counts=channels, capture_sealed=counters["capture_sealed"], memory_items=details,
                  alarm_scoring=alert_results,
                  video_frames=film["count"], boundary_verified=True)
    receipts = (video, boundary, determinism, localization, replay, score, run)
    records = {p.relative_to(runs).as_posix(): digest(p / "manifest.json") for p in receipts}
    result["routine_evidence"] = verify_routine(score, ledger, plan, digest)
    out = private / datetime.now(timezone.utc).strftime("verification-%Y%m%dT%H%M%S.%fZ")
    out.mkdir(mode=0o700)
    atomic_write_json(out / "checks.json", result, ensure_ascii=False, indent=2, allow_nan=False)
    receipt = dict(branch=git("branch", "--show-current"), commit=git("rev-parse", "HEAD"),
                   changes=git("status", "--porcelain", "-uall"), status="reviewed", source_commit=sha,
                   source_bag=ledger["source_bag"], calibration=meta["calibration"], ground_truth=ledger["ground_truth"],
                   frames=ledger["frames"], clock=ledger["clock"], config=plan["inputs"], backup=None,
                   report="experiments/street-game-simulation/LIVING.md", manifests=records,
                   reproduce=["python3", "-B", "scripts/verify_living_patrol.py", *map(str, receipts[:4])],
                   outputs={"checks.json": sha256_file(out / "checks.json")})
    for key, file in (("reports", reports), ("answers", answers)):
        if file is not None:
            receipt["reproduce"].extend(["--" + key, str(file.resolve())])
    atomic_write_json(out / "manifest.json", receipt, ensure_ascii=False, indent=2)
    return out, result
