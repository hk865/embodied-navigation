"""只在已封存的原生街区或医院运行上生成私有事件、评分与终局问答。"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import data_root, project_root
from ..curation import outdoor_event, validate_event
from ..launch import check_volume, git
from ..rtx_audit import DEPTH, audit_native_bag, source_rows
from .metrics import proximity, reconcile_contacts, route_coverage, startle_attribution
from .qa import EMERGENCIES, alarms, category, grade, prompts, revisit, sheet
from .visibility import MIN_PIXELS, freeze_probe, read_geometry, review_depth, review_lidar


def _first(mask, start, end):
    indices = np.flatnonzero(mask[start:end])
    return int(start+indices[0]) if indices.size else None


def _commands(rows, frames):
    """补记角色进入日常状态的事实，含开局已经在交谈的同伴。导演已有的记录不重复。"""
    # 动力学释放是候选起点，中心高度告警只是导演的粗筛。箱底实际触地由实测姿态独立判定。
    releases = {r["index"] for r in rows if r["kind"] == "box_release"}
    events = [dict(r, kind="box_drop") if r["kind"] == "box_release" else r for r in rows
              if not (r["kind"] == "box_drop" and r["index"] in releases)]
    for label in ("chat", "queue_wait", "greet"):
        mask = frames["labels"] == label
        for f, i in zip(*np.nonzero(mask & ~np.vstack([np.zeros_like(mask[:1]), mask[:-1]]))):
            t = float(frames["times"][f])
            if not any(r["index"] == i and r["kind"] == label and abs(r["sim_time_s"]-t) <= .11 for r in rows):
                events.append(dict(index=int(i), kind=label, sim_time_s=t, cause="observed_state", subject=None))
    return sorted(events, key=lambda r: r["sim_time_s"])


def _label_end(frames, actor, t, last):
    labels = frames["labels"][:, actor]
    i = int(np.searchsorted(frames["times"], t + 1e-7))
    if i >= len(labels):
        return last
    k = _first(labels != labels[i], i+1, len(labels))
    return float(frames["times"][k]) if k is not None else last


class Ledger:
    def __init__(self, motion, frames, director, layout, sight, stage, box_surface=None):
        self.box_surface = box_surface
        self.motion, self.frames, self.director, self.layout, self.sight = motion, frames, director, layout, sight
        self.actors, self.props = director["actors"], director["props"]
        self.t = motion["times"]
        self.ns = np.rint(self.t*1e9).astype("i8")
        self.stage = stage
        self.hip = motion["bodies"][:, :, director["parts"].index("Hip"), :3]
        self.head = motion["bodies"][:, :, director["parts"].index("Head"), :3]
        y_min, y_max = layout["road"]["y"]
        self.floor = np.where((y_min < self.hip[..., 1]) & (self.hip[..., 1] < y_max),
                              layout["road"]["floor_m"], layout["floor_m"])
        self.unconfirmed = []

    def _bag_index(self, owner):
        return next(j for j, p in enumerate(self.props) if p["kind"] == "bag" and p["owner"] == owner)

    def _prop_event(self, kind, actor, subject, i):
        """物品只按实测中心抬升、位移和着地核验，不按握持或松手命令直接记分。"""
        t = self.t
        if kind == "box_drop":
            j = next(k for k, p in enumerate(self.props) if p["kind"] == "box")
            poses = self.motion["props"][:, j]
            lo, hi = self.layout["road"]["y"]
            floor, street = self.layout["floor_m"], self.layout["road"]["floor_m"]
            # 身体或道具托住箱子时，即使中心高度低于导演阈值也不能声称已经落地。
            for k in range(i, min(len(t), i+501)):
                center = poses[k, :3]
                if center[2] > poses[0, 2]-.08:
                    continue
                orient = Rotation.from_quat(poses[k, 3:]).as_matrix()
                yz = self.box_surface @ orient[1:].T + center[1:]
                support = np.where((lo < yz[:, 0]) & (yz[:, 0] < hi), street, floor)
                if (yz[:, 1]-support).min() <= .02:
                    return k, j, None, float(t[-1]), "箱体落地，按实测终点复查位置"
            return None
        j = self._bag_index(subject if kind == "third_party_pickup" else actor)
        pos = self.motion["props"][:, j, :3]
        if kind == "bench_bag":
            return i, j, None, _label_end(self.frames, actor, t[i], t[-1]), "包位于主人身旁"
        if kind == "own_place":
            seat = self.layout["floor_m"] + .35 + self.props[j]["size_xyz_m"][2]/2
            settled = (np.abs(pos[:, 2]-seat) < .025) & (pos[:, 2] < pos[0, 2]-.08)
            start = _first(settled, i, min(len(t), i+101))
            if start is not None:
                return start, j, None, min(t[-1], t[start]+2.), "主人将包放到座面"
            return None
        if kind == "left_bag":
            dist = np.linalg.norm(pos[:, :2] - self.hip[:, actor, :2], axis=1)
            start = _first((dist >= 2.6) & (np.linalg.norm(pos-pos[0], axis=1) < .1), i, len(t))
            if start is not None:
                return start, j, None, min(t[-1], t[start]+2.), "主人离开，包仍在原位"
            return None
        baseline = pos[max(0, i-40)]
        lift = _first(pos[:, 2] >= baseline[2]+.08, i, min(len(t), i+401))
        if lift is None or (kind == "third_party_pickup") == (actor == self.props[j]["owner"]):
            return None
        departure = _first(np.linalg.norm(pos[:, :2]-baseline[:2], axis=1) >= .8, lift, len(t))
        if kind == "third_party_pickup" and departure is None:
            return None
        if departure is None:
            return lift, j, None, min(t[-1], t[lift]+2.), "主人拿起，尚无离开证据"
        label = "第三人携包离开原位" if kind == "third_party_pickup" else "主人取回并携包离开"
        return lift, j, float(t[departure]), min(t[-1], t[departure]+4.), label

    def _physical(self, command):
        kind, actor = command["kind"], command["index"]
        t, n = self.t, len(self.t)
        i = int(np.searchsorted(t, command["sim_time_s"]-1e-7))
        if i >= n:
            return None
        if kind in ("bench_bag", "own_place", "left_bag", "own_pickup", "third_party_pickup", "box_drop"):
            return self._prop_event(kind, actor, command.get("subject"), i)
        head = self.head[:, actor, 2] - self.floor[:, actor]
        hip = self.hip[:, actor, 2] - self.floor[:, actor]
        if kind == "person_fall":
            down = _first((head < .65) & (hip < .45), i, min(n, i+600))
            if down is None or not np.any(head[max(0, i-400):down] > 1.35):
                return None
            up = _first((head > 1.35) & (hip > .78), down+1, n)
            return down, None, None, float(t[up] if up is not None else t[-1]), (
                "已起身站稳" if up is not None else "采集结束时尚无恢复证据")
        end = _label_end(self.frames, actor, t[i], t[-1])
        if kind in ("shoe", "pick_self", "rest", "assistance"):
            lowered = _first(head < 1.2, i, int(np.searchsorted(t, end)))
            if lowered is None:
                return None
            i = lowered
        return i, None, None, end, "动作结束" if end < t[-1] else "采集截止"

    def _support(self, actor, kind, prop):
        if kind == "box_drop":
            return self.sight["prop_pixels"][:, prop]
        pixels = self.sight["head_pixels" if kind in ("person_fall", "shoe", "pick_self")
                            else "actor_pixels"][:, actor]
        if prop is not None:
            pixels = np.minimum(pixels, self.sight["prop_pixels"][:, prop])
        return pixels

    def events(self, commands):
        result = []
        for seq, cmd in enumerate(_commands(commands, self.frames)):
            kind, actor, subject = cmd["kind"], int(cmd["index"]), cmd.get("subject")
            if kind in ("impact", "recovery"):
                continue
            measured = self._physical(cmd)
            if measured is None:
                self.unconfirmed.append(cmd)
                continue
            i, prop, depart, end, outcome = measured
            xyz = self.hip[i, actor] if prop is None else self.motion["props"][i, prop, :3]
            label = category(kind)
            severity = "critical" if kind == "person_fall" else "warning" if kind in EMERGENCIES else "info"
            track = (f"bodies[:,{actor},{self.director['parts'].index('Hip')}]" if prop is None
                     else f"props[:,{prop}]")
            track_ref = "private/motion_samples.npz#" + track
            nearest = min(self.layout["points"], key=lambda k: np.linalg.norm(xyz[:2]-self.layout["points"][k]["xy"]))
            event = outdoor_event(self.ns, i, ident=f"{kind}_{seq:04d}", kind=kind, xyz=xyz, origin_ns=0,
                                  anchor="hip_joint" if prop is None else "parcel_center",
                                  evidence=track_ref.replace("[:", f"[{i}"), moving="dynamic_agent" if prop is None
                                  else "unknown", severity=severity)
            onset = event["sim_time_s"]
            event.update(command_s=cmd["sim_time_s"], index=actor, description=self.actors[actor]["description"],
                         subject=subject, cause=cmd["cause"], nearest_point=nearest, ground_truth_category=label,
                         subject_description=self.actors[subject]["description"] if subject is not None and subject >= 0 else None,
                         room_id="outdoor" if self.stage == "urbanverse" else "hospital_lobby",
                         trajectory_ref=track_ref, physical_onset_s=onset, end_s=float(end), departure_s=depart,
                         prop_index=prop, prop_name=self.props[prop]["name"] if prop is not None else None,
                         first_unoccluded_visible_s=None, visibility="no_depth_evidence",
                         outcome=outcome, outcome_observed=False, support_pixels=0)
            stamp = self.sight["stamp_ns"]
            pixels = self._support(actor, kind, prop)
            seen = np.flatnonzero((stamp >= self.ns[i]) & (stamp <= round(end*1e9)) & (pixels >= MIN_PIXELS))
            if seen.size:
                s = int(stamp[seen[0]])
                event.update(first_unoccluded_visible_s=s/1e9, first_visible_s=s/1e9, visibility="surface_depth",
                             support_pixels=int(pixels[seen[0]]), visible_evidence_ref=f"sensors#/dynanav/depth@{s}")
                if kind == "person_fall" and end < self.t[-1]:
                    event["outcome_observed"] = bool(np.any((stamp >= round(end*1e9)) &
                                                             (stamp <= round((end+2.)*1e9)) & (pixels >= MIN_PIXELS)))
                elif depart is not None:
                    event["outcome_observed"] = bool(stamp[seen[-1]] >= round(depart*1e9))
            result.append(event)
        return sorted(result, key=lambda event: (event["physical_onset_s"], event["event_id"]))


def _inputs(run):
    capture = run / "native/capture"
    p = run / "private"
    meta = load_json(run / "manifest.json")
    if meta["status"] != "recorded" or meta.get("director") != "private/plan.json":
        raise ValueError("只评估已封存的在线人群场次")
    plan, director = load_json(p / "plan.json"), load_json(p / "director.json")
    if (sha256_file(run / "district.usda") != meta["scene_sha256"] or
            sha256_file(p / "facts.json") != director["geometry_sha256"] or
            any(sha256_file(run / "config" / f) != digest for f, digest in plan["inputs"].items())):
        raise ValueError("冻结场景、几何或配置与采集时不一致")
    audit = audit_native_bag(run / "sensors", capture)
    if (not audit["complete"] or DEPTH not in audit["stamps"] or
            audit["files"] != load_json(run / "audit.json")["files"]):
        raise ValueError("同场七路不完整或录包有变化")
    with np.load(p / "motion_samples.npz", allow_pickle=False) as archive:
        samples = dict(archive)
    with np.load(p / "frames.npz", allow_pickle=False) as archive:
        frames = {k: archive[k] for k in ("times", "bodies", "props", "robot", "labels")}
    stamps = np.rint(samples["times"] * 1e9).astype("i8")
    if len(stamps) <= 1 or not (np.diff(stamps) == 5_000_000).all():
        raise ValueError("物理步缺失或不满足二百赫兹")
    i = 0
    for i, row in enumerate(source_rows(capture / "truth_scoring_stream.jsonl"), 1):
        if i > len(stamps) or int(round(row["time"]*1e9)) != stamps[i-1]:
            raise ValueError("机器人与居民物理时钟不一致")
        pose = samples["robot"][i-1]
        q = np.roll(row["quat_wxyz"], -1)
        if np.linalg.norm(row["position"]-pose[:3]) > 1e-5 or abs(1.-abs(q @ pose[3:])) > 1e-5:
            raise ValueError("机器人姿态不属于相同物理步")
    if i != len(stamps):
        raise ValueError("机器人与居民记录长度不一致")
    idx = np.flatnonzero(stamps % 100_000_000 == 0)
    if any(not np.array_equal(frames[k], samples[k][idx]) for k in ("times", "bodies", "props", "robot")):
        raise ValueError("十赫兹抽样与物理步不一致")
    for k, count in (("bodies", (len(director["actors"]), len(director["parts"]))),
                     ("props", (len(director["props"]),))):
        values = samples[k]
        if (values.shape != (len(stamps), *count, 7) or not np.isfinite(values).all()
                or np.any(np.abs(np.linalg.norm(values[..., 3:], axis=-1)-1.) > 1e-4)):
            raise ValueError("实测人物或道具姿态损坏")
    return meta, plan, director, audit, frames, samples, idx


def _summarize(run, motion, frames, idx, layout, director, sight, geometry, rows, commands, phase, reports):
    p = run / "private"
    interaction, clear, ttc = proximity(motion, director, geometry)
    sight.update(clearance_m=clear[idx], ttc_s=ttc[idx])
    stamps = motion["times"]
    source = load_json(run / "native/capture/result.json")["contact_pair_summary"]
    touching = reconcile_contacts(source_rows(p / "contacts.jsonl"), source, stamps[0], stamps[-1])
    signals = startle_attribution(commands, load_json(run / "config/living.json")["reflex"])
    patrol = route_coverage(layout["route"], motion["robot"][:, :2])
    revisit_checks = revisit(rows, motion, sight)
    counts = Counter(r["kind"] for r in rows)
    startles = signals["raw_count"]
    severity = [e for e in rows if e["kind"] in EMERGENCIES]
    head = director["parts"].index("Head")
    probe = freeze_probe(frames["bodies"][:, :, head], motion["bodies"][0, :, head], sight)
    strict = touching["consistent"] and touching["collision_free"] and not startles
    return dict(contacts=touching, safety_gate_passed=strict, startle_attribution=signals,
                startle_count=startles, social_startle_penalty=startles, proximity=interaction,
                startles_per_minute=startles*60./(stamps[-1]-stamps[0]), route=patrol, revisit=revisit_checks,
                counts=dict(counts), emergencies=len(severity),
                visible_emergencies=sum(e["first_visible_s"] is not None for e in severity),
                reports=alarms(rows, reports, stamps[-1]), phase=phase, freeze_probe=probe,
                observations=int((sight["stamp_ns"] >= 0).sum()), unexposed_ticks=int((sight["stamp_ns"] < 0).sum()),
                notes="严格安全达标要求接触账相符、零非地面碰撞且零惊扰。归责独立展示。相位扫查只作对照，冻结场次不能用来评估智能体。")


def _export(out, rows, checks, questions, sight, schema):
    from jsonschema import Draft202012Validator

    validator = Draft202012Validator(load_json(schema))
    with (out / "events.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            validate_event(row, validator)
            if (row["physical_onset_s"] != row["physical_effect_s"]
                    or row["first_unoccluded_visible_s"] != row["first_visible_s"]
                    or row["end_s"] < row["physical_onset_s"]
                    or row["first_visible_s"] is not None and row["first_visible_s"] > row["end_s"] + 1e-9):
                raise ValueError("物理生效、动作结束与可见时刻不相容")
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
    np.savez_compressed(out / "sightings.npz", **sight)
    atomic_write_json(out / "scorecard.json", checks, ensure_ascii=False, indent=2, allow_nan=False)
    atomic_write_json(out / "qa.json", questions, ensure_ascii=False, indent=2, allow_nan=False)
    atomic_write_json(out / "questions.json", prompts(questions), ensure_ascii=False, indent=2)


def review(run: Path, reports: Path | None = None, answers: Path | None = None):
    """原生模式只读采集和报警。评分输出不能覆盖运行数据、历史评分或智能体收件箱。"""
    root = data_root()
    check_volume(root, 32*1024**2)
    run = run.resolve()
    runs = root / "runs/street-game-simulation"
    run.relative_to(runs)
    p = run / "private"
    if p.resolve() != p:
        raise ValueError("评分根目录不能重定向到外部目录")
    meta, plan, director, audit, frames, motion, idx = _inputs(run)
    bank = (root / plan["bank"]).resolve()
    bank.relative_to(runs)
    schema = project_root() / "configs/simulation/street/living_event.schema.json"
    out = p / "score"
    if out.exists():
        out = p / datetime.now(timezone.utc).strftime("score-%Y%m%dT%H%M%S.%fZ")
    out.mkdir(mode=0o700)
    print(out, flush=True)
    source = ("contacts.jsonl", "events.jsonl", "motion_samples.npz", "frames.npz", "prop_surfaces.npz",
              "plan.json", "director.json", "facts.json", "episode.json")
    receipt = dict(status="incomplete", source_commit=meta["commit"], commit=git("rev-parse", "HEAD"),
                   branch=git("branch", "--show-current"), changes=git("status", "--porcelain", "-uall"),
                   source_bag=run.name+"/sensors", files=audit["files"], calibration=meta["calibration"],
                   inputs={name: sha256_file(p/name) for name in source}, config=plan["inputs"],
                   schema_sha256=sha256_file(schema), backup=None, report="experiments/street-game-simulation/LIVING.md",
                   ground_truth=run.name+"/private/", frames="舞台世界右手米制，竖直轴向上",
                   clock="仿真秒，已完成的物理步为二百赫兹，相机以原始曝光头时戳为准。",
                   reproduce=["python3", "-B", "scripts/score_living_crowd.py", str(run)])
    if reports is not None:
        receipt["reproduce"].extend(["--reports", str(reports.resolve())])
        receipt["reports_sha256"] = sha256_file(reports)
    if answers is not None:
        receipt["reproduce"].extend(["--answers", str(answers.resolve())])
        receipt["answers_sha256"] = sha256_file(answers)
    atomic_write_json(out / "manifest.json", receipt, ensure_ascii=False)
    layout = load_json(run / "config" / plan["layout"])
    geometry, surfaces = read_geometry(bank, director)
    sight, depth = review_depth(run, frames, motion, director, surfaces)
    phase = dict(depth=depth, lidar=review_lidar(run, motion, director, surfaces))
    box = next((j for j, prop in enumerate(director["props"]) if prop["kind"] == "box"), None)
    with np.load(p / "prop_surfaces.npz", allow_pickle=False) as prop_surfaces:
        box_surface = None if box is None else prop_surfaces[str(box)]
    ledger = Ledger(motion, frames, director, layout, sight, plan["stage"], box_surface)
    commands = list(source_rows(p / "events.jsonl"))
    rows = ledger.events(commands)
    checks = _summarize(run, motion, frames, idx, layout, director, sight, geometry, rows, commands, phase,
                        load_json(reports) if reports is not None else None)
    checks.update(episode=plan["episode"], unconfirmed=ledger.unconfirmed)
    questions = sheet(rows, director["signs"], sight, checks["revisit"], motion, director)
    if answers is not None:
        checks["qa_scoring"] = grade(questions, load_json(answers))
    _export(out, rows, checks, questions, sight, schema)
    receipt.update(status="reviewed" if checks["freeze_probe"]["evidence"] != "frozen" else "invalid_frozen",
                   physical_steps=len(motion["times"]), depth_frames=checks["observations"], rows=len(rows),
                   outputs={v.name: sha256_file(v) for v in out.iterdir() if v.name != "manifest.json"})
    atomic_write_json(out / "manifest.json", receipt, ensure_ascii=False, indent=2, allow_nan=False)
    return checks
