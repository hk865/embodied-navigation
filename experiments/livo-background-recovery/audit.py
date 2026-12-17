"""核验各帧真实清退、可回填来源、成面与失效事件，独立比对清退分支。"""

import argparse
import csv
import io
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import (
    atomic_write_json, atomic_write_text, load_json, sha256_file,
)


def rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def totals(items, key):
    return sum(int(item[key]) for item in items)


def compare(base, control):
    """跨库比对清退结果，只排除易变的用时。"""
    result = {}
    for name in ("windows.csv", "image_updates.csv", "aft_mapped_to_init.tum",
                 "post_vio_odometry.tum", "planes.bin", "retired.csv"):
        result[name] = sha256_file(base / name) == sha256_file(control / name)
    def without_time(folder):
        return [{k: v for k, v in r.items() if k != "ms"} for r in rows(folder / "retirement.csv")]
    result["retirement_without_time"] = without_time(base) == without_time(control)
    return result


def inspect(folder, mode):
    log = rows(folder / "maintenance.csv")
    retirement = rows(folder / "retirement.csv")
    retired = rows(folder / "retired.csv")
    events = rows(folder / "background.csv")
    checkpoints = rows(folder / "probes.csv")
    stamps = np.loadtxt(folder / "aft_mapped_to_init.tum", usecols=0)
    if len(log) != len(stamps) or len(log) != len(retirement):
        raise ValueError(f"清退与首发缺帧 {folder}")
    for i, (frame, other) in enumerate(zip(log, retirement)):
        if (int(frame["frame"]) != i+1 or int(frame["mode"]) != mode
                or int(other["mode"]) != min(mode, 1)
                or abs(stamps[i]-float(frame["stamp"])) > 1e-6
                or any(frame[k] != other[k] for k in ("frame", "stamp", "retired"))):
            raise ValueError(f"帧或模式不一致 {folder} {i}")
    def key(event):
        return event["frame"], event["id"]
    if ([key(e) for e in events] != [key(e) for e in retired]
            or len(retired) != totals(log, "retired")
            or len(checkpoints) != totals(log, "active")):
        raise ValueError(f"清退或跟踪记录不完整 {folder}")
    history = defaultdict(list)
    for record in checkpoints:
        history[key(record)].append((float(record["dt"]), int(record["plane"])))
    eligible = immediate = current = rebuilt = relapse = last_ok = censored = 0
    layers = [0, 0, 0]
    too_few = same_scan = cleared = 0
    # 以实际新面号和清退帧关联首次再失效。仅凭位置邻近无法确认是同一面。
    reset = {(int(r["frame"]), int(r["id"])) for r in retired}
    for event, old in zip(events, retired):
        age = float(event["stamp"]) - float(event["latest"])
        n, count = int(event["frames"]), int(event["candidates"])
        expected = min(count, 24) if mode == 2 and n >= 2 else 0
        if ((n and not 0 < age <= 2.) or n > count or int(event["replayed"]) != expected
                or int(old["passes"]) < 3 or float(old["delay_s"]) < .2):
            raise ValueError(f"清退或回填历史范围不符 {event}")
        has_fit = int(event["plane"]) >= 0
        if has_fit and expected < 6:
            raise ValueError(f"成面点数不足 {event}")
        if n < 2:
            continue
        eligible += 1
        layers[int(old["layer"])] += 1
        immediate += has_fit
        too_few += count < 6
        i = int(event["frame"]) - 1
        end = np.searchsorted(stamps, stamps[i]+1., side="right")
        probes = history.pop(key(event))
        if len(probes) != end-i or not np.allclose(
                [p[0] for p in probes], stamps[i:end]-stamps[i], rtol=0, atol=1e-6):
            raise ValueError(f"重建跟踪不完整 {event}")
        states = [has_fit] + [p[1] >= 0 for p in probes]
        current += states[1]
        rebuilt += any(states)
        planes = [int(event["plane"])] + [p[1] for p in probes]
        for j, (a, b) in enumerate(zip(planes, planes[1:])):
            if a >= 0 and b < 0:
                relapse += 1
                same_scan += j == 0
                cleared += j > 0 and (i + 1 + j, a) in reset
                break
        last_ok += states[-1]
        censored += int(stamps[-1]-stamps[i] < 1.)
    if (history or eligible != totals(log, "eligible") or immediate != totals(log, "formed")
            or totals(log, "replayed") != totals(events, "replayed")):
        raise ValueError(f"维护统计与明细不符 {folder}")
    timing = load_json(folder / "receipt.json")
    return dict(
        frames=len(stamps), retired=len(retired), frozen=totals(retired, "frozen"),
        any_candidate=sum(int(e["frames"]) > 0 for e in events), eligible=eligible,
        root=layers[0], child=layers[1], leaf=layers[2], replayed=totals(log, "replayed"),
        immediate=immediate, after_current=current, ever=rebuilt, relapse=relapse,
        last_ok=last_ok, censored=censored, under_six=too_few,
        lost_same_scan=same_scan, lost_to_retirement=cleared,
        p95_maintenance_ms=float(np.percentile([float(e["ms"]) for e in log], 95)),
        p95_lio_ms=timing["timing_ms"]["2"][1], peak_mib=timing["peak_child_kib"]/1024,
        elapsed_s=timing["elapsed_s"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--retirement", type=Path, help="清退分支同批次路径")
    args = parser.parse_args()
    out = args.out
    report = dict(
        branch="exp/livo-background-recovery", commit=(out / "replay.sha").read_text().strip(),
        worktree=(out / "replay.diff").read_text(),
        audit_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        entry="experiments/livo-background-recovery/REPORT.md",
        data="cache/slam_baselines/M3DGR_<seq>/{sensors_livo_10hz_mcap,gt.tum}",
        time="ROS 消息时间，camera_init，独立参考仅位置，无尺度 SE(3) 对齐",
        frozen="base/frozen/maintenance、{O,S}/matrix/<seq>/<arm>/{frontend.yaml,camera.yaml,receipt.json}",
        prior="runs/livo-plane-joint/20261217-paired，S 使用 masks/<seq>-S.bin",
        holdout="runs/livo-replay-evidence/20261216-sensors 和 runs/livo-joint-frontend/20261216-closed-loop/depth",
        backup="本地 Git 与数据卷，无额外备份", results={}, checks={})
    summary = []
    for group in ("O", "S"):
        for seq in ("Dynamic01", "Dynamic03"):
            base = out / group / "matrix" / seq
            score = out / group / "evaluation" / (seq+".json")
            name = f"{group}/{seq}"
            report["results"][name] = dict(path=str(score.relative_to(out)), sha256=sha256_file(score))
            for mode, arm in enumerate(("ref", "C1", "C2")):
                summary.append(dict(group=group, sequence=seq, arm=arm, **inspect(base / arm, mode)))
            if args.retirement:
                control = args.retirement / group / "matrix" / seq / "B1"
                report["checks"][name] = compare(base / "C1", control)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, list(summary[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary)
    atomic_write_text(out / "mechanism.csv", stream.getvalue())
    report.update(mechanism=sha256_file(out / "mechanism.csv"), status="complete")
    atomic_write_json(out / "manifest.json", report, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
