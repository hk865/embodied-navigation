"""只对八段都已冻结的掩码评分，按原始点序剔除未知和时序疑点。"""

from collections import Counter
from pathlib import Path
import argparse
import subprocess
import sys

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.backend.baseline_benchmark import write_flat_csv
from infer import trajectory as load_trajectory, SWEEP_NS
from revisit import Revisit
from dataset import with_labels
from trajectory import Course

ARMS = ("seed", "connected", "moving")
ZONES = ("corridor", "lobby", "room", "stairs")
NAMES = [f"{z}-{s}" for z in ZONES for s in ("static", "walk")]


def annotate(mark, uncertain, offset):
    """切片从全序列索引映到本扫，不能用去掉初始圈后的偏移。"""
    begin, stop = np.searchsorted(uncertain, [offset, offset + len(mark)])
    mark[uncertain[begin:stop] - offset] = -2


def event_group(times, duration):
    """沿用原移动试验对出场时序的两渲染步容差。"""
    phase = np.zeros(len(times), dtype=np.int8)
    pad = 2 / 60
    for i, t in enumerate((3.65, 8.15), 1):
        phase[(times >= t-pad) & (times <= t+duration+pad)] = i
    return phase, (times > 3.65+duration+pad) & (times < 8.15-pad)


def frame_scores(name, frame, region, idx, t, y, masks, code, release):
    person = idx & (y == 1)
    static = idx & (y == 0)
    n = int(person.sum())
    first = int(t[person].min()) if n else None
    for arm, pred in zip(ARMS, masks):
        tp = int((pred & person).sum())
        fp = int((pred & static).sum())
        detected = tp >= 4 and tp >= 0.1*n
        main = None
        if arm == "moving" and detected:
            main = int(np.bincount(code[person & pred]).argmax())
        yield dict(sequence=name, frame=frame, phase=region, arm=arm, first_ns=first,
                   release_ns=release, n=n, static=int(static.sum()), tp=tp, fp=fp,
                   excluded=int((idx & (y < 0) & pred).sum()), detected=int(detected), main=main)


def aggregate(rows, **key):
    sample = [r for r in rows if all(r[k] == v for k, v in key.items())]
    counts = {k: sum(r[k] for r in sample) for k in ("n", "static", "tp", "fp", "excluded", "detected")}
    tp, fp, n = counts["tp"], counts["fp"], counts["n"]
    return dict(**key, **counts, precision=tp/(tp+fp) if tp+fp else None, recall=tp/n if n else None,
                f1=2*tp/(tp+fp+n) if n else None, fp_ppm=fp*1e6/counts["static"] if counts["static"] else None,
                scans=len(sample), false_scans=sum(r["fp"] >= 4 for r in sample))


def detection(rows, **key):
    part = [r for r in rows if all(r[k] == v for k, v in key.items())]
    seen = [r for r in part if r["n"]]
    hits = [r for r in part if r["detected"]]
    first = seen[0]["first_ns"] if seen else None
    delay = (hits[0]["release_ns"]-first)/1e6 if hits else None
    adjacent = [(x, y) for x, y in zip(hits, hits[1:]) if y["frame"] == x["frame"]+1]
    changes = sum(x["main"] != y["main"] for x, y in adjacent)
    return dict(**key, first_ns=first, visible=len(seen), detected=len(hits), delay_ms=delay,
                adjacent=len(adjacent), id_changes=changes if key["arm"] == "moving" else None,
                gaps=max(0, len(hits)-1-len(adjacent)))


def score_sequence(src, dst, name):
    inp = src / "input" / name
    trace = load_json(dst / "events.json")
    events = {e["frame"]: e for e in trace}
    meta = load_json(dst / "inference.json")
    with np.load(dst / "masks.npz") as data:
        seeds, codes = data["seed"], data["code"]
    ann = src / "annotations" / f"{name}-uncertain.txt"
    uncertain = np.array(ann.read_text().split(), dtype=np.int64)
    zone, kind = name.split("-")
    repeat = None
    if kind == "walk":
        course = Course(zone)
        duration = np.linalg.norm(course.left-course.right) / 1.08
        repeat = Revisit(load_trajectory(inp / "truth.tum"))
    offset = used = raw = bad = unknown = missing = 0
    rows = []
    reasons = Counter()
    expansion = Counter()
    for frame, (stamp, cloud, mark) in enumerate(with_labels(inp)):
        raw += int((mark == 1).sum())
        unknown += int((mark < 0).sum())
        annotate(mark, uncertain, offset)
        bad += int((mark == -2).sum())
        first, offset = offset, offset + len(mark)
        if frame not in events:
            missing += int((mark == 1).sum())
            continue
        event = events[frame]
        stat = event["metrics"]
        release = stat["release_ns"]
        if (event["source"] != dict(begin=first, stop=offset) or stat["head_ns"] != stamp or
                not stat["last_ray_ns"] < stamp+SWEEP_NS <= stat["pose_ns"] < release == stamp+2*SWEEP_NS):
            raise ValueError(f"来源或发布边界错误 {name} {frame}")
        ns = stamp + cloud["ns"].astype(np.int64)
        y = mark
        sl = slice(used, used+len(mark))
        used = sl.stop
        code = codes[sl]
        masks = [seeds[sl], code != 0, code > 0]
        for action, mask in (("lost", masks[0] & ~masks[1]), ("added", masks[1] & ~masks[0])):
            expansion[action + "_person"] += int((mask & (y == 1)).sum())
            expansion[action + "_static"] += int((mask & (y == 0)).sum())
        for c in stat["clusters"]:
            reason = c["reason"]
            selected = np.abs(code) == int(c["instance"].split("_")[1])
            if selected.sum() != c["points"]:
                raise ValueError(f"实例点数错位 {name} {frame}")
            reasons[reason, "tp"] += int((selected & (y == 1)).sum())
            reasons[reason, "fp"] += int((selected & (y == 0)).sum())
        groups = {"all": np.ones(len(y), dtype=bool)}
        if repeat is not None:
            t = ns / 1e9
            phase, gap = event_group(t, duration)
            if np.any((phase == 0) & (y == 1)):
                raise ValueError("人标签时序与原有疑点清单不一致")
            repeat.update(t, cloud["xyz"], phase, y, gap, masks)
            groups.update((label, phase == i) for i, label in enumerate(("other", "first", "second")))
        for region, idx in groups.items():
            if idx.any():
                rows.extend(frame_scores(name, frame, region, idx, ns, y, masks, code, release))
    if (used != len(codes) or used != len(seeds) or offset != meta["total"] or len(events) != len(trace)
            or bad != len(uncertain) or used != meta["accepted_points"]):
        raise ValueError(f"掩码和原始点流未对齐 {name}")
    audits = dict(sequence=name, scans=frame+1, used_scans=len(events), total=offset, used=used,
                  raw=raw, bad=bad, unknown=unknown, missing_positive=missing, peak_kib=meta["peak_kib"], **expansion)
    rejects = [dict(sequence=name, reason=r, person=reasons[r, "tp"], static=reasons[r, "fp"])
               for r in sorted(set(x[0] for x in reasons))]
    timings = [[e["metrics"][k] for k in ("filter_ms", "track_ms")] for e in trace]
    return rows, audits, rejects, repeat.summary(name) if repeat else None, timings


def costs(sequence, pairs):
    x = np.asarray(pairs)
    out = dict(sequence=sequence)
    for key, arr in zip(("shared", "extra", "total"), (x[:, 0], x[:, 1], x.sum(axis=1))):
        out[key+"_p50"], out[key+"_p95"] = np.percentile(arr, (50, 95))
    out["over_100_ms"] = int((x.sum(axis=1) > 100).sum())
    return out


def verify(src, out):
    """对照既有收据，检查八段预测输入和独立评分材料。"""
    expected = load_json(src / "manifest.json")["sha256"]
    refs = {}
    for name in NAMES:
        record = load_json(out / name / "inference.json")
        if record["infer_sha256"] != sha256_file(Path(__file__).with_name("infer.py")):
            raise ValueError("预测程序版本不一致")
        refs.update(record["source_sha256"])
        for f in (f"input/{name}/person.i8", f"annotations/{name}-uncertain.txt", f"input/{name}/truth.tum"):
            refs[f] = sha256_file(src / f)
    if any(expected[k] != digest or sha256_file(src / k) != digest for k, digest in refs.items()):
        raise ValueError("输入与原有收据不一致")
    return refs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    src, out = args.source, args.out
    refs = verify(src, out)
    frames, audits, reasons, revisit, perf, times = [], [], [], [], [], []
    for name in NAMES:
        rows, audit, reject, again, elapsed = score_sequence(src, out / name, name)
        frames.extend(rows)
        audits.append(audit)
        reasons.extend(reject)
        if again:
            revisit.append(again)
        perf.append(costs(name, elapsed))
        times.extend(elapsed)
    perf.append(costs("all", times))
    summary = [aggregate(frames, sequence=n, phase=r, arm=a) for n in NAMES
               for r in (("all", "first", "second", "other") if n.endswith("walk") else ("all",)) for a in ARMS]
    for suffix in ("walk", "static", "all"):
        rows = [f for f in frames if f["sequence"].endswith(suffix) or suffix == "all"]
        for r in (("all", "first", "second", "other") if suffix == "walk" else ("all",)):
            for a in ARMS:
                summary.append(dict(sequence=suffix, **aggregate(rows, phase=r, arm=a)))
    events = [detection(frames, sequence=n, phase=r, arm=a) for n in NAMES if n.endswith("walk")
              for r in ("first", "second") for a in ARMS]
    dst = out / "score"
    dst.mkdir()
    for file, data in (("frames", frames), ("summary", summary), ("revisit", revisit), ("coverage", audits),
                       ("detections", events), ("timing", perf), ("reasons", reasons)):
        write_flat_csv(dst / (file+".csv"), data)
    atomic_write_json(dst / "inputs.json", refs, indent=2)
    atomic_write_json(dst / "score.json", dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                      text=True).strip(), status=subprocess.check_output(["git", "status", "--short"], text=True),
                      command=sys.argv[0], results=sorted(x.name for x in dst.glob("*.csv"))), indent=2)


if __name__ == "__main__":
    main()
