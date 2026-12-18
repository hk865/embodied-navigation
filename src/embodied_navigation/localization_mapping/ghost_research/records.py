"""仅在回放完成后读取逐帧历史状态和退役事件。"""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


def event_clocks(folder, images):
    """激光维护可能比最后一次图像多一次。两类日志都要回查真实首发时间。"""
    stamps = np.atleast_1d(np.loadtxt(folder/"laser.csv", usecols=0, delimiter=",", skiprows=1))
    pub = np.atleast_1d(np.loadtxt(folder/"aft_mapped_to_init.tum", usecols=0))
    if (len(stamps) != len(pub) or not np.allclose(stamps, pub, rtol=0, atol=2e-6)
            or np.any(np.diff(stamps) <= 0) or not np.array_equal(stamps[:len(images)], images)):
        raise ValueError("inconsistent LiDAR / image prefix")
    return stamps[len(images):]


def reconcile(rows, data, field, tail):
    """尾激光不能遮掩此前任何一次事件缺失。"""
    count = Counter(float(row["time"]) for row in rows)
    for t, n in zip(data["time"], data[field]):
        if count.pop(t, 0) != n:
            raise ValueError(f"event mismatch {field} at {t}")
    if count.keys()-set(tail):
        raise ValueError(f"unknown event time {field}")
    return sum(count.values())


def read_events(folder, n, data=None, tail=()):
    """只统计有真实前序观测的持续时间，未记录命中不赋予虚假时戳。"""
    with (folder/"ghost_events.csv").open() as f:
        entries = list(csv.DictReader(f))
    if data is not None:
        n += reconcile(entries, data, "retired", tail)
    if n != len(entries):
        raise ValueError("incomplete event stream")
    if not entries:
        return {}
    if len({r["id"] for r in entries}) != n:
        raise ValueError("duplicate retired ID")

    def field(k):
        return np.array([float(r[k]) for r in entries])
    time, first, last = map(field, ("time","first_free","last_hit"))
    age = time-first
    known = last >= 0.
    if np.any(age < .55) or np.any(first[known] <= last[known]) or np.any(field("votes") < 3):
        raise ValueError("invalid time order")
    if np.any(field("margin") < .30):
        raise ValueError("unregistered margin")
    size = 2*field("half")
    extrapolated = field("view_change") < .05236
    result = dict(events=n, free_age_s=np.median(age), free_p95_s=np.percentile(age,95),
                  last_known=int(known.sum()), box_m3=(size**3).sum(), face_m2=(size**2).sum(),
                  disc_m2=(np.pi*field("radius")**2).sum(), moving_exempt=int(extrapolated.sum()),
                  exempt_without_hit=int((extrapolated & ~known).sum()),
                  above_margin=int((field("margin") > .30).sum()))
    if known.any():
        result["last_hit_age_s"] = np.median((time-last)[known])
    return result


def peak(path):
    for line in path.read_text().splitlines():
        if "Maximum resident set size (kbytes)" in line:
            return float(line.rsplit(":",1)[1])/1024.
    raise ValueError("expected LC_ALL=C time -v")


def journal(folder):
    """回放只提供候选次数和逻辑失效，不能把候选计数解释成独立视觉地标数。"""
    record = json.loads((folder/"receipt.json").read_text())
    if not record["complete"] or record["config"]["seconds"]:
        raise ValueError("requires complete run")
    n = record["post_vio_odometry"]["n"]
    out = dict(frames=n, vio=record["applied"], run_s=record["elapsed_s"],
               library=record["library"], workers=record["config"]["maintenance_workers"])
    if (folder/"lineage.csv").exists():
        data=np.atleast_1d(np.genfromtxt(folder/"lineage.csv", names=True, delimiter=","))
        if len(data)!=n:
            raise ValueError("lineage frame count")
        for k in data.dtype.names[1:]:
            out[k]=int(data[k].sum())
    if not (folder/"ghost.csv").exists():
        if record["config"]["maintenance"]!="off":
            raise ValueError("missing maintenance trace")
        return out
    data = np.atleast_1d(np.genfromtxt(folder/"ghost.csv", names=True, delimiter=","))
    if len(data) != n:
        raise ValueError("maintenance frame count")
    for k in ("probed","free","supported","occluded","backed","retired","recovered",
              "rebuilt","same","paused","softened","visual_old","visual_new","frozen",
              "weak","common","veto","view_candidates","view_confirmed","outside","repeated"):
        if k in data.dtype.names:
            out[k]=int(data[k].sum())
    for k in ("active","held_ids","bit_bytes","places","largest"):
        if k in data.dtype.names:
            out["max_"+k]=int(data[k].max())
    tail = event_clocks(folder, data["time"])
    out["tail_scans"] = len(tail)
    if out.get("repeated", 0) or (folder/"ghost_reappeared.csv").exists():
        with (folder/"ghost_reappeared.csv").open() as f:
            rows=list(csv.DictReader(f))
        out["repeated_visual_interval"] = out["repeated"]
        out["repeated_tail"] = reconcile(rows, data, "repeated", tail)
        out["repeated"] += out["repeated_tail"]
        if len(rows)!=out["repeated"]:
            raise ValueError("missing recurrence")
        out["repeated_ids"]=len({r["id"] for r in rows})
    active=data["query_ms"]>0.
    out["sweeps"]=int(active.sum())
    total=data["query_ms"]+data["graph_ms"]
    out.update(per_frame_ms=total.mean(), sweep_ms=np.median(total[active]),
               sweep_p95_ms=np.percentile(total[active],95),
               median_anchors=np.median(data["anchors"][active]),
               query_ms=np.median(data["query_ms"][active]),
               graph_ms=np.median(data["graph_ms"][active]))
    out.update(read_events(folder, out["retired"], data, tail))
    out["retired_visual_interval"] = out["retired"]
    out["retired"] = out.get("events", 0)
    out["retired_tail"] = out["retired"]-out["retired_visual_interval"]
    return out


def batches(root):
    for receipt in sorted(Path(root).glob("*/*/*/receipt.json")):
        folder=receipt.parent
        if not (folder/"laser.csv").is_file():
            continue
        run=folder.parents[1].name
        if run.startswith(("dev-","dev2-","support-","line-","reserve-","channels-")):
            yield folder


def deferred_outcomes(requests, events):
    """按树 ID 追踪跨多个缓存周期的撤面，另报同一穿空轮次的撤面。"""
    held = [r for r in requests if r["deferred"] == "1"]
    first = {}
    episodes = set()
    for row in held:
        key = row["id"]
        if key not in first or float(row["time"]) < first[key]:
            first[key] = float(row["time"])
        episodes.add((key, row["version"], row["first_free"]))
    later = set()
    same = set()
    for row in events:
        key = row["id"]
        if key in first and float(row["time"]) > first[key]:
            later.add(key)
            episode = key, row["version"], row["first_free"]
            if episode in episodes:
                same.add(episode)
    return dict(held=len(held), held_ids=len(first), late_removed_ids=len(later),
                held_episodes=len(episodes), same_episode_removed=len(same))
