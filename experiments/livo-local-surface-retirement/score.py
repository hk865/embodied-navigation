"""复核原树与整叶清退的旧口径，审计同一分母上的局部撤销及重算。"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from embodied_navigation.localization_mapping.probability_map.revision import audit_event
from map_io import digest, load_scans, replay, write_table
from map_score import compare, eligible, temporal

ARMS = ("ref", "B1", "mask", "refit")
ZONES = ("stairs", "corridor", "room", "lobby")


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def control(out):
    if os.statvfs(out).f_bavail * os.statvfs(out).f_frsize < 100 * 2**30:
        raise OSError("低于数据盘停止线")
    if sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) >= 384 * 2**20:
        raise OSError("达到分支预算")


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"输入摘要不同 {path.name}")


def arm_run(out, zone, series, arm, data, times, depth, vectors, frozen, tables, events):
    control(out)
    dest = out / zone / series / arm
    start = perf_counter()
    pred, log = replay(out/"map/map_tree", dest, ARMS.index(arm), data["origin"], data["directions"],
                       times, depth, vectors)
    wall = perf_counter() - start
    old_run = frozen[zone, series]
    if log["payload_sha256"] != old_run["payload_sha256"]:
        raise ValueError("与历史回放输入不同")
    cost = np.genfromtxt(dest/"cost.csv", delimiter=",", names=True, ndmin=1)
    events_list = rows(dest/"planes.csv")
    source = rows(dest/"sources.csv")
    if len(events_list) != log["retired"] or len(source) != sum(int(x["count"]) for x in events_list):
        raise ValueError("撤面和来源条数不守恒")
    if len({(x["source_frame"], x["slot"]) for x in source}) != len(source):
        raise ValueError("重复投入同一来源")
    for x in source:
        f, k, i = int(x["frame"])-1, int(x["source_frame"])-1, int(x["slot"])
        if not (0 <= k < f < len(times)-1 and times[f] - times[k] <= 2.
                and 0 < depth[k, i] < np.inf):
            raise ValueError("无真实历史输入")
    for event in events_list:
        f = int(event["frame"])
        events.write(json.dumps(audit_event(f"{zone}/{series}/{arm}", "retire", f,
                                            dict(plane=int(event["id"]), fit=int(event["fit"])), f-1, f,
                                            kept=int(event["kept"]), sources=int(event["count"]),
                                            refitted=int(event["refit"])))+"\n")
    row = dict(zone=zone, series=series, arm=arm, **log, sources=len(source), wall_s=wall,
               kept_events=sum(int(x["kept"]) > 0 for x in events_list),
               immediate_root_fit=sum(int(x["refit"]) for x in events_list),
               expired=int(cost["expired"].sum()), live=int(cost["patches"][-1]),
               maintenance_p95_ms=np.percentile(cost["ms"], 95), peak_mib=cost["rss_kib"].max()/1024)
    tables["runs"].append(row)
    print(zone, series, arm, log["retired"], len(source), f"{wall:.2f}s", flush=True)
    return pred, log["first_retired"]


def forensic(zone, out, data, clear, old, dynamic, static, tables):
    """对全部新增空洞复核末态路由和历次撤面是否能解释该方向。"""
    folder = out/zone/"dynamic"/"B1"
    detail = {int(x["slot"]): x for x in rows(folder/"missing.csv")}
    removed = np.genfromtxt(folder/"planes.csv", names=True, delimiter=",", ndmin=1)
    xyz, normal, box = (np.column_stack([removed[p+a] for a in "xyz"]) for p in ("", "n", "b"))
    bg = data["static"]
    slots = np.flatnonzero(clear & np.isfinite(dynamic["ref"]) & ~np.isfinite(dynamic["B1"]))
    for i in slots:
        trace = detail[i]
        k = int(trace["frame"])-1
        origin, ray = data["origin"], data["directions"][i]
        end = origin + data["ranges"][k, i] * data["dirs_by_frame"][k, i].astype(float)
        inside = np.max(np.abs(end - box), axis=1) <= removed["half"]
        # 每个撤面按自身几何复核。多面相交不等于该面当时在最前层。
        den = normal @ ray
        t = np.divide(np.sum((xyz-origin) * normal, axis=1), den,
                      out=np.full_like(den, np.nan), where=np.abs(den) >= 1e-10)
        hit = origin + t[:, None] * ray
        valid = ((.4 <= t) & (t <= 8.) &
                 (np.max(np.abs(hit-box), axis=1) <= removed["half"]+1e-6) &
                 (np.linalg.norm(hit-xyz, axis=1) <= 3.*removed["radius"]))
        where = np.flatnonzero(valid & (np.abs(t-dynamic["ref"][i]) <= 1e-4))
        before = dynamic["B1_before"][i]
        tables["holes"].append(dict(zone=zone, **trace, bg=bg[i], old=old[i],
                                    **{a: dynamic[a][i] for a in ARMS}, static_ref=static["ref"][i],
                                    train_bg=int(abs(float(trace["range"])-bg[i]) <= .1),
                                    actual_ray_bg=int(abs(float(trace["actual_ray"])-bg[i]) <= .1),
                                    before=before, before_bg=int(abs(before-bg[i]) <= .1),
                                    endpoint_in_retired=int(inside.any()),
                                    removed_background=int(np.any(valid & (np.abs(t-bg[i]) <= .1))),
                                    removed_ref=int(len(where) > 0),
                                    first_removal=int(removed["frame"][where[0]]) if len(where) else -1,
                                    retired_id=int(removed["id"][where[0]]) if len(where) else -1))


def process(zone, office, out, frozen, tables, events):
    data = load_scans(office/"scans"/(zone+".npz"))
    bg = data["static"]
    clear, never, plain, last, old, first, seen, audit = eligible(data)
    tables["selection"].append(dict(zone=zone, **audit))
    absent = np.full_like(old, np.nan)
    result = {}
    for series, times, depth, vectors, groups in (
        ("dynamic", data["stamp"], data["ranges"], data["dirs_by_frame"],
         (("clear", clear, old), ("unaffected", never, absent))),
        ("static", data["static_stamp"], data["static_ranges"], data["static_dirs"],
         (("static", plain, absent),)),
    ):
        final = result[series] = {}
        for arm in ARMS:
            pred, stop = arm_run(out, zone, series, arm, data, times, depth, vectors, frozen, tables, events)
            final[arm] = pred[-1].copy()
            if arm == "ref":
                ref = pred
            else:
                prefix = len(pred) if stop < 0 else stop
                np.testing.assert_array_equal(pred[:prefix], ref[:prefix])
            if series == "dynamic":
                if arm == "B1":
                    first_hit = np.argmax(data["person"] == 1, axis=0)
                    final["B1_before"] = np.where(first_hit > 0, pred[first_hit-1, np.arange(len(bg))], np.nan)
                _, delay = temporal(zone, [ref, pred], bg, old, times, clear, seen, first)
                tables["delay"].append({**delay[-1], "arm": arm})
            for group, mask, person in groups:
                row = compare([final["ref"], final[arm]], bg, person, mask)
                tables["summary"].append(dict(zone=zone, group=group, arm=arm,
                                               **{k.removeprefix("B1_"): v for k, v in row.items()
                                                   if not k.startswith("ref_")},
                                               coverage_pct=100*(1-row["B1_miss"]/row["n"]),
                                               delta_pp=100*(row["ref_miss"]-row["B1_miss"])/row["n"]))
        if series == "dynamic":
            with np.load(office/"map"/zone/"final.npz") as previous:
                np.testing.assert_array_equal(np.flatnonzero(clear), previous["slots"])
                for a in ("ref", "B1"):
                    np.testing.assert_array_equal(final[a][clear], previous[a])
        for group, mask, person in groups:
            expected = next(t for t in rows(office/"map/summary.csv") if t["zone"] == zone and t["group"] == group)
            for key, value in compare([final["ref"], final["B1"]], bg, person, mask).items():
                if int(expected[key]) != value:
                    raise ValueError(f"旧口径不等价 {zone} {group} {key}")
        np.savez_compressed(out/zone/series/"final.npz", **final)
    forensic(zone, out, data, clear, old, result["dynamic"], result["static"], tables)


def main(office, base, out):
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    meta = json.loads((office/"map/manifest.json").read_text())
    for file, sha in meta["input_sha256"].items():
        verify(office/file, sha)
    for file, sha in meta["build_sha256"].items():
        verify(base/"frozen/maintenance"/file, sha)
    for file in ("summary.csv", "runs.csv", *(f"{z}/final.npz" for z in ZONES)):
        verify(office/"map"/file, meta["output_sha256"][file])
    frozen = {(a["zone"], a["series"]): a for a in rows(office/"map/runs.csv") if a["arm"] == "ref"}
    tables = {key: [] for key in ("selection", "runs", "summary", "holes", "delay")}
    with (out/"events.jsonl").open("x") as events:
        for zone in ZONES:
            process(zone, office, out, frozen, tables, events)
    if len(tables["holes"]) != 136:
        raise ValueError("新增空洞清单不完整")
    for k, table in tables.items():
        write_table(out/(k+".csv"), table)
    control(out)
    cpus = sorted(os.sched_getaffinity(0))
    command = "taskset -c " + ",".join(map(str, cpus)) + ' bash experiments/livo-local-surface-retirement/run.sh "$out"'
    receipt = dict(branch=git("branch", "--show-current"), commit=git("rev-parse", "HEAD"),
                   status=git("status", "--porcelain"), diff=git("diff", "HEAD"), command=command,
                   cpus=cpus, base=str(base), office=str(office), build_sha256=meta["build_sha256"],
                   input_sha256=meta["input_sha256"], parent_manifest_sha256=digest(office/"map/manifest.json"),
                   config="map_driver.hpp, local_retirement.hpp, map_score.py，固定世界原点，外参为单位变换",
                   truth="整扫留出，静态段中位测距及身份仅评分，代表方向仅渲染。无独立位姿解算。",
                   coordinates="世界坐标轴，米、秒。扫号从 1 起，槽号从 0 起，按扫提交一次。",
                   outputs={str(p.relative_to(out)): digest(p) for p in out.rglob("*") if p.is_file()
                            and "qa" not in p.parts and p.suffix != ".log"},
                   report="experiments/livo-local-surface-retirement/REPORT.md", complete=True, backup=None)
    (out/"manifest.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
