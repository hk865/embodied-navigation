"""固定修订事件的前端与地图评分。运行完成后才读取仿真位姿。"""
from pathlib import Path
import sys

import numpy as np
from run import ARMS, CASES, OUTPUTS, budget, git, sha, atomic_write_json, load_json
# 上游回放器引入另一个含同名评分模块的路径，明确使用移动段的评分路径。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"livo-isaac-walk/motion"))
from score import read_csv, read_run, sample_pair, evaluate, metric, align_initial_window_se3, write_flat_csv
from dataset import scans
from embodied_navigation.localization_mapping.probability_map.map_query import snapshots, renderer
from embodied_navigation.localization_mapping.probability_map.revision import audit_event


def paired(old, new, columns, end):
    """先按机体系点或视觉来源对齐，再分离目标改变和入选改变，拒绝歧义身份。"""
    def index(rows):
        out = {tuple(row[:columns]): row[columns:end] for row in rows}
        if len(out) != len(rows):
            raise ValueError("关联来源不唯一")
        return out
    a, b = index(old), index(new)
    common = a.keys() & b.keys()
    changed = sum(not np.array_equal(a[k], b[k]) for k in common)
    return dict(before=len(a), after=len(b), added=len(b.keys()-a.keys()), lost=len(a.keys()-b.keys()),
                common=len(common), changed=changed)


def one(trace, ds, stage):
    row, = (s for s in trace if int(s["ds"]) == ds and int(s["stage"]) == stage)
    return row


def compare_trace(records):
    def local(rows, last):
        return [{k: v for k, v in row.items() if k != "epoch"}
                for row in rows if int(row["ds"]) <= last]
    ref = records["ref"]
    for arm, rows in records.items():
        if local(ref, 40) != local(rows, 40):
            raise ValueError("事件前状态或关联不同")
        if any(int(row["epoch"]) != int(arm != "ref" and int(row["ds"]) > 40) for row in rows):
            raise ValueError("事件版本错位")
        for key in ("prior", "prior_cov"):
            if one(rows, 41, 2)[key] != one(ref, 41, 2)[key]:
                raise ValueError("下一帧激光先验不同")
    if local(ref, np.inf) != local(records["world"], np.inf):
        raise ValueError("刚体对照影响了局部状态或查询")
    for stage in (2, 1):
        for key in ("prior", "prior_cov"):
            if one(records["map"], 41, stage)[key] != one(records["sync"], 41, stage)[key]:
                raise ValueError("地图和同步臂首次先验不一致")
    if one(records["map"], 41, 2) != one(records["sync"], 41, 2):
        raise ValueError("地图和同步臂首次激光更新不一致")


def compare_states(a, b):
    prior_a, prior_b = one(a, 42, 2), one(b, 42, 2)
    result = dict(next_prior_changed=int(prior_a["prior"] != prior_b["prior"]),
                  next_cov_changed=int(prior_a["prior_cov"] != prior_b["prior_cov"]))
    for stage, label in ((2, "lio"), (1, "post")):
        u, v = (one(trace, 41, stage) for trace in (a, b))
        for name in ("v", "bg", "ba"):
            delta = [float(v[name+c])-float(u[name+c]) for c in "xyz"]
            result[label+"_"+name] = np.linalg.norm(delta)
        result[label+"_cov_changed"] = int(u["cov"] != v["cov"])
        result[label+"_updated"] = int(v["used"])
    return result


def slots(folder, gt, ref):
    """选同一未参与 4 秒地图生成的完整扫描，全部臂使用同一真值到里程计的变换。"""
    stamp, cloud = next((s, p) for s, p in scans(folder) if s == 4_100_000_000)
    xyz = cloud["xyz"].astype(float)
    z = np.linalg.norm(xyz, axis=1)
    valid, p, r = metric.poses(gt, (stamp+cloud["ns"].astype(np.int64))*1e-9, True)
    use = valid & (z >= .4) & (z <= 6.)
    first, = np.flatnonzero(np.isclose(gt[:, 0], ref[0, 0], rtol=0, atol=1e-9))
    initial = gt[first:first+1]
    rot, t = align_initial_window_se3(ref[:1, 0], ref[:1, 1:4], ref[:1, 4:],
                                      initial[:, 1:4], initial[:, 4:], window_s=0.)
    rays = np.einsum("ijk,ik->ij", r[use], xyz[use]/z[use, None])
    return (p[use]-t) @ rot, rays @ rot, z[use]


def maps(roots, render, rays):
    origin, direction, target = rays
    errors = {}
    for arm, root in roots.items():
        (stamp, planes), = snapshots(root/"planes.bin")
        if abs(stamp-4.) > 1e-8:
            raise ValueError("快照时刻不一致")
        errors[arm] = np.abs(render(planes, .5, origin, direction)-target)
    common = np.logical_and.reduce([np.isfinite(err) for err in errors.values()])
    return {arm: dict(valid=len(target), covered=int(np.isfinite(err).sum()), hit=int((err <= .10).sum()),
                      common=int(common.sum()), median_mm=np.median(err[common])*1000,
                      p90_mm=np.percentile(err[common], 90)*1000) for arm, err in errors.items()}


def check_files(folder, meta):
    for arm, receipt in meta.items():
        if sha(folder/(arm+".txt")) != receipt["event_config"]:
            raise ValueError("实验事件参数变化")
        for name in OUTPUTS:
            if sha(folder/arm/name) != receipt[name]:
                raise ValueError(f"文件摘要不一致 {arm}/{name}")
    for a, b in (("ref", "world"), ("map", "sync")):
        for item in ("planes.bin", "matches.csv"):
            if meta[a][item] != meta[b][item]:
                raise ValueError("地图或首次激光行不等价")
    before, after = (np.loadtxt(folder/arm/"world.csv", delimiter=",", skiprows=1)
                     for arm in ("ref", "world"))
    before[before[:, 0] > 40, 2] += .1
    if not np.array_equal(before, after):
        raise ValueError("全局刚体平移不正确")


def process(run, name, src, tables, render):
    roots = {arm: run/name/arm for arm in ARMS}
    gt = metric._load(src/"truth.tum")
    traces = {arm: read_csv(root/"trace.csv") for arm, root in roots.items()}
    compare_trace(traces)
    reports = {a: read_run(root, "ref") for a, root in roots.items()}
    streams = {a: value[0] for a, value in reports.items()}
    ref = streams["ref"]
    map_scores = maps(roots, render, slots(src, gt, ref["lio"]))
    events = []
    for arm, root in roots.items():
        receipt = reports[arm][2]
        if receipt["binary"] != reports["ref"][2]["binary"]:
            raise ValueError("回放二进制不一致")
        event, = read_csv(root/"event.csv")
        raw = {k: float(v) if k.endswith(("_ms","_m")) else int(v) for k,v in event.items()}
        if raw["ds"] != 40 or raw["epoch"] != int(arm != "ref"):
            raise ValueError("发布时刻或修订序号错误")
        if arm == "sync" and (raw["unknown"] or raw["reprojection_m"] > 1e-10):
            raise ValueError("视觉来源未匹配或同源投影失真")
        events.append(audit_event(name, "after_vio", 4_000_000_000, f"{name}/{arm}/event.csv", 0,
                                  raw["epoch"], arm=arm, **raw))
        tables["events"].append(dict(case=name, arm=arm, **raw, peak_kib=receipt["peak_child_kib"],
                                     lio_p95=receipt["timing_ms"]["2"][1], post_p95=receipt["timing_ms"]["1"][1]))
        measured = map_scores[arm]
        tables["map"].append(dict(case=name, arm=arm, **measured,
                                  hit_pct=100*measured["hit"]/measured["valid"],
                                  coverage_pct=100*measured["covered"]/measured["valid"]))
        for stage in ("lio", "post"):
            track = streams[arm][stage]
            if not np.array_equal(track[:, 0], ref[stage][:, 0]):
                raise ValueError("有新增发布缺口")
            truth, pair = sample_pair(gt, {"original": ref[stage], "target": track})
            result, _ = evaluate(truth, pair["target"])
            health = metric.health(track)
            tables["trajectory"].append(dict(case=name, arm=arm, stage=stage, updated=receipt["applied"],
                                             gaps=health["gaps"], jump_s=health["first_jump_at_s"], **result))
    for a, b in (("ref","world"), ("world","map"), ("map","sync")):
        row = dict(case=name, before=a, after=b)
        for stage, stream in (("lio", 2), ("post", 1)):
            path, columns, end = ("matches.csv", 3, 11) if stream == 2 else ("candidates.csv", 2, 5)
            entries = []
            for arm in (a, b):
                entries.append(np.loadtxt(roots[arm]/path, delimiter=",", skiprows=1, ndmin=2))
                if len(entries[-1]) != int(one(traces[arm], 41, stream)["count"]):
                    raise ValueError("明细与总数不一致")
            row.update({stage+"_"+k: v for k,v in paired(*entries, columns, end).items()})
            left, right = streams[a][stage], streams[b][stage]
            difference = np.linalg.norm(left[:, 1:4]-right[:, 1:4], axis=1)*1000
            row[stage+"_first_mm"] = difference[np.searchsorted(left[:, 0], 4.1)]
            row[stage+"_peak_mm"] = difference.max()
            row[stage+"_end_mm"] = difference[-1]
        tables["association"].append(dict(**row, **compare_states(traces[a], traces[b])))
    return events


def main(run):
    record = load_json(run/"replay.json")
    if not record["complete"]:
        raise ValueError("回放未完成")
    src = Path(record["source"])/"input"
    render = renderer(run/"frontend/render.so")
    tables = {name: [] for name in ("events","map","trajectory","association")}
    events, truth = [], {}
    for name in CASES:
        check_files(run/name, record["runs"][name])
        truth[name] = sha(src/name/"truth.tum")
        events.extend(process(run, name, src/name, tables, render))
    out = run/"scores"
    out.mkdir()
    for name, rows in tables.items():
        write_flat_csv(out/(name+".csv"), rows)
    atomic_write_json(out/"events.json", events, ensure_ascii=False, indent=2)
    record.update(truth_sha256=truth, score_commit=git("rev-parse","HEAD"), score_status=git("status","--short"),
                  replay_sha256=sha(run/"replay.json"), score_code=sha(Path(__file__)),
                  results={p.name: sha(p) for p in out.iterdir()}, branch_bytes=budget(run),
                  score_command='taskset -c 3 python3 -B experiments/livo-backend-map-feedback/evaluate.py "$run"',
                  frame="连续里程计系，世界端仅额外平移。测距使用首帧刚体对齐。仿真时间秒，ds 为十分之一秒")
    atomic_write_json(run/"manifest.json", record, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
