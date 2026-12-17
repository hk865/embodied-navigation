"""固定传感器输入的原树与历史清退短段定位对照。"""

import argparse
import csv
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.backend.baseline_benchmark import (
    align_initial_window_se3, write_flat_csv,
)
from embodied_navigation.localization_mapping.backend.trajectory_metrics import position_errors
from embodied_navigation.localization_mapping.probability_map import trajectory_score as metric


ARMS = ("ref", "B1")
STAGES = dict(zip(("lio", "post"), metric.STAGES))
SCENES = ("static", "walk")
KEYS = ("ate_mm", "initial_mm", "end_mm", "rpe1s_mm", "rpe1s_deg", "rpe5s_mm", "rpe5s_deg")


def ns(t):
    return np.rint(t * 1e9).astype(np.int64)


def sample_pair(gt, tracks):
    """两臂发布时刻直接求交。只对高频真值插值，真值时间范围之外不计入。"""
    stamps = [ns(x[:, 0]) for x in tracks.values()]
    times = np.intersect1d(*stamps)
    t = times / 1e9
    valid, pos, rot = metric.poses(gt, t, True)
    if valid.sum() < 3:
        raise ValueError("共同发布时刻不足，不能计算轨迹误差")
    truth = np.column_stack((t[valid], pos[valid], Rotation.from_matrix(rot[valid]).as_quat()))
    return truth, {k: x[np.searchsorted(ns(x[:, 0]), times[valid])] for k, x in tracks.items()}


def evaluate(truth, x):
    """复用共同评分核。首位姿对齐只取第一个共同时间，末端误差也用这一变换。"""
    t, gt, q = truth[:, 0], truth[:, 1:4], truth[:, 4:]
    p, ori = x[:, 1:4], x[:, 4:]
    rot = Rotation.from_quat(ori).as_matrix()
    raw = metric._errors(truth, p, rot, np.ones(len(t), dtype=bool), x)
    r, a = align_initial_window_se3(t, p, ori, gt, q, window_s=0.)
    error = position_errors(p @ r.T + a, gt)[0] * 1000
    turn = int(np.argmax(np.linalg.norm(gt - gt[0], axis=1)))
    row = dict(common_n=len(t), start_s=t[0], end_s=t[-1], truth_path_m=np.linalg.norm(np.diff(gt, axis=0), axis=1).sum(),
               truth_displacement_m=np.linalg.norm(gt[-1] - gt[0]), ate_mm=raw["rmse_mm"], ate_p95_mm=raw["p95_mm"],
               initial_mm=metric._rms(error), end_mm=error[-1], farthest_s=t[turn],
               after_farthest_mm=metric._rms(error[turn:]) if turn < len(t)-1 else None)
    for lag in (1, 5):
        for name in (f"pairs{lag}s", f"rpe{lag}s_mm", f"rpe{lag}s_deg", f"delta{lag}s_mm"):
            row[name] = raw.get(name)
    return row, error


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_run(path, arm):
    """真实视觉更新行和同名轨迹发布分开核对，纯激光回放不虚构视觉轨迹。"""
    tracks = {}
    for stage, name in STAGES.items():
        file = path/(name+".tum")
        if stage == "post" and (not file.exists() or not file.read_text().strip()):
            continue
        tracks[stage] = metric._load(file)
    image_path = path/"image_updates.csv"
    images = read_csv(image_path) if image_path.exists() else []
    if images or "post" in tracks:
        if "post" not in tracks or not np.array_equal([int(x["time_ns"]) for x in images], ns(tracks["post"][:, 0])):
            raise ValueError(f"视觉发布和更新日志错位 {path}")
    retire = read_csv(path/"retirement.csv")
    stamps = np.asarray([float(x["stamp"]) for x in retire])
    if not np.allclose(stamps, tracks["lio"][:, 0], atol=1e-8, rtol=0):
        raise ValueError(f"写图与激光时间错位 {path}")
    if any(int(x["mode"]) != ARMS.index(arm) for x in retire):
        raise ValueError(f"清退模式与目录不符 {path}")
    changed = [x for x in retire if int(x["retired"]) > 0]
    if arm == "ref" and changed:
        raise ValueError(f"基线不应清退 {path}")
    log = dict(visual_updates=sum(int(x["updated"]) for x in images), images=len(images),
               retired=sum(int(x["retired"]) for x in changed),
               first_retired_s=float(changed[0]["stamp"]) if changed else None)
    receipt = load_json(path/"receipt.json")
    if not receipt["complete"] or receipt["code"] or receipt["board"]:
        raise ValueError(f"回放未完成 {path}")
    checks = {STAGES[s]+".tum": receipt[STAGES[s]]["sha256"] for s in tracks}
    checks.update({"frontend.yaml": receipt["frontend"], "camera.yaml": receipt["calib"],
                   "windows.csv": receipt["windows"]})
    for file, expected in checks.items():
        if sha256_file(path/file) != expected:
            raise ValueError(f"回放后文件发生变化 {path/file}")
    return tracks, log, receipt


def read_pair(run, name):
    dirs = {arm: run/"results"/name/arm for arm in ARMS}
    items = [read_run(path, arm) for arm, path in dirs.items()]
    tracks, logs, receipts = zip(*items)
    if tracks[0].keys() != tracks[1].keys():
        raise ValueError(f"两臂轨迹流不同 {name}")
    for key in ("input_sha256", "common_config_sha256", "binary", "library", "windows", "calib", "cpu"):
        if receipts[0][key] != receipts[1][key]:
            raise ValueError(f"两臂运行条件不一致 {name} {key}")
    return {stage: {k: tr[stage] for k, tr in zip(ARMS, tracks)} for stage in tracks[0]}, dict(zip(ARMS, logs))


def process(name, stage, gt, tracks, logs, tables):
    truth, matched = sample_pair(gt, tracks)
    t = truth[:, 0]
    diff = np.flatnonzero(np.any(matched["ref"][:, 1:] != matched["B1"][:, 1:], axis=1))
    zone, scene = name.rsplit("-", 1)
    group = dict(zone=zone, scene=scene, stage=stage)
    errors, rows = {}, {}
    for arm in ARMS:
        row, errors[arm] = evaluate(truth, matched[arm])
        trace = tracks[arm]
        health = metric.health(trace)
        row.update(emitted=health["n"], excluded=health["n"]-len(t), gaps=health["gaps"],
                   max_gap_s=np.diff(trace[:, 0]).max(), max_jump1s_m=health["max_jump1s_m"],
                   first_jump_at_s=health["first_jump_at_s"], head_s=t[0]-gt[0, 0], tail_s=gt[-1, 0]-t[-1])
        rows[arm] = row
        tables["summary"].append(dict(**group, arm=arm, **row, **logs[arm]))
    delta = {k: rows["B1"][k]-rows["ref"][k] if rows["ref"][k] is not None else None for k in KEYS}
    tables["paired"].append(dict(**group, common_n=len(t), first_difference_s=t[diff[0]] if len(diff) else None,
                                  first_retired_s=logs["B1"]["first_retired_s"], **delta))
    for i, time in enumerate(t):
        tables["initial"].append(dict(**group, t_s=time, ref_mm=errors["ref"][i], B1_mm=errors["B1"][i]))
    return t, rows


def contrast(zone, stage, trials, gt_equal):
    """区分有无行人与有无清退。非同轨迹不给出跨段机制归因。"""
    a, b = [trials[s][stage] for s in SCENES]
    if not gt_equal:
        return dict(zone=zone, stage=stage, grid="different_truth", n=None, ref_scene_mm=None, B1_scene_mm=None,
                    static_mechanism_mm=None, walk_mechanism_mm=None, interaction_mm=None)
    if np.array_equal(a[0], b[0]):
        grid, n = "emitted", len(a[0])
        score = {(s, arm): tr[1][arm]["ate_mm"] for s, tr in zip(SCENES, (a, b)) for arm in ARMS}
    else:
        grid = "truth_interpolated"
        traces = {(s, arm): trials[s][stage][2][arm] for s in SCENES for arm in ARMS}
        values = metric.location(traces, a[3], attitude=True)
        score = {k: v["common"]["rmse_mm"] for k, v in values.items()}
        n = values[("static", "ref")]["common"]["n"]
        if n < 3:
            raise ValueError(f"四臂没有共同可评分时间 {zone}")
    ref, b1 = [score["walk", k]-score["static", k] for k in ARMS]
    fixed, walk = [score[k, "B1"]-score[k, "ref"] for k in SCENES]
    return dict(zone=zone, stage=stage, grid=grid, n=n, ref_scene_mm=ref, B1_scene_mm=b1,
                static_mechanism_mm=fixed, walk_mechanism_mm=walk, interaction_mm=walk-fixed)


def aggregate(run):
    tables = {name: [] for name in ("summary", "paired", "initial", "contrast")}
    all_runs = {}
    for path in sorted((run/"input").glob("*-*")):
        if not path.is_dir() or path.name.rsplit("-", 1)[1] not in SCENES:
            continue
        zone, scene = path.name.rsplit("-", 1)
        gt = metric._load(path/"truth.tum")
        traces, logs = read_pair(run, path.name)
        stages = all_runs.setdefault(zone, {})[scene] = {}
        for stage, tracks in traces.items():
            t, rows = process(path.name, stage, gt, tracks, logs, tables)
            stages[stage] = t, rows, tracks, gt
    if not all_runs:
        raise ValueError("没有配对数据")
    for zone, scenes in all_runs.items():
        if set(scenes) != set(SCENES):
            raise ValueError(f"缺少场景对照 {zone}")
        for stage in scenes["static"].keys() & scenes["walk"].keys():
            gt_equal = np.array_equal(*(scenes[s][stage][3] for s in SCENES))
            tables["contrast"].append(contrast(zone, stage, scenes, gt_equal))
    tables["contrast"].sort(key=lambda x: (x["zone"], x["stage"]))
    return tables


def main():
    from score_plot import plot
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    run, out = args.run, args.out or args.run/"score"
    tables = aggregate(run)
    out.mkdir()
    for name, rows in tables.items():
        write_flat_csv(out/(name+".csv"), rows)
    plot(tables, out)
    files = [*run.glob("input/*/truth.tum")]
    for pattern in ("*.tum", "receipt.json", "image_updates.csv", "retirement.csv"):
        files.extend(run.glob("results/*/*/"+pattern))
    here = Path(__file__).parent
    record = dict(command='PYTHONPATH=src python3 -B experiments/livo-isaac-walk/motion/score.py "$run"',
                  code=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  status=subprocess.check_output(["git", "status", "--short"], text=True),
                  source_sha256={p.name: sha256_file(p) for p in here.glob("score*") if p.is_file()},
                  input_sha256={str(p.relative_to(run)): sha256_file(p) for p in files},
                  output_sha256={p.name: sha256_file(p) for p in out.iterdir()},
                  definitions="见 score_method.md。paired 为 B1 减 ref，contrast 中的场景差为有行人减无人。",
                  scored=len(tables["summary"]), complete=True)
    atomic_write_json(out/"manifest.json", record, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
