"""核对逐面与整组解差、串行回放身份、实际 ATE 和留出测距，生成数据卷收据。"""
import argparse
from pathlib import Path
from runpy import run_path
import subprocess

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, atomic_write_text, sha256_file
from embodied_navigation.localization_mapping.probability_map import map_query, trajectory_score


ARM = ("I0", "IS", "IH")
HERE = Path(__file__).resolve().parent
COMMON = HERE.parent / "livo-revisit-weight" / "evaluate.py"
SUMMARY = np.dtype([(name, "<i4") for name in ("frame", "id", "version", "rows", "visits", "flags")]
                   + [(name, "<f4") for name in ("rms", "shift", "angle")])


def check(ok, path):
    if not ok:
        raise ValueError(str(path))


def quantiles(values):
    return dict(zip(("median", "p95", "p99", "max"), np.percentile(values, [50, 95, 99, 100]).tolist()))


def by_plane(path, frames):
    """跟踪同一版本平面的面帧统计，不把同面多行视为多次重访。"""
    x = np.fromfile(path, dtype=SUMMARY)
    check(path.stat().st_size == int(frames["faces"].sum())*SUMMARY.itemsize, path)
    check(np.all(np.isfinite(x["rms"])) and np.all(np.isfinite(x["shift"]))
          and np.all(np.isfinite(x["angle"])), path)
    selected = x["flags"] == 3
    top = (x["flags"] & 1) == 1
    unstable = (x["flags"] & 2) == 2
    for key, values in (("faces", None), ("rows", x["rows"]), ("top", top),
                        ("unstable", unstable), ("selected", selected),
                        ("selected_rows", x["rows"]*selected)):
        check(np.array_equal(np.bincount(x["frame"], weights=values)[1:], frames[key]), key)
    # 二进制中的 RMS 为单精度记录，阈值邻域允许实际双精度值落在舍入边界。
    check(np.all((~unstable) | ((x["visits"] >= 3) & (x["rms"] >= .5-1e-7))) and
          np.all(unstable | (x["visits"] < 3) | (x["rms"] < .5+1e-7)), path)
    masks = {"all": x["rows"] > 0, "single": x["rows"] == 1, "many": x["rows"] >= 10,
             "unknown": x["visits"] < 3, "stable": (x["visits"] >= 3) & ~unstable,
             "unstable": unstable, "top": top, "selected": selected}
    out = {}
    for label, mask in masks.items():
        part = x[mask]
        out[label] = dict(faces=len(part), rows=int(part["rows"].sum()))
        if len(part):
            out[label].update(shift_mm=quantiles(1000.*part["shift"]),
                              angle_mrad=quantiles(1000.*part["angle"]))
    return dict(sha256=sha256_file(path), groups=out)


def audit(folder, mode, receipt):
    result = dict(lio_p95_ms=receipt["timing_ms"]["2"][1], vio_p95_ms=receipt["timing_ms"]["1"][1],
                  peak_kib=receipt["peak_child_kib"], sha256=sha256_file(folder/"receipt.json"))
    if mode < 0:
        return result
    path = folder/"influence.csv"
    a = np.genfromtxt(path, names=True, delimiter=",")
    n = receipt["aft_mapped_to_init"]["n"]
    check(np.array_equal(a["frame"], np.arange(1, n+1)) and np.all(a["mode"] == mode)
          and all(np.isfinite(a[k]).all() for k in a.dtype.names), path)
    check(np.all(a["top"] == np.ceil(a["faces"]/10)) and np.all(a["iterations"] >= 1)
          and np.all(a["last_touched"] <= a["last_rows"])
          and np.all(a["selected_rows"] <= a["rows"]) and not a["selected"][:4].any(), path)
    result["frames_with_target"] = int((a["selected"] > 0).sum())
    result["totals"] = {k: int(a[k].sum()) for k in ("rows", "faces", "top", "unstable", "selected",
                                                       "selected_rows", "last_rows", "last_touched")}
    result["frames_sha256"] = sha256_file(path)
    result["selected_last_rows_fraction"] = float(a["last_touched"].sum()/a["last_rows"].sum())
    result["counterfactual"] = {k.replace("_","_m"): quantiles(a[k]*1000.) for k in ("soft_m", "hard_m", "soft_rad", "hard_rad")}
    if mode == 0:
        result["direct_error_max"] = float(a["check_error"].max())
        check(result["direct_error_max"] < 1.e-8, path)
        result["plane_frames"] = by_plane(folder/"influence.bin", a)
    return result


def evaluate(root, data, seq, render, rules, shared, manifest):
    base = root/"matrix"/seq
    folders = {a: base/a for a in ARM}
    target = root/"evaluation"
    target.mkdir(exist_ok=True)
    # 原评分协议使用 A 作为旁观臂的内部键。
    alias = {"A" if a == "I0" else a: d for a, d in folders.items()}
    checks = shared["verify"](base, alias, False)
    checks["ref_I0_identical"] = checks.pop("ref_A_identical")
    checks["sha256"]["I0"] = checks["sha256"].pop("A")
    group = tuple(alias)
    scores = shared["maps"](data, alias, target, seq, render, (group,))[group]
    for sensor in ("avia", "depth"):
        scores[sensor]["I0"] = scores[sensor].pop("A")
    pose = trajectory_score.score(seq, folders, data/"cache/slam_baselines"/("M3DGR_"+seq))
    arms = {}
    for mode, arm in enumerate(("ref", *ARM), start=-1):
        _, receipt = trajectory_score._verified(base/arm)
        if mode < 0:
            config = receipt["config"]
        expected = dict(config, influence_mode=mode) if mode >= 0 else config
        lib = "control" if mode < 0 else "influence"
        check(receipt["library"] == manifest["libraries"][lib] and receipt["config"] == expected and
              receipt["binary"] == manifest["binary"] and receipt["cpu"] == [0,1,2,3] and
              receipt["domain"] == "179", arm)
        arms[arm] = audit(base/arm, mode, receipt)
    payload = dict(sequence=seq, checks=checks, mapping=scores, pose=pose, arms=arms, rules=rules)
    path = target/(seq+".json")
    atomic_write_json(path, payload, indent=2, ensure_ascii=False, allow_nan=False)
    atomic_write_text(path.with_suffix(".csv"), shared["table"](pose, {ARM: scores}, False))
    return dict(entries=arms, json=sha256_file(path), csv=sha256_file(path.with_suffix(".csv")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    render = root/"render.so"
    shared = run_path(str(COMMON))
    rules = {path.name: sha256_file(path) for path in (render, Path(__file__),
             Path(map_query.__file__), Path(trajectory_score.__file__))}
    rules["shared"] = sha256_file(COMMON)
    lib = root/"base/frozen"
    manifest = dict(branch="exp/livo-plane-influence", report="experiments/livo-plane-influence/REPORT.md",
                    entry="experiments/livo-plane-influence/matrix.sh", status="complete",
                    sources={f.stem: f.read_text().strip() for f in root.glob("*.sha")},
                    audit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                    worktree=subprocess.check_output(["git","status","--porcelain"], text=True),
                    binary=sha256_file(root/"base/install/fast_livo2_ros/lib/fast_livo2_ros/fastlivo_mapping"),
                    libraries={k: sha256_file(lib/k/"libfast_livo2_core.so") for k in ("control","influence")},
                    checksums={k: sha256_file(lib/k/"sources.sha256") for k in ("control","influence")},
                    calibration="matrix/<seq>/<arm>/{frontend.yaml,camera.yaml,receipt.json}",
                    truth="cache/slam_baselines/M3DGR_<seq>/gt.tum",
                    coordinates="camera_init，ROS 消息时标，位置无尺度 SE(3) 对齐",
                    backup="本地 Git 和数据卷，无额外备份", records={})
    fn = map_query.renderer(render)
    for seq in ("Dynamic03", "Dynamic01"):
        manifest["records"][seq] = evaluate(root, args.data, seq, fn, rules, shared, manifest)
    atomic_write_json(root/"manifest.json", manifest, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
