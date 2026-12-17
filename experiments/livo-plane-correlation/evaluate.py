"""沿用平面质量评分协议，校验同面实验是否真正改变求解信息。"""

import argparse
from pathlib import Path
from runpy import run_path
import subprocess

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.probability_map import map_query, trajectory_score


HERE = Path(__file__).resolve().parent
SCORER = HERE.parent / "livo-plane-quality/evaluate.py"
ARMS = ("P0", "C", "T")
SEQUENCES = ("Dynamic01", "Dynamic03")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def summarize(folder, n, mode):
    frame = np.genfromtxt(folder / "scales.csv", delimiter=",", names=True)
    it = np.genfromtxt(folder / "correlation.csv", delimiter=",", names=True)
    check(len(frame) == n and np.array_equal(frame["frame"], np.arange(1, n+1)), folder)
    check(not np.any(frame["changed"]) and np.all(it["mode"] == mode), folder)
    check(all(np.isfinite(it[c]).all() for c in it.dtype.names), folder)
    last = np.r_[np.diff(it["frame"]) != 0, True]
    check(np.array_equal(frame["frame"], it["frame"][last]), folder)
    check(np.all(it["iteration"][np.r_[True, last[:-1]]] == 0) and
          np.all(np.diff(it["iteration"])[~last[:-1]] == 1), folder)
    result = dict(rows=int(frame["rows"].sum()), iterations=len(it),
                  correlation=sha256_file(folder / "correlation.csv"),
                  scales=sha256_file(folder / "scales.csv"))
    if mode == 0:
        return result
    check(np.array_equal(it["rows"][last], frame["rows"]), folder)
    check(np.all(it["groups"] - it["multiple"] + it["repeat_rows"] == it["rows"]), folder)
    check(np.all(it["shared"] > 0) and np.all(it["independent"] > 0)
          and np.all(it["scalar_error"] < 1e-10), folder)
    check(np.all(it["spectral"] <= it["multiple"]) and np.all(it["negative_ratio"] >= -1e-10), folder)
    result.update(spectral=int(it["spectral"].sum()), partition_count=int(it["multiple"].sum()),
                  min_ratio=float(it["negative_ratio"].min()))
    end = it[last]
    ratio = end["shared"] / end["independent"]
    result.update(groups=int(end["groups"].sum()), multi=int(end["multiple"].sum()),
                  max_group=int(end["max_count"].max()), raised=int(end["raised"].sum()),
                  repeated=int(end["repeat_rows"].sum()),
                  total_ratio=float(end["shared"].sum()/end["independent"].sum()),
                  ratio_quantiles=np.percentile(ratio, [5, 50, 95]).tolist(),
                  worst_scalar_error=float(it["scalar_error"].max()))
    return result


def audit(dst, seq, manifest):
    base = dst / "matrix" / seq
    path = dst / "evaluation" / (seq + ".json")
    score = load_json(path)
    config = load_json(base / "ref/receipt.json")["config"]
    result = {}
    for i, arm in enumerate(("ref", *ARMS)):
        folder = base / arm
        meta = load_json(folder / "receipt.json")
        expected = dict(config, correlation_mode=i-1) if i else config
        check(meta["config"] == expected and meta["domain"] == "178", folder)
        check(meta["cpu"] == [0, 1, 2, 3] and meta["binary"] == manifest["binary"], folder)
        check(meta["library"] == manifest["libraries"]["correlation" if i else "control"], folder)
        n = meta["aft_mapped_to_init"]["n"]
        result[arm] = summary = summarize(folder, n, i-1) if i else {}
        summary.update(lio_p95_ms=meta["timing_ms"]["2"][1], rss_kib=meta["peak_child_kib"],
                       frames=n, vio=meta["post_vio_odometry"]["n"],
                       receipt=score["checks"]["sha256"][arm]["receipt.json"])
    return dict(records=result, gt=score["pose"]["references"], sequence=seq,
                score=sha256_file(path), table=sha256_file(path.with_suffix(".csv")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    dst = args.dst.resolve()
    target = dst / "evaluation"
    target.mkdir(exist_ok=True)
    lib = dst / "render.so"
    render = map_query.renderer(lib)
    scoring = run_path(str(SCORER))
    shared = run_path(str(scoring["SHARED"]))
    rules = {name: sha256_file(path) for name, path in [
        ("render.so", lib), ("trajectory_score.py", trajectory_score.__file__),
        ("map_query.py", map_query.__file__), ("correlation", __file__),
        ("quality", SCORER), ("revisit", scoring["SHARED"])]}
    libs = ("control", "correlation")
    manifest = dict(branch="exp/livo-plane-correlation", control=(dst/"control-head").read_text().strip(),
                    code=(dst/"code.sha").read_text().strip(),
                    scorer=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    worktree=subprocess.check_output(["git", "status", "--porcelain"], text=True),
                    binary=sha256_file(dst/"base/install/fast_livo2_ros/lib/fast_livo2_ros/fastlivo_mapping"),
                    sources={k: sha256_file(dst/"base/frozen"/k/"sources.sha256") for k in libs},
                    libraries={k: sha256_file(dst/"base/frozen"/k/"libfast_livo2_core.so") for k in libs},
                    coordinates="camera_init，ROS 消息时标，刚体无尺度对齐位置参考",
                    inputs="matrix/<序列>/<臂>/{receipt.json,camera.yaml,frontend.yaml}",
                    truth="cache/slam_baselines/M3DGR_<序列>/gt.tum",
                    report="experiments/livo-plane-correlation/REPORT.md",
                    replay="experiments/livo-plane-correlation/replay.sh",
                    backup="本机 Git 与原数据卷，未额外备份", table={}, status="complete")
    failed = dst/"failed/ldlt"
    if failed.is_dir():
        manifest["interrupted"] = dict(sequence="Dynamic03", arm="C",
                                      code=(failed/"code.sha").read_text().strip(),
                                      reason="首帧 LDLT 主元检查中止，不参与评分",
                                      receipt=sha256_file(failed/"C/receipt.json"))
    for seq in SEQUENCES:
        scoring["evaluate"](args.data, dst, target, seq, render, rules, shared, ARMS)
        manifest["table"][seq] = audit(dst, seq, manifest)
    atomic_write_json(dst / "manifest.json", manifest, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
