"""对同一版本的面内足迹做分段诊断和留出评分，输出紧凑收据。"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np
import scipy

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.probability_map.batch import Scans
from embodied_navigation.localization_mapping.probability_map.footprint import FootprintModel, diagnose, predict
from embodied_navigation.localization_mapping.probability_map.geometry import fit_planes, intersect, Planes
from embodied_navigation.localization_mapping.probability_map.probability import depth_scores


def score(measured, predictions):
    old = abs(predictions["base"] - measured) <= .10
    result = {}
    for name, depths in predictions.items():
        keep = abs(depths-measured) <= .10
        result[name] = dict(**depth_scores(depths, measured), lost=int((old & ~keep).sum()),
                            gained=int((~old & keep).sum()), replaced=int(
                                (np.isfinite(depths) & (abs(depths-predictions["base"]) > 1.e-8)).sum()))
    return result


def doorway():
    """射线在前墙平面上的横向位置为 0 与 ±0.3 m，门洞只覆盖中束。"""
    planes = Planes(np.array([[0., 0., 2.], [0., 0., 4.]]),
                    np.tile([0., 0., 1.], (2, 1)), np.tile([1., 0., 0.], (2, 1)),
                    np.tile([0., 1., 0.], (2, 1)), np.array([[.45]*2, [.95]*2]),
                    np.zeros((2, 3, 3)), np.zeros((2, 3), int), np.zeros(2), np.empty(0, int))

    def view(offset):
        dirs = np.array([[x+offset, 0., 2.] for x in (-.3, 0., .3)])
        ranges = np.linalg.norm(dirs, axis=1)
        return dirs, ranges * [1, 2, 1]

    directions, depths = view(0.)
    directions = np.tile(directions, (2, 1))
    evidence = diagnose(planes, intersect(planes, np.zeros(3), directions), directions,
                        np.tile(depths, 2), np.arange(6)//3)
    held, truth = view(.01)
    predictions = predict(planes, intersect(planes, np.zeros(3), held), len(held), evidence)
    return score(truth, predictions)


def evaluate(scans, start):
    begin = time.perf_counter()
    fit = scans.xyz[scans.span(start, start+10)]
    planes = fit_planes(fit)
    if scans.window[start] != scans.window[start+29]:
        raise ValueError("窗口范围错误")
    a = scans.span(start+10, start+20)
    b = scans.span(start+20, start+30)
    if scans.time_ns[scans.span(start, start+10)].max() >= scans.time_ns[a].min():
        raise ValueError("拟合与反证时间重叠")
    if scans.time_ns[a].max() >= scans.time_ns[b].min():
        raise ValueError("反证与评分时间重叠")
    packet = np.repeat(scans.frame[start+10:start+20], np.diff(scans.offsets[start+10:start+21]))
    origin, directions, measured = scans.rays(a)
    hits = intersect(planes, origin, directions)
    tick = time.perf_counter()
    evidence = diagnose(planes, hits, directions, measured, packet)
    diagnose_s = time.perf_counter()-tick
    first = np.unique(hits.ray, return_index=True)[1]
    early = np.full(len(measured), np.nan)
    early[hits.ray[first]] = hits.depth[first]
    early_score = depth_scores(early, measured)
    origin, directions, truth = scans.rays(b)
    query = intersect(planes, origin, directions)
    predictions = predict(planes, query, len(truth), evidence)
    first_idx = np.unique(query.ray, return_index=True)[1]
    rays = query.ray[first_idx]

    def delta(estimates):
        new = np.abs(estimates["backed"] - truth) <= .10
        old = np.abs(estimates["base"] - truth) <= .10
        return new.astype(int)-old.astype(int)

    gains = np.bincount(query.plane[first_idx], weights=delta(predictions)[rays], minlength=len(planes))
    stress = {str(scale): int(delta(predict(planes, query, len(truth), evidence, scale)).sum())
              for scale in (.5, 2.)}
    return dict(name=scans.name, window=int(scans.window[start]), fit=len(fit),
                stress=stress, best=int(gains.max(initial=0)), positive=int((gains > 0).sum()),
                negative=int((gains < 0).sum()),
                assigned=int((planes.assignment >= 0).sum()), pending=int((planes.assignment < 0).sum()),
                planes=len(planes), early=early_score, counts=evidence.counts,
                cells={str(scale): evidence.classify(scale)[0] for scale in (.5, 1., 2.)},
                scores=score(truth, predictions), diagnose_s=diagnose_s, total_s=time.perf_counter()-begin)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = load_json(args.inputs / 'manifest.json')
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    common = args.inputs.parent / "verified.jsonl"
    baseline = {(r["name"], r["window"]): r for r in map(json.loads, common.read_text().splitlines())}
    hashes = {"manifest.json": sha256_file(args.inputs / "manifest.json"),
              "../verified.jsonl": sha256_file(common)}
    rows = []
    for name in ["Dynamic01", "Dynamic03", "Corridor02"]:
        for suffix in (".npz", ".json"):
            file = name + suffix
            hashes[file] = sha256_file(args.inputs / file)
            if hashes[file] != source["files"][file]:
                raise ValueError("输入校验失败")
        scans = Scans.load(args.inputs / (name+".npz"))
        for window in range(3):
            row = evaluate(scans, 30*window)
            for key in ("valid", "predicted", "hits"):
                if row["early"][key] + row["scores"]["base"][key] != baseline[name, window][key]:
                    raise ValueError("首交与公共基线不一致")
            rows.append(row)
    results = output / "results.json"
    atomic_write_json(results, dict(doorway=doorway(), windows=rows), indent=2)
    script = Path("experiments/livo-surface-support")
    module = Path("src/embodied_navigation/localization_mapping/probability_map")
    files = [script/"evaluate.py", module/"footprint.py", Path("tests/unit/test_livo_surface_support.py")]

    def git(*parts):
        return subprocess.check_output(["git", *parts], text=True).strip()

    receipt = dict(branch=git("branch", "--show-current"), commit=git("rev-parse", "HEAD"),
                   worktree=git("status", "--short"), code={str(f): sha256_file(f) for f in files},
                   inputs="runs/livo-map-belief/20261217-foundation/inputs", input_sha256=hashes,
                   calibration="inputs/{sequence}.json", model=asdict(FootprintModel()),
                   truth="无，首发估计轨迹下留出激光斜距，世界系米、ROS 纳秒",
                   environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                    cpu=sorted(os.sched_getaffinity(0)), openblas=os.environ.get("OPENBLAS_NUM_THREADS")),
                   checks="三个输入摘要及九窗首交有效、预测、10 cm 命中全量核对",
                   command="taskset -c 0 python3 -B experiments/livo-surface-support/evaluate.py INPUTS OUTPUT",
                   report=str(script/"REPORT.md"), backup="原包和输入收据同卷",
                   results=results.name, sha256=sha256_file(results), status="complete",
                   peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    atomic_write_json(output / "manifest.json", receipt, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
