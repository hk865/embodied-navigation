"""三个序列分开重置，在独立开发短窗拟合统一校准器，留出短窗只评估。"""
import argparse
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.probability_map.batch import Scans
from embodied_navigation.localization_mapping.probability_map.geometry import fit_planes
from embodied_navigation.localization_mapping.probability_map.probability import binary_scores
from embodied_navigation.localization_mapping.probability_map.revisit import Revisit

METHODS = ("vote", "discrete", "continuous")
SEQUENCES = ("Corridor02", "Dynamic01", "Dynamic03")


def run_window(scans, w):
    start = 30*w
    if not np.all(scans.window[start:start+30] == w):
        raise ValueError("输入分窗不符合协议")
    planes = fit_planes(scans.xyz[scans.span(start, start+10)])
    model = Revisit(planes, scans.name)
    rows, elapsed = [], []
    totals = dict(rays=0, candidates=0, multi=0, occluded=0, uncertain=0,
                  hit=0, passed=0, groups=0, background=0)
    for i in range(start+10, start+30):
        begin = time.perf_counter()
        selection = scans.span(i, i+1)
        origin, direction, z = scans.rays(selection)
        if scans.time_ns[selection].min() <= scans.time_ns[scans.span(i-1, i)].max():
            raise ValueError("两个连续测量包时序重叠")
        f = model.predict(int(scans.frame[i]), scans.sample[selection], origin, direction)
        r = model.observe(f, z)
        elapsed.append((time.perf_counter()-begin)*1000)
        count = np.bincount(f.layer)
        valid = np.isfinite(r.label)
        rows.append(np.column_stack((f.depth, count, r.label, f.score)))
        responsibility = np.bincount(f.layer, weights=r.association)
        np.testing.assert_allclose(responsibility+r.unknown, 1., atol=1e-9)
        totals["rays"] += len(z)
        totals["candidates"] += len(f.ray)
        totals["multi"] += int((count > 1).sum())
        totals["occluded"] += int(r.occluded.sum())
        totals["uncertain"] += int((~valid & ~r.occluded).sum())
        totals["hit"] += int((r.label == 1).sum())
        totals["passed"] += int((r.label == 0).sum())
        totals["groups"] += r.groups
        back = np.diff(f.layer, prepend=-1) == 0
        totals["background"] += int((back & (r.association > .5)).sum())
    return np.vstack(rows), totals, elapsed


def platt(x, y):
    """以开发集的逐束二元对数损失拟合两个参数，禁止概率次序翻转。"""
    def objective(params):
        z = x*params[0] + params[1]
        err = expit(z)-y
        return np.mean(np.logaddexp(0., z)-y*z), np.array([(err*x).mean(), err.mean()])

    result = minimize(objective, [1., 0.], jac=True, bounds=((0., None), (None, None)),
                      method="L-BFGS-B", options={"gtol": 1e-10, "ftol": 1e-13})
    if not result.success:
        raise ValueError(result.message)
    return result.x


def metrics(p, y):
    row = binary_scores(p, y)
    if row["scored"] != row["valid"]:
        raise ValueError("评分分母变化")
    if not row["valid"]:
        return row
    good = np.isfinite(y)
    prob, obs = p[good], y[good]
    bins = np.minimum(np.floor(10*prob).astype(int), 9)
    row["ece"] = float(np.abs(np.bincount(bins, weights=prob-obs)).sum()/len(obs))
    row["mean"] = float(prob.mean())
    row["observed"] = float(obs.mean())
    row["bins"] = [
        dict(index=int(k), count=int((bins == k).sum()),
             predicted=float(prob[bins == k].mean()), actual=float(obs[bins == k].mean()))
        for k in np.unique(bins)
    ]
    return row


def evaluate(data, params, rate):
    y, raw = data[:, 2], data[:, 3:]
    result = {"constant": metrics(np.full(len(y), rate), y)}
    for idx, key in enumerate(METHODS):
        slope, shift = params[idx]
        result[key] = metrics(expit(raw[:, idx]*slope+shift), y)
        if key != "vote":
            result["raw_"+key] = metrics(expit(raw[:, idx]), y)
    return result


def main(inputs, dest):
    paths = [inputs/(name+".npz") for name in SEQUENCES]
    expected = load_json(inputs/"manifest.json")["files"]
    if any(sha256_file(path) != expected[path.name] for path in paths):
        raise ValueError("公共输入校验失败")
    scans = [Scans.load(path) for path in paths]
    counts, runtime, samples = {}, {}, {}
    for w in range(3):
        for series in scans:
            key = series.name + "_" + str(w)
            data, counts[key], runtime[key] = run_window(series, w)
            samples[key] = data
        if w == 0:
            dev = np.vstack(list(samples.values()))
            dev = dev[np.isfinite(dev[:, 2])]
            rate = float(dev[:, 2].mean())
            params = [platt(x, dev[:, 2]).tolist() for x in dev[:, 3:].T]
    held = {key: rows for key, rows in samples.items() if not key.endswith("_0")}
    all_rows = np.vstack(list(held.values()))
    groups = {"held": all_rows, **held}
    for name in SEQUENCES:
        groups[name] = np.vstack([held[f"{name}_1"], held[f"{name}_2"]])
    groups["multi"] = all_rows[all_rows[:, 1] > 1]
    groups["single"] = all_rows[all_rows[:, 1] == 1]
    for low, high in ((.5, 3), (3, 6), (6, 12)):
        mask = (all_rows[:, 0] >= low) & ((all_rows[:, 0] < high) if high < 12 else True)
        groups[f"{low}-{high}"] = all_rows[mask]
    summary = dict(counts=counts, calibration={"rate": rate, **dict(zip(METHODS, params))},
                   scores={k: evaluate(v, params, rate) for k, v in groups.items()})
    atomic_write_json(dest/"scores.json", summary)
    atomic_write_json(dest/"runtime_ms.json", runtime)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    main(args.inputs, args.dest)
