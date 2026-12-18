"""对同一截面和扰动做配对统计，拒绝预算不足的池并单列覆盖。"""

import csv
import json
import sys

import numpy as np


def rms(x):
    return np.sqrt(np.mean(np.square(x), axis=-1))


def summarize(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    cases = sorted(set((r["scene"], r["model"]) for r in rows))
    rng = np.random.default_rng(4108)
    results = []
    for scene, model in cases:
        subset = [r for r in rows if (r["scene"], r["model"]) == (scene, model)]
        keys = {row["seed"] for row in subset}
        fail = {row["seed"] for row in subset if row["method"] != "geometry" and int(row["rows"]) != 32}
        ids = sorted(keys-fail)
        by_arm = {}
        for row in subset:
            arm = row["method"] + ("_support" if row["gate"] == "supported" else "")
            by_arm.setdefault(arm, {})[row["seed"]] = row
        axes = {}
        report = dict(scene=scene, model=model, total=len(keys), use=len(ids), excluded=sorted(fail),
                      arms={})
        if ids:
            bootstrap = rng.integers(len(ids), size=(4000, len(ids)))
            for arm, observations in by_arm.items():
                def values(key):
                    return np.array([float(observations[i][key] or "nan") for i in ids])
                fields = ("axial_mm", "rest_mm", "position_mm", "angle_deg")
                result = {k: rms(values(k)) for k in fields}
                axes[arm] = values("axial_mm")
                result["selection_us"] = np.percentile(values("select_us"), [50, 95]).tolist()
                result["candidates"] = np.mean(values("candidates"))
                if np.isfinite(values("motion_rows")).all() and arm != "geometry":
                    result["leak"] = np.mean(values("motion_rows"))/32.
                if arm == "geometry":
                    report["ratio"] = np.median(values("eig_ratio"))
                    if np.isfinite(values("skew_ms")).all():
                        report["max_abs_skew_ms"] = max(abs(values("skew_ms")))
                report["arms"][arm] = result
            for key, vec in axes.items():
                ref = "grid_support" if key.endswith("_support") else "grid"
                diff = rms(vec[bootstrap])-rms(axes[ref][bootstrap])
                report["arms"][key]["paired_delta_vs_grid"] = np.percentile(diff, [2.5, 97.5]).tolist()
                if key+"_support" in axes:
                    a, b = axes[key+"_support"], axes["grid_support"]
                    report["arms"][key]["interaction"] = rms(a)-rms(b)-rms(vec)+rms(axes["grid"])
        results.append(report)
    return results


if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1]), ensure_ascii=False, indent=2, allow_nan=False))
