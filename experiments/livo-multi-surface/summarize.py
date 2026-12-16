"""汇总逐帧结果，保留每段差值和不成功次数。"""
import json
import sys

import numpy as np


def aggregate(data):
    frames = [f for run in data for f in run["rows"]]
    total = sum(f["valid"] for f in frames)
    common = sum(f["common"] for f in frames)
    stats = {k: sum(d[k] for d in data) for k in ("faces", "points", "deferred", "splits_before_limit")}
    stats.update({k: sum(f[k] for f in frames) for k in ("valid", "layers", "predicted", "hits", "gained", "lost")})
    stats.update(common=common, coverage=100*stats["predicted"]/total, hit_rate=100*stats["hits"]/total,
                 mae_mm=1000*sum(f["abs_sum"] for f in frames)/common,
                 ref_mm=1000*sum(f["ref_sum"] for f in frames)/common,
                 fit_ms=np.median([d["fit_ms"] for d in data]),
                 trace_p95=np.percentile([f["trace_ms"] for f in frames], 95))
    for key in ("residual", "first"):
        perturbed = [x for f in frames for x in f["perturb"][key]]
        errors = [err for err, _ in perturbed if err is not None]
        stats[key] = dict(accepted=sum(f[key]["count"] for f in frames),
                          ambiguous=sum(f[key]["ambiguous"] for f in frames),
                          step_mm=1000*np.sqrt(np.mean(np.square(errors))) if errors else None,
                          rank_failure=len(perturbed)-len(errors), attempts=len(perturbed),
                          weak_median=np.median([ratio for _, ratio in perturbed]),
                          match_p95=np.percentile([f[key]["ms"] for f in frames], 95))
    return stats


def summary(rows):
    by_seq = {}
    for name in sorted(set(r["sequence"] for r in rows)):
        arms = {}
        for arm in ("single", "multi", "limited"):
            group = [r for r in rows if r["arm"] == arm and r["sequence"] == name]
            group.sort(key=lambda r: r["window"])
            assert sorted(r["window"] for r in group) == [0, 1, 2]
            assert all(len(r["rows"]) == 20 for r in group)
            arms[arm] = aggregate(group)
            arms[arm]["delta_by_window"] = [sum(f["gained"]-f["lost"] for f in d["rows"]) for d in group]
            assert arms[arm]["hits"]-arms["single"]["hits"] == sum(arms[arm]["delta_by_window"])
        by_seq[name] = arms
    return by_seq


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        print(json.dumps(summary([json.loads(line) for line in f]), ensure_ascii=False, indent=2))
