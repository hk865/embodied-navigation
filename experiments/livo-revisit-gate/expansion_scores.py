"""对照冻结射线投票和单跳局部传播的逐点差分。"""
from collections import defaultdict
from pathlib import Path
import csv
import json
import sys

import numpy as np

from score import record, real


def compare(root, arm_name="expanded"):
    result = {}
    for name, path in (("raw", root), ("front", root / "facing")):
        rows = defaultdict(list)
        for src in sorted((path / "synthetic").glob("*.labels")):
            key = src.stem
            case, seed, jitter = key.split("_")
            truth = np.fromfile(src, np.uint8)
            with (path / arm_name / f"{key}.csv").open() as f:
                lines = list(csv.DictReader(f))
            before, after = [np.fromfile(path / arm / f"{key}.votes", np.uint8).reshape(-1, 5)
                             for arm in ("base", arm_name)]
            if (len(lines) != 40 or len(truth) != len(after) or sum(int(r["queries"]) for r in lines) != len(after)
                    or not np.array_equal(before[:, :4], after[:, :4])
                    or np.any(before[:, 4] > after[:, 4])):
                raise ValueError(key)
            old, new = (record(lines, truth, v, 12, 40) for v in (before, after))
            rows[case+"_"+jitter].append(dict(seed=seed, old=old, new=new))
        for key, trials in rows.items():
            if len(trials) != 3:
                raise ValueError(key)
            summary = {}
            for metric in ("recall", "false_positive", "special", "precision"):
                if trials[0]["old"][metric] is not None:
                    summary[metric] = [float(np.mean([r[arm][metric] for r in trials
                                                     if r[arm][metric] is not None])) for arm in ("old", "new")]
            print(name, key, *(f"{k}: {a:.3f} -> {b:.3f}" for k, (a, b) in summary.items()))
            result[name+"_"+key] = dict(trials=trials, summary=summary)
    result["real"] = {arm: real(root / arm / "real.csv", 12) for arm in ("base", arm_name)}
    (root / ("expansion" if arm_name == "expanded" else arm_name) / "stats.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    compare(Path(sys.argv[1]), *sys.argv[2:])
