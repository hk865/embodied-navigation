"""复核三个查询预算下的原始候选与共同支撑面，按实验记录顺序输出。"""
import json
import sys
from pathlib import Path

import numpy as np


def audit(root):
    common = {}
    for quota in range(3):
        folder = root / f"final{quota}"
        report = json.loads((folder / "scores.json").read_text())
        if report["reserve"] != quota or len(report["results"]) != 54:
            raise ValueError("incomplete experiment")
        with np.load(folder / "plane_errors.npz") as errors, np.load(folder / "selected.npz") as ids:
            for key, row in report["results"].items():
                arm, version, index, offset = key.split("_")
                selected = ids[f"{arm}_{index}_{offset}_held"]
                if selected.shape != (report["scans"], 4) or np.any(np.diff(np.sort(selected), axis=1) == 0):
                    raise ValueError("incomplete or duplicated shortlist")
                if arm == "mixed17" and offset == "0.0":
                    common[f"{quota}_{key}"] = errors[key]
                if arm.endswith("17") and offset == "0.0" and version == index == "final":
                    print(quota, arm, row["proposals"], "coverage", round(row["all"]["hit"]*100, 3))
    good = np.isfinite(np.stack(list(common.values()))).all(axis=0)
    print("shared", good.sum())
    for key, d in common.items():
        print(key, round(1000 * np.mean(d[good]**2)**0.5, 3))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
