"""只在所有定位轨迹独立导出之后核对另一趟的实拍位姿误差。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from observations import Training
from pose_eval import trajectory


def measure(query, evaluation, results, methods, output):
    """按共同查询帧比较各定位方法在另一趟的位姿误差。"""
    frames = Training.open(query)
    reference = frames.poses(evaluation/"withheld.json")
    estimates = {"post": frames.poses(query/"exposure.json")}
    for name in methods:
        estimates[name] = frames.poses(results/name/"poses.json")
    summary = {}
    original = np.linalg.norm(estimates["post"][:, :3, 3]-reference[:, :3, 3], axis=1)
    for name, poses in estimates.items():
        row = trajectory(poses, reference)
        delta = np.linalg.norm(poses[:, :3, 3]-reference[:, :3, 3], axis=1)
        row.update(frames=len(poses), improved=int((delta < original).sum()),
                   worst_mm=float(delta.max()*1.e3), worst_key=frames.keys[np.argmax(delta)])
        if name != "post":
            info = load_json(results/name/"statistics.json")
            row.update(accepted=sum(v["accepted"] for v in info["steps"].values()),
                       seconds=info["seconds"])
        summary[name] = row
        print(name, [round(row[k], 4) for k in (
            "anchor_rmse_mm", "aligned_rmse_mm", "anchor_deg", "anchor_p95_mm", "worst_mm", "improved")])
    atomic_write_json(output, summary, indent=2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("query", "evaluation", "results", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("methods", nargs="+")
    measure(**vars(cli.parse_args()))
