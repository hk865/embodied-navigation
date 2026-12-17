"""事后复核位置误差变化，显式分离轨迹改变幅值与基准误差方向。"""
import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.probability_map import trajectory_score as ts


def decompose(gt, traces, reference, scores):
    sampled = {k: ts.poses(v, gt[:, 0]) for k, v in traces.items()}
    mask = np.logical_and.reduce([v[0] for v in sampled.values()])
    truth = gt[mask, 1:4]
    errors = {}
    for arm, (_, points) in sampled.items():
        pos = points[mask]
        r, t = ts.align_umeyama_se3(pos, truth)
        err = 1000*(pos @ r.T+t-truth)
        errors[arm] = err
        reference_score = scores[arm]["common"]
        rmse = np.sqrt(np.mean(np.sum(err**2, axis=1)))
        if len(pos) != reference_score["n"] or abs(rmse-reference_score["rmse_mm"]) > 1e-8:
            raise ValueError(f"评分分母或位置误差不同 {arm}")
    base = errors[reference]
    out = {}
    for arm, err in errors.items():
        if arm == reference:
            continue
        d = err-base
        cross = 2*np.mean(np.sum(base*d, axis=1))
        delta = np.mean(np.sum(d*d, axis=1))
        difference = np.sum(err**2-base**2, axis=1)
        if abs(difference.mean()-cross-delta) > 1e-8:
            raise ValueError(f"平方误差分解不一致 {arm}")
        out[arm] = dict(n=len(d), trajectory_difference_rms_mm=float(np.sqrt(delta)),
                        displacement_mm2=float(delta), cross_mm2=float(cross),
                        change_mm2=float(difference.mean()), improved=int((difference < 0).sum()))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    records = {}
    for seq in ("Dynamic01", "Dynamic03"):
        path = args.root/"evaluation"/(seq+".json")
        score = load_json(path)
        truth = args.data/"cache/slam_baselines"/("M3DGR_"+seq)/"gt.tum"
        if sha256_file(truth) != score["pose"]["references"]["gt.tum"]:
            raise ValueError(f"位置参考发生变化 {seq}")
        gt = ts._load(truth)
        record = dict(scores=sha256_file(path))
        for stage in ts.STAGES:
            traces = {}
            for arm in ("I0", "IS", "IH"):
                filename = stage+".tum"
                trajectory = args.root/"matrix"/seq/arm/filename
                if sha256_file(trajectory) != score["checks"]["sha256"][arm][filename]:
                    raise ValueError(f"轨迹发生变化 {seq} {arm}")
                traces[arm] = ts._load(trajectory)
            record[stage] = decompose(gt, traces, "I0", score["pose"][stage])
        records[seq] = record
    atomic_write_json(args.root/"evaluation"/"decomposition.json",
                      dict(script=sha256_file(__file__), records=records),
                      indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
