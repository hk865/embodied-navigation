"""核对帧序与两种重访计数，记录实际加权范围、代价和复现来源。"""
import argparse
import csv
import math
import json
import subprocess
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file


def histogram(path):
    x = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64)
    return (x[x[:, 0] == k, 1:] for k in (0, 1))


def formulas(rows):
    """用相同历史比较原式、仅换曲线、再改冷启动、改密度幅度、最后加下限。"""
    h, f, _ = rows.T
    n = h + f
    rho = h / np.maximum(n, 1)
    c = -np.expm1(-n/3.)
    old = 1-.75*f/(n+3.)
    curve = 1-.75*c*(1-rho)
    cold = curve-.25*(1-c)
    density = .75*(1-c)+c*rho
    return old, curve, cold, density, np.maximum(.25, density)


def bins(out, seq):
    """以 A 的实际末轮行数为计量单位，同一历史对两种权重的响应不受轨迹分叉影响。"""
    dest = out / "evaluation" / (seq + "-weights.csv")
    with dest.open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("key", "subset", "N", "rows", "old", "curve", "cold", "density", "joint", "floor_rows"))
        for name, rows in zip(("cell", "plane"), histogram(out / "matrix" / seq / "A/frequencies.csv")):
            h, f, count = rows.T
            n = h + f
            scores = formulas(rows)
            for key, subset in (("all", n>=0), ("hits", (h>0)&(f==0)), ("mixed", (h>0)&(f>0))):
                for label, mask in (("all", n>=0), ("0", n==0), ("1-2", (n>=1)&(n<=2)),
                                    ("3-9", (n>=3)&(n<=9)), ("10-29", (n>=10)&(n<30)), ("30+", n>=30)):
                    keep = mask & subset
                    if keep.any():
                        weights = count[keep]
                        avg = [round(np.average(x[keep], weights=weights), 7) for x in scores]
                        writer.writerow((name, key, label, weights.sum(), *avg, count[keep & (scores[-2] < .25)].sum()))


def audit(folder, mode):
    meta = json.loads((folder / "receipt.json").read_text())
    result = dict(lio_p95_ms=meta["timing_ms"]["2"][1], rss_kib=meta["peak_child_kib"],
                  sha256=sha256_file(folder / "receipt.json"))
    if mode < 0:
        return result
    log = np.genfromtxt(folder / "revisit.csv", names=True, delimiter=",")
    objects = np.loadtxt(folder / "objects.csv", skiprows=1, dtype=np.int64, delimiter=",")
    pose = np.loadtxt(folder / "aft_mapped_to_init.tum")
    if (not np.array_equal(log["frame"], np.arange(1, len(pose)+1))
            or not np.all(log["mode"] == mode)
            or not np.allclose(log["stamp"], pose[:, 0], atol=1e-6, rtol=0)):
        raise ValueError(f"帧序或模式异常 {folder}")
    total = int(sum(log["rows"]))
    expected = log["weight_sum"]
    if mode < 3:
        old = log[("rows", "cell_wsum", "plane_wsum")[mode]]
        down = (0, log["cell_down"], log["plane_down"])[mode]
        if not np.array_equal(expected, old) or not np.all(log["used_down"] == down):
            raise ValueError(f"原始权重不一致 {folder}")
    cold = 1. if mode < 3 else .75
    if (expected[0] != log["rows"][0]*cold or np.any(expected < .25*log["rows"])
            or np.any(expected > log["rows"])):
        raise ValueError(f"冷启动或下限异常 {folder}")
    if (folder / "frequencies.csv").is_file():
        frequencies = folder / "frequencies.csv"
        result["histogram_sha256"] = sha256_file(frequencies)
        for k, rows in enumerate(histogram(frequencies)):
            if rows[:, 2].sum() != total:
                raise ValueError(f"历史直方图数量异常 {folder}")
            if mode in (1 + k, 3 + k):
                weight = formulas(rows)[0 if mode < 3 else -1]
                if not math.isclose(weight @ rows[:, 2], sum(expected), rel_tol=1e-10):
                    raise ValueError(f"独立复算不一致 {folder}")
    for kind, items in (("cells", objects[objects[:, 3] == -1]), ("planes", objects[objects[:, 3] >= 0])):
        hits, passes, mixed, matches, rows, last, last_match = items[:, 5:].T
        if (len(items) != log[-1][kind] or int(rows.sum()) != total
                or np.any(hits + passes > last) or np.any(mixed > hits)
                or np.any(matches > last_match) or np.any(matches > rows)
                or np.any(np.maximum(last, last_match) > len(log))):
            raise ValueError(f"对象计数不一致 {folder}/{kind}")
        result[kind] = dict(count=len(items), hits=int(sum(hits)), passes=int(sum(passes)),
                            mixed=int(sum(mixed)), matched=int((matches > 0).sum()),
                            only_free=int(((hits == 0) & (passes > 0)).sum()),
                            both=int(((hits > 0) & (passes > 0)).sum()))
    result.update(rows=total, down=int(sum(log["used_down"])), mean=float(sum(expected)/total),
                  scan_p95_ms=float(np.percentile(log["scan_ms"], 95)),
                  objects_sha256=sha256_file(folder / "objects.csv"),
                  frames_sha256=sha256_file(folder / "revisit.csv"))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--joint", action="store_true")
    args = p.parse_args()
    root = args.out / "joint" if args.joint else args.out
    commit = (root / "code.sha").read_text().strip()
    manifest = dict(branch="exp/livo-revisit-weight", code_commit=commit,
                    audit_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    reference="044b61a + c92508f joint_replay.cpp",
                    report="experiments/livo-revisit-weight/REPORT.md",
                    entry="experiments/livo-revisit-weight/matrix.sh",
                    inputs="matrix/<seq>/<arm>/{receipt.json,frontend.yaml,camera.yaml}",
                    backup="本地 Git 与数据卷，未额外备份",
                    coordinates="camera_init，ROS 消息时标，位置采用无尺度 SE(3) 对齐",
                    ground_truth="cache/slam_baselines/M3DGR_<seq>/gt.tum",
                    records={}, status="complete")
    if args.joint:
        manifest.update(entry="experiments/livo-revisit-weight/joint.sh",
                        reference="ref 和首批 A/B/C 位于上一级 matrix，原实验提交 2e72a35")
    for seq in ("Dynamic03", "Dynamic01"):
        path = root / "evaluation" / (seq + ".json")
        records = {"ref": audit(args.out / "matrix" / seq / "ref", -1)}
        records.update({arm: audit(root / "matrix" / seq / arm, i)
                        for i, arm in enumerate("ABCDE" if args.joint else "ABC")})
        if args.joint:
            bins(root, seq)
        manifest["records"][seq] = dict(arms=records, score=sha256_file(path))
        for arm, r in records.items():
            print(seq, arm, r)
    atomic_write_json(root / "manifest.json", manifest, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
