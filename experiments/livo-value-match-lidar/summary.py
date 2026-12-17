"""核验固定候选和真实求解的选行预算、最弱方向信息量及完整回放收据。"""

import argparse
import csv
import struct
import subprocess
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file

ARMS = ("full", "uniform", "information", "risk")
SETS = ("Dynamic01", "Dynamic03", "Corridor02", "Hilti_Exp18")
TRI = np.triu_indices(6)


def expected(n, arm):
    """与预登记的首轮之后预算核对。"""
    return n if arm == "full" or n < 96 else (65*n + 99)//100


def fixed(csv_path):
    rows = np.genfromtxt(csv_path, names=True, delimiter=",", dtype=None, encoding="utf8")
    baseline = rows[rows["arm"] == "full"]
    result = {}
    for arm in ARMS:
        x = rows[rows["arm"] == arm]
        for field in ("frame", "fit", "test", "base", "weak_all"):
            if not np.array_equal(x[field], baseline[field]):
                raise ValueError(f"fixed group mismatch: {arm} {field}")
        if not np.array_equal(x["keep"], [expected(n, arm) for n in x["fit"]]):
            raise ValueError(f"fixed budget mismatch: {arm}")
        test = int(sum(x["test"]))
        result[arm] = dict(
            frames=len(x), fit=int(sum(x["fit"])), kept=int(sum(x["keep"])), test=test,
            weak_median=np.median(x["weak_keep"]/x["weak_all"]),
            before=np.sqrt(sum(x["base"])/test), after=np.sqrt(sum(x["error"])/test),
            step_mm=np.median(x["step_m"])*1000,
            wins_full=int(sum(x["error"] < baseline["error"])),
            wins_uniform=int(sum(x["error"] < rows[rows["arm"] == "uniform"]["error"])),
        )
    return result


def matrix(field):
    h = np.zeros((6, 6))
    h[TRI] = np.fromstring(field, sep=" ")
    h[TRI[::-1]] = h[TRI]
    return h


def snapshots(path):
    counts = []
    with path.open("rb") as handle:
        while header := handle.read(12):
            _, size = struct.unpack("<dI", header)
            if len(handle.read(size*48)) != size*48:
                raise ValueError(f"short snapshot: {path}")
            counts.append(size)
    if len(counts) != 14:
        raise ValueError(f"snapshot count: {path}")
    return counts


def online(folder):
    times, weak, iters = [], [], []
    candidates = selected = 0
    accum_ms = 0.
    receipt = load_json(folder/"receipt.json")
    if not receipt["complete"] or receipt["config"]["lidar_selection"] != folder.name:
        raise ValueError(f"wrong configuration: {folder}")
    with (folder/"selection.csv").open() as stream:
        for row in csv.DictReader(stream):
            first = row["bootstrap"] == "1"
            n, k = int(row["candidates"]), int(row["selected"])
            frame = int(row["frame"])
            budget = n if first else expected(n, folder.name)
            if frame != len(iters)+1 or first != (frame == 1) or k != budget:
                raise ValueError(f"wrong frame or budget: {folder} {frame}")
            accum_ms += float(row["ms"])
            if row["final"] == "1":
                iters.append(int(row["iter"])+1)
                if not first:
                    candidates += n
                    selected += k
                    times.append(accum_ms)
                    eigen, u = np.linalg.eigh(matrix(row["all_h"]))
                    if eigen[0] > eigen[-1]*1e-12:
                        v = u[:, 0]
                        weak.append(v @ matrix(row["kept_h"]) @ v / eigen[0])
                accum_ms = 0.
    if len(iters) != receipt["aft_mapped_to_init"]["n"]:
        raise ValueError(f"frame count mismatch: {folder}")
    return dict(
        frames=len(iters), iterations=np.mean(iters[1:]), selected=selected, candidates=candidates,
        weak_percentiles=np.percentile(weak, [5, 50, 95]).tolist(), weak_n=len(weak),
        select_ms=np.percentile(times, [50, 95]).tolist(), lio_ms=receipt["timing_ms"]["2"][:2],
        peak_mib=receipt["peak_child_kib"]/1024, snapshots=snapshots(folder/"planes.bin"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("fixed_input", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    measurements, scores = {}, {}
    for name in (*SETS, "long/Corridor02"):
        work = root/name if "/" in name else root/"matrix"/name
        measurements[name] = {arm: online(work/arm) for arm in ARMS}
        scores[name] = sha256_file(root/(name+".json"))
    summary = dict(fixed=fixed(root/"fixed.csv"), online=measurements)
    atomic_write_json(root/"summary.json", summary, indent=2, allow_nan=False)
    artifacts = {}
    for pattern in ("fixed.csv", "summary.json", "direction.json", "base/frozen/*/sources.sha256",
                    "base/frozen/*/*.so", "*/**/receipt.json", "*/**/planes.bin", "*/**/selection.csv"):
        for path in root.glob(pattern):
            artifacts[str(path.relative_to(root))] = sha256_file(path)
    manifest = dict(
        branch=subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        changes=subprocess.check_output(["git", "status", "--short"], text=True),
        protocol="experiments/livo-value-match-lidar/REPORT.md",
        data="各臂 receipt.json 记录 MCAP、CPU、时间、完整性及配置。外参由各臂 frontend.yaml 和 camera.yaml 冻结。",
        reference="各序列评分 JSON 给出参考种类和哈希。里程计 IMU 坐标，传感器秒时间，位置对齐 SE(3) 无尺度。",
        fixed=dict(path=str(args.fixed_input), sha256=sha256_file(args.fixed_input)),
        scores=scores, artifacts=artifacts, complete=True, backup="数据卷原位，无第二副本",
    )
    atomic_write_json(root/"manifest.json", manifest, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
