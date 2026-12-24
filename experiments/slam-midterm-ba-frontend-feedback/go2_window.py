"""用三趟 Go2 留存的面块关系复核实际选帧器。只测事后共视与视差，不求解位姿。"""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import struct
import subprocess

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file


def select(executable, poses, fit, centers, normals, receipt):
    """原生选帧器只接收偶数面块中心。每趟重启进程，清空候选缓存与锚点。"""
    weak = False
    weak_count = 0
    with receipt.open("xb") as out, subprocess.Popen(
        [executable], stdin=subprocess.PIPE, stdout=out,
    ) as process:
        with process.stdin as stream:
            stream.write(struct.pack("<I", len(poses)))
            for pose, ids in zip(poses, fit):
                n = normals[ids]
                weak = len(n) < 20 or np.linalg.eigvalsh(n.T @ n / len(n))[0] < (.04 if weak else .025)
                weak_count += int(weak)
                stream.write(struct.pack("<II", int(weak), len(ids)))
                stream.write(pose.astype("<f8").tobytes(order="F"))
                stream.write(centers[ids].astype("<f8").tobytes())
        if process.wait() != 0:
            raise RuntimeError("原生选帧器执行失败")
    rows = [list(map(int, line.split())) for line in receipt.read_text().splitlines()]
    if len(rows) != 2 * len(poses):
        raise ValueError("双窗回执缺帧")
    return weak_count, rows


def score(rows, poses, held, centers):
    """用未参与选帧的奇数面块评估共视率及最大视线夹角正弦。缺失共视记零。"""
    seen = np.zeros(len(centers), dtype=bool)
    queries = matched = 0
    total = 0.
    for current, row in enumerate(rows):
        t, _, _, *chosen = row
        if (t != current or len(chosen) != min(t + 1, 10) or chosen[-1] != t
                or sorted(set(chosen)) != chosen or chosen[0] < 0):
            raise ValueError("选帧回执超出因果或预算边界")
        if t < 9:
            continue
        ids = held[t]
        rays = centers[ids] - poses[t, :3, 3]
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        best = np.zeros(len(ids))
        covered = np.zeros(len(ids), dtype=bool)
        for previous in chosen[:-1]:
            seen[held[previous]] = True
            common = seen[ids]
            seen[held[previous]] = False
            other = centers[ids[common]] - poses[previous, :3, 3]
            other /= np.linalg.norm(other, axis=1)[:, None]
            sine = np.linalg.norm(np.cross(rays[common], other), axis=1)
            best[common] = np.maximum(best[common], sine)
            covered |= common
        queries += len(ids)
        matched += int(covered.sum())
        total += float(best.sum())
    return dict(windows=len(rows) - 9, observations=queries, covered=matched,
                coverage=matched / queries, mean_best_sine=total / queries,
                reactivated=sum(r[1] for r in rows), peak_resident=max(r[2] for r in rows))


def evaluate(survey, model, output):
    """仅使用历史支撑表内真实保留的可见关系，不能由面块聚合量还原原始观测。"""
    receipt = load_json(model / "physical.json")
    for key, path in (("laser_poses", survey / "planes.json"), ("support", model / "support.npz")):
        if sha256_file(path) != receipt[key]:
            raise ValueError(f"冻结几何与估计位姿不配对 {key}")
    script = Path(__file__).resolve()
    headers = script.parents[2] / "src/embodied_navigation/localization_mapping/midterm_map/native"
    compiler = subprocess.check_output(["pkg-config", "--cflags", "eigen3"], text=True)
    output.mkdir(parents=True, exist_ok=False)
    executable = output / "window"
    subprocess.run(["g++", "-std=c++17", "-O2", *shlex.split(compiler), "-I", headers,
                    script.with_suffix(".cpp"), "-o", executable], check=True)
    poses = load_json(survey / "planes.json")
    with np.load(model / "support.npz") as support:
        names, pairs = support["frames"], support["tile_frames"]
        centers, normals = support["center"], support["normal"]
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    # 留存表按原始时序逐帧写入，相同面块在同一帧只登记一次。
    splits = np.flatnonzero(np.diff(pairs[:, 1])) + 1
    np.testing.assert_array_equal(pairs[np.r_[0, splits], 1], np.arange(len(names)))
    visible = np.split(pairs[:, 0], splits)
    result = dict(geometry=receipt["support"], poses=receipt["laser_poses"],
                  sources={p.name: sha256_file(p) for p in (script, script.with_suffix(".cpp"), headers / "window.hpp")},
                  method="事后共视表，偶数面块用于选帧，奇数面块评测。缺失共视时最佳视差正弦计零。",
                  visits={})
    for index, visit in enumerate("ABC"):
        where = np.flatnonzero(np.char.startswith(names, f"{index}_"))
        keys = names[where]
        np.testing.assert_array_equal(keys, np.sort(keys))
        camera = np.stack([poses[k] for k in keys])
        fit = [visible[i][visible[i] % 2 == 0] for i in where]
        held = [visible[i][visible[i] % 2 == 1] for i in where]
        weak, rows = select(executable, camera, fit, centers, normals, output / f"{visit}.txt")
        info = dict(frames=len(keys), weak=weak)
        for offset, label in enumerate(("fifo", "adaptive")):
            info[label] = score(rows[offset::2], camera, held, centers)
        result["visits"][visit] = info
        print(visit, info)
    atomic_write_json(output / "windows.json", result, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path, help="三趟历史位姿目录")
    parser.add_argument("model", type=Path, help="含面块支撑表的历史模型目录")
    parser.add_argument("output", type=Path, help="本轮专用的新目录")
    args = parser.parse_args()
    if any(args.output.resolve().is_relative_to(p.resolve()) for p in (args.survey, args.model)):
        raise ValueError("禁止写入冻结输入目录")
    evaluate(args.survey, args.model, args.output)
