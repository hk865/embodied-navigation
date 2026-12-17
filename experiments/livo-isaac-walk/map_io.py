"""给真实八叉树提供原生逐束数据，汇总原树读数并核对输入完整性。"""

import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_table(path, rows):
    """主表、时间分组与明细使用相同的字段顺序。"""
    if not rows:
        return
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def measured(depth):
    return np.isfinite(depth) & (depth > 0)


def check_units(dirs):
    norm = np.linalg.norm(dirs, axis=-1)
    if not np.isfinite(norm).all() or not np.allclose(norm, 1., rtol=1e-4):
        raise ValueError("invalid unit directions")


def load_scans(path):
    """槽号只配对查询方向，建图保留每次发射的角度抖动。"""
    with np.load(path) as f:
        data = {k: f[k] for k in ("stamp", "origin", "directions", "ranges", "dirs_by_frame",
                                  "static", "static_ranges", "static_dirs", "person")}
        data["static_stamp"] = f["static_stamp_ns"] * 1e-9
    origin, direction = data["origin"], data["directions"]
    rows, rays = data["ranges"].shape
    for t in (data["stamp"], data["static_stamp"]):
        if t.shape != (rows,) or rows < 2 or not np.isfinite(t).all() or not (np.diff(t) > 0).all():
            raise ValueError("invalid stamps")
    if origin.shape != (3,) or not np.isfinite(origin).all() or direction.shape != (rays, 3):
        raise ValueError("invalid scan geometry")
    check_units(direction)
    if data["static"].shape != (rays,) or data["person"].shape != (rows, rays):
        raise ValueError("inconsistent label shape")
    if not np.isin(data["person"], (-1, 0, 1)).all():
        raise ValueError("invalid person labels")
    for z, u in (("ranges", "dirs_by_frame"), ("static_ranges", "static_dirs")):
        if data[z].shape != (rows, rays) or data[u].shape != (rows, rays, 3):
            raise ValueError("inconsistent original scan shape")
        check_units(data[u][measured(data[z])])
    return data


def replay(exe, folder, mode, origin, directions, stamp, depth, measured_dirs):
    """最后一整扫不传给算法。输出第 i 行是提交第 i 扫后的树。"""
    folder.mkdir(parents=True)
    frames, rays = depth.shape
    packet = np.empty(frames - 1, dtype=[("time", "f8"), ("range", "f4", rays),
                                         ("direction", "f4", (rays, 3))])
    packet["time"] = stamp[:-1]
    packet["range"] = depth[:-1]
    packet["direction"] = measured_dirs[:-1]
    payload = origin.astype("f8").tobytes() + directions.astype("f8").tobytes() + packet.tobytes()
    result = subprocess.run([exe, str(mode), str(rays), str(frames - 1)], input=payload,
                            cwd=folder, stdout=subprocess.PIPE, check=True)
    predictions = np.frombuffer(result.stdout, dtype="f4").reshape(frames - 1, rays)
    stats = np.genfromtxt(folder / "updates.csv", names=True, delimiter=",", ndmin=1)
    history = np.genfromtxt(folder / "retirement.csv", names=True, delimiter=",", ndmin=1)
    np.testing.assert_array_equal(stats["returns"], measured(packet["range"]).sum(axis=1))
    np.testing.assert_array_equal(history["stamp"], packet["time"])
    np.testing.assert_array_equal(stats["stamp"], packet["time"])
    with (folder / "retired.csv").open() as stream:
        if len(list(csv.DictReader(stream))) != history["retired"].sum():
            raise ValueError("inconsistent retirement log")
    return predictions, dict(scans=frames - 1, rays=rays, returns=int(stats["returns"].sum()),
                             retired=int(history["retired"].sum()),
                             first_retired=int(np.argmax(history["retired"] > 0))
                             if history["retired"].any() else -1,
                             nonfinite_max=int(stats["nonfinite"].max()),
                             tiny_max=int(stats["tiny"].max()),
                             final_planes=int(stats["near_planes"][-1]),
                             avg_ms=float(history["ms"].mean()),
                             p95_ms=float(np.percentile(history["ms"], 95)),
                             payload_sha256=hashlib.sha256(payload).hexdigest())


def receipt(out, base, inputs):
    """记录可复现输入、编译依赖和当次工作树。"""

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    src = Path(__file__).parent
    core = Path("src/embodied_navigation/localization_mapping/_cpp/livo_experiment")
    sources = [*src.glob("map_*.*"), core / "joint_replay.cpp", core / "render_leaves.cpp",
               core / "surface_retirement.hpp", core / "revisit_votes.hpp"]
    library = base / "frozen/maintenance"
    cpus = sorted(os.sched_getaffinity(0))
    command = "taskset -c " + ",".join(map(str, cpus)) + ' bash experiments/livo-isaac-walk/map_run.sh "$run" "$base"'
    record = dict(branch=git("branch", "--show-current"), commit=git("rev-parse", "HEAD"),
                  status=git("status", "--porcelain"),
                  code_diff=git("diff", "HEAD", "--", str(src / "map_*"), str(core)),
                  source_sha256={p.name: digest(p) for p in sources},
                  base=str(base), build_sha256={f: digest(library / f)
                                               for f in ("libfast_livo2_core.so", "sources.sha256")},
                  input_sha256=inputs, cpus=cpus, command=command,
                  output_sha256={str(p.relative_to(out)): digest(p)
                                 for p in out.rglob("*") if p.is_file() and "test" not in p.parts},
                  config="map_tree.cpp 原树配置及外参，map_score.py 评分阈值",
                  frame="原点固定，米制世界轴，输入 stamp 以秒计，末扫回波不写图，代表方向仅渲染",
                  truth="无行人同槽背景和原生物体标签仅评分，纯静态组只输入本组真实逐扫回波",
                  report="experiments/livo-isaac-walk/REPORT.md", backup=None, complete=True)
    (out / "manifest.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
