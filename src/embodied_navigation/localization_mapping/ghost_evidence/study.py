"""按输入收据选同核对照，冻结时间表和离线复核的机器可读结果。"""

from __future__ import annotations

import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from .analysis import audit
from .records import DEVELOPMENT, Replay, schedule

ARMS = ("00O", "01O", "06O", "11W", "15W")


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def config_matches(baseline, data):
    """核对首帧、输入计数、激光/图像同步窗口与来源，暴露跨库差异。"""
    ref, arm = (d["receipt"] for d in (baseline, data))
    keys = ("imu", "image", "lidar", "first_ns", "last_ns")
    checks = {k: baseline[k] == data[k] for k in ("cpu", "init", "transform")}
    checks.update({k: ref[k] == arm[k] for k in ("data", "windows", "calib", "binary", "library")})
    checks["input"] = all(ref["input"][k] == arm["input"][k] for k in keys)
    return checks


def groups(joint, seq, cpu):
    """联合矩阵优先，其次同版复跑和同核补臂。旧原版只登记可比较输入。"""
    if seq not in DEVELOPMENT:
        raise ValueError(f"仅接受开发序列 {seq}")
    folders = {}
    for group in ("matrix", "repeat", "sweep", "cross-"+cpu, "clear-"+cpu, "base", "ref-"+cpu):
        for arm in (*ARMS, "ref"):
            path = joint/group/seq/arm
            if not (path/"receipt.json").is_file() or arm in folders:
                continue
            record = load_json(path/"receipt.json")
            if record["complete"] and all((core < 8) == (cpu == "P") for core in record["cpu"]):
                folders[arm] = path
    return folders


def write_audit(output, replay, identity, targets, sample, sensitivity):
    start = perf_counter()
    results, meta, compare, summary = audit(replay, targets, sensitivity, sample != "all")
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/"records.npz", **results)
    write_csv(output/"frames.csv", meta)
    write_csv(output/"variants.csv", compare)
    summary.update(sample=sample, frames=len(meta), max_alignment_s=max(r["offset_max_s"] for r in meta),
                   missing_scans=sum(r["missing"] for r in meta), elapsed_s=perf_counter()-start)
    atomic_write_json(output/"summary.json", summary, indent=2, ensure_ascii=False, allow_nan=False)
    atomic_write_json(output/"input.json", identity, indent=2, ensure_ascii=False)
    print(output, summary["alternatives"]["primary"], flush=True)
    return summary


def panel(joint: Path, seq, cpu, destination, arms=ARMS, samples=("deciles",), extra=None, reuse=None):
    """支持外来 J 序列。独立运行目录保留 00O 对照和时间对齐证据。"""
    paths = groups(joint, seq, cpu)
    paths.update(extra or {})
    if "00O" not in paths:
        raise ValueError(f"缺少 {seq} {cpu} 的 00O 对照")
    root = destination/cpu/seq
    clock = Replay(joint/"matrix"/seq/"00O").maps.time
    baseline = Replay(paths["00O"])
    ref = baseline.identity()
    manifest = dict(sequence=seq, cpu=cpu, targets={s: schedule(clock, s).tolist() for s in samples},
                    missing=[k for k in arms if k not in paths], checks={}, paths={})
    if reuse:
        # 已完结的同核基准必须与输入、全部取样时刻一致，复用时原记录保持只读。
        shared = reuse/"panels"/cpu/seq
        previous = load_json(shared/"panel.json")
        for name, targets in manifest["targets"].items():
            saved = load_json(shared/"00O"/name/"input.json")
            if (previous["targets"][name] != targets or saved["folder"] != ref["folder"]
                    or any(ref["sha256"][k] != v for k, v in saved["sha256"].items())):
                raise ValueError(f"基线更改，不能复用 {shared}")
        manifest["reuse"] = str(reuse.resolve())
    if "ref" in paths:
        path = paths["ref"]
        record = load_json(path/"receipt.json")
        manifest["stock"] = dict(path=str(path), receipt=record,
                                 has_planes=(path/"planes.bin").is_file(),
                                 same_windows=ref["receipt"]["windows"] == record["windows"],
                                 same_init=ref["init"] == (path/"aft_mapped_to_init.tum").read_text().splitlines()[0],
                                 receipt_sha256=sha256_file(path/"receipt.json"))
    for label in dict.fromkeys(("00O", *arms, *(extra or {}))):
        if label not in paths:
            continue
        replay = baseline if label == "00O" else Replay(paths[label])
        identity = ref if label == "00O" else replay.identity()
        checks = config_matches(ref, identity)
        if label == "recorded" and "stock" in manifest:
            stock = manifest["stock"]
            trajectory = {}
            for name in ("aft_mapped_to_init", "post_vio_odometry"):
                a = np.loadtxt(Path(stock["path"])/(name+".tum"), ndmin=2)
                b = np.loadtxt(paths[label]/(name+".tum"), ndmin=2)
                same = a.shape == b.shape and np.array_equal(a[:, 0], b[:, 0])
                trajectory[name] = dict(same_times=same, lengths=[len(a), len(b)],
                                        sha_equal=stock["receipt"][name]["sha256"] ==
                                        identity["receipt"][name]["sha256"],
                                        max_translation_m=(float(np.linalg.norm(
                                            a[:, 1:4]-b[:, 1:4], axis=1).max()) if same else None))
            stock["recorded_relation"] = trajectory
        manifest["checks"][label] = checks
        manifest["paths"][label] = str(paths[label])
        if not all(checks[k] for k in ("cpu", "data", "windows", "transform", "input")):
            raise ValueError(f"输入或核型不一致 {label} {checks}")
        if reuse and label == "00O":
            continue
        for sample in samples:
            write_audit(root/label/sample, replay, identity, manifest["targets"][sample], sample, sample == "deciles")
    atomic_write_json(root/"panel.json", manifest, indent=2, ensure_ascii=False)
    return manifest
