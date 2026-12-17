"""检查实际提交、同源定位与稀疏地图，汇总到数据卷。"""

import argparse
from pathlib import Path
import struct
import subprocess

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.probability_map.trajectory_score import SEQUENCES, STAGES, score

KEYS = ("early", "audit", "late", "preview")
FILES = [k + ".tum" for k in STAGES] + ["windows.csv", "image_updates.csv", "planes.bin"]


def views(path):
    """每个平面 12 个 float。拒绝半条头部、缺失尾部或多余快照。"""
    counts = []
    with path.open("rb") as f:
        while header := f.read(12):
            _, n = struct.unpack("=dI", header)
            if len(f.read(n * 48)) != n * 48:
                raise ValueError(f"short snapshot {path}")
            counts.append(n)
    if not counts or len(counts) > 14:
        raise ValueError(f"snapshot count {path}")
    return counts


def commits(t, receipt):
    """本轮每个首发时刻必须提交一次。首发与视觉后可差一个结尾。"""
    if (len(t) != receipt["aft_mapped_to_init"]["n"] or not (t["writes"] == 1).all()
            or t["paired"].sum() != receipt["post_vio_odometry"]["n"]
            or t["applied"].sum() != receipt["applied"] or not (np.diff(t["stamp"]) > 0).all()):
        raise ValueError("geometry and output accounting disagree")
    n, nn = t["n"].sum(), t["normal_n"].sum()
    return dict(
        frames=len(t), writes=int(t["writes"].sum()), paired=int(t["paired"].sum()),
        applied=int(t["applied"].sum()), points=int(n), with_normals=int(nn),
        delta_mm=1000 * np.sqrt(t["delta2"].sum() / n),
        normal_mm=1000 * np.sqrt(t["normal2"].sum() / nn) if nn else None,
        crossed=int(t["crossed"].sum()), crossed_pct=100 * t["crossed"].sum() / n,
        temporary_roots=int(t["roots"].sum()), lookups=int(t["lookups"].sum()),
        temporary_hits=int(t["temporary_hits"].sum()), matches=int(t["matched"].sum()),
    )


def tum_ns(path):
    """回放文件按固定九位写整数纳秒。直接按浮点秒解析会在 Hilti 时间戳上错一位。"""
    return np.array([int(line.split()[0].replace(".", "")) for line in path.read_text().splitlines()])


def stamp_ns(seconds):
    """与前端 sec2Stamp 的乘法和截断顺序一致。"""
    return (seconds * 1e9).astype(np.int64)


def audit(folder, out, expected_library):
    receipt = load_json(folder / "receipt.json")
    lib = sha256_file(out / "base/frozen" / expected_library / "libfast_livo2_core.so")
    if receipt["library"] != lib:
        raise ValueError(f"different frozen library {folder}")
    timing = np.genfromtxt(folder / "processing.csv", names=True, delimiter=",")
    lio = timing[timing["stage"] == 2]
    vio = timing[timing["stage"] == 1]
    times = tum_ns(folder / "post_vio_odometry.tum")
    left = lio[np.isin(stamp_ns(lio["time"]), times)]
    right = vio[np.isin(stamp_ns(vio["time"]), times)]
    if not (np.array_equal(stamp_ns(left["time"]), times) and np.array_equal(stamp_ns(right["time"]), times)):
        raise ValueError(f"process timing {folder}")
    files = FILES + ["receipt.json", "frontend.yaml", "camera.yaml", "transport.xml",
                     "processing.csv", "input.csv"]
    result = dict(
        planes=views(folder / "planes.bin"), peak_mib=receipt["peak_child_kib"] / 1024,
        pair_ms=np.percentile(left["cost_ms"] + right["cost_ms"], [50, 95]).tolist(),
    )
    if expected_library == "candidate":
        files.append("commit.csv")
        table = np.genfromtxt(folder / "commit.csv", names=True, delimiter=",")
        if (not np.array_equal(stamp_ns(table["stamp"]), tum_ns(folder / "aft_mapped_to_init.tum"))
                or not np.array_equal(stamp_ns(table["stamp"][table["paired"] == 1]), times)):
            raise ValueError(f"commit timestamp {folder}")
        result.update(commits(table, receipt))
    result["sha256"] = {name: sha256_file(folder / name) for name in files}
    return result


def reference(data, seq):
    if seq in ("Dynamic01", "Dynamic03"):
        return data / "cache/slam_baselines" / ("M3DGR_" + seq)
    name = "M3DGR_Corridor02" if seq == "Corridor02" else seq
    return data / "runs/livo-replay-evidence/20261216-sensors" / name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="项目数据目录")
    parser.add_argument("out", type=Path, help="独立批次目录")
    parser.add_argument("groups", choices=("matrix", "long", "probe"), nargs="+")
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to((args.data / "runs").resolve()):
        parser.error("结果必须在数据卷")
    for group in args.groups:
        keys = [k for k in KEYS if group != "probe" or k != "audit"]
        sequences = {"matrix": SEQUENCES, "long": ["Corridor02"], "probe": ["Dynamic01"]}
        for seq in sequences[group]:
            dirs = {key: args.out / group / seq / key for key in keys}
            sensors = reference(args.data, seq)
            result = score(seq, dirs, sensors)
            result.update(reference_root=str(sensors), audit={}, equal={})
            for key, folder in dirs.items():
                lib = "control" if key == "early" and group != "probe" else "candidate"
                result["audit"][key] = audit(folder, args.out, lib)
            for i, j in [("early", "audit"), ("late", "preview"), ("early", "late")]:
                if j not in dirs:
                    continue
                m = result["audit"]
                result["equal"][i + "_" + j] = {f: m[i]["sha256"][f] == m[j]["sha256"][f] for f in FILES}
            if not all(result["equal"].get("early_audit", {}).values()):
                raise ValueError(f"control equivalence failed {seq}")
            path = args.out / "scores" / f"{group}-{seq}.json"
            path.parent.mkdir(exist_ok=True)
            atomic_write_json(path, result, indent=2, ensure_ascii=False, allow_nan=False)
            print(group, seq, {k: all(v.values()) for k, v in result["equal"].items()})
    if set(args.groups) == {"matrix", "long", "probe"}:
        def git(*cmd):
            return subprocess.check_output(["git", *cmd], text=True).strip()
        results = sorted((args.out / "scores").glob("*.json"))
        manifest = dict(
            branch=git("branch", "--show-current"), commit=git("rev-parse", "HEAD"),
            changes=git("status", "--porcelain"), report="experiments/livo-map-commit-order/REPORT.md",
            scores={str(p.relative_to(args.out)): sha256_file(p) for p in results},
            inputs="逐臂 receipt.json 含原 MCAP、实际输入帧与时间、二进制和标定摘要，配置见同目录 YAML",
            references="评分 JSON 内 reference_root、references、窗口摘要和实际输出覆盖",
            coordinates="秒制原始传感器时钟，局部激光惯性世界系下 IMU 位姿，参考按序列独立对齐",
            archive="本批次原位留存，独立备份未验证，源码和复现入口见 Git 报告",
            qa="qa 目录另载受测 SHA 与独立 LF 日志", replay_and_score="complete",
        )
        atomic_write_json(args.out / "manifest.json", manifest, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
