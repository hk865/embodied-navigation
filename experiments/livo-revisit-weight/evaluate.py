"""核验旁观臂，沿用公共回放的位置和留出测距协议，仅保留汇总。"""

import argparse
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory

from embodied_navigation.common.runtime_io import atomic_write_json, atomic_write_text, sha256_file
from embodied_navigation.localization_mapping.probability_map import map_query, trajectory_score


SEQUENCES = ("Dynamic03", "Dynamic01")
ARMS = ("A", "B", "C")
JOINT_GROUPS = ("ABC", "BD", "CE")


def verify(base, folders, joint):
    """收据核对输入，不把运行耗时视为输入字段。控制臂仅用来检查旁观等价性。"""
    baseline, receipt = trajectory_score._verified(base / "ref")
    keys = ("imu", "lidar", "image", "first_ns", "last_ns")
    result = {"input": {k: receipt["input"][k] for k in keys}, "sha256": {}}
    files = ("windows.csv", "image_updates.csv", "aft_mapped_to_init.tum",
             "post_vio_odometry.tum", "planes.bin")
    for arm, folder in {"ref": base / "ref", **folders}.items():
        identity, meta = trajectory_score._verified(folder)
        if identity != baseline or meta["config"]["seconds"] != 30:
            raise ValueError(f"输入、核组、回放时长或公共配置不一致 {folder}")
        result["sha256"][arm] = {f: sha256_file(folder / f) for f in (*files, "receipt.json")}
    for f in files:
        if result["sha256"]["ref"][f] != result["sha256"]["A"][f]:
            raise ValueError(f"旁观臂与控制不一致 {base} {f}")
    result["ref_A_identical"] = list(files)
    if joint:
        result["original_sha256"] = {}
        for arm in ARMS:
            previous = base / arm
            identity, meta = trajectory_score._verified(previous)
            if identity != baseline or meta["config"]["seconds"] != 30:
                raise ValueError(f"原批次输入、核组或时长不一致 {previous}")
            original = {f: sha256_file(previous / f) for f in (*files, "receipt.json")}
            for f in files:
                if original[f] != result["sha256"][arm][f]:
                    raise ValueError(f"追加臂与原批次不一致 {previous} {f}")
            result["original_sha256"][arm] = original
        result["original_identical"] = {arm: list(files) for arm in ARMS}
    return result


def maps(data, folders, target, seq, render, groups):
    """每个传感器一次解码，各组复用预测，再分别求共同可见集。"""
    runs = data / "runs"
    sources = {
        "avia": (map_query.Laser, runs / "livo-replay-evidence/20261216-sensors" /
                 ("M3DGR_" + seq) / "avia.npz"),
        "depth": (map_query.Depth, runs / "livo-joint-frontend/20261216-closed-loop/depth" /
                  (seq + ".npz")),
    }
    stamps = {arm: [t for t, _ in map_query.snapshots(d / "planes.bin")]
              for arm, d in folders.items()}
    if not stamps["A"] or any(t != stamps["A"] for t in stamps.values()):
        raise ValueError(f"快照缺失或时间不同 {seq}")
    gap = 1.
    result = {g: {"gap_s": gap, "snapshot_stamps": stamps["A"]} for g in groups}
    for sensor, (reader, path) in sources.items():
        with TemporaryDirectory(dir=target) as tmp:
            source = reader(path)
            paths = {a: Path(tmp) / (a + ".npz") for a in folders}
            for arm, folder in folders.items():
                map_query.predict(folder, source, render, gap, paths[arm])
            checksum = sha256_file(path)
            for group in groups:
                summary = map_query.summarize({arm: paths[arm] for arm in group})
                summary["source_sha256"] = checksum
                result[group][sensor] = summary
            del source
    return result


def table(pose, mapping, joint):
    """位置参考没有姿态真值，表中相对指标是对齐后世界系位移误差。"""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow((["map_group"] if joint else []) +
                    ["arm", "stage", "common_n", "rmse_mm", "delta1s_mm", "delta5s_mm",
                     "sensor", "views", "rays", "coverage", "hit10cm", "common_rays", "common_median_mm"])
    for group, scores in mapping.items():
        prefix = [group] if joint else []
        for arm in group:
            for stage in trajectory_score.STAGES:
                p = pose[stage][arm]["common"]
                for sensor in ("avia", "depth"):
                    summary = scores[sensor]
                    m = summary[arm]
                    writer.writerow(prefix + [
                        arm, stage, p["n"], p["rmse_mm"], p["delta1s_mm"], p["delta5s_mm"],
                        sensor, summary["views"], summary["rays"], m["coverage"], m["hit"],
                        m["common"]["n"], m["common"]["median_mm"]])
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="项目数据根目录，含 runs 和 cache")
    parser.add_argument("out", type=Path, help="本次运行目录，含 matrix 和 render.so")
    parser.add_argument("sequence", nargs="?", choices=SEQUENCES)
    parser.add_argument("--joint", action="store_true", help="核验首批后，评分追加的五臂及三组地图")
    args = parser.parse_args()
    batch = args.out / "joint" if args.joint else args.out
    target = batch / "evaluation"
    arms = (*ARMS, "D", "E") if args.joint else ARMS
    groups = JOINT_GROUPS if args.joint else ("ABC",)
    lib = args.out / "render.so"
    render = map_query.renderer(lib)
    rules = {f.name: sha256_file(f) for f in (Path(__file__), Path(map_query.__file__),
                                             Path(trajectory_score.__file__), lib)}
    target.mkdir(exist_ok=True)
    for seq in ((args.sequence,) if args.sequence else SEQUENCES):
        base = args.out / "matrix" / seq
        folders = {arm: batch / "matrix" / seq / arm for arm in arms}
        checks = verify(base, folders, args.joint)
        sensors = args.data / "cache/slam_baselines" / ("M3DGR_" + seq)
        pose = trajectory_score.score(seq, folders, sensors)
        mapping = maps(args.data, folders, target, seq, render, groups)
        payload = dict(sequence=seq, checks=checks, rules=rules, pose=pose,
                       mapping=mapping if args.joint else mapping["ABC"])
        csv_text = table(pose, mapping, args.joint)
        atomic_write_json(target / (seq + ".json"), payload, indent=2, ensure_ascii=False, allow_nan=False)
        atomic_write_text(target / (seq + ".csv"), csv_text)
        print(seq, csv_text, sep="\n", flush=True)


if __name__ == "__main__":
    main()
