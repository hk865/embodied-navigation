"""按公共协议评价平面质量实验，分组共同评分，原控制只参与旁观等价核验。"""

import argparse
from pathlib import Path
from runpy import run_path

from embodied_navigation.common.runtime_io import atomic_write_json, atomic_write_text, sha256_file
from embodied_navigation.localization_mapping.probability_map import map_query, trajectory_score


ARMS = ("P0", "P1", "P2", "P3", "P4", "P5", "PR")
CALIBRATION = {"Dynamic03": "Dynamic01", "Dynamic01": "Dynamic03"}
SHARED = Path(__file__).resolve().parents[1] / "livo-revisit-weight" / "evaluate.py"


def evaluate(data, dst, target, seq, render, rules, shared, arms):
    base = dst / "matrix" / seq
    folders = {arm: base / arm for arm in arms}
    # 旧接口用 A 指代旁观臂。仅在函数调用时为 P0 起别名，路径始终取本轮矩阵。
    paths = {"A" if a == "P0" else a: p for a, p in folders.items()}
    checks = shared["verify"](base, paths, False)
    files = checks["ref_P0_identical"] = checks.pop("ref_A_identical")
    hashes = checks["sha256"]
    hashes["P0"] = hashes.pop("A")
    checks["identical_to_P0"] = {
        a: [name for name in files if hashes[a][name] == hashes["P0"][name]] for a in arms[1:]
    }
    sensors = data / "cache/slam_baselines" / ("M3DGR_" + seq)
    pose = trajectory_score.score(seq, folders, sensors)
    group = tuple(paths)
    mapping = shared["maps"](data, paths, target, seq, render, (group,))[group]
    for sensor in ("avia", "depth"):
        mapping[sensor]["P0"] = mapping[sensor].pop("A")
    csv_text = shared["table"](pose, {arms: mapping}, False)
    payload = dict(sequence=seq, expected_calibration_sequence=CALIBRATION[seq], checks=checks,
                   rules=rules, pose=pose, mapping=mapping)
    atomic_write_json(target / (seq + ".json"), payload, indent=2, ensure_ascii=False, allow_nan=False)
    atomic_write_text(target / (seq + ".csv"), csv_text)
    print(seq, csv_text, sep="\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="含 runs 和 cache 的项目数据根目录")
    parser.add_argument("dst", type=Path, help="平面质量实验目录，含 matrix 和 render.so")
    parser.add_argument("sequence", nargs="?", choices=tuple(CALIBRATION))
    parser.add_argument("--balance", action="store_true", help="另算双向加权的共同可见集合")
    args = parser.parse_args()
    arms = ("P0", "QN", "QP", "QG", "QH") if args.balance else ARMS
    shared = run_path(str(SHARED))
    lib = args.dst / "render.so"
    render = map_query.renderer(lib)
    rules = {f.name: sha256_file(f) for f in (Path(__file__), Path(map_query.__file__),
                                             Path(trajectory_score.__file__), lib)}
    rules["livo-revisit-weight/evaluate.py"] = sha256_file(SHARED)
    target = (args.dst / "balance" if args.balance else args.dst) / "evaluation"
    target.mkdir(exist_ok=True)
    for seq in ((args.sequence,) if args.sequence else CALIBRATION):
        evaluate(args.data, args.dst, target, seq, render, rules, shared, arms)


if __name__ == "__main__":
    main()
