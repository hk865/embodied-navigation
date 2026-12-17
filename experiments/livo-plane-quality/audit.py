"""核验 P 系列交叉标定、真实回放和评分，仅写入 p_manifest.json。"""

import argparse
import hashlib
from pathlib import Path
import subprocess

import numpy as np

from calibrate import LABEL, LIMIT, TRAIN, fit, load
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.probability_map import map_query, trajectory_score


HERE = Path(__file__).resolve().parent
FILES = ("windows.csv", "image_updates.csv", "aft_mapped_to_init.tum",
         "post_vio_odometry.tum", "planes.bin")


def check(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def model(root, seq, calibration):
    """表以评测序列命名。只从另一序列 P0 原始统计重建，逐值核对。"""
    train = TRAIN[seq]
    meta = calibration["results"][seq]
    path = root / "models" / (seq + ".txt")
    check(meta["train"] == train and meta["test"] == seq, path)
    check(sha256_file(path) == meta["model_sha256"], path)
    source = root / "matrix" / train / "P0"
    stamps = calibration["source_sha256"][train]
    for name in ("quality.csv", "groups.csv", "receipt.json", "frontend.yaml"):
        check(sha256_file(source / name) == stamps[name], source / name)
    table = fit(*load(source))
    values = np.loadtxt(path, ndmin=2)
    expected = np.array([[m, *key, a] for (m, key), a in sorted(table.items())])
    check(len(table) == meta["model_entries"] and np.array_equal(values, expected), path)
    return dict(train=train, path=str(path.relative_to(root)), sha256=meta["model_sha256"],
                entries=len(table), recomputed=True, source_sha256=stamps,
                positive_bins={LABEL[m]: int(((values[:, 0] == m) & (values[:, -1] > 0)).sum())
                               for m in LABEL if m})


def history(folder, frames):
    """仅 P0 保存平面编号的最后一次匹配版本，不能当成当前全部在树表面。"""
    path = folder / "matched_planes.csv"
    x = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    ids, version, layer, size, frozen, visits, _, _ = x.T
    check(np.isfinite(x).all() and np.all(x[:, :6] == np.floor(x[:, :6]))
          and np.all(np.diff(ids) > 0) and np.all(version > 0) and np.all(size > 0)
          and np.all(layer >= 0) and np.isin(frozen, (0, 1)).all()
          and np.all((visits >= 0) & (visits < frames)), path)
    layers = {}
    for level in np.unique(layer):
        selected = layer == level
        layers[str(int(level))] = dict(count=int(selected.sum()), frozen=int(frozen[selected].sum()),
                                       visited=int((visits[selected] > 0).sum()))
    return dict(count=len(x), frozen=int(frozen.sum()), layers=layers, sha256=sha256_file(path))


def scales(folder, mode, frames):
    path = folder / "scales.csv"
    x = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    frame, modes, rows, changed, frozen, known, weights, extra, visits = x.T
    check(np.isfinite(x).all() and np.array_equal(frame, np.arange(1, frames+1))
          and np.all(modes == mode) and np.all(x[:, :6] == np.floor(x[:, :6]))
          and np.all((visits >= 0) & (visits == np.floor(visits))), path)
    for field in (changed, frozen, known):
        check(np.all((field >= 0) & (field <= rows)), path)
    check(np.all((weights <= rows) & (weights >= rows-changed)) and
          np.all((extra >= 0) & (extra <= changed*LIMIT+1e-10)) and
          np.array_equal(extra > 0, changed > 0) and np.array_equal(weights < rows, changed > 0), path)
    check(known[0] == visits[0] == 0 and (mode or not changed.any()), path)
    total = int(rows.sum())
    first = dict(rows=int(rows[0]), changed=int(changed[0]), frozen=int(frozen[0]),
                 known=int(known[0]), visits=int(visits[0]), weight_sum=float(weights[0]))
    return dict(rows=total, changed=int(changed.sum()), mean=float(weights.sum()/total),
                changed_fraction=float(changed.sum()/total), frozen=int(frozen.sum()),
                known=int(known.sum()), visits=int(visits.sum()), first=first,
                mean_extra_mm2=float(extra.sum()*1e6/total), scales_sha256=sha256_file(path))


def audit(root, seq, calibration, libraries, binary):
    base = root / "matrix" / seq
    path = root / "evaluation" / (seq + ".json")
    score = load_json(path)
    check(score["sequence"] == seq and score["expected_calibration_sequence"] == TRAIN[seq], path)
    rules = {"render.so": root / "render.so",
             "livo-revisit-weight/evaluate.py": HERE.parent / "livo-revisit-weight/evaluate.py",
             "map_query.py": map_query.__file__, "trajectory_score.py": trajectory_score.__file__}
    # 后续 Q 实验共用入口，P 的实际评分器以原矩阵提交为准。
    revision = (root / "matrix.sha").read_text().strip()
    original = subprocess.check_output(["git", "show", revision + ":experiments/livo-plane-quality/evaluate.py"])
    expected = {k: sha256_file(f) for k, f in rules.items()}
    expected["evaluate.py"] = hashlib.sha256(original).hexdigest()
    check(score["rules"] == expected, "评分来源不符")
    trained = model(root, seq, calibration)
    baseline, ref = trajectory_score._verified(base / "ref")
    checks = score["checks"]["sha256"]
    arms = {}
    for mode, arm in [(-1, "ref"), *sorted(LABEL.items())]:
        folder = base / arm
        identity, meta = trajectory_score._verified(folder)
        check(identity == baseline and meta["cpu"] == [0, 1, 2, 3]
              and meta["config"]["seconds"] == 30 and meta["binary"] == binary, folder)
        check(meta["library"] == libraries["control" if mode < 0 else "quality"], folder)
        config = dict(ref["config"])
        if mode > 0:
            config.update(quality_mode=mode, quality_model=str(root / trained["path"]))
        check(meta["config"] == config, folder / "frontend.yaml")
        for f in (*FILES, "receipt.json"):
            check(sha256_file(folder / f) == checks[arm][f], folder / f)
        n = meta["aft_mapped_to_init"]["n"]
        for stage in trajectory_score.STAGES:
            check(len(trajectory_score._load(folder / (stage + ".tum"))) == meta[stage]["n"], folder)
        timing = np.genfromtxt(folder / "processing.csv", names=True, delimiter=",")
        for stage in (1, 2):
            costs = timing["cost_ms"][timing["stage"] == stage]
            check(np.allclose(np.percentile(costs, [50, 95, 99, 100]),
                              meta["timing_ms"][str(stage)], rtol=1e-10), folder)
        row = dict(frames=n, lio_p95_ms=meta["timing_ms"]["2"][1],
                   vio_p95_ms=meta["timing_ms"]["1"][1], elapsed_s=meta["elapsed_s"],
                   rss_kib=meta["peak_child_kib"], sha256=checks[arm]["receipt.json"])
        if mode >= 0:
            row.update(scales(folder, mode, n))
            row["identical_to_P0"] = [f for f in FILES if checks[arm][f] == checks["P0"][f]]
            if mode == 0:
                row["matched_planes"] = history(folder, n)
            else:
                row["model_sha256"] = trained["sha256"]
        arms[arm] = row
    check(all(checks["ref"][f] == checks["P0"][f] for f in FILES), f"旁观不等价 {seq}")
    return dict(arms=arms, model=trained, ref_P0_identical=FILES, score=sha256_file(path),
                csv_sha256=sha256_file(path.with_suffix(".csv")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dst", type=Path)
    root = parser.parse_args().dst.resolve()
    models = root / "models/scores.json"
    calibration = load_json(models)
    check(calibration["script_sha256"] == sha256_file(HERE / "calibrate.py"), models)
    libraries = {k: sha256_file(root / "base/frozen" / k / "libfast_livo2_core.so")
                 for k in ("control", "quality")}
    binary = sha256_file(root / "base/install/fast_livo2_ros/lib/fast_livo2_ros/fastlivo_mapping")
    records = {seq: audit(root, seq, calibration, libraries, binary) for seq in TRAIN}
    manifest = dict(branch="exp/livo-revisit-weight", code_commit=(root / "code.sha").read_text().strip(),
                    matrix_commit=(root / "matrix.sha").read_text().strip(),
                    audit_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    audit_sha256=sha256_file(__file__), models_sha256=sha256_file(models),
                    binary=binary, libraries=libraries, report="experiments/livo-plane-quality/REPORT.md",
                    entry="experiments/livo-plane-quality/matrix.sh",
                    inputs="matrix/<seq>/<arm>/{receipt.json,frontend.yaml,camera.yaml}",
                    ground_truth="cache/slam_baselines/M3DGR_<seq>/gt.tum",
                    coordinates="camera_init，ROS 消息时标，位置采用无尺度 SE(3) 对齐",
                    backup="本地 Git 与数据卷，未额外备份", records=records, status="complete")
    atomic_write_json(root / "p_manifest.json", manifest, indent=2, ensure_ascii=False, allow_nan=False)
    for seq, bundle in records.items():
        for arm, row in bundle["arms"].items():
            print(seq, arm, row.get("changed"), row.get("mean"), row["lio_p95_ms"], row["rss_kib"])


if __name__ == "__main__":
    main()
