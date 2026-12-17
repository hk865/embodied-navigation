"""核对帧序与两种重访计数，记录实际加权范围、代价和复现来源。"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file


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
            or not np.all(log["mode"] == mode) or log[0]["used_down"] != 0
            or not np.allclose(log["stamp"], pose[:, 0], atol=1e-6, rtol=0)):
        raise ValueError(f"帧序或模式异常 {folder}")
    total = int(sum(log["rows"]))
    expected = log[("rows", "cell_wsum", "plane_wsum")[mode]]
    down = (0, log["cell_down"], log["plane_down"])[mode]
    if (not np.array_equal(expected, log["weight_sum"]) or not np.all(log["used_down"] == down)
            or not np.all(log["weight_sum"] >= .25*log["rows"])):
        raise ValueError(f"末轮权重不一致 {folder}")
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
    root = p.parse_args().out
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
    for seq in ("Dynamic03", "Dynamic01"):
        path = root / "evaluation" / (seq + ".json")
        records = {arm: audit(root / "matrix" / seq / arm, i-1)
                   for i, arm in enumerate(("ref", "A", "B", "C"))}
        manifest["records"][seq] = dict(arms=records, score=sha256_file(path))
        for arm, r in records.items():
            print(seq, arm, r)
    atomic_write_json(root / "manifest.json", manifest, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
