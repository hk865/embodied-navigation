"""按预定取样的完整分母和有参考图像子集分别评分。恢复与大幅恶化均按段末时刻统计。"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file, load_json
from score_feedback import reference, position_mm


def errors(poses, truth):
    """计算估计轨迹相对参考轨迹的位置与姿态误差。"""
    angles = Rotation.from_matrix(poses[:, :3, :3].transpose(0, 2, 1) @ truth[:, :3, :3]).magnitude()
    return np.column_stack([position_mm(poses, truth), np.degrees(angles)])


def evaluate(source, folder, out):
    """分别统计全部采样段和有图像参考的恢复结果。"""
    rows, details = {}, {}
    for visit in "BCD":
        path = folder/(visit+".npz")
        if load_json(path.with_suffix(".json"))["sha256"] != sha256_file(path):
            raise ValueError("扰动实验的收据与文件内容不一致")
        with np.load(path) as raw:
            t = reference(source, visit)[raw["starts"]+15]
            has = raw["counts"][:, 0, 0, 0] >= 8
            for m in ["prior", *raw["methods"]]:
                e = errors(raw[m][:, -1], t)
                rows.setdefault(str(m), []).append(np.column_stack([e, has]))
                details[visit+"_"+m] = e.tolist()
    combined = {k: np.concatenate(v) for k, v in rows.items()}
    result = {}
    for name, all_rows in combined.items():
        result[name] = {}
        for group in ("all", "visible", "other"):
            mask = np.ones(len(all_rows), bool) if group == "all" else ((all_rows[:, 2] > 0) == (group == "visible"))
            mm, angle, _ = all_rows[mask].T
            before = combined["geometry"][mask, 0]
            result[name][group] = dict(n=len(mm), recovered=int(np.sum((mm <= 10.) & (angle <= .25))),
                                       worse=int((mm > before+10.).sum()), improved=int((mm < before-10.).sum()),
                                       median_mm=float(np.median(mm)), p95_mm=float(np.percentile(mm, 95)),
                                       median_deg=float(np.median(angle)), peak_mm=float(mm.max()))
        v = result[name]["visible"]
        print(name, result[name]["all"]["recovered"], v["recovered"], v["n"], round(v["median_mm"], 2),
              round(v["median_deg"], 3), result[name]["all"]["worse"], result[name]["all"]["improved"])
    atomic_write_json(out, dict(metrics=result, segments=details), indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("source", "folder", "out"):
        parser.add_argument(item, type=Path)
    evaluate(**vars(parser.parse_args()))
