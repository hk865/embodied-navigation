"""从训练端逐帧矩估计平面跨扫描稳定性。留出点仅评估，不参与挑选。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from static_evaluate import summary
from static_planes import plane_statistics


def scan_sensitivity(cells, pairs, moments, radius=0.20):
    """整扫留一，估计法向两维扰动与质心处法向偏移的三维离散程度。"""
    total = np.zeros((int(pairs[:, 0].max()) + 1, 10))
    np.add.at(total, pairs[:, 0], moments)
    count = np.bincount(pairs[:, 0])
    cells = cells[count[cells] >= 4]
    local = np.full(len(count), -1, int)
    local[cells] = np.arange(len(cells))
    keep = local[pairs[:, 0]] >= 0
    ids = local[pairs[keep, 0]]
    mu, _, eigen, axes = plane_statistics(total[cells])
    removed = total[cells[ids]] - moments[keep]
    centers, _, values, vectors = plane_statistics(removed)
    # 退化到一条线的拟合无法辨识法向，不能当作稳定样本。
    valid = np.ones(len(cells), bool)
    valid[ids[values[:, 1] - values[:, 0] <= 1e-4]] = False
    normal = vectors[:, :, 0].copy()
    normal[np.sum(normal * axes[ids, :, 0], axis=1) < 0] *= -1
    tilt = np.einsum("ij,ijk->ik", normal, axes[ids, :, 1:])
    offset = np.sum(normal * (mu[ids] - centers), axis=1)
    delta = np.column_stack((tilt, offset))
    k = count[cells]
    mean = np.zeros((len(cells), 3))
    np.add.at(mean, ids, delta)
    delta -= (mean / k[:, None])[ids]
    spread = np.zeros((len(cells), 3, 3))
    np.add.at(spread, ids, np.einsum("ij,ik->ijk", delta, delta))
    spread *= ((k - 1) / k)[:, None, None]
    # 在半径给定的切平面圆周上平均残差方差，角度项由米制半径换算。
    risk = spread[:, 2, 2] + 0.5 * radius**2 * (spread[:, 0, 0] + spread[:, 1, 1])
    return dict(cell=cells[valid], risk=risk[valid], scatter=eigen[valid, 0], scan_counts=k[valid],
                center=mu[valid], normal=axes[valid, :, 0], jackknife=spread[valid])


def _balanced(jac, cost):
    """在法向主轴、力臂主轴和相对符号相同的组内保留成本较低的一半。"""
    row = np.arange(len(cost))
    axis = np.argmax(np.abs(jac[:, :3]), axis=1)
    torque = np.argmax(np.abs(jac[:, 3:]), axis=1)
    sign = jac[row, axis] * jac[row, torque + 3] < 0
    group = 6 * axis + 2 * torque + sign
    chosen, odd = [], []
    for key in np.unique(group):
        ids = np.flatnonzero(group == key)
        order = ids[np.argsort(cost[ids], kind="stable")]
        chosen.extend(order[:len(ids)//2])
        if len(ids) % 2:
            odd.append(int(order[len(ids)//2]))
    chosen.extend(sorted(odd, key=lambda i: cost[i])[:len(odd)//2])
    return np.array(chosen, dtype=int)


def select_planes(stat):
    """固定面数预算。比较厚度、整扫敏感性与六自由度信息增益排序。"""
    center, normal = stat["center"], stat["normal"]
    if len(center) < 2:
        # 只有两次准入激光的时窗没有可比较面元，保留零覆盖和缺测。
        arms = ("all", "scatter", "sensitivity", "sum", "balanced", "diverse")
        return {key: np.empty(0, dtype=int) for key in arms}, dict.fromkeys(arms)
    scale = np.sqrt(np.mean(np.sum(center**2, axis=1)))
    jac = np.column_stack((normal, np.cross(center, normal) / scale))
    cost = stat["scatter"] + stat["risk"]
    half = len(cost) // 2
    selected = dict(all=np.arange(len(cost)))
    for key, values in (("scatter", stat["scatter"]), ("sensitivity", stat["risk"]), ("sum", cost)):
        selected[key] = np.argsort(values, kind="stable")[:half]
    selected["balanced"] = _balanced(jac, cost)
    # 激光噪声常数沿用几何对照的 3 cm。用每个面元一条点面约束，避免点密度优势。
    weighted = jac / np.sqrt(1 + cost[:, None] / 0.03**2)
    inverse = np.eye(6)
    ids = []
    for _ in range(half):
        projected = weighted @ inverse
        gain = np.sum(projected * weighted, axis=1)
        gain[ids] = -np.inf
        i = int(np.argmax(gain))
        ids.append(i)
        inverse -= np.outer(projected[i], projected[i]) / (1 + gain[i])
    selected["diverse"] = np.array(ids)
    # 无权单位法向的矩阵只评估方向覆盖，不能推导轨迹精度。
    minima = {k: float(np.linalg.eigvalsh(jac[idx].T @ jac[idx] / len(idx))[0]) for k, idx in selected.items()}
    return selected, minima


def evaluate(source, output):
    """用训练帧的统计矩筛选稳定平面，再独立评估留出点。"""
    output.mkdir(parents=True, exist_ok=False)
    data = sorted(source.glob("start-*.npz"))
    if not data:
        raise FileNotFoundError(source)
    windows, records = {}, {}
    for path in data:
        with np.load(path, allow_pickle=False) as f:
            cells = f["valid_cells"]
            stat = scan_sensitivity(cells, f["cell_frame"], f["moments"])
            slots = np.searchsorted(cells, stat["cell"])
            np.testing.assert_allclose(f["center"][slots], stat["center"], atol=1e-10)
            selected, minima = select_planes(stat)
            # 先冻结训练集的选择和不确定性，再打开留出关联和误差。
            np.savez_compressed(output / path.name, **stat, **{"use_" + k: slots[val] for k, val in selected.items()})
            labels, residual, scans = f["label"], f["error_mm"][0], len(f["training_scans"])
        table = {}
        for k, ids in selected.items():
            e = residual[np.isin(labels, slots[ids])]
            table[k] = dict(planes=len(ids), min_eigen=minima[k], **summary(e, np.isfinite(e)))
            records.setdefault(k, []).append(e)
        windows[path.stem] = dict(source=sha256_file(path), selected=sha256_file(output / path.name),
                                  input_planes=len(cells), test_points=len(labels), admitted=scans,
                                  arms=table)
    pooled = {}
    for k, rows in records.items():
        all_errors = np.concatenate(rows)
        table = [w["arms"][k] for w in windows.values()]
        supported = [x["min_eigen"] for x in table if x["min_eigen"] is not None]
        pooled[k] = dict(planes=sum(x["planes"] for x in table), supported_windows=len(supported),
                         total_test_points=sum(w["test_points"] for w in windows.values()),
                         median_min_eigen=float(np.median(supported)) if supported else None,
                         **summary(all_errors, np.isfinite(all_errors)))
    atomic_write_json(output / "scores.json", dict(windows=windows, pooled=pooled), indent=2, allow_nan=False)
    for key, row in pooled.items():
        print(key, *(row.get(k) for k in ("planes", "n", "mae", "rmse", "worst_5pct_rmse", "median_min_eigen")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gap-archive", type=Path, help="先用互斥九窗建立新的训练矩与留出表")
    args = parser.parse_args()
    if args.gap_archive:
        from static_appearance import GAPS
        from static_archive import Archive
        from static_evaluate import evaluate_window

        args.source.mkdir(parents=True, exist_ok=False)
        archive = Archive(args.gap_archive)
        for start, cut in GAPS:
            evaluate_window(archive, start, cut, args.source / f"start-{start}.npz")
    evaluate(args.source, args.output)
