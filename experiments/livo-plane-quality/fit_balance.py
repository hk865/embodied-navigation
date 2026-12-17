"""从两段既有 P0 的首轮矩交叉拟合分层斜率，导出双向调权表和方向核验。"""

import argparse
import math
from pathlib import Path

import calibrate
from embodied_navigation.common.runtime_io import atomic_write_json, atomic_write_text, sha256_file


MODES = {1: "QN", 2: "QP", 3: "QG", 4: "QH"}
CAP = .2


def quality(mode, key):
    _, n, p, _, t = key
    h = (1.5, 3., 1.5, 0.)[t]
    return (n/3, p/3, (n+p)/6, (n+p+h)/9)[mode-1]


def regress(mode, full, groups, s):
    """同一细箱内 q 不变，故按行数和矩直接还原带截距的逐行回归。"""
    samples = [(quality(mode, k), x) for k, x in full.items() if k[0] == s]
    rows = sum(x.rows for _, x in samples)
    count = groups.get((s, 0, 0, 0, 0), 0)
    levels = len({q for q, _ in samples})
    result = dict(rows=rows, groups=count, q_levels=levels, slope=None, intercept=None)
    if not rows:
        return result
    q_mean = math.fsum(q*x.rows for q, x in samples)/rows
    s_mean = math.fsum(x.sum_s for _, x in samples)/rows
    excess = math.fsum(x.sum_r2-x.sum_s for _, x in samples)/rows
    result.update(mean_q=q_mean, mean_S_m2=s_mean)
    if levels > 1:
        xx = math.fsum(x.rows*(q-q_mean)**2 for q, x in samples)
        xy = math.fsum((q-q_mean)*(x.sum_r2-x.sum_s-x.rows*excess) for q, x in samples)
        slope = xy/(xx*s_mean)
        result.update(slope=slope, intercept=excess/s_mean-q_mean*slope)
    return result


def train_beta(s, fit):
    """只用训练段系数，未见、排序无变化和开口层均保持原始精度。"""
    if s == 6 or fit["slope"] is None:
        return 0.
    g = fit["groups"]
    return max(0., min(CAP, -fit["slope"]*g/(g+calibrate.SHRINK)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dst", type=Path, help="含既有 matrix/<序列>/P0 的实验目录")
    root = parser.parse_args().dst
    out = root / "balance"
    out.mkdir(exist_ok=True)
    slopes, hashes, results = {}, {}, {}
    for seq in calibrate.TRAIN:
        folder = root / "matrix" / seq / "P0"
        grouped, groups = calibrate.load(folder)
        # 模式 6 只按原预测标准差分层，取这里的去重面帧数，不能累加细箱。
        slopes[seq] = {(m, s): regress(m, grouped[5], groups[6], s)
                       for m in MODES for s in range(7)}
        hashes[seq] = {name: sha256_file(folder / name) for name in ("quality.csv", "groups.csv")}
    for target, train in calibrate.TRAIN.items():
        records, lines = [], []
        for (mode, s), fit in slopes[train].items():
            beta = train_beta(s, fit)
            lines.append(f"{mode} {s} {beta:.17g}\n")
            held = slopes[target][mode, s]
            agrees = held["slope"] < 0 if beta > 0 and held["slope"] is not None else None
            records.append(dict(mode=mode, arm=MODES[mode], s=s, beta=beta, train=fit,
                                held_out=held, direction_confirmed=agrees))
        path = out / (target + ".txt")
        atomic_write_text(path, "".join(lines))
        results[target] = dict(train=train, target=target, model_sha256=sha256_file(path),
                               layers=records)
    scripts = {p.name: sha256_file(p) for p in (Path(__file__), Path(calibrate.__file__))}
    payload = dict(results=results, source_sha256=hashes, script_sha256=scripts,
                   shrink_groups=calibrate.SHRINK, cap=CAP,
                   metric="斜率为相对超额方差对质量排序的逐行回归系数。仅对已启用且留出斜率可估的层核对负方向。")
    atomic_write_json(out / "fit.json", payload, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
