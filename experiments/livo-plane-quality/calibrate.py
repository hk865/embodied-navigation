"""在另一序列标定超额方差，固定首轮已关联行比较各模式的留出矩预测。"""

import argparse
import csv
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from embodied_navigation.common.runtime_io import atomic_write_json, atomic_write_text, sha256_file


TRAIN = {"Dynamic01": "Dynamic03", "Dynamic03": "Dynamic01"}
FIELDS = "snpvt"
MODES = {6: "s", 1: "sn", 2: "sp", 3: "snp", 4: "snpv", 5: "snpvt"}
LABEL = {6: "PR", **{m: f"P{m}" for m in range(6)}}
LIMIT = .003
SHRINK = 100


@dataclass
class Moments:
    rows: int = 0
    sum_r2: float = 0.
    sum_s: float = 0.
    sum_r: float = 0.
    sum_r4: float = 0.

    def add(self, other):
        self.rows += other.rows
        self.sum_r2 += other.sum_r2
        self.sum_s += other.sum_s
        self.sum_r += other.sum_r
        self.sum_r4 += other.sum_r4

    def excess(self):
        return (self.sum_r2 - self.sum_s) / self.rows

    def describe(self):
        return dict(rows=self.rows, signed_mean_mm=1e3*self.sum_r/self.rows,
                    rms_mm=1e3*math.sqrt(self.sum_r2/self.rows),
                    predicted_rms_mm=1e3*math.sqrt(self.sum_s/self.rows),
                    mean_excess_mm2=1e6*self.excess(), mean_r4_mm4=1e12*self.sum_r4/self.rows)


def project(key, fields):
    return tuple(i if name in fields else 0 for name, i in zip(FIELDS, key))


def collapse(full, fields):
    """行的矩可加，面帧计数不随这些矩合并。"""
    result = defaultdict(Moments)
    for key, moments in full.items():
        result[project(key, fields)].add(moments)
    return dict(result)


def read_key(row):
    key = tuple(int(row[c]) for c in FIELDS)
    if not 0 <= key[0] < 7 or any(i not in range(4) for i in key[1:]):
        raise ValueError(f"分箱下标越界 {key}")
    return key


def load(folder):
    full = {}
    with (folder / "quality.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = read_key(row)
            values = [float(row[c]) for c in ("sum_r2", "sum_s", "sum_r", "sum_r4")]
            item = Moments(int(row["rows"]), *values)
            if (key in full or item.rows < 1 or not all(map(math.isfinite, values))
                    or item.sum_s <= 0 or min(item.sum_r2, item.sum_r4) < 0):
                raise ValueError(f"矩统计异常 {folder} {key}")
            full[key] = item
    if not full:
        raise ValueError(f"首轮没有可标定行 {folder}")
    groups = {m: {} for m in MODES}
    with (folder / "groups.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            mode, key = int(row["mode"]), read_key(row)
            if mode not in MODES or key in groups[mode]:
                raise ValueError(f"未知模式或重复面帧计数 {folder} {mode} {key}")
            groups[mode][key] = int(row["groups"])
    grouped = {m: collapse(full, fields) for m, fields in MODES.items()}
    for mode, bins in grouped.items():
        # 只允许跨序列未见箱回退，源表漏计或键不一致时不能静默回退。
        if (bins.keys() != groups[mode].keys() or
                any(not 1 <= groups[mode][k] <= x.rows for k, x in bins.items())):
            raise ValueError(f"行与去重面帧计数不一致 {folder} {mode}")
    return grouped, groups


def fit(grouped, groups):
    """只使用训练段。先计算带符号的收缩值，发给求解器时才截断。"""
    base, table = {}, {}
    for mode, fields in MODES.items():
        axes = [range(7)] + [range(4) if c in fields else (0,) for c in FIELDS[1:]]
        for key in product(*axes):
            s = key[0]
            prior = 0. if mode == 6 else base[s]
            count = groups[mode].get(key, 0)
            if count:
                mean = grouped[mode][key].excess()
                estimate = (count*mean + SHRINK*prior)/(count + SHRINK)
            else:
                estimate = prior
            if mode == 6:
                base[s] = estimate
            table[mode, key] = min(LIMIT, max(0., estimate))
    return table


def score(full, table, training_groups):
    """同一留出段、同一批行比较平方损失差。正值表示误差减小。"""
    rows = sum(x.rows for x in full.values())
    scores = {}
    for mode in (0, *MODES):
        added = capped = changed = fallback = 0
        gains, increments = [], []
        for k, x in full.items():
            pr = table[6, project(k, "s")]
            key = project(k, MODES[mode]) if mode else None
            a = table[mode, key] if mode else 0.
            added += x.rows if a > 0 else 0
            capped += x.rows if a == LIMIT else 0
            changed += x.rows if a != pr else 0
            fallback += x.rows if mode and key not in training_groups[mode] else 0
            increments.append(x.rows*a)
            gains.append(2*a*(x.sum_r2 - x.sum_s) - x.rows*a*a)
        scores[LABEL[mode]] = dict(
            rows=rows, positive_rows=added, capped_rows=capped, changed_vs_PR_rows=changed,
            unseen_rows=fallback, mean_extra_mm2=math.fsum(increments)*1e6/rows,
            gain_vs_P0_mm4=math.fsum(gains)*1e12/rows)
    for arm, entry in scores.items():
        entry["gain_vs_PR_mm4"] = entry["gain_vs_P0_mm4"] - scores["PR"]["gain_vs_P0_mm4"]
        if arm in ("P4", "P5"):
            previous = "P3" if arm == "P4" else "P4"
            entry[f"gain_vs_{previous}_mm4"] = (
                entry["gain_vs_P0_mm4"] - scores[previous]["gain_vs_P0_mm4"])
    return scores


def breakdown(full):
    """同一原始标准差层内按单一属性汇总，不将面帧数当作可相加行数。"""
    output = {}
    for c in FIELDS[1:]:
        bins = collapse(full, "s"+c)
        output[c] = [dict(s=k[0], **{c: k[FIELDS.index(c)]}, **x.describe())
                     for k, x in sorted(bins.items())]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dst", type=Path, help="含 matrix/<序列>/P0 的实验目录")
    dst = parser.parse_args().dst
    models = dst / "models"
    models.mkdir(exist_ok=True)
    data, hashes, results = {}, {}, {}
    for seq in TRAIN:
        folder = dst / "matrix" / seq / "P0"
        data[seq] = load(folder)
        hashes[seq] = {f: sha256_file(folder / f)
                       for f in ("quality.csv", "groups.csv", "receipt.json", "frontend.yaml")
                       if (folder / f).is_file()}
    for target, train in TRAIN.items():
        grouped, groups = data[train]
        table = fit(grouped, groups)
        model = models / (target + ".txt")
        atomic_write_text(model, "".join(
            f"{m} {' '.join(map(str, k))} {a:.17g}\n" for (m, k), a in sorted(table.items())))
        full = data[target][0][5]
        results[target] = dict(train=train, test=target, model_sha256=sha256_file(model),
                               model_entries=len(table), scores=score(full, table, groups),
                               by_s=breakdown(full))
    payload = dict(source_sha256=hashes, script_sha256=sha256_file(Path(__file__)),
                   fields=MODES, shrink_groups=SHRINK, max_extra_m2=LIMIT, results=results,
                   metric="固定首轮匹配行的平均平方损失减少量，单位 mm⁴，正值有利。")
    atomic_write_json(models / "scores.json", payload, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
