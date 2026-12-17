"""逐帧核对队列、延迟点来源帧和八叉树接收量，保留汇总与文件校验值。"""

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import (
    atomic_write_json, atomic_write_text, load_json, sha256_file,
)


def check(path, mode):
    """按释放年龄回到唯一的入队帧，检验每批终态与可用重访数。"""
    receipt = load_json(path.parent / "receipt.json")
    rows = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    n = receipt["aft_mapped_to_init"]["n"]
    if not receipt["complete"] or len(rows) != n or not np.array_equal(rows["frame"], np.arange(1, n+1)):
        raise ValueError(f"激光帧缺失 {path}")
    cohorts = np.zeros(n, dtype=int)
    for i, r in enumerate(rows):
        active = mode != 0 and i >= 10
        direct = r["stable"] + r["far"] if active else r["input"]
        hits = [r[f"hit_{age}"] for age in range(1, 11)]
        releases = [r[f"release_{age}"] for age in range(5, 11)]
        checks = (
            r["mode"] == mode,
            r["input"] == direct + r["queued"],
            r["submitted"] == direct + r["released"],
            r["expired"] == r["none"] + r["once"] + r["early"],
            r["released"] == sum(releases),
            0 <= r["accepted_delayed"] <= r["released"],
            0 <= r["accepted"] - r["accepted_delayed"] <= direct,
            0 <= r["stable"] <= r["matched"] <= r["input"],
            mode == 2 or sum(hits) == sum(releases[1:]) == r["expired"] == 0,
        )
        if not all(checks):
            raise ValueError(f"提交与实收计数错误 {path} {i+1}")
        cohorts[i] = r["queued"]
        for age, count in enumerate(hits, 1):
            left = cohorts[i-age] if i >= age else 0
            release = releases[age-5] if age >= 5 else 0
            if count > left or release > (count if mode == 2 else left):
                raise ValueError(f"重访或释放超出实际候选数 {path} {i+1} {age}")
            if i >= age:
                cohorts[i-age] -= release
        limit = 10 if mode == 2 else 5
        past = i-limit
        if r["expired"] != (cohorts[past] if past >= 0 else 0):
            raise ValueError(f"到期批次有误 {path} {i+1}")
        if past >= 0:
            cohorts[past] = 0
        if sum(cohorts) != r["pending"]:
            raise ValueError(f"等待数量不守恒 {path} {i+1}")
    sums = {k: int(rows[k].sum()) for k in rows.dtype.names
            if k not in ("frame", "mode", "pending", "tree_ms", "select_ms")}
    if sums["released"] and not sums["accepted_delayed"]:
        raise ValueError(f"所有释放点均未进入原树 {path}")
    visits = sum(sums[f"hit_{age}"] for age in range(1, 11))
    if mode == 2 and visits < 2*sums["released"] + sums["once"] + 2*sums["early"]:
        raise ValueError(f"支持次数不足 {path}")
    summary = dict(frames=n, pending=int(rows["pending"][-1]), max_pending=int(max(rows["pending"])),
                   visits=visits, **sums)
    for name in ("tree_ms", "select_ms"):
        summary[name] = float(np.mean(rows[name]))
        summary[name+"_p95"] = float(np.percentile(rows[name], 95))
    return summary


def audit(root):
    """各臂的实际参数及同输入等价性另由公共评分脚本核验。"""
    result = []
    files = {}
    for group in ("O", "S"):
        for seq in ("Dynamic01", "Dynamic03"):
            scores = root / group / "evaluation" / (seq+".json")
            costs = load_json(scores)["costs"]
            files[str(scores.relative_to(root))] = sha256_file(scores)
            for mode, arm in enumerate(("ref", "D1", "D2")):
                path = root / group / "matrix" / seq / arm / "maintenance.csv"
                summary = check(path, mode)
                files[str(path.relative_to(root))] = sha256_file(path)
                result.append(dict(group=group, seq=seq, arm=arm, **summary,
                                   vio_p95=costs[arm]["1"]["p95_ms"],
                                   lio_p95=costs[arm]["2"]["p95_ms"],
                                   rss_mib=costs[arm]["peak_child_kib"]/1024))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
    atomic_write_text(root / "mechanism.csv", buf.getvalue())
    files["mechanism.csv"] = sha256_file(root / "mechanism.csv")
    atomic_write_json(root / "mechanism.json", dict(files=files, rows=result), indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    audit(parser.parse_args().root)
