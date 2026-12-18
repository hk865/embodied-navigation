"""检查图块控制组的输入一致性，汇总按独立场景配对的结果。"""
import argparse
import json
from pathlib import Path

import numpy as np


def read(log, key):
    return np.asarray([[float(x) for x in row.split()[1:]] for row in log if row.startswith(key+" ")])


def summary(rows):
    out = {}
    for mode, name in enumerate("OGWM"):
        e = rows[:, mode, -2]
        x = rows[:, mode, -1]
        delta = rows[:, 3, -2] - e
        out[name] = dict(n=len(e), mean=e.mean(), p50=np.median(e), p95=np.percentile(e, 95),
                         maximum=e.max(), x_p50=np.median(x), x_mean=x.mean(),
                         m_wins=int(sum(delta < -1.e-9)), m_loses=int(sum(delta > 1.e-9)),
                         m_ties=int(sum(abs(delta) <= 1.e-9)))
    return out


def evaluate(path):
    lines = path.read_text().splitlines()
    if lines[-1] != "PASS":
        raise ValueError("unfinished")
    data = read(lines, "TRIAL").reshape(144, 4, 14)
    if not np.all(data[:, :, :7] == data[:, :1, :7]) or not np.all(data[:, :, 7] == np.arange(4)):
        raise ValueError("mismatched cases")
    if not np.all(data[:, :, 8] == data[:, :1, 8]) or not np.all(data[:, 1:, 9] == data[:, 1:2, 9]):
        raise ValueError("mismatched counts")
    out = dict(all=summary(data), zero=int(sum(data[:,0,8] == 0)), sparse=int(sum(data[:,3,11] == 1)))
    for column, key in [(5, "gain"), (6, "noise"), (4, "frequency"), (1, "depth")]:
        for value in np.unique(data[:, 0, column]):
            out[key+"_"+str(value)] = summary(data[data[:, 0, column] == value])
    times = read(lines, "PROBE")
    out["runtime_us"] = {}
    for mode, name in enumerate("OGWM"):
        t = times[times[:,1] == mode,2]
        if len(t) != 200:
            raise ValueError("missing probes")
        out["runtime_us"][name] = [np.median(t), np.percentile(t,95)]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.log), indent=2, allow_nan=False))
