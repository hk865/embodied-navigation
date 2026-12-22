"""按原生回放收据检查传感器节拍、处理延迟和同输入等价性。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from replay_clock import timings
from native_receipt import validate, verify_pair


def confirm_paced(path, other, visit):
    """核对重放节拍以外的输入、记录与输出。壁钟成本字段不参与数值等价。"""
    spec, raw = validate(path)
    base, baseline = validate(other)
    verify_pair(spec, base)
    for k in ("prior", "arm", "binary", "frames"):
        if spec[k] != base[k]:
            raise ValueError(f"节拍对照配置不相同 {k}")
    np.testing.assert_array_equal(raw[:, :2], baseline[:, :2])
    np.testing.assert_array_equal(raw[:, 9:], baseline[:, 9:])
    a, b = [root/"world"/(visit+".npz") for root in (path, other)]
    if sha256_file(a) != spec["handoff"]["sha256"] or sha256_file(b) != base["handoff"]["sha256"]:
        raise ValueError("节拍对照输出与收据不同")
    with np.load(a) as now, np.load(b) as prev:
        for k in ("poses", "exposure"):
            np.testing.assert_array_equal(now[k], prev[k])
        new, old = now["trace"], prev["trace"]
        if new.dtype.names != old.dtype.names:
            raise ValueError("决策记录格式不同")
        for name in new.dtype.names:
            if name not in ("read_ms", "runtime_ms"):
                np.testing.assert_array_equal(new[name], old[name])
    data = path/"arrival.npz"
    record = spec["handoff"]["pacing"]
    if sha256_file(data) != record["file"]:
        raise ValueError("节拍记录与收据不一致")
    with np.load(data) as archive:
        ns = archive["events"]
    if len(ns) != sum(spec["stream"]["sent"].values()) or (np.diff(ns, axis=1) < 0).any():
        raise ValueError("传感器事件数或处理顺序异常")
    return timings(ns, raw[:, 1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    cli = parser.parse_args()
    controls = cli.root/"bridge"/"D"/"budget_fixed"
    scores = {k: confirm_paced(cli.root/"pacing"/k/"D"/"budget_fixed", controls, "D") for k in ("imu", "recorded")}
    atomic_write_json(cli.out, scores, indent=2)
    print(scores)
