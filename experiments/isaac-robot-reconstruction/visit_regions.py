"""按留出机位所在区域拆分误差，并把原建模范围外的缺面纳入完整视野评分。"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from assessment import geometry
from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from robot_stream import key


def strata_by_position(stream, boundary_y):
    """用本次估计轨迹划分机位。现场走廊的入口横截面由采集前后冻结的实测地图确定。"""
    with np.load(stream) as data:
        return {key(i): "corridor" if data["post"][i, 1, 3] >= boundary_y else "hall"
                for i in data["test"]}


def evaluate(capture, stream, boundary_y, mesh, output):
    """按留出机位分区统计误差，将建模范围外的缺面计入分母。"""
    labels = strata_by_position(stream, boundary_y)
    report = geometry(capture, mesh, 2, strata=labels)
    report["selection"] = dict(stream=sha256_file(stream), boundary_y=boundary_y, frames=Counter(labels.values()),
                               outside_only=[k for k, v in report["frames"].items() if not v["n"]])
    atomic_write_json(output, report, indent=2)
    print(output.name, {k: [s["n"], round(100*s["ok10"], 3)] for k, s in report["groups"].items()
                        if not k.startswith("view_set")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "stream", "mesh", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--boundary-y", type=float, required=True)
    evaluate(**vars(parser.parse_args()))
