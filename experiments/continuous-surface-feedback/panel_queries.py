"""只用同一台架的激光帧配准留出查询，禁止使用模型拟合期之外的光学标签。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from observations import read_laser
from pose_loop import register


def queries(sensors, model):
    """用留出激光帧配准台架查询视角，保持评分标签隔离。"""
    index = load_json(sensors/"index.json")
    anchor = load_json(model/"input"/"planes.json")
    result = {}
    previous = None
    for key in sorted(index["stamps"]):
        if key in anchor:
            previous = key
        else:
            scan, base = read_laser(sensors, key), read_laser(sensors, previous)
            alignment = register(scan, base, np.eye(4), True)
            result[key] = (np.array(anchor[previous]) @ alignment.T_target_source).tolist()
    atomic_write_json(model/"query.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sensors", type=Path)
    parser.add_argument("model", type=Path)
    queries(**vars(parser.parse_args()))
