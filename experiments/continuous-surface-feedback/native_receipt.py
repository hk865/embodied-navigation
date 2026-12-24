"""读取原生流的估计状态并校验输入和输出摘要。"""

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import load_json, sha256_file


def decode(table):
    """把原生状态表中的位置与四元数解码为逐帧刚体位姿。"""
    poses = np.repeat(np.eye(4)[None], len(table), axis=0)
    poses[:, :3, 3] = table[:, 9:12]
    poses[:, :3, :3] = Rotation.from_quat(table[:, 12:16]).as_matrix()
    return poses


def validate(path):
    """核对原生流的输入输出摘要并返回收据与状态表。"""
    receipt = load_json(path/"result.json")
    if receipt["sha256"] != sha256_file(path/"states.txt"):
        raise ValueError("原生状态与回放收据不符")
    table = np.loadtxt(path/"states.txt", ndmin=2)
    if receipt["frames"] != len(table) or table.shape[1] != 44 or (table[:, 5] > table[:, 4]).any() or (
            table[:, 7] > table[:, 6]).any():
        raise ValueError("原生轨迹或匹配行数异常")
    if "times" in receipt and receipt["times"] != sha256_file(path/"times.txt"):
        raise ValueError("原生束时记录与收据不符")
    if "selection" in receipt:
        path_selection = path/"selection.txt"
        counts = np.loadtxt(path_selection, dtype=np.int64, ndmin=2)
        if (receipt["selection"] != sha256_file(path_selection) or counts.shape != (len(table), 3)
                or counts.sum(0).tolist() != receipt["guard"] or (counts[:, 0] > table[:, 4]).any()):
            raise ValueError("选择计数与原生状态或收据不同")
    return receipt, table


def verify_pair(info, control):
    """以实际绑核、传感器字节与标定共同限定同输入比较。"""
    if info["cpu"] != control["cpu"]:
        raise ValueError("不同绑核组的浮点差已实测放大，禁止跨组比较")
    if info["stream"] != control["stream"] or info["calibration"] != control["calibration"]:
        raise ValueError("输入消息或标定不同，禁止按成对实验比较")
