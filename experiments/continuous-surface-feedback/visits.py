"""实验的输入索引。这里仅列出传感器、已结束的建图趟次与封存地图。"""

from pathlib import Path

from embodied_navigation.common.runtime_io import load_json

VISITS = dict(A="replication", B="transfer", C="validation", D="confirmation")
BAGS = dict(A="go2_loop", B="go2_holdout", C="go2_validation", D="go2_confirmation")
MAPS = dict(A=("replication", "fusion"), ABC=("extension", "triple"))


def prior_files(source: Path, name: str):
    """返回指定历史地图的勘测目录和精化模型路径。"""
    visit, group = MAPS[name]
    root = source/visit
    return root/"survey"/group, root/"models"/group/"fit"/"refined.npz"


def visit_key(key):
    """将复访标识解析为对应建图趟次与查询键。"""
    if "_" in key:
        i, key = key.split("_")
        return tuple(VISITS)[int(i)], key
    return "A", key


def index_keys(source):
    """只为历史地图落盘强度列，复访时不预读未来的扫描或建图轨迹。"""
    root, _ = prior_files(source, "ABC")
    keys = {n: set() for n in VISITS}
    for k in load_json(root/"training.json")["keys"]:
        n, local = visit_key(k)
        keys[n].add(int(local))
    return keys
