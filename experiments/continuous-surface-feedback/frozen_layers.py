"""用文件摘要关联物理面、光学层和局部边界，逐束查询各层的判定。"""

import numpy as np

from embodied_navigation.common.runtime_io import load_json, sha256_file

METHODS = ("unusual", "angular", "leak", "dark", "local", "optical", "coherent", "candidate", "risk", "unknown")


def load_masks(folder, refocus, spacing=False, boundary=False, paths=False, repeat=False):
    """显式选择冻结层，避免目录中其他实验产物改变选择。"""
    if boundary and not spacing:
        raise ValueError("局部边界需要先求层间距")
    meta = load_json(folder/"layers.json")
    if (meta["layers"] != sha256_file(folder/"layers.npz") or
            meta["support"] != sha256_file(folder/"support.npz") or
            not meta["revision"].endswith("-"+sha256_file(folder/"physical.npz"))):
        raise ValueError("预测与表面版本不符")
    layers = dict(np.load(folder/"layers.npz"))
    methods = METHODS
    if refocus:
        record = load_json(folder/"refocus.json")
        if record["input"] != meta["layers"] or record["focus"] != sha256_file(folder/"refocus.npz"):
            raise ValueError("低频预测与原始图不匹配")
        with np.load(folder/"refocus.npz") as low:
            layers.update(addition=low["addition"], uncertain=low["uncertain"],
                          refocused=layers["coherent"] | low["addition"])
        meta["focus"] = record["focus"]
        methods += ("addition", "uncertain", "refocused")
    if spacing:
        record = load_json(folder/"spacing.json")
        if record["input"] != meta["layers"] or record["spacing"] != sha256_file(folder/"spacing.npz"):
            raise ValueError("间距估计与原始图不匹配")
        with np.load(folder/"spacing.npz") as pairs:
            layers.update(slab=pairs["slab"], multi=layers["coherent"] | pairs["slab"])
        meta["spacing"] = record["spacing"]
        methods += ("slab", "multi")
        if refocus:
            layers["wide"] = layers["multi"] | layers["addition"]
            methods += ("wide",)
    if boundary:
        record = load_json(folder/"boundary.json")
        if record["input"] != meta["spacing"] or record["boundary"] != sha256_file(folder/"boundary.npz"):
            raise ValueError("局部边界与第二层估计不匹配")
        meta["boundary"] = record["boundary"]
        layers["clipped"] = np.load(folder/"boundary.npz")["clipped"]
        methods += ("clipped", "refined")
    if paths:
        record = load_json(folder/"paths.json")
        if (not boundary or record["input"] != meta["boundary"] or
                record["paths"] != sha256_file(folder/"paths.npz") or
                record["tracks"] != sha256_file(folder/"tracks.npz")):
            raise ValueError("光路模型与前层判别不匹配")
        with np.load(folder/"paths.npz") as result:
            names = ("deep_path", "near_path", "transmission")
            if record["returns"] is not None:
                names += ("paired", "combined", "coexistent", "local_pair", "direct", "bounded")
            layers.update({k: result[k] for k in names})
            methods += names
        meta["paths"] = record["paths"]
        meta["returns"] = record["returns"]
    if repeat:
        record = load_json(folder/"repeat.json")
        if (not paths or record["paths"] != meta["paths"]
                or record["repeat"] != sha256_file(folder/"repeat.npz")):
            raise ValueError("两组宿主复核与光路记录不一致")
        with np.load(folder/"repeat.npz") as data:
            layers["repeated"] = data["repeated"]
        layers["reinforced"] = layers["transmission"] | layers["repeated"]
        methods += ("repeated", "reinforced", "all_risks")
        meta["repeat"] = record["repeat"]
    return meta, layers, methods


def visual_exclusion(masks, tile, face):
    """同一光学风险定义供原生图块和外部锚点对照使用，始终保留物理面。"""
    return masks["clipped"][face] | (masks["coherent"] | masks["addition"])[tile]


def label_rays(layers, methods, face, tile):
    """面片级估计与三角面级边界分别索引。缺失的射线不会命中最后一个三角面。"""
    hit = face >= 0
    cells = tile[face]
    for key in methods:
        if key == "clipped":
            mask = layers["clipped"][face]
        elif key in ("refined", "all_risks"):
            mask = layers["clipped"][face] | layers["coherent"][cells]
            if key == "all_risks":
                mask |= layers["reinforced"][cells]
        else:
            mask = layers[key][cells]
        yield key, hit & mask
