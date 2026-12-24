"""保留首交、光学虚像与无法判断三类证据。分类结果不能单独清退占用。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from surface_graph import bind_surface
from visits import MAPS


def dominance(success, trials):
    """威尔逊下边界作小样本收缩分数。相邻像素相关，不当成独立试验的置信度。"""
    n = np.maximum(trials, 1)
    p = success/n
    z = 1.96
    return (p+.5*z*z/n-z*np.sqrt((p*(1-p)+.25*z*z/n)/n))/(1+z*z/n)


def separate(g, light, tracks):
    """只有多处多视角均支持的连续面才扩散标签。弱证据只能使局部视觉约束降权。"""
    sheet = g["sheet"]
    size, total = len(sheet), int(sheet.max())+1
    ids = tracks["tile"]
    checked = tracks["checked"]
    far = tracks["far"] & checked
    reflect = tracks["reflected"] & far
    confirmed = tracks["fixed"] & checked
    groups = sheet[ids]

    def count(mask):
        return np.bincount(ids[mask], minlength=size)

    def pool(values):
        return np.bincount(sheet, values, minlength=total)

    votes, front, rear, mirror = map(count, (checked, confirmed, far, reflect))
    hosts = np.unique(np.c_[groups[far], tracks["frame"][far]], axis=0)
    views = np.bincount(hosts[:, 0], minlength=total)
    diverse = (views >= 5) & (pool(rear > 0) >= 3)
    strength = dominance(pool(rear), pool(votes))
    optical = diverse & (strength > .25) & (pool(rear) > pool(front))
    mirror_like = optical & (pool(mirror) >= .5*pool(rear))
    # 单回波只比较跨帧近面命中与后穿。近处有遮挡不能据此宣告地图中的面已消失。
    hits = g["hits"]
    behind = g["behind"]
    tested = hits+behind
    passed = behind/np.maximum(1, tested)
    repeat = (g["views"] >= 3) & (hits >= 6)
    first = repeat & (passed < .1)
    supported = pool(g["area"]*first) > .55*pool(g["area"])
    sheet_first = supported[sheet] & first
    local = (rear >= 2) & (dominance(rear, votes) > .1)
    coherent = optical[sheet] & sheet_first
    proposed = mirror_like[sheet] & sheet_first
    leak = repeat & (passed > .10) & (passed < .90)
    angular = repeat & (g["cosine_std"] > .12) & (np.abs(g["intensity_slope"]) > 1.)
    unusual = repeat & (np.abs(g["intensity_z"]) > .6)
    dark = (light["observed"] >= 3) & (light["median"] < 25)
    risk = (local | optical[sheet] | leak | ((mirror >= 2) & (mirror >= front)))
    unknown = ((light["observed"] < 3) | ((votes < 3) & ~optical[sheet])) & ~proposed
    return dict(checked=votes, front=front, rear=rear, mirror=mirror,
                independent_hosts=views[sheet], dominance=strength[sheet],
                first=first, shadow=passed, unusual=unusual, angular=angular, leak=leak,
                dark=dark, local=local, optical=optical[sheet], coherent=coherent,
                candidate=proposed, risk=risk, unknown=unknown)


def make_catalog(g, tracks, masks):
    """保留同预算的原始对照。可靠宿主要求可重复定位、可见及未被远层证据否决。"""
    tiles = tracks["tile"]
    potential = (tracks["corner"] > .0001) & (tracks["contrast"] > 5.) & (tracks["votes"] >= 2)
    use = potential & g["use"][tiles] & masks["first"][tiles]
    index = np.flatnonzero(use)
    catalog = {k: tracks[k][index] for k in ("frame", "tile", "uv", "x", "corner", "contrast", "front", "fixed")}
    catalog["valid"] = tracks["fixed"][index] & ~masks["risk"][tiles[index]]
    catalog["patch_id"] = index
    return catalog


def assemble(run, name):
    """合并首交、虚像和拒判证据，保持占据状态独立。"""
    path = run/"models"/name
    revision = name+"-"+sha256_file(path/"physical.npz")
    g, light, tracks = (dict(np.load(path/(k+".npz"))) for k in ("support", "light", "tracks"))
    masks = separate(g, light, tracks)
    catalog = make_catalog(g, tracks, masks)
    np.savez_compressed(path/"layers.npz", **masks)
    np.savez_compressed(path/"patches.npz", **catalog)
    area = {k: float(g["area"][v].sum()) for k, v in masks.items() if v.dtype.kind == "b"}
    surfaces = np.unique(g["sheet"][masks["candidate"]])
    # 对外键做实际物化，检查压缩表能够恢复到中端公开结构。
    cells = catalog["tile"]
    example = None
    if catalog["valid"].any():
        j = np.flatnonzero(catalog["valid"])[0]
        use = (cells == cells[j]) & catalog["valid"]
        surface, patches = bind_surface(revision, cells[j], g, catalog["patch_id"][use],
                                        catalog["frame"][use], catalog["x"][use])
        example = dict(tile=surface.surface_id, scans=len(surface.source_frames),
                       patches=len(patches), host=patches[0].host_frame_id)
    receipt = dict(revision=revision, support=sha256_file(path/"support.npz"),
                   layers=sha256_file(path/"layers.npz"), patches=sha256_file(path/"patches.npz"),
                   areas_m2=area, candidate_sheets=surfaces.tolist(),
                   raw_patches=len(cells), valid_patches=int(catalog["valid"].sum()),
                   example=example)
    atomic_write_json(path/"layers.json", receipt, indent=2)
    print(name, len(surfaces), area, receipt["valid_patches"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("name", choices=MAPS)
    assemble(**vars(parser.parse_args()))
