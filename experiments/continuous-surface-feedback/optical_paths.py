"""对比反射方向首交与透射层视差。只有保留原始第二槽时才估计激光双层支持。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from echo_pairs import pair_slots
from contact_field import ContactField
from frozen_layers import load_masks
from laser_support import first_contact
from observations import Training, optical_axes
from separate_layers import dominance
from surface_adjust import face_normals
from surface_mesh import FirstReturn, load


def diversity(sheet, tile, frame, good):
    """同一主视角的一大片匹配不能独立证明有第二层。"""
    size = sheet.max()+1
    occupied = np.bincount(sheet[np.unique(tile[good])], minlength=size)
    pairs = np.unique(np.c_[sheet[tile[good]], frame[good]], axis=0)
    count = np.bincount(pairs[:, 0], minlength=size)
    return (occupied >= 3) & (count >= 5)


def nearer_than_reflection(g, tracks, ids, poses, gap):
    """沿前层法向将匹配间距与地图反射路径比较，未命中反射面时不给票。"""
    cells, frames = tracks["tile"][ids], tracks["frame"][ids]
    ratio = tracks["mirror"][ids]
    offset = tracks["x"][ids]-poses[frames, :3, 3]
    normal_depth = np.abs((offset*g["normal"][cells]).sum(1))
    predicted = normal_depth*(1./np.maximum(.01, ratio)-1.)
    return (ratio > 0.) & (gap+np.maximum(.10, .15*predicted) < predicted)


def visual_paths(g, evidence, tracks, spacing, poses):
    """有反射路径参考时，比较虚像深度和实际最佳匹配；贴近前层时改用亚像素法距。"""
    sheet = g["sheet"]
    tile = tracks["tile"]
    host = tracks["frame"]
    mirror = tracks["mirror"]
    checked = tracks["checked"]
    far = checked & tracks["far"]
    prior = mirror > 0.
    closer = far & prior & (tracks["ratio"]-mirror >= .15)
    size = int(sheet.max()+1)

    def count(indices, mask):
        return np.bincount(sheet[indices[mask]], minlength=size)

    wide = (diversity(sheet, tile, host, closer) &
            (dominance(count(tile, closer), count(tile, far)) > .25))
    # 视差搜索网格分辨率有限。用独立光流的连续量比较更近的背板与地图预测反射距离。
    ids = spacing["ids"]
    cells, frames = tile[ids], host[ids]
    gap = spacing["gap"]
    observed = spacing["measured"]
    # 以像素残差和几何精度同时限制，避免从印刷的实心平面上推测很小的光学间隙。
    margin = np.maximum(.012, 4*g["offset_sigma"][cells])
    shifted = (observed & nearer_than_reflection(g, tracks, ids, poses, gap)
               & (gap > margin) & (gap < .8) & (spacing["first"] > .45)
               & (spacing["final"] < .55*spacing["first"]))
    subpixel = (diversity(sheet, cells, frames, shifted) &
                (dominance(count(cells, shifted), count(cells, observed)) > .45))
    stable = np.bincount(sheet, g["area"]*evidence["first"]) > .55*np.bincount(sheet, g["area"])
    deep = wide[sheet] & evidence["coherent"]
    near = subpixel[sheet] & stable[sheet] & evidence["first"]
    return dict(deep_path=deep, near_path=near, transmission=deep | near, shifted=shifted)


def return_support(source, train, poses, folder, g, evidence):
    """按测量唯一键校验近端输入。额外回波只参与物理分层，不作为独立激光束加入配准。"""
    bvh = FirstReturn(load(folder/"physical.npz"))
    normals = face_normals(bvh.mesh)
    contact = ContactField(bvh.mesh, g)
    tile, sheet = g["tile"], g["sheet"]
    hits = np.zeros(len(sheet), np.int64)
    samples = []
    summary = dict(firings=0, empty=0, pairs=0, echo_id_nonzero=0)
    for i, (key, pose) in enumerate(zip(train.keys, poses)):
        raw = dict(np.load(source/"echoes"/(key+".npz")))
        record = pair_slots(raw)
        a, b = record.nearest, record.farther
        summary["firings"] += int(len(a)+record.unobserved)
        summary["empty"] += int(record.unobserved)
        summary["pairs"] += int((b >= 0).sum())
        summary["echo_id_nonzero"] += int(np.count_nonzero(raw["echo"]))
        with np.load(train.root/"laser"/(key+".npz")) as nearest:
            index = nearest["raw_index"]
            np.testing.assert_array_equal(index, np.sort(a))
            np.testing.assert_array_equal(raw["xyz"][index], nearest["xyz"])
        x = optical_axes(raw["xyz"][a])
        _, f, cosine, test, dz, near, weights = first_contact(bvh, normals, pose, x)
        hits += np.bincount(tile[f[near]], minlength=len(sheet))
        selected = near & (b >= 0)
        gap = (record.distance[b[selected]]-record.distance[a[selected]])*cosine[selected]
        extra = selected.copy()
        extra[selected] = gap > np.maximum(.025, 4*g["offset_sigma"][tile[f[selected]]])
        contact.add(f, weights, near, extra, test & (dz > .15))
        samples.append(np.c_[tile[f[selected]], np.full(len(gap), i), gap, extra[selected]])
    samples = np.vstack(samples)
    cells, frames = samples[:, :2].T.astype(int)
    separate = samples[:, 3].astype(bool)
    multiple = np.bincount(cells[separate], minlength=len(sheet))
    supported = diversity(sheet, cells, frames, separate)
    credible = dominance(np.bincount(sheet, multiple), np.bincount(sheet, hits)) > .10
    paired = supported[sheet] & credible[sheet] & evidence["first"]
    field = contact.export(g, hits, multiple)
    return dict(paired=paired, paired_hits=hits, paired_counts=multiple, pairs=samples, **field), summary


def local_region(g, seed):
    """只允许两个相邻证据面片共同补一个孔，不迭代扩散。"""
    a, b = g["neighbors"].T
    adjacent = np.bincount(np.r_[a[seed[b]], b[seed[a]]], minlength=len(seed))
    return seed | (adjacent >= 2)


def restrict_paths(g, table, tracks, spacing):
    """跨材质共面的局部反例。每个面片都要有自身证据，允许相邻面支持边缘，禁止无限扩散。"""
    size = len(g["sheet"])
    far = (tracks["checked"] & tracks["far"] & (tracks["mirror"] > 0.)
           & (tracks["ratio"]-tracks["mirror"] >= .15))
    sparse = np.bincount(tracks["tile"][far], minlength=size)
    close = np.bincount(tracks["tile"][spacing["ids"][table["shifted"]]], minlength=size)
    dense = table["paired_counts"]
    local = table["paired"] & (dense >= 3) & (dominance(dense, table["paired_hits"]) > .1)
    optical = ((table["deep_path"] & (sparse >= 2)) | (table["near_path"] & (close >= 2)))
    seed = local | optical
    return dict(local_pair=local, direct=seed, bounded=table["combined"] & local_region(g, seed))


def evaluate(root, folder, echoes=None):
    """比较反射路径与透射层解释，有第二槽时再核对双回波支持。"""
    receipt, evidence, _ = load_masks(folder, False, True, True)
    if load_json(folder/"visual.json")["tracks"] != sha256_file(folder/"tracks.npz"):
        raise ValueError("匹配记录与图层版本不对应")
    graph, tracks, spacing = (dict(np.load(folder/(k+".npz"))) for k in ("support", "tracks", "spacing"))
    train = Training.open(root)
    table = visual_paths(graph, evidence, tracks, spacing, train.poses(root/"photo.json"))
    summary = None
    if echoes is not None:
        more, summary = return_support(echoes, train, train.poses(root/"planes.json"), folder, graph, evidence)
        table.update(more)
        table["combined"] = table["paired"] | table["transmission"]
        table["coexistent"] = table["paired"] & table["transmission"]
        table.update(restrict_paths(graph, table, tracks, spacing))
    np.savez_compressed(folder/"paths.npz", **table)
    result = dict(input=receipt["boundary"], paths=sha256_file(folder/"paths.npz"), returns=summary,
                  tracks=sha256_file(folder/"tracks.npz"), areas_m2={
                      k: float(graph["area"][v].sum()) for k, v in table.items()
                      if k != "shifted" and v.dtype.kind == "b"})
    atomic_write_json(folder/"paths.json", result, indent=2)
    print(folder.name, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--echoes", type=Path)
    evaluate(**vars(parser.parse_args()))
