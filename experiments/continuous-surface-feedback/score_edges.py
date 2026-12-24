"""比较折边处仅锁顶点、锁一环和锁两环。报告几何邻域与事后场景材质两种分层。"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from assessment import HeldOut
from depth_layers import Reference, accumulate, summarize
from observations import beam_measurements, read_beams
from score_layers import ENTRANCE, capture
from surface_graph import Charts, continuous_mesh, incident_locks
from surface_mesh import FirstReturn, load
from visits import prior_files


def trials(source, run, name):
    """准备折边邻域不同锁定范围的几何对照。"""
    folder = run/"models"/name
    graph = dict(np.load(folder/"support.npz"))
    meta = load_json(folder/"physical.json")
    prior = prior_files(source, name)[1]
    if sha256_file(prior) != meta["source"] or meta["support"] != sha256_file(folder/"support.npz"):
        raise ValueError("早期几何或切平面统计不同版")
    geom = Charts(**{k: graph[k] for k in Charts.__annotations__})
    base = load(prior)
    locked = incident_locks(base, geom, graph)
    edges = locked[base.faces].any(1)
    meshes = dict(original=base)
    for key, border in (("continuous", 0), ("one_ring", 1), ("two_rings", 2)):
        meshes[key] = continuous_mesh(base, geom, graph, border)
    np.testing.assert_array_equal(meshes["continuous"].vertices, load(folder/"physical.npz").vertices)
    return {k: FirstReturn(m) for k, m in meshes.items()}, edges


def evaluate(source, run, name, visits):
    """按几何邻域与事后材质分层汇总折边对照。"""
    models, boundary = trials(source, run, name)
    scene = source/"diagnostic"/"final_reference"
    labels = load_json(scene/"prims.json")["prims"]
    materials = np.array([p["material"] for p in labels]+["miss"])
    anchor = np.load(source/"replication"/"evaluation"/"truth.npz")["anchor"]
    oracle = Reference(scene, anchor, ENTRANCE)
    index = np.load(scene/"scene.npz")["index"]
    result = {}
    for visit in visits:
        if visit in name:
            raise ValueError("禁止重用建图趟次来计迁移成绩")
        validation = HeldOut(capture(source, visit), 1)
        sums = defaultdict(Counter)
        for key in validation.poses:
            pose = np.asarray(validation.laser_poses[key])
            beams, origin = read_beams(validation.root, key)
            rays, distance = beam_measurements(beams, origin)
            _, tag, _ = oracle.whole.cast(pose, rays, origin)
            label = materials[np.where(tag >= 0, index[tag], -1)]
            fixture = np.isin(label, ["MI_DoorEntrance", "MI_Elevator", "MI_DrinksMachine"])
            for k, model in models.items():
                depth, face, _ = model.cast(pose, rays, origin)
                if k == "original":
                    near_edge = (face >= 0) & boundary[face]
                for sub, mask in (("all", distance > 0), ("geometry_edges", near_edge), ("fixtures", fixture)):
                    accumulate(sums, k+"_"+sub, depth, distance, mask)
        result[visit] = summarize(sums)
        print(visit, {k: round(v["ok10"]*100, 4) for k, v in result[visit].items()}, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for entry in ("source", "run", "out"):
        parser.add_argument(entry, type=Path)
    args = parser.parse_args()
    scores = evaluate(args.source, args.run, "A", "BC")
    scores.update(evaluate(args.source, args.run, "ABC", "D"))
    atomic_write_json(args.out, scores, indent=2)
