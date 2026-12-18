"""独立穷举平面交点，与生产快照查询对照（无需 ROS）。"""
import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.localization_mapping.livo_research.map_query import renderer, snapshots


def reference(planes, origins, directions):
    near, far = .4, 6.
    centers = planes[:, :3].astype(float)
    normals = planes[:, 3:6].astype(float)
    out = []
    for o, d in zip(origins, directions):
        numer = np.sum((centers-o)*normals, axis=1)
        denom = normals @ d
        t = np.divide(numer, denom, where=abs(denom) >= 1e-10,
                      out=np.full(len(planes), np.nan))
        q = o+t[:, None]*d
        valid = ((t >= near) & (t <= far) &
                 (abs(q-planes[:, 6:9]) <= planes[:, 9:10]+1e-6).all(axis=1) &
                 (np.linalg.norm(q-centers, axis=1) <= 3*planes[:, 10]))
        out.append(np.min(t[valid]) if valid.any() else np.nan)
    return np.array(out)


def exercise(render, actual):
    rng = np.random.default_rng(203)
    def compare(objects, o, d):
        result = render(objects, .5, o, d)
        expected = reference(objects, np.broadcast_to(o, d.shape), d)
        np.testing.assert_allclose(result, expected, equal_nan=True, rtol=2e-6, atol=2e-6)
        print("rays", len(expected), "hits", np.isfinite(expected).sum())

    planes = np.array([[.25, .25, z, 0., 0., 1., .25, .25, z, .25, .1, 8]
                       for z in [2.25, -1.25, 1.25]], dtype="f4")
    axes = np.array([[0., 0., 1.], [0., 0., -1.], [1., 0., 0.], [0., 1., 0.],
                     [0., 0., 2.], [0., 0., .1], [.19, .19, 1.]])
    compare(planes, [.25, .25, 0.], axes)
    compare(planes[:0], [.25, .25, 0.], axes)
    n = 1200
    width = rng.choice([.5, .25, .125], n)
    cell = ((rng.random((n, 3))-.5)*10//width[:, None]+.5)*width[:, None]
    pos = cell+(rng.random((n, 3))-.5)*width[:, None]
    norms = rng.standard_normal((n, 3))
    norms /= np.linalg.norm(norms, axis=1, keepdims=True)
    cubes = np.column_stack([pos, norms, cell, width/2, width/4, np.full(n, 12)]).astype("f4")
    eyes = rng.random((n, 3))-.5
    compare(cubes, eyes, (pos-eyes)/3.)
    if actual:
        t, frame = next((x, f) for x, f in snapshots(actual) if len(f)>100)
        print("source", t, "leaves", len(frame))
        loc = frame[rng.integers(len(frame), size=500), :3]
        compare(frame, np.zeros(3), loc/2.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    exercise(renderer(args.library), args.snapshot)
