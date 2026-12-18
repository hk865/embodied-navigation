"""用完全未进前端的图像对复核走廊前进方向，保留未判定窗。"""
import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.localization_mapping.livo_research.metrics import camera_poses
from embodied_navigation.localization_mapping.livo_research.rollup import table


def compare(path, held):
    times = held["t"]
    trace = np.loadtxt(path/"post_vio_odometry.tum")
    valid, p, r = camera_poses(path, {"test": trace}, times.ravel())[2]["test"]
    elapsed = times[:, 0]-trace[0, 0]
    v = np.einsum("ij,ij->i", r[::2, :, 2], p[1::2]-p[::2])/np.diff(times).ravel()
    ok = valid.reshape(-1, 2).all(axis=1)
    name = path.parents[1].name
    if name.startswith("influence-") and name.split("-")[1] in ("watch", "full"):
        key = name[-1]+("11W" if "watch" in name else "11T")
        np.testing.assert_allclose(v[ok], held[key][ok, 2], rtol=0, atol=1e-12)
    for left, right in ((50, 117), (180, 230), (0, 293)):
        window = (elapsed >= left) & (elapsed < right)
        valid_image = window & held["pnp_good"]
        usable = valid_image & ok
        forward = usable & (held["pnp_speed"] > .4)
        both = forward & held["gyro_good"] & (held["speed"] > .4)
        wrong = forward & (v < -.15)
        err = v[usable]-held["pnp_speed"][usable]
        yield dict(run=name, start=left, end=right, pairs=window.sum(), pnp=valid_image.sum(),
                   valid=usable.sum(), forward=forward.sum(), reverse=wrong.sum(),
                   both=both.sum(), reverse_both=(wrong & both).sum(),
                   first=elapsed[wrong][0] if wrong.any() else "",
                   median_mps=np.median(abs(err)), rms_mps=np.sqrt(np.mean(err**2)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("work", "motion", "output"):
        parser.add_argument(item, type=Path)
    parser.add_argument("groups", nargs="+")
    args = parser.parse_args()
    with np.load(args.motion) as data:
        held = dict(data)
    rows = []
    for group in args.groups:
        for cpu in ("P", "E"):
            path = args.work/(group+"-"+cpu)/"Corridor02"/"11W"
            rows.extend(compare(path, held))
    table(args.output, rows)


if __name__ == "__main__":
    main()
