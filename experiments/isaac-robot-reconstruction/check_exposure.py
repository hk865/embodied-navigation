"""实拍曝光与场景同位复拍的一致性。该脚本只产生评分，不将深度或曝光位姿交给建模。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from observations import read_depth, read_rgb
from assessment import scores


def compare_frames(measured, comparison):
    """对比实拍与同位复拍的对应帧，量化曝光一致性。"""
    poses = load_json(comparison/"withheld.json")
    errors = []
    frames = {}
    total, squared = 0, 0.
    for k in poses:
        z = read_depth(measured, k)
        other = read_depth(comparison, k)
        ok = z > 0
        err = (other-z)[ok & (other>0)]
        diff = read_rgb(comparison, k).astype(np.float32)-read_rgb(measured, k)
        sq = (diff[ok]**2).sum(dtype=np.float64)/3.
        frames[k] = dict(shape=scores(err, ok.sum()), mse=float(sq/ok.sum()))
        squared += sq
        total += ok.sum()
        errors.append(err)
    return dict(geometry=scores(np.concatenate(errors), total),
                psnr=float(10*np.log10(255.**2*total/squared)), frames=frames)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evaluation", type=Path)
    args = cli.parse_args()
    for name in ["static", "nominal", "blend"]:
        metrics = compare_frames(args.evaluation/"held", args.evaluation/name)
        print(name, metrics["geometry"], metrics["psnr"])
        atomic_write_json(args.evaluation/(name+".json"), metrics, indent=2)
