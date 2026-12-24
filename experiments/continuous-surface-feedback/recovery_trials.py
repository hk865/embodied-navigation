"""对所有等间隔起点施加等量的初始定位偏差。各臂接收相同的原始流，包含缺图与盲区。"""

import argparse
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from arrival_stream import RecordedStream
from feedback import ARMS, CausalFeedback, perturb
from observable_map import FrozenSurface, read_guard
from photometric_factors import PatchLibrary
from visits import MAPS, VISITS

TRIALS = (("whole", "sweep", "all"), ("rigid", "fixed_map", "all"), ("stitched", "stitched", "all"),
          ("geometry", "projected", "floor"),
          ("ordinary", "unfiltered", "floor"), ("anchored", "targeted", "floor"),
          ("expanded", "ordinary_recovery", "floor"), ("verified", "recover", "floor"),
          ("interrupted", "recover", "floor"), ("blind", "recover", "floor"),
          ("screened", "layer_recovery", "floor"))


DESCRIPTORS = (("geometry", "projected", "floor"), ("single", "single_host", "floor"),
               ("multiple", "many_hosts", "floor"), ("screened", "physical_hosts", "floor"),
               ("interrupted", "physical_hosts", "floor"), ("blind", "physical_hosts", "floor"))


SEQUENCE = (("geometry", "projected", "floor"), ("regions", "regions", "floor"),
            ("screened", "regions_screened", "floor"), ("sequence", "sequence", "floor"),
            ("physical", "sequence_screened", "floor"), ("interrupted", "sequence_screened", "floor"),
            ("blind", "sequence_screened", "floor"))


def trials(source, run, guard_root, name, visit, out, phase=6, lateral=.05, yaw=.5, family="patch"):
    """在等间隔起点施加相同初始偏差并记录各恢复策略的输出。"""
    methods = {"patch": TRIALS, "descriptor": DESCRIPTORS, "sequence": SEQUENCE}[family]
    if visit in name:
        raise ValueError("起点片段不能参与先验地图构建")
    cv2.setNumThreads(1)
    stream = RecordedStream(source, run, visit)
    guard = read_guard(guard_root)
    surface = FrozenSurface(source, run, name)
    library = PatchLibrary(surface, run/"models"/name, stream.intrinsics)
    starts = np.arange(phase, len(stream.body)-15, 100)
    outputs = {k: [] for k, _, _ in methods}
    counts = []
    for j, begin in enumerate(starts):
        batch = [stream.frame(i, 2304) for i in range(begin, begin+16)]
        initial = perturb(batch[0].native, (-1)**j, lateral, yaw)
        available = 0
        counts.append([])
        for obs in batch:
            pose = initial @ obs.native @ obs.T_body_camera
            available += int(library.closest(pose, "confirmed") is not None and obs.image is not None)
        outputs.setdefault("prior", []).append(np.stack([initial @ obs.native for obs in batch]))
        for key, arm, channel in methods:
            system = CausalFeedback(surface, guard, ARMS[arm], library, initial)
            series, details = [], []
            for i, obs in enumerate(batch):
                if key == "blind" or (key == "interrupted" and i % 3):
                    obs = replace(obs, image=None)
                pose, d = system.update(obs, channel)
                series.append(pose)
                details.append([available, d.images, d.applied, d.unverified])
            outputs[key].append(np.stack(series))
            counts[-1].append(details)
    if not np.array_equal(outputs["geometry"], outputs["blind"]):
        raise AssertionError("断图后必须严格退化为同一几何路径")
    out.mkdir(exist_ok=True, parents=True)
    path = out/(visit+".npz")
    np.savez_compressed(path, starts=starts, counts=np.asarray(counts), methods=[x[0] for x in methods], **outputs)
    receipt = dict(visit=visit, map=name, revision=surface.revision, episodes=len(starts),
                   phase=phase, lateral_m=lateral, yaw_deg=yaw, horizon=16, methods=methods,
                   sha256=sha256_file(path))
    atomic_write_json(path.with_suffix(".json"), receipt, indent=2)
    print(visit, len(starts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "run", "guard_root"):
        parser.add_argument(field, type=Path)
    parser.add_argument("name", choices=MAPS)
    parser.add_argument("visit", choices=VISITS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--family", choices=("patch", "descriptor", "sequence"), default="patch")
    parser.add_argument("--phase", type=int, default=6)
    parser.add_argument("--lateral", type=float, default=.05)
    parser.add_argument("--yaw", type=float, default=.5)
    trials(**vars(parser.parse_args()))
