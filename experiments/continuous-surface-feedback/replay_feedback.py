"""逐帧回放并封存估计值和运行成本。不调用评分器，不读后端、真值和最终轨迹。"""

import argparse
from pathlib import Path
from time import perf_counter_ns

import cv2

from embodied_navigation.localization_mapping.continuous_surface.constraints import read_guard
from embodied_navigation.localization_mapping.continuous_surface.trace import summarize, write_trace

from arrival_stream import RecordedStream
from feedback import CausalFeedback, ARMS, perturb
from observable_map import FrozenSurface
from photometric_factors import PatchLibrary
from visits import MAPS, VISITS

__all__ = (
    "replay", "summarize", "write_trace",
)


def replay(source, run, guard_root, name, visit, arm, out, budget=2304, stride=1,
           normal_mode="all", limit=None, initial=None, blackout=False, offset=None):
    """顺序回放指定复访趟次，将估计过程和评分隔离。"""
    if visit in name:
        raise ValueError("当前观测的访问段不得参与冻结地图建模")
    cv2.setNumThreads(1)
    start = perf_counter_ns()
    stream = RecordedStream(source, run, visit)
    policy = ARMS[arm]
    surface = FrozenSurface(source, run, name, original=arm=="mesh")
    guard = read_guard(guard_root)
    library = None
    if policy.photo != "none":
        library = PatchLibrary(surface, run/"models"/name, stream.intrinsics)
    if offset is not None:
        initial = perturb(stream.body[0], 1., *offset)
    system = CausalFeedback(surface, guard, policy, library, initial)
    load_ms = (perf_counter_ns()-start)/1.e6
    rows, states, camera = [], [], []
    n = len(stream.body) if limit is None else min(limit, len(stream.body))
    for i in range(n):
        start = perf_counter_ns()
        obs = stream.frame(i, budget if i % stride == 0 else 0)
        if blackout:
            from dataclasses import replace
            obs = replace(obs, image=None)
        read = perf_counter_ns()
        pose, decision = system.update(obs, normal_mode)
        states.append(pose)
        camera.append(pose @ obs.T_body_camera)
        rows.append(dict(stamp=obs.stamp_ns, available=obs.max_event, trigger=obs.event, **vars(decision),
                         read_ms=(read-start)/1.e6, runtime_ms=(perf_counter_ns()-start)/1.e6))
        if (i+1) % 1000 == 0:
            print(visit, arm, i+1, flush=True)
    extra = dict(visit=visit, map=name, revision=surface.revision, arm=arm, budget=budget, stride=stride,
                 normal_mode=normal_mode, startup_ms=load_ms, blackout=blackout,
                 initial=None if initial is None else initial.tolist())
    write_trace(out, visit, rows, states, camera, extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "run", "guard_root"):
        parser.add_argument(field, type=Path)
    parser.add_argument("name", choices=MAPS)
    parser.add_argument("visit", choices=VISITS)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--budget", type=int, default=2304)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--normal-mode", choices=("all", "floor", "corridor"), default="all")
    parser.add_argument("--blackout", action="store_true")
    parser.add_argument("--offset", nargs=2, type=float, metavar=("METRES", "DEGREES"))
    replay(**vars(parser.parse_args()))
