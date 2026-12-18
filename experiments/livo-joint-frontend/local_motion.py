"""在已完成的真实树上交换相邻视角运动，不运行或更改前端。"""
import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.livo_research.local_motion import measure, transfer
from embodied_navigation.localization_mapping.livo_research.map_query import Depth, Laser, renderer
from embodied_navigation.localization_mapping.livo_research.receipts import verified_run
from embodied_navigation.localization_mapping.livo_research.rollup import table


def cases(seq, core, root, history):
    stage = root/"scores"/"delay-1"/core/seq
    paths = {k: root/v for k, v in json.loads((stage/"pose.json").read_text())["groups"].items()}
    current = "00G" if seq == "Corridor02" else "11W"
    parent = "11W" if seq == "Corridor02" else "00O"
    yield current, paths["00O"], paths[current], stage, "00O", current
    location = history/("dev2-temporal-"+core)/seq/parent
    extra = history/"scores"/("dev2-"+parent)/"delay-1"/core/seq
    yield parent+"-temporal", paths[parent], location, extra, parent, "temporal"


def compute(args):
    render = renderer(args.root/"render.so")
    for seq in args.sequences:
        sources = dict(depth=Depth(args.root/"depth"/(seq+".npz")),
                       avia=Laser(args.pack/("M3DGR_"+seq)/"avia.npz"))
        for core in ("P", "E"):
            for name, a, b, stage, x, y in cases(seq, core, args.root, args.history):
                source = verified_run(a, core, events=False)
                target = (verified_run(b, core, {"maintenance": "temporal", "maintenance_workers": 4})
                          if y == "temporal" else verified_run(b, core, events=False))
                if source != target:
                    raise ValueError(f"incompatible timing {a} {b}")
                for kind, sampler in sources.items():
                    va, vb = (stage/kind/(arm+".npz") for arm in (x, y))
                    out = args.output/seq/core/name/kind
                    out.mkdir(parents=True, exist_ok=False)
                    if core == "P" and x == "00O" and y != "temporal":
                        transfer(a, a, va, sampler, render, out/"AA.npz")
                    transfer(b, a, vb, sampler, render, out/"BA.npz")
                    transfer(a, b, va, sampler, render, out/"AB.npz")
                    for row in measure([va, out/"AB.npz", out/"BA.npz", vb]):
                        yield dict(sequence=seq, cpu=core, arm=name, channel=kind, **row)
                    print(seq, core, name, kind, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "pack", "history", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("sequences", nargs="+", choices=("Dynamic01", "Dynamic03", "Corridor02"))
    a = p.parse_args()
    rows = list(compute(a))
    table(a.output/"effects.csv", rows)


if __name__ == "__main__":
    main()
