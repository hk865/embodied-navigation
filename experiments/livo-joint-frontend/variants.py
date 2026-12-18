"""在相同物理核型上给新算法补测，沿用原回放的对齐与树查询。"""
import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.livo_research.rollup import (
    flat_rows, index, predictions, table,
)
from embodied_navigation.localization_mapping.livo_research.trajectory import score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "sensors", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("sequence")
    p.add_argument("cpu", choices=["P", "E"])
    p.add_argument("variants", nargs="+", help="已有组名称，或添加名称=路径")
    p.add_argument("--gap", type=float, default=1.)
    p.add_argument("--pose-only", action="store_true")
    a = p.parse_args()
    seq, root = a.sequence, a.root
    source_name = "M3DGR_"+seq if seq.startswith(("Dynamic","Corridor")) else seq
    auxiliary = a.sensors/source_name
    gt = a.cache/source_name if seq in ("Dynamic01","Dynamic03") else auxiliary
    prior, _ = index(root, seq, a.cpu)
    dirs = {"00O": prior["00O"]}
    for item in a.variants:
        name, _, location = item.partition("=")
        if name in dirs or Path(name).name != name:
            raise ValueError(f"duplicate or invalid variant: {name}")
        path = Path(location) if location else prior[name]
        record = json.loads((path/"receipt.json").read_text())
        if not all((int(k)<8) == (a.cpu=="P") for k in record["cpu"]):
            raise ValueError(f"different core type: {name}")
        dirs[name] = path
    dst = a.output/f"delay-{a.gap:g}"/a.cpu/seq
    dst.mkdir(parents=True, exist_ok=True)
    poses = score(seq, dirs, gt)
    info = dict(groups={k:str(v) for k,v in dirs.items()}, poses=poses)
    (dst/"pose.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
    sources = ({"laser": auxiliary/"heldout.npz"} if seq=="Hilti_Exp18" else
               {"depth": root/"depth"/(seq+".npz"), "avia": auxiliary/"avia.npz"})
    maps = {}
    if not a.pose_only:
        for kind, src in sources.items():
            maps[kind] = predictions(dirs, src, root/"render.so", dst/kind, a.gap, kind!="depth")
            (dst/(kind+".json")).write_text(json.dumps(maps[kind], indent=2, allow_nan=False)+"\n")
    rows = list(flat_rows(seq, a.cpu, poses, maps))
    table(dst/"summary.csv", rows)
    for r in rows:
        feature = next(iter(sources))
        print(seq, a.cpu, r["arm"], "jump", round(r["lost_s"] or 0, 2),
              "pos", round(r.get("livo_rmse_mm",r.get("livo_end_position_mm")), 3),
              "med/cov/hit", *(round(r.get(feature+"_"+k,-1),5) for k in
                              ("native_median_mm","coverage","hit")),flush=True)


if __name__ == "__main__":
    main()
