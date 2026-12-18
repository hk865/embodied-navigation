"""校验三个真实干预的角点等价性，并记录第一次动作与第一次轨迹分叉。"""
import argparse
from pathlib import Path
import sys

import numpy as np
import yaml

from embodied_navigation.localization_mapping.livo_research.effects import divergence, timing
from embodied_navigation.localization_mapping.livo_research.receipts import files, verified_run
from embodied_navigation.localization_mapping.livo_research.rollup import index, table
from embodied_navigation.localization_mapping.livo_research.trajectory import csv

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src/embodied_navigation/localization_mapping"))
from ghost_research.records import journal, peak

ACTIONS = dict(watch="000", lidar="100", image="010", remove="001",
               soft="110", range="101", camera="011", full="111")


def first(d, *keys):
    idx = np.flatnonzero(np.logical_or.reduce([d[k]>0 for k in keys]))
    return float(d["time"][idx[0]]-d["time"][0]) if len(idx) else None


def compare(args, core, seq):
    arm = {"Dynamic01": "00O", "Corridor02": "11W"}[seq]
    orig = index(args.joint, seq, core)[0][arm]
    ref = args.root/f"dev2-temporal-{core}"/seq/arm
    baseline = verified_run(orig, core, events=False)
    root = Path(__file__).parent
    if verified_run(ref, core, yaml.safe_load((root/"temporal.yaml").read_text())) != baseline:
        raise ValueError(f"different reference {ref}")
    for name, bits in ACTIONS.items():
        if args.corners and name not in ("watch", "full"):
            continue
        key = Path(f"channels-{name}-{core}")/seq/arm
        source = args.root/key
        overlay = yaml.safe_load((root/"channels"/(name+".yaml")).read_text())
        code = "".join(str(int(overlay["maintenance_"+k])) for k in ("lidar", "image", "remove"))
        if code != bits or verified_run(source, core, overlay) != baseline:
            raise ValueError(f"different inputs {key}")
        stats = journal(source)
        if name in ("watch", "full"):
            target = ref if name == "full" else orig
            packet = files(source)
            checks = {k: v == packet[k] for k, v in files(target).items()}
            if not all(checks.values()):
                raise ValueError(f"changed output {key} {checks}")
            print(key, len(checks), "identical", flush=True)
        history = csv(source, "ghost")
        # 撤面后，旧引用的失效独立于是否提前暂停。
        if bits[0] == "0" and stats["softened"]:
            raise ValueError(f"unexpected softening {key}")
        if bits[1:] == "00" and (stats["visual_old"] or stats["visual_new"]):
            raise ValueError(f"unexpected image intervention {key}")
        if bits[2] == "0" and stats["retired"]:
            raise ValueError(f"unexpected retirement {key}")
        position = np.loadtxt(source/"post_vio_odometry.tum")
        yield dict(sequence=seq, cpu=core, arm=arm, name=name, actions=bits,
                   **stats, **timing(source),
                   peak_mib=peak((args.root/"cost"/key).with_suffix(".txt")),
                   first_soft_s=first(history,"softened"),
                   first_visual_s=first(history,"visual_old","visual_new"),
                   first_delete_s=first(history,"retired"),
                   travelled_m=np.linalg.norm(np.diff(position[:, 1:4],axis=0),axis=1).sum(),
                   **{"change_"+k:v for k,v in divergence(orig,source).items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("joint", "root", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("sequences", nargs="+")
    p.add_argument("--cores", nargs="+", choices=["P", "E"], default=["P", "E"])
    p.add_argument("--corners", action="store_true")
    a = p.parse_args()
    rows = [r for s in a.sequences for c in a.cores for r in compare(a,c,s)]
    a.output.parent.mkdir(exist_ok=True, parents=True)
    table(a.output, rows)


if __name__ == "__main__":
    main()
