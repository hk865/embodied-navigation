"""在已完成的同核完整矩阵上做分层、相互作用和处理时间复核。"""
import argparse
import json
from pathlib import Path

import numpy as np

from embodied_navigation.localization_mapping.livo_research.effects import (
    directions, divergence, effects, stratified, table_rows, timing, weak_masks,
)
from embodied_navigation.localization_mapping.livo_research.rollup import PRIMARY, table


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","cache","sensors"):
        p.add_argument(name,type=Path)
    p.add_argument("sequences",nargs="+")
    a=p.parse_args()
    stage=a.root/"scores"/"delay-1"
    stats=[]
    factors=[]
    weak=[]
    axes=[]
    drift=[]
    checks=[]
    for seq in a.sequences:
        m=seq.startswith("Dynamic")
        sources=["laser"] if seq.startswith("Hilti") else ["depth","avia"]
        base=a.cache if seq in ("Dynamic01","Dynamic03") else a.sensors
        ref=base/(("M3DGR_"+seq) if m else seq)/"gt.tum"
        gt=np.loadtxt(ref) if ref.exists() else None
        trees={}
        for cpu in ("P","E"):
            dst=stage/cpu/seq
            rows=table_rows(dst/"summary.csv")
            info=json.loads((dst/"pose.json").read_text())
            folders={name:a.root/path for name,path in info["groups"].items()}
            trees[cpu]=folders
            if set(PRIMARY)-folders.keys():
                raise ValueError("incomplete matrix")
            baseline=weak_masks(folders["00O"])
            for row in rows:
                arm=row["arm"]
                src=folders[arm]
                row.update(timing(src))
                row["folder"]=str(src.relative_to(a.root))
                stats.append(row)
                if arm in PRIMARY:
                    for x in stratified(src,gt,baseline):
                        weak.append(dict(sequence=seq,cpu=cpu,arm=arm,lost_s=row["lost_s"],**x))
            factors.extend(effects(rows,sources))
            for arm in ("00O","11W"):
                src=a.root/("activation-standard-"+cpu)/seq/arm
                if (src/"receipt.json").is_file():
                    axes.extend(dict(sequence=seq,cpu=cpu,arm=arm,**x) for x in directions(src))
            for first,second in (("stock","recorded"),("safety","00O")):
                if first in folders and second in folders:
                    compare=divergence(folders[first],folders[second]) if first!="stock" else {}
                    p1,p2=(json.loads((folders[arm]/"receipt.json").read_text()) for arm in (first,second))
                    same={k:p1[k]["sha256"]==p2[k]["sha256"] for k in ("post_vio_odometry","aft_mapped_to_init")}
                    checks.append(dict(sequence=seq,cpu=cpu,first=first,second=second,**same,**compare))
        for arm in PRIMARY:
            drift.append(dict(sequence=seq,arm=arm,**divergence(trees["P"][arm],trees["E"][arm])))
    for name,rows in (("all",stats),("effects",factors),("weak",weak),
                      ("directions",axes),("divergence",drift),("baseline",checks)):
        if rows:
            table(a.root/"scores"/(name+".csv"),rows)
            print(name,len(rows))


if __name__=="__main__":
    main()
