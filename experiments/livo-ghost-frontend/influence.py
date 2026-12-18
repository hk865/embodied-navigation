"""校核走廊逐步激光更新，分别列出激光试配、正式迭代及其最后一次。"""
import argparse
from pathlib import Path
import sys

import numpy as np
import yaml

from embodied_navigation.localization_mapping.livo_research.effects import divergence
from embodied_navigation.localization_mapping.livo_research.receipts import files, verified_run
from embodied_navigation.localization_mapping.livo_research.rollup import table
from embodied_navigation.localization_mapping.livo_research.trajectory import csv

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src/embodied_navigation/localization_mapping"))
from ghost_research.impact import decode, impact, validate_steps, summaries


def evaluate(root, core, name, rows):
    def case(kind, mode):
        return root/f"{kind}-{mode}-{core}"/"Corridor02"/"11W"

    source = case("influence",name)
    base = case("channels","watch")
    def config(group, item):
        return yaml.safe_load((Path(__file__).parent/group/(item+".yaml")).read_text())

    ref = verified_run(base, core, config("channels", "watch"))
    if verified_run(source, core, config("intervals", name)) != ref:
        raise ValueError(f"different inputs {name} {core}")
    if name in ("watch","lidar","full"):
        control = case("channels", name)
        if verified_run(control, core, config("channels", name)) != ref or files(source) != files(control):
            raise ValueError(f"perturbed run {name} {core}")
    y = decode(source/"leverage.bin")
    last = validate_steps(y,csv(source,"laser"))
    q = impact(y)
    if np.max(q["error"]) > 1e-9:
        raise ValueError("pose marginal does not reproduce solver")
    for item in summaries(y, q, last):
        rows.append(dict(cpu=core, policy=name, **item))
    active = (y["active"]==1) & (y["changed"]>0)
    t = np.unique(y["time"][active])-y["time"][0]
    if (name=="pulse" and len(t)!=1) or (name=="watch" and len(t)):
        raise ValueError("unexpected intervention")
    onset = {}
    if len(t):
        i=np.flatnonzero(active)[0]
        onset=dict(first=t[0],last=t[-1],first_change_rows=y["changed"][i],
                   first_n=y["rows"][i],first_mm=q["delta_mm"][i],first_loss=q["direct"][i])
    return dict(cpu=core, policy=name, iterations=len(y["time"]), max_error=q["error"].max(),
                touched=len(t), **onset, **divergence(base,source))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("policies", nargs="+")
    a=p.parse_args()
    records,checks=[],[]
    for c in ("P","E"):
        for k in a.policies:
            s=evaluate(a.root,c,k,records)
            checks.append(s)
            print(c,k,s["iterations"],s["max_error"],s["touched"],flush=True)
    a.output.mkdir(exist_ok=True,parents=True)
    table(a.output/"summaries.csv",records)
    table(a.output/"effects.csv",checks)


if __name__=="__main__":
    main()
