"""复核局部支撑、真实撤销和逐代查询。同名 ID 仅在同次回放内配对。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml

from embodied_navigation.localization_mapping.livo_research.effects import table_rows, timing
from embodied_navigation.localization_mapping.livo_research.receipts import files, verified_run
from embodied_navigation.localization_mapping.livo_research.rollup import table
from embodied_navigation.localization_mapping.livo_research.trajectory import csv

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src/embodied_navigation/localization_mapping"))
from ghost_research.records import journal, peak, deferred_outcomes


def local_rows(root, reference, source):
    folder = Path(__file__).parent
    _, mode, choice, cpu = source.parents[1].name.split("-")
    plan = folder/"local"/(mode+"-"+choice+".yaml")
    base = folder/("temporal.yaml" if "dev2" in reference.parents[1].name else "channels/"+mode+".yaml")
    if verified_run(reference, cpu, yaml.safe_load(base.read_text())) != verified_run(
            source, cpu, yaml.safe_load(plan.read_text())):
        raise ValueError(f"different replay {source}")
    scenario=source.parents[1].name
    settings=json.loads((source/"receipt.json").read_text())["config"]
    rule=settings["local_support"]
    data=csv(source,"local_cost")
    scan=csv(source,"laser")
    if not np.array_equal(data["time"],scan["time"]) or not np.array_equal(data["count"],scan["points"]):
        raise ValueError("missing local history")
    requests=table_rows(source/"local_support.csv")
    events=table_rows(source/"ghost_events.csv")

    def identity_key(r):
        return tuple(r[k] for k in ("time","id","version","x","y","z","first_free","moving"))

    if ([identity_key(r) for r in requests if r["deferred"]=="0"] != [identity_key(r) for r in events]):
        raise ValueError("different event journal")
    equal = all(r["deferred"]=="0" for r in requests)
    if equal and files(reference)!=files(source):
        raise ValueError(f"inactive rule changed outputs {source}")
    for r in requests:
        overlap=(r["plane"]=="1" and rule in ("plane","either") or
                 r["match"]=="1" and rule in ("assigned","either"))
        if (r["deferred"]=="1") != overlap or float(r["assigned_time"])>float(r["time"]):
            raise ValueError(f"non-causal veto {r}")
    cost=(root/"cost"/scenario/source.parent.name/source.name).with_suffix(".txt")
    return dict(run=scenario,sequence=source.parent.name,cpu=scenario[-1],arm=source.name,rule=rule,
                equality_checked=equal,requests=len(requests),
                plane=sum(r["plane"]=="1" for r in requests),assigned=sum(r["match"]=="1" for r in requests),
                union=sum(r["plane"]=="1" or r["match"]=="1" for r in requests),
                **deferred_outcomes(requests,events),
                cache_mb=data["bytes"].max()/2**20,peak_mib=peak(cost),
                cache_med_ms=np.median(data["cache_ms"]),cache_p95_ms=np.percentile(data["cache_ms"],95),
                **journal(source),**timing(source))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    rows=[]
    for path in sorted(a.root.glob("local-*-?/*/*/receipt.json")):
        source=path.parent
        seq,name=source.parent.name,source.parents[1].name
        _,base,rule,cpu=name.split("-")
        if seq=="Dynamic03":
            parent="dev2-temporal" if base=="full" else "control-camera"
        else:
            parent="channels-"+base
        ref=a.root/(parent+"-"+cpu)/seq/source.name
        r=local_rows(a.root,ref,source)
        print(name,seq,r["requests"],r["plane"],r["assigned"],r["held"],r["retired"],flush=True)
        rows.append(r)
    table(a.output,rows)


if __name__=="__main__":
    main()
