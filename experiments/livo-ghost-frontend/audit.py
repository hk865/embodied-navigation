"""用联合实验的计时与时轴核验器独立检查真实 J 回放，PYTHONPATH 指向联合分支的 src。"""
import argparse
from pathlib import Path
import sys

import yaml

from embodied_navigation.localization_mapping.livo_research.effects import timing
from embodied_navigation.localization_mapping.livo_research.rollup import digest, index, table
from embodied_navigation.localization_mapping.livo_research.receipts import verified_run

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src/embodied_navigation/localization_mapping"))
from ghost_research.records import batches, journal, peak


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("joint","root","output"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    baseline, hashes = {}, {}

    def hashset(folder):
        if folder not in hashes:
            hashes[folder]={name:digest(folder/name) for name in
                            ("windows.csv","aft_mapped_to_init.tum","post_vio_odometry.tum",
                             "updates.bin","planes.bin")}
        return hashes[folder]

    data=[]
    checks=[]
    for folder in batches(args.root):
        batch, tag = folder.parents[1].name.split("-",1)
        policy, cpu = tag.rsplit("-",1)
        arm=folder.name
        seq=folder.parent.name
        k=seq,cpu
        if k not in baseline:
            baseline[k]=index(args.joint,seq,cpu)[0]
        ref=baseline[k][arm]
        defs = Path(__file__).parent
        overlay = (defs/"channels" if batch == "channels" else defs)/(policy+".yaml")
        params = yaml.safe_load(overlay.read_text())
        case = verified_run(folder, cpu, params, events=params["maintenance"] != "off")
        if verified_run(ref, cpu, events=False) != case:
            raise ValueError(f"different input: {folder}")
        row=dict(batch=batch, policy=policy, cpu=cpu, sequence=seq, arm=arm,
                 **journal(folder), **timing(folder))
        cost=(args.root/"cost"/folder.relative_to(args.root)).with_suffix(".txt")
        if cost.exists():
            row["peak_mib"]=peak(cost)
        data.append(row)
        if policy in ("off","legacy","observe","serial","views-serial"):
            if policy in ("serial","views-serial"):
                pair="guarded" if policy=="serial" else "views"
                ref=args.root/f"{batch}-{pair}-{cpu}"/seq/arm
            compared=hashset(ref)
            same={k:x==compared[k] for k,x in hashset(folder).items()}
            checks.append(dict(batch=batch,policy=policy,cpu=cpu,sequence=seq,arm=arm,
                               all_equal=all(same.values()),**same))
    args.output.mkdir(parents=True,exist_ok=True)
    table(args.output/"online.csv",data)
    table(args.output/"checks.csv",checks)
    if not all(x["all_equal"] for x in checks):
        raise ValueError("control changed association, pose or map")
    print(len(data),len(checks),sum(x["all_equal"] for x in checks))


if __name__=="__main__":
    main()
