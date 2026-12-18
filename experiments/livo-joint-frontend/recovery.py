"""用独立人区掩码复核后续测距，参考运动路径全程固定。"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from embodied_navigation.localization_mapping.livo_research.recovery import compare
from embodied_navigation.localization_mapping.livo_research.rollup import predictions, table


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("masks","people_module","root","scores","output"):
        p.add_argument(x,type=Path)
    p.add_argument("--query",default="00O")
    p.add_argument("--arms",nargs="+")
    p.add_argument("--window",type=float,default=1.5)
    p.add_argument("--aligned",type=Path,help="用与掩码同一纳秒的深度重新渲染，写入独立目录")
    a=p.parse_args()
    cv2.setNumThreads(1)
    sys.path.insert(0,str(a.people_module.resolve()))
    from people_score import regions
    info=json.loads((a.scores/"pose.json").read_text())
    selected=a.arms or list(info["groups"])
    paths={k:a.scores/"depth"/(k+".npz") for k in selected}
    if a.aligned:
        a.aligned.mkdir(parents=True,exist_ok=True)
        source=a.aligned/"targets.npz"
        with np.load(a.masks) as m:
            if not np.array_equal(m["depth_ns"],m["rgb_ns"]):
                raise ValueError("different RGB-D timestamps")
            if not source.exists():
                np.savez_compressed(source,time=m["t"],depth=m["depth"])
            else:
                with np.load(source) as z:
                    if not np.array_equal(z["time"],m["t"]) or not np.array_equal(z["depth"],m["depth"]):
                        raise ValueError("different RGB-D samples")
        dirs={k:a.root/info["groups"][k] for k in selected}
        predictions(dirs,source,a.root/"render.so",a.aligned,1.,False)
        paths={k:a.aligned/(k+".npz") for k in selected}
    reference=a.root/info["groups"][a.query]
    rows=list(compare(paths,a.masks,reference,regions,a.window))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    table(a.output,rows)
    for r in rows:
        if r["region"]=="cleared":
            print(r["arm"],*(r[k] for k in ("n","hit","near","fixed","uncovered","retained","lost_good")))


if __name__=="__main__":
    main()
