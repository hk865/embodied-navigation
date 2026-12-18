"""相同核心同一动态室内段，比较真实维护的单线程与并行路径。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml

from embodied_navigation.localization_mapping.livo_research.effects import timing
from embodied_navigation.localization_mapping.livo_research.receipts import files, verified_run
from embodied_navigation.localization_mapping.livo_research.rollup import table
from embodied_navigation.localization_mapping.livo_research.trajectory import csv

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src/embodied_navigation/localization_mapping"))
from ghost_research.records import journal, peak


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    order = ["benchA-serial", "benchA-guarded", "benchB-guarded", "benchB-serial", "cost-off"]
    rows, metrics = [], []
    for label in order:
        key = Path(label+"-P")/"Dynamic01"/"00O"
        folder = args.root/key
        raw = journal(folder)
        raw.update(timing(folder), peak_mib=peak((args.root/"cost"/key).with_suffix(".txt")))
        key = label.split("-")[1]
        overlay = yaml.safe_load((Path(__file__).parent/(key+".yaml")).read_text())
        row = json.loads((folder/"receipt.json").read_text())
        current = (verified_run(folder, "P", overlay, events=key != "off"),
                   row["cpu"], row["binary"], row["library"])
        if not rows:
            reference = current
        if current != reference:
            raise ValueError("different synchronized scans")
        if not label.endswith("-off"):
            packet = files(folder)
            data = csv(folder, "ghost")
            fields = [k for k in data.dtype.names if not k.endswith("_ms")]
            if not rows:
                hashes, values = packet, data[fields]
            if hashes != packet or not np.array_equal(values, data[fields]):
                raise ValueError("parallel outputs differ")
            valid = data["query_ms"] > 0
            query = data["query_ms"][valid]
            graph = data["graph_ms"][valid]
            item = dict(read=query, graph=graph, total=query+graph)
            for name, a in item.items():
                raw[name+"_median_ms"] = np.median(a)
                raw[name+"_p95_ms"] = np.percentile(a, 95)
            metrics.append(item)
        rows.append(dict(order=label, **raw))
    values = []
    for name in metrics[0]:
        one = np.stack([metrics[i][name] for i in (0, 3)])
        four = np.stack([metrics[i][name] for i in (1, 2)])
        ratio = np.median(one)/np.median(four)
        values.append(dict(stage=name, single_median=np.median(one),
                           parallel_median=np.median(four), single_p95=np.percentile(one, 95),
                           parallel_p95=np.percentile(four, 95), speedup=ratio,
                           efficiency=ratio/4, faster=(four.mean(0) < one.mean(0)).mean()))
    args.output.mkdir(exist_ok=True, parents=True)
    table(args.output/"runtimes.csv", rows)
    table(args.output/"parallel.csv", values)
    print(len(rows), len(metrics), hashes)


if __name__ == "__main__":
    main()
