"""汇总三分支逐组评分，并按原分母核对每一行。"""
import csv
import json
from pathlib import Path
import sys

from counterfactual import TOPICS, RUN, save
from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.localization_mapping.probability_map import trajectory_score as ts


def collect(runs):
    rows = []
    for seq in ("Dynamic01", "Dynamic03"):
        for group in ("O", "S"):
            for prefix, topic in TOPICS.items():
                batch = runs/topic/RUN/group
                score = json.loads((batch/"evaluation"/(seq+".json")).read_text())
                focus = ["ref", prefix+"1", prefix+"2"]
                for arm in focus:
                    directory = batch/"matrix"/seq/arm
                    for f, digest in score["checks"]["sha256"][arm].items():
                        if sha256_file(directory/f) != digest:
                            raise ValueError("回放收据或产物有变化")
                    reference = "C1" if arm == "C2" else "ref"
                    row = dict(seq=seq, group=group, topic=prefix, arm=arm, base=reference)
                    for stage, key in zip(ts.STAGES, ("lio", "vio")):
                        pose = score["pose"]
                        health = pose[stage+"_health"][arm]
                        p = pose[stage][arm]["common"]
                        row.update({key+"_n": p["n"], key+"_gaps": health["gaps"],
                                    key+"_jump": int(health["first_jump_at_s"] is not None)})
                        for metric in ("rmse_mm", "delta1s_mm", "delta5s_mm"):
                            row[key+"_"+metric] = p[metric]
                        row[key+"_change"] = p["rmse_mm"]-pose[stage][reference]["common"]["rmse_mm"]
                    for sensor in ("avia", "depth"):
                        scores = score["mapping"][sensor]
                        row[sensor+"_n"] = scores["rays"]
                        for metric in ("hit", "coverage"):
                            row[sensor+"_"+metric] = 100*scores[arm][metric]
                            row[sensor+"_"+metric+"_pp"] = 100*(scores[arm][metric]-scores[reference][metric])
                        row[sensor+"_common_n"] = scores[arm]["common"]["n"]
                        row[sensor+"_common_mm"] = scores[arm]["common"]["median_mm"]
                    cost = score["costs"][arm]
                    row.update(lio_p95_ms=cost["2"]["p95_ms"], vio_p95_ms=cost["1"]["p95_ms"],
                               peak_MiB=cost["peak_child_kib"]/1024)
                    rows.append(row)
    return rows


def layers(runs):
    """按实际被清退的叶层级复核一次回填机会。"""
    records = []
    for seq in ("Dynamic01", "Dynamic03"):
        for group in ("O", "S"):
            d = runs / TOPICS["C"] / RUN / group / "matrix" / seq / "C2"
            with (d/"retired.csv").open() as file:
                removed = list(csv.DictReader(file))
            with (d/"background.csv").open() as file:
                evidence = list(csv.DictReader(file))
            if [(r["frame"],r["id"]) for r in removed] != [(r["frame"],r["id"]) for r in evidence]:
                raise ValueError("清退和恢复的面身份不同")
            for layer in (0, 1, 2):
                items = [s for r, s in zip(removed, evidence) if int(r["layer"]) == layer]
                records.append(dict(seq=seq, group=group, layer=layer, n=len(items),
                                    any_candidate=sum(int(i["candidates"]) > 0 for i in items),
                                    eligible=sum(int(i["frames"]) >= 2 for i in items),
                                    immediately_fit=sum(int(i["plane"]) >= 0 for i in items)))
    return records


if __name__ == "__main__":
    root = Path(sys.argv[1])
    save(root/"livo-ghost-maintenance"/RUN/"summary.csv", collect(root))
    save(root/"livo-ghost-maintenance"/RUN/"layers.csv", layers(root))
