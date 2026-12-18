"""将联合前端、因果历史维护和分时段评测做成便携的只读对照页。"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from itertools import chain

from embodied_navigation.localization_mapping.livo_research.effects import table_rows
from embodied_navigation.localization_mapping.livo_research.rollup import PRIMARY, table


def number(x):
    return round(float(x), 7) if x not in (None, "") else None


def pack(row, tier, method, journal=None):
    journal = journal or {}
    item = dict(data=row["sequence"], core=row["cpu"], tier=tier, name=method)
    fields = {
        "ate": "livo_rmse_mm", "end": "livo_end_position_mm", "turn": "livo_end_angle_deg",
        "velocity": "livo_delta1s_mm", "lost": "lost_s", "control": "last_segment_mm",
        "match": "laser_matched", "insert": "laser_inserted", "blocks": "patch_selected",
        "retired": "retired", "soft": "softened", "active": "n", "p95": "p95_ms",
    }
    for label, key in fields.items():
        item[label] = number(row.get(key) or journal.get(key))
    for channel in ("depth", "avia", "laser"):
        for field in ("coverage", "hit", "native_median_mm", "native_p90_mm",
                      "common_median_mm", "pair_base_median_mm"):
            key = channel+"_"+field
            if row.get(key):
                item[key] = number(row[key])
        if channel+"_common_median_mm" in item:
            change = item[channel+"_common_median_mm"]-item[channel+"_pair_base_median_mm"]
            item[channel+"_paired_delta_mm"] = round(change, 5)
    return item


def samples(scores, ghost):
    main = [*PRIMARY, "stock", "recorded", "safety", "14W", "15W", "06O"]
    for row in table_rows(scores/"all.csv"):
        if row["arm"] in main:
            yield "scores", row["arm"], pack(row, "joint", row["arm"])
    logs = {(r["batch"], r["arm"], r["sequence"], r["cpu"], r["policy"]): r
            for r in table_rows(ghost/"online.csv")}
    for batch in ("dev2", "reserve", "line", "support", "channels"):
        for file in sorted(ghost.glob(batch+"-*/delay-1/*/*/summary.csv")):
            group = file.parents[3].name
            arm = group.split("-")[1]
            for row in table_rows(file):
                key = (batch, arm, row["sequence"], row["cpu"], row["arm"])
                if key not in logs:
                    continue
                tier = batch if batch in ("line", "support", "channels") else "history"
                method = arm+" / "+row["arm"]
                yield group, row["arm"], pack(row, tier, method, logs[key])
    seen = set()
    for group in ("consistency", "extras", "timing"):
        for file in sorted((scores/group).glob("delay-1/*/*/summary.csv")):
            for row in table_rows(file):
                key = (row["sequence"], row["cpu"], row["arm"])
                if "-" in row["arm"] and key not in seen:
                    seen.add(key)
                    yield group, row["arm"], pack(row, "more", row["arm"])


def supplementary(ghost, motion, held):
    """补充阶段继续相对同序列 00O 显示，干预解释需要回到各自母臂。"""
    info = {}
    if (ghost/"local.csv").is_file():
        info = {(r["run"], r["sequence"]): r for r in table_rows(ghost/"local.csv")}
    for batch in ("local", "influence"):
        for path in sorted(ghost.glob(batch+"-*/delay-1/*/*/summary.csv")):
            group = path.parents[3].name
            for row in table_rows(path):
                name = row["arm"]
                if name in ("00O", "00W", "11W"):
                    continue
                run = batch+"-"+name+"-"+row["cpu"]
                log = info.get((run, row["sequence"]), {})
                result = pack(row, batch, group.split("-")[1]+" / "+name, log)
                if row["sequence"] == "Corridor02":
                    result.update(held.get(run, {}))
                if log:
                    result["deferred"] = int(log["held_ids"])
                yield group, name, result
    if motion is None:
        return
    decisions = {r["group"]: r for r in table_rows(motion/"qa/all/motion.csv")}
    for path in sorted((motion/"scores").glob("delay-1/*/*/summary.csv")):
        for row in table_rows(path):
            name, cpu = row["arm"], row["cpu"]
            if name == "00O":
                continue
            prefix = "" if "-" in name else "observe-"
            # 动态组的母臂仅有共同射线，复用原轨迹，不填造干预计数。
            log = decisions.get(prefix+name+"-"+cpu, {})
            if not log and "-" in name:
                raise ValueError(f"missing motion check {name} {cpu}")
            result = pack(row, "motion", name, log)
            if log:
                result["substituted"] = int(log["replaced"])
                if row["sequence"] == "Corridor02":
                    result.update(reverse50=int(log["arm_reverse"]),
                                  reverse180=int(log["arm_late_reverse"]))
            yield "motion", name, result


def append_blocks(groups, source, label=None):
    for row in table_rows(source):
        if row["seconds"] != "10":
            continue
        key = label or row["experiment"], row["arm"], row["sequence"], row["cpu"]
        groups[key].setdefault(row["channel"], []).append([
            int(row["block"]), round(float(row["cover_pp"]), 5), round(float(row["hit_pp"]), 5)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("scores", "ghost_scores", "validation", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--motion", type=Path, help="相邻运动补充组运行根")
    args = p.parse_args()
    groups = defaultdict(dict)
    append_blocks(groups, args.validation/"blocks.csv")
    if args.motion:
        append_blocks(groups, args.validation/"motion/blocks.csv", "motion")
    rows, index = [], []
    conflicts = {}
    if (args.ghost_scores/"corridor.csv").is_file():
        for r in table_rows(args.ghost_scores/"corridor.csv"):
            if r["start"] in ("50", "180"):
                conflicts.setdefault(r["run"], {})["reverse"+r["start"]] = int(r["reverse"])
    stages = samples(args.scores, args.ghost_scores), supplementary(args.ghost_scores, args.motion, conflicts)
    for group, arm, result in chain(*stages):
        if conflicts and group == "channels-11W" and result["data"] == "Corridor02":
            result.update(conflicts["channels-"+arm+"-"+result["core"]]
                          if arm not in ("watch", "lidar", "full")
                          else conflicts["influence-"+arm+"-"+result["core"]])
        key = group, arm, result["data"], result["core"]
        index.append(dict(source=group, variant=arm, **result))
        result["trace"] = groups.get(key, {})
        rows.append(result)
    if len(set((r["data"], r["core"], r["tier"], r["name"]) for r in rows)) != len(rows):
        raise ValueError("duplicate display record")
    target = args.out
    target.mkdir(parents=True, exist_ok=True)
    table(target/"catalog.csv", index)
    template = Path(__file__).with_name("comparison.html").read_text()
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (target/"index.html").write_text(template.replace("__OBSERVATIONS__", payload.replace("<", "\\u003c")))
    print(len(rows), len(groups), sum(bool(r["trace"]) for r in rows))


if __name__ == "__main__":
    main()
