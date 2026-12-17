"""同槽、同时间、同判据对比真实树。最后一整扫只打分，当前仍有行人的束不作残影。"""

import argparse
from pathlib import Path

import numpy as np

from map_io import digest, load_scans, measured, receipt, replay, write_table


def eligible(data):
    """确定末次占据与其后首次实测背景，终点不能受另一次占据或未测污染。"""
    person, returns, bg = data["person"], data["ranges"], data["static"]
    time_idx = np.arange(len(returns))[:, None]
    hit = (person == 1) & measured(returns)
    last = np.max(np.where(hit, time_idx, -1), axis=0)
    old = np.where(last >= 0, returns[last, np.arange(len(last))], np.nan)
    valid_bg = (bg >= .4) & (bg <= 8.)
    free = (person == 0) & measured(returns) & (np.abs(returns - bg) <= .10)
    seen = free & (time_idx > last)
    again = free & np.maximum.accumulate(hit, axis=0) & (time_idx < last)
    first = np.min(np.where(seen, time_idx, len(returns)), axis=0)
    pair = valid_bg & (old >= .4) & (old <= 6.) & (bg - old >= .30)
    clear = pair & free[-1]
    never = valid_bg & ~hit.any(axis=0) & free[-1]
    never &= ~((person < 0) & measured(returns)).any(axis=0)
    plain = valid_bg & (np.abs(data["static_ranges"][-1] - bg) <= .10)
    audit = dict(slots=len(last), person_slots=int((last >= 0).sum()),
                 reoccupied=int(again.any(axis=0).sum()),
                 static_missing=int(((last >= 0) & ~measured(bg)).sum()),
                 static_far=int(((last >= 0) & (bg > 8)).sum()), pairs=int(pair.sum()),
                 final_person=int((pair & hit[-1]).sum()),
                 final_missing=int((pair & ~measured(returns[-1])).sum()),
                 final_unknown=int((pair & (person[-1] < 0) & measured(returns[-1])).sum()),
                 final_disagree=int((pair & (person[-1] == 0) & measured(returns[-1]) & ~free[-1]).sum()),
                 clear=int(clear.sum()), no_training_evidence=int((clear & (first == len(returns)-1)).sum()))
    return clear, never, plain, last, old, first, seen, audit


def categories(pred, bg, old):
    """四类互斥，另记明显偏近预测，后者可与旧前景重叠。"""
    near = np.abs(pred - old) <= .10
    back = np.abs(pred - bg) <= .10
    missing = ~np.isfinite(pred)
    return dict(old=near, bg=back, miss=missing, other=~(near | back | missing),
                short=pred <= bg - .30)


def compare(pair, bg, old, mask):
    """命中和覆盖共用分母，保留净差以及双向转移。"""
    ref, trial = (categories(q[mask], bg[mask], old[mask]) for q in pair)
    row = dict(n=int(mask.sum()))
    for name, state in (("ref", ref), ("B1", trial)):
        row.update({name + "_" + k: int(v.sum()) for k, v in state.items()})
    for a, b in (("old", "bg"), ("old", "miss"), ("bg", "old"), ("bg", "miss"),
                 ("bg", "other"), ("miss", "bg")):
        row[a + "_to_" + b] = int((ref[a] & trial[b]).sum())
    return row


def temporal(zone, pred, bg, old, stamp, clear, seen, first):
    """仅在末次离场后的实测背景帧积累观察时间，不把缺测帧推断为空。"""
    rows = []
    for k, now in enumerate(stamp[:-1]):
        mask = clear & seen[k]
        if mask.any():
            row = compare([p[k] for p in pred], bg, old, mask)
            rows.append(dict(zone=zone, frame=k, stamp=now, step_s=stamp[k+1]-now, **row))
    delays = []
    for arm, z in zip(("ref", "B1"), pred):
        have = (first < len(z)) & clear
        got = (np.abs(z - bg) <= .10) & seen[:-1] & have
        success = got.any(axis=0)
        start = first[success]
        delay = stamp[np.argmax(got[:, success], axis=0)] - stamp[start]
        delays.append(dict(zone=zone, arm=arm, witnessed=int(have.sum()), hit=len(delay),
                           pending=int(have.sum())-len(delay),
                           median_s=float(np.median(delay)) if len(delay) else None,
                           p95_s=float(np.percentile(delay, 95)) if len(delay) else None,
                           old_ray_s=sum(r["step_s"] * r[arm + "_old"] for r in rows),
                           covered_ray_s=sum(r["step_s"] * (r["n"] - r[arm + "_miss"]) for r in rows),
                           observed_ray_s=sum(r["step_s"] * r["n"] for r in rows)))
    return rows, delays


def history_groups(zone, pred, bg, old, clear, last, data):
    """判断遮挡前已有的背景能否重新可见，不把邻束外推视为直接观测。"""
    result = []
    first_hit = np.argmax(data["person"] == 1, axis=0)
    earlier = np.arange(len(data["stamp"]))[:, None] < first_hit
    prior = ((data["person"] == 0) & (np.abs(data["ranges"] - bg) <= .10) & earlier).any(axis=0)
    for arm, z in zip(("ref", "B1"), pred):
        slots = np.flatnonzero(clear)
        before = z[first_hit[slots]-1, slots]
        prev = (first_hit[slots] > 0) & (np.abs(before - bg[slots]) <= .10)
        during = categories(z[last[slots], slots], bg[slots], old[slots])
        after = categories(z[-1, slots], bg[slots], old[slots])
        for name, mask in (("all", clear[slots]), ("measured_before", prior[slots]),
                           ("not_measured_before", ~prior[slots]), ("visible_before", prev)):
            stale = mask & during["old"]
            result.append(dict(zone=zone, arm=arm, group=name, n=int(mask.sum()),
                               at_last_bg=int((mask & during["bg"]).sum()),
                               at_last_old=int(stale.sum()),
                               old_to_bg=int((stale & after["bg"]).sum()),
                               old_to_miss=int((stale & after["miss"]).sum()),
                               final_bg=int((mask & after["bg"]).sum()),
                               final_old=int((mask & after["old"]).sum())))
    return result


def process(source, out, tables):
    zone = source.stem
    data = load_scans(source)
    bg, stamp = data["static"], data["stamp"]
    clear, never, plain, last, old, first, seen, audit = eligible(data)
    tables["selection"].append(dict(zone=zone, **audit))
    print(zone, audit, flush=True)
    for series, times, depth, vectors in (
        ("dynamic", stamp, data["ranges"], data["dirs_by_frame"]),
        ("static", data["static_stamp"], data["static_ranges"], data["static_dirs"]),
    ):
        predictions, logs = [], []
        for mode, arm in enumerate(("ref", "B1")):
            pred, log = replay(out/"map_tree", out/zone/series/arm, mode, data["origin"],
                               data["directions"], times, depth, vectors)
            predictions.append(pred)
            logs.append(log)
            tables["runs"].append(dict(zone=zone, series=series, arm=arm, **log))
        if logs[0]["payload_sha256"] != logs[1]["payload_sha256"]:
            raise ValueError("different replay inputs")
        stop = logs[1]["first_retired"]
        prefix = len(pred) if stop == -1 else stop
        np.testing.assert_array_equal(predictions[0][:prefix], predictions[1][:prefix])
        final = [p[-1] for p in predictions]
        if series == "dynamic":
            groups = (("clear", clear, old), ("unaffected", never, np.full_like(old, np.nan)))
            for k in np.unique(last[clear]):
                row = compare(final, bg, old, clear & (last == k))
                tables["epochs"].append(dict(zone=zone, last_person_frame=k, last_person_s=stamp[k],
                                              held_out_after_s=stamp[-1]-stamp[k], **row))
            tables["history"].extend(history_groups(zone, predictions, bg, old, clear, last, data))
            frames, delays = temporal(zone, predictions, bg, old, stamp, clear, seen, first)
            tables["progress"].extend(frames)
            tables["delay"].extend(delays)
            np.savez_compressed(out/zone/"final.npz", slots=np.flatnonzero(clear),
                                last=last[clear], first=first[clear], old=old[clear],
                                bg=bg[clear], ref=final[0][clear], B1=final[1][clear])
        else:
            groups = (("static", plain, np.full_like(old, np.nan)),)
        for group, mask, foreground in groups:
            row = dict(zone=zone, group=group, **compare(final, bg, foreground, mask))
            tables["summary"].append(row)
            print(row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("zones", nargs="*")
    args = parser.parse_args()
    out = args.run / "map"
    if (out/"manifest.json").exists():
        raise FileExistsError("已归档，请指定新的 run")
    tables = {k: [] for k in ("selection", "runs", "summary", "epochs", "progress", "delay", "history")}
    inputs = {}
    sources = []
    for zone in args.zones or ("stairs", "corridor", "room", "lobby"):
        path = args.run/"scans"/(zone+".npz")
        if not path.is_file():
            path = args.run/zone/(zone+".npz")
        inputs[str(path.relative_to(args.run))] = digest(path)
        sources.append(path)
    for path in sources:
        process(path, out, tables)
    for key, rows in tables.items():
        write_table(out/(key+".csv"), rows)
    receipt(out, args.base, inputs)


if __name__ == "__main__":
    main()
