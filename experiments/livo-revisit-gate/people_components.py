"""共同人区连通分量上的匹配和写图诊断。连通分量不能替代实例身份。"""
from pathlib import Path
import csv
import json
import sys

import cv2
import numpy as np

from depth_diagnostics import local
from people_score import camera_points, counts, near_depth, pct, regions, table


def projection(calib, frame, depth, labels):
    scan, pose = frame
    xyz = camera_points(scan["xyz"], pose, *calib[1:])
    ix, u, v, _, _ = near_depth(calib[0], xyz, depth)
    return labels[v, u], v, scan["flags"][ix]


def parts(v, flags, y, height):
    result = counts(flags, "all")
    groups = 3*(v-y)//height
    for i, name in enumerate(("top", "middle", "bottom")):
        result.update(counts(flags[groups == i], name))
    return result


def summarise(rows):
    n = np.array([r["all"] for r in rows], int)
    writes = np.array([r["all_inserted"] for r in rows], int)
    matches = np.array([r["all_matched"] for r in rows], int)
    out = dict(components=len(rows), components_all_blocked=int((writes == 0).sum()),
               at_least_90=int((writes*10 <= n).sum()), at_least_half=int((writes*2 <= n).sum()),
               any_inserted=int((writes > 0).sum()), partial=int(((writes > 0) & (writes < n)).sum()),
               all_inserted=int((writes == n).sum()), any_matched=int((matches > 0).sum()),
               touching_edge=sum(r["clipped"] for r in rows),
               median_block_pct=float(np.median(100*(1.-writes/n))) if len(rows) else None)
    for name in ("all", "top", "middle", "bottom"):
        total = sum(r[name] for r in rows)
        blocked = total - sum(r[name+"_inserted"] for r in rows)
        out[name+"_points"] = total
        out[name+"_blocked"] = blocked
        out[name+"_blocked_pct"] = pct(blocked, total)
    return out


def main(mask_root, joint, seq, output, reference="matrix"):
    output.mkdir()
    roots = {"11W": reference, "14W": "extra"}
    with np.load(mask_root/(seq+".npz")) as src:
        t, depth, masks = (src[k] for k in ("t", "depth", "mask"))
    sources = {arm: local(joint/sub/seq/arm, t, depth.shape[1:]) for arm, sub in roots.items()}
    times = sorted(set.intersection(*(set(scans) for calib, scans in sources.values())))
    counts_all = {arm: 0 for arm in roots}
    qualified = {arm: 0 for arm in roots}
    rows = {arm: [] for arm in roots}
    for i in times:
        mask = regions(masks[i], slice(None), slice(None))[0]
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        points = {arm: projection(calib, scans[i], depth[i], labels) for arm, (calib, scans) in sources.items()}
        for arm, (classes, _, _) in points.items():
            counts_all[arm] += int(np.count_nonzero(classes))
        for k in range(1, n):
            x, y, w, h, area = map(int, stats[k])
            if h < 32:
                continue
            active = {}
            for arm, (classes, v, flags) in points.items():
                use = classes == k
                if np.count_nonzero(use) >= 10:
                    qualified[arm] += 1
                    active[arm] = parts(v[use], flags[use], y, h)
            if len(active) < len(roots):
                continue
            clipped = x == 0 or y == 0 or x+w == mask.shape[1] or y+h == mask.shape[0]
            for arm, metrics in active.items():
                rows[arm].append(dict(image=i, component=k, x=x, y=y, width=w, height=h,
                                      area=area, clipped=int(clipped), **metrics))
    report = dict(images=len(times), all_human=counts_all, eligible=qualified)
    for arm in roots:
        folder = reference+"-"+seq if arm == "11W" else "extra-"+seq+"-"+arm
        with (mask_root/folder/"summary.csv").open() as f:
            source = next(row for row in csv.DictReader(f)
                          if row["span"] == "common" and row["label"] == "main" and row["arm"] == arm)
        if counts_all[arm] != int(source["human"]) or len(times) != int(source["frames"]):
            raise ValueError((seq, arm, "point count mismatch"))
        table(output/(arm+".csv"), rows[arm])
        report[arm] = summarise(rows[arm])
        report[arm]["unclipped"] = summarise([r for r in rows[arm] if not r["clipped"]])
    (output/"summary.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), *sys.argv[5:])
