"""按全体目标加权求覆盖与命中，逐查询统计耗时与候选差异。"""
import json
from pathlib import Path
import sys

import numpy as np


def summary(windows):
    apps = {}
    for arm in windows[0]["caches"]:
        rows = [r for w in windows for r in w["rows"] if r["arm"] == arm]
        valid, pred, hits = [sum(r[k] for r in rows) for k in ("valid", "predicted", "hits")]
        cache = [w["caches"][arm] for w in windows]
        apps[arm] = dict(valid=valid, predicted=pred, hit=hits, miss=pred-hits,
                         cover_pct=round(100*pred/valid, 4), hit_pct=round(100*hits/valid, 4),
                         p95_ms=round(float(np.percentile([r["ms"] for r in rows], 95)), 4),
                         peak=max(c["peak"] for c in cache), reloads=sum(c["reloads"] for c in cache),
                         loads=sum(c["loads"] for c in cache),
                         different=sum(sorted(r["ids"]) != [8, 9] for r in rows))
    return apps


def revisions(windows, slot):
    edits = [w["updates"][slot] for w in windows if not w["updates"][slot]["rejected"]]
    return dict(revisions=len(edits), modified=sum(e["modified"] for e in edits),
                checks=sum(e["checked"] for e in edits),
                **{k: round(float(np.median([r[k] for r in edits])), 4)
                   for k in ("refresh_ms", "full_ms", "publish_ms")})


if __name__ == "__main__":
    windows = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
    assert len(windows) == 9 and all(len(w["rows"]) == 80 for w in windows)
    scores = {k: summary([w for w in windows if w["name"] == k]) for k in sorted({w["name"] for w in windows})}
    scores["all"] = summary(windows)
    scores["updates"] = [revisions(windows, i) for i in (0, 1)]
    scores["max_archive_xyz"] = max(w["archive"] for w in windows)
    scores["example_rows"] = sum(w["example"]["rows"] for w in windows)
    print(json.dumps(scores, indent=2))
