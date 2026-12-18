"""在冻结实扫上独立复核候选邻格的单位。"""
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np


def key(index):
    return np.ravel_multi_index((index + 16384).T, (32768,) * 3)


def probe(run):
    history = deque(maxlen=16)
    total = Counter()
    side = .5
    with (run / "clouds.bin").open("rb") as handle:
        for _ in range(160):
            size = struct.unpack("<I", handle.read(4))[0]
            world = np.fromfile(handle, dtype="<f8", count=size * 3).reshape(-1, 3)
            loc = (world / side).astype(np.float32)
            loc[loc < 0] -= 1
            roots = loc.astype(np.int64)
            current = key(roots)
            if len(history) == history.maxlen:
                occupied = np.unique(np.concatenate(history))
                active = np.isin(current, occupied, kind="sort")
                center = (roots[active] + .5) * side

                def neighbor(candidate):
                    shift = np.where(candidate > center + side / 4, 1,
                                     np.where(candidate < center - side / 4, -1, 0))
                    return key(roots[active] + shift)

                old = neighbor(loc[active])
                metric = neighbor(world[active])
                old_hit = (old != current[active]) & np.isin(old, occupied, kind="sort")
                new_hit = (metric != current[active]) & np.isin(metric, occupied, kind="sort")
                total.update(points=size, active=int(active.sum()), changed=int((old != metric).sum()),
                             old_only=int((old_hit & ~new_hit).sum()),
                             metric_only=int((~old_hit & new_hit).sum()),
                             both=int((old_hit & new_hit).sum()),
                             old_self=int((old == current[active]).sum()),
                             metric_self=int((metric == current[active]).sum()))
            history.append(np.unique(current))
    output = dict(counts=total, digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  scope="occupied_root_candidates", step_m=side, window=16)
    with (run / "neighbors.json").open("x") as output_file:
        json.dump(output, output_file, indent=2)
    print(total)


if __name__ == "__main__":
    probe(Path(sys.argv[1]))
