"""核验截面完整、每组同预算、逐行复算不依赖墙钟计时。"""

import csv
import sys
from pathlib import Path


def rows(path):
    with path.open() as fp:
        records = list(csv.DictReader(fp))
    for r in records:
        del r["select_us"]
        assert int(r["rows"]) == (0 if r["method"] == "geometry" else 32), r
    return records


def check(root):
    for name in ("Corridor02", "Dynamic03"):
        assert {p.stem for p in (root / "input").glob(name+"*.npz")} == {
            f"{name}_{i:02}" for i in range(32)}
    primary = rows(root / "scores.csv")
    scales = rows(root / "scales.csv")
    assert len(primary) == 6080 and len(scales) == 5888
    assert rows(root / "evaluate-replay.csv") == primary
    assert rows(root / "scales-replay.csv") == scales
    common = [r for r in primary if r["model"] == "joint" and
              r["scene"] in ("rich", "periodic", "Corridor02", "Dynamic03")]
    same = [dict(r, scene=r["scene"][:-4]) for r in scales if r["scene"].endswith("_1.0")]
    assert same == common and len(same) == 1472
    print("64 slices, 6080 + 5888 exact replay rows excluding latency, 1472 common rows")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
