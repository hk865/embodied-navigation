#!/usr/bin/env bash
# 两线程相同绑核条件下做正反顺序复核，避免把线程数差异当成扩展开销。
set -euo pipefail
run="$(realpath "$1")"
mkdir "$run/timing"
export OMP_NUM_THREADS=2
i=0
for arm in base conflict conflict base; do
    bin="$run/$arm/replay"
    dst="$run/timing/$arm-$i"
    "$bin" "$run/real.bin" "$dst.votes" 2 2 > "$dst.csv"
    cmp "$dst.votes" "$run/$arm/real.votes"
    i=$((i+1))
done
python3 -B - "$run/timing" <<'PY'
from pathlib import Path
import sys
import numpy as np
path=Path(sys.argv[1])
for arm in ("base", "conflict"):
    data=np.concatenate([np.genfromtxt(f, names=True, delimiter=",") for f in sorted(path.glob(arm+"*.csv"))])
    samples=data["total_ms"][data["frame"]>=12]
    print(arm, len(samples), np.percentile(samples,[50,95,99]))
PY
