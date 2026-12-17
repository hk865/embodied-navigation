#!/usr/bin/env bash
# 三条固定亲和的进程队列，同区两段顺序执行，逐个进程保留峰值内存。
set -euo pipefail
source .env.local
root=$PROJECT_DATA_ROOT/embodied-navigation
base=$root/runs/livo-isaac-walk/20261217-moving
here=experiments/livo-motion-segmentation
out=$root/runs/livo-motion-segmentation/${1:?请指定新运行名}
findmnt -T "$root"
df -h "$root"
check_space() {
    [[ $(findmnt -n -o SOURCE -T "$root") == /dev/nvme0n1p4 ]]
    [[ $(df -B1 --output=avail "$root" | tail -1) -ge 107374182400 ]]
}
check_space
mkdir -p "$(dirname "$out")"
mkdir "$out"
git rev-parse HEAD > "$out/inference_commit"
git status --short > "$out/inference_status"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
infer_queue() {
    local core=$1
    shift
    for seq in "$@"; do
        check_space
        taskset -c "$core" python3 -B "$here/infer.py" "$base" "$out" "$seq"
    done
}
infer_queue 4 corridor-walk corridor-static stairs-walk > "$out/queue4.log" 2>&1 &
a=$!
infer_queue 5 lobby-walk lobby-static stairs-static > "$out/queue5.log" 2>&1 &
b=$!
infer_queue 6 room-walk room-static > "$out/queue6.log" 2>&1 &
c=$!
rc=0
for worker in "$a" "$b" "$c"; do
    wait "$worker" || rc=1
done
exit "$rc"
