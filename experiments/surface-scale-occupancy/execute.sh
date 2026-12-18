#!/usr/bin/env bash
# 所有重型进程继承 CPU 亲和性和单线程数。仅在新建的数据卷目录里运行。
set -euo pipefail
taskset -pc 8-11 $$ >/dev/null
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="/opt/ros/jazzy/lib:${LD_LIBRARY_PATH:-}"
out=${1:?请指定运行目录}
worker() {
    local trial=$1
    if [[ $trial == d0* ]]; then
        "$out/probe" 0 "$out/$trial-full.f32" < "$out/$trial.xyz" > "$out/$trial-full.csv"
        "$out/probe" 0 "$out/$trial-slots.f32" --compare-slots < "$out/$trial.xyz" > "$out/$trial-slots.csv"
    else
        "$out/probe" "$trial" "$out/$trial.f32" > "$out/$trial.csv"
        "$out/probe" "$trial" "$out/$trial-slots.f32" --compare-slots > "$out/$trial-slots.csv"
    fi
}
export out
export -f worker
printf '%s\n' d01 d03 101 102 103 104 105 | xargs -n 1 -P 3 bash -ec 'worker "$1"' _
