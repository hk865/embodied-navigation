#!/usr/bin/env bash
# 先保证主评分已完整复原，再用额外联合输出做开发对照。
set -euo pipefail
out="$(realpath "$1")"
joint="$(realpath "$2")"
shift 2
ex=experiments/livo-revisit-gate
export PYTHONPATH="src:${PYTHONPATH:-}"
for seq in Dynamic01 Dynamic03; do
    for arm in "$@"; do
        python3 -B "$ex/people_score.py" "$out" "$joint/extra/$seq" "$out/extra-$seq-$arm" "$arm"
    done
    if [[ -d "$out/extra-$seq-14W" ]]; then
        python3 -B "$ex/depth_diagnostics.py" "$out" "$joint/matrix/$seq" "$out/check-$seq-11W-14W" \
            11W "$joint/extra/$seq" 14W
        python3 -B "$ex/people_components.py" "$out" "$joint" "$seq" "$out/components-$seq"
    fi
    if [[ -d "$out/extra-$seq-11M" && -d "$out/extra-$seq-14M" ]]; then
        python3 -B "$ex/depth_diagnostics.py" "$out" "$joint/extra/$seq" "$out/check-$seq-11M-14M" \
            11M "$joint/extra/$seq" 14M
    fi
done
if [[ -d "$out/extra-Dynamic01-14W" ]]; then
    # 同组 E 核复核，保留首批未分层对照。
    seq=Dynamic01
    python3 -B "$ex/people_score.py" "$out" "$joint/repeat/$seq" "$out/repeat-$seq" 11W
    python3 -B "$ex/people_components.py" "$out" "$joint" "$seq" "$out/aligned-components-$seq" repeat
    python3 -B "$ex/depth_diagnostics.py" "$out" "$joint/repeat/$seq" "$out/aligned-check-$seq" \
        11W "$joint/extra/$seq" 14W
fi
