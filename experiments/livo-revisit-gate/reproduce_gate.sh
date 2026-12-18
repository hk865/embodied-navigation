#!/usr/bin/env bash
# 从第一轮已经冻结的子序列复原真实算子和 6 组虚拟场景。
set -euo pipefail
data="$(realpath "$1")"
mkdir "$2"
run="$(realpath "$2")"
export PYTHONPATH=src
export TMPDIR="$run"
ex=experiments/livo-revisit-gate
cpp=src/embodied_navigation/localization_mapping/_cpp
test=tests/native/revisit_gate
compiler=(g++ -std=c++17 -I/usr/include/eigen3 -I"$cpp" -fopenmp -Wall -Wextra -Werror)
"${compiler[@]}" -O3 "$test/conformance.cpp" "$cpp/revisit_gate.cpp" -o "$run/verify"
"$run/verify" | tee "$run/verify.log"
"${compiler[@]}" -O3 "$test/replay.cpp" "$cpp/revisit_gate.cpp" -o "$run/replay"
python3 -B "$ex/prepare.py" "$data" "$run/real.bin" | tee "$run/real.log"
for t in 1 3; do
    OMP_NUM_THREADS="$t" "$run/replay" "$run/real.bin" "$run/real$t.votes" 2 4 >"$run/real$t.csv"
done
cmp "$run/real1.votes" "$run/real3.votes"
python3 -B "$ex/cases.py" "$run"
bash "$ex/arms.sh" "$run"
python3 -B "$ex/score.py" "$run"
mkdir "$run/facing"
python3 -B "$ex/cases.py" "$run" --front
for arm in base sided long combined; do
    folder="$run/facing/$arm"
    mkdir "$folder"
    cp "$run/$arm/real.csv" "$folder/"
    for src in "$run/facing/synthetic/"*.bin; do
        key="$(basename "$src" .bin)"
        "$run/$arm/replay" "$src" "$folder/$key.votes" 2 1 > "$folder/$key.csv"
    done
done
cp "$run"/real{1,3}.csv "$run/facing/"
python3 -B "$ex/score.py" "$run/facing"
for name in expansion conflict; do
    bash "$ex/evaluate_expansion.sh" "$run" "$name"
    if [[ "$name" == conflict ]]; then modes=(conflict); else modes=(); fi
    python3 -B "$ex/expansion_scores.py" "$run" "${modes[@]}" | tee "$run/$name/result.txt"
    "${compiler[@]}" -O3 "$test/expansion.cpp" "$run/$name/kernel.cpp" -o "$run/$name/verify"
    "$run/$name/verify" "${modes[@]}" | tee "$run/$name/verify.log"
done
