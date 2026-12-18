#!/usr/bin/env bash
# 数据卷内组合测试驱动和两个独立核，原首版不修改。
set -eu
run="$(realpath "$1")"
export TMPDIR="$run"
cpp=src/embodied_navigation/localization_mapping/_cpp
test=tests/native/revisit_gate
ex=experiments/livo-revisit-gate
target="$run/${2:-expansion}"
mkdir -p "$target"
folder_name=expanded
cp "$cpp/foreground_expansion.cpp" "$target/kernel.cpp"
if [[ "${2:-}" == conflict ]]; then
    folder_name=conflict
else
    patch -R "$target/kernel.cpp" < "$ex/conflict.patch"
fi
cp "$test/replay.cpp" "$target/expanded.cpp"
patch "$target/expanded.cpp" < "$ex/expand_replay.patch"
g++ -std=c++17 -I/usr/include/eigen3 -I"$cpp" -O3 -fopenmp -Wall -Wextra -Werror \
    "$target/expanded.cpp" "$cpp/revisit_gate.cpp" "$target/kernel.cpp" -o "$target/replay"
"$target/replay" "$run/real.bin" "$target/real.votes" 2 3 > "$target/real.csv"
for path in "$run" "$run/facing"; do
    folder="$path/$folder_name"
    mkdir -p "$folder"
    if [[ "$target" != "$folder" ]]; then cp "$target/real.csv" "$folder/"; fi
    for src in "$path"/synthetic/*.bin; do
        key="$(basename "$src" .bin)"
        "$target/replay" "$src" "$folder/$key.votes" 2 1 > "$folder/$key.csv"
    done
done
