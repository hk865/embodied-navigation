#!/usr/bin/env bash
# 数据卷内复原四种对照核，保持联合分支的冻结源不变。
set -e
run="$(realpath "$1")"
export TMPDIR="$run"
cpp=src/embodied_navigation/localization_mapping/_cpp
test=tests/native/revisit_gate
ex=experiments/livo-revisit-gate
for arm in base sided long combined; do
    folder="$run/$arm"
    mkdir "$folder"
    cp "$cpp/revisit_gate."* "$folder/"
    if [[ "$arm" == sided || "$arm" == combined ]]; then
        patch -s "$folder/revisit_gate.cpp" < "$ex/sided.patch"
    fi
    if [[ "$arm" == long || "$arm" == combined ]]; then
        patch -s "$folder/revisit_gate.cpp" < "$ex/long.patch"
    fi
    g++ -std=c++17 -I/usr/include/eigen3 -I"$folder" -O3 -fopenmp -Wall -Wextra -Werror \
        "$test/replay.cpp" "$folder/revisit_gate.cpp" -o "$folder/replay"
    "$folder/replay" "$run/real.bin" "$folder/real.votes" 2 3 > "$folder/real.csv"
    for path in "$run"/synthetic/*.bin; do
        key="$(basename "$path" .bin)"
        "$folder/replay" "$path" "$folder/$key.votes" 2 1 > "$folder/$key.csv"
    done
done
