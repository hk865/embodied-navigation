#!/usr/bin/env bash
# 在数据盘运行目录编译原生合成测试，不调用仿真或回放入口。
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
dst=$(realpath "${1:?需要数据卷运行目录}")
src=src/embodied_navigation/localization_mapping/_cpp/livo_weak_motion
export TMPDIR="$dst/tmp"
mkdir -p "$TMPDIR"
g++ -std=c++17 -O2 $(pkg-config --cflags opencv4 eigen3) -I"$src" \
    "$src/bearing.cpp" "$src/tracking.cpp" experiments/livo-weak-motion/verify.cpp \
    -o "$dst/verify" $(pkg-config --libs opencv4)
"$dst/verify"
