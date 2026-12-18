#!/usr/bin/env bash
# 单独链接增补构建使用的真实数值算子，测试中不定义 NDEBUG。
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
work=$(realpath "${1:?需要增补库新运行根}")
core="$work/sources/third_party/fast_livo2/fast_livo2_core"
export TMPDIR="$work/tmp"
mkdir -p "$TMPDIR"
g++ -std=c++17 -O2 $(pkg-config --cflags opencv4 eigen3) -I"$core/include/fast_livo2_core/core" \
    "$core/src/bearing.cpp" experiments/livo-weak-motion/verify_step.cpp \
    -o "$work/verify-step" $(pkg-config --libs opencv4)
"$work/verify-step"
