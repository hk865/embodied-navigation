#!/usr/bin/env bash
# 从公共串行回放控制库构建资格消融库。
set -e
b=$1
[[ "$b" == "$PROJECT_DATA_ROOT"/embodied-navigation/runs/* ]] || exit 1
f=third_party/fast_livo2/fast_livo2_core
x=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
test -f "$b/frozen/control/libfast_livo2_core.so"
cp "$x/opportunities.hpp" "$b/sources/$f/include/fast_livo2_core/core/"
p=$PWD/third_party/fast_livo2/patches/opportunities.patch
(cd "$b/sources" && git apply "$p")
cmake --build "$b/build/fast_livo2_core" --target fast_livo2_core -j3
mkdir "$b/frozen/observe"
cp "$b/build/fast_livo2_core/libfast_livo2_core.so" "$b/frozen/observe/"
