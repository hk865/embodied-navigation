#!/usr/bin/env bash
# 在公共对照库已构建的同一源码副本上叠加时序实验，保留初始库。
set -euo pipefail
base=$(realpath "${1:?需要本轮构建根}")
[[ "$base" == "$PROJECT_DATA_ROOT"/embodied-navigation/runs/* ]] || exit 1
core=third_party/fast_livo2/fast_livo2_core
stage=$base/sources
src=src/embodied_navigation/localization_mapping/_cpp/map_commit
patch=$PWD/third_party/fast_livo2/patches/map-commit-order.patch
cp "$src/commit_order.cpp" "$stage/$core/src/"
cp "$src/commit_order.hpp" "$stage/$core/include/fast_livo2_core/core/"
(cd "$stage" && git apply "$patch")
mkdir "$base/frozen/candidate"
build=$base/build/fast_livo2_core
cmake --build "$build" --target fast_livo2_core -j3 > "$base/frozen/candidate/build.log" 2>&1
cp "$build/libfast_livo2_core.so" "$base/frozen/candidate/"
(cd "$stage" && sha256sum "$core"/src/*.cpp "$core"/include/fast_livo2_core/core/*.{hpp,h} \
    "$core/CMakeLists.txt") > "$base/frozen/candidate/sources.sha256"
sha256sum "$base/frozen/candidate/libfast_livo2_core.so"
