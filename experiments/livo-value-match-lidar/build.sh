#!/usr/bin/env bash
# 在已冻结的共同对照上只增加本次候选行排序补丁。
set -euo pipefail
root=$(git rev-parse --show-toplevel)
cd "$root"
build=$(realpath "$1")
[[ "$build" == "$PROJECT_DATA_ROOT"/embodied-navigation/runs/* ]] || exit 1
c=third_party/fast_livo2/fast_livo2_core
stage=$build/sources
s=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
dest=$build/frozen/selection
mkdir "$dest"
(cd "$stage" && git apply "$root/third_party/fast_livo2/patches/lidar-selection.patch")
cp "$s"/lidar_{match,selection}.hpp "$stage/$c/include/fast_livo2_core/core/"
cmake --build "$build/build/fast_livo2_core" --target fast_livo2_core -j3 > "$dest/build.log" 2>&1
cp "$build/build/fast_livo2_core/libfast_livo2_core.so" "$dest/"
(cd "$stage" && sha256sum "$c"/src/*.cpp "$c"/include/fast_livo2_core/core/*.{hpp,h} "$c/CMakeLists.txt") > "$dest/sources.sha256"
sha256sum "$dest/libfast_livo2_core.so"
