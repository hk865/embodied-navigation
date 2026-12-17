#!/usr/bin/env bash
# 只在数据盘的公共基线副本中接入选行逻辑，原控制库保持冻结。
set -eo pipefail
root=$(git rev-parse --show-toplevel)
cd "$root"
source experiments/livo-value-evidence/env.sh
bundle=$(realpath "$1")
[[ "$bundle" == "$data"/runs/* ]] || exit 1
export TMPDIR="$bundle"
src=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
pkg=third_party/fast_livo2
core=$pkg/fast_livo2_core
test -f "$bundle/frozen/control/libfast_livo2_core.so"
build=$bundle/build/fast_livo2_core
mkdir "$bundle/frozen/select"
cp "$src/visual_selection.hpp" "$bundle/sources/$core/include/fast_livo2_core/core/"
cp "$src/visual_selection.cpp" "$bundle/sources/$core/src/"
(cd "$bundle/sources"; git apply "$root/$pkg/patches/visual-selection.patch")
cmake --build "$build" --target fast_livo2_core -j"${2:-3}"
cp "$build/libfast_livo2_core.so" "$bundle/frozen/select/"
(cd "$bundle/sources" && sha256sum "$core"/src/*.cpp "$core"/include/fast_livo2_core/core/*.{hpp,h} \
    "$core/CMakeLists.txt") > "$bundle/frozen/select/sources.sha256"
