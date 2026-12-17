#!/usr/bin/env bash
# 两套补丁分别以公共控制源为输入，避免顺序叠加。
set -eo pipefail
source experiments/livo-value-evidence/env.sh
b=$(realpath "$1")
[[ "$b" == "$data"/runs/* ]] || exit 1
f=third_party/fast_livo2/fast_livo2_core
x=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
(cd "$b/sources" && sha256sum --check --quiet "$b/frozen/control/sources.sha256")
cp "$x/return_intervention.hpp" "$b/sources/$f/include/fast_livo2_core/core/"
file="$PWD/third_party/fast_livo2/patches/return-intervention.patch"
(cd "$b/sources" && git apply "$file")
cmake --build "$b/build/fast_livo2_core" --target fast_livo2_core -j4
mkdir "$b/frozen/returns"
cp "$b/build/fast_livo2_core/libfast_livo2_core.so" "$b/frozen/returns/"
(cd "$b/sources" && sha256sum "$f"/src/*.cpp "$f"/include/fast_livo2_core/core/*.{hpp,h}) > "$b/frozen/returns/sources.sha256"
