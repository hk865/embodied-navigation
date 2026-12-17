#!/usr/bin/env bash
# 先复核公共控制源，只在数据卷副本接入冻结输入与清退模块。
set -eo pipefail
source experiments/livo-value-evidence/env.sh
base=$(realpath "${1:?需要公共构建目录}")
[[ "$base" == "$data"/runs/* ]] || exit 1
core=third_party/fast_livo2/fast_livo2_core
src=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
patches=$PWD/third_party/fast_livo2/patches
frozen=$base/frozen/maintenance
(cd "$base/sources" && sha256sum --check --quiet "$base/frozen/control/sources.sha256")
cp "$src"/{return_intervention,revisit_votes,surface_retirement}.hpp "$base/sources/$core/include/fast_livo2_core/core/"
(cd "$base/sources" && git apply "$patches/return-intervention.patch" && git apply "$patches/surface-retirement.patch")
mkdir "$frozen"
cmake --build "$base/build/fast_livo2_core" --target fast_livo2_core -j4
cp "$base/build/fast_livo2_core/libfast_livo2_core.so" "$frozen/"
(cd "$base/sources" && sha256sum "$core"/src/*.cpp "$core"/include/fast_livo2_core/core/*.{hpp,h} "$core/CMakeLists.txt") > "$frozen/sources.sha256"
sha256sum "$frozen/libfast_livo2_core.so"
