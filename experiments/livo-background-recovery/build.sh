#!/usr/bin/env bash
# 只在数据卷临时源叠加受控回波和本分支维护补丁。
set -eo pipefail
source experiments/livo-value-evidence/env.sh
b=$(realpath "$1")
[[ "$b" == "$data"/runs/* ]] || exit 1
core=third_party/fast_livo2/fast_livo2_core
src=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
lib=$b/frozen/maintenance
root=$PWD
(cd "$b/sources" && sha256sum --check --quiet "$b/frozen/control/sources.sha256")
cp "$src"/{return_intervention,revisit_votes,surface_retirement,background_recovery}.hpp \
    "$b/sources/$core/include/fast_livo2_core/core/"
cp experiments/livo-background-recovery/test_background.cpp "$b/sources/$core/src/"
for name in return-intervention background-recovery; do
    (cd "$b/sources" && git apply "$root/third_party/fast_livo2/patches/$name.patch")
done
cmake -S "$b/sources/$core" -B "$b/build/fast_livo2_core"
cmake --build "$b/build/fast_livo2_core" --target test_background -j4
"$b/build/fast_livo2_core/test_background"
mkdir "$lib"
cp "$b/build/fast_livo2_core/libfast_livo2_core.so" "$lib/"
(cd "$b/sources" && sha256sum "$core"/src/*.cpp "$core"/include/fast_livo2_core/core/*.{hpp,h} \
    "$core/CMakeLists.txt") > "$lib/sources.sha256"
sha256sum "$lib/libfast_livo2_core.so"
