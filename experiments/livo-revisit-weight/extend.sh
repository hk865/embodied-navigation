#!/usr/bin/env bash
# 从已应用重访补丁的第一次构建更新头文件，仅冻结新库。
set -eo pipefail
source experiments/livo-value-evidence/env.sh
out=$(realpath "$1")
[[ "$out" == "$data"/runs/* ]] || exit 1
b="$out/base"
f=third_party/fast_livo2/fast_livo2_core
x=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
test -f "$b/frozen/revisit/libfast_livo2_core.so"
cp "$x"/revisit_{weight,votes}.hpp "$b/sources/$f/include/fast_livo2_core/core/"
cmake --build "$b/build/fast_livo2_core" --target fast_livo2_core -j4
mkdir "$b/frozen/joint"
cp "$b/build/fast_livo2_core/libfast_livo2_core.so" "$b/frozen/joint/"
(cd "$b/sources" && sha256sum "$f"/src/*.cpp "$f"/include/fast_livo2_core/core/*.{hpp,h}) > "$b/frozen/joint/sources.sha256"
