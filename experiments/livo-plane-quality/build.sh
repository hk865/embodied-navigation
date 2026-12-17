#!/usr/bin/env bash
# 直接从公共快照构建加入平面补丁，不应用任何占据加权补丁。
set -eo pipefail
source experiments/livo-value-evidence/env.sh
b=$(realpath "$1")
[[ "$b" == "$data"/runs/* ]] || exit 1
f=third_party/fast_livo2/fast_livo2_core
x=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
test -f "$b/frozen/control/libfast_livo2_core.so"
cmp "$x/joint_replay.cpp" "$b/sources/$f/src/joint_replay.cpp"
cp "$x"/plane_{bins,balance,quality}.hpp "$b/sources/$f/include/fast_livo2_core/core/"
patch_file="$PWD/third_party/fast_livo2/patches/plane-quality.patch"
(cd "$b/sources" && git apply "$patch_file")
cmake --build "$b/build/fast_livo2_core" --target fast_livo2_core -j6
mkdir "$b/frozen/quality"
cp "$b/build/fast_livo2_core/libfast_livo2_core.so" "$b/frozen/quality/"
(cd "$b/sources" && sha256sum "$f"/src/*.cpp "$f"/include/fast_livo2_core/core/*.{hpp,h}) > "$b/frozen/quality/sources.sha256"
