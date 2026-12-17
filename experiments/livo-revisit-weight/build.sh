#!/usr/bin/env bash
# 先运行公共构建，把补丁只应用在数据卷的隔离源代码副本。
set -eo pipefail
e=experiments/livo-value-evidence
source "$e/env.sh"
b=$(realpath "${1:?公共构建目录}")
[[ "$b" == "$data"/runs/* ]] || exit 1
f=third_party/fast_livo2/fast_livo2_core
x=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
test -f "$b/frozen/control/libfast_livo2_core.so"
cmp "$x/joint_replay.cpp" "$b/sources/$f/src/joint_replay.cpp"
cp "$x"/revisit_{weight,votes}.hpp "$b/sources/$f/include/fast_livo2_core/core/"
patch_file="$PWD/third_party/fast_livo2/patches/revisit-weight.patch"
(cd "$b/sources" && git apply "$patch_file")
cmake --build "$b/build/fast_livo2_core" --target fast_livo2_core -j6
mkdir "$b/frozen/revisit"
cp "$b/build/fast_livo2_core/libfast_livo2_core.so" "$b/frozen/revisit/"
(cd "$b/sources" && sha256sum "$f"/src/*.cpp "$f"/include/fast_livo2_core/core/*.{hpp,h}) > "$b/frozen/revisit/sources.sha256"
