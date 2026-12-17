#!/usr/bin/env bash
# 复用控制库的独立构建目录，补丁先接入拟合版本，再接入逐面影响。
set -eo pipefail
source experiments/livo-value-evidence/env.sh
b=$(realpath "$1")
[[ "$b" == "$data"/runs/* ]] || exit 1
f=third_party/fast_livo2/fast_livo2_core
x=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
test -f "$b/frozen/control/libfast_livo2_core.so"
(cd "$b/sources" && sha256sum --check --quiet "$b/frozen/control/sources.sha256")
cp "$x"/plane_{bins,balance,quality,influence}.hpp "$b/sources/$f/include/fast_livo2_core/core/"
for patch_name in plane-quality plane-influence; do
    file="$PWD/third_party/fast_livo2/patches/$patch_name.patch"
    (cd "$b/sources" && git apply "$file")
done
cmake --build "$b/build/fast_livo2_core" --target fast_livo2_core -j4
mkdir "$b/frozen/influence"
cp "$b/build/fast_livo2_core/libfast_livo2_core.so" "$b/frozen/influence/"
(cd "$b/sources" && sha256sum "$f"/src/*.cpp "$f"/include/fast_livo2_core/core/*.{hpp,h} "$f/CMakeLists.txt") > "$b/frozen/influence/sources.sha256"
