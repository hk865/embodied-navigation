#!/usr/bin/env bash
# 在已校验的控制构建上依次接入冻结回波和延迟写图。
set -eo pipefail
source experiments/livo-value-evidence/env.sh
b=$(realpath "${1:?公共构建目录}")
[[ "$b" == "$data"/runs/* ]] || exit 1
f=third_party/fast_livo2/fast_livo2_core
x=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
(cd "$b/sources" && sha256sum --check --quiet "$b/frozen/control/sources.sha256")
cp "$x"/{return_intervention,delayed_write}.hpp "$b/sources/$f/include/fast_livo2_core/core/"
for name in return-intervention delayed-write; do
    file="$PWD/third_party/fast_livo2/patches/$name.patch"
    (cd "$b/sources" && git apply "$file")
done
cmake --build "$b/build/fast_livo2_core" --target fast_livo2_core -j4
mkdir "$b/frozen/maintenance"
cp "$b/build/fast_livo2_core/libfast_livo2_core.so" "$b/frozen/maintenance/"
(cd "$b/sources" && sha256sum "$f"/src/*.cpp "$f"/include/fast_livo2_core/core/*.{hpp,h} "$f/CMakeLists.txt") > "$b/frozen/maintenance/sources.sha256"
sha256sum "$b/frozen/maintenance/libfast_livo2_core.so"
