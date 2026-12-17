#!/usr/bin/env bash
# 只增量编译双向调权头文件，首批库和对应源码哈希保持独立。
set -eo pipefail
source experiments/livo-value-evidence/env.sh
b=$(realpath "$1")
[[ "$b" == "$data"/runs/* ]] || exit 1
f=third_party/fast_livo2/fast_livo2_core
x=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
test -f "$b/frozen/quality/libfast_livo2_core.so"
(cd "$b/sources" && sha256sum --check --quiet "$b/frozen/quality/sources.sha256")
cp "$x"/plane_{balance,quality}.hpp "$b/sources/$f/include/fast_livo2_core/core/"
cmake --build "$b/build/fast_livo2_core" --target fast_livo2_core -j6
mkdir "$b/frozen/balance"
cp "$b/build/fast_livo2_core/libfast_livo2_core.so" "$b/frozen/balance/"
(cd "$b/sources" && sha256sum "$f"/src/*.cpp "$f"/include/fast_livo2_core/core/*.{hpp,h}) > "$b/frozen/balance/sources.sha256"
