#!/usr/bin/env bash
# 只测试明确的本地提交。在独立 LF 检出上绑定收据，缓存和产物留在数据卷。
set -eo pipefail
source .env.local
root=$PROJECT_DATA_ROOT/embodied-navigation
out=$(realpath -m "$1")
[[ "$out" == "$root"/runs/* ]] && test "$(findmnt -n -o TARGET -T "$root")" != /home && test "$(df -B1 --output=avail "$root" | tail -1)" -ge 85899345920 || exit 1
sha=$(git rev-parse "${2:-HEAD}^{commit}")
mkdir "$out"
git clone -q --local --shared --no-checkout --config core.autocrlf=false --config core.eol=lf "$PWD" "$out/source"
cd "$out/source"
git checkout -q --detach "$sha"
git rev-parse HEAD > "$out/commit"
python3 -V > "$out/python"
export PYTHONPATH=src PYTHONPYCACHEPREFIX="$out/bytecode" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m compileall -q src scripts tests > "$out/compile.log" 2>&1
for suite in unit regression; do
    result=0
    python3 -B -m unittest discover -s tests/"$suite" -v > "$out/$suite.log" 2>&1 || result=$?
    echo "$suite $result" >> "$out/status"
    grep -E '^Ran |^(OK|FAIL|ERROR)' "$out/$suite.log" | tail -10
done
