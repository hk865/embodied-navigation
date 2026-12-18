#!/usr/bin/env bash
# 验证本组测试与可移植差分。索引和新增对象仅落在运行目录。
set -euo pipefail
out=$(realpath "${1:?请给出已评分的运行目录}")
source_tree=$(realpath "${2:?请给出联合评分工作树}")
report=experiments/livo-ghost-evidence
test -s "$out/summary/verified.json"
test -s "$out/paired/paired.csv"
test ! -e "$out/manifest.json"
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$out/tests" MPLCONFIGDIR="$out/cache"
findmnt -T "$out" > "$out/mount.txt"
df -h "$out" >> "$out/mount.txt"
(cd docs/design/livo-temporal-ghost-geometry && sha256sum --check 预登记.sha256)
for list in "$out"/protocol/*.sha256; do sha256sum --check "$list"; done
python3 -B -W error -m unittest discover -s tests/unit -p test_livo_ghost_evidence.py -v \
    > "$out/tests/evidence.txt" 2>&1
(
    common=$(git rev-parse --path-format=absolute --git-common-dir)
    index="$out/index"
    mkdir -p "$index/objects"
    export GIT_INDEX_FILE="$index/source.index"
    export GIT_OBJECT_DIRECTORY="$index/objects"
    export GIT_ALTERNATE_OBJECT_DIRECTORIES="$common/objects"
    git read-tree HEAD
    git ls-files --modified --others --exclude-standard -z | git update-index --add --remove -z --stdin
    git diff --cached --check HEAD
    git diff --cached --binary HEAD > "$out/worktree.patch"
    git diff --cached --stat HEAD > "$out/diffstat.txt"
    python3 -B -m unittest discover -s tests/unit -p test_architecture_guards.py -v \
        > "$out/tests/architecture.txt" 2>&1
    export GIT_INDEX_FILE="$index/clean.index"
    git read-tree HEAD
    if test -s "$out/worktree.patch"; then git apply --cached --check "$out/worktree.patch"; fi
)
cp "$report/REPORT.md" "$out/"
python3 -B - "$out" "$source_tree" <<'PY'
from pathlib import Path
import sys
from embodied_navigation.localization_mapping.ghost_evidence.provenance import seal

seal(*map(Path, sys.argv[1:]))
PY
