#!/usr/bin/env bash
# 从固定提交提取台架启动器与整圈相机对齐接口。保留原始回波槽，移除历史行人标签处理。
set -euo pipefail
test "$#" -eq 1
mkdir -p "$1"
git show fb4b157:experiments/livo-isaac-walk/office_capture.py |
    sed -e '/^def setup(/,$d' \
        -e 's/, parse_stable_id_map_data, parse_object_ids,/,/' \
        -e 's/("GenericModelOutput","StableIdMap")/("GenericModelOutput",)/' \
        -e '/paths = parse_stable_id_map_data/,/labels = np.fromiter/d' \
        -e '/if self.callbacks == 1:/,/print("实例路径"/d' \
        -e 's/label=labels,/strength=np.array(scan.scalar).copy(),/' \
        -e '/strength=np.array(scan.scalar)/a\                                           echo=np.array(scan.echoId).copy(), emitter=np.array(scan.emitterId).copy(),' \
        > "$1/office_capture.py"
grep -q 'echo=np.array(scan.echoId)' "$1/office_capture.py"
