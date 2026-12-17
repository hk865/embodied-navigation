#!/usr/bin/env bash
# 配对打开可见性射线，短窗检查视觉是否读取临时地图，单列结果。
set -eo pipefail
e=experiments/livo-value-evidence
a=experiments/livo-map-commit-order
source "$e/env.sh"
out=$(realpath "${1:?需要独立批次目录}")
[[ "$out" == "$data"/runs/* ]] || exit 1
export TMPDIR="$out" ROS_DOMAIN_ID=163
source "$out/base/install/local_setup.bash"
template="$out/probe/template"
src="$out/matrix/Dynamic01/early"
mkdir -p "$template"
cp "$src/camera.yaml" "$src/transport.xml" "$template"
sed 's/raycast_en: false/raycast_en: true/' "$src/frontend.yaml" > "$template/frontend.yaml"
grep -q 'raycast_en: true' "$template/frontend.yaml"
for key in early late preview; do
    taskset -c 0-3 /usr/bin/python3 -B "$e/launch.py" --install "$out/base/install" \
        --library "$out/base/frozen/candidate" \
        --bag "$data/cache/slam_baselines/M3DGR_Dynamic01/sensors_livo_10hz_mcap" \
        --template "$template" --output "$out/probe/Dynamic01/$key" --arm ref \
        --seconds 12 --extra "$a/$key.yaml"
done
