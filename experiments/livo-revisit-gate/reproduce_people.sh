#!/usr/bin/env bash
# 在已能导入 rosbag2_py、rosbags 的环境运行，传入数据根、联合回放根和新评分目录。
set -euo pipefail
data="$(realpath "$1")"
joint="$(realpath "$2")"
mkdir "$3"
out="$(realpath "$3")"
ex=experiments/livo-revisit-gate
export PYTHONPATH="src:${PYTHONPATH:-}"
export TMPDIR="$out" XDG_CACHE_HOME="$out/cache" ROS_HOME="$out/ros"
export TORCH_HOME="$out/cache/torch" CUDA_CACHE_PATH="$out/cache/cuda"
weights="$data/models/perception/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth"
for seq in Dynamic01 Dynamic03; do
    python3 -B "$ex/extract_people.py" "$data" "$out" "$seq"
done
PYTHONPATH=src "$data/envs/vision-tools/bin/python" -B "$ex/detect_people.py" "$weights" "$out" Dynamic01 Dynamic03
for seq in Dynamic01 Dynamic03; do
    python3 -B "$ex/people_score.py" "$out" "$joint/matrix/$seq" "$out/matrix-$seq" \
        00O 10O 01O 11O 00G 10G 01G 11G 00W 10W 01W 11W
    python3 -B "$ex/depth_diagnostics.py" "$out" "$joint/matrix/$seq" "$out/check-$seq"
done
python3 -B "$ex/people_contrasts.py" "$out"
