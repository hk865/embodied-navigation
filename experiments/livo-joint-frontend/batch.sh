#!/usr/bin/env bash
# 从同一份冻结配置生成一组实验。ROS、vikit、雷达驱动和传输配置须先就绪。
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
exp=experiments/livo-joint-frontend
bundle=$(realpath "${1:?需要含 install 和 frozen 的构建目录}")
results=$(realpath -m "${2:?需要输出根}")
sequence=${3:?需要序列名}
bag=$(realpath "${4:?需要三通道 MCAP 目录}")
params=$(realpath "${5:?需要含相机与前端参数的目录}")
cpus=${6:?需要同核处理器列表}
domain=${7:?需要本次独占的 ROS 域}
shift 7
set +u
source "$bundle/install/local_setup.bash"
set -u
# 原版已有日志、回放可靠性与运行库设置，算法只通过参数文件配置。
export FASTLIVO_DISABLE_STATE_LOG=1 FASTLIVO_REPLAY_RELIABLE=1
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID="$domain"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
for spec in "$@";do
    IFS=: read -r group library arms extra <<< "$spec"
    options=()
    if [[ -n "$extra" ]];then options+=(--extra "$extra");fi
    if [[ "$arms" == matrix ]];then
        choices=({0,1}{0,1}{O,G,W})
    else
        IFS=, read -ra choices <<< "$arms"
    fi
    for arm in "${choices[@]}";do
        dst="$results/$group/$sequence/$arm"
        mkdir -p "$results/cost/$group/$sequence"
        if [[ -e "$dst" ]];then echo "目标已存在，请换新运行目录" >&2; exit 1;fi
        /usr/bin/time -v -o "$results/cost/$group/$sequence/$arm.txt" \
            taskset -c "$cpus" python3 -B "$exp/launch.py" \
            --install "$bundle/install" --library "$bundle/frozen/$library" \
            --bag "$bag" --template "$params" --output "$dst" --arm "$arm" "${options[@]}"
    done
done
