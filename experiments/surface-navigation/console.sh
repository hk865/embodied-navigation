#!/usr/bin/env bash
# 对一个已授权的仿真代次保持前台交互。每条命令由操作者根据现场观察单独给出。
set -eo pipefail
if (( $# != 10 )); then exit 2; fi
bench=$1
mission=$2
control=$4
export ROS_DOMAIN_ID=$3
trial=experiments/surface-navigation
ski=.agents/skills/dynanav-explore/scripts
run="$bench/$mission"
inputs="$run-input"
ev="$inputs/evidence"
[[ "$mission" =~ ^[a-z_]+$ && ! -e "$run" && ! -e "$inputs" ]] || exit 2
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$bench/tmp/mpl"
sop=(python3 -B "$ski/dynanav_sop.py" --repo "$PWD" --run-dir "$run" --evidence-dir "$ev")
pose=backend_corrected
if [[ "$control" == native ]];then pose=livo_post_vio;fi
mkdir -p "$bench/logs" "$bench/tmp/mpl"
bash "$trial/drive.sh" "$@" > "$bench/logs/$mission.log" 2>&1 < /dev/null &
owner=$!
tag=""
finish() {
    local status=$? child_status check_status=0
    set +e
    if kill -0 "$owner" 2>/dev/null && [[ -f "$run/capture/interactive/observation.json" ]]; then
        "${sop[@]}" stop --note "停止本次仿真" --timeout 12
    fi
    wait "$owner"
    child_status=$?
    echo "原生启动器结束码 $child_status"
    if [[ -d "$run" ]]; then
        "${sop[@]}" verify-exit
        check_status=$?
        tail -4 "$run/lifecycle.log"
    fi
    tail -5 "$bench/logs/$mission.log"
    # 启动器可能在读图期间先退出。保留原生退出码，其次检查停车与交互流程。
    if (( child_status )); then exit "$child_status"; fi
    if (( check_status )); then exit "$check_status"; fi
    exit "$status"
}
trap finish EXIT
echo "当前仿真实验 $mission $control $ROS_DOMAIN_ID"
clock=(python3 -B "$trial/decision_clock.py" "$run")
number=0
snapshot() {
    tag="view_$number"
    number=$((number+1))
    mkdir -p "$ev"
    "${sop[@]}" snapshot --tag "$tag" --cloud-dir "$inputs/cloud" --roi-span 19 --z-span 8 > "$ev/$tag.json" || return 1
    if [[ "$control" == anchor || "$control" == tracking ]]; then
        PYTHONPATH="src:$ski" python3 -B "$trial/paired_views.py" "$run" "$ev/$tag" --span 19 || return 1
    fi
    echo "观察完成 $tag"
}
observe_idle() {
    "${clock[@]}" pause || return 1
    snapshot
}
observe_idle
while kill -0 "$owner" 2>/dev/null;do
    read -r -t 10 verb x y z note || { rc=$?; if ((rc>128));then continue;fi;break; }
    case "$verb" in
        view) snapshot || true ;;
        goto|level)
            if [[ "$verb" == level ]]; then
                note="$z $note"
                coords=$(python3 -B "$trial/paired_views.py" "$run" "$ev/$tag" --level "$x" "$y") || continue
                read -r x y z <<< "$coords"
                echo "同层控制目标 $x $y $z"
            fi
            "${clock[@]}" resume || continue
            "${sop[@]}" goto --x "$x" --y "$y" --z "$z" --note "$note" --evidence-tag "$tag" --timeout 105 || true
            observe_idle || true ;;
        scan)
            "${clock[@]}" resume || continue
            python3 -B scripts/explore_waypoint_client.py scan --run-dir "$run/capture" --pose-source "$pose" --steps 6 --step-deg 60 --settle-s 0.8 --ttl 90 --timeout-per-step 90 > "$ev/scan_$tag.log" 2>&1 || true
            tail -c 350 "$ev/scan_$tag.log"
            observe_idle || true ;;
        cancel)
            "${sop[@]}" cancel --note "本段受阻，结束当前动作" --evidence-tag "$tag" --timeout 12 || true ;;
        stop)
            "${sop[@]}" note --kind gap --state unresolved --text "封闭门内及未行走楼层未验证" --evidence-tag "$tag" >/dev/null
            break ;;
        *) echo "仅支持单次 view、goto、level、scan、cancel、stop" ;;
    esac
done
