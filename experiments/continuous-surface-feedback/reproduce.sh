#!/usr/bin/env bash
# 分阶段复现实验。每个阶段显式传入数据和依赖，任何过程都不写产品运行配置。
set -euo pipefail
if (( $# < 4 )); then
    echo "用法 $0 阶段 输出目录 四趟原始记录 退化选择检出目录 [阶段参数]" >&2
    exit 2
fi
stage=$1
out=$(realpath -m "$2")
prior=$(realpath "$3")
guard=$(realpath "$4")
shift 4
project=$(git rev-parse --show-toplevel)
cd "$project"
data="$(sed -n 's/^PROJECT_DATA_ROOT=//p' .env.local)/embodied-navigation"
case "$out" in "$data"/runs/*/*) ;; *) echo "请使用项目数据卷上的新运行目录" >&2; exit 2;; esac
findmnt -T "$data" -o SOURCE,TARGET,FSTYPE
df -h "$data"
here="$project/experiments/continuous-surface-feedback"
support="$project/src:$project/experiments/isaac-surface-reconstruction:$project/experiments/isaac-robot-reconstruction"
py="$data/envs/vision-tools/bin/python"
mkdir -p "$out"/{logs,score,tmp}
export TMPDIR="$out/tmp" PYTHONPATH="$support:${PYTHONPATH:-}" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
if [[ "$stage" != capture ]]; then
    export NUMBA_CACHE_DIR="$out/tmp/numba" TRITON_CACHE_DIR="$out/tmp/triton" CUDA_CACHE_PATH="$out/tmp/cuda"
fi
vision_paths=$PYTHONPATH

run_stage() {
    local script=$1
    shift
    PYTHONPATH="$vision_paths" "$py" -B "$here/$script.py" "$@"
}

prepare_ros() {
    local setup=$1 extra=$2 prefix="$prior/revision_build/install/ros"
    unset PYTHONPATH
    set +u
    source "$setup"
    set -u
    export PYTHONPATH="$extra:$support:$prefix/lib/python3.12/site-packages:$PYTHONPATH"
    export AMENT_PREFIX_PATH="$prefix:$AMENT_PREFIX_PATH" LD_LIBRARY_PATH="$prefix/lib:${LD_LIBRARY_PATH:-}"
    export ROS_LOG_DIR="$out/logs/ros"
}

select_map() {
    name=A
    if [[ "$1" == D ]]; then name=ABC; fi
}

estimate_layers() {
    local root=$1 model=$2
    shift 2
    run_stage coarse_focus "$root" "$model"
    run_stage near_layer "$root" "$model"
    run_stage optical_boundary "$model"
    run_stage optical_paths "$root" "$model" "$@"
    run_stage repeat_parallax "$root" "$model"
}

compare_online() {
    local group=$1 channel=$2 budget=$3
    shift 3
    for visit in B C D; do
        select_map "$visit"
        for arm in "$@"; do
            run_stage replay_feedback "$prior" "$out" "$guard" "$name" "$visit" "$arm" \
                "$out/online/$group/$arm" --normal-mode "$channel" --budget "$budget"
        done
    done
    run_stage score_feedback "$prior" "$out" "$out/online/$group" "$out/score/$group.json" --arms "$@"
}

score_panel() {
    local capture=$1 model=$2 key=$3
    run_stage score_panels "$capture" "$model" "$key" "$out/score/$key.json" \
        --refocus --spacing --boundary --paths --repeat --full
}

# 相同输入在不同核组会放大浮点差。每趟的所有对照必须在同一组运行。
select_cpu() {
    case "$1" in B) cpu=$cores_b ;; C) cpu=$cores_c ;; D) cpu=$cores_d ;; esac
}

native_case() {
    local visit=$1 group=$2 label=$3 arm=$4 file=$5
    select_cpu "$visit"
    taskset -c "$cpu" python3 -B "$here/native_stream.py" "$prior" "$out/build" "$file" "$visit" "$arm" \
        "$out/inside/$group/$visit/$label" --domain "$domain"
}

case "$stage" in
    packets)
        prepare_ros "$1" "$2"
        for visit in A B C D; do
            python3 -B "$here/packet_evidence.py" "$prior" "$out/streams" "$visit"
        done
        ;;
    map)
        for name in A ABC; do
            root="$prior/replication/survey/fusion"
            if [[ "$name" == ABC ]]; then root="$prior/extension/survey/triple"; fi
            run_stage laser_support "$prior" "$out" "$name"
            run_stage visual_support "$prior" "$out" "$name"
            run_stage separate_layers "$out" "$name"
            estimate_layers "$root" "$out/models/$name"
            run_stage native_prior "$out" "$name" "$out/frozen/$name.txt"
            run_stage native_prior "$out" "$name" "$out/mesh/$name.txt" --geometry mesh
            run_stage native_prior "$out" "$name" "$out/uniform/$name.txt" --noise uniform
        done
        ;;
    replay)
        compare_online native all 2304 mesh continuous guard independent bundle unclean always selective
        compare_online split all 2304 direct guided joint limited raw_weak
        compare_online motion all 2304 sweep timed coupled tracked
        compare_online temporal all 2304 adjacent fixed_map stitched
        compare_online thin all 512 adjacent fixed_map stitched sweep
        compare_online window all 2304 reserved validated
        compare_online floor floor 2304 guided joint limited raw_weak
        compare_online projected floor 2304 projected responsive responsive_visual targeted unfiltered
        run_stage replay_feedback "$prior" "$out" "$guard" A D sweep "$out/online/cross/first"
        run_stage score_feedback "$prior" "$out" "$out/online/cross" "$out/score/first.json" --visits D --arms first
        ;;
    cross)
        for arm in shifted reversed outside reverse_outside; do
            case "$arm" in
                shifted) values=(.05 1) ;;
                reversed) values=(-.05 -1) ;;
                outside) values=(.25 5) ;;
                reverse_outside) values=(-.25 -5) ;;
            esac
            for visit in B C D; do
                select_map "$visit"
                run_stage replay_feedback "$prior" "$out" "$guard" "$name" "$visit" sweep \
                    "$out/online/cross/$arm" --offset "${values[@]}"
            done
        done
        run_stage score_feedback "$prior" "$out" "$out/online/cross" "$out/score/cross.json" \
            --arms shifted reversed outside reverse_outside
        ;;
    stress)
        for family in patch descriptor sequence; do
            for group in diffuse pilot clean shifted; do
                case "$group" in
                    diffuse) settings=(6 .25 5) ;;
                    pilot) settings=(6 .05 .5) ;;
                    clean) settings=(56 0 0) ;;
                    shifted) settings=(56 .035 .75) ;;
                esac
                key=$group
                if [[ "$family" != patch ]]; then
                    case "$key" in diffuse) key=wide ;; pilot) key=near ;; esac
                    if [[ "$family" == descriptor ]]; then key=${key}_features; else key=${key}_correspondence; fi
                fi
                target="$out/online/$key"
                for visit in B C D; do
                    select_map "$visit"
                    run_stage recovery_trials "$prior" "$out" "$guard" "$name" "$visit" "$target" \
                        --family "$family" --phase "${settings[0]}" --lateral "${settings[1]}" --yaw "${settings[2]}"
                done
                run_stage score_recovery "$prior" "$target" "$out/score/$key.json"
            done
        done
        ;;
    callback)
        prepare_ros "$1" "$2"
        for visit in B C D; do
            select_map "$visit"
            rate=0
            if [[ "$visit" == D ]]; then rate=1; fi
            python3 -B "$here/ros_shadow.py" "$prior" "$out" "$guard" "$name" "$visit" sweep \
                "$out/online/callback/sweep" --domain "$3" --rate "$rate"
        done
        run_stage score_feedback "$prior" "$out" "$out/online/callback" "$out/score/callback.json" --arms sweep
        ;;
    score)
        run_stage score_edges "$prior" "$out" "$out/score/edges.json"
        for visit in B C D; do
            select_map "$visit"
            run_stage score_layers "$prior" "$out" "$name" "$visit" "$out/score/paths" \
                --estimate "$out/online/callback/sweep/$visit.npz" --refocus --spacing --boundary --paths --repeat
            run_stage score_layers "$prior" "$out" "$name" "$visit" "$out/score/recorded" \
                --estimate "$out/online/callback/sweep/$visit.npz" --refocus --spacing --boundary --paths --repeat --native
            run_stage score_layers "$prior" "$out" "$name" "$visit" "$out/score/reference_all" \
                --refocus --spacing --boundary --paths --repeat
        done
        ;;
    bridge|pacing|listener|continuity)
        prepare_ros "$1" "$2"
        export LD_LIBRARY_PATH="$3/lib:$LD_LIBRARY_PATH" AMENT_PREFIX_PATH="$3:$AMENT_PREFIX_PATH" OMP_NUM_THREADS=4
        cores_b=${5:-4-7} cores_c=${6:-8-11} cores_d=${7:-0-3}
        if [[ "$stage" != bridge ]]; then
            source "$here/measure_delay.sh"
            measure_delay "$stage" "$4" "${8:-12-13}"
            exit
        fi
        for visit in B C D; do
            select_cpu "$visit"
            for key in output fixed follow revisit limited window local_window fixed_window rigid_window budget_fixed; do
                taskset -c "$cpu" python3 -B "$here/map_bridge.py" "$prior" "$out" "$guard" "$out/build" "$visit" "$key" \
                    "$out/inside/bridge/$visit/$key" --domain "$4"
            done
        done
        run_stage score_bridge "$prior" "$out/inside/bridge" "$out/inside/paired" "$out/inside/paired" "$out/score/bridge.json"
        ;;
    build|native)
        prepare_ros "$1" "$2"
        export LD_LIBRARY_PATH="$3/lib:$LD_LIBRARY_PATH" AMENT_PREFIX_PATH="$3:$AMENT_PREFIX_PATH" OMP_NUM_THREADS=4
        domain=$4
        cores_b=${5:-4-7} cores_c=${6:-8-11} cores_d=${7:-0-3}
        if [[ "$stage" == build ]]; then
            python3 -B "$here/build_association.py" "$prior/revision_build" \
                third_party/fast_livo2/patches/0021-frozen-surface-experiment.patch \
                "$guard/third_party/fast_livo2/patches/0014-degeneracy-subspace-guard.patch" "$out/build"
            c++ -std=c++17 -O1 -DNDEBUG -fopenmp $(pkg-config --cflags eigen3) "$here/check_sweep.cpp" \
                "$out/build/frozen_association.cpp.o" -o "$out/build/check_sweep"
            "$out/build/check_sweep"
            exit
        fi
        for visit in B C D; do
            select_map "$visit"
            for arm in original local map vision both budget blend sparse_blend drift timed_map timed_budget averaged velocity_map velocity_local velocity_budget velocity_mean; do
                native_case "$visit" paired "$arm" "$arm" "$out/frozen/$name.txt"
            done
            for plane in mesh uniform; do native_case "$visit" planes "$plane" map "$out/$plane/$name.txt"; done
        done
        native_case D planes first map "$out/frozen/A.txt"
        run_stage score_native "$prior" "$out/inside/paired" "$out/score/inside.json" \
            --arms original local map vision both budget blend sparse_blend drift timed_map timed_budget averaged velocity_map velocity_local velocity_budget velocity_mean
        run_stage score_native "$prior" "$out/inside/planes" "$out/score/planes.json" \
            --control "$out/inside/paired" --arms mesh uniform
        run_stage score_native "$prior" "$out/inside/planes" "$out/score/initial_map.json" \
            --control "$out/inside/paired" --visits D --arms first
        ;;
    capture)
        kit=$(realpath "$1")
        name=$2
        case "$name" in
            panels) options=() ;;
            reordered) options=(--reverse) ;;
            challenge|backlit) options=("--$name") ;;
            depths) options=(--distances) ;;
            offsets) options=(--screen offsets --returns stock) ;;
            dark) options=(--screen dark --returns stock) ;;
            textured) options=(--screen lit --returns stock) ;;
            texturedpair) options=(--screen lit --returns material) ;;
            darkpair) options=(--screen dark --returns material) ;;
            nominal) options=(--challenge --returns stock) ;;
            multihit) options=(--challenge --returns material) ;;
            litpair) options=(--backlit --returns material) ;;
            upper|lower|side) options=(--split "$name" --returns material) ;;
            *) exit 2 ;;
        esac
        exec 9>/tmp/embodied-navigation-isaac-exclusive.lock
        flock -n 9
        if pgrep -f '^([^[:space:]]*/kit/python/bin/python3|[^[:space:]]*/kit/kit|[^[:space:]]*/fastlivo_mapping)([[:space:]]|$)' >/dev/null; then exit 4; fi
        bash "$here/rig_reader.sh" "$out/reader"
        cp "$here"/{material_rig.py,echo_pairs.py} "$out/reader/"
        cd "$out"
        PYTHONPATH="$out/reader:$project/src:$project/experiments/isaac-surface-reconstruction" \
            XDG_CACHE_HOME="$out/tmp/cache" "$kit" -B "$out/reader/material_rig.py" \
            "$data/runtime_assets/sensors/isaacsim_6_0_1_rc7/OS1_REV6_32ch10hz1024res.usd" "$out/rig/$name" "${options[@]}"
        test -s "$out/rig/$name/sensors/index.json"
        ;;
    panels)
        media=$1
        shift
        for name in "$@"; do
            capture="$media/$name"
            model="$out/panels/$name"
            flock /dev/shm/embodied-navigation-gpu-all.lock "$py" -B "$here/panel_fit.py" "$capture/sensors" "$model" "$name"
            run_stage panel_queries "$capture/sensors" "$model"
            options=()
            case "$name" in
                nominal|multihit|litpair|upper|lower|side|dark|textured|darkpair|texturedpair|offsets) options=(--echoes "$capture/sensors") ;;
            esac
            estimate_layers "$model/input" "$model/models/$name" "${options[@]}"
            score_panel "$capture" "$model" "$name"
        done
        ;;
    calibration)
        source "$here/calibration_checks.sh"
        check_mount "$1/offsets" "$out/panels/offsets" "$out/calibration"
        ;;
    panel-score) score_panel "$1" "$2" "$3" ;;
    *) echo "未知阶段 $stage" >&2; exit 2 ;;
esac
