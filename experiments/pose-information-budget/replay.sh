#!/usr/bin/env bash
# 在工作树根目录执行。用仓外输入和独立输出复现预算实验，不向估计器发布真值。
set -eo pipefail
source .env.local
data="$PROJECT_DATA_ROOT/embodied-navigation"
findmnt -T "$data"
df -h "$data"
w=$PWD
m=src/embodied_navigation/localization_mapping
archive="$data/runs/pose-information-budget/20261216-mars-hk01"
hil="$archive/audit/hilti"
src="$data/runs/unified-map-live-frontend/m3dgr_d03"
mars="$PROJECT_DATA_ROOT/SLAM/MARS-LVIG"
mcfg="$mars/results/HKairport01_mcap_livo_full_stride5_shm_v1"
cached="$mars/derived/HKairport01_mcap_from75_full_offset_filter_v1"
mode=${1:?build/run/score}
run="$data/runs/pose-information-budget/${2:?run-id}"
export PYTHONPATH="$w/src:$PYTHONPATH"
score_dataset() {
    local dataset=$1 label=$2 dest=$3
    shift 3
    python3 -B -m embodied_navigation.localization_mapping.budget_score \
        --dataset "$dataset" --output "$dest/$label.json" "$@"
}
if [[ $mode == score ]]; then
    # 只读已有输出，复评结果写入全新的目录。
    dest="$(mktemp -d "$run/rescore-XXXXXX")"
    echo "$dest"
    score_dataset mars hk-test "$dest" --reference "$mars/metadata/HKairport01_mcap_inspection_v1" \
        "$run"/{fixedA,diagB,diagC1,fixedC2}
    ref="$hil/exp18_corridor_lower_gallery_2_imu"
    score_dataset hilti hilti-five "$dest" --reference "$ref.txt" --sparse "${ref}_3dof.txt" \
        "$run"/hilti{A,B,C1,slots,C2}
    # 两份交叉分组对应本次归档，独立复跑先核对 imu_initial_printed。
    score_dataset hilti hilti-pair-a "$dest" --reference "$ref.txt" --sparse "${ref}_3dof.txt" \
        "$run"/{hiltiB,repeatC2}
    score_dataset hilti hilti-pair-b "$dest" --reference "$ref.txt" --sparse "${ref}_3dof.txt" \
        "$run"/{repeatB,hiltiC2}
    score_dataset hilti hilti-init-a "$dest" --reference "$ref.txt" --sparse "${ref}_3dof.txt" \
        "$run"/{hiltiA,hiltiB,hiltiC1,hiltislots,repeatC2}
    score_dataset hilti hilti-init-b "$dest" --reference "$ref.txt" --sparse "${ref}_3dof.txt" \
        "$run"/{repeatA,repeatB,repeatC1,repeatslots,hiltiC2}
    score_dataset hilti hilti-repeat "$dest" --reference "$ref.txt" --sparse "${ref}_3dof.txt" \
        "$run"/{hiltiB,repeatB,midrange,hiltiC2,repeatC2,highrange}
    score_dataset hilti hilti-spacing "$dest" --reference "$ref.txt" --sparse "${ref}_3dof.txt" \
        "$run"/{spacedB,spacedBcopy,spacedC2,spacedC2copy}
    score_dataset m3dgr dynamic03-five "$dest" --reference "$data/cache/slam_baselines/M3DGR_Dynamic03/gt.tum" \
        "$run"/slow{A,B,C1,slots,C2}
    exit 0
fi
source "${ROS_SETUP:?ROS 2 Jazzy setup.bash}"
dep="$data/build_cache/native_validation_20261108T124116Z/project/install/ros"
dyn="$data/build_cache/dynanav_complete_scan_20261110T231145Z/install/ros"
export CMAKE_PREFIX_PATH="$dep:$dyn:$CMAKE_PREFIX_PATH" AMENT_PREFIX_PATH="$dep:$dyn:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$dep/lib:$dyn/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$dep/lib/python3.12/site-packages:$dyn/lib/python3.12/site-packages:$PYTHONPATH"
if [[ $mode == build ]]; then
    mkdir "$run"
    env MAKEFLAGS=-j3 CMAKE_BUILD_PARALLEL_LEVEL=3 colcon --log-base "$run/log" build \
        --base-paths "$m/live_frontend" third_party/fast_livo2/fast_livo2_core third_party/fast_livo2/fast_livo2_ros \
        --build-base "$run/build" --install-base "$run/install" --parallel-workers 2 \
        --cmake-args "-DPython3_EXECUTABLE=$(command -v python3)" -DBUILD_TESTING=OFF
    exit 0
fi
[[ $mode == run ]] || exit 2
build="$run"
source "$build/install/local_setup.bash"
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
export FASTLIVO_REPLAY_RELIABLE=1 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST FASTLIVO_DISABLE_STATE_LOG=1
export FASTRTPS_DEFAULT_PROFILES_FILE="$src/stage4_unified_lio/transport.xml"
export LD_LIBRARY_PATH="$build/build/live_frontend_core:$LD_LIBRARY_PATH"
function budget_run() {
 local dataset=$1 arm=$2 tag=$3 duration=$4 rate=$5 cores=$6 domain=$7; shift 7
 local cal="$mcfg/fastlivo.yaml" dir="$run/$tag" params="$src/stage4_unified_lio/frontend.yaml" input="$cached"
 if [[ $dataset == m3dgr ]]; then input="$data/cache/slam_baselines/M3DGR_Dynamic03/sensors_livo_10hz_mcap"; fi
 if [[ $dataset == hilti ]]; then input="$hil/extracted/full"; cal="$hil/lidar_calibration.yaml"; fi
 if [[ $arm == A ]]; then params="$src/baseline_fast_livo2_lio/frontend.yaml"; fi
 [[ ! -e $dir && ! -e $dir.stdout ]] || return 2
 mkdir "$dir-env"
 taskset -c "$cores" env ROS_DOMAIN_ID="$domain" TMPDIR="$dir-env" ROS_HOME="$dir-env" ROS_LOG_DIR="$dir-env/log" python3 -B -m embodied_navigation.localization_mapping.budget_replay --input "$input" --template "$params" --calibration "$cal" --install "$build/install" --arm "$arm" --dataset "$dataset" --duration "$duration" --rate "$rate" --output "$dir" "$@" >"$dir.stdout" 2>&1 || { tail -12 "$dir.stdout"; tail -8 "$dir/frontend.log"; return 1; }
 tail -c 400 "$dir.stdout"; echo
}

# 单独运行一个实验臂。CPU 和 ROS 域由调用者分配，可并行或串行。
dataset=${3:?mars/hilti/m3dgr}
arm=${4:?A/B/C1/C2/slots}
cores=${5:?cpu}
domain=${6:?domain}
tag=${7:-}
case $dataset in
  mars) duration=100; rate=0.5
        case $arm in
          B|C1) name="diag$arm" ;;
          A|C2) name="fixed$arm" ;;
          *) exit 2 ;;
        esac ;;
  hilti) duration=150; rate=0.55; name="hilti$arm" ;;
  m3dgr) duration=300; rate=0.42; name="slow$arm" ;;
  *) exit 2 ;;
esac
params=()
case $arm in
  A|B) ;;
  C1) params=(--points 1280) ;;
  C2) params=(--surfaces 128) ;;
  slots) params=(--slots 1) ;;
  *) exit 2 ;;
esac
case $tag in
  '') ;;
  repeatA|repeatB|repeatC1|repeatC2|repeatslots) [[ $dataset == hilti && $tag == "repeat$arm" ]]; name=$tag ;;
  spacedB|spacedBcopy|spacedC2|spacedC2copy)
    [[ $dataset == hilti && ( $tag == "spaced$arm" || $tag == "spaced${arm}copy" ) ]]
    name=$tag
    params+=(--first-scan-spacing-ms 80) ;;
  midrange|highrange)
    [[ $dataset == hilti && $arm == C2 ]]
    name=$tag
    if [[ $tag == midrange ]]; then params=(--surfaces 96); else params=(--surfaces 192); fi ;;
  *) exit 2 ;;
esac
budget_run "$dataset" "$arm" "$name" "$duration" "$rate" "$cores" "$domain" "${params[@]}"
