#!/usr/bin/env bash
# 输入为一次完整诊断回放的有序量测和同一传感器包的原始 IMU。
set -eo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$repo"
source .env.local
set -u
root="$PROJECT_DATA_ROOT/embodied-navigation"
findmnt -T "$root"
df -h "$root"
trace=$(realpath -e "${1:?缺少 lag.bin}")
imu=$(realpath -e "${2:?缺少 imu.bin}")
truth=$(realpath -e "${3:?缺少独立真值}")
calibration=$(realpath -e "${4:?缺少独立评分标定}")
parent="$root/runs/retractable-lag-smoothing"
mkdir -p "$parent"
run=$(mktemp -d "$parent/solver-XXXXXX")
echo "$run"
export TMPDIR="$run"
core=src/embodied_navigation/localization_mapping/unified_map_core
live=src/embodied_navigation/localization_mapping/live_frontend/live_frontend_core
exp=experiments/retractable-lag-smoothing
mkdir "$run/source"
cp --parents "$core/src"/{retractable_lag,inertial_interval}.cpp \
   "$core/include/embodied_navigation/unified_map_core"/{retractable_lag,inertial_interval}.hpp \
   "$live/include/fast_livo2_core"/{core/lag_measurements,utils/so3_math}.h \
   "$exp"/{benchmark.sh,solve.cpp,lag_input.hpp,summary.py,corridor.cpp,score.py} "$run/source"
git status --short --untracked-files=all > "$run/changes.txt"
git rev-parse HEAD > "$run/commit.txt"
git branch --show-current > "$run/branch.txt"
cd "$run"
flags=(-std=c++17 -O3 -I/usr/include/eigen3 -I"source/$core/include" -I"source/$live/include")
for name in inertial_interval retractable_lag; do
  g++ "${flags[@]}" -c "source/$core/src/$name.cpp" -o "$name.o"
done
for program in corridor solve; do
  g++ "${flags[@]}" "source/$exp/$program.cpp" inertial_interval.o retractable_lag.o -o "$program"
done
./corridor > corridor.csv
./solve "$trace" "$imu"
PYTHONPATH="$repo/src" python3 -B "source/$exp/score.py" --input . --output scores.json \
  --truth "$truth" --calibration "$calibration" > score.log
python3 -B "source/$exp/summary.py" "$trace" "$imu" "$truth" "$calibration"
