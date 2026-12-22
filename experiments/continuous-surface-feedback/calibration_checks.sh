# 由 reproduce.sh 提供视觉运行环境。先固定扰动，再按各候选重算视觉支撑，最后一起评分。
check_mount() {
    local rig=$1 model=$2 work=$3
    run_stage calibration_stress "$model" "$work"
    run_stage epipolar_calibration "$work/focal_permille+5" "$work/narrow.json"
    run_stage epipolar_calibration "$work/focal_permille+5" "$work/broad.json" --broad
    run_stage epipolar_calibration "$work/nominal" "$work/baseline_check.json" --broad
    run_stage calibration_stress "$model" "$work" --recovery "$work/narrow.json"
    run_stage calibration_stress "$model" "$work" --recovery "$work/broad.json"
    run_stage score_calibration "$rig" "$model" "$out/score/offsets.json" "$work" \
        "$out/score/recalibrated.json" --recalibrate
}
