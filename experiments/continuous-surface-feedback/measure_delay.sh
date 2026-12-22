# 由 reproduce.sh 在已加载同一 ROS 与传感器包的终端调用。
measure_delay() {
    local mode=$1 domain=$2 follower_cpu=$3 visit pace key dest
    local folder=follower
    local keys=(output budget_fixed) options=()
    if [[ "$mode" == continuity ]]; then
        folder=continuous
        keys=(output)
        options=(--continuous)
    fi
    export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
    for visit in B C D; do
        select_cpu "$visit"
        if [[ "$mode" == pacing ]]; then
            for pace in imu recorded; do
                dest="$out/inside/pacing/$pace/$visit/budget_fixed"
                taskset -c "$cpu" python3 -B "$here/map_bridge.py" "$prior" "$out" "$guard" "$out/build" \
                    "$visit" budget_fixed "$dest" --domain "$domain" --pace "$pace"
                run_stage inertial_prediction "$prior" "$out" "$visit" "$pace"
                run_stage score_prediction "$prior" "$out" "$visit" "$pace"
            done
        else
            for key in "${keys[@]}"; do
                dest="$out/inside/$folder/$visit/$key"
                taskset -c "$cpu" python3 -B "$here/stream_prediction.py" "$prior" "$out" "$guard" "$out/build" \
                    "$visit" "$dest" --key "$key" --domain "$domain" --cpu "$follower_cpu" "${options[@]}"
                python3 -B "$here/score_stream.py" "$prior" "$out" "$visit" "$key" "${options[@]}"
            done
        fi
    done
    if [[ "$mode" == pacing ]]; then
        run_stage score_pacing "$out/inside" "$out/score/pacing.json"
    fi
}
