#!/usr/bin/env bash
# 每条核型一份启动器。原联合启动器负责顺序送包、冻结标定及发布回执。
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
root=$(realpath "${1:?需要本组运行目录}")
joint=$(realpath "${2:?需要联合前端工作树}")
ghost=$(realpath "${3:?需要历史维护工作树}")
cpu=${4:?需要核型}
shift 4
case "$cpu" in
    P) cpus=4-7; domain=193 ;;
    E) cpus=8,13-15; domain=194 ;;
    *) exit 2 ;;
esac
source .env.local
runs="$PROJECT_DATA_ROOT/embodied-navigation/runs"
for item in "$@"; do
    IFS=: read -r policy family <<< "$item"
    bundle="$root/bundle"
    case "$policy" in
        observe|conflict|continuous) ;;
        compare|direct|opposed) bundle="$root/coupled" ;;
        *) exit 2 ;;
    esac
    (cd "$bundle/sources" && sha256sum --quiet -c "$bundle/frozen/adjacent/sources.sha256")
    seq=Corridor02
    bag="$runs/livo-replay-evidence/20261216-sensors/M3DGR_Corridor02/sensors_livo_10hz_mcap"
    template="$runs/unified-map-live-frontend/m3dgr_d03/baseline_fast_livo2_livo"
    group="$policy-$family-$cpu"
    extra="$root/protocol/$group.yaml"
    if [[ -e "$extra" || -e "$root/$group" ]]; then echo "需要新组名或新运行目录" >&2; exit 1; fi
    # 全长开发回放在本机约 340 MB，为另一核型的在途回放保留同等余量。
    if (( $(du -sb "$root" | cut -f1) > 6690000000 )); then echo "本组余量不足" >&2; exit 1; fi
    if (( $(df --output=avail -B1 "$root" | tail -1) < 1000000000 )); then echo "数据卷余量不足" >&2; exit 1; fi
    case "$family" in
        full|watch)
            arm=11W
            cp "$ghost/experiments/livo-ghost-frontend/channels/$family.yaml" "$extra"
            ;;
        grid) arm=00G ;;
        dynamic)
            seq=Dynamic01
            arm=11W
            bag="$PROJECT_DATA_ROOT/embodied-navigation/cache/slam_baselines/M3DGR_Dynamic01/sensors_livo_10hz_mcap"
            template="$runs/unified-map-live-frontend/m3dgr_d01/baseline_fast_livo2_livo"
            cp "$ghost/experiments/livo-ghost-frontend/temporal.yaml" "$extra"
            ;;
        *) exit 2 ;;
    esac
    if [[ "$policy" != observe && "$policy" != conflict || "$family" == dynamic ]]; then
        printf 'map_stride: 10\n' >> "$extra"
    fi
    if [[ "$policy" == compare ]]; then policy=observe; fi
    printf 'adjacent_motion: %s\n' "$policy" >> "$extra"
    echo "$group"
    (cd "$joint" && bash experiments/livo-joint-frontend/batch.sh "$bundle" "$root" "$seq" \
        "$bag" "$template" "$cpus" "$domain" "$group:adjacent:$arm:$extra")
done
