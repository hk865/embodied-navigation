# 重建真实历史维护分支

以父提交 `20019d707d71c302b4b708176ac3b9dd4f2c2cdd` 的两个独立工作树为输入。JOINT 指 `exp/livo-joint-frontend`，GHOST 指 `exp/livo-ghost-frontend`。使用各自交付的差分，不能只用同名空分支的 HEAD。全程在数据卷新目录构建，切勿原地修改第三方库。依赖、传感器模板、MCAP 路径及同核分组见联合分支 `experiments/livo-joint-frontend/REPRODUCE.md`。先完成该文档的 ROS 与依赖环境配置。用新的 work 名，base 指联合实验已完成主评分的结果根。输入原件和结果根不要混淆。

## 构建与单测

```bash
set -eo pipefail
j=experiments/livo-joint-frontend
g=experiments/livo-ghost-frontend
work="$data/runs/livo-ghost-frontend/${RUN_ID:?选一个新的运行目录名}"
mkdir "$work"
(cd "$JOINT" && bash "$j/build.sh" "$work/parent" 3 reuse)
cd "$GHOST"
bash "$g/build.sh" "$work/parent" "$work/rebuilt" 3 "$JOINT"
bash "$g/build.sh" "$work/parent" "$work/finite" 3 "$JOINT" footprint
bash "$g/build.sh" "$work/parent" "$work/strict" 3 "$JOINT" lineage
src=src/embodied_navigation/localization_mapping/_cpp/livo_ghost
header=third_party/fast_livo2/fast_livo2_core/include/fast_livo2_core/core
eigen=$(pkg-config --cflags eigen3)
g++ -O2 -std=c++17 $eigen -I"$src" "$src/ghost_graph.cpp" "$g/verify.cpp" -o "$work/check"
g++ -O2 -std=c++17 $eigen -I"$work/finite/sources/$header" "$g/verify_finite.cpp" -o "$work/finite/check"
g++ -O2 -std=c++17 $eigen -I"$work/strict/sources/$header" "$g/verify_lineage.cpp" -o "$work/strict/check"
"$work/check"
"$work/finite/check"
"$work/strict/check"
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -p 'test_ghost_records.py'
```

真实回放始终使用对应版本的 install 及 frozen。rebuilt 为主要 J 对照，finite 为斜面与重入拆因，strict 为最终来源与保护试验。设计过程中的初代 dev 和未运行的中间构建不当成最终版本。原 dev 源备份和运行数据见数据卷 protocol、sources，结论表以 dev2 为主。

## 因果运行

从联合实验取 seq、bag、template 及与该段匹配的 cpu、cpus、domain。示例先取 Dynamic01、cpu=P、cpus=0-3、空闲的 domain=162。并行时不能复用同一域。held-out 的组名前缀从 dev2 换为 reserve。算法命名只用于组目录。0、S、D、W 都由参数文件设置，历史策略由对应的 YAML 决定。原始码不读任何结果、动态标签或未来观测。

```bash
cd "$JOINT"
for policy in off guarded temporal groups views; do
    bash "$j/batch.sh" "$work/rebuilt" "$work" "$seq" "$bag" "$template" "$cpus" "$domain" \
        "dev2-$policy-$cpu:views:00O:$GHOST/$g/$policy.yaml"
done
for policy in temporal groups; do
    bash "$j/batch.sh" "$work/rebuilt" "$work" "$seq" "$bag" "$template" "$cpus" "$domain" \
        "dev2-$policy-$cpu:views:00W:$GHOST/$g/$policy.yaml"
done
bash "$j/batch.sh" "$work/rebuilt" "$work" "$seq" "$bag" "$template" "$cpus" "$domain" \
    "dev2-temporal-$cpu:views:11W:$GHOST/$g/temporal.yaml"
for policy in legacy matched generation fit anchors late; do
    bash "$j/batch.sh" "$work/strict" "$work" "$seq" "$bag" "$template" "$cpus" "$domain" \
        "line-$policy-$cpu:lineage:00O:$GHOST/$g/$policy.yaml"
done
bash "$j/transport.sh" "$work/rebuilt" views "$bag" "$work/dev2-temporal-$cpu/$seq/00W" \
    "$cpus" "$domain" 1 "ros-temporal-$cpu/$seq/00W"
```

Dynamic02 的 strict 只留 generation 和 anchors。初版有限面实验用 `support-$policy-$cpu:footprint:00O`、`$work/finite` 和 guarded/finite/revisit/both 配置。受控并行测试在 Dynamic01 和四个 P 核上先后运行 `benchA-serial-P`、`benchA-guarded-P`、`benchB-guarded-P`、`benchB-serial-P`、`cost-off-P`，统一使用 rebuilt 的 views 库，00O，配置分别为 serial、guarded、guarded、serial、off。组名大小写需一致。核对测试使用联合分支的同名计时工具及内存记录。

## 评分

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$JOINT/src:$PYTHONPATH"
cd "$GHOST"
python3 -B "$g/audit.py" "$base" "$work" "$work/scores"
python3 -B "$g/parallel.py" "$work" "$work/scores/benchmark"
cd "$JOINT"
python3 -B "$j/inventory.py" "$work" "$work/scores/inventory.csv" --hash-maps
args=()
for policy in guarded temporal groups views off; do
    args+=("$policy=$work/dev2-$policy-$cpu/$seq/00O")
done
python3 -B "$j/variants.py" "$base" "$cache" "$pack" "$work/scores/dev2-00O" "$seq" "$cpu" \
    11W 01O 06O 15W "${args[@]}" --gap 1
python3 -B "$j/validate.py" "$base" "$cache" "$pack" "$calib" "$work/scores/validation" \
    "$work/scores/dev2-00O/delay-1"
```

叠加 00W 或 11W 时，更新目录最后一段和结果目录名，策略名取该臂实际运行的集合，带入相应主对照。严格来源的策略和根目录改为 line。图像人区使用联合分支 recovery.py，Dynamic03 需 --aligned 对齐。详情见[分工及二进制格式](../../docs/design/livo-temporal-ghost-geometry/协作与接口.md)和[尾激光口径](../../docs/design/livo-temporal-ghost-geometry/CLOCKS.md)。独立观测组、几何组与纹理组的程序位于三个独立分支，均只读取相应输入。离线虚拟撤面和 J 重跑的评分不混合。

实际批次为数据卷 `runs/livo-ghost-frontend/20261216-causal`，配对的联合实验批次为 `runs/livo-joint-frontend/20261216-closed-loop`。protocol 有预登记和冻结摘要，cost 下为进程峰值，scores 下为汇总，qa 中保留回放及审计日志。每个末级目录含 receipt.json 等，只从完整组复核。保留集核验的仓内路径仅用于定位源码，原始输入、日志、轨迹、地图和密集诊断均在数据卷。

## 三个干预的 2 × 2 × 2 对照

仅在开发集 Dynamic01 的 00O 和 Corridor02 的 11W 上执行。先跑 watch 和 full，执行 channels.py 加 --corners 核对与母臂及原 temporal 的等价。再补六组。命令对每个序列和核型分别执行，按前文带入正确输入。使用[干预表](../../docs/design/livo-temporal-ghost-geometry/CHANNELS.md)的配置。下例第一步仅构建一次。

```bash
cd "$GHOST"
bash "$g/build_channels.sh" "$work/rebuilt" "$work/channel" 3
cd "$JOINT"
arm=11W
if [[ "$seq" == Dynamic01 ]]; then arm=00O; fi
args=()
for name in watch full lidar image remove soft range camera; do
    bash "$j/batch.sh" "$work/channel" "$work" "$seq" "$bag" "$template" "$cpus" "$domain" \
        "channels-$name-$cpu:channels:$arm:$GHOST/$g/channels/$name.yaml"
    args+=("$name=$work/channels-$name-$cpu/$seq/$arm")
done
python3 -B "$j/variants.py" "$base" "$cache" "$pack" "$work/scores/channels-$arm" "$seq" "$cpu" \
    11W 00W 01O 06O 15W "${args[@]}"
```

完成全部核型、序列后执行检查。pairs.py 按[同母臂和固定射线](../../docs/design/livo-temporal-ghost-geometry/PAIRS.md)计算，四个位置参数 dev2、reserve、line、channels 可按已实际生成的评分组选择。分别存下失跟标记、全分母覆盖差、原有命中消失去向以及新命中的来源。

```bash
cd "$GHOST"
python3 -B "$g/channels.py" "$base" "$work" "$work/scores/channels.csv" Corridor02 Dynamic01
python3 -B "$g/audit.py" "$base" "$work" "$work/scores"
python3 -B "$g/pairs.py" "$work/scores" dev2 reserve line channels --output "$work/scores/pairs.csv"
```

## 单次干预、局部支撑和速度方向

用通道对照的冻结输入，各自从 channel 建，不能叠加两套补丁。先检查上游源码摘要。以下局部组按实际构建顺序列出。所需工作树前缀、依赖、终端环境沿用上文。两次构建、一次算子测试。

```bash
cd "$GHOST"
bash "$g/build_information.sh" "$work/channel" "$work/information" 4
cd "$GHOST"
src=src/embodied_navigation/localization_mapping/_cpp/livo_ghost/analysis
tree="$work/local/sources"
pkg=third_party/fast_livo2
lib="$pkg/fast_livo2_core"
target="$work/local/frozen/local"
(cd "$work/channel/sources" && sha256sum --quiet -c "$work/channel/frozen/channels/sources.sha256")
mkdir "$work/local"
mkdir -p "$target"
cp -a "$work/channel/sources" "$tree"
cp "$work/channel/frozen/channels/sources.sha256" "$work/local/parent.sha256"
cp "$src/local_window.hpp" "$tree/$lib/include/fast_livo2_core/core/"
cp "$src/local_window.cpp" "$tree/$lib/src/"
change="$PWD/$pkg/patches/ghost-local.patch"
(cd "$tree" && git apply "$change" && sha256sum "$lib"/src/*.cpp "$lib"/include/fast_livo2_core/core/*.{hpp,h} "$lib/CMakeLists.txt") > "$target/sources.sha256"
MAKEFLAGS="-j4" CMAKE_BUILD_PARALLEL_LEVEL=4 colcon --log-base "$work/local/log" build \
    --base-paths "$tree/$lib" "$tree/$pkg/fast_livo2_ros" --build-base "$work/local/build" \
    --install-base "$work/local/install" --parallel-workers 2 \
    --cmake-args "-DPython3_EXECUTABLE=$(command -v python3)" -DBUILD_TESTING=OFF > "$work/local/build.log" 2>&1
cp "$work/local/build/fast_livo2_core/libfast_livo2_core.so" "$target/"
sha256sum "$target/libfast_livo2_core.so"
g++ -O2 -std=c++17 $(pkg-config --cflags eigen3) -I"$src" "$src/local_window.cpp" \
    "$g/verify_local.cpp" -o "$work/local/check"
"$work/local/check"
```

下方对照在开发集进行，保留段不再补扫。先按上文固定各序列的 bag 与 template，按 P 与 E 分别带入四核集合和空闲域号。`batch.sh` 同时保存进程峰值与时轴。每个序列每个核型执行一次，且仅当上述通道和 dev2 母臂已经完成。

```bash
cd "$JOINT"
function replay_ghost_case() {
    local dir="$1" group="$2" variant="$3" arm="$4" yaml="$5"
    bash "$j/batch.sh" "$work/$dir" "$work" "$seq" "$bag" "$template" "$cpus" "$domain" \
      "$group-$cpu:$variant:$arm:$GHOST/$g/$yaml.yaml"
}
if [[ "$seq" == Corridor02 ]]; then
    args=()
    for name in watch lidar full early late pulse; do
        replay_ghost_case information "influence-$name" information 11W "intervals/$name"
        args+=("$name=$work/influence-$name-$cpu/$seq/11W")
    done
    python3 -B "$j/variants.py" "$base" "$cache" "$pack" "$work/scores/influence-11W" \
        "$seq" "$cpu" 11W 00W "${args[@]}"
    arm=11W
    names=(camera-either)
    cam=channels-camera
elif [[ "$seq" == Dynamic01 ]]; then
    arm=00O
    names=(full-observe camera-observe full-either camera-either)
    cam=channels-camera
    obj=channels-full
elif [[ "$seq" == Dynamic03 ]]; then
    replay_ghost_case channel control-camera channels 00O channels/camera
    arm=00O
    names=(full-either camera-either)
    cam=control-camera
    obj=dev2-temporal
else
    echo "局部试验仅用于三条开发序列" >&2
    exit 1
fi
for name in "${names[@]}"; do
    replay_ghost_case local "local-$name" local "$arm" "local/$name"
done
args=("camera=$work/$cam-$cpu/$seq/$arm" "camera-either=$work/local-camera-either-$cpu/$seq/$arm")
if [[ "$seq" != Corridor02 ]]; then
    args+=("full=$work/$obj-$cpu/$seq/$arm" "full-either=$work/local-full-either-$cpu/$seq/$arm")
fi
python3 -B "$j/variants.py" "$base" "$cache" "$pack" "$work/scores/local-$arm" "$seq" "$cpu" 11W 00W "${args[@]}"
```

核验 CLI 读取原生收据的实际核型、全程配置、目录声明的干预和完整文件。只有相机双帧速度方向用到几何组 `20261216-corridor` 的 `heldmotion.npz`。按该目录 `reproduce.sh` 可从原图像包复算；其中两个独立参照速度使用未进滤波的图像和对齐深度，和使用陀螺的第二种估计。不要把它加载到前端。早期统计的 along_mm 只有平移贡献，归档以 influence-audited 为准，按 4 m 等效长度加旋转项，核对首个扰动记录不变。

```bash
cd "$GHOST"
export PYTHONPATH="$JOINT/src:$PYTHONPATH"
python3 -B "$g/influence.py" "$work" "$work/scores/influence-audited" watch lidar full early late pulse
python3 -B "$g/local_audit.py" "$work" "$work/scores/local.csv"
held="$data/runs/livo-temporal-ghost-geometry/20261216-corridor/heldmotion.npz"
python3 -B "$g/corridor.py" "$work" "$held" "$work/scores/corridor.csv" \
    influence-{watch,full,lidar,pulse,early,late} channels-{image,camera,soft,range,remove} local-camera-either
python3 -B "$g/pairs.py" "$work/scores" dev2 reserve line channels local influence --output "$work/scores/pairs-all.csv"
cd "$JOINT"
python3 -B "$j/inventory.py" "$work" "$work/scores/inventory.csv" --hash-maps
```

`scores/local.csv` 内的 held 为暂缓请求数，held_ids 为涉及的树 ID，late_removed_ids 为其后真的从树撤下的 ID；same_episode_removed 只认同 ID、同版本、同一首次穿空时刻。版本在缓存失效重入时可以重置。`equality_checked` 适用于只记录或当次从未触发的回放，检查五项输出及退役事件。`scores/online.csv` 单列前期机制与八种通道的 192 次全段，不含这个补充组和交错计时组，完整运行数以清单为准。
