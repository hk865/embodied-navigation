# 体素占用变化能否清掉慢速前景的残影

2026-12-14，本地实验 `exp/voxel-visibility`。父提交 `feat/slam-unified-reversible-map @ 5e841c5`，与 `main` 的共同祖先为 `20019d7`，且 `main` 是本分支祖先。原工作树三处预览改动未带入。未合并、推送或打标签。

**结论**　在有标签的合成序列上，只用世界系体素与实际测距，就能清除离开后仍被观测到的前景残影。一次清退不够。允许后续新证据重新检查叶面后，末帧残留从原版的 328 个面、单次复核的 76 个面降至 0 个。极慢目标仍有 41,578/54,093 个前景点进入匹配。清掉残影和保护当时的定位是两项独立任务。

Dynamic01 实包中，原版与追加复核组的轨迹位置均方根误差分别为 143.62 和 143.92 毫米，未显示定位收益。

**处置**　保留本地实验供复核，建议核准后归档。暂不转功能分支或提交主线合入审阅。优先研究历史空闲格重新占用时能否保留一段低可信状态，并降低细立柱误退与射线遍历开销。没有接入第二套地图、行人跟踪、聚类或额外的位姿优化器。

## 假设及实现

对过去被射线穿过的位置，新命中应先接受动态判定。对过去存在的表面，只有更远实测回波穿过原支撑范围时才记空闲。近处遮挡、视场外及缺少有效束均不能凭空提供负证据。核心可查[逐格分流](../../src/embodied_navigation/localization_mapping/unified_map_core/src/reversible_voxel_map.cpp)、[八叉树复核](../../src/embodied_navigation/localization_mapping/live_frontend/live_frontend_core/include/fast_livo2_core/core/plane_retirement.hpp)及[前端调用点](../../src/embodied_navigation/localization_mapping/live_frontend/live_frontend_core/src/voxel_map.cpp)。

| 组 | 提交 | 相对前组的改变 |
|---|---|---|
| A | `be01f89` | 父版决策。共同的诊断按采集时间发布匹配云和动态云，包括空帧，并按源点索引统计末轮有效行。回放配置来自 `c527e65`，播放脚本基于 `02c0bed` 改为本次话题 |
| B | `a07dd89` | 去掉已验证邻格对新占用的否决，去掉当前邻格命中对穿空的否决。同格有命中仍不清，保留 256 束上限与 45 厘米末端余量 |
| C | `ba9203a` | 对 0.8～16 米内的下采样回波逐束遍历 25 厘米格，按每格每帧一票记录证据。增加历史支撑点、首尾穿空、时间回退和标定换代处理 |
| D | `98a444d` | 统一图复核射线在小格内的距离区间与有限表面支撑。八叉树对首尾两帧检查交点、局部椭圆、法向余量与当前同面支持，唯一匹配时重置旧拟合与样本，允许冻结叶重新建面。复用 `02c0bed` 的位姿修订重算片段 |
| E | `cdea3e0` | 追加验证。已归档格每收到两帧新的有效穿空，再检查一次叶面。期间同格命中会打断配对，不累计第二次体素退役，也不给统一图重复扣票 |

C 对已有占用取上一有效静态帧离格中心最近的实测点。光束横向偏差不得超过 5 厘米，测距需越过该点至少 14 厘米加四倍横向偏差。纯空格取中心半格半径。每帧只记第一条合格束。已确认格第二次穿空进入争议，第三次退役，候选或活跃格第二次退役。原有短时转正、重占恢复和局部种子计数仍在。E 对已归档格按格中心重采样，再用实测交点检验实际面。

C 同时修改了遍历密度、余量和支撑判定，不能单独归因到某个阈值。开发时 8 厘米横向上限及固定 14 厘米余量曾在快速场景误退 216 个地面格，收紧后用留出样本复验。D 的两种复核分别作用于统一图与配准八叉树。保留原有每批最多 256 条待提交负射线的限制，统一图仍用 0.5 米格号。E 仅重试八叉树。VIO 和滤波传播沿用原算法。

## 有标签的三层核验

### 1. 动态核是否提出正确的清退请求

[合成说明及分场景结果](SYNTHETIC.md)给出七类场景的开发与留出对照。留出种子 23、68、101，平板宽 46 厘米，起始横向偏移 4.2 厘米。真值只用于生成和评分。共 106,105 个前景点、1,709,975 个静态点、1,932 个前景经过的格次和 11,343 个曾保留的静态格次。

| 组 | 被当作静态保留的前景点 | 离开时残留格 | 0.5 秒后 | 2 秒后 | 静态点误挡 | 静态格误退请求 |
|---|---:|---:|---:|---:|---:|---:|
| A | 100,308 | 1,649 | 1,512 | 835 | 0 | 4 |
| B | 41,519 | 341 | 265 | 252 | 14 | 162 |
| C / D / E 各组 | 47,468 | 63 | 0 | 0 | 130 | 20 |

C、D、E 的 20 个静态误退格均来自宽 8 厘米的立柱。表内残留按「曾放行且未收到退役事件」计算。计时从平板全部离开该格且首次有真实后方回波起算。若机器人转头离开，缺少重观测时无法保证按时清除。

### 2. 清退事件能否删除正确的八叉树叶面

[真实前端库的七个受控构造](PLANE.md)单独验证叶面退役，A/B/C/D/E 分别正确处理 4/2/3/7/7 个。D 和 E 均在第 3 帧清退四种应消失的稀疏或冻结面，保留两个仍可见的墙面和被遮挡的背景面。该测试预先拟合叶面，未持续增建地图。

### 3. 持续建图后还能否匹配到旧面

使用[同一组留出点列](ray_scene.hpp)，通过[匹配与增建驱动](matching.hpp)调用各组真实库。每个时刻先运行 `BuildResidualListOMP`，按返回的源点下标读取真值，再执行 `SeparateDynamicAndStaticPoints` 和 `UpdateVoxelMap`。不使用前景标签决定过滤或更新。固定输入位姿，漂移组叠加相同的预定误差。点方差为各轴 (2 厘米)²。此处测点面关联，未运行 EKF、IMU 和视觉更新。

| 组 | 前景匹配行 | 前景点进入匹配 | 匹配行中前景占比 | 背景点进入匹配 | 末帧残留面总数 |
|---|---:|---:|---:|---:|---:|
| A | 71,639 | 67.52% | 4.10% | 98.05% | 328 |
| B | 24,053 | 22.67% | 1.42% | 97.97% | 108 |
| C | 41,748 | 39.35% | 2.43% | 97.99% | 108 |
| D | 42,324 | 39.89% | 2.46% | 98.01% | 76 |
| E | 42,868 | 40.40% | 2.49% | 98.01% | 0 |

末帧逐树统计仍可配准、质心距前景深度 2.125 米不足 5 厘米、高度在 (−1, 0.75) 米、法向 X 分量绝对值大于 0.9 的平面。该区域与合成背墙和地面分离。结果按 21 个场景与种子组合累加，不能与第一表的动态体素数直接相减。混合面、未拟合点和长期统一图均不在此计数内。

**追加 E 的原因**　D 的 76 个残留面来自 0.1 米/秒组 64 个及首帧前景组 12 个。[末帧反查](recheck.cpp)发现，冻结这些面后，最后 20 个无前景时刻中，每面至少有 3 帧实测束通过 D 的交点几何门。D 只在体素首次归档时尝试清退，局部仍有支撑或关联未通过时会错过后续机会。E 复查后这 76 个面均消失。E 是看到留出结果后追加的探索性实验，不能把相同场景称为 E 的独立盲测。

**尚未解决**　极慢组 54,093 个前景点中 E 仍保留 45,981 个，41,578 个进入匹配。B 的同项计数为 22,763 个。原有 15 次重占恢复在慢移期间可能重新放行前景，尚未单独消融。B 进入匹配的前景最少，但误退静态格较多，且两个仍有支撑的构造墙面均被误清。各组均不应凭单一指标推广。

## 实包在线前端

使用 ROS 2 Jazzy 在本机以 0.8 倍速播放同一份 `M3DGR_Dynamic01` 传感器包。五组配置摘要相同，各含 1,748 对同戳激光里程计、末轮匹配点云和动态点云，以及 1,747 帧视觉更新后里程计，后者全部配对真值。按[评分口径](SCORE.md)以独立 Dynamic02 外参离线评分，使用 SE(3) 对齐、不缩放。真值时长覆盖 99.76%，路径覆盖 98.75%，每组 1,725 个一米相对位姿对。均为在线前端结果，无后端终轨修正。

| 组 | 轨迹位置 RMSE（毫米） | 1 米相对平移 RMSE（毫米） | 分流为动态的点 | 同帧参与末轮更新后被分流的点 | 体素退役 / 叶面清退 | 分流 / 激光前端中位耗时（毫秒） |
|---|---:|---:|---:|---:|---:|---:|
| A | 143.62 | 68.91 | 8,513 | 0 | 4,562 / 1,060 | 3.35 / 19.81 |
| B | 143.99 | 69.08 | 202,593 | 13 | 5,980 / 686 | 3.15 / 20.39 |
| C | 143.97 | 69.38 | 218,021 | 12 | 10,044 / 1,503 | 12.49 / 29.15 |
| D | 144.06 | 69.06 | 222,946 | 19 | 9,911 / 463 | 12.55 / 29.45 |
| E | 143.92 | 69.14 | 223,980 | 9 | 9,890 / 685 | 8.90 / 24.36 |

[前端顺序](../../src/embodied_navigation/localization_mapping/live_frontend/live_frontend_core/src/LIVMapper.cpp)是先 `StateEstimation`，再 `SeparateDynamicAndStaticPoints`。当前帧可按历史已知动态格跳过部分匹配，新确认的穿空只能改变后续地图与关联。清掉一个平面不会撤销过去已完成的滤波更新。动态标签由各自算法生成，实包没有逐点前景真值。A 的交集为零无法说明它没有匹配行人，E 的动态点更多也无法证明去除率。五组 `true_deg=0`，该序列没有触发前端的真退化判定。实包未显示定位收益，不能推断退化场景表现。

**完整性与局限**　A/B/E 没有记录 IMU 与最近激光时戳相差超过 0.5 秒的告警。C、D 分别有 53、33 条，D 复跑有 56 条。复跑 D 的轨迹两项误差、匹配行、动态点与清退计数均与首次一致。输出时间轴完整不能排除传感器到达顺序的影响。并行期间首次 E 和额外 C 复跑均触发 `LiDAR buffered source capacity`，各止于 848、623 帧，排除这两次。E 使用同一安装产物和配置单独重跑，结果取自 `clean/E`。复测 D 录制器收到终止信号后写全元数据，另行评分，仅作重复性检查。各组 CPU 亲和性与并发负载不同，表中时间只描述本次运行。

未做 Dynamic03、退化走廊、Isaac Sim、RViz 人体覆盖验收，也没有在本次试验里测量长期纹理地图库的纯净度。下一组对照建议只改变新占用在匹配前的权重，保持 E 的清退条件固定。分别观察极慢前景进入匹配的比例、细柱保留率、静态约束数量及弱方向位姿误差。

## 复现与原始记录

在本分支根目录加载项目数据配置。数据卷 `runs/voxel-visibility/abcd/` 下的 `manifest.json` 记录各组提交、配置、标定、覆盖、异常和文件摘要。`source.patch` 保存至 `faac6cb` 的累计差分。`comparison.png` 是合成末帧叶面的对照图，`leaves/` 是原始计数及质心。`score-final/` 对应上表，`score-repeat-d/` 为 D 复核。没有独立异地备份。

[合成复跑](SYNTHETIC.md)、[叶面断言](PLANE.md)和[原包重评分](SCORE.md)可分别执行。若要从提交重新构建并回放，在同一台具备数据卷依赖缓存的主机上，用空闲 ROS 域依次运行以下命令。各组从提交归档提取源码，输出使用新目录。持续匹配与末帧反查使用分支上 `faac6cb` 的诊断驱动。

```bash
source .env.local
root="$PROJECT_DATA_ROOT/embodied-navigation"
findmnt -T "$root"
df -h "$root"
base="$root/runs/voxel-visibility/abcd"
run=$(mktemp -d "$root/runs/voxel-visibility/replay-XXXXXX")
mkdir "$run/tmp"
cp "$base"/{arm,setup,build}.sh "$run/"
bash "$run/arm.sh" A be01f89 181 0-4
bash "$run/arm.sh" B a07dd89 182 5-9
bash "$run/arm.sh" C ba9203a 183 10-14
bash "$run/arm.sh" D 98a444d 184 15-19
bash "$run/arm.sh" E cdea3e0 188 0-7
source "$run/setup.sh"
ep=experiments/voxel-visibility
for a in A B C D E
do
    bash "$ep/check_planes.sh" "$run/$a" "$run/leaves-$a" "$ep/matching.cpp" \
        > "$run/$a.csv" 2> "$run/$a-leaves.csv"
done
for a in D E
do
    bash "$ep/check_planes.sh" "$run/$a" "$run/check-$a" "$ep/recheck.cpp" > "$run/check-$a.csv"
done
PYTHONPATH="$PWD/src:$PYTHONPATH" python3 -B "$ep/score.py" \
    --truth "$root/cache/slam_baselines/M3DGR_Dynamic01/gt.tum" \
    --calibration "$root/runs/20261213-verified-map-e2e-validation/m3dgr_cross_calib/dynamic02_vrpn_calib.json" \
    --output "$run/score/summary.json" --runs "$run"/{A,B,C,D,E}
```

## 回归

从 LF 检出 `b11b69f` 和 `cdea3e0` 分别验证。前者与 D 的 `src/` 相同，后者与报告提交的 `src/` 和 `tests/` 相同。对照父提交 `5e841c5` 留存的系统测试清单及同环境的本体套件记录。两次 C++ 核心场景通过，系统单测与回归没有新增失败或跳过。

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m compileall -q src scripts tests
python3 -B -m unittest discover -v -s tests/unit
python3 -B -m unittest discover -v -s tests/regression
"$root/envs/vision-tools/bin/python" -B -m unittest discover -v -s tests/unit -p 'test_proprio_*.py'
```

- 系统 Python 3.12.3，编译通过。单测各 1,729 项，1,719 通过、7 跳过、3 项缺少 `torch` 报错。E 的外层进程返回 143，日志已完整写出 1,729 项和汇总，仅按日志比对，不能记为成功退出。
- 三项报错为 `test_go2_r_foot_broadcast_b4_safe`、`test_joint_6d_matches_fk_ekf_velocity_and_cov_parity`、`test_sym_inv_low_variance_and_rodrigues_zero_grad`。
- 七项跳过为 `test_fk_ekf_causality_reset_and_imu_fallback`、`test_fk_ekf_end_to_end_loss_descent`、`test_go2_torch_np_and_torque_parity`、`test_frozen_policy_parity`、`test_motion_loss_descent`、`test_v2_causal_invariance_and_monotonic_covariance`、`test_v2_three_stage_training_smoke`。
- 回归各 94 项，91 通过、3 项因 USD 环境跳过，分别为 `test_all_floors_session_only_idempotent_and_source_unchanged`、`test_failed_authoring_rolls_back_session_and_restores_edit_target`、`test_hidden_tilted_degenerate_or_missing_floor_rejected_before_edits`。
- `vision-tools` Python 3.11.17，本体套件各 29 项，28 通过，只有 `test_frozen_policy_parity` 跳过。
