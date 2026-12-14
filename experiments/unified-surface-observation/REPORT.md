# Stage 1 (`exp/unified-surface-observation`) 实验与验收报告

- **分支与基线**：`exp/unified-surface-observation`（基线 `refactor/slam-frontend-and-surface-core @ 3f4555a`）
- **配置开关**：`unified_map.surface_observation_enabled`（`true` 启用 `hook=1`，`false` 停用 `hook=0`）
- **产物目录**：`$PROJECT_DATA_ROOT/embodied-navigation/runs/unified-surface-observation/m3dgr_d01`（另完整保留修复前基线 `$PROJECT_DATA_ROOT/embodied-navigation/runs/unified-surface-observation/m3dgr_d01_pre_fix_baseline`）

## 1. 挂钩、账本和评测边界

前端在 `unified_map.surface_observation_enabled=true` 时挂载 `UnifiedObservationPipelineHook`，将扫描点、动静标签、射线、灰度图与视觉块输出到 `unified_map.observation_stream_path`。每次扫描以提交或中止配对结束。`hook=0` 和 `hook=1` 都绑定持久 `SurfaceId`、校验主图自由射线，求解器的配额分组仍用候选序号 `k`。

启用挂钩后，前台按在线主图的 `Disputed` 或 `Archived` 状态在 VIO 检索前主动撤点，允许撤销尚未送达的退役通知。这会改变后续估计的输入。后台顺序入账，统计和诊断不裁定前台撤点。`hook=1` 与 `hook=0` 的差异包含主动撤点和观测导出，无法由该对照单独推断日志开销或定位收益。

[离线评测入口](../../scripts/eval_unified_surface_observations.py)默认要求同跑清单。四臂各自建立空账本，预热 5 帧，随后用截至上一帧的地图评价当前帧，最后才入账。`online_pose` 给定当帧 VIO 后验位姿，`ref_pose` 给定经独立安装标定和全轨迹 Umeyama 刚体对齐的插值真值位姿。**留出约束针对地图观测前缀**。参考坐标系使用整条轨迹，在线位姿也利用了当帧传感器，不能据此声称仅凭历史预测下一帧位姿或完成在线闭环。

## 2. 第 3 轮阻塞项与第 4 轮复核

| 编号 | 所在层 | 修复内容与门禁覆盖 |
| --- | --- | --- |
| `P0-1` | `unified_map_core` + `live_frontend_core` | 新增 `ObservationStreamWriterOptions` 钩子、`stream.close()` + `fail()` 传播及 `surface_pipeline_hook_->finalize()` 退出码校验，失败由 `LIVMapper::run` 抛出并经 ROS 入口返回 `2` |
| `P1-4` | `unified_map_core` + `LIVMapper.cpp` | 主图与导出前用 `validate_online_free_ray` 做 DDA 预检，`apply_ray_pass_locked` 对实际消费平面复核有限体素交段。关键帧仅在穿空计数较 `before_free_passes` 净增时累计穿空轮次 |
| `P1-5` | `unified_map_core` | `[[nodiscard]] bool ingest_observation_frame` 在更新派生态前检查帧与每条射线的 `calibration_revision`。底图、账本及重关联前的评测入口共用 `SnapshotMetadata::matches_calibration` |
| `P1-10` | `unified_map_core` + Python 评测 | 严格单调 `scan_seq`（拒绝 `[0,0,1]`/`[0,0,0]`）并在排序/去重前对原始 GT 时间戳做单调性预检 |
| `P1-11` | `unified_map_core` + Python 评测 | 当前 C++ 逐帧确认入账。Python 核对返回的 `frames_ingested`（兼容旧版缺字段）、`in_progress=false`、`worker_error`（若存在须为空字符串）、子计数守恒与清单绑定，标记正式或诊断模式 |
| `P1-13` / `P2-1` | `unified_map_core` + `live_frontend_core` | 配置 `max_surfaces > 0` 时，两种位姿的支撑质心均按 FIFO 限容。`BoundedRetiredIdSet` 限制三组历史 ID，跨代清理待发、已送达和在线索引。全程唯一数保留有界统计，达到容量会标记 `retired_unique_tracking_capped` |
| `P2-4` | `unified_observation_hook` | OpenCV `initUndistortRectifyMap` 与 `remap` 直接使用相机对象的 `d0..d4`。现有 ROS 针孔加载器读 `cam_d0..cam_d3`，`d4` 默认零。本序列全零，非零畸变由 `d0=0, d1=0.1` 合成场景验证 |

**本轮就地修复了参考臂的标定漏检。** 未命中历史平面的自由射线在参考位姿重关联时消失，原来只在重关联后检查版本。以第 110 帧的管道副本仅改一个字节（偏移 `92446649`，修订号 `1 → 2`），原二进制在线臂拒收，参考臂仍给分。新增测试先复现失败，修复后两臂均返回 `1` 且不输出分数。正式流逐帧、逐射线修订号均为 `1`，修复后四臂 `predictions` 全字段相同。

**底图兼容回归。** 全量单测的 `test_unified_reversible_map_core.cpp` 第 350 行暴露了 CTest 未覆盖的旧接口。后端修订位姿后，编号 `1` 的墙面与射线交于 `(5.7, 0, 0.76)`，交点格 `(11, 0, 1)` 有 72 个原始支持点，但普通编号无法解码。现仅在直接写底图的非零普通编号上，按修订后的关键帧位姿查询原始支持点。交点格须有实测支持，随后仍执行相同的有限交段和平面校验。编码表面严格按编码格检查。观测流台账在逐射线标定检查后排除未编码的穿空目标。旧断言保持原样，补测了同格支撑、无支撑延长线和流内未编码目标。

**进程级故障注入。** 在隔离的 ROS 2 Jazzy 域中让前端空载启动并正常请求停机。对照退出 `0`。分别模拟流尾写满、流关闭返回 `EIO`、最终摘要无法发布，均退出 `2`。前两项记录 `flush_ok=false`、`worker_failed=true` 和具体错误，第三项保留 `in_progress=true` 的摘要。`summary_ok=true` 仅表示摘要已发布，不单独证明运行成功。

**容量与重置。** `max_surfaces=1` 和 `8` 的 4,096 帧测试中，两臂支撑质心数均不超过配置。前端以 200 个退役目标、16 个历史 ID 上限验证限容与代次清理。正式流的 `retired_unique_tracking_capped=false`，退出时仍有 1 条通知挂起。

**评分完整性。** `scan_seq`、时间戳及非零关键帧号分别严格递增。原始 GT 在排序、去重与对齐前预检。正式 Python 入口按清单校验流、摘要、两条轨迹的 SHA-256，要求 `in_progress=false`、错误信息为空、失败分项与汇总均为零、帧数守恒。LIO 须逐行匹配提交前缀，额外中止行只能出现在尾部，VIO 还须逐帧核对位姿。当前 C++ 入口逐帧确认入账，拒收即中止。显式传 `--allow-missing-manifest` 或 `--allow-legacy-v1` 会标记 `official_scorable=false`、`diagnostic_mode=true`。已有清单仍须匹配。

## 3. `M3DGR_Dynamic01` 确定性回放对照（`0.8x`，Wave 3）

### 3.1 `hook=1` vs `hook=0` 与 Stage 0 基线轨迹（独立 Dynamic02 标定，严格 SE(3) 评分）

| 实验配置 | LIO 3D ATE RMSE (mm) | LIO AOE RMSE (°) | VIO 3D ATE RMSE (mm) | VIO AOE RMSE (°) | 说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| Stage 0 基线 (`3f4555a`) | `142.270` | `1.5556` | `143.432` | `1.5639` | 同输入双轨基线（1,748 / 1,747 帧） |
| `hook=0` (`domain_id=182`) | `142.302` | `1.5557` | `143.544` | `1.5637` | `surface_observation_enabled=false` |
| `hook=1` (`domain_id=181`) | `142.325` | `1.5558` | `143.600` | `1.5639` | `matched_camera_frames=1751`，`sync_warnings=0` |

- **逐帧差值（`hook=1` vs `hook=0`）**：LIO（1748 帧）均值 `1.945` mm、中位数 `1.390` mm、RMSE `3.011` mm、最大 `29.386` mm；VIO（1747 帧）均值 `2.739` mm、中位数 `1.956` mm、RMSE `4.130` mm、最大 `23.381` mm。本次开启挂钩后，LIO 与 VIO 的 ATE 分别增加约 `0.023 mm` 和 `0.056 mm`。两组总体误差接近，逐帧轨迹有差异。
- **在线运行流统计（`observations.umcobs.summary.json`）**：`frames_observed=1748`，`frames_enqueued=1747`，`frames_committed=1747`，`stream_frames_written=1747`，`frames_aborted=1`（尾部帧），`frames_rejected=0`，`frames_unconsumed=0`，`frames_with_camera=1747`；激光点 `16,795,469`（动态点 `8,376`）、视觉块 `40,776`（全部绑定持久 `SurfaceId`）、已绑定视觉点 `18,320`、射线 `80,886`（自由穿空射线 `3,062`）、前台退役通知 `412`（送达 `411`、退出挂起 `1`、去重表面 `235`）、账本退役事件 `571`（去重表面 `228`）、退役视觉点 `1,084`；`calibration_revision=1`，`worker_failed=false`，`flush_ok=true`，`summary_ok=true`，`in_progress=false`；生命周期计数 `keyframes=267, candidate=1011, active=76, verified=2047, disputed=8, archived=91`。

两次回放均有 1,751 个完整同步窗口，合计各 35,022 个窗口内 IMU 样本。两份里程计录包重新导出的四个 TUM 文件与归档逐字节一致。`metrics.json` 中 `hook=1` 的 LIO 和 VIO 评分时刻 `scoring_as_of_ns` 分别为 `1797258975637521476`、`1797258976000388970`。`hook=0` 只有轨迹和运行材料，表中误差用同一标定复算。

流版本 `UMCOBS01 v2`，扫描号 `1–1747`，尾收据 `UEOF=1747`，无多余字节。1,582 帧有非零关键帧号，152 帧准入正几何。前台通知 `411 + 1 = 412`，与账本 571 次合计 983 次事件，两组表面去重并集 235 个。流内显式退役 ID 为 0，不能把事件总数当作序列化 ID 数。

### 3.2 四臂离线因果预测评测（`metrics.json`，默认容量 vs 限容对照）

默认离线 `max_surfaces=0`、`retain_radius_m=0`，两种位姿均保留 1,582 个关键帧。四臂均为 `frames_evaluated=1742`（`frames_ingested=1747`，`official_scorable=true`，`diagnostic_mode=false`，`ref_pose_disabled_reason=null`）：

| 位姿分支 / 表面状态子集 | LiDAR 匹配率 (`matched/16,741,221`) | LiDAR MAE / RMSE (m) | LiDAR NIS | 视觉匹配率 (`matched/total`) | 块 RMSE 均值 / 全像素 RMSE | 视觉 ZNCC / NIS | 跨体素重关联率 | 联合预测损失 `E` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `online_pose / verified_or_active` | `93.28%` (`15,616,266`) | `0.0156 / 0.0305` | `0.3051` | `93.69%` (`399,174 / 426,062`) | `26.888 / 41.869` | `0.3064 / 12.890` | `10.67%` (`45,475`) | **`2.0841`** |
| `online_pose / verified_only` | `92.12%` (`15,421,877`) | `0.0155 / 0.0302` | `0.2934` | `93.66%` (`396,713 / 423,563`) | `26.930 / 41.896` | `0.3047 / 12.907` | `10.62%` (`44,997`) | **`2.3568`** |
| `ref_pose / verified_or_active` | `77.62%` (`12,995,219`) | `0.0407 / 0.0556` | `0.8522` | `93.54%` (`387,952 / 414,758`) | `27.120 / 42.415` | `0.2885 / 13.228` | `19.28%` (`79,954`) | **`6.2717`** |
| `ref_pose / verified_only` | `76.02%` (`12,726,481`) | `0.0408 / 0.0556` | `0.8346` | `93.61%` (`385,713 / 412,054`) | `27.101 / 42.404` | `0.2885 / 13.222` | `19.18%` (`79,027`) | **`6.6404`** |

- **C++ `eval_surface_prediction` 限容对照（`--max-surfaces 6000 --retain-radius-m 30`，`keyframes=267`）**：
  `online_pose/verified_or_active` `E=2.0841`（`vis_match=399,166`），`online_pose/verified_only` `E=2.3568`（`vis_match=396,705`），`ref_pose/verified_or_active` `E=6.2706`（`vis_match=388,088`），`ref_pose/verified_only` `E=6.6395`（`vis_match=385,684`），该序列的联合损失变化小于 0.002，视觉探针集合与匹配数发生变化。

### 3.3 几何与因果性复算

- **激光**。静态点按 `p_W = T_W_I p_I` 投影，取同体素、同槽位、状态允许且有效未分裂的历史平面。残差 `r = nᵀ(p_W − c)`，方差 `0.03² + max(10⁻⁶, nᵀΣ_W n)`，单位为平方米。匹配要求点面距离不超过 0.5 m。全流点坐标重算最大偏差 `6.74×10⁻¹³ m`，动态点不参加留出评分。
- **视觉**。由 `T_C_I = T_C_W T_W_I` 反推固定外参，参考臂用 `T_C_I (T_W_I_ref)⁻¹`。对去畸变图做 2×2 均值，下采样主点为 `(c − 0.5)/2`。历史块各像素沿针孔射线与历史平面相交，再投到目标图做双线性采样。光度残差为 `I_t − [(a_t/a_r)(I_r − b_r) + b_t]`，目标曝光取 VIO 前冻结值，历史块用提交时后验。1,746 个有块帧的先验、后验均不同。全流重投影最大分量误差 `1.91×10⁻¹² px`，2,609,664 个同图灰度采样的 RMSE 为 `3.5161×10⁻⁶`。每帧至多 256 个视觉探针，方差为 `6² + σ_ref²`。表中匹配指能完整采样，ZNCC 只作统计。两列 RMSE 的单位均为灰度值。
- **自由射线**。80,886 条中 77,824 条命中射线均落在编码体素。用 LIO 轨迹及流内静态局部点重建主图，对 3,062 条自由射线分别按入图前、入图后和导出时 VIO 位姿复核，三次均为 **3,062/3,062**。独立求取射线与平面交点并核对体素边界，结果与 DDA 一致。TUM 位姿有舍入，复建只覆盖流中保留的候选。
- **实际扣权**。有限交段须覆盖平面交距，入射余弦绝对值至少 0.20，交距大于 0.30 m，距命中端点的余量大于 0.25 m。VIO 后验重建会改变分桶和平面，在线臂 3,062 个候选中通过 3,007 个，拦下 55 个。参考臂重新遍历体素，一条射线可关联多个表面，7,176 个候选中通过 7,168 个。独立探针在两臂实测格外误扣均为 0。通过数包含占用已饱和的更新，区别于净减次数和按同戳去重的穿空轮次。
- **联合损失**。匹配的激光点和视觉块分别以残差平方、块均方误差除以各自方差得到 NIS。每个匹配探针取 `min(NIS, 25)`，未匹配记 25，总和除以两类探针总数。表中 NIS 为匹配项的未截断均值。自由射线更新后续地图，不单独计入损失。

## 4. 产物与源码溯源清单

- **Git 溯源（`run_manifest.json` 记录）**：`run_uuid=4e49d6ba-75e0-4bdc-88c9-90741f76b6b6`（`hook=1`）/ `1b33b231-7d11-46df-94a6-21d3d90d212c`（`hook=0`）；`git_worktree_diff_sha256=d6c889e1899656b42b1d851f7a7d9132c3d4bd0b74f8ed40b36abb84ca47414e`（`43 files changed, 13930 insertions(+), 61 deletions(-)`）。
- **核心归档摘要（`$PROJECT_DATA_ROOT/embodied-navigation/runs/unified-surface-observation/m3dgr_d01/`）**：
  - `observations.umcobs`（`1,521,311,971` B，`sha256: 9316eb3d2013eda3ffaaf2609a1f576906d199b4ba9051e9a29808a83b941552`）
  - `observations.umcobs.summary.json`（`1,361` B，`sha256: af0dcf68f576375f6caeff193336bd7ab429a3e4c9a4d61c4c8497c4ca8f50ab`）
  - `aft_mapped_to_init.tum`（`149,547` B，`sha256: f78df46e5d865ccf4f66e565e805c8123f69ccedaa14f4495ee057e70c0c25bf`）
  - `post_vio_odometry.tum`（`149,956` B，`sha256: 693c74ef1e6bff4c87ff13af1a7a40d4e504e1e7effc169ebb1b70f296108a10`）
  - `reference_imu_in_slam_world.tum`（`4,483,018` B，`sha256: 8b734d760a4fb211f118a703f0eb59ef2069181731c1f6a7569c0fd9a0366fcf`）
  - `metrics.json`（`13,546` B，`sha256: 455b7428152fb0ef11a3fb66432c47b781b7b328b8e410859815dfe425719b85`）
  - `frontend.frozen.yaml`（`3,214` B，`sha256: 291fa2cea7dc20c2c08fb714f9ed70f9a23d990ea9c624949ee9e179e8cc5854`）
  - `frontend.yaml`（`3,285` B，`sha256: 6828bf175abf856fd7eef1145c0f1545479500658da5c5bf188f7e57a890b64a`）
  - `run_manifest.json`（`1,920` B，`sha256: 46200218298e5a8c64c12f4e3c899bed685182fd0271aac3429e899b7098c0d0`）
  - `hook0/aft_mapped_to_init.tum`（`149,546` B，`sha256: a7a8d090247e8e09f832b852c1dc0af070d74816461a92ffe95426a36a1caa23`）
  - `hook0/post_vio_odometry.tum`（`149,953` B，`sha256: 08c22197c1ae996c99d4e25ddb062cbcf81d0ea1368893b2149dc38999739377`）
  - `hook0/frontend.frozen.yaml`（`3,215` B，`sha256: 91b15147553d4df8c0771a5a0f8f3235e262fcc31e90346a95fe341775bf4c18`）
  - `hook0/frontend.yaml`（`3,292` B，`sha256: 736cdb694fe4250bd0cb2432d4181eb2ad6a3acce1d4d9718b7c66c294aa3f11`）
  - `hook0/run_manifest.json`（`1,622` B，`sha256: c4059869fbe906506fa583361a8cc9e3e42ef3fc127da9b1f8ce9e4d3d47992f`）
  - `camera.yaml`（`301` B，`sha256: 66ad315dec7a1eddae8428c74a060c395f94d78b32908b17476c92874da02a59`）
  - `qos.yaml`（`313` B，`sha256: 2e394aa4d76d7445da95b7e57b4e7d2ac23deaa1350e15b0d8774b46ed467771`）
  - `transport.xml`（`674` B，`sha256: 8db49bbee6c869abb32bc727fef742ae1dfdcf6df40002b31837d39aaadc49b3`）

两份清单的 8 项与 6 项均按字节数和 SHA-256 复核，也与原回放文件逐字节一致。两组的 `camera.yaml`、`qos.yaml`、`transport.xml` 内容相同，上表各列一次。`frontend.frozen.yaml` 保存实跑配置，`frontend.yaml` 已改为归档位置，摘要的 `stream_path` 仍指向原回放位置。请用独立目录复算。`metrics.json` 和参考 TUM 是评分产物，未计入原运行清单。

**工作树边界。** 回放记录的 `git_head`、`git_base_commit` 都是 `3f4555a460c19cfde0eb43e1091c7c7c92b8c243`，`git_dirty=true`。按当时的暂存状态和工作树内容重建 `git status --porcelain`、分隔符 `\n--DIFF--\n` 和 `git diff HEAD` 的字节串，得到上面的 `d6c889…`。其中四个当时未跟踪的文件仅记录路径，分别是 `unified_free_ray_validation.hpp`、`unified_observation_hook_finalize.cpp`、`test_unified_observation_hook_support.hpp`、`test_unified_surface_observation_guards.cpp`。该摘要不能证明这四个文件当时的内容。

本轮核查的代码与测试差分共 41 文件（`+13,774 / −60`），包含上述四个文件及本轮修复。下列命令在仓库根目录得到 `df7e32690e6c91029ab3d7497a4ea5065ea7094b23bf5fa5a5da40585f66786a`。文档与完整差分另存数据卷 `runs/unified-surface-observation/round4-CI79XoFv/manifest.json` 所指的验收材料。

```bash
git diff --binary 3f4555a -- src scripts/eval_unified_surface_observations.py tests/unit ':(exclude)**/README.md' | sha256sum
```

## 5. 复算与门禁（2026-12-14）

GT 共 52,134 行，SHA-256 为 `008ea2ab5427f6e466dbed2f37599fc346556caa649b2b79efdca3a0f0c88311`。独立 Dynamic02 标定文件的 SHA-256 为 `f192eabf152c8fbaa0a23a58a8332d682a749d26015b0eee224a67122285c2b8`。在仓库根目录运行下列命令，`UMC_BUILD_DIR` 与 `FRONTEND_BUILD_DIR` 分别指向已配置的核心构建目录和 Colcon 下的 `build/live_frontend_core`。前端复建使用已加载 ROS 2 Jazzy 和项目消息依赖的 Colcon 工作区，选择 `live_frontend_core live_frontend_ros`，启用 `BUILD_TESTING=ON` 和 `Release`。

```bash
cmake --build "$UMC_BUILD_DIR" -j4
ctest --test-dir "$UMC_BUILD_DIR" --output-on-failure
ctest --test-dir "$FRONTEND_BUILD_DIR" --output-on-failure
data="$PROJECT_DATA_ROOT/embodied-navigation"
runs="$data/runs/unified-surface-observation"
dest=$(mktemp -d "$runs/check-XXXXXXXX")
PYTHONPATH=src python3 -B scripts/eval_unified_surface_observations.py \
  --run-dir "$runs/m3dgr_d01" --gt-tum "$data/cache/slam_baselines/M3DGR_Dynamic01/gt.tum" \
  --calib-json "$data/runs/20261213-verified-map-e2e-validation/m3dgr_cross_calib/dynamic02_vrpn_calib.json" \
  --umc-build-dir "$UMC_BUILD_DIR" --out "$dest/metrics.json" --scoring-as-of-ns 1797258975637521476
```

复算的 `predictions` 四臂全字段相同，参考 TUM 逐字节相同。整份评分 JSON 仅两处差异，分别是 `alignment.out_ref_tum` 的新输出位置，以及上述命令把两条轨迹的评分时刻都固定为 LIO 时刻。原 VIO 时刻另见第 3 节。限容对照直接调用 `eval_surface_prediction --stream FILE --filter MODE --max-surfaces 6000 --retain-radius-m 30`，参考臂另传 `--ref-tum FILE`，四个输出均与修复前的对照逐字节相同。

**验证范围。** 本轮对 Wave 3 原流、里程计录包、轨迹和评分进行复核，未用终审源码重新采集或重跑整包前端。故障注入只在空载进程中执行。未开展 Isaac 在线物理闭环、真机验证或其他序列泛化评测。`m3dgr_d01_pre_fix_baseline` 保持原状。

### 5.1 测试结果

以 `3f4555a` 的独立本地克隆作对照。在另一份 `core.autocrlf=false` 克隆中应用受审差分，改动文件均为 LF，代码与测试摘要与第 4 节一致。全量测试后仅收尾文档与收据。

| 门禁 | 结果 |
| --- | --- |
| GCC 13.3、CMake 3.28.3、Release | `unified_map_core` 重建，CTest 2/2 通过 |
| ROS 2 Jazzy、Colcon | `live_frontend_core` 和 `live_frontend_ros` 两包构建成功，前端 CTest 1/1 通过，覆盖 13 个场景 |
| Python 3.12.3 定向测试 | 表面观测 31/31，架构守护 7/7 |
| Python 3.12.3 全量单测 | 基线 1,731 条，1,721 通过。终审 1,762 条，1,752 通过。两者均为 7 跳过、3 项缺 `torch` 导入错误、0 断言失败，名单相同 |
| Python 3.12.3 回归 | 两者均 94 条，91 通过、3 跳过、0 失败 |
| `vision-tools` Python 3.11.17、PyTorch 2.8.0+cu128 | `test_proprio_*.py` 共 29 条，28 通过、1 跳过，覆盖系统解释器报错的三项 |

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m compileall -q src scripts tests
python3 -B -m unittest -v tests.unit.test_architecture_guards tests.unit.test_unified_surface_observation
taskset -c 2,3,7 python3 -B -m unittest discover -v -s tests/regression
taskset -c 2,3,7 python3 -B -m unittest discover -v -s tests/unit
"$PROJECT_DATA_ROOT/embodied-navigation/envs/vision-tools/bin/python" -B -m unittest discover -v -s tests/unit -p 'test_proprio_*.py'
```

- 前两次全量运行中，`test_occlusion_comparison_dda_causal_prefix_and_hole_unknown` 的 `mesh_first_hit` 延迟 P95 曾达 56.50、53.49 ms，超过 50 ms。固定处理器核心后单独复测两次和最终全量均通过。保留原阈值，后续服务器复测需关注负载波动。
- 系统 Python 的三个导入错误均在 `test_proprio_joint_ekf`，分别是 `test_go2_r_foot_broadcast_b4_safe`、`test_joint_6d_matches_fk_ekf_velocity_and_cov_parity`、`test_sym_inv_low_variance_and_rodrigues_zero_grad`。系统单测命令因此返回 1。
- 缺张量库跳过 `test_fk_ekf_causality_reset_and_imu_fallback`、`test_fk_ekf_end_to_end_loss_descent`、`test_go2_torch_np_and_torque_parity`、`test_motion_loss_descent`、`test_v2_causal_invariance_and_monotonic_covariance`、`test_v2_three_stage_training_smoke`。两环境都跳过需冻结策略权重的 `test_frozen_policy_parity`。
- 回归缺 CPU USD 绑定，`FloorSessionRepair` 跳过 `test_all_floors_session_only_idempotent_and_source_unchanged`、`test_failed_authoring_rolls_back_session_and_restores_edit_target`、`test_hidden_tilted_degenerate_or_missing_floor_rejected_before_edits`。
- Colcon 提示依赖缓存缺 `local_setup.*`。独立旧 C++ 场景编译提示 12 处忽略 `ingest_keyframe` 返回值，保留该测试原文。运行时调用方检查准入结果。构建及执行通过。

### 5.2 仓库规则

- 诊断不改准入或退役决策。前台主动撤点属于挂钩行为，计数与回执只作观测。本轮新增判断均有错版流、旧底图用例或无支撑格反例。
- `git diff --name-only 3f4555a -- third_party/` 输出为空。按个人目录、外接卷和盘符模式用 `git grep` 检查非测试文件，项目自有文件命中 0 处。基线及当前 `third_party/` 均有 11 处历史命中，含一条旧补丁的本机挂载路径，按规则 9 未改。技能归档清单使用 `${HOME}` 表示用户目录。
- 新增及修改的注释、文档字符串按中文核验。20 个新增 C++ 文件最长 891 行，最大 57,452 字节。新增 Python 入口 77 行，最长 Python 脚本 289 行。`git diff --check`、架构守护和本轮新增的本地文档链接检查通过。

## 6. 第 4 轮签认

第 3 轮列明的 `P0-1`、`P1-4`、`P1-5`、`P1-10`、`P1-11`、`P1-13`、`P2-1`、`P2-4` 均已复核。`P2-9` 的任务登记与文档、`P2-10` 的容量对照分别见[任务板](../../docs/plan/TASKS.md)和第 3.2 节。两个本轮复现的问题已修复并回归。签认范围为第 4 节所列 Stage 1 工作树与 Wave 3 归档证据。

- **`deepseek-flash` 中文注释与架构防臃肿终检**：`PATROL_VERDICT: PASS`（`VIOLATIONS: 0`，`WORKTREE_MODIFIED: false`），确认全部新增/修改行均符合规则 11（中文注释/docstring）、文件体积/行数红线与零依赖/无环要求，已签认代码与测试差分摘要保持 `df7e32690e6c91029ab3d7497a4ea5065ea7094b23bf5fa5a5da40585f66786a` 不变。

P0: 0, P1: 0

VERDICT: APPROVE
