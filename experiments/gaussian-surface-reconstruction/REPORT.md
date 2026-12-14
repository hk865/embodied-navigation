# 各向异性高斯表面重建与语义融合 · 第 1 轮终审

2026-12-15。`exp/gaussian-surface-reconstruction` 基于 `exp/unified-surface-observation @ 7e4bc58`。本次签认针对暂存改动。未提交、合并或推送。运行根为 `$PROJECT_DATA_ROOT/embodied-navigation/runs/gaussian-surface-reconstruction/`，正式结果在 `m3dgr_d01/`，验证记录在 `signoff-20261215/`。

## 1. 结论与修复

- **20 步局部优化改善了真实留出图像**。在线位姿下，`GaussianInit0 → GaussianOpt20` 的 PSNR 从 15.655 升至 16.579 dB，SSIM 从 0.57525 升至 0.58077，点面 MAE 从 14.898 降至 14.880 mm。按参考位姿重算也有图像增益。
- **120 步的权衡**。两条真实分支中，`OfflineGlobal2DGS` 的 PSNR 最高，SSIM 均低于 20 步，点面 MAE 均较高。六档在同一分支内高斯数和表大小相同。两种优化的步数、视角抽样、参数范围和学习率策略同时变化。
- **外部 2DGS 边界**。本机评测环境未安装外部 CUDA `2d-gaussian-splatting` 仓库。`TwoDGSComparisonRunner` 仅执行 `planned_dry_run`，独立合成 COLMAP 数据束只用来核验协议与导出。未执行外部训练，没有外部分数或显存实测。离线对照由同输入 120 步 `OfflineGlobal2DGS` 提供。
- 原交错切分在渲染第 141 帧前已训练到 156 帧，原始评分作废。旧目录完整保留于 `signoff-20261215/m3dgr_d01-original/`。修正后拒收帧会中止评测，留出及未选帧不参与训练、类别推断或重访标记。禁入图的激光点不参与训练深度和法向。
- 修正了优化分段重启先验、前向提前截断、近裁剪与偏轴漏检、同像素更近点沿用后层法向、单视角预算除零、语义超过 8 类的越界风险，以及六档公共掩码漏掉第 1、5 步的问题。诊断只读保存中间状态。

## 2. 数学与评分约定

1. `Cluster10d::eigen_geometry` 分解加权中心二阶矩。升序谱记作 λ₀、λ₁、λ₂，最大与最小特征向量分别取 u 和 n，v = n × u。正交基 R = [u,v,n] 的行列式为 +1。初值 s₁、s₂ 分别取 √λ₂、√λ₁ 并限制在 [0.02, 0.40] m。ε 初值为 √λ₀，下限 0.001 m，上限 0.05·min(s₁,s₂)。每次更新重建正定协方差 Σ = R diag(s₁²,s₂²,ε²) Rᵀ。α 为占据对数几率的 sigmoid，限制在 [0.02, 0.98]。8×8 纹理由曝光归一化视觉块双线性反投影，再扩散填孔。
2. `SurfelDirect0` 取 2.5σ 椭圆内最近平面命中。软核在切平面求交，射线相机 z 分量为 1，交距 t 为相机深度。G = exp(−½[(u/s₁)²+(v/s₂)²])，保留 G ≥ 0.05。按 t 从近到远，aⱼ = αⱼGⱼ，wⱼ = Tⱼaⱼ，Tⱼ₊₁ = Tⱼ(1−aⱼ)，T₁ = 1。灰度、深度、语义均以 wⱼ 加权再除以 W = ∑wⱼ = 1−T末。深度命中要求 W ≥ 0.12。薄片厚度用于协方差，射线与二维椭盘相交。
3. `GaussianInit0` 只初始化。`GaussianOpt1/5/20` 是同一条 20 步轨迹的只读快照，仅更新重访覆盖的高斯。固定命中顺序内对归一化输出求导，若 hⱼ = ∂L/∂wⱼ，尾部伴随量初值为 0，逆序有 ∂L/∂aⱼ = Tⱼ(hⱼ−bⱼ₊₁)，bⱼ = aⱼhⱼ+(1−aⱼ)bⱼ₊₁。相机位姿固定，纹理接收光度梯度，α 同时接收光度和几何梯度，两个尺度、法向偏移和法向旋转仅接收几何梯度。每个高斯按命中数平均数据梯度，再加先验、相邻偏移和纹理四邻域平方差正则。α 信任域为初值 ±0.10。α、偏移、尺度先验系数为 2、0.5、0.5，平滑系数 0.04，纹理正则系数 0.0015。
4. 局部使用重访帧。全局对相同输入加采建图前缀，视角总预算 16，真实使用 8 次重访与 8 个前缀视角。全局启用法向双自由度、一致性与相邻法向平滑，法向目标来自初始表面关联。步长按 0.985 的步数次方衰减。光度、深度、法向权重为 1、0.8、0.5。纹理、α、尺度、偏移、法向的学习率依次为 0.9、0.0002、0.02、0.005、0.002。默认网格探针预算 512，另补最多 256 个深度点。
5. 留出主表在每视角六档最终命中的交集上统计，三组均为 `common_final_intersection`。PSNR 由聚合 MSE 计算。逐视角最小二乘曝光对齐的斜率限制在 [0.25, 4]，对齐参数仅用于评分。原始 PSNR 使用帧曝光先验。SSIM 使用 11×11 高斯窗，σ = 1.5，保留掩码质量至少 0.98 的中心。重访表在同一方法的前缀、仅入图和最终图共同掩码上比较，Δ 为最终减前缀，各方法分母可能不同。
6. 每隔 4 个静态激光点取 1 个，在椭圆足迹且点面距离 ≤0.25 m 的候选中取最小绝对距离。完整度报告命中比例，MAE、RMSE 只统计命中点。深度采用像素上最近的静态激光投影与渲染深度对照，覆盖率另列。图像覆盖统计该方法命中像素占全部像素的比例。
7. 表内存按每个高斯及索引键值合计 632 B 估算，未计哈希容器开销、底图、各档副本与缓冲。计时为单次实测。更新均摊 =（重访入账与重建耗时 + 优化耗时）/ 重访帧数，不含评测渲染、语义重放、重访标记与快照复制，不能解释为在线单帧延迟。

## 3. 真实 M3DGR_Dynamic01

观测流摘要记录观测 1,748 帧、中止 1 帧、实际写入 1,747 帧。独立顺序读取确认 1,747 帧，语义更新为 0。两分支的 `semantic.available=false`、`reason=stream_has_no_semantic_updates`。真实结果只覆盖这一个 180 帧窗口，灰度图 320×240。前 156 帧相机均有效，8 帧重访中只有第 144 帧允许激光入图。

- 窗口偏移区间 [0,180)，帧序号 `scan_seq` 从 1 开始。1–140 建图，141–148 重访，149–156 留出，157–180 不参与评分或训练。训练最晚 `1732437244392266496 ns`，留出最早 `1732437244492298240 ns`。将窗口截到 156 帧复跑，仅读帧数和耗时不同。
- `online_pose` 使用归档的 VIO 后位姿，留出图像只在评分阶段使用。`ref_pose` 对参考 TUM 线性插值平移、球面插值旋转，保持每帧 T_C_I = T_C_W · T_W_I，重编码表面与命中射线。自由射线未按参考坐标重关联，已丢弃。两臂差异包含位姿和负证据处理的影响。评测对象为给定位姿的留出视角重建，不声称预测未来位姿或完成独立外参标定。

### 3.1 在线位姿 `online_pose`

共 1,220 个高斯，表及索引项估算 771,040 B（0.7353 MiB）。前缀建表 5.578 ms，重访入账与重建 9.685 ms。共同命中 561,246 个像素，静态点抽样 18,475 个，稀疏深度 9,973 个像素。

台账共 121 个关键帧。候选、活跃、已验证、争议、归档表面依次为 576、81、1090、0、7。

| 方法 | PSNR / 原始 PSNR (dB) | SSIM | 图像覆盖 | 点面 MAE / RMSE (mm) | 完整度 | 深度 MAE / RMSE (mm) | 深度覆盖 | 优化总计 / 每步 (ms) | 更新均摊 (ms/帧) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SurfelDirect0` | 15.423 / 14.778 | 0.56769 | 98.45% | 14.689 / 28.855 | 95.82% | 447.287 / 1079.738 | 99.06% | 0.000 / 0.000 | 1.211 |
| `GaussianInit0` | 15.655 / 14.955 | 0.57525 | 94.43% | 14.898 / 29.132 | 95.55% | 457.095 / 910.344 | 95.75% | 0.000 / 0.000 | 1.211 |
| `GaussianOpt1` | 15.720 / 15.035 | 0.57639 | 94.43% | 14.902 / 29.137 | 95.55% | 456.656 / 909.968 | 95.76% | 5.029 / 5.029 | 1.839 |
| `GaussianOpt5` | 15.958 / 15.320 | 0.57915 | 94.42% | 14.889 / 29.116 | 95.56% | 455.126 / 907.771 | 95.77% | 12.854 / 2.571 | 2.817 |
| `GaussianOpt20` | 16.579 / 16.021 | 0.58077 | 94.38% | 14.880 / 29.068 | 95.55% | 451.808 / 902.031 | 95.66% | 41.518 / 2.076 | 6.400 |
| `OfflineGlobal2DGS` | 17.199 / 16.712 | 0.57270 | 92.35% | 15.369 / 29.423 | 95.35% | 427.607 / 877.153 | 94.15% | 606.143 / 5.051 | 76.979 |

| 方法 | 重访掩码像素 | PSNR 前→仅入图→后 (dB) | ΔPSNR | SSIM 前→仅入图→后 | ΔSSIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SurfelDirect0` | 601,875 | 15.413→15.348→15.348 | -0.066 | 0.55546→0.55182→0.55182 | -0.00364 |
| `GaussianInit0` | 573,895 | 15.556→15.665→15.665 | +0.109 | 0.56965→0.56980→0.56980 | +0.00015 |
| `GaussianOpt1` | 573,822 | 15.556→15.665→15.730 | +0.174 | 0.56965→0.56981→0.57097 | +0.00132 |
| `GaussianOpt5` | 573,546 | 15.558→15.666→15.968 | +0.410 | 0.56966→0.56982→0.57371 | +0.00405 |
| `GaussianOpt20` | 572,466 | 15.560→15.668→16.589 | +1.029 | 0.56967→0.56989→0.57510 | +0.00543 |
| `OfflineGlobal2DGS` | 557,241 | 15.561→15.673→17.218 | +1.657 | 0.57639→0.57693→0.57399 | -0.00240 |

### 3.2 参考位姿 `ref_pose`

共 1,395 个高斯，表及索引项估算 881,640 B（0.8408 MiB）。前缀建表 5.980 ms，重访入账与重建 10.459 ms。共同命中 568,661 个像素，静态点抽样 18,475 个，稀疏深度 9,973 个像素。

台账共 121 个关键帧。候选、活跃、已验证、争议、归档表面依次为 646、159、1214、0、0。

| 方法 | PSNR / 原始 PSNR (dB) | SSIM | 图像覆盖 | 点面 MAE / RMSE (mm) | 完整度 | 深度 MAE / RMSE (mm) | 深度覆盖 | 优化总计 / 每步 (ms) | 更新均摊 (ms/帧) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SurfelDirect0` | 15.425 / 14.859 | 0.55836 | 98.60% | 38.990 / 55.128 | 92.65% | 480.183 / 1052.206 | 99.15% | 0.000 / 0.000 | 1.307 |
| `GaussianInit0` | 15.475 / 14.985 | 0.56674 | 95.12% | 39.321 / 55.478 | 92.23% | 455.280 / 823.066 | 96.67% | 0.000 / 0.000 | 1.307 |
| `GaussianOpt1` | 15.523 / 15.045 | 0.56776 | 95.14% | 39.318 / 55.475 | 92.23% | 454.748 / 822.539 | 96.69% | 5.743 / 5.743 | 2.025 |
| `GaussianOpt5` | 15.703 / 15.262 | 0.57086 | 95.14% | 39.304 / 55.456 | 92.23% | 454.263 / 821.457 | 96.72% | 13.838 / 2.768 | 3.037 |
| `GaussianOpt20` | 16.228 / 15.838 | 0.57546 | 95.08% | 39.262 / 55.460 | 92.28% | 453.772 / 818.675 | 96.68% | 42.905 / 2.145 | 6.670 |
| `OfflineGlobal2DGS` | 16.996 / 16.577 | 0.56486 | 93.80% | 39.771 / 56.417 | 92.25% | 443.415 / 808.887 | 95.92% | 664.472 / 5.537 | 84.366 |

| 方法 | 重访掩码像素 | PSNR 前→仅入图→后 (dB) | ΔPSNR | SSIM 前→仅入图→后 | ΔSSIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SurfelDirect0` | 604,191 | 15.244→15.333→15.333 | +0.089 | 0.54323→0.55020→0.55020 | +0.00697 |
| `GaussianInit0` | 578,380 | 15.143→15.487→15.487 | +0.344 | 0.55942→0.56904→0.56904 | +0.00962 |
| `GaussianOpt1` | 578,333 | 15.143→15.487→15.536 | +0.392 | 0.55945→0.56908→0.57008 | +0.01063 |
| `GaussianOpt5` | 578,049 | 15.145→15.490→15.717 | +0.572 | 0.55959→0.56925→0.57326 | +0.01367 |
| `GaussianOpt20` | 577,068 | 15.152→15.498→16.247 | +1.095 | 0.56022→0.56999→0.57845 | +0.01823 |
| `OfflineGlobal2DGS` | 565,326 | 15.166→15.502→17.012 | +1.845 | 0.55834→0.56835→0.56625 | +0.00791 |

## 4. 合成多视角带语义基准

五面房间，0.5 m 体素，三类表面，160×120 灰度，焦距 150 像素。序号 1–3 建图、4–6 重访、7–9 留出。激光点切向和法向扰动分别为 ±0.6 mm 和 ±1.3 mm。前缀纹理使用 0.80·I+30，视觉块叠加 ±3 灰度扰动。每三次训练捕获有一次将邻类赋为最高概率。

### 4.1 六档结果

共 48 个高斯，表及索引项估算 30,336 B（0.0289 MiB）。前缀建表 0.663 ms，重访入账与重建 2.680 ms。共同命中 51,845 个像素，静态点抽样 1,989 个，稀疏深度 7,953 个像素。

| 方法 | PSNR / 原始 PSNR (dB) | SSIM | 图像覆盖 | 点面 MAE / RMSE (mm) | 完整度 | 深度 MAE / RMSE (mm) | 深度覆盖 | 优化总计 / 每步 (ms) | 更新均摊 (ms/帧) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SurfelDirect0` | 21.518 / 21.439 | 0.72943 | 97.44% | 1.442 / 6.185 | 98.39% | 4.727 / 7.201 | 98.32% | 0.000 / 0.000 | 0.893 |
| `GaussianInit0` | 25.003 / 23.999 | 0.86553 | 93.62% | 1.420 / 2.831 | 98.34% | 5.765 / 10.052 | 95.12% | 0.000 / 0.000 | 0.893 |
| `GaussianOpt1` | 25.089 / 24.071 | 0.86690 | 93.62% | 1.419 / 2.831 | 98.34% | 5.745 / 9.997 | 95.13% | 0.651 / 0.651 | 1.110 |
| `GaussianOpt5` | 25.397 / 24.334 | 0.87170 | 93.58% | 1.419 / 2.830 | 98.34% | 5.692 / 9.838 | 95.07% | 1.628 / 0.326 | 1.436 |
| `GaussianOpt20` | 26.220 / 25.104 | 0.88366 | 93.39% | 1.427 / 2.832 | 98.34% | 5.563 / 9.449 | 94.95% | 5.232 / 0.262 | 2.637 |
| `OfflineGlobal2DGS` | 27.269 / 26.313 | 0.89769 | 90.11% | 2.991 / 6.270 | 96.78% | 6.254 / 11.253 | 91.09% | 64.751 / 0.540 | 22.477 |

| 方法 | 重访掩码像素 | PSNR 前→仅入图→后 (dB) | ΔPSNR | SSIM 前→仅入图→后 | ΔSSIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SurfelDirect0` | 55,138 | 20.167→21.331→21.331 | +1.164 | 0.66407→0.71631→0.71631 | +0.05225 |
| `GaussianInit0` | 52,313 | 23.437→25.244→25.244 | +1.807 | 0.84052→0.86448→0.86448 | +0.02396 |
| `GaussianOpt1` | 52,312 | 23.437→25.245→25.324 | +1.887 | 0.84052→0.86448→0.86571 | +0.02520 |
| `GaussianOpt5` | 52,303 | 23.440→25.248→25.612 | +2.172 | 0.84062→0.86462→0.87020 | +0.02958 |
| `GaussianOpt20` | 52,235 | 23.450→25.261→26.420 | +2.970 | 0.84105→0.86515→0.88204 | +0.04100 |
| `OfflineGlobal2DGS` | 50,477 | 23.708→25.627→27.930 | +4.222 | 0.84512→0.86981→0.89957 | +0.05444 |

### 4.2 语义融合与像素投影

`verified_map.objects.semantic_posterior` 按捕获分组，在对数域累积独立似然。合成基准每次捕获每表面一个完整类别分布，β = 1。缺类似然下限 1e−12，剩余质量给未知类。逐表面后验与逐像素混合分开核对。像素统计仅覆盖有真值且深度命中的像素。

48 个有效表面共 230 个观测，单观测 Top-1 为 73.4783%，融合后六档均为 100%。Python 与 C++ 表面交叉熵分别为 0.00855512124 和 0.00855510586，C++ 减 Python 为 −1.53847e−8。48×3 个后验分量最大绝对偏差 1.97824e−8。逐类、Top-1 百分点、交叉熵容差分别为 1e−5、1e−4、1e−3，`consistent=true`。光度 MSE 由留出 PSNR 反算。

| 方法 | 有真值的命中像素 | 像素 Top-1 | 像素交叉熵 | 光度 MSE |
| --- | ---: | ---: | ---: | ---: |
| `SurfelDirect0` | 56,127 | 99.416% | 0.033356 | 458.450 |
| `GaussianInit0` | 53,925 | 98.552% | 0.041737 | 205.478 |
| `GaussianOpt1` | 53,924 | 98.559% | 0.041597 | 201.438 |
| `GaussianOpt5` | 53,902 | 98.573% | 0.040883 | 187.659 |
| `GaussianOpt20` | 53,791 | 98.641% | 0.037439 | 155.273 |
| `OfflineGlobal2DGS` | 51,906 | 99.089% | 0.033461 | 121.946 |

## 5. COLMAP 与外部 CUDA 2DGS

`CausalMemoryLedger` 和 `ImmutableObservation` 构造独立合成夹具，`export_colmap_dataset(copy_images=False)` 导出 4 相机、4 视图、48 点。核验 192 条双向索引，最大重投影误差 0.000615943 像素。没有图像副本。此夹具与真实序列、六档重建输出分别生成。

`TwoDGSComparisonRunner(backend="2dgs", iterations=7000).run(..., dry_run=True)` 只规划 `python3 train.py -s <colmap> -m <two_dgs_run> --iterations 7000 --depth_ratio 0`。`status=planned_dry_run`、`train_script_available=false`、`external_training_executed=false`，`two_dgs_run/` 为空。16 GB 是串行协议预算，`measured_peak_vram_gb=null`。本地 `OfflineGlobal2DGS` 只实现上述 120 步 CPU 批优化，不能作为外部 2DGS 训练结果。

## 6. 按字节复核的清单

`m3dgr_d01/` 共 7 个文件，合计 169,680 B。`metrics.json` 内嵌的 `cpp`、`colmap_dry_run` 与各自原件完全一致，`artifacts.files` 记录其余 6 项，`metrics.json` 自身单独计算。

| 产物 | 字节 | SHA-256 |
| --- | ---: | --- |
| `metrics.json` | 120,153 | `35ccdf567ce537615cd88b5d1dfd7af18a97582ec3df7d8aaa628cb251eebffc` |
| `reconstruction.json` | 38,388 | `f6117f0ac1ab6a5f277c417421ad42f1dec636c7d0b8680d55a33f7372ae8e75` |
| `colmap_dry_run.json` | 3,315 | `75ed4c1f915fd2a170149f7f01b52d3787695bc58f7dedf6e16c14b530b7680d` |
| `colmap/colmap_manifest.json` | 408 | `e526448355b85e2202f9ba823b463c5b27db2a2116d040f418fddbb499c0cedf` |
| `colmap/sparse/0/cameras.txt` | 334 | `12d367c44073ecf11c013ac1f5d669d7bfe508b557877cdd4256354b5063d577` |
| `colmap/sparse/0/images.txt` | 3,814 | `addef4574ff1b967db671b6b0dc4f32320576f4f883de288894f85fcc0505134` |
| `colmap/sparse/0/points3D.txt` | 3,268 | `fb0f2cc6bf7e568b36228f5c59af77feac4280587a6478ccf2ad3bdec4167860` |

`runs/unified-surface-observation/m3dgr_d01/` 只读。采集时的 `run_manifest.json` 记录 `3f4555a` 加未提交改动，`7e4bc58` 是本次审查的代码基线。清单中 8 个文件均通过核验，共 1,521,617,337 B。参考 TUM 和评测二进制单独核对，二进制在 `$UMC_BUILD_DIR`。

| 输入或程序 | 字节 | SHA-256 |
| --- | ---: | --- |
| `run_manifest.json` | 1,920 | `46200218298e5a8c64c12f4e3c899bed685182fd0271aac3429e899b7098c0d0` |
| `aft_mapped_to_init.tum` | 149,547 | `f78df46e5d865ccf4f66e565e805c8123f69ccedaa14f4495ee057e70c0c25bf` |
| `camera.yaml` | 301 | `66ad315dec7a1eddae8428c74a060c395f94d78b32908b17476c92874da02a59` |
| `frontend.frozen.yaml` | 3,214 | `291fa2cea7dc20c2c08fb714f9ed70f9a23d990ea9c624949ee9e179e8cc5854` |
| `observations.umcobs` | 1,521,311,971 | `9316eb3d2013eda3ffaaf2609a1f576906d199b4ba9051e9a29808a83b941552` |
| `observations.umcobs.summary.json` | 1,361 | `af0dcf68f576375f6caeff193336bd7ab429a3e4c9a4d61c4c8497c4ca8f50ab` |
| `post_vio_odometry.tum` | 149,956 | `693c74ef1e6bff4c87ff13af1a7a40d4e504e1e7effc169ebb1b70f296108a10` |
| `qos.yaml` | 313 | `2e394aa4d76d7445da95b7e57b4e7d2ac23deaa1350e15b0d8774b46ed467771` |
| `transport.xml` | 674 | `8db49bbee6c869abb32bc727fef742ae1dfdcf6df40002b31837d39aaadc49b3` |
| `reference_imu_in_slam_world.tum` | 4,483,018 | `8b734d760a4fb211f118a703f0eb59ef2069181731c1f6a7569c0fd9a0366fcf` |
| `eval_gaussian_reconstruction` | 524,760 | `f707409414b3f5e28de254e2604655bf79cd0280ed18f624802c216b6eb1892c` |

## 7. 复现与验收

GCC 13.3.0、CMake 3.28.3、系统 Python 3.12.3。该工作树缺少 `.env.local`，通过 `.env.example`、挂载点和原有收据定位 `PROJECT_DATA_ROOT`，用 `findmnt -T` 与 `df` 核实数据盘。复现时将 `PROJECT_DATA_ROOT` 和 `UMC_BUILD_DIR` 设为数据卷与独立构建目录。使用新的运行目录以保留原收据。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cmake -S src/embodied_navigation/localization_mapping/unified_map_core -B "$UMC_BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$UMC_BUILD_DIR" -j2
ctest --test-dir "$UMC_BUILD_DIR" --output-on-failure
runs="$PROJECT_DATA_ROOT/embodied-navigation/runs"
data="$runs/unified-surface-observation/m3dgr_d01"
out="$runs/gaussian-surface-reconstruction/$(date -u +%Y%m%dT%H%M%SZ)"
python3 -B scripts/eval_gaussian_surface_reconstruction.py \
  --build-dir "$UMC_BUILD_DIR" --run-dir "$data" --ref-tum "$data/reference_imu_in_slam_world.tum" \
  --pose-mode both --start-frame 0 --max-frames 180 --base-frames 140 \
  --heldout-views 8 --revisit-frames 8 --out-dir "$out"
python3 -B -X pycache_prefix="$UMC_BUILD_DIR/pycache" -m compileall -q src scripts tests
python3 -B -m unittest -v tests.unit.test_architecture_guards tests.unit.test_gaussian_surface_reconstruction
python3 -B -m unittest discover -v -s tests/unit
python3 -B -m unittest discover -v -s tests/regression
"$PROJECT_DATA_ROOT/embodied-navigation/envs/vision-tools/bin/python" -B -m unittest discover -s tests/unit -v -p 'test_proprio_*.py'
```

- `7e4bc58` 至暂存区的源代码和测试差分见 `signoff-20261215/audited-source.diff`，由 `git diff --cached --binary 7e4bc58 -- src 'scripts/*.py' tests` 导出，SHA-256 为 `36ba95b2c471e15e470743b05f035ebd1270b2060d24b156cbf5d818740efa93`。
- Release CTest 3/3 通过。高斯测试含七个参数的独立中心差分、正则手算、单视角预算、遮挡与尾层、偏轴、时间边界、拒收帧与语义容量。另以 `-fsanitize=address,undefined` 构建并通过高斯测试。真实 CLI 返回 0，本轮用时 9.067 s。
- 共用表面枚举、特征分解、重投影、参考轨迹解析与插值，前向与反传共享求交、纹理采样和透射递推。`unified_map_core` 仅需 C++17 和 Eigen3。`git grep` 对 ROS、PCL 和 OpenCV 的依赖声明、头文件与命名空间引用命中 0 项。核心单文件最大 891 行，最大 55,322 B。高斯 Python 入口 58 行，`scripts/` 最长 Python 脚本 289 行。
- `compileall` 退出 0。架构守护 **7/7**、高斯 Python 单测 **12/12**。检查暂存差分，未改 `third_party/`，新增源码注释与文档字符串为中文。报告及脚本说明仅引用相对路径或参数。
- 系统 Python 3.12.3、NumPy 1.26.4、SciPy 1.11.4 下，对照 `7e4bc58` 的独立 LF 导出和本次工作树。全量单测的临时目录分开放在内存文件系统。候选 1,774 条中 1,763 通过，基线 1,762 条中 1,751 通过。两边均有 1 失败、3 错误、7 跳过，名单完全相同。回归两边均为 94 条中 91 通过、3 跳过。没有放宽断言、修改时限或增加跳过。
- 唯一失败为 `test_occlusion_comparison_dda_causal_prefix_and_hole_unknown`。并行全量运行中候选与基线的 P95 依次为 61.041、64.783 ms，均超过 50 ms。原样单独重跑时均通过。
- 系统缺少 `torch` 的 3 个错误为 `test_go2_r_foot_broadcast_b4_safe`、`test_joint_6d_matches_fk_ekf_velocity_and_cov_parity`、`test_sym_inv_low_variance_and_rodrigues_zero_grad`。7 个跳过为 `test_fk_ekf_causality_reset_and_imu_fallback`、`test_fk_ekf_end_to_end_loss_descent`、`test_go2_torch_np_and_torque_parity`、`test_frozen_policy_parity`、`test_motion_loss_descent`、`test_v2_causal_invariance_and_monotonic_covariance`、`test_v2_three_stage_training_smoke`。在 `envs/vision-tools` 的 Python 3.11.17、PyTorch 2.8.0+cu128 下复跑本体套件，29/29 通过。
- 回归因 CPU USD 绑定缺失跳过 `test_all_floors_session_only_idempotent_and_source_unchanged`、`test_failed_authoring_rolls_back_session_and_restores_edit_target`、`test_hidden_tilted_degenerate_or_missing_floor_rejected_before_edits`。本轮没有执行 Isaac 在线物理闭环或全序列重建评分。
- `signoff-20261215/manifest.json` 记录最终差分、收据、复算和测试日志。原结果与新结果分目录留存。全量比对使用 `unit-ram.log` 和 `base-unit-ram.log`，回归使用 `regression.log` 和 `base-regression-ram.log`。

## 8. 首轮签认

批准本次暂存的 CPU 六档重建、真实窗口与合成语义验证结果，供后续集成审阅。外部 CUDA 2DGS 训练和真实语义分割仍待独立验证。

P0: 0, P1: 0

VERDICT: APPROVE
