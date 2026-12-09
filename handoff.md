# TTA 研究交接

2026-12-02 · 当前状态、方向入口与复算索引。

## 0. 怎么读

先读 [`AGENTS.md`](AGENTS.md) 和 [`doc/research-map.md`](doc/research-map.md)。研究方向在 [`directions/`](directions/README.md)；`P1-P4` 是冻结历史存储，**不是研究阶段**，不要移动。

## 1. 当前状态

| 方向 | 状态 | 当前答案 | 入口 |
|---|---|---|---|
| 偏好排序 | `completed` | 单图原图仍最好；通用 TTA 无稳定净收益 | [`preference-ranking`](directions/preference-ranking/README.md) |
| 细粒度 HPS | `retired` / `paused` | 题型条件空；同部位更差；颜色待验 | [`fine-grained-hps`](directions/fine-grained-hps/README.md) |
| 米制深度 | `active` | 细节削弱 MAE −8.97 mm；边界/反向有小正信号 | [`depth-metric`](directions/depth-metric/README.md) |
| 语义分割 | `retired` / `paused` | 主比较跨零；显式 TV 无贡献 | [`segmentation`](directions/segmentation/README.md) |
| 左右方位 | `paused` | 全图盲视；裁图+名词 52/64 vs 20/64 | [`spatial-relations`](directions/spatial-relations/README.md) |
| 空间线索 | `active` | 预设通道选择失败；色度削弱跨任务相反 | [`spatial-cues`](directions/spatial-cues/README.md) |
| 图像质量 | `completed` | 未跨库复现 | [`image-quality`](directions/image-quality/README.md) |

已废弃：[错误定位（P4 双轨）](directions/_retired/error-localization/README.md) · [HPS 分差恢复](directions/_retired/hps-margin-recovery/README.md)。

## 2. 最新结果（2026-12-10）

将同样强度的亮度细节干预放在超像素内部或轮廓，本次修改位置完全分离。215 个房间中，内部削弱相对轮廓削弱的深度优势为 1.73 mm [−1.32, 4.92]。探索性内部锐化相对原图少错 8.28 mm [5.85, 10.74]，相对轮廓锐化少错 8.71 mm [5.29, 12.13]。独立数据和模型输入强度匹配仍待验证。[实验报告](directions/depth-metric/experiments/superpixel_rim_core/report.md)

同一批 215 张 NYU 照片上，真实超像素的轮廓比错位分区更贴近真值边界。按整区亮度连贯度选位置削弱细节时，真实超像素相对原图少错 7.72 mm，相对错位分区的额外深度收益为 −1.95 mm [−4.17, +0.23]。同图分割预测相对原图的边界 F1 变化为 −0.014 个百分点 [−0.137, +0.108]。[实验报告](directions/depth-metric/experiments/superpixel_detail_filter/report.md)

**选择性削弱亮度细节的深度精度改善已在同库的另一批房间复现。** 原图与处理图各推理一次再平均，在首批 84 间少错 **8.97 mm [5.17, 12.74]**，在另 131 间少错 **8.15 mm [4.87, 11.35]**。后一批单用处理图，比原图少错 **15.33 mm [8.76, 21.79]**。跨数据集与跨模型有待验证。[首批报告](P3/depth_detail_accuracy/report.md) · [复验报告](directions/depth-metric/experiments/detail_scene_replication/report.md)

**空间线索：预设通道选择失败，色度削弱出现跨任务分裂。** 明暗边缘在两类真值位置都比色度突出，深度跳变处的优势大 **4.06 pp [2.30, 5.79]**；但“分割加强颜色、深度加强明暗”的跨任务差 **−0.440 [−1.053, +0.188]**。探索性观察：削弱色度再融合，分割类别边界 F1 **+0.210 pp [0.030, 0.397]**，深度边界 F1 **−0.731 pp [−1.073, −0.436]**。[报告](spatial_tta/cue_selectivity/report.md) · [方向](directions/spatial-cues/README.md)

**T 形交点：线索能猜前后，TTA 用不上。** 单凭轮廓终止猜前后 **71.54% [64.31, 78.47]**；把推测后侧做轻微失焦再融合，深度模型判对仍为 **220/235**，相对原图 MAE **+2.06 mm [−2.95, +8.60]**。[报告](spatial_tta/junction_ownership/report.md)

**图像质量细节位置：未跨库。** BRISQUE KADID 确认 +0.73 [0.00, +1.71]，TID 外测 **0.00（0/25 内容改判）**；PaQ-2-PiQ TID 噪声 +3.60 [+0.40, +7.60]，KADID 0.00。预设主比较未达到两库区间下界均大于零。[报告](quality_tta/distortion_cues/report.md) · [方向](directions/image-quality/README.md)

## 3. P4 双轨归档（`retired` 2026-12-01）

P4 检验“额外一次水平翻转推理能否改善原图错误排序”。实际分割用 BDD100K（430 开发/411 簇、212 留出/207 簇），深度用 NYU（128 开发/95 场景、218 留出/84 场景）。

- 分割主比较：单图熵 → 两视图原类支持度 **+0.00102 [−0.00025, +0.00224]**，跨零；显式 TV B→C **+0.00008**，2 步边界 **−0.00050 [−0.00078, −0.00022]**。
- 深度主比较：B→C **+0.00426 [−0.00123, +0.00999]**，跨零；S→C **+0.00877 [0.00388, 0.01355]**。
- 单图熵 AURC **0.08763** 优于所有拟合模型；深度单独 `|log d₀ − log dF|` 与学习式 C 几乎相同。
- 原计划 ACDC 406 张 val 没有运行；`P4/seg_acdc/` 只有验收/推理/评分代码与模型锁，没有真实 ACDC 结果。BDD 划分从官方 train 冻结，路线独立性未知。

按预注册门槛，方向废弃，不做第二分割架构和室外深度扩展。全部结果、逐图风险表、CPU 复算保留。[P4 归档](P4/README.md) · [错误定位方向](directions/_retired/error-localization/README.md)

## 4. 历史验收与设计归档

人类交接报告汇总了 P1–P3 的研究经过、CUB 两轮实验的设计与结果，以及 RX 9060 XT 全量复跑。[阶段验收 PDF](tta_project_handoff/细粒度TTA阶段验收与研究进展.pdf) · [可编辑原稿](tta_project_handoff/细粒度TTA阶段验收与研究进展.md) · [P3 历史交接](tta_project_handoff/P3交接报告.md)

**CUB 细粒度 TTA 已完成原始三窗复算。** 96 对图按 76 个物种做五折留出。原始三窗均值的恢复 MAE 为 0.027680。经验校准加入冠／翼题型后，MAE 差为 +0.000298，物种整簇配对 95% 区间为 [−0.000055, +0.000743]。这是对归档三种异质窗的回顾性比较。冠、翼题分别只有 3、43 对至少有两个旧窗同时包含 A/B 所问关键点。[实验报告](P3/part_margin_calibration/report.md) · [方向](directions/fine-grained-hps/README.md)

**AMD 同部位三窗已完成。** C001/C002 通过旧窗排序核验，并在 RX 9060 XT 上重算 96 对的原图和两套三窗。冻结外折 1 的 18 对、15 个物种上，同部位三窗原始均值的恢复 MAE 从 0.027196 升至 0.032930，配对差的 95% 区间为 [+0.001132, +0.011512]。属性严格选对从 16/36 升至 19/36，区间跨零。两题合用的视觉前向数由每图 3 次变为 6 次。[确认报告](P3/part_margin_calibration/report.md#amd-同部位三窗确认) · [GPU 验收](P3/part_margin_calibration/gpu.md)

本轮 CUB 验收保留异质三窗均值作为分差恢复基线。已结项的设计和打印版仍在冻结协议引用的原路径，便于追查原始输入、设备核验与当时的决策。[CUB 历史设计](doc/细粒度TTA实验交接.md) · [历史设计 PDF](doc/细粒度TTA实验交接.pdf)

早期研究曾比较三维资产多视角奖励和按任务选择增强的不同思路。原模型分差、人工偏好、米制深度与分割标注分别是相应研究的评价参照。[三维资产立项备忘](doc/archive/TTA.md) · [P1–P4 研究框架](doc/TTA%20idea.md) · [跨任务背景](doc/TTA跨任务实验.md) · [细粒度建模文献调研](doc/TTA细粒度建模文献调研.md)

在此前的 HPS v2.1 平移分差恢复中，从 TransDiff 借用了「先校准各变换的分数偏移，再聚合候选分数的支持度」这一思路。实验用 256 对开发图校准，在 88 对独立提示词图上隐藏原图分差。四个 3% 平移视图的组合在各方法间完全匹配，每对枚举 70 种组合，统计以图对为单位。

经验偏移相对匹配高斯的恢复 MAE 差为 **+0.0000133**，配对 95% 区间 **[−0.0000334, +0.0000594]**。网格步长减半后，微小的 MAE 差异反转。人工偏好严格选对率点估计为单次原图 **69.32%**、四视图原始均值 **68.20%**、经验偏移 **67.22%**。结果适用于普通平移和全局偏移校准，尚待检验的条件包括受损输入与按场景校准。[HPS 实验报告](P3/hps_margin_recovery/report.md) · [方向](directions/_retired/hps-margin-recovery/README.md)

## 5. 其他已完成的先导

| 实验 | 已核对的结果 |
|---|---|
| Middlebury 单目米制深度 | 27 个布景、17 个场景簇，同一视角固定照明改变曝光时长。短曝光减参考曝光的 TTA 收益差为 +0.01418 m²，95% 区间跨零，去掉贡献最大的布景后接近零。按整图亮度关闭 TTA 节省推理，留出误差点估计高于全开启和全关闭。[深度报告](P3/depth_exposure/report.md) |
| LLRGBD-real 语义分割 | LISU 在 100 对低照度和正常照度图上，翻转的 mIoU 增益分别为 +0.42 和 +0.78 个百分点，Gamma 提亮分别为 −3.22 和 −4.24。低照度图中，翻转分歧处的原图错误率为 57.7%，一致处为 20.9%。该验证集也用于作者选择权重，公开归档缺少房间 ID。[分割报告](P3/segmentation_lighting/report.md) |
| NYU 模拟阴影深度 | 95 个开发场景、3,935 个近等深点位。固定几何、互换明暗条带后，预测落差平均改变 22.43 mm（同亮度均匀调暗对照 1.25 mm）；Gamma TTA 在条带下的额外收益为 −0.395 mm（95% 区间 [−0.790, +0.022]），未支持“提亮主要通过消除阴影假落差改善深度”的解释。[阴影报告](P3/depth_shadow_cue/report.md) |
| NYU 细节削弱与绝对精度 | 84 个房间；MAE 635.06 → 626.09 mm，少错 8.97 mm [5.17, 12.74]，相对 1.41%；61/84 改善。[细节报告](P3/depth_detail_accuracy/report.md) |
| 空间线索选择性 | 84 个房间；明暗优势在深度跳变处大 4.06 pp；预设通道选择失败；色度削弱分割 +0.210 pp、深度 −0.731 pp（探索）。[线索报告](spatial_tta/cue_selectivity/report.md) |
| 图像质量细节位置 | 1,060 张人评图；BRISQUE KADID +0.73 [0.00, +1.71]，TID 0.00（0/25）；PaQ-2-PiQ TID +3.60，KADID 0.00；未跨库。[质量报告](quality_tta/distortion_cues/report.md) |

LLRGBD-real 的配对文件已核验，发布的 8 位深度图尚缺可核实的米制比例。Skoltech3D 已核验一个视角的多灯光图和对齐的结构光参考深度。[数据核验记录](P3/depth_exposure/report.md#独立光照数据的接入核验)

## 6. Git 状态与复算

- 结构合并前：`0e27411`（方向结构与交接）；更早：`e9a3f07`（细节削弱与绝对深度）、`660eb53`（P4 双轨归档）。
- 2026-12-02 结构调整：`458ae04` 建立 `directions/`，`64c0ce5` 补状态块，`0e27411` 更新交接；本轮把 `doc/` 合并为唯一全局文档目录。
- CUB 实验使用 `codex/part-margin-calibration`，包含五折离线结果、AMD 先导验收、全量评分和物种留出确认。原始 JPEG、模型与依赖存入 Git 忽略的 `runtime/`。
- `codex/hps-margin-recovery` 分支（`5108913` 冻结协议、`4da0886` 代码/结果/报告）已快进合并入 `main`。
- HPS 两份结果文件已通过重复运行的逐字节比对；深度汇总与留出决策、分割汇总、模拟阴影逐点表、细节削弱逐房间表均可通过归档数据在 CPU 上离线复算。原始归档及权重放在各自被 Git 忽略的 `runtime/` 目录。

从主仓库根目录执行以下离线复算命令：

```bash
python -B P3/depth_detail_accuracy/analyze.py
python -B P3/depth_pairing_scene_holdout/replay_cached.py --out /tmp/tta-depth-holdout
python -B P3/depth_exposure/run.py analyze
python -B P3/segmentation_lighting/run.py analyze
python -B P3/hps_margin_recovery/run.py --out P3/hps_margin_recovery/runtime/recompute
python -B P3/part_margin_calibration/run.py --out P3/part_margin_calibration/runtime/recompute
python -B P3/part_margin_calibration/compare_views.py --input P3/part_margin_calibration/results/gpu_full --out P3/part_margin_calibration/runtime/same_part_recompute
python -B P3/depth_shadow_cue/verify.py  # 会重画 P3/depth_shadow_cue/intervals.png
python -B spatial_tta/cue_selectivity/compare.py
python -B spatial_tta/junction_ownership/verify.py
cd quality_tta/distortion_cues && python -B analyze.py && python -B verify.py && cd ../..
python -B -m P4.seg_acdc.evaluate replay --out P4/seg_bdd/runtime/results
python -B -m P4.depth_nyu.evaluate replay --out P4/depth_nyu/runtime/results
```
