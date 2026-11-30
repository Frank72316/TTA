# TTA 研究交接

2026-11-30 · 当前接续入口。早期阶段见 [P3 交接报告](tta_project_handoff/P3交接报告.md)。

## 从这里接续

**CUB 细粒度 TTA 已完成原始三窗复算。** 96 对图按 76 个物种做五折留出。原始三窗均值的恢复 MAE 为 0.027680。经验校准加入冠／翼题型后，MAE 差为 +0.000298，物种整簇配对 95% 区间为 [−0.000055, +0.000743]。这是对归档三种异质窗的回顾性比较。冠、翼题分别只有 3、43 对至少有两个旧窗同时包含 A/B 所问关键点。[实验报告](P3/part_margin_calibration/report.md) · [复算入口](P3/part_margin_calibration/README.md)

**AMD 同部位三窗已完成。** C001/C002 通过旧窗排序核验，并在 RX 9060 XT 上重算 96 对的原图和两套三窗。冻结外折 1 的 18 对、15 个物种上，同部位三窗原始均值的恢复 MAE 从 0.027196 升至 0.032930，配对差的 95% 区间为 [+0.001132, +0.011512]。属性严格选对从 16/36 升至 19/36，区间跨零。两题合用的视觉前向数由每图 3 次变为 6 次。[确认报告](P3/part_margin_calibration/report.md#amd-同部位三窗确认) · [GPU 验收](P3/part_margin_calibration/gpu.md)

若按属性判断继续补采，先增加独立物种和可核验的部位证据，并将自动定位成本纳入预算。当前结果支持把异质三窗原始均值保留为恢复基线。跨任务错误定位和真实光照核验仍见本文末尾的待验证问题。

实验原始输入、设备验收与跨任务扩展路线见[设计交接](doc/细粒度TTA实验交接.md)与其[打印版](doc/细粒度TTA实验交接.pdf)。[文献调研](doc/TTA细粒度建模文献调研.md)保留 TransDiff 原文依据和可见性清点。

研究问题是同一种测试时增强（TTA）在什么场景下能改善任务表现，以及增强视图的预测分歧能否定位原图错误。分开记录两个目标。**恢复原图模型输出**用原图分数或预测作为参照，**改善任务表现**用人工偏好、深度真值或语义标注作为参照。统一理论叙事与跨任务优先级见 [doc/TTA跨任务实验.md](doc/TTA跨任务实验.md) 与 [doc/TTA idea.md](doc/TTA%20idea.md)。

在此前的 HPS v2.1 平移分差恢复中，从 TransDiff 借用了「先校准各变换的分数偏移，再聚合候选分数的支持度」这一思路。实验用 256 对开发图校准，在 88 对独立提示词图上隐藏原图分差。四个 3% 平移视图的组合在各方法间完全匹配，每对枚举 70 种组合，统计以图对为单位。

经验偏移相对匹配高斯的恢复 MAE 差为 **+0.0000133**，配对 95% 区间 **[−0.0000334, +0.0000594]**。网格步长减半后，微小的 MAE 差异反转。人工偏好严格选对率点估计为单次原图 **69.32%**、四视图原始均值 **68.20%**、经验偏移 **67.22%**。结果适用于普通平移和全局偏移校准，尚待检验的条件包括受损输入与按场景校准。[HPS 实验报告](P3/hps_margin_recovery/report.md) · [冻结协议](P3/hps_margin_recovery/protocol.md)

## 其他已完成的先导

| 实验 | 已核对的结果 |
| --- | --- |
| Middlebury 单目米制深度 | 27 个布景、17 个场景簇，同一视角固定照明改变曝光时长。短曝光减参考曝光的 TTA 收益差为 +0.01418 m²，95% 区间跨零，去掉贡献最大的布景后接近零。按整图亮度关闭 TTA 节省推理，留出误差点估计高于全开启和全关闭。[深度报告](P3/depth_exposure/report.md) |
| LLRGBD-real 语义分割 | LISU 在 100 对低照度和正常照度图上，翻转的 mIoU 增益分别为 +0.42 和 +0.78 个百分点，Gamma 提亮分别为 −3.22 和 −4.24。低照度图中，翻转分歧处的原图错误率为 57.7%，一致处为 20.9%。该验证集也用于作者选择权重，公开归档缺少房间 ID。[分割报告](P3/segmentation_lighting/report.md) |

跨任务备选包括 DSINE 法线估计、ImageNet-C 分类、BOP 物体位姿和 hloc 相机定位。LLRGBD-real 的配对文件已核验，发布的 8 位深度图尚缺可核实的米制比例。Skoltech3D 已核验一个视角的多灯光图和对齐的结构光参考深度。[跨任务实验笔记](doc/TTA跨任务实验.md) · [数据核验记录](P3/depth_exposure/report.md#独立光照数据的接入核验)

## Git 状态与复算

- CUB 实验使用 `codex/part-margin-calibration`，包含五折离线结果、AMD 先导验收、全量评分和物种留出确认。原始 JPEG、模型与依赖存入 Git 忽略的 `runtime/`。
- `codex/hps-margin-recovery` 分支（`5108913` 冻结协议、`4da0886` 代码/结果/报告）已快进合并入 `main`，`P3/hps_margin_recovery/` 现位于主分支。
- 本轮归档的深度曝光（`P3/depth_exposure/`）、语义分割（`P3/segmentation_lighting/`）、`P3/score_gpu.py` 延迟导入修复、更新后的研究文档（`doc/`、`README.md`、`P3/README.md`）以及本文均已合入 `main`。
- HPS 两份结果文件已通过重复运行的逐字节比对；深度汇总与留出决策、分割汇总均可通过归档数据在 CPU 上离线复算。原始归档及权重放在各自被 Git 忽略的 `runtime/` 目录。

从主仓库根目录执行以下离线复算命令：

```bash
python -B P3/depth_exposure/run.py analyze
python -B P3/segmentation_lighting/run.py analyze
python -B P3/hps_margin_recovery/run.py --out P3/hps_margin_recovery/runtime/recompute
python -B P3/part_margin_calibration/run.py --out P3/part_margin_calibration/runtime/recompute
python -B P3/part_margin_calibration/compare_views.py --input P3/part_margin_calibration/results/gpu_full --out P3/part_margin_calibration/runtime/same_part_recompute
```

## 待验证的问题

1. **分割错误定位独立复验（P0）**：优先复验「翻转分歧能否定位错误」。在按房间留出或独立数据（如 SegFormer + ACDC）上，比较原图置信度与翻转分歧的风险–覆盖曲线，并记录额外推理成本。当前逐图统计适合复算分歧与错误率，逐像素置信度曲线需要重新推理或缓存原图置信度和分歧掩码。
2. **深度 P4 聚合空间与真实光照配对（P0）**：一方面复用已对齐的深度多视图预测，补齐 `depth` / `log-depth` / `disparity` 跨聚合空间对照；另一方面用不同实际照明、同一相机视角和对齐米制深度（如 Skoltech3D 或独立实拍）做配对，分别估计原图误差、TTA 误差和收益差，分组前先核对图像亮度与采集设置。
3. **表面法线几何流形扩展（P1）**：用 DSINE 在 iBims-1 / NYUv2 / ScanNet 上验证单位球面 $S^2$ 群等变聚合（翻转恢复法线水平分量并传入对应相机内参），与深度形成正交几何对照，同时测试球面分歧对边界/平面错误的定位能力。
4. **HPS 校准恢复边界（P1）**：若继续 HPS 恢复，先冻结受损/对抗输入或可在推理前识别的条件分组，再在独立样本上匹配四视图预算，对照全局校准与场景条件校准，并分别报告恢复 MAE、原排序一致率和人工偏好准确率。
