# TTA 研究交接

2026-12-01 · 研究归档与已完成阶段的复算索引。

## P4 双轨归档

**方向已废弃。** 本轮检验额外一次翻转推理能否改善原图错误排序。实际分割输入为 BDD100K，包含 430 张开发图和 212 张留出图。米制深度采用 NYU 的 128 帧开发和 218 帧留出。两轨均完成冻结留出评测及 CPU 复算。

BDD100K 固定两视图相对单图熵，以及 NYU 同预算显式分歧的主增益区间均跨零。本轮结果、复算方法及历史设计在归档中保留。[P4 主表与复算入口](P4/README.md) · [BDD100K 输入验收](P4/seg_bdd/inputs.md) · [历史双轨设计](doc/下一轮双轨实验细则.md) · [历史设计 PDF](doc/下一轮双轨实验细则.pdf)

## 历史验收与设计归档

人类交接报告汇总了 P1–P3 的研究经过、CUB 两轮实验的设计与结果，以及 RX 9060 XT 全量复跑。[阶段验收 PDF](tta_project_handoff/细粒度TTA阶段验收与研究进展.pdf) · [可编辑原稿](tta_project_handoff/细粒度TTA阶段验收与研究进展.md) · [P3 历史交接](tta_project_handoff/P3交接报告.md)

**CUB 细粒度 TTA 已完成原始三窗复算。** 96 对图按 76 个物种做五折留出。原始三窗均值的恢复 MAE 为 0.027680。经验校准加入冠／翼题型后，MAE 差为 +0.000298，物种整簇配对 95% 区间为 [−0.000055, +0.000743]。这是对归档三种异质窗的回顾性比较。冠、翼题分别只有 3、43 对至少有两个旧窗同时包含 A/B 所问关键点。[实验报告](P3/part_margin_calibration/report.md) · [复算入口](P3/part_margin_calibration/README.md)

**AMD 同部位三窗已完成。** C001/C002 通过旧窗排序核验，并在 RX 9060 XT 上重算 96 对的原图和两套三窗。冻结外折 1 的 18 对、15 个物种上，同部位三窗原始均值的恢复 MAE 从 0.027196 升至 0.032930，配对差的 95% 区间为 [+0.001132, +0.011512]。属性严格选对从 16/36 升至 19/36，区间跨零。两题合用的视觉前向数由每图 3 次变为 6 次。[确认报告](P3/part_margin_calibration/report.md#amd-同部位三窗确认) · [GPU 验收](P3/part_margin_calibration/gpu.md)

本轮 CUB 验收保留异质三窗均值作为分差恢复基线。已结项的设计和打印版仍在冻结协议引用的原路径，便于追查原始输入、设备核验与当时的决策。[CUB 历史设计](doc/细粒度TTA实验交接.md) · [历史设计 PDF](doc/细粒度TTA实验交接.pdf)

早期研究曾比较三维资产多视角奖励和按任务选择增强的不同思路。原模型分差、人工偏好、米制深度与分割标注分别是相应研究的评价参照。[三维资产立项备忘](doc/archive/TTA.md) · [P1–P4 研究框架](doc/TTA%20idea.md) · [跨任务背景](doc/TTA跨任务实验.md) · [细粒度建模文献调研](doc/TTA细粒度建模文献调研.md)

在此前的 HPS v2.1 平移分差恢复中，从 TransDiff 借用了「先校准各变换的分数偏移，再聚合候选分数的支持度」这一思路。实验用 256 对开发图校准，在 88 对独立提示词图上隐藏原图分差。四个 3% 平移视图的组合在各方法间完全匹配，每对枚举 70 种组合，统计以图对为单位。

经验偏移相对匹配高斯的恢复 MAE 差为 **+0.0000133**，配对 95% 区间 **[−0.0000334, +0.0000594]**。网格步长减半后，微小的 MAE 差异反转。人工偏好严格选对率点估计为单次原图 **69.32%**、四视图原始均值 **68.20%**、经验偏移 **67.22%**。结果适用于普通平移和全局偏移校准，尚待检验的条件包括受损输入与按场景校准。[HPS 实验报告](P3/hps_margin_recovery/report.md) · [冻结协议](P3/hps_margin_recovery/protocol.md)

## 其他已完成的先导

| 实验 | 已核对的结果 |
| --- | --- |
| Middlebury 单目米制深度 | 27 个布景、17 个场景簇，同一视角固定照明改变曝光时长。短曝光减参考曝光的 TTA 收益差为 +0.01418 m²，95% 区间跨零，去掉贡献最大的布景后接近零。按整图亮度关闭 TTA 节省推理，留出误差点估计高于全开启和全关闭。[深度报告](P3/depth_exposure/report.md) |
| LLRGBD-real 语义分割 | LISU 在 100 对低照度和正常照度图上，翻转的 mIoU 增益分别为 +0.42 和 +0.78 个百分点，Gamma 提亮分别为 −3.22 和 −4.24。低照度图中，翻转分歧处的原图错误率为 57.7%，一致处为 20.9%。该验证集也用于作者选择权重，公开归档缺少房间 ID。[分割报告](P3/segmentation_lighting/report.md) |
| NYU 模拟阴影深度 | 95 个开发场景、3,935 个近等深点位。固定几何、互换明暗条带后，预测落差平均改变 22.43 mm（同亮度均匀调暗对照 1.25 mm）；Gamma TTA 在条带下的额外收益为 −0.395 mm（95% 区间 [−0.790, +0.022]），未支持“提亮主要通过消除阴影假落差改善深度”的解释。[阴影报告](P3/depth_shadow_cue/report.md) · [协议](P3/depth_shadow_cue/protocol.md) |

LLRGBD-real 的配对文件已核验，发布的 8 位深度图尚缺可核实的米制比例。Skoltech3D 已核验一个视角的多灯光图和对齐的结构光参考深度。[数据核验记录](P3/depth_exposure/report.md#独立光照数据的接入核验)

## Git 状态与复算

- CUB 实验使用 `codex/part-margin-calibration`，包含五折离线结果、AMD 先导验收、全量评分和物种留出确认。原始 JPEG、模型与依赖存入 Git 忽略的 `runtime/`。
- `codex/hps-margin-recovery` 分支（`5108913` 冻结协议、`4da0886` 代码/结果/报告）已快进合并入 `main`，`P3/hps_margin_recovery/` 现位于主分支。
- 本轮归档的深度曝光（`P3/depth_exposure/`）、语义分割（`P3/segmentation_lighting/`）、模拟阴影深度（`P3/depth_shadow_cue/`）、`P3/score_gpu.py` 延迟导入修复、更新后的研究文档（`doc/`、`README.md`、`P3/README.md`）以及本文均已合入 `main`。
- 模拟阴影实验由 `d54b4c5` 合入；95 个场景、760 次前向在 Asus RTX 4090 上完成，逐点结果与场景级区间已归档。原始预测缓存留在 `/home/data/users/shenc/tta_shadow_cue_v1/`。
- HPS 两份结果文件已通过重复运行的逐字节比对；深度汇总与留出决策、分割汇总、模拟阴影逐点表均可通过归档数据在 CPU 上离线复算。原始归档及权重放在各自被 Git 忽略的 `runtime/` 目录。

从主仓库根目录执行以下离线复算命令：

```bash
python -B P3/depth_exposure/run.py analyze
python -B P3/segmentation_lighting/run.py analyze
python -B P3/hps_margin_recovery/run.py --out P3/hps_margin_recovery/runtime/recompute
python -B P3/part_margin_calibration/run.py --out P3/part_margin_calibration/runtime/recompute
python -B P3/part_margin_calibration/compare_views.py --input P3/part_margin_calibration/results/gpu_full --out P3/part_margin_calibration/runtime/same_part_recompute
python -B P3/depth_shadow_cue/verify.py  # 会重画 P3/depth_shadow_cue/intervals.png
```
