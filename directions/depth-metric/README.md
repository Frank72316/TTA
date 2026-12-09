# 米制深度

> **状态：`active`** · 2026-12-10
> **原因**：细节削弱的双视图方案在两批互斥的 NYU 房间使 MAE 分别降低 8.97 和 8.15 mm，单用处理图的改善更大。跨数据集复验待完成。
> **替代**：不替代；通用翻转错误定位已拆到 [`_retired/error-localization`](../_retired/error-localization/README.md)。
> **保留**：所有深度预测缓存、逐图误差、场景级区间和 CPU 复算。

## 问题

第二次视图或测试时细节干预，什么时候能改善单目米制深度？分别看两个端点：

1. **绝对精度**：预测深度与真值的 MAE/RMSE/AbsRel。
2. **错误排序**：原图 AbsRel 的风险排序（AURC），以及第二视图的分歧是否有独立贡献。

## 当前结论

**细节削弱改善绝对精度；通用翻转不改善错误排序。**

- 原图 + “削弱方向杂乱细节”视图等权融合：MAE **635.06 → 626.09 mm**，少错 **8.97 mm [5.17, 12.74]**，相对 **1.41%**；61/84 房间改善。
- 同预算对照“削弱方向连贯处”相对原图少错 **1.94 mm [−0.31, +4.18]**。两种两次推理方案直接比较，削弱杂乱处少错 **7.04 mm [2.65, 11.47]**。
- 另 131 个房间的预设复验中，双视图比原图少错 **8.15 mm [4.87, 11.35]**。单用处理图比原图少错 **15.33 mm [8.76, 21.79]**，比双视图少错 **7.18 mm [3.88, 10.43]**。
- 反向平移配对：218 帧留出 **+0.001088 m² [+0.000390, +0.002255]**；但相对单次原图仍不稳定。
- P4 深度错误定位主比较 B→C **+0.00426 [−0.00123, +0.00999]**，跨零；S→C **+0.00877 [0.00388, 0.01355]**，2 步边界 B→C **+0.00466 [0.00071, 0.00892]**，边界是探索性正信号。
- 8 次预算 MSE 点估计 **−1.10%**，区间跨零；模拟阴影 Gamma、多曝光门控均为空/接近空；遮挡边界局部放大在 2005/06 未复现。

## 证据

| 实验 | 结果 | 入口 |
|---|---|---|
| 真实超像素选区对错位分区 | 215 间中，真实分区轮廓更贴近深度跳变，但区域内削弱细节的深度额外收益为 −1.95 mm [−4.17, +0.23] | [报告](experiments/superpixel_detail_filter/report.md) · [协议](experiments/superpixel_detail_filter/protocol.md) |
| 修改超像素内部或轮廓 | 215 间中，内部削弱比轮廓削弱少错 1.73 mm [−1.32, 4.92]。探索性内部锐化比轮廓锐化少错 8.71 mm [5.29, 12.13] | [报告](experiments/superpixel_rim_core/report.md) · [协议](experiments/superpixel_rim_core/protocol.md) |
| 细节削弱的跨房间复验 | 新 131 间中 93 间双视图改善，单用处理图的平均 MAE 最低 | [报告](experiments/detail_scene_replication/report.md) · [复算](experiments/detail_scene_replication/README.md) |
| 细节削弱与绝对精度 | MAE −8.97 mm [5.17, 12.74]；61/84 改善 | [报告](../../P3/depth_detail_accuracy/report.md) · [协议](../../P3/depth_detail_accuracy/protocol.md) |
| 反向平移配对（218 帧留出） | +0.001088 m² [+0.000390, +0.002255] | [报告](../../P3/depth_pairing_scene_holdout/report.md) |
| 反向平移开发集 | +0.001000 m² [+0.000703, +0.001363]；相对原图跨零 | [报告](../../P3/depth_translation_pairing/report.md) |
| P4 深度错误定位 | B→C +0.00426 [−0.00123, +0.00999]；边界 B→C +0.00466 [0.00071, 0.00892] | [P4 深度](../../P4/depth_nyu/report.md) |
| 遮挡边界局部放大 | 2014 远侧 +54.2 mm、近侧 −61.4 mm；2005/06 未复现 | [2014](../../P3/depth_occlusion_tta/report.md) · [2005/06](../../P3/depth_occlusion_context/report.md) |
| 低通/加性偏移归因 | 91.9% 来自每档均值平移；排序贡献 +1.27 mm 跨零 | [归因](../../P3/depth_jump_value_rank/report.md) |
| 多曝光 | 短曝光减参考 +0.01418 m² [−0.00768, +0.04740]；亮度门控留出更差 | [曝光](../../P3/depth_exposure/report.md) |
| 模拟阴影 | Gamma 额外收益 −0.395 mm [−0.790, +0.022] | [阴影](../../P3/depth_shadow_cue/report.md) |
| 聚合空间（探索） | O+G 调和 AbsRel 0.23420 vs 原图 0.23813；尚无 CI | [P4 深度](../../P4/depth_nyu/report.md) |

完整实验索引：[P3](../../P3/README.md) · [P4](../../P4/README.md)。

## 未决问题

- 两批房间都来自 NYU，模型均为 Depth Anything V2 Metric Indoor Small。新的传感器或深度模型能否受益仍待检验。
- 用**预测边界**（不是 GT）门控第二视图，能否保留边界收益而不损害全窗；需要新预注册和独立数据。
- O+G 调和的点估计最好，但没有区间；先用现有缓存做场景簇 bootstrap，跨零就放弃。
- 室外 KITTI / VKITTI2 尚未开始；不要在同一个 218 帧留出集上做“确认”。

## 下一步

1. 在另一套有米制真值的 RGB-D 数据上冻结“单用处理图对单用原图”的 MAE 主比较，同预算检验这项增益。
   超像素位置的候选干预为内部锐化，可在独立样本上匹配模型缩放后的实际扰动强度，并与轮廓锐化比较。
2. 在独立数据上预注册“边界感知第二视图”，全窗作非劣效。
3. 用现有缓存补 O/F/G × 算术/几何/调和的场景簇区间；只作为方法注记。

## 复算

从仓库根目录运行：

```bash
python -B P3/depth_detail_accuracy/analyze.py
python -B directions/depth-metric/experiments/detail_scene_replication/analyze.py
python -B P3/depth_pairing_scene_holdout/replay_cached.py --out /tmp/tta-depth-holdout
python -B P3/depth_exposure/run.py analyze
python -B -m P4.depth_nyu.evaluate replay --out P4/depth_nyu/runtime/results
```
