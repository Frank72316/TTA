# 偏好排序

> **状态：`completed`** · 2026-11-30
> **原因**：在 ImageRewardDB 的固定图对上，增加 TTA 视图没有稳定超过单次原图；主比较区间跨零。
> **替代**：通用 TTA 不再推进；左右方位单列 [`spatial-relations`](../spatial-relations/README.md)。
> **保留**：P1/P2/P3 的评分、逐对结果、计时和 CPU 复算。

## 问题

多视图测试时增强能否改善生成图像对的人评偏好排序？研究单位是完整图对，参照是人对原图与原提示词的名次。

## 当前结论

**单次原图仍是最好的默认策略。** 在 256 对开发图上，每图 8 次相对 1 次的严格选对率点估计增加 **+0.635 个百分点**，95% 区间 **[−2.100, +3.322]**；延迟中位数从 **165 ms** 升到 **837 ms**。在 88 对独立提示词上，8 次相对原图变化 **−1.136 个百分点 [−3.409, 0.000]**；同一留出集用 CLIP 复测为 **−1.420 [−6.818, +3.693]**。400 对独立测试集上，所有 TTA 组合的点估计也都低于单次原图 **69.00%**。

## 证据

| 实验 | 结果 | 入口 |
|---|---|---|
| P1 亮度/提示词 | 共同亮度分量占交互平方和 83.24%；夜景提示词改变响应 | [P1](../../P1/README.md) · [分解](../../P1/decomposition/report.md) · [重配](../../P1/pairing/report.md) |
| P2 平移复验 | K=3 下平移既能纠错也会改错；净收益区间跨零 | [P2](../../P2/README.md) · [256 对](../../P2/translation/report.md) |
| P2 第三视图 | 400 对独立测试：省去第三视图的非劣效达标，但所有 TTA 点估计低于单图 | [第三视图](../../P2/third_view_value/report.md) |
| P3 预算主实验 | 8 次 +0.635 pp [−2.100, +3.322]；延迟 165→837 ms | [P3 报告](../../P3/report.md) |
| HPS 分差恢复 | 经验偏移 +0.0000133 [−0.0000334, +0.0000594]；网格减半反转 | [HPS 恢复](../../P3/hps_margin_recovery/report.md)（已废弃） |

完整实验索引：[P1](../../P1/README.md) · [P2](../../P2/README.md) · [P3](../../P3/README.md)。

## 未决问题

- 换第二个偏好评分器（ImageReward/PickScore）或人评盲测，是否改变结论；目前没有证据支持通用 TTA。
- 图像质量/失真图上的 TTA 是另一条线，见 [`image-quality`](../image-quality/README.md)。
- 左右方位是偏好任务里唯一的大正结果，但它是“改变证据”的裁图，不是通用多视图平均；见 [`spatial-relations`](../spatial-relations/README.md)。

## 下一步

不再投入通用平移/亮度/多视图预算。若继续偏好任务，只做预注册的**结构化干预**（裁图、方位、部位）并配独立样本。

## 复算

从仓库根目录运行：

```bash
python -B P3/analyze_study.py --runs P3/results --out P3/runtime/recompute/summary \
  --legacy-scores P2/translation/scores.csv
python -B P3/hps_margin_recovery/run.py --out P3/hps_margin_recovery/runtime/recompute
```
