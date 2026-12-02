# 细粒度 HPS

> **状态：`retired`** · 2026-11-30
> **原因**：按题型条件校准没有降低恢复 MAE；同部位三窗反而更差。颜色属性子线仍为 `paused`。
> **替代**：无；只有在新的独立物种/图像和预注册颜色准确率下才重启颜色子线。
> **保留**：CUB 96 对评分、裁窗几何、AMD 全量复跑和 CPU 复算。

## 问题

当题目只问鸟冠或翅膀颜色时，知道题型或把三扇窗都对准所问部位，能否更好地恢复 HPS 的整图分差，或更准确地判断颜色属性？

## 当前结论

**题型条件校准没有帮助，同部位裁窗更差。**

- 经验校准加入冠/翼题型后，折外恢复 MAE 差 **+0.000298**，物种整簇 95% 区间 **[−0.000055, +0.000743]**；网格步长减半后 **+0.000172 [−0.000205, +0.000628]**，仍跨零。
- 冻结外折 1 的 18 对/15 物种上，同部位三窗相对异质三窗的恢复 MAE 从 **0.027196 升到 0.032930**，差 **+0.005734 [+0.001132, +0.011512]**。
- 颜色属性严格选对从 **16/36 到 19/36**，差 **+8.33 pp [−6.67, +23.68]**，区间跨零，不能算确认。

## 证据

| 实验 | 结果 | 入口 |
|---|---|---|
| CUB 题型条件校准 | 96 对/76 物种，五折物种留出；主差跨零 | [实验报告](../../P3/part_margin_calibration/report.md) · [协议](../../P3/part_margin_calibration/protocol.md) |
| 同部位三窗确认 | AMD 全量重算；恢复 MAE 显著变差，颜色区间跨零 | [同部位协议](../../P3/part_margin_calibration/same_part_protocol.md) · [GPU 验收](../../P3/part_margin_calibration/gpu.md) |
| 部位窗 vs 交换窗 | 99/192 vs 95/192，+2.08 pp [−8.42, +13.16] | [P2 部位条件](../../P2/part_conditioned_tta/report.md) |
| 颜色词控制 | 有向分差交互 +0.003301 [+0.000659, +0.006429]，但二元选对率仍近 50% | [P2 颜色词](../../P2/part_color_word_control/report.md) |

完整实验索引：[P2](../../P2/README.md) · [P3](../../P3/README.md)。

## 未决问题

- 颜色属性在“部位清晰可辨”的新样本上是否可复现；需要独立物种/图像和预注册的颜色准确率。
- 自动部位定位的成本与误差；现有实验使用人工关键点，计时不含定位。
- 人类综合偏好与颜色属性是两件事；CUB 样本没有独立人评。

## 下一步

暂停题型条件校准和同部位分差恢复。只有拿到新物种/新图像、并预先冻结“颜色选对率”主指标时，才重启颜色子线。

## 复算

从仓库根目录运行：

```bash
python -B P3/part_margin_calibration/run.py \
  --out P3/part_margin_calibration/runtime/recompute
python -B P3/part_margin_calibration/compare_views.py \
  --input P3/part_margin_calibration/results/gpu_full \
  --out P3/part_margin_calibration/runtime/same_part_recompute
```
