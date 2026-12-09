# 状态登记表

2026-12-02 · 唯一的状态来源。方向 README 的状态块必须与本表一致；改状态时同时改两处。

## 1. 状态定义

| 状态 | 含义 |
|---|---|
| `active` | 正在推进，下一实验已定义 |
| `paused` | 有信号或问题，但缺数据、算力或独立样本，暂不推进 |
| `completed` | 当前问题已答完（正或负），结果归档 |
| `retired` | 方向被证据否决，不再扩展 |
| `archived` | 历史阶段，仅保留复算与引用 |
| `superseded` | 被新方向或新方法替代 |

## 2. 方向

| 方向 | 状态 | 起始 | 核心问题 | 当前结论 | 入口 |
|---|---|---|---|---|---|
| 偏好排序 | `completed` | 2026-11-30 | TTA 能否改善人评偏好排序 | 单图原图仍最好；通用 TTA 无净收益 | [`directions/preference-ranking/`](../directions/preference-ranking/README.md) |
| 细粒度 HPS | `retired` / `paused` | 2026-11-30 | 题型/部位裁窗能否恢复全图分差或颜色属性 | 题型条件空；同部位更差；颜色待验 | [`directions/fine-grained-hps/`](../directions/fine-grained-hps/README.md) |
| 米制深度 | `active` | 2026-12-02 | 测试时细节干预能否改善米制深度 | 双视图在两批房间少错 8.97、8.15 mm，单用处理图在复验批少错 15.33 mm | [`directions/depth-metric/`](../directions/depth-metric/README.md) |
| 语义分割 | `retired` / `paused` | 2026-12-01 | 翻转能否定位原图错误 | 主比较跨零；显式 TV 无贡献；夜间/边界待验 | [`directions/segmentation/`](../directions/segmentation/README.md) |
| 左右方位 | `paused` | 2026-11-30 | 奖励模型能否判断左右；裁图能否修复 | 全图盲视；裁图+名词 52/64 vs 20/64 | [`directions/spatial-relations/`](../directions/spatial-relations/README.md) |
| 空间线索 | `active` | 2026-12-02 | 明暗/色度/T 交点对边界任务的选择性 | 预设通道选择失败；色度削弱分割/深度相反 | [`directions/spatial-cues/`](../directions/spatial-cues/README.md) |
| 图像质量 | `completed` | 2026-12-02 | 细节位置能否改善人评质量排序 | 未跨库复现 | [`directions/image-quality/`](../directions/image-quality/README.md) |
| 错误定位（双轨） | `retired` | 2026-12-01 | 第二次翻转能否改善 AURC | 两轨主比较跨零 | [`directions/_retired/error-localization/`](../directions/_retired/error-localization/README.md) |
| HPS 分差恢复 | `retired` | 2026-11-30 | 平移校准能否恢复原图分差 | 经验偏移无优势 | [`directions/_retired/hps-margin-recovery/`](../directions/_retired/hps-margin-recovery/README.md) |

表中 `retired` / `paused` 表示主方向 `retired`、子线 `paused`；方向 README 的状态块只写主状态。

## 3. 已废弃/已完成的实验级方向

| 实验 | 状态 | 日期 | 原因 | 替代/保留 |
|---|---|---|---|---|
| P4 双轨错误定位（BDD100K + NYU） | `retired` | 2026-12-01 | 分割 +0.00102 [−0.00025, +0.00224]；深度 B→C +0.00426 [−0.00123, +0.00999]；均跨零 | 深度细节削弱、空间线索 |
| P3 HPS 平移分差恢复 | `retired` | 2026-11-30 | +0.0000133 [−0.0000334, +0.0000594]；网格减半反转 | 仅在受损输入/条件分组重启 |
| P3 CUB 题型条件校准 | `retired` | 2026-11-30 | +0.000298 [−0.000055, +0.000743] | 无 |
| P3 CUB 同部位三窗 | `retired` | 2026-11-30 | MAE +0.005734 [+0.001132, +0.011512] | 颜色属性需新样本 |
| P3 深度遮挡局部放大 | `retired` | 2026-11-30 | 2005/06 未复现；91.9% 为加性/尺度偏移 | 机理解释保留 |
| P3 多曝光深度门控 | `completed` | 2026-11-30 | +0.01418 m²，区间跨零；亮度门控留出更差 | 无 |
| P3 模拟阴影 Gamma | `completed` | 2026-12-01 | 额外收益 −0.395 mm [−0.790, +0.022] | 无 |
| P3 深度细节削弱 | `active` | 2026-12-02 | MAE −8.97 mm [5.17, 12.74]；待外部复验 | 米制深度 |
| 细节削弱的跨房间复验 | `completed` | 2026-12-02 | 131 间双视图少错 8.15 mm [4.87, 11.35]，单用处理图比双视图再少错 7.18 mm | [报告](../directions/depth-metric/experiments/detail_scene_replication/report.md) |
| 超像素选区与细节操作 | `completed` | 2026-12-10 | 215 间真实超像素削弱相对错位方案的深度收益 −1.95 mm [−4.17, +0.23]，真实分区贴合标签边界的程度更高 | [报告](../directions/depth-metric/experiments/superpixel_detail_filter/report.md) |
| 超像素轮廓与内部 | `completed` | 2026-12-10 | 215 间的主比较中，内部削弱比轮廓削弱少错 1.73 mm [−1.32, 4.92]。探索性内部锐化相对原图少错 8.28 mm [5.85, 10.74] | [报告](../directions/depth-metric/experiments/superpixel_rim_core/report.md) |
| 图像质量细节位置 | `completed` | 2026-12-02 | 未跨库复现；BRISQUE TID 0/25 | 仅新失真族重启 |
| T 形交点 TTA | `completed` | 2026-12-02 | 线索 71.54%，但 TTA 无增益 | 线索测量保留 |
