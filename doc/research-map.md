# 研究方向地图

2026-12-02 · 按方向组织，不按 P1–P4 阶段组织。状态定义见 [`status.md`](status.md)，文件规范见 [`structure.md`](structure.md)。

## 1. 总表

| 方向 | 状态 | 一句话问题 | 当前答案 | 入口 |
|---|---|---|---|---|
| 偏好排序 | `completed` | 多视图 TTA 能否改善人评偏好排序？ | 单图原图仍最好；增加视图没有稳定净收益 | [`preference-ranking`](../directions/preference-ranking/README.md) |
| 细粒度 HPS | `retired` / `paused` | 知道题型或部位，能否更好地恢复整图分差？ | 题型条件为空；同部位窗更差；颜色属性未确认 | [`fine-grained-hps`](../directions/fine-grained-hps/README.md) |
| 米制深度 | `active` | 第二次视图或细节干预能否改善米制深度？ | 两批房间上的改善方向一致，复验批单用处理图比双视图少错 7.18 mm | [`depth-metric`](../directions/depth-metric/README.md) |
| 语义分割 | `retired` / `paused` | 翻转能否定位原图分割错误？ | 主比较跨零；显式 TV 无独立贡献 | [`segmentation`](../directions/segmentation/README.md) |
| 左右方位 | `paused` | 奖励模型能否判断物体左右关系？ | 全图盲视；裁半图 + 名词评分可修复到 52/64 | [`spatial-relations`](../directions/spatial-relations/README.md) |
| 空间线索 | `active` | 明暗/色度/T 交点对类别边界和深度跳变各有多少信息？ | 预设通道选择失败；色度削弱出现跨任务相反效应 | [`spatial-cues`](../directions/spatial-cues/README.md) |
| 图像质量 | `completed` | 细节改动的位置能否改善人评质量排序？ | 未跨库复现；只有局部、不可迁移的点估计 | [`image-quality`](../directions/image-quality/README.md) |

已废弃方向单独放在 [`directions/_retired/`](../directions/_retired/README.md)。

## 2. 主线关系

```text
偏好排序 ── 单图基线最强，通用 TTA 无净收益
   └─ 左右方位 ── 全图盲视；裁图 + 名词评分是正结果，待外部复现

米制深度 ── 通用翻转错误定位失败；细节削弱改善绝对精度
   ├─ 反向平移配对 ── 小正效应，但不稳定超过单图
   ├─ 遮挡边界裁窗 ── 方法废弃，机理解释保留
   └─ 深度聚合 ── O+G 调和点估计最好，待 CI

语义分割 ── 翻转错误定位失败；夜间/边界子组待独立复验
   └─ 双轨错误定位（P4）── 已废弃

空间线索 ── 明暗/色度/T 交点；机制有信号，TTA 多数未过门槛
图像质量 ── 细节位置；跨库不可迁移
```

## 3. 关键正结果

| 结果 | 数值 | 范围 | 入口 |
|---|---:|---|---|
| 深度细节削弱，绝对 MAE | **−8.97 mm [5.17, 12.74]**，相对 −1.41% | 84 NYU 房间，2 倍推理 | [`P3/depth_detail_accuracy`](../P3/depth_detail_accuracy/report.md) |
| 同方案跨房间复验 | **少错 8.15 mm [4.87, 11.35]**；单用处理图少错 15.33 mm | 131 个互斥的 NYU 房间 | [复验报告](../directions/depth-metric/experiments/detail_scene_replication/report.md) |
| 深度反向平移配对 | **+0.001088 m² [+0.000390, +0.002255]** | 84 独立场景 / 218 帧 | [`P3/depth_pairing_scene_holdout`](../P3/depth_pairing_scene_holdout/report.md) |
| 左右方位裁图 + 名词评分 | **52/64 vs 20/64，+50 pp [+32.81, +65.62]** | COCO 64 对，HPS v2.1 | [`P2/spatial_crop_tta`](../P2/spatial_crop_tta/report.md) |
| 深度边界第二视图（探索） | B→C **+0.00466 [0.00071, 0.00892]** | NYU 2 步边界，218 帧 | [`P4/depth_nyu`](../P4/depth_nyu/report.md) |
| 色度削弱的分裂（探索） | 分割 **+0.210 pp [0.030, 0.397]**；深度 **−0.731 pp [−1.073, −0.436]** | 84 NYU 房间 | [`spatial_tta/cue_selectivity`](../spatial_tta/cue_selectivity/report.md) |

## 4. 关键负结果

| 结果 | 数值 | 范围 | 入口 |
|---|---:|---|---|
| P4 分割双轨主比较 | **+0.00102 [−0.00025, +0.00224]** | BDD100K 212 留出 | [`P4/seg_bdd`](../P4/seg_bdd/report.md) |
| P4 深度双轨主比较 | **+0.00426 [−0.00123, +0.00999]** | NYU 218 留出 | [`P4/depth_nyu`](../P4/depth_nyu/report.md) |
| P3 预算 8 视图 | **+0.635 pp [−2.100, +3.322]** | 256 对开发 | [`P3/report.md`](../P3/report.md) |
| HPS 平移分差恢复 | **+0.0000133 [−0.0000334, +0.0000594]** | 88 对留出 | [`P3/hps_margin_recovery`](../P3/hps_margin_recovery/report.md) |
| CUB 题型条件校准 | **+0.000298 [−0.000055, +0.000743]** | 96 对 / 76 物种 | [`P3/part_margin_calibration`](../P3/part_margin_calibration/report.md) |
| 图像质量细节位置 | KADID +0.73 [0.00, +1.71]；TID **0.00，0/25** | 1,060 张人评图 | [`quality_tta/distortion_cues`](../quality_tta/distortion_cues/report.md) |

## 5. 下一步优先级

1. **深度细节削弱的外部复验**。NYU 的 131 间跨房间复验已完成。下一步在另一套 RGB-D 数据上预注册“单用处理图对单用原图”的 MAE 主比较。
2. **色度削弱分裂的独立复验**：需要边界标注完整的 RGB-D 图集，预注册“分割受益、深度受损”。
3. **左右方位的外部复现**：Winoground/ARO/VL-Checklist + 多评分器；分离裁图与名词文本。
4. **边界感知深度第二视图**：用预测边界门控，独立数据确认；全窗作非劣效。
5. **不要重启**：通用翻转错误定位、HPS 平移校准、CUB 题型条件、通用裁图放大。
