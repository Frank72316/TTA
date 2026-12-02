# 测试时增强如何改变图像偏好排序、深度与跨任务预测

这个项目围绕决策级测试时增强（TTA）机制，在图像偏好评分、米制深度估计、语义分割、空间线索和图像质量等“从 RGB 估计额外信息”的视觉任务上，考察光度、几何与局部采样变换何时抵消误差、何时引入偏差，以及同一增强视图的预测分歧或校准偏移如何用于错误定位与输出恢复。

**先读 [`AGENTS.md`](AGENTS.md)**。研究方向见 [`docs/research-map.md`](docs/research-map.md)，当前状态与复算入口见 [`handoff.md`](handoff.md)，文件规范见 [`docs/structure.md`](docs/structure.md)。

## 研究方向

| 方向 | 状态 | 一句话问题 | 当前答案 | 入口 |
|---|---|---|---|---|
| 偏好排序 | `completed` | 多视图 TTA 能否改善人评偏好排序？ | 单图原图仍最好；通用 TTA 无稳定净收益 | [`preference-ranking`](directions/preference-ranking/README.md) |
| 细粒度 HPS | `retired` / `paused` | 题型/部位裁窗能否恢复整图分差或颜色属性？ | 题型条件空；同部位更差；颜色待验 | [`fine-grained-hps`](directions/fine-grained-hps/README.md) |
| 米制深度 | `active` | 第二次视图或细节干预能否改善深度？ | 两批 NYU 房间均有改善，单用处理图在复验批少错 15.33 mm | [`depth-metric`](directions/depth-metric/README.md) |
| 语义分割 | `retired` / `paused` | 翻转能否定位原图分割错误？ | 主比较跨零；显式 TV 无贡献 | [`segmentation`](directions/segmentation/README.md) |
| 左右方位 | `paused` | 奖励模型能否判断左右关系？ | 全图盲视；裁图+名词 52/64 vs 20/64 | [`spatial-relations`](directions/spatial-relations/README.md) |
| 空间线索 | `active` | 明暗/色度/T 交点对边界任务各有多少信息？ | 预设通道选择失败；色度削弱跨任务相反 | [`spatial-cues`](directions/spatial-cues/README.md) |
| 图像质量 | `completed` | 细节位置能否改善人评质量排序？ | 未跨库复现 | [`image-quality`](directions/image-quality/README.md) |

已废弃方向：[错误定位（P4 双轨）](directions/_retired/error-localization/README.md) · [HPS 分差恢复](directions/_retired/hps-margin-recovery/README.md)。

## 结构

```text
directions/      研究方向入口；每个方向一个 README
docs/            全局协议、状态、方向地图、历史索引
P1/ P2/ P3/ P4/  冻结历史存储；不是研究阶段，不要移动
doc/             历史设计与旧交接；不要移动
tta_project_handoff/  历史打印版与验收报告
```

- **方向文档**：`directions/<direction>/README.md`，写问题、结论、证据、下一步。
- **实验文档**：旧实验在 `P1-P4` 冻结路径；新实验只放 `directions/<direction>/experiments/`。
- **全局文档**：`README.md`、`handoff.md`、`AGENTS.md`、`docs/`。
- **历史文档**：`docs/history/` 索引 `doc/` 与 `tta_project_handoff/`。

旧路径不能搬家：仓库里有 480+ 处代码、清单和哈希引用 `P1-P4`。原因见 [`docs/structure.md`](docs/structure.md)。

## 状态

状态码：`active`、`paused`、`completed`、`retired`、`archived`、`superseded`。定义与登记见 [`docs/status.md`](docs/status.md)。每个方向 README 开头都有统一状态块。

## 数据与复算

各实验目录保留冻结清单、原始评分、逐对结果、分析代码和图表。从缓存复算使用相应 `README.md` 中的命令；部分多卡深度实验的中间像素缓存保留校验和与汇总 CSV，详见各子目录说明。原始数据、权重和依赖放在 Git 忽略的 `runtime/`。

实验报告统一使用 Markdown；需要打印或交接时另附 PDF，不生成 HTML 报告。
