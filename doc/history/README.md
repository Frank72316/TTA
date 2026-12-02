# 历史文档索引

这里的文档保留当时的阶段编号（P1–P4）和原始路径，便于追查设计、验收和打印版。**当前导航不使用 P1–P4**；方向入口见 [`directions/`](../../directions/README.md)。

## 设计与研究框架

| 文档 | 内容 |
|---|---|
| [`doc/TTA idea.md`](../../doc/TTA%20idea.md) | P1–P4 原始研究框架、理论推导、聚合空间与任务变换律 |
| [`doc/TTA跨任务实验.md`](../../doc/TTA跨任务实验.md) | 跨任务背景、正向/逆向轨、早期候选项目 |
| [`doc/TTA细粒度建模文献调研.md`](../../doc/TTA细粒度建模文献调研.md) | 细粒度/部位建模与 TransDiff 文献依据 |
| [`doc/archive/TTA.md`](../../doc/archive/TTA.md) | 三维资产多视角奖励的立项备忘 |

## 阶段交接与验收

| 文档 | 内容 |
|---|---|
| [`doc/细粒度TTA实验交接.md`](../../doc/细粒度TTA实验交接.md) | CUB 细粒度实验的历史设计 |
| [`doc/细粒度TTA实验交接.pdf`](../../doc/细粒度TTA实验交接.pdf) | 同上，打印版 |
| [`doc/下一轮双轨实验细则.md`](../../doc/下一轮双轨实验细则.md) | P4 双轨的设计与停止条件 |
| [`doc/下一轮双轨实验细则.pdf`](../../doc/下一轮双轨实验细则.pdf) | 同上，打印版 |
| [`tta_project_handoff/细粒度TTA阶段验收与研究进展.md`](../../tta_project_handoff/细粒度TTA阶段验收与研究进展.md) | CUB 阶段验收、AMD 复跑、下一步取舍 |
| [`tta_project_handoff/细粒度TTA阶段验收与研究进展.pdf`](../../tta_project_handoff/细粒度TTA阶段验收与研究进展.pdf) | 同上，打印版 |
| [`tta_project_handoff/P3交接报告.md`](../../tta_project_handoff/P3交接报告.md) | P3 预算、深度机制、复算入口 |
| [`tta_project_handoff/TTA阶段交接报告.pdf`](../../tta_project_handoff/TTA阶段交接报告.pdf) | P1/P2 阶段交接，含真实候选案例 |
| [`tta_project_handoff/README.md`](../../tta_project_handoff/README.md) | 打印版重建说明 |

## 不再维护的旧结构

- `P1/ P2/ P3/ P4/`：冻结实验的存储路径，不是研究阶段；不要移动。
- `doc/` 根下的旧设计文件、`tta_project_handoff/`：历史文档；新全局文档写入 `doc/`（本索引所在目录的上一级）。
- 旧文档中的“P4 聚合空间”与“P4 双轨错误定位”是两个不同的问题：
  - 聚合空间问题并入 [`depth-metric`](../../directions/depth-metric/README.md) 的正向聚合副实验；
  - 双轨错误定位已废弃，见 [`_retired/error-localization`](../../directions/_retired/error-localization/README.md)。
