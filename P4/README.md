# P4 双轨实验归档

> **状态：`retired`** · 2026-12-01
> **原因**：分割与深度的冻结主比较区间均跨零；显式翻转分歧没有可靠独立贡献。
> **替代**：[`directions/depth-metric/`](../directions/depth-metric/README.md)（绝对精度）与 [`directions/spatial-cues/`](../directions/spatial-cues/README.md)（线索干预）。
> **保留**：留出结果、代码、汇总图表和复算记录；不再扩展。

> **冻结历史存储（不是研究阶段）。** 方向入口见 [`directions/_retired/error-localization/`](../directions/_retired/error-localization/README.md)。不要移动本目录。

本轮检验额外一次水平翻转推理能否改善原图预测的错误排序。原图预测定义误差，两视图得分排序风险，概率或深度融合单独评价。两轨共享逐图、同分期望和整簇配对复算。[双轨细则](../doc/下一轮双轨实验细则.md)

| 轨道 | 数据及权重 | 开发 | 留出 | 主比较 |
| --- | --- | ---: | ---: | --- |
| 语义分割 | BDD100K 恶劣条件子集 · SegFormer-B5 Cityscapes | 430 张 / 411 簇 | 212 张 / 207 簇 | 单图熵与 O+F 原预测类别支持度风险 |
| 米制深度 | NYU Depth V2 · Depth Anything V2 Metric Indoor Small | 128 帧 / 95 个场景 | 218 帧 / 84 个场景 | O+F 的结构特征加入显式翻转分歧前后的风险排序 |

BDD100K 的正式评测以实际有天气、昼夜标签的样本为范围。官方语义 val 无法与本地两版属性关联。从官方语义 train 按前缀代理和相同像素簇冻结开发与留出，原始官方划分另记入库存。雾样本每侧各一张。NYU 的留出曾用于旧端点，本轮复用以评价新端点。[BDD100K 输入验收](seg_bdd/inputs.md) · [BDD100K 协议](seg_bdd/protocol.md) · [NYU 协议](depth_nyu/protocol.md)

## 留出结果

两轨完成冻结留出评测和 CPU 复算，推理与评分失败数均为零。下表的增益为基线 AURC 减新方法，区间按图所在簇配对重采样。

| 轨道 | 全图主比较 | AURC 增益 | 95% 区间 |
| --- | --- | ---: | ---: |
| BDD100K 分割 | 单图熵 → 原图加翻转的原类支持度 | +0.00102 | [−0.00025, 0.00224] |
| NYU 深度 | 同为两视图的 B → C，加入显式翻转差 | +0.00426 | [−0.00123, 0.00999] |

匹配拟合框架内，完整两视图 C 相对拟合单图 S 的 AURC 增益在分割为 +0.00187 [0.00046, 0.00336]，在深度为 +0.00877 [0.00388, 0.01355]。BDD100K 的固定单图熵优于三个拟合对照。两轨主比较区间均跨零，第二分割架构和室外深度扩展均未达到预定门槛。[BDD100K 分割报告](seg_bdd/report.md) · [NYU 深度报告](depth_nyu/report.md)

## 历史复算

从仓库根目录用 Python 3.12 运行。Windows ROCm 环境使用工作区的 `P4/runtime/packages` 提供 SciPy 与 Transformers 4.46.0。小数组验收以 `python -B -m P4.verify` 运行。真实推理记录保留模型、输入、预处理、设备和数组清单的散列。原始数据包与预测缓存放在 Git 忽略的目录。

两轨的开发拟合均在各自的开发缓存完成后进行。NYU 用 `python -B -m P4.depth_nyu.evaluate fit --cache <cache> --out <fit.json>` 拟合，并以同一入口 `lock --cache <cache> --fit <fit.json> --out <review.json>` 锁定留出推理。分割的冒烟、缓存、拟合及评分命令见 BDD100K 协议。两轨都可用各自评分入口的 `replay --out <results>` 在 CPU 上复算正式表。
