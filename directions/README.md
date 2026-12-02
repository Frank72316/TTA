# 研究方向

一个方向 = 一个持续的研究问题，不是一次实验，也不是一个阶段编号。每个方向一个文件夹，方向文档是该文件夹的 `README.md`。

## 方向表

| 方向 | 状态 | 问题 | 入口 |
|---|---|---|---|
| 偏好排序 | `completed` | 多视图 TTA 能否改善人评偏好排序？ | [`preference-ranking/`](preference-ranking/README.md) |
| 细粒度 HPS | `retired` / `paused` | 题型/部位裁窗能否恢复整图分差或颜色属性？ | [`fine-grained-hps/`](fine-grained-hps/README.md) |
| 米制深度 | `active` | 第二次视图或细节干预能否改善米制深度？ | [`depth-metric/`](depth-metric/README.md) |
| 语义分割 | `retired` / `paused` | 翻转能否定位原图分割错误？ | [`segmentation/`](segmentation/README.md) |
| 左右方位 | `paused` | 奖励模型能否判断左右关系？ | [`spatial-relations/`](spatial-relations/README.md) |
| 空间线索 | `active` | 明暗/色度/T 交点对边界任务各有多少信息？ | [`spatial-cues/`](spatial-cues/README.md) |
| 图像质量 | `completed` | 细节位置能否改善人评质量排序？ | [`image-quality/`](image-quality/README.md) |
| 已废弃 | `retired` | 错误定位、HPS 分差恢复 | [`_retired/`](_retired/README.md) |

状态定义见 [`docs/status.md`](../docs/status.md)。

## 目录约定

```text
directions/<direction>/
├── README.md              # 方向文档：问题、现状、证据、下一步
└── experiments/           # 该方向的新实验（可选）
    └── <experiment>/
        ├── protocol.md
        ├── report.md
        ├── freeze.json
        ├── summary.csv
        └── ...
```

旧实验不搬家，仍放在 `P1-P4` 冻结路径；方向 README 直接链接过去。原因见 [`docs/structure.md`](../docs/structure.md#7-为什么-p1-p4-不物理搬家)。

## 新增方向

1. 复制 [`_template/README.md`](_template/README.md)。
2. 用 kebab-case 命名目录，例如 `depth-metric`。
3. 填状态块、问题、当前结论、证据、下一步。
4. 在 [`docs/status.md`](../docs/status.md) 登记。
5. 在根 [`README.md`](../README.md) 的方向表加一行。
6. 运行 `python -B docs/check_links.py`。

## 状态块

每个方向 README 的前 12 行必须有：

```markdown
> **状态：`active`** · YYYY-MM-DD
> **原因**：...
> **替代**：...
> **保留**：...
```

检查脚本会拒绝缺失或非法状态。
