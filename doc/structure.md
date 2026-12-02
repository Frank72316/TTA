# 文件协议与目录结构

2026-12-02 · 本文件定义仓库的新结构、命名、状态和链接规则。操作指令见 [`AGENTS.md`](../AGENTS.md)。

## 1. 目标

- 研究方向是第一层导航，不再用 P1–P4 阶段编号组织内容。
- 方向文档与全局文档分开。
- 所有“废弃/暂停/完成”使用同一套状态块。
- 不破坏已冻结实验的路径、哈希和 CPU 复算。

## 2. 目录树

```text
.
├── AGENTS.md                 # 代理/人类操作协议
├── README.md                 # 全局入口：方向表 + 状态
├── handoff.md                # 全局交接：当前状态、复算索引
├── doc/                      # 全局文档（含历史索引）
│   ├── README.md             # 全局文档索引
│   ├── structure.md          # 本文件
│   ├── status.md             # 状态登记表
│   ├── research-map.md       # 方向地图与关键结果
│   ├── check_links.py        # 链接 + 状态块检查
│   ├── history/README.md     # 历史设计、旧交接、废弃方案索引
│   ├── TTA idea.md ...       # 旧设计，保留原路径
│   └── archive/TTA.md
├── directions/               # 唯一的方向入口
│   ├── README.md             # 方向索引与模板说明
│   ├── _template/README.md   # 新方向模板
│   ├── preference-ranking/   # 偏好排序
│   ├── fine-grained-hps/     # CUB 细粒度
│   ├── depth-metric/         # 米制深度
│   ├── segmentation/         # 语义分割
│   ├── spatial-relations/    # 图文左右方位
│   ├── spatial-cues/         # 明暗/色度/T 交点线索
│   ├── image-quality/        # 盲图像质量
│   └── _retired/             # 已废弃方向
├── P1/ P2/ P3/ P4/           # 冻结历史存储（不可移动）
└── tta_project_handoff/      # 历史打印版与验收报告（不可移动）
```

## 3. 方向与实验命名

- 方向目录：`directions/<direction>/`，使用小写 kebab-case，例如 `depth-metric`、`spatial-cues`。
- 新实验目录：`directions/<direction>/experiments/<experiment>/`，实验名用小写 snake_case，例如 `detail_suppression`。
- 旧实验保持原路径，不改名；方向 README 通过链接指向它们。
- 日期一律 ISO 8601：`YYYY-MM-DD`。
- 文件名只使用 ASCII；中文只出现在正文和标题中。

## 4. 方向 README 的最小内容

每个 `directions/<direction>/README.md` 必须包含：

1. 统一状态块（见第 5 节）。
2. **问题**：这个方向要回答什么。
3. **当前结论**：一句话 + 关键效应量/区间。
4. **证据**：指向具体实验的 `report.md`、`protocol.md`、`summary.json`。
5. **未决问题**：哪些是探索性的、缺什么数据。
6. **下一步**：一个可执行的下一步；没有则写“暂停/不再推进”。
7. **复算**：从仓库根目录可运行的命令。

## 5. 状态块

统一格式：

```markdown
> **状态：`retired`** · 2026-12-01
> **原因**：主比较区间跨零，未达到预注册门槛。
> **替代**：`directions/depth-metric`（细节削弱与绝对精度）。
> **保留**：结果、复算、引用；不再扩展。
```

规则：

- 状态值只能是 `active`、`paused`、`completed`、`retired`、`archived`、`superseded`。
- 每个方向 README 和 `directions/_retired/` 下的方向 README 必须有状态块；历史实验报告的状态以 `doc/status.md` 为准，主废弃报告也应有块。
- `doc/status.md` 是唯一登记表；改状态必须同时改那里。
- 不用“已完成/已废弃/已停止”等自由文本代替状态码。

## 6. 旧路径映射

`P1-P4` 是冻结存储，不搬家；下面是对应的方向入口。

| 旧路径 | 方向 | 说明 |
|---|---|---|
| `P1/` | `directions/preference-ranking/` | 亮度/提示词/偏好 |
| `P2/` | `directions/preference-ranking/`、`directions/spatial-relations/`、`directions/fine-grained-hps/` | 偏好、平移、空间方位、CUB |
| `P3/report.md`、`P3/results/` | `directions/preference-ranking/` | 预算主实验 |
| `P3/hps_margin_recovery/` | `directions/_retired/hps-margin-recovery/` | 已废弃 |
| `P3/part_margin_calibration/` | `directions/fine-grained-hps/` | CUB 细粒度 |
| `P3/depth_*` | `directions/depth-metric/` | 深度机制 |
| `P3/depth_exposure/` | `directions/depth-metric/` | 多曝光先导 |
| `P3/depth_shadow_cue/` | `directions/depth-metric/` | 模拟阴影先导 |
| `P3/segmentation_lighting/` | `directions/segmentation/` | LISU 低照分割 |
| `P3/depth_detail_accuracy/` | `directions/depth-metric/` | 细节削弱与绝对深度 |
| `P4/` | `directions/_retired/error-localization/`；分割/深度结果分别归入 `segmentation/`、`depth-metric/` | 双轨错误定位已废弃 |
| `spatial_tta/` | `directions/spatial-cues/` | 空间线索/T 交点 |
| `quality_tta/` | `directions/image-quality/` | 盲 IQA |
| `doc/` 下的旧设计文件、`tta_project_handoff/` | `doc/history/` | 历史设计与打印版；文件保持在原路径 |

## 7. 为什么 `P1-P4` 不物理搬家

仓库里有 480+ 处代码、清单和哈希引用 `P1/ P2/ P3/ P4/`。例如：

- `P4/depth_nyu/inputs.py` 把 `P4/depth_nyu/split_manifest.csv` 写进哈希清单；
- `P3/depth_pairing_scene_holdout/inventory.py` 用 `git show REV:P3/results/...` 读取历史结果；
- 多个 `freeze.json` 包含 `run.py`、`protocol.md` 的路径和哈希。

移动目录会同时改变这些路径和脚本哈希，使冻结复算失效。因此：

- `P1-P4` 只作为**冻结存储 ID**保留；
- 新导航在 `directions/`；
- 新实验只写入 `directions/<direction>/experiments/`；
- 如果未来必须迁移，采用“复制 + 新哈希 + 双重归档”，不做原地搬家。

## 8. 链接规则

- 文档中的相对链接必须在仓库内可解析。
- 不把本机绝对路径写进正文；运行命令可以保留部署路径，但要标明是历史/远端环境。
- 修改文档后运行：

```bash
python -B doc/check_links.py
```

检查内容：

1. 所有 Markdown 相对链接可解析；
2. `directions/*/README.md` 和 `directions/_retired/*/README.md` 有合法状态块；
3. `doc/status.md` 存在且包含所有方向名。

## 9. 文档分层

| 层 | 位置 | 内容 |
|---|---|---|
| 全局入口 | `README.md`、`handoff.md`、`AGENTS.md` | 项目定位、当前状态、操作协议 |
| 全局协议 | `doc/` | 结构、状态、方向地图、历史索引 |
| 方向文档 | `directions/<direction>/README.md` | 问题、结论、证据、下一步 |
| 实验文档 | 旧路径或 `directions/<direction>/experiments/<experiment>/` | `protocol.md`、`report.md`、结果表 |
| 历史 | `doc/history/`、`doc/` 旧文件、`tta_project_handoff/` | 旧设计、旧交接、打印版 |

方向 README 不复制实验的全部数字；只保留一句话结论和入口。实验报告不重复全局方向叙述。
