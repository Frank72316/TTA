# AGENTS.md · TTA 研究仓库协议

本文件是人和 AI 代理进入仓库的第一份操作说明。研究方向见 [`doc/research-map.md`](doc/research-map.md)，当前状态见 [`handoff.md`](handoff.md)，文件规范见 [`doc/structure.md`](doc/structure.md)。

## 1. 阅读顺序

1. `README.md`
2. `doc/research-map.md`
3. `handoff.md`
4. `doc/status.md`
5. `directions/<direction>/README.md`
6. 具体实验的 `protocol.md` / `report.md`

## 2. 目录协议

- `directions/`：**唯一的研究方向入口**。每个方向一个文件夹；方向文档是该文件夹的 `README.md`。
- `directions/<direction>/experiments/`：该方向的新实验。新实验只在这里创建。
- `doc/`：**唯一的全局文档目录**，放协议、状态、方向地图和历史索引。`doc/history/` 是历史索引；旧设计文件仍在 `doc/` 根。
- `P1/ P2/ P3/ P4/`：**冻结的历史存储路径，不是研究阶段**。不要移动、重命名或删除；报告、脚本和哈希引用这些路径。
- `tta_project_handoff/`：历史打印版，保持原路径。
- `P4/` 已废弃；不要在其中新增实验。

## 3. 文件角色

| 文件 | 作用 |
|---|---|
| `README.md` | 方向索引：问题、状态、证据入口、下一步 |
| `protocol.md` | 预注册方案；必须在看结果前提交 |
| `report.md` | 结果；首段一句话结论 + 效应量 + 95% 区间 |
| `freeze.json` / `inputs.sha256` | 输入、权重、代码、协议的哈希 |
| `summary.csv` / `summary.json` | 主表与区间 |
| `per_*.csv` | 逐图、逐场景、逐对结果 |
| `run.json` / `environment.json` | 设备、版本、耗时、缓存 |
| `verify.py` / `replay.py` | CPU 复算入口 |
| `figures/` | 图；报告用相对路径引用 |

## 4. 状态标记

所有方向 README 和 `directions/_retired/` 下的方向 README 开头必须使用统一状态块；历史实验报告的状态以 `doc/status.md` 为准，主废弃报告也应有块。

```markdown
> **状态：`active`** · YYYY-MM-DD
> **原因**：一句话说明为什么处于该状态。
> **替代**：指向替代方向/实验；没有则写“无”。
> **保留**：结果、复算、引用；不再扩展。
```

状态只能取以下六个值：

| 状态 | 含义 |
|---|---|
| `active` | 正在推进，下一实验已定义 |
| `paused` | 有信号或问题，但缺数据、算力或独立样本，暂不推进 |
| `completed` | 当前问题已答完（正或负），结果归档 |
| `retired` | 方向被证据否决，不再扩展 |
| `archived` | 历史阶段，仅保留复算与引用 |
| `superseded` | 被新方向或新方法替代 |

改状态时同时更新 [`doc/status.md`](doc/status.md)。

## 5. 实验协议

- 先写 `protocol.md`，后写 `report.md`；主比较、样本、停止条件写在看结果之前。
- 主比较只设一个；分层、次指标、事后子组一律标为探索。
- 区间用整簇/整图配对 bootstrap；报告点估计、95% 区间和分母。
- 不把事后子组正区间写成确认；需要新预注册和独立数据。
- 冻结后不移动路径；失败也归档，不删除。
- 报告必须给出 CPU 复算命令；原始数据/权重放 Git 忽略的 `runtime/`。

## 6. 文档协议

- Markdown 是唯一源文件；需要打印或交接时导出 PDF；不生成 HTML。
- 首段一句话结论；表和图紧跟主比较。
- 用相对链接；不写本机绝对路径（运行命令除外）。
- 方向文档写“问题 / 现状 / 证据 / 下一步”；实验文档写“协议 / 结果 / 复算”。
- 不把全局内容写进方向 README；不把方向细节写进根 README。

## 7. 链接与移动

- 不移动 `P1-P4` 下的任何文件；它们是被冻结协议引用的存储 ID。
- 新方向/新实验用新路径；旧路径只加索引，不改内容。
- 修改文档后运行链接检查：

```bash
python -B doc/check_links.py
```

## 8. Git

- 提交信息英文、祈使句；协议提交先于结果提交。
- 一个实验一个提交；不提交 `runtime/`。
- 不重写已合并的冻结结果提交。

## 9. 代理检查清单

- [ ] 读过 `handoff.md` 和目标方向 README
- [ ] 新实验在 `directions/<direction>/experiments/` 下
- [ ] 主比较在看结果前冻结
- [ ] 报告有状态块、效应量、区间、复算命令
- [ ] 链接检查通过
- [ ] 没动 `P1-P4` 冻结路径
