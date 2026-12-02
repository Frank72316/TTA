# P3 · 推理次数的边际收益受共同偏差限制

> **冻结历史存储（不是研究阶段）。** 本目录保留 P3 实验，供报告、脚本和哈希引用。方向入口见 [`directions/depth-metric/`](../directions/depth-metric/README.md)、[`directions/segmentation/`](../directions/segmentation/README.md)、[`directions/fine-grained-hps/`](../directions/fine-grained-hps/README.md)。不要移动本目录。

> **2026-12-02 新增：** 绝对深度精度的细节削弱实验见 [`depth_detail_accuracy`](depth_detail_accuracy/report.md)；方向入口 [`directions/depth-metric`](../directions/depth-metric/README.md)。

后续先导与跨任务试验已归档入本目录：
- **CUB 部位条件分差恢复**。归档异质三窗按物种五折留出，并在 RX 9060 XT 上对比同部位三窗。异质三窗原始均值的恢复 MAE 最低，同部位窗的属性准确率差区间跨零。[实验报告](part_margin_calibration/report.md) · [复算入口](part_margin_calibration/README.md)
- **HPS 分差恢复（TransDiff 校准反推边界）**：用四个 3% 平移视图恢复隐藏的原图 HPS 分差，固定 70 组视图组合比较原始均值、偏差校正、高斯与经验偏移。[分差恢复报告](hps_margin_recovery/report.md) · [冻结协议](hps_margin_recovery/protocol.md)
- **同场景多曝光米制深度**：在 Middlebury 27 布景 / 17 场景簇上比较短曝光与参考曝光下的平移 TTA，并在留出场景检验亮度阈值启停规则。[同场景曝光报告](depth_exposure/report.md) · [协议](depth_exposure/protocol.md)
- **模拟阴影与局部深度落差**：在 NYU 95 个开发场景上固定几何、加入明暗条带，比较单视图与 Gamma TTA；未支持“提亮主要通过消除阴影假落差改善深度”的解释。[阴影报告](depth_shadow_cue/report.md) · [协议](depth_shadow_cue/protocol.md)
- **低照度与正常照度语义分割**：在 LLRGBD-real 100 对图上评估翻转与 Gamma 提亮 TTA，并用增强前后的预测分歧定位原图错误。[语义分割报告](segmentation_lighting/report.md) · [跨任务实验与理论路线](../doc/TTA跨任务实验.md)

**状态：完成。** 已在单张 NVIDIA L4 上完成预算、幅度、留出策略、第二评分器和米制深度复验。原始评分、计时、深度误差矩与校验和均已归档，现有结果可在 CPU 上复算。[实验报告](report.md) · [预算曲线](results/budget_curves.png) · [冻结协议](protocol.md)

固定增强类型和幅度，比较每图 **1、2、4、8 次推理**的任务表现和耗时，再固定次数改变幅度。核心问题是多算一次还能消除多少误差，以及何时值得换一种增强。

方案提出估计共同偏差、单视角误差方差和视角间误差相关性，将预测的预算曲线与实测曲线对照，估计有效视角数及边际收益拐点，并在留出集比较不同采样策略。

## 从归档结果复算

从仓库根目录运行。分析需要 NumPy，图表另需 Matplotlib，读深度误差矩另需 Pillow。

```bash
OUT=P3/runtime/reproduced
mkdir -p "$OUT/depth"
for run in development-3 development-1.5 development-6 holdout-hps holdout-clip; do
  SRC="P3/results/$run"
  PAIRS=P2/translation/pairs_frozen.csv
  if [[ "$run" == holdout-* ]]; then
    PAIRS=P3/results/holdout/pairs.csv
  fi
  python -B P3/analyze.py --pairs "$PAIRS" --scores "$SRC/scores.csv" \
    --timings "$SRC/timings.csv" --environment "$SRC/environment.json" --out "$OUT/$run"
done
python -B P3/analyze_study.py --runs P3/results --out "$OUT/summary" \
  --legacy-scores P2/translation/scores.csv
cp P3/results/depth/depth_{moments,environment}.json "$OUT/depth/"
python -B P3/depth.py --out "$OUT/depth"
python -B P3/plot_budget.py --runs "$OUT" --depth "$OUT/depth" --out "$OUT/budget_curves.png"
```

## 缓存摸底

使用 [P2 平移复验](../P2/translation/report.md) 的 256 对原图与四个 3% 平移方向，评分来自 Keqing 的 RTX 4080 SUPER。每对图枚举所有等概率的方向子集，先按单个子集选赢家，再对各子集的结果取均值。按完整图对做 10,000 次配对 bootstrap。

| 每图评分次数 | 严格选对率 |
|---:|---:|
| 1 | 68.36% |
| 2 | 68.95% |
| 4 | 68.85% |

原图始终计入预算。四个平移方向最多支持每图五次评分。缓存摸底没有本轮实测耗时，完整预算比较使用同一台 GPU 实例的新评分和计时。

从 1 到 2 次增加 0.586 个百分点，95% 配对区间为 [−1.660, +2.832]。从 2 到 4 次变化 −0.098 个百分点，区间为 [−1.270, +0.977]。两段的区间均跨零。

从仓库根目录运行，CPU 环境需要 NumPy。

```bash
python -B P3/analyze.py --out P3/runtime/p2-cache
```

## 单 GPU 复测

首轮复用 P2 冻结的 256 对原图和原始提示词，从头评分。原图加八个相对位移幅度为 3% 的方向，四个轴向沿用 P2 的整数位移和反射填充，四个斜向在以图像宽高归一化的坐标系中保持相同幅度。A/B 使用相同方向。预算 K 包括原图和 K−1 个不同方向，K=1、2、4、8 分别枚举 1、8、56、8 个子集。完整视图库每图记录九个分数，预算曲线仍只统计相应预算下会用到的视图。

计时按图对使用可复现的随机方向顺序，记录同一推理在每个预算点的累计墙钟耗时。时间包含两张原图的 ZIP 读图、增强、预处理、一次文本编码、逐图推理与分数回传。模型加载、预热、输入哈希和文件写出在计时区间外。准确率对所有方向子集等权平均，每个图对只实测一个预算嵌套方向顺序的耗时。

在 GPU 实例上按 [P1 的 CUDA 环境说明](../P1/baseline/README.md#在新的-linux-cuda-环境从头复现) 安装依赖与固定版本的 HPS 源码。Ubuntu 22.04 上需要 `python3.10-venv` 和 `python3-tk`。HPS 上游 wheel 缺少 tokenizer 数据文件。保留相同提交的源码和词表，并将源码目录加入 `PYTHONPATH`。从 P1/baseline 运行 `fetch.py` 下载并校验原图 ZIP 和权重。下面以 L4 为例，使用其他 GPU 时传入 `nvidia-smi` 显示的实际型号和所在可用区。

```bash
REV=866735ecaae999fa714bd9edfa05aa2672669ee3
mkdir -p P1/baseline/vendor
curl -fsSL "https://codeload.github.com/tgxs002/HPSv2/tar.gz/$REV" |
  tar -xz -C P1/baseline/vendor
export PYTHONPATH="$PWD/P1/baseline/vendor/HPSv2-$REV"
bash P3/run_gpu.sh asia-southeast1-c "NVIDIA L4"
```

- `environment.json` 记录 GPU、驱动、操作系统、CUDA、PyTorch、HPS、模型权重和输入文件校验和。评分器用预热图对逐项对照官方 HPS v2.1 接口。
- `budget_summary.csv` 汇报严格选对率、纠正、改错、同分与延迟均值、P50、P95。延迟单位为每对图的毫秒。
- `marginal_gains.csv` 汇报相邻主预算和相对于原图基线的选对率差、配对区间及每额外一次单图评分的百分点收益。
- `pair_results.csv`、`scores.csv`、`timings.csv` 和 `analysis.json` 支持逐图复核与复算。

完整实验的样本、幅度、误差模型和留出规则见[冻结协议](protocol.md)。脚本依次运行开发集 3%、1.5%、6% 平移、留出集 HPS、留出集 CLIP。下列命令生成幅度对照、Brier 预算曲线、同计算预算的采样策略对照，以及旧缓存与 L4 在相同视图上的差异。只做离线复算可用任意装有 NumPy 的 Python。

```bash
python -B P3/analyze_study.py --runs P3/runtime/gpu --out P3/runtime/gpu/summary \
  --legacy-scores P2/translation/scores.csv
```

## 米制深度复验

使用 [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) 的 RGB 与米制深度，读取[已打包的 Eigen 测试划分](https://docs.ultralytics.com/datasets/depth/nyu-depth-v2)。Depth Anything V2 Metric Indoor Small 模型权重固定至脚本中的版本。每次基于对齐后的整帧共同可见区域测算，误差矩独立保存，可在 CPU 上复算预算曲线，无需保存或重跑预测图。（注：本首轮 64 帧按单帧随机切分为 32 开发帧与 32 留出帧，两者共享 4 个相同拍摄场景；严格的跨场景无交集划分见下方 `depth_pairing_scene_holdout`。）

```bash
mkdir -p P3/runtime/depth
curl -fL https://github.com/ultralytics/assets/releases/download/v0.0.0/nyu-depth-png.zip \
  -o P3/runtime/depth/nyu-depth-png.zip
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 P1/baseline/.venv/bin/python -Bu P3/depth.py \
  --archive P3/runtime/depth/nyu-depth-png.zip --out P3/runtime/depth/results
# 取回 depth_moments.json 与 depth_environment.json 后只做 CPU 复算
python -B P3/depth.py --out P3/runtime/depth/results
```

## 深度采样、配对与遮挡边界子实验（`depth_*`）

在完成单卡预算主实验后，`P3/` 在多卡环境（RTX 4090）上进一步围绕 NYU Depth V2 与 Middlebury 立体遮挡数据集开展了 13 项深度机制实验，分为三组（注：这批实验仍在线性米制深度空间算术聚合，尚未开展跨聚合空间对照；该问题现并入双轨深度轨的正向聚合副实验。部分脚本复跑像素级校验需访问生成该批缓存的服务器目录，汇总与逐场 CSV 已全部归档入库）：

### 1. NYU Depth V2 自适应调度、正反向平移配对与网格相位
| 子目录 | 样本与划分 | 核心问题与主要结论 | 入口 |
|---|---|---|---|
| [depth_adaptive_budget](depth_adaptive_budget/README.md) | 128 帧 / 95 场景 | 按 O/F 翻转分歧追加左右平移预算：较随机半数帧省 0.003304 m² `[−0.000609, +0.006492]`（跨零不显著） | [报告](depth_adaptive_budget/report.md) |
| [depth_bias_regions](depth_bias_regions/README.md) | 128 帧（离线分解） | 2→4 视图收益分解：全帧均值平移 +0.002799 m²、空间项 +0.001176 m²，各区间均跨零 | [报告](depth_bias_regions/report.md) · [协议](depth_bias_regions/protocol.md) |
| [depth_translation_pairing](depth_translation_pairing/README.md) | 128 帧开发集 | K=3 下反向平移（LR/RL）对比同向（LL/RR）：反向少错 +0.001000 m² `[+0.000703, +0.001363]`，但相对单次原图 O 跨零 | [报告](depth_translation_pairing/report.md) · [协议](depth_translation_pairing/protocol.md) |
| [depth_order_pairing](depth_order_pairing/README.md) | 128 帧（13,763 区域对） | 区域均深差与远近排序：开发集反向降低区域差 MSE（+0.000745 m²）并微增排序正确率 +0.0651 pp | [报告](depth_order_pairing/report.md) · [协议](depth_order_pairing/protocol.md) |
| [depth_pairing_scene_holdout](depth_pairing_scene_holdout/README.md) | **84 独立场景 / 218 帧留出** | 严格场景级留出复验：连续误差反向优势复现（+0.001088 m² `[+0.000390, +0.002255]`），远近排序未复现（+0.0193 pp 跨零），且 3 视图点估计略逊于单次原图 O | [报告](depth_pairing_scene_holdout/report.md) · [协议](depth_pairing_scene_holdout/protocol.md) |
| [depth_patch_phase](depth_patch_phase/README.md) | 32 场景 × 1 帧 | ViT 14 像素网格相位（`mod 14`）调节检验：同余数与异余数组间差 +2.155×10⁻³ m²（32/32 同向），异余数组自身跨零 | [报告](depth_patch_phase/report.md) · [协议](depth_patch_phase/protocol.md) |

### 2. Middlebury 遮挡边界局部放大与跳变误差归因链
| 子目录 | 样本与划分 | 核心问题与主要结论 | 入口 |
|---|---|---|---|
| [depth_occlusion_tta](depth_occlusion_tta/README.md) | Middlebury 2014（23 场） | 四角 60% 放大裁窗融合（中位尺度对齐）：边界等权净收益 −3.6 mm `[−20.8, +12.7]`，呈“远侧改善 +54.2 mm、近侧恶化 −61.4 mm”撕裂 | [报告](depth_occlusion_tta/report.md) · [协议](depth_occlusion_tta/protocol.md) |
| [depth_occlusion_context](depth_occlusion_context/README.md) | 2014（23 场）+ **2005/06（27 场/17 簇留出）** | 给裁窗补真实周边外圈（R）：2014 近侧改善 +36.7 mm，但 2005/06 留出未复现（+7.5 mm `[−4.3, +19.4]`），且落差 MAE 恶化 31.3 mm | [报告](depth_occlusion_context/report.md) · [协议](depth_occlusion_context/protocol.md) |
| [depth_jump_assignment](depth_jump_assignment/README.md) | 50 场回顾性分解 | 场内重配分解：2005/06 落差恶化主因是全场常数抬高（−27.3 mm），原边界位置匹配收益在 2014 为 +17.3 mm、在 2005/06 全场跨零（+4.0 mm） | [报告](depth_jump_assignment/report.md) |
| [depth_jump_conditional_assignment](depth_jump_conditional_assignment/README.md) | 50 场（495 档） | 控制扫描轴向与基线落差五分位后的档内置换：剩余局部位置对应收益在 2014 为 +13.61 mm、2005/06 为 +3.50 mm `[+0.33, +7.34]` | [报告](depth_jump_conditional_assignment/report.md) · [协议](depth_jump_conditional_assignment/protocol.md) |
| [depth_jump_detail_intervention](depth_jump_detail_intervention/README.md) | 50 场核心低通干预 | 原生高频核心（H）对比低通核心（L）：位置收益差 `ΔP` 两批均跨零（证伪高频细节假说）；2005/06 上低通落差 MAE 反低 54.18 mm | [报告](depth_jump_detail_intervention/report.md) · [协议](depth_jump_detail_intervention/protocol.md) |
| [depth_jump_value_rank](depth_jump_value_rank/README.md) | 50 场分位重配归因 | 数值平移 vs 边界排序分解：2005/06 上低通 54.18 mm 优势的 91.9%（+49.78 mm）仅来自每档均值平移，排序贡献跨零（+1.27 mm），且两批符号相反 | [报告](depth_jump_value_rank/report.md) · [协议](depth_jump_value_rank/protocol.md) |

### 3. 成像线索干预（NYU）

| 子目录 | 样本与划分 | 核心问题与主要结论 | 入口 |
|---|---|---|---|
| [depth_shadow_cue](depth_shadow_cue/README.md) | 95 场景 / 3,935 近等深点，760 次前向 | 固定几何、互换模拟明暗条带：预测落差平均改变 22.43 mm（均匀对照 1.25 mm）；Gamma TTA 的额外收益 −0.395 mm（95% 区间 `[−0.790, +0.022]`），未支持“提亮主要通过消除阴影假落差改善深度”的解释 | [报告](depth_shadow_cue/report.md) · [协议](depth_shadow_cue/protocol.md) |
