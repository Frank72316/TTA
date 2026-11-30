# 部位条件 HPS 分差恢复

从仓库根目录运行，依赖 Python 3 和 NumPy。脚本验证 [P2 输入清单](inputs.sha256)，无需图像和模型权重。默认写入本目录的 `results/`。复核既有归档时可另外指定输出目录。

```bash
python -B P3/part_margin_calibration/run.py --out P3/part_margin_calibration/runtime/recompute
```

- [冻结协议](protocol.md)描述样本、外折和内折规则、同预算校准器与配对统计。
- [实验报告](report.md)记录离线复算结果、网格敏感性与结论范围。
- [外折题目与图像](results/folds.csv)和[内层角色](results/inner_splits.csv)可重建各折的评估和开发划分。
- [逐题三窗分差与预测](results/predictions.csv)及[原图分差与属性赢家](results/evaluation.csv)按 `pair_id,query` 连接。所有分差均为 A−B，正数选 A，零为同分。
- [逐图对结果](results/per_pair.csv)在同一图对的两题内平均。[校准组统计](results/calibration_groups.csv)记录内层拟合和外层重拟合实际使用的偏移数量。[汇总](results/summary.json)记录带宽选择、覆盖率、主比较与敏感性分析。

围绕所问部位补采的三窗使用[同部位对照协议](same_part_protocol.md)和[几何审计](view_geometry.json)。[AMD GPU 验收](gpu.md)记录 C001/C002 的历史对账、新窗小批评分和全量评分入口。用[全量 AMD 评分归档](results/gpu_full/)离线复算[确认结果](results/same_part/summary.json)。

```bash
python -B P3/part_margin_calibration/compare_views.py \
  --input P3/part_margin_calibration/results/gpu_full \
  --out P3/part_margin_calibration/runtime/same_part_results
```
