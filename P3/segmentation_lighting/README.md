# 低照度与正常照度下的语义分割 TTA

[实验报告](report.md) · [跨任务候选项目与实验设计](../../doc/TTA跨任务实验.md)

用 LISU 的 LLRGBD-real checkpoint 和官方 100 个验证图对，比较一次原图推理和两种固定两视图策略。用 CPU 推理，运行依赖为 Python、NumPy 2、Pillow、PyTorch 2.6 或更新版。将图像与标签归档放在 `P3/depth_exposure/runtime/archives/LLRGBD-real.zip`。将权重放在本目录的 `runtime/LISU_LLRGBD_real_best.pth.tar`，将固定版本的模型定义放在 `runtime/models.py`。命令支持显式指定三个输入的路径。[官方数据与权重](https://github.com/noahzn/LISU#download-datasets) · [模型定义固定版本](https://github.com/noahzn/LISU/blob/99b5fc7ef60b6663179ecf9a6e3994ccfa1b8541/models.py)

从仓库根目录运行。

```bash
python -B P3/segmentation_lighting/run.py infer --threads 8
python -B P3/segmentation_lighting/run.py analyze
```

离线复算使用 `results/confusions.json` 中的逐图混淆矩阵，无需模型和数据归档。逐图像素转移和原图错误统计保存在 `results/per_image.csv`。

## 两视图错误定位先导

这项先导固定原图预测作为误差目标。100 对低照/正常图分别运行 O、Flip 和 Gamma，按全图、真值边界和内部分层。每图按像素风险排序后取 AURC，再对图等权。低照固定两视图原类支持度的 AURC 为 0.16596，原图熵为 0.17447；95% 区间按图配对，房间独立性未知。[先导汇总](results/risk_pilot/summary.json) · [逐图结果](results/risk_pilot/per_image.csv) · [外部确认设计](../../doc/下一轮双轨实验细则.md)

从仓库根目录执行下面的命令，可在 CPU 上用逐图表核对汇总中的全部指标和已登记配对区间。初次 AMD 推理和归档 CPU 推理的低照分歧像素计数相差 7，原始计数均保存在汇总中。

```bash
python -B P3/segmentation_lighting/replay_risk_pilot.py
```

重推脚本位于 [risk_pilot.py](risk_pilot.py)。在具有对应 PyTorch GPU 环境、模型与原始归档的机器上从仓库根目录运行，脚本会核实三个输入的哈希，新输出写入本实验的 runtime/risk_replay/。
