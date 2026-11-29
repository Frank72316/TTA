# 低照度与正常照度下的语义分割 TTA

[实验报告](report.md) · [跨任务候选项目与实验设计](../../doc/TTA跨任务实验.md)

用 LISU 的 LLRGBD-real checkpoint 和官方 100 个验证图对，比较一次原图推理和两种固定两视图策略。用 CPU 推理，运行依赖为 Python、NumPy 2、Pillow、PyTorch 2.6 或更新版。将图像与标签归档放在 `P3/depth_exposure/runtime/archives/LLRGBD-real.zip`。将权重放在本目录的 `runtime/LISU_LLRGBD_real_best.pth.tar`，将固定版本的模型定义放在 `runtime/models.py`。命令支持显式指定三个输入的路径。[官方数据与权重](https://github.com/noahzn/LISU#download-datasets) · [模型定义固定版本](https://github.com/noahzn/LISU/blob/99b5fc7ef60b6663179ecf9a6e3994ccfa1b8541/models.py)

从仓库根目录运行。

```bash
python -B P3/segmentation_lighting/run.py infer --threads 8
python -B P3/segmentation_lighting/run.py analyze
```

离线复算使用 `results/confusions.json` 中的逐图混淆矩阵，无需模型和数据归档。逐图像素转移和原图错误统计保存在 `results/per_image.csv`。
