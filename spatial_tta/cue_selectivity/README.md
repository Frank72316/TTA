# 两种空间真值能否预告哪种 TTA 值得用？

同一套 84 张 NYU 室内照片，每个房间一张。2D 目标是定位人工标出的**物体类别边界**。2.5D 目标是定位相邻像素物距变化达到 10% 的**深度跳变**。本目录用相同强度分别提高或降低特定空间尺度上明暗与颜色的对比，测试图像线索、模型敏感性和空间任务表现之间的关系。冻结前提及解释见 [研究定位](research.md)、[总协议](protocol.md)，实测结果见 [中文报告](report.md)。

## 读取结果

| 想复核什么 | 文件 |
|---|---|
| 一张实际照片、两种输入成分及两套真值 | [cue_example.png](cue_example.png)，对照图中的两种梯度各自按 98.5 百分位显示；计算使用原始数值。 |
| 每房间两种输入线索与两种空间真值的对应 | [逐场输入读数](evidence_scenes.csv) · [83 个双重可评房间的统计](evidence_summary.json) |
| 每房间两任务的配对差与跨任务交互 | [逐房间交互](both_tasks_scenes.csv) · [原图和等预算对照](both_tasks_summary.csv) |
| 单视图及融合后相对真值的表现、实际计算量、输入哈希 | [二维实验](seg/) · [米制深度实验](depth/) |
| 输入分解与反向干预 | [cue_views.py](cue_views.py) · [每图有效剂量](depth/render_audit.csv) |

## 复算

下载本目录即可重算两任务的对照及比较区间。只需 NumPy。脚本核对同图同场、两轨冻结散列，从匹配边界的计数重建 F1，检查输入关联分解，然后才做 10000 次同房间配对 bootstrap。运行位置为仓库根目录。

```bash
python spatial_tta/cue_selectivity/compare.py
```

在本项目的 Asus 环境重做解码、评分和统计可用以下命令。固定的 NYU 归档在 `/home/shenc/tta_depth_adaptive/data/nyu-depth-png.zip`，深度模型在同目录的 `model/`。语义资源目录为 `/home/shenc/tta_cue_seg_inputs/`，其中 `jsd_labels40.mat` 来自已发布的 NYU40 标签，`segformer/` 存冻结的模型文件。两任务加载 RGB 图像，评价阶段才使用标注。[NYU 官方说明](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) · [40 类标签来源](https://github.com/ankurhanda/nyuv2-meta-data/blob/master/labels40.mat) · [分割权重](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/tree/489d5cd81a0b59fab9b7ea758d3548ebe99677da) · [米制权重](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf/tree/8078d68a9c75a972131914f6afd0c1723be0da7f)

```bash
cd /home/shenc/tta_depth_adaptive/spatial_tta/cue_selectivity
export PYTHONPATH=/home/shenc/tta_depth_adaptive/runtime_junction_cv:/home/data/users/shenc/zhangyc/tta_pilot/.venv/lib/python3.10/site-packages
PY=/home/shenc/tta_geometry_specificity_asus/runtime/bin/python
export OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
"$PY" evidence.py --archive /home/shenc/tta_depth_adaptive/data/nyu-depth-png.zip --labels /home/shenc/tta_cue_seg_inputs/jsd_labels40.mat
bash depth/asus.sh freeze
bash depth/asus.sh score
bash depth/asus.sh analyze
bash seg/asus.sh freeze
for shard in 0 1 2 3 4 5; do bash seg/asus.sh score --shard "$shard" --shards 6 & done
wait
bash seg/asus.sh analyze
"$PY" compare.py
```

完整重新冻结及前向需要历史清单、权重和归档。实际 CPU FP32 环境与散列见各轨 freeze.json、运行记录和 README。能量匹配在整数输出前的原图通道内严格成立，官方调整图像尺寸、归一化和量化后有小幅差异，两轨均附实际模型输入审计。
