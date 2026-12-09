# 同剂量的超像素轮廓与内部干预

> **状态：`completed`** · 2026-12-10

用同一张 NYU 照片上的超像素轮廓和内部作为完全分离的两种编辑位置，分别削弱或增强高频亮度。主指标是削弱轮廓与削弱内部的整图深度 MAE 之差，二维类别边界 F1 是探索性对照。[中文报告](report.md) · [协议](protocol.md) · [房间清单](frames.csv) · [配对区间](summary.csv)

## CPU 复算

从仓库根目录运行。统计脚本读取两份逐房间表，保留同一房间的全部输入条件，按 10,000 次配对重采样重建汇总；安装 NumPy 即可复算。另设像素级审计，需在有原始数据和原实验图像依赖的环境执行。

```bash
S=directions/depth-metric/experiments/superpixel_rim_core
python -B "$S/analyze.py"
python -B "$S/diagnostics.py"
# 结果图另需 Matplotlib
python -B "$S/plot_results.py"
# Asus 上直接从原图核对修改位置、符号、直方图、两任务的全部输入哈希
bash "$S/asus.sh" replay_inputs.py
```

## 重新生成模型结果

复用相邻实验的 NYU 归档、米制深度和语义模型、NYU40 标注及隔离的 scikit-image 0.24.0 环境。若首次配置 Asus 运行区，依赖安装及本地文件位置见[上一轮复现说明](../superpixel_detail_filter/README.md)。两条推理分支可同时运行。换设备需重新记录 UUID，并确认与历史基线的核验通过。

```bash
cd /home/shenc/tta_depth_adaptive/directions/depth-metric/experiments/superpixel_rim_core
export NYU_DATA=/home/shenc/tta_depth_adaptive/data
export SEG_ASSETS=/home/shenc/tta_cue_seg_inputs
bash asus.sh freeze.py
bash asus.sh views.py
export CUDA_VISIBLE_DEVICES=GPU-eff704a9-58a2-0aba-670d-6267c5a7381d
bash asus.sh run.py depth --smoke && bash asus.sh run.py depth --full
export CUDA_VISIBLE_DEVICES=GPU-f7738e57-b66d-e630-5ab4-ae0afd8e84d3
bash asus.sh run.py seg --smoke && bash asus.sh run.py seg --full
bash asus.sh analyze.py
bash asus.sh replay_inputs.py
bash asus.sh figure.py
```

各条件都是单张 RGB、单次模型前向；九个条件分别测量。缓存命中和首次前向按轨道及阶段累计。只有带有效参考边界的房间进入语义边界统计。理解两模型指标时，分别用毫米和 F1 百分点。
