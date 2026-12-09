# 超像素选择与单视图米制深度

> **状态：`completed`** · 2026-12-10

本实验用同一批 NYU 房间检验区域划分和区域内操作。主比较是按真实超像素选位置和按错位超像素选位置之间的米制深度误差差值。语义边界为同图探索性对照。[报告](report.md) · [预注册协议](protocol.md) · [冻结清单](frames.csv) · [渲染实现](views.py)

## 直接复算

从仓库根目录运行，深度统计和独立核验使用 CPU。分割汇总使用 NumPy、SciPy、Pillow、OpenCV 和仓库既有边界评价实现。输入表为 `per_frame.csv`、`per_frame_seg.csv`、`dose.csv` 及两阶段运行记录。前两张表可通过帧 ID、干预名与源 RGB 哈希对应；像素与房间的统计分母分别保存在表内。

```bash
S=directions/depth-metric/experiments/superpixel_detail_filter
python -B "$S/analyze.py"
python -B "$S/seg_run.py" --analyze
python -B "$S/verify.py"
```

## 从图像重新运行

需本地 NYU RGB-D 归档、NYU40 类别标签与两个冻结模型。协议散列覆盖清单、渲染、推理、两套评价入口和引用的历史冻结文件。在 Asus 原项目环境执行（源码从仓库根目录同步）。在其他设备上先用 `nvidia-smi` 查可用 UUID，替换以下值。每条分支先运行两间房，剩余房间按清单续跑。

```bash
cd /home/shenc/tta_depth_adaptive/directions/depth-metric/experiments/superpixel_detail_filter
PY=/home/shenc/tta_geometry_specificity_asus/runtime/bin/python
mkdir -p runtime/wheels
"$PY" -m pip install --no-deps --target runtime/wheels scikit-image==0.24.0 lazy-loader==0.4
export NYU_DATA=/home/shenc/tta_depth_adaptive/data SEG_ASSETS=/home/shenc/tta_cue_seg_inputs
export SUPERPIXEL_CACHE=/home/data/users/shenc/tta_spx_depth_v1
bash asus.sh freeze.py
bash asus.sh views.py
export CUDA_VISIBLE_DEVICES=GPU-eff704a9-58a2-0aba-670d-6267c5a7381d
bash asus.sh run.py --smoke && bash asus.sh run.py --full
export CUDA_VISIBLE_DEVICES=GPU-f7738e57-b66d-e630-5ab4-ae0afd8e84d3
bash asus.sh seg_run.py --smoke && bash asus.sh seg_run.py --full
bash asus.sh analyze.py
bash asus.sh seg_run.py --analyze
bash asus.sh verify.py
bash asus.sh verify.py --replay-inputs
bash asus.sh partition_alignment.py
bash asus.sh figure.py
```

深度轨按模型输入和输出哈希续用 FP32 预测，分割轨按房间续用预测计分。运行硬件、实际新增前向、冒烟命中和时间分别在 `run_smoke.json`、`run_full.json`、`smoke_runtime_seg.json`、`runtime_seg.json`。图像、像素预测及额外依赖保留在 Git 忽略的运行区或 Asus 数据盘。协议指纹中的 PDF 哈希标识所依据的文档版本。
