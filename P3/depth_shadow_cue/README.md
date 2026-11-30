# 模拟阴影与局部深度落差

[中文报告](report.md) · [预测前协议](protocol.md) · [图像示例](example.jpg) · [冻结签名](freeze.json)

固定 Depth Anything V2 Metric Indoor Small 的 FP32 权重和部署预处理，在 NYU 开发场景上模拟成像线索干预，全部条件共享深度真值。基线提交为 `12889f2`。从旧的 128 帧中取每个 scene 按 frame_id 排序的首帧，得到 95 帧。先用 GT 在固定线两侧建立 13,965 个候选位置并冻结，再推理。3,935 个近等深、557 个真实跳变进入分层主表；6,869 个中间深度差和 2,604 个窗口有效性或内部均匀度不合格的位置保留在覆盖表。每场两极性等权，各有效场景等权。样本均已用于早期开发，当前干预和评价端点是新的。

## 运行

在 Asus 实际目录执行，Python 3.10、PyTorch 2.5.1+cu124、Transformers 4.46.0。所需输入为 `/home/shenc/tta_depth_adaptive/data/nyu-depth-png.zip` 与其中同级 `model/` 下的冻结权重。本次自动选中空闲的物理 2 号 RTX 4090，以 UUID 绑定。模型就绪后完成 760 次前向（每帧八个视图，含图像构造、I/O 和保存共 53.15 秒），首次运行缓存命中 0。设备、权重哈希和预测缓存目录见 [run.json](run.json)。

```bash
cd /home/shenc/tta_depth_adaptive/P3/depth_shadow_cue
bash asus.sh freeze
bash asus.sh predict
bash asus.sh analyze
PYTHONPATH=/home/data/users/shenc/zhangyc/tta_pilot/.venv/lib/python3.10/site-packages OPENBLAS_NUM_THREADS=1 \
  /home/shenc/tta_geometry_specificity_asus/runtime/bin/python -B verify.py
```

已有完整缓存时可直接执行最后两个分析步骤，新增前向为零。更换原始数据根目录用 `NYU_DATA`，更换新实验缓存根目录用 `SHADOW_CACHE`。每帧完整预测在 Asus 的 `/home/data/users/shenc/tta_shadow_cue_v1/<frame_id>.npz`。复跑在本实验目录生成表和图；如需保留首次计时，用独立副本。只在本地检查统计与重画区间图，用 NumPy、Matplotlib 执行 `python -B verify.py` 即可。

## 怎样核对

- [场景与帧](frames.csv)、[全部点位与真值分组](points.csv)、[分母](coverage.json)。对每个竖线两侧 5×5 窗取同一有效像素的均深，右减左，单位 mm。GT 仅用于冻结评估点、计算误差。推理区域及条带与类别无关。
- [逐点原始落差](point_results.csv.gz) 中 `shadow_0_single` 为极性 0 下的条带预测，`uniform` 为逐极性匹配的均匀调暗对照，`gamma` 为单个提亮视图，`tta` 为逐像素平均后的结果。先在每个极性算绝对误差再平均。单独反转条带是另一种输入干预，反转时区域内和外部的明暗都随之变化。
- [输入核查](input_audit.csv) 中线性平均亮度的最大匹配误差在量化前为 2.78×10⁻¹⁷，转回 8-bit 后为 0.000468（线性亮度满量程 1）。[视图哈希](view_audit.csv) 保存全部 760 条实际模型输入张量与深度图签名。
- [逐场表](per_scene.csv) 和 [配对区间](summary.csv) 中 `extra_gain` 是“模拟阴影下的 TTA 收益减去均匀对照下的收益”。`shadow_harm` 是单视图额外误差。`polarity_change_*_mm` 是反转前后预测落差的绝对变化。`contrast_added_*` 为按亮侧定向的对数亮度对比增量，无长度单位。`flat_minus_jump` 始终先在同一场景内做差。
- [实例数值](example.csv) 对应同一张图的两个冻结点。便携复算独立检查单/双视图落差、8 项误差指标 × 3 个分层或直接对照的点估计和区间端点；本次最大差异约 1.71×10⁻¹³ mm。
