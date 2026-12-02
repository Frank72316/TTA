# 局部亮度细节与米制深度精度的跨房间复验

> **状态：`completed`** · 2026-12-02

在同一模型和数据集上，复验选择性削弱高频亮度细节的效果。[一页报告](report.md) · [评分前的协议](protocol.md) · [按房间冻结的 131 帧](frames.csv) · [逐房间结果](room_metrics.csv) · [配对区间](summary.csv)

## 从已发布数值复算

在完整仓库的根目录执行，需要 Python 3、NumPy；绘图另需 Matplotlib。统计脚本读取逐房间像素误差和，核验场景互斥、五种策略的有效像素、均值融合的误差界，重建汇总和区间。

```bash
S=directions/depth-metric/experiments/detail_scene_replication
python -B "$S/analyze.py"
python -B "$S/plot.py"
```

## 从 RGB-D 输入复现

使用与发现阶段相同的 Asus 项目环境，从仓库根目录执行。CPU 运行只加载本地权重。每个房间有三张唯一视觉输入，三张预测可以评价原图、两种单独修改图及两种双视图平均。五种策略中原图和单独修改图的部署成本各为一次前向。

```bash
S=directions/depth-metric/experiments/detail_scene_replication
PY=/home/shenc/tta_geometry_specificity_asus/runtime/bin/python
export NYU_DATA=/home/shenc/tta_depth_adaptive/data
export DEPTH_DETAIL_REPLICATION_CACHE=/home/data/users/shenc/tta_depth_detail_scene_replication_v1
"$PY" -B "$S/freeze.py"
bash "$S/asus.sh" --limit 2
bash "$S/asus.sh"
"$PY" -B "$S/analyze.py"
"$PY" -B "$S/replay_pixels.py"
"$PY" -B "$S/replay_discovery.py"
```

首次运行生成按冻结哈希隔离的逐视图 FP32 深度缓存。重跑时同时校验模型输入和预测哈希。逐帧评价用配准深度 PNG 的毫米值转换到米，保留发布版已补全的像素。按具体房间汇总，比较值用毫米。文件 `per_frame.csv` 保存有效掩膜哈希、误差和与阈值命中数，`audit.csv` 保存处理器实际使用的输入与各张预测的哈希，`dose.csv` 保存每帧两组修改的位置和强度统计。`smoke_runtime.json` 与 `runtime.json` 分记热身两帧和后续全量调用，实际新增前向数应相加。
