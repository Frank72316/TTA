# 细节削弱与单目深度的绝对精度

问题与选样见 [冻结方案](protocol.md)，本次的主要结果见 [中文报告](report.md)。每张照片用 Depth Anything V2 Metric Indoor Small 预测距离，与 NYU 发布深度图逐像素比较。按相同原图的 84 个具体房间配对评价。每种融合方案在部署时需两次推理。

## 复现

在 Asus 原项目环境下，从仓库根目录运行以下命令。模型与原数据位置沿用 `spatial_tta/cue_selectivity/depth`。推理阶段核验归档和权重散列、84 个 RGB 原图模型输入及原图输出散列，各场的原图误差与有效像素数必须复现历史值。前两帧额外检查两种真实输入改变量的直方图及其位置。

```bash
cd P3/depth_detail_accuracy
bash asus.sh freeze
bash asus.sh infer
/home/shenc/tta_geometry_specificity_asus/runtime/bin/python analyze.py
```

只复算统计可在完整仓库内使用有 NumPy 的 Python，运行 `python P3/depth_detail_accuracy/analyze.py`。新预测缓存默认写入 `/home/data/users/shenc/tta_depth_detail_accuracy_v1/<freeze_sha256>/`；NYU 数据与本地模型位于 `/home/shenc/tta_depth_adaptive/data/`，原图深度缓存位于 `/home/data/users/shenc/tta_junction_ownership_v1/`。可分别通过 DEPTH_DETAIL_CACHE、NYU_DATA、JUNCTION_CACHE 指定路径。

## 产物

- `frames.csv` 与 `freeze.json` 固定场景、权重、干预脚本和历史基线。
- `dose.csv` 记录两位置集合的修改像素、能量和方向连贯度。`audit.csv` 记录每幅模型输入及预测的散列，`runtime.json` 给出实际计算及缓存命中。
- `per_frame.csv` 有每房间、每策略的有效像素数，以及绝对误差和、平方误差和、绝对相对误差和、δ1 正确像素数。所有连续量由未对齐尺度的米制预测计算。误差指标均先按帧计算再跨房间等权平均。
