# NYU 深度跳变轨

84 个历史房间、每间一帧。冻结米制深度模型在全分辨率上的 GT 跳变定位，见 [冻结规则](protocol.md)。截至本轮，这些场景只支持开发集机制分析。

原图 BF1 为 37.57%。加强相对削弱，明暗的边界 F1 提高 0.726 个百分点 [0.369, 1.107]，色度提高 0.796 [0.406, 1.201]。预设的两者差为 **−0.069 个百分点 [−0.576, 0.456]**。相对原图，两个加强方案的差分别为 +0.088 [−0.079, 0.264]、+0.064 [−0.113, 0.235] 个百分点，两个削弱方案分别降低 0.638 与 0.731 个百分点。这里能识别削弱造成的损失，仍缺少加强能超越原图的证据。每种选择分别和原图等权融合。

| 第二个视图 | 该视图单独推理相对原图的预测绝对位移 | 等权融合相对原图的落差边界 BF1 变化 | 等权融合相对原图的全图 MAE 变化 |
|---|---:|---:|---:|
| 加强明暗 | 37.69 mm | +0.088 pp | +2.06 mm |
| 削弱明暗 | 48.04 mm | −0.638 pp | +3.80 mm |
| 加强色度 | 42.51 mm | +0.064 pp | −0.68 mm |
| 削弱色度 | 64.20 mm | −0.731 pp | +0.86 mm |

原图 MAE 为 635.06 mm。误差行的正差表示偏差扩大。每个房间先平均其 GT 有效像素，再等权汇总。84 帧有 239951 个有效 GT 深度跳变锚点。模型实际输入上，反归一化至 0–255 后，四个视图相对原图的 RMS 中位数分别为 2.804、2.804、2.810、2.810。每个实际输入的字节和推理日志一致。

## 复现

Asus 从现有仓库根目录运行。有 84 张已核对散列的原图缓存和 336 个新增前向，使用 CPU FP32。正式运行耗时 147.2 秒，计入读图、渲染、缓存、推理和计分。

```bash
cd spatial_tta/cue_selectivity/depth
bash asus.sh freeze
bash asus.sh score
bash asus.sh analyze
export PYTHONPATH=/home/shenc/tta_depth_adaptive/runtime_junction_cv:/home/data/users/shenc/zhangyc/tta_pilot/.venv/lib/python3.10/site-packages
PY=/home/shenc/tta_geometry_specificity_asus/runtime/bin/python
"$PY" input_audit.py
"$PY" verify.py
```

只需本目录、上一级的 cue_views.py 以及 NumPy 即可运行 `python verify.py`，复核已导出数据的分母、边界匹配计数、主对比和配对区间。全量命令需要原项目模型、数据和 inference 环境。NYU 下载包和三个模型文件的 SHA256、帧清单与分析代码哈希见 freeze.json。CACHE 的默认路径和模型参数见 run.py，正式预测缓存目录和实测耗时见 run.json。若复用既有缓存，score 会记录当次缓存命中与耗时。

每个房间×5 张输入的日志见 view_audit.csv，整图干预与模型输入张量的 RMS 分别在 render_audit.csv、model_input_energy.csv。原图和各变量分别推理的逐帧 BF1/MAE、两视图结果见 per_frame.csv。房间配对主差保存在 interaction.csv，主次指标的区间在 summary.csv。所有指标均以场景为样本单位。
