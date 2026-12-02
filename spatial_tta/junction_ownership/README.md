# 全图 T 形轮廓与二维、米制前后判断

本目录包含独立冻结的两条探索实验。问题、阈值、数据来源和评价顺序见 [protocol.md](protocol.md)，结论见 [report.md](report.md)。仓库起点为 `660eb537a5cde1d6fc20ad6c193824aa41421add`。方案从亮度线段的方向与终止关系构造一个带朝向的位置。无需识别物体，无需分类置信度。图层身份和传感器深度只用于造真值、验收和计分。

## Asus 复现

从仓库根目录进入本目录。原运行使用下面的脚本和 Asus CPU。它依赖原仓库的 HPS v2.1、Depth Anything V2 Metric Indoor Small 和 NYU 数据环境。将 `CUDA_VISIBLE_DEVICES` 置空可复现 FP32 CPU 路径。布局、各场景位点、像素哈希及模型文件哈希随仓库保存。首次重新生成全图 PNG、完整深度图及断点文件需要可写的缓存目录。

```bash
cd spatial_tta/junction_ownership
export CUDA_VISIBLE_DEVICES=''
export JUNCTION_CACHE=/home/data/users/shenc/tta_junction_ownership_v1
bash asus.sh freeze
bash asus.sh 2d
bash asus.sh depth
bash asus.sh analyze
bash asus.sh verify
bash asus.sh illustrate
```

正式运行时两条评分命令在独立进程中并行，每路 8 个 CPU 线程。已有像素缓存时可直接运行 `analyze`。只带本目录即可运行 `python verify.py` 独立重算判定和转移（Python 3、NumPy、OpenCV 4.10.0.84），无需 NYU 图像、权重或 GPU。校验冻结文件依赖逐字节一致的换行符。若需重现首次推理开销，请改用空的 `JUNCTION_CACHE`；续跑计时会写入当次运行的命中数。

## 输入、环境与文件

- 2D 输入由 `junction.py` 中固定种子的双条带布局直接生成。控制 48 个布局，两种图层顺序。数据列 `front` 是在前条带的索引。
- 2.5D 来自 `P3/depth_pairing_scene_holdout/frames.csv`。按具体房间取最小帧 ID。Asus 的 `NYU_DATA` 缺省为 `/home/shenc/tta_depth_adaptive/data`，其中有 `nyu-depth-png.zip` 和 `model/`。归档和模型文件与已有环境逐项比对 SHA256。
- Asus 脚本使用项目的 Python、已有 HPS 环境及独立的 OpenCV 4.10.0.84。异机运行可直接设置 `NYU_DATA`、`HPS_CODE`（含 `score.py` 和其依赖）、`HPS_PILOT`（已有权重缓存）及 `JUNCTION_CACHE`，按脚本顺序执行 `run.py`。HPS 和米制模型版本、FP32、实际耗时见 `2d_run.json` 和 `depth_run.json`。
- `layouts.csv`、`frames.csv`、`sites.csv`、`inputs.csv` 是冻结输入。每图三列对应原图 O、柄所在侧局部失焦 stem、相反侧失焦 cap。三幅图保持相同画布。`example_2d.jpg` 与 `example_depth.jpg` 是两项冻结的首例，原图上的短线标记推测的方向。
- `scores_2d.csv` 每个视觉输入一行，含两条原始分数。`depth_audit.csv` 记录每张输入张量及其深度输出哈希，深度数组在 Asus 缓存。`site_predictions.csv` 记录每处传感器真值及三种策略各自的米制预测差（均换算为毫米），使用冻结的同一组像素。
- `paired_2d.csv`、`paired_depth.csv` 分开存储逐布局、逐场景结果。`summary.csv` 的正确率及配对差均已乘以 100，MAE 的负差表示前一策略少错。`verification.json` 在相同的原始分数上重算 2D，按点复查场景聚合，另列检测器几何审计和零事件上界。
