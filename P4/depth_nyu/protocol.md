# P4 · NYU 米制深度复验协议

2026-12-01 · 冻结第二轨的输入、坐标和推理。主比较、拟合和判定条件见 [双轨实验细则](../../doc/下一轮双轨实验细则.md)。

## 固定样本

| 用途 | 帧 | 官方拍摄序列 | 最大序列帧数 | 历史使用 |
| --- | ---: | ---: | ---: | --- |
| 开发 | 128 | 95 | 3 | P3 的原 128 帧 |
| 留出 | 218 | 84 | 6 | 已用于 P3 平移实验，本轮评价新的错误定位端点 |

开发与留出的帧和拍摄序列均无交集。源场景表覆盖 NYU 的 654 张官方测试图和 215 个拍摄序列，ZIP 的 0 基文件编号加一得到 MATLAB 索引。冻结脚本逐行核对两个历史帧表、官方场景编号、归档 RGB 与深度图的配对及官方 `testNdxs`。固定版本、下载源和归档哈希见 [来源锁](source_lock.json)、[输入校验和](inputs.sha256)与[评测清单](split_manifest.csv)。

[开发样本](../../P3/depth_adaptive_budget/frames.csv) · [留出样本](../../P3/depth_pairing_scene_holdout/frames.csv) · [官方场景表的提取说明](../../P3/depth_pairing_scene_holdout/README.md)

## 模型、三视图与有效域

- 使用 Depth Anything V2 Metric Indoor Small 固定快照 `8078d68a9c75a972131914f6afd0c1723be0da7f`。逐个验证 3 个快照文件。使用 Transformers 4.46.0 的 `DPTImageProcessor`、底层 eval 模型、单帧 FP32，关闭 TF32，沿用权重配置的 20 m 标度。[权重快照](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf/tree/8078d68a9c75a972131914f6afd0c1723be0da7f)
- O 沿用固定处理器的宽高比保持、14 倍数网格、Pillow bicubic 和归一化。F 对 O 的处理后张量横向倒序。G 对解码 RGB 每通道应用 `round(255 × (v / 255)^0.6)`，再经 O 的处理器。
- 每张输出经 `bicubic, align_corners=False` 还原至 480×640，F 结果在该网格横向逆对齐。O/F/G 和真值统一取原图坐标 `x ∈ [26,614)`、`y ∈ [0,480)`，沿用 P3 窗口，占原图 91.875%。为统一处理器、设备和数值记录，三视图全部重推。
- 真值 PNG 的整数毫米在 float64 中除以 1000。共同窗内仅有限且位于 (0,10] m 的真值参与评分。保留缺测和范围外原值并计数。FP32 预测的有限值最低截至 10⁻⁶ m，记录截断和插值后高于 10 m 的像素数。预测非有限值保留并登记为失败，整批停止进入评分。所有策略共享真值掩码，按模型给出的米制单位评价。

## 验收与复跑

小数组核对几何往返、Gamma 1.0 恒等及正深度截断。实测验收固定开发清单按 frame 排序的前两帧，记录模型输入尺寸、张量哈希、同设备重复推理和 CPU/GPU 数值差。同设备重复结果的最大绝对差阈值为 10⁻⁵ m。每批新推理先用一张合成输入预热。单视图和各两视图耗时按同帧对应处理、推理、同步和逆对齐时间累加，另计解码及缓存 I/O。记录中位数、P90、峰值显存、模型调用和缓存命中。输入亮度为 RGB 加权 luma，色度代理量为通道最大与最小值之差的均值，梯度能量为相邻 luma 差平方的水平和竖直均值之和。

从仓库根目录运行。Python 需支持目标 GPU，并可用 SciPy 与 Transformers 4.46.0。预装依赖目录可通过输入核验及推理命令的 `--packages` 参数引入。默认归档和官方 split 位于本目录 `runtime/data/`，模型复用 `P3/depth_exposure/runtime/model/`。可使用 `--archive`、`--split-file` 与 `--model` 指定已核验的其他目录。

```sh
python -B P4/depth_nyu/inputs.py manifest
python -B P4/depth_nyu/inputs.py verify
python -B P4/depth_nyu/infer.py geometry
python -B P4/depth_nyu/infer.py smoke --device cuda
python -B P4/depth_nyu/infer.py infer --split dev --device cuda
```

`synthetic-smoke` 单列在运行日志，可在下载期间检查固定权重和设备。进入留出推理前完成开发推理和拟合，生成含 `development_run_sha256`、`manifest_sha256`、`inference_signature`、`fit_sha256` 的审阅锁，并显式传入 `--split holdout --review-lock FILE --fit FILE`。预处理、推理代码、协议或环境变化时采用新输出目录并重新验收。缓存复验核对锁和数组签名，保留首次成功的完成标记。

默认缓存位于 `runtime/cache/`。每帧保存 `original`、`flip`、`gamma` 三个 FP32 米制图、`truth` FP64 米制图和 `provenance` JSON，像素阵列均为 480×588。每帧约 5.39 MiB，开发约 689 MiB、留出约 1.15 GiB，另计归档与临时文件。完成时生成逐缓存哈希、逐视图审计、环境签名和完成标记。基础预算为开发 384 次、留出 654 次前向，另计验收和预热。
