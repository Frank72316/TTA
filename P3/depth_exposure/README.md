# 同场景不同曝光下的平移 TTA

比较单目米制深度在固定照明、不同曝光时长下的 TTA 收益，并用留出场景检验按原图亮度启停 TTA 的效果。

[实验报告](report.md) · [实验协议](protocol.md) · [输入清单及校验和](results/input_audit.csv)

## 复算

从仓库根目录运行。已有逐图指标时只需要 NumPy 与 Pillow。

```bash
python -B P3/depth_exposure/run.py analyze
```

从头推理还需 PyTorch 和 Transformers。本次使用 CPU 版 PyTorch 2.15.0 与 Transformers 5.24.1。依据输入清单中的 `archive_url` 获取 27 个 ThirdSize 归档，核对 `archive_sha256`，以 `年份-原文件名` 保存在 `P3/depth_exposure/runtime/archives/`。从模型固定版本下载 `config.json`、`preprocessor_config.json`、`model.safetensors` 至 `P3/depth_exposure/runtime/model/`。推理入口自动对照 P3 的模型文件校验和。[固定模型版本](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf/tree/8078d68a9c75a972131914f6afd0c1723be0da7f)

```bash
python -B P3/depth_exposure/run.py audit
python -B P3/depth_exposure/run.py infer --device cpu --threads 8
```

可用 `--out` 将复算写入独立结果目录，使用已归档的逐图指标时将 `per_frame.csv` 与 `environment.json` 一并放入该目录。
