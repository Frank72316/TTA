# 冻结质量评分器与方向

`from models.scorers import build`。对同一张照片的等尺寸视图调用 `build("brisque")(views)` 或 `build("secondary")(views)`。每个元素是原始尺寸的 H×W×3、uint8 RGB 数组。两条路径均返回 Python 浮点列表，值越大表示模型评价质量越好。整体策略的参数和盲评统计详见上层协议。

| 项目 | 主模型 BRISQUE | 第二模型 PaQ-2-PiQ |
|---|---|---|
| 输入与推理 | 先明确转 BGR，再调用 OpenCV 4.10.0 QualityBRISQUE 官方实现。库内转灰度，提取空间自然统计特征，由冻结的回归器评分。输出为 100 减 OpenCV 原生分。 | IQA-PyTorch 发布的 PaQ-2-PiQ ResNet18，整张 RGB 除以 255，范围 [0,1]，保留原尺寸，取覆盖全图的 ROI。FP32 前向，冻结 BatchNorm 和 Dropout。 |
| 权重与训练 | OpenCV 发布的 LIVE-R2 SVR 参数和特征范围。训练监督来自 LIVE-R2 人工失真图的人评。 | IQA-PyTorch 发布的 P2P_RoIPoolModel 权重。论文描述训练图来自 LIVE-FB（也称 FLIVE），使用真实失真网络图像/局部人评；LIVE-FB 与 BRISQUE 使用的 LIVE-R2 是两个库。 |
| 确认集解释 | 公开训练说明未列入 KADID、TID2013 的 MOS。LIVE-R2 和 TID2013 共享部分参考场景，TID2013 只能称跨评分库/失真复验。 | 已发布训练说明中未使用 KADID/TID2013 的人评。未逐内容排查 ImageNet 或 FLIVE 和测试图的交集。 |
| 重复与速度 | 512×384 校准图 CPU 单线程预热后约 14.4 ms/视图。 | 相同校准图、批量 5、CPU 单线程预热后约 125.4 ms/视图。 |

校准只使用按种子生成的非评价测试图。两模型连续六次重算分数完全一致，重复图的结果相同。运行环境为 Asus CPU、NumPy、OpenCV contrib 4.10.0.84、PyTorch 2.5.1、torchvision 0.20.1。首次权重读取、数据解码和生成视图时间另计。[校准原始数值](calibration.json)

## 输入与网络复核

IQA-PyTorch 通用推理入口把 RGB 张量限制到 [0,1]。PaQ-2-PiQ 的 forward 将此张量直接传给卷积骨干。本文遵循这条公开路径；训练加载器或其他网络可能使用不同的预处理。我们从固定上游文件中原样加载两个网络类的方法、严格载入相同完整参数，以三种分辨率共九个独立 uint8 测试图直接比较输出。两份实现在 Asus CPU 的最大绝对分差为 0。接入固定权重时跳过了 ImageNet 初始权重下载，所有骨干参数随后均被质量模型的已训练权重覆盖。[上游前向](https://github.com/chaofengc/IQA-PyTorch/blob/a1ea1472e500e78014d69d08efbfd256deaa7cd1/pyiqa/archs/paq2piq_arch.py) · [张量输入范围](https://github.com/chaofengc/IQA-PyTorch/blob/a1ea1472e500e78014d69d08efbfd256deaa7cd1/pyiqa/models/inference_model.py) · [复核原始分数](upstream_check.json)

## 来源

- OpenCV 明确列出了 LIVE-R2 训练来源及 TID2008 评测。固定版本的两份 YAML 与 SHA-256 见 scorers.py 和 calibration.json。[官方文档](https://docs.opencv.org/4.10.0/d8/d99/classcv_1_1quality_1_1QualityBRISQUE.html) · [官方权重](https://github.com/opencv/opencv_contrib/tree/4.10.0/modules/quality/samples)
- PaQ-2-PiQ 作者描述了 LIVE-FB 的图像、图块与人工评分，公开了模型框架。本实验采用 IQA-PyTorch 提供的整图推理实现及转换权重。[作者项目](https://baidut.github.io/PaQ-2-PiQ/) · [固定权重](https://huggingface.co/chaofengc/IQA-PyTorch-Weights/blob/f480f1d8f73dfa374670097cb4098d4a13704165/P2P_RoIPoolModel-fit.10.bs.120-ca69882e.pth)
- Bosse 等人明确提醒 LIVE 与 TID2013 的参考图像有重合，评价时应区分不同人评数据库与未见内容两种泛化。[原文 IV 节](https://iphome.hhi.de/samek/pdf/BosTIP18.pdf)

## Asus 复现

从本目录运行，权重和 OpenCV contrib 轮子写入独立路径。scorers.py 每次构造评分器时验证权重散列。若网络要求使用 Hugging Face 镜像，可下载同一提交的同名文件后由 prepare.py 逐项核对。BRISQUE 得分按官方实现截在 [0,100]，端点的精确同分应保留。

```bash
PY=/home/shenc/tta_geometry_specificity_asus/runtime/bin/python
export IQA_ASSETS=/home/shenc/tta_quality_iqa/assets
export PYTHONPATH=/home/shenc/tta_quality_iqa/pkg:/home/data/users/shenc/zhangyc/tta_pilot/.venv/lib/python3.10/site-packages
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 IQA_TORCH_THREADS=1
"$PY" -m pip install --target /home/shenc/tta_quality_iqa/pkg --no-deps opencv-contrib-python-headless==4.10.0.84
"$PY" prepare.py
"$PY" smoke.py --out calibration.json
"$PY" check_upstream.py
```
