# 2D 语义分割与类别交界

同一张 NYU 室内照片交给两个任务模型。此目录对应 2D 轨，冻结的 SegFormer-B0 使用单幅 RGB。主指标检验中尺度亮度和色度细节增强、减弱之后，模型划出的类别交界与 NYU40 人工标注之间的距离。

**结果**（84 个房间各一帧，单位为 BF1 分，满分 100）。亮度增强减弱化为 −0.037 [−0.270, +0.209]，色度增强减弱化为 −0.408 [−0.734, −0.094]。两者之差为 **+0.371 [−0.018, +0.803]**，预设猜测为负。相对固定原图的 8.301 分，原图＋色度弱化平均多 0.210 分 [0.030, 0.402]，属于辅助结果。在配方中，原图和一个增强视图各算一次，先平均概率再判定类别。

| 第二视图 | 融合 BF1 | 融合后 25 类子集像素正确率 | 单个增强视图相对原图的平均概率总变差距离 |
|---|---:|---:|---:|
| 仅原图 | 8.301 | 72.08% | 0 |
| 亮度细节增强 | 8.243 | 71.89% | 0.0379 |
| 亮度细节减弱 | 8.280 | 72.18% | 0.0415 |
| 色度细节增强 | 8.103 | 71.91% | 0.0514 |
| 色度细节减弱 | 8.511 | 72.29% | 0.0528 |

模型对色度操作的预测变化更大。主比较仍允许 −0.018 至 +0.803 分的亮度相对色度优势，未复现预设的色度细节增强优势。模型原生词表为 ADE20K 150 类。25 类辅助精度仅用于跨词表中含义明确的对应类，覆盖本批 82.62% 的有效标签像素。BF1 要求界面两侧的像素都有标签，且预测边界在 2 像素容差内。NYU40 标签有大量无标注窄带，每帧可评的直接类界起点中位 865 个（范围 2–4,707），涉及 void 的界面中位数为 9,637；BF1 的绝对值只能在这个端点下解读。[首帧原图与边界审计](first_frame_audit.jpg) · [逐帧覆盖](coverage.csv)

## 复算与复跑

在 Asus 仓库的本目录内运行以下命令。模型快照存于环境变量 `SEG_ASSETS` 下的 segformer 目录，语义标注文件与它同级。数据发布者提供 NYU 标签，Ankur Handa 发布了此处使用的 NYU40 整理版。权重与标签的 SHA-256 会在冻结阶段逐一核对。[NYU 官方说明](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) · [NYU40 源文件](https://github.com/ankurhanda/nyuv2-meta-data/blob/b92d15c506876dada1ac4086938e30ebc4deb49b/labels40.mat) · [NVIDIA 模型快照](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/tree/489d5cd81a0b59fab9b7ea758d3548ebe99677da)

```bash
cd /home/shenc/tta_depth_adaptive/spatial_tta/cue_selectivity/seg
export SEG_ASSETS=/home/shenc/tta_cue_seg_inputs
export SEG_CACHE=/home/shenc/tta_cue_seg_cache_v1
bash asus.sh freeze
seq 0 5 | xargs -P 6 -I@ bash asus.sh score --shards 6 --shard @
bash asus.sh analyze
# 另行检查 GT 与 void 的界面数量，不需要模型
PYTHONPATH=/home/data/users/shenc/zhangyc/tta_pilot/.venv/lib/python3.10/site-packages /home/shenc/tta_geometry_specificity_asus/runtime/bin/python -B audit_boundaries.py
```

初次配置异机可下载固定快照中的 config.json、preprocessor_config.json 和 model.safetensors，以及上述 labels40.mat（另存为 jsd_labels40.mat）。NYU RGB zip 的路径、来源与文件校验沿用仓库 P3/depth_adaptive_budget。为保留首次运行记录，可在另一个工作副本复现。

84×5=420 次实际前向，0 缓存命中，Asus CPU FP32 六个独立分片并行，每分片四线程、14 帧，单分片 44.2–51.7 秒。一个融合方案部署只需 2 次前向。单图全部结果存在断点文件中，run.py analyze 可只读断点文件复算。逐帧得分与预测类别图哈希见 per_frame.csv，增量见 contrasts.csv，房间 bootstrap 区间见 summary.csv。response_tv 衡量增强视图本身的概率变化，同一 view 的 single、tta 行保留同一原始读数。等权融合后的概率总变差恰好为该值的一半。view_audit.csv 的 model_rms 字段是在实际归一化输入张量上测得。
