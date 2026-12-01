# P4 分割轨 · BDD100K 恶劣驾驶条件

2026-12-01 · 输入与评分冻结方案

本轮用本地 OpenDataLab BDD100K 的 10K 语义分割子集做外部确认。模型固定为 Cityscapes 微调的 SegFormer-B5。主要比较仍是用单图熵和用原图、翻转两视图对原预测类别的平均支持度给出的风险，定位同一张原图的错误。分割风险以像素错误为损失，主增益为逐图等权 AURC(熵) − AURC(两视图支持度风险)。[原双轨细则](../../doc/下一轮双轨实验细则.md) · [BDD100K 论文](https://openaccess.thecvf.com/content_CVPR_2020/html/Yu_BDD100K_A_Diverse_Driving_Dataset_for_Heterogeneous_Multitask_Learning_CVPR_2020_paper.html)

## 输入和分组

- 使用语义分割的官方训练 7,000 张、验证 1,000 张。原图 JPEG 与像素标注 PNG 在 1280×720 原生网格按完整帧 ID 一一配对。类别为 Cityscapes train ID 0–18，255 为 void。官方测试集缺公开掩码。
- 以发布数据的天气、时段元数据确定纳入。夜间优先归入 night，其他已标注的 rainy、snowy、foggy 按天气纳入。保留原始属性供交叉诊断。未纳入帧和属性缺项留在完整清单。正式主表汇总纳入的图，条件分层属探索分析。
- 官方检测属性无法关联至官方语义验证集，本轮留出从原语义训练集里独立冻结。先按 ID 的前八位及完全相同的解码 RGB 合并样本簇，再按簇内数量最多的纳入条件分层，以种子 20261130 的散列顺序约 2:1 分出开发集和留出集。官方语义验证集保留在输入审计。公开数据里的视频字段缺失，文件名前缀是聚簇代理，区间按该层级解释。报告有效簇数、最大簇占比和未纳入数。
- 从排序后的开发清单取第一张图做 O/F/G 冒烟。严格按短边 768、640、512 顺序，首个成功档冻结。只用训练图选择惩罚和完成拟合，验证评分以通过真实开发冒烟及开发拟合锁为前提。

[官方数据与格式](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst) · [本地归档来源](https://opendatalab.com/OpenDataLab/BDD100K/download)

## 评测

沿用双轨细则的 O/F/G 变换、像素同分期望、单图强基线 S、同预算 B 和显式分歧 C、开发集五折与整簇配对 bootstrap。边界取四邻类别接口再向合法区域膨胀 2 或 4 步。本轮数据的评测层为全图、真值边界和内部。输出逐图、逐簇结果、风险–覆盖曲线、可复算同分组统计、融合后的混淆矩阵、改对改错计数，以及实际推理预算。每张图的误差目标都固定为原图预测。BDD100K 的夜、雨、雪、雾属于自然采样，按最终实测样本量和聚簇层级解释。ACDC 的辨识困难掩码和正常条件对应图不进入本轮指标。

## 计算入口

BDD100K 复用 ACDC 实现的模型和评分代码。传入 `--dataset bdd100k`，独立使用本目录的审计、缓存和结果路径。原图和掩码 ZIP 在 `runtime/data/`，保留来源目录和散列。各阶段的输入审计与运行记录确定实际模型、环境、文件簇数与耗时。BDD100K 输入与输出不与 NYU 共用缓存。

- `python -B -m P4.seg_acdc.infer smoke --dataset bdd100k --manifest <audit>/split_manifest.tsv --rgb <rgb.zip> --out <smoke.json>`
- `python -B -m P4.seg_acdc.evaluate prepare --dataset bdd100k --audit <audit> --smoke <smoke.json> --cache <cache> --rgb <rgb.zip> --labels <mask.zip> --split train`
- `python -B -m P4.seg_acdc.evaluate fit --dataset bdd100k --audit <audit> --smoke <smoke.json> --cache <cache> --out <fit.json>`
- 验证缓存使用同一 prepare 命令的 `--split val --fit <fit.json>` 参数，验证评分使用 `score --fit <fit.json> --out <results>` 和同一组模型、审计、冒烟与缓存参数。
- `python -B -m P4.seg_acdc.evaluate replay --out <results>` 在 CPU 复算结果表。
