# 失真图上的细节位置与人评排序

本次实际执行 [中型冻结修订](medium.md)。完整实验使用两个数据库、两类共有失真、两个盲评质量模型。问题、图表、推断单位和计算账本集中在 [report.md](report.md)。原大型设计保存于 [protocol.md](protocol.md)。整套标注与内容清单用于确认出处，正式评分只包含中型修订的图像。

## 复现

在仓库根目录运行。离线重算只需已发布的小表和 Python 3、NumPy、SciPy，验收仅用标准库。图表另外使用 Matplotlib。

```bash
cd quality_tta/distortion_cues
python analyze.py
python verify.py
python plot.py
```

Asus 的原始失真图、参考图和模型均已在缓存，读 [数据准备](data/README.md)、[模型配置与源实现检验](models/README.md) 可在新环境重建。默认 `IQA_DATA=/home/data/users/shenc/tta_quality_cues_v1`，统一 CSV 中的 path 指向实际图像，更换主机时先由 data/prepare.py 在目标数据目录生成清单。`IQA_ASSETS=/home/shenc/tta_quality_iqa/assets` 仅存模型权重。以下入口固定使用 CPU 并仅读两个失真类型，首次计算 10,600 个模型分数；命中同签名逐图缓存时直接复用。每个缓存文件对应一个参考内容及一个失真类型的五个等级。BRISQUE 与 PaQ-2-PiQ 输出均已转为高分代表质量好。

```bash
bash asus.sh check
bash asus.sh score brisque kadid 4
bash asus.sh score secondary kadid 3
bash asus.sh score brisque tid 4
bash asus.sh score secondary tid 3
bash asus.sh export
bash asus.sh analyze
python verify.py
```

`run.py` 保留了缩样前的评分与缓存格式，正常入口 `medium.py` 在读取与导出两端都固定为 2 类。历史批次耗时、前向数与重跑命中保存在 timing.csv（每个分片单独计时）；这份记录也含修订前已完成的处理。计数单位为每模型对一幅图的一个渲染版本评分，核函数模型和卷积网络在成本解释上分开。一次双视图部署只用两分。

## 表格口径

- [逐图原始分](scores.csv.gz) 每行一个数据库、图像、模型，共 2,120 行，O 和四个变体均为原生模型分。quality 是该失真图的发布人评。inputs.csv.gz 记录同图配对区域的方向连贯度、更新像素数与输入 RMS。
- [主指标](primary.csv) 中 `measure=noise/blur` 为连贯处削弱减杂乱处削弱，`interaction` 为前两个差之差；`pairs=all` 是冻结主口径，另列相邻等级、人评分差达量表长度 10% 两种敏感性。external_live_unmatched 是未匹配到 LIVE 训练参考来源的六图子集。
- [人评排序与转移](strategy_summary.csv) 的 accuracy 是参考内容等权百分比，gain_vs_O 单位为百分点。各策略先平均原图及一个变体的分数，再比较图像。per_reference.csv.gz 和 direct_transitions.csv 可对账每个参考的正确、同分、错误及去向；changed_pairs.csv.gz 为两种削弱处理实际改变判定的同类图对。
- [训练来源与母图核验](data/reference_overlap/README.md) 记载两套评测库和 LIVE 参考图的真实配准结果。对质量模型的测试时适配与依靠受控失真构造排序任务的相关研究见 [Roy 等，ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Roy_Test_Time_Adaptation_for_Blind_Image_Quality_Assessment_ICCV_2023_paper.pdf)。本实验前向期间始终冻结模型，标注仅用于评价原始失真图。
