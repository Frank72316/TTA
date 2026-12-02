# 原始内容重合审计

**TID2013 的 25 张母图中，有 19 张能配准到 LIVE 的参考照片。** 这影响用 LIVE 训练的 BRISQUE 做外库复核。可以对 TID 的新失真版本评价跨库表现，但若检验是否推广到未曾用于该模型训练的数据内容，须把这些同源照片单列。KADID 与 TID 的全部 2,025 组母图比较中没有达到匹配门槛。全部比较都没有读取失真版本、模型输出或人评。[TID2013 原论文及参考图来源](https://www.ponomarenko.info/papers/tid2013.pdf) · [此前关于 LIVE/TID 同源的实证讨论](https://iphome.hhi.de/samek/pdf/BosTIP18.pdf)

| 比较 | 母图数 | 跨库配对数 | 匹配数 |
|---|---|---:|---:|
| KADID 对 TID | 81 × 25 | 2,025 | 0 |
| KADID 对 LIVE | 81 × 29 | 2,349 | 0 |
| TID 对 LIVE | 25 × 29 | 725 | 19 |
| 裁剪、非等比缩放和 JPEG 的已知同图正控 | 三个库按序每六张取一张 | 24 | 24 |

TID 中未检出 LIVE 对应照片的编号为 **01、02、07、12、15、25**。其中 25 是作者人工构造的参考图案。剩余六张的分析仅作已知训练内容重合的敏感性检验。未匹配表示本算法未发现足量、可配准的对应点，同一场景大幅换角度、局部重拍、很小的裁片仍可能漏检。

## 判定和记录

长边超过 512 像素时按比例缩小，在灰度图取最多 600 个 SIFT 特征。单向两近邻比低于 0.72 时保留候选，再限制每个目标点最多出现一次。估计仿射变换时采用 RANSAC，重投影容忍 2.5 像素。判定同源要求灰度栅格完全相同，或同时满足三个条件：至少 15 个内点、目标点凸包覆盖目标画面至少 8%、配准后有效区域的灰度相关至少 0.80。19 个 TID/LIVE 匹配中，最小配准相关为 0.984。正控对同一图先裁去周边、缩放为 300×260，再进行质量 75 的 JPEG 编解码。

按图机器表为 [tid_status.csv](tid_status.csv)。`tid_ref_id` 是 1 至 25 的整数，`live_match` 和 `kadid_match` 的 1 表示匹配，0 表示无达到门槛的配对。所有配对含特征数、内点数、匹配面积和灰度相关，见 [KADID–TID](KADID_TID.csv)、[KADID–LIVE](KADID_LIVE_refs.csv)、[TID–LIVE](TID_LIVE_refs.csv) 和[正控](positive_controls.csv)。另附[文件与灰度图哈希](reference_hashes.csv)。

## 复跑

使用 Python 3.10、NumPy、OpenCV 4.13.0。KADID 的 81 张参考图在本次审计中取自公开参考图镜像，已逐文件核对 SHA-256 与主实验所用完整 ZIP 中的原件全部相同。TID 参考图取自主实验归档。LIVE 对照使用 DnCNN 作者在其复原基准中发布的 29 张 LIVE1 参考图，版本为 `e93b27812d3ff523a3a79d19e5e50d233d7a8d0a`，只作母图身份比对。[KADID 作者数据页](https://database.mmsp-kn.de/kadid-10k-database.html) · [DnCNN 参考照片](https://github.com/cszn/DnCNN/tree/e93b27812d3ff523a3a79d19e5e50d233d7a8d0a/testsets/LIVE1) · [LIVE 官方说明](https://live.ece.utexas.edu/research/quality/subjective.htm)

```bash
python audit.py --kadid /path/to/kadid10k/images --tid /path/to/TID2013/reference_images --live /path/to/DnCNN/testsets/LIVE1 --out ./audit_results
python summarize.py --out ./audit_results
```
