# BDD100K 输入与划分验收

2026-12-01 · 从用户提供的 `OpenDataLab___BDD100K/raw/BDD100K.tar.gz` 中取出 10K 图像、语义分割和两版场景属性 ZIP。原始 TAR 为 67,667,079,388 字节。四个子包的 MD5 均与 BDD100K 发布方一致，子包 SHA-256 和原始成员路径见 `runtime/audit/audit.json`。 [官方归档清单](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst)

| 子包 | 本地文件 | 用途 |
| --- | --- | --- |
| 10K Images | `runtime/data/bdd100k_images_10k.zip` | `bdd100k/images/10k/{split}/*.jpg`，1280×720 原图 |
| Segmentation | `runtime/data/bdd100k_sem_seg_labels_trainval.zip` | `bdd100k/labels/sem_seg/masks/{split}/*.png`，19 类与 void |
| Detection 2020 Labels | `runtime/data/bdd100k_det_20_labels_trainval.zip` | 两个官方检测划分的 `weather`、`timeofday`、`scene` |
| Labels | `runtime/data/bdd100k_labels_release.zip` | 两个旧版检测划分的属性，用于复核 |

验收完成 7,000 张官方语义 train 和 1,000 张官方语义 val 的 RGB 与单通道语义标签配对。所有 8,000 对都能解码，网格为 1280×720，标签值为 0–18 或 255。语义 RLE 的 `videoName` 和 `frameIndex` 在 8,000 帧均为空。 [类别、掩码及属性定义](https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst)

按完整帧 ID 跨两个检测划分拼接元数据。路径保留原档的大小写，十六进制 ID 统一小写并拒绝其重复。两版官方检测属性覆盖同样的 3,426 张，天气、时段、场景和原检测划分完全一致。3,426 张全部来自官方语义 train。官方语义 train 另有 3,574 张缺属性，官方语义 val 的 1,000 张全部缺属性。给定本地发布包，官方语义 val 只能列入库存核验。 [项目库中的独立缺项记录](https://github.com/bdd100k/bdd100k/discussions/171)

在官方语义 train 中先选 night，剩下仅选已知非夜时段的 rainy、snowy 和 foggy。一张标记 rainy 的图时段未定义，排除。官方语义原 train 和 val 共享 35 个八位十六进制前缀。在全部库存按相同前缀或完全相同的解码 RGB 合并，发现一条重复图记录，原 train/val 无完全相同 RGB。前缀只作为保守的聚簇代理，真实路线与采集批次的独立性仍无法核实。

自定义开发与留出按簇主导天气分层，同票用天气名排序。每层按 `seed:weather:cluster` 的 SHA-256 排序，种子为 20261130，取最接近三分之一的簇作留出。两个集合没有交叉帧 ID、簇或相同 RGB 像素。每侧只有一张雾图，雾行仅供描述。

| 自定义划分 | 图 | 簇 | 夜 | 雨 | 雪 | 雾 | 最大簇 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 开发 | 430 | 411 | 91 | 161 | 177 | 1 | 4 |
| 留出 | 212 | 207 | 46 | 79 | 86 | 1 | 2 |

冻结清单 SHA-256 为 `0233db9d052c226701b4cabe5d7bf39879a57c75648aa480e44f9a3bc896afa4`。按 ID 排序的首张开发图为 `023d0f3c-564e6d31`。统计范围是已核实属性的 BDD100K 子集，未覆盖数据属性缺失帧。此验收只处理输入，没有运行模型。

## 复算命令

使用 Python 3.11 或更新版本和 Pillow。从仓库根目录运行，输出到一个新目录。

```bash
python -B P4/seg_bdd/audit_inputs.py \
  --rgb P4/seg_bdd/runtime/data/bdd100k_images_10k.zip \
  --labels P4/seg_bdd/runtime/data/bdd100k_sem_seg_labels_trainval.zip \
  --attributes P4/seg_bdd/runtime/data/bdd100k_det_20_labels_trainval.zip \
  --legacy-attributes P4/seg_bdd/runtime/data/bdd100k_labels_release.zip \
  --original-tar OpenDataLab___BDD100K/raw/BDD100K.tar.gz \
  --out P4/seg_bdd/runtime/audit_recompute
```

`inventory.tsv` 列出 8,000 对及纳入原因。`split_manifest.tsv` 固定 642 张及其开发或留出分配。`inputs.sha256` 包含四个 ZIP 与逐图文件 SHA-256。`audit.json` 汇总覆盖、分组和清单哈希。
