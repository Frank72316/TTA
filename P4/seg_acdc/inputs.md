# ACDC 数据验收

2026-12-01 · ACDC 采用 ETH 提供的匿名 RGB 与语义标注。本地已取得 BDD100K 并用于本轮分割，ACDC 的正式清单和簇数有待实档核验。ETH 许可要求数据从 ETH 获取，用户已确认接受条款。官方匿名 RGB 包为 15.6 GB，包含恶劣图与正常参考图，语义标签包为 127 MB。 [官方下载页](https://acdc.vision.ee.ethz.ch/download) · [官方包清单](https://acdc.vision.ee.ethz.ch/api/packages) · [ETH 许可条款](https://acdc.vision.ee.ethz.ch/license)

## 验收命令

在支持 Python 3.11 或更新版本且已安装 Pillow 的环境中运行以下命令。两个路径可指向官方 ZIP，也可指向同一个含有 `rgb_anon/` 和 `gt/` 的解压目录。输出目录必须是新路径。

```bash
python -B P4/seg_acdc/audit_inputs.py \
  --rgb /data/ACDC/rgb_anon_trainvaltest.zip \
  --labels /data/ACDC/gt_trainval.zip \
  --out P4/seg_acdc/runtime/acdc_audit
```

- 保持官方 `weather/split/sequence/frame` 目录结构。验收 1,600 张 train 和 406 张 val，其中 night val 有 106 张，其他天气各 100 张。逐帧检查 1920×1080 RGB、Cityscapes `*_gt_labelTrainIds.png`、ACDC `*_gt_invIds.png` 的配对、格式和文件哈希。 [ACDC 划分与语义标注](https://arxiv.org/html/2104.13395v5#S3.SS3)
- RGB 包包含对应正常图时，验收器会自动识别 `train_ref`、`val_ref` 下的 `*_rgb_ref_anon.png`。正常图单独提供时使用 `--references`。提供的正常图应全量匹配，缺少任何一对会终止验收。正常参考图只用于核验独立性和聚簇。 [Refign 的 ACDC 原始路径读取代码](https://github.com/brdav/refign/blob/main/data_modules/datasets/acdc.py#L55-L83)
- 可选 `--routes` 和 `--reference-map` 接收有来源的制表符分隔文件，表头各为 `sequence_id`、`route_id` 和 `frame_id`、`reference_id`。在同一 split 内按录制序列、已知同路线和共享参考图合并簇；发现跨 split 共享 frame、序列、路线、参考 ID 或完全相同的 RGB 像素时终止。解码像素哈希可检出 PNG 元数据不同的同一图像。`audit.json` 报告可核验的聚簇层级、覆盖和最大簇占比。GPS 路线依据来自作者划分说明，实际输入没有路线表时按可见序列和可核验参考关系聚簇。 [ACDC 录制与地理划分](https://arxiv.org/html/2104.13395v5#S3.SS2)
- `split_manifest.tsv` 记录样本标识、输入相对路径、逐文件 SHA-256、参考 ID 和簇 ID。`inputs.sha256` 每行首列是 SHA-256，第二列是逻辑路径，`image/`、`label/`、`semantic_mask/` 和 `reference/` 后的路径相对于对应 ZIP 或目录，`source/` 后为 ZIP 或元数据文件。`audit.json` 记录清单及哈希表的 SHA-256。验收只核对输入，正式 val 的预测和统计依照分割轨冻结流程执行。

已用临时合成 PNG 和 ZIP 核对目录与归档清单一致、序列簇能经共享参考图和路线合并、清单哈希一致、跨划分重叠和输入缺失会终止。真实 ACDC 样本尚待验收。
