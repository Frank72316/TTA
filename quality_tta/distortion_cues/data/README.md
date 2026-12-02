# 影像、人评及评分方向

KADID-10k 的每组内容包含 25 种失真、每种 5 档。作者以人类对相对于参考图的降质程度的判断生成标签，`dmos.csv` 公布的 1–5 分中**越高质量越好**。本实验沿用发布的十进制数值，保留同分。该数据库向研究社区开放，作者要求发表结果时引用 Lin、Hosu、Saupe，QoMEX 2019。[作者说明及下载](https://database.mmsp-kn.de/kadid-10k-database.html)

TID2013 v1.0 的每组内容有 24 种失真、每种 5 档。原压缩包的 `mos_with_names.txt` 将 0–9 的人评 MOS 和具体 BMP 名配对，**越高质量越好**。作者说明共有 971 次主观实验，报告要求引用 Ponomarenko 等的数据库论文。[作者说明及下载](https://www.ponomarenko.info/tid2013.htm)

两库采用不同量表，保留各自的原始分数精度。清单中的 dist 从 1 开始，代表各库自己的失真编码。level 是发布者设定的强度编号，不能用这个编号代替人评。参考照片、失真照片和压缩包留在数据盘；公开目录保留清单、散列与研究代码。

## 实际使用的数据文件

KADID 使用固定版本的公开 ZIP 镜像，逐文件核对官方发布的 PNG 命名及原生 `dmos.csv`。TID 使用作者站点的 RAR。Asus 缓存位置为 `/home/data/users/shenc/tta_quality_cues_v1`。[KADID 镜像版本](https://huggingface.co/datasets/myzhao1999/kadid10k/tree/251f5882d7c6f5072b37dae3f16a0ba6babf6c75)

在可写数据目录执行下列命令。设置脚本所在位置后，使用带 Pillow、Requests 的 Python 3。可用 RARLAB unrar 或 Ubuntu unrar-nonfree 解压 TID 包；旧 libarchive 对部分 RAR 算法的支持不完整。

```bash
DATA=/home/data/users/shenc/tta_quality_cues_v1
CODE=/path/to/TTA/quality_tta/distortion_cues/data
mkdir -p "$DATA" && cd "$DATA"
python "$CODE/fetch.py" 'https://hf-mirror.com/datasets/myzhao1999/kadid10k/resolve/251f5882d7c6f5072b37dae3f16a0ba6babf6c75/kadid10k.zip' kadid10k.zip 3067408471 --sha256 fe59ace86a2525d5785ff011a2119fa88839e0329f5029f7b23994727efd185c
python "$CODE/fetch.py" 'https://www.ponomarenko.info/tid2013/tid2013.rar' tid2013.rar 957680241 --sha256 5e35cb0065f96e2b7ba69006c79d91529fe74e16076e96fa3837ff2b770d8edb
unzip -nq kadid10k.zip -d kadid
mkdir -p tid
unrar x -o+ -idq tid2013.rar 'distorted_images/*' 'reference_images/*' mos_with_names.txt tid/
python "$CODE/prepare.py" kadid --root "$DATA/kadid" --out "$DATA" --archive "$DATA/kadid10k.zip"
python "$CODE/prepare.py" tid --root "$DATA/tid" --out "$DATA" --archive "$DATA/tid2013.rar"
```

prepare.py 核验冻结清单的原图与失真文件名、图像 ID、人工质量量表、完整因子组合和唯一键。随后完整解码每一幅图、核对尺寸并记录文件内容哈希。`*_manifest.csv` 含 Asus 宿主绝对路径，换机器时用相同脚本按新缓存位置生成。对原始压缩包、标签、逐图散列和清单的摘要见两个 audit.json。

| 数据库 | 失真图 | 参考图 | 实际人评分范围 | 完整解码 |
|---|---:|---:|---:|---:|
| KADID-10k | 10,125 | 81 | 1.00–4.93 | 10,206/10,206 |
| TID2013 | 3,000 | 25 | 0.24242–7.21429 | 3,025/3,025 |

两库实际图片均为 512×384。跨库参考内容检查所用的 81 和 25 张源图，与最终评分时用的参考文件逐图 SHA-256 完全一致。[参考内容核验](reference_overlap/README.md) · [KADID 核验](kadid_audit.json) · [TID 核验](tid_audit.json)
