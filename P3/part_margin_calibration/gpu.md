# RX 9060 XT 本机验收

## 环境与材料

Windows 原生 Python 3.12.14 使用 `2.9.1+rocm7.2.1` 的 PyTorch，HIP 为 `7.2.53211-158bd99533`。`torch.cuda` 枚举到 AMD Radeon RX 9060 XT，显存 15.92 GiB。在桌面沙盒内启动第一个 HIP kernel 时，`amdhip64_7.dll` 出现 `0xC0000005`，切到本机沙盒外进程复核。冻结 LISU 的 FP32 单图输出有 76,800 个像素，GPU 与 CPU 的类别预测逐项一致，概率最大绝对差为 5.78×10⁻⁶。4×4 矩阵乘法逐项一致。[交接中的设备核验](../../doc/细粒度TTA实验交接.md)

HPS 源码沿用 `866735ecaae999fa714bd9edfa05aa2672669ee3`，`img_score.py` 的 SHA-256 与 P2 记录相同。HPS v2.1 和 CLIP 权重按历史 revision 下载，评分入口在加载前核对两个 SHA-256。CUB 全归档的字节数、MD5 和 SHA-256 均与历史登记一致。192 张冻结 JPEG 全部通过 `inputs.csv` 的逐文件 SHA-256 校验。下载的代码、权重和照片位于被 Git 忽略的 `runtime/`。[上游 HPS 源码](https://github.com/tgxs002/HPSv2/tree/866735ecaae999fa714bd9edfa05aa2672669ee3) · [Caltech CUB 归档](https://data.caltech.edu/records/65de6-vp158) · [历史权重哈希](../../P2/part_conditioned_tta/environment.json)

## 裁窗几何与目视核验

每个部位取同一边长的三个方窗。边长取照片短边的 30%，按历史规则取整。居中窗使用原部位坐标，左右窗水平移动该边长的 ±15%。沿用 RGB 128 灰色填边。冠、翼各检查 192 张原图对应的 576 个窗口坐标。两类窗各有 576 个有效关键点，96 个图对每道部位题均同时覆盖 A/B 的全部三窗。384 个居中窗的坐标与历史记录逐项一致。每张图同一题的三个窗边界均不同。鸟冠有 84 个窗填边，最大比例 31.82%，翼窗没有填边。[完整几何汇总](view_geometry.json)

从四个经哈希核验的先导 JPEG 实际生成并目视检查 24 个窗。四张图的头冠和所选翅羽区域在所有三窗中都能定位，侧移保留了可见羽毛。这里的目视检查保留了全部四张图，颜色标签和模型得分未用于筛选。这一检查限于先导的四张照片，全样本覆盖数表示标注关键点的几何可见性。

## 历史输入核对

C001/C002 的预处理定义和 32 行 token 哈希与旧运行一致。Windows 环境的 16 个视觉张量在历史评分表中各记两次，32 行浮点张量哈希均不同。将实际张量反归一化并按历史方法舍入至 8 位，与 P2 的 16 张同口径输入预览逐值比较。2,408,448 个 RGB 通道值里有 24 个相差 1，其余相同。该比较度量预览像素差，浮点张量和 GPU 分差另行核对。[历史预览](../../P2/part_conditioned_tta/smoke)

## HPS 小批评分结果

在 C001/C002 的四张开发照片上，32 条 FP16 旧评分和 24 条同部位评分均为有限值。相对历史 RTX 4090 缓存，32 条单图评分的最大绝对变化为 0.0001221，16 个 A−B 分差的最大绝对变化同为 0.0001221。16 个旧窗及原图的排序全部一致，其中四个原图分差的方向均保持。新窗的 24 个关键点均在窗内，三窗去重核算为每题 12 次视觉前向。全量同后端评分使用 AMD 原图分差作为评价参考。[逐条旧评分对账](results/gpu_smoke/legacy_comparison.csv) · [逐题排序核验](results/gpu_smoke/legacy_margins.csv) · [RGB 通道对账](results/gpu_smoke/legacy_display_diff.csv) · [新窗评分](results/gpu_smoke/same_part_scores.csv)

两题共享的 12 个旧窗耗时 0.374 s，24 个同部位窗耗时 0.767 s。联合运行复用居中窗，含四个原图参考共 32 次视觉前向、四次文本前向，峰值已分配显存 5.57 GiB。完整耗时 58.9 s，包含导入、文件校验和加载，两套裁窗的视觉计时均使用已初始化模型。先导规模只用于核验流程。[运行统计](results/gpu_smoke/run.json) · [软件与输入环境](results/gpu_smoke/environment.json)

## 全量同后端评分

96 个图对的 192 张照片均在同一 AMD 环境评分，共 1,536 条原图和旧窗评分、1,152 条同部位评分。旧评分的 token 哈希匹配 1,536/1,536。与历史 GPU 缓存对照，旧窗和原图的 A−B 排序一致 764/768，原图题一致 191/192，最大分差偏移为 0.0004883。先导的 32 个旧评分、24 个同部位评分及 24 个几何记录在全量中逐行复现。[全量评分与运行记录](results/gpu_full)

两道题共用旧窗的 576 次视觉前向耗时 17.75 s。同部位两题共 1,152 次，耗时 35.47 s，单题各 576 次，分别耗时 17.74 s 和 17.73 s。192 个原图参考共耗时 7.73 s，包括首个视觉前向的初始化开销。联合运行实际使用 1,535 次视觉前向，其中图像 8862 的历史画心窗与右移翅窗张量相同，和居中部位窗一样共用特征。整次运行耗时 107.14 s，峰值已分配显存 5.58 GiB。[全量 GPU 计时](results/gpu_full/run.json)

## 复算和评分入口

仓库根目录执行。`runtime/vendor/` 解包冻结 HPS 源码，`runtime/weights/` 放两份冻结权重，`runtime/data/images/` 放原 JPEG，目录结构沿用 `inputs.csv`。小批量可指定任意 `--data` 原件目录，并重复 `--pair C001` 参数指定开发图对。独立依赖目录由 `--packages` 追加到现有 Python 路径，保留已安装的 ROCm PyTorch。

```powershell
$ttaRepo = (Get-Location).ProviderPath
$ttaStudy = Join-Path $ttaRepo 'P3/part_margin_calibration'
$ttaPython = 'G:\environments\tta-rocm721\venv\Scripts\python.exe'
& $ttaPython -B (Join-Path $ttaStudy 'views.py')
& $ttaPython -B (Join-Path $ttaStudy 'gpu_score.py') --pair C001 --pair C002
& $ttaPython -B (Join-Path $ttaStudy 'gpu_score.py') --all --out (Join-Path $ttaStudy 'runtime/gpu_full')
```

评分复用历史提示词、三种旧窗裁剪和 HPS 预处理，默认单图和单文本批量，FP16 自动混合精度。先写 `legacy_scores.csv`、`legacy_comparison.csv` 和 `legacy_margins.csv`。随后保存 `same_part_scores.csv`、`same_part_geometry.csv`、实际输入图、运行统计和软件环境。完成标记 `run.json` 包含环境及分析输入的 SHA-256，下一次成功运行使用单独的 `--out` 目录。两套三窗都按单题三次视觉前向比较。两题合计时，三旧窗可共用，同部位窗每图最多六次视觉前向。联合验收会复用两套视图中相同的输入张量，并单列包含原图的实际前向数。各套独立预算的视觉时间用该套使用的张量实测时间加总，共用窗分别计入两套。时间包含单图传输与同步，不含获得部位坐标的人工成本。
