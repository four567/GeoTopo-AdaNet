# GeoTopo-AdaNet

面向云遮挡条件下海陆分割的岸线拓扑引导无监督域适应方法。

GeoTopo-AdaNet 基于 MMSegmentation 1.2.2 和 SegFormer MiT-B2。训练使用有海陆标签的清晰源域影像，以及与其空间配准、无训练标签的含云目标域影像。推理时只需一张目标域 RGB 影像。

- 几何分支从 MiT-B2 第一阶段特征预测岸线边界、带符号距离、方向和组件归属。组件头使用 8 个可交换槽和 1 个 Void 槽。
- **TSA** 在 F2、F3 两个尺度聚合可靠的岸线组件上下文，再写回空间特征。
- **CACR-CA** 在解码端让像素查询海、岸、陆组件令牌，利用组件关系约束注意力。
- **EMA 域适应**使用可靠性加权的目标域伪标签，并在已配准的源、目标影像之间计算特征对齐损失。

## 安装环境

训练配置按单 GPU 运行。先在服务器环境中装好与 CUDA 匹配的 PyTorch 和 torchvision，再在本仓库根目录执行以下命令。MMCV 需包含编译算子，版本要求见 [requirements/mminstall.txt](requirements/mminstall.txt)。

```bash
python -m pip install openmim
mim install "mmengine==0.10.7" "mmcv==2.1.0"
python -m pip install -e .
python -m pip install rasterio ftfy regex
```

如需安装兼容的 MMCV，请参考 [MMSegmentation 环境安装说明](docs/en/get_started.md)。MiT-B2 的 ImageNet-1K 初始化权重由[主配置](configs/sentinel2/geotopo_adanet.py)指定。

## 准备配对数据

将 `pair_manifest.csv` 放在**仓库根目录**。影像与标签可放在子目录，CSV 中的路径相对于仓库根目录。仓库不附带真实训练数据、配对清单或训练 checkpoint。

```csv
pair_id,block_id,region,split,source_image,source_label,source_date,target_image,target_date,target_label,cloud_fraction
```

| 字段或数据 | 要求 |
| --- | --- |
| `pair_id`、`block_id`、`region` | 唯一配对 ID、地理块 ID 和研究区 ID。地理块用于隔离不同数据划分。 |
| `split` | `train`、`val` 或 `test`。训练读取源域标签，选模读取源域验证标签，最终评估读取目标域测试标签。训练行的 `target_label` 留空。 |
| `source_date`、`target_date` | 日期格式为 `YYYY-MM-DD`，同一配对的采集日期相差不超过 15 天。 |
| RGB 影像 | 原始反射率 GeoTIFF，前三个波段依次为 R、G、B，采用整数存储和 10 m 投影网格。配对影像的 CRS、仿射变换和栅格尺寸一致。 |
| 标签 | 与对应影像共用网格的单波段栅格。海洋为 `0`，陆地为 `1`，忽略为 `255`。 |
| `cloud_fraction` | 可选的云覆盖面积比例，取值范围为 `[0,1]`。留空的样本仍计入整体和区域统计。 |

训练裁剪为 512×512，验证、测试与单图推理使用 512×512 图块。预检会检查数据路径、配对网格、标签网格，以及同一研究区内跨集合图块足迹的 1.28 km 间距。真实影像的残余配准误差需由数据制作记录确认。

```bash
python tools/validate_geotopo_manifest.py
```

## 训练

```bash
python tools/train.py configs/sentinel2/geotopo_adanet.py
```

完整模型默认训练 40,000 次迭代，每次读取 4 对源域和目标域图块。优化器为 AdamW，编码器基础学习率为 6e-5，解码头基础学习率为 6e-4，采用余弦退火调度。默认随机种子为 42。每 1,000 次迭代在源域验证集上按 mIoU 选择 checkpoint。

| [实验配置](configs/sentinel2/) | 用途 |
| --- | --- |
| `geotopo_source_only.py` | 仅源域监督的 SegFormer 基线 |
| `geotopo_ema.py` | 采用教师置信度筛选的 EMA 自训练基线 |
| `geotopo_geometry_control.py` | 保留几何监督、可靠伪监督和配对对齐，关闭 TSA 与 CACR-CA |
| `geotopo_tsa_only.py` | 在几何对照上启用 TSA |
| `geotopo_cacr_only.py` | 在几何对照上启用 CACR-CA |
| `geotopo_adanet.py` | 完整模型 |
| `geotopo_holdout_r01.py` | 使用 R02、R03 训练和选模，在 R01 的目标域测试集上评估 |

## 评估与单图推理

把下方的 `best_mIoU_iter_XXXX.pth` 换成训练生成的实际 checkpoint 文件名。运行留区实验时，使用其对应的配置和 checkpoint。

```bash
python tools/evaluate.py configs/sentinel2/geotopo_adanet.py \
  work_dirs/geotopo_adanet/best_mIoU_iter_XXXX.pth \
  --subset target_test --output-dir work_dirs/geotopo_adanet/target_test
```

评估输出 `evaluation_summary.csv` 和 `evaluation_per_tile.csv`。Accuracy、mIoU、mF1、mPA 先累积全部有效像素的混淆矩阵再计算。岸线指标 b-F1（欧氏距离容差 **3 px / 30 m**）、ASSD（m）、HD95（m）先逐测试图块独立计算，再对各组内有定义的图块等权求算术平均；不汇集边界点。双方无岸线的图块不计入边界均值；仅一侧有岸线时 b-F1=0，ASSD/HD95 未定义，并记录检测失败数、各指标有效图块数和无岸线图块数。详见 [评估协议](评估指标.md)。旧指标结果需重新评估，不可直接比较。

```bash
python tools/infer_geotopo.py configs/sentinel2/geotopo_adanet.py \
  work_dirs/geotopo_adanet/best_mIoU_iter_XXXX.pth target_rgb.tif prediction.tif
```

单图推理加载学生权重，输出保留输入地理参考的单波段 GeoTIFF。

## 代码索引

| 路径 | 内容 |
| --- | --- |
| [主模型](mmseg/models/segmentors/geotopo_adanet.py) | MiT 编码、解码和 EMA 训练 |
| [拓扑层](mmseg/models/geotopo_layers.py)与[监督损失](mmseg/models/geotopo_losses.py) | 几何预测、TSA、CACR-CA、几何真值和匈牙利匹配 |
| [数据加载](mmseg/datasets/geotopo_manifest.py)与[数据预检](tools/validate_geotopo_manifest.py) | 清单、配对增强和栅格检查 |
| [评价实现](mmseg/evaluation/metrics/geotopo_metric.py) | 区域分割指标与岸线距离统计 |
| [experiment.md](experiment.md) | 训练调度、消融细节与旧版实验协议 |

本项目基于 OpenMMLab MMSegmentation 开发。上游说明见 [English](README_MMSegmentation.md) 和 [简体中文](README_zh-CN.md)，许可证见 [LICENSE](LICENSE)。
