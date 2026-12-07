# Sentinel-2 基线实验协议与运行说明

## GeoTopo-AdaNet 实现与运行

GeoTopo-AdaNet 对应《面向云遮挡条件下海陆分割的岸线拓扑引导无监督域适应方法》§3、§4、§5.1–5.2。入口为 `configs/sentinel2/geotopo_adanet.py`。模型实现分别位于 `mmseg/models/segmentors/geotopo_adanet.py`、`mmseg/models/geotopo_layers.py` 和 `mmseg/models/geotopo_losses.py`。

| 路径 | 实现 |
|---|---|
| 几何预测 | F1 输出边界、截断距离、双角方向、8 个可交换组件槽与 1 个 Void 槽。前置语义与距离生成停止梯度的 `R_read`。源 GT 在增强后派生几何目标，并逐图匹配组件。 |
| 编码与解码 | TSA 在 F2/F3 各用 8 个组件查询位置，经过连续结构偏置和零初始化的逐通道门控写回。CACR-CA 在解码融合特征上以像素查询最多 24 个海／岸／陆子 Token。 |
| 域适应 | 同一对影像共享裁剪和翻转。目标教师在弱视图预测，学生在强视图学习。按置信度、语义与距离一致性、师生类别一致性得到 `R_train`。配对对齐在 TSA 更新前的 F2/F3 特征上计算，权重只读取教师预测与栅格有效区。 |
| 调度 | 结构损失从第 0 至 1,500 次升至 0.1，伪监督从第 4,000 至 8,000 次升至 1，配对对齐从第 8,000 至 12,000 次升至 0.05。EMA 系数 0.999，教师置信度门槛 0.968。 |
| 评估 | 每 1,000 次按 Source Val mIoU 选择学生权重。目标测试累计区域混淆矩阵和 20 m 欧氏边界匹配数。HD95 逐图计算米制均值、中位数和样本数。单边缺失的比例以至少一侧含岸线的图块数为分母。 |

配对清单需保留以下表头。图像路径相对于数据根目录，日期格式为 `YYYY-MM-DD`，`split` 为 `train`、`val` 或 `test`，`cloud_fraction` 为 `[0,1]` 内的云覆盖面积比例。训练行的 `target_label` 留空。评估所用的一侧提供对应标签。`block_id` 记录数据制作阶段用于隔离的地理块。预检校验块 ID、栅格路径跨集合复用、日期差、投影、像元尺寸、配对栅格、标签网格，以及同一区域内跨集合图块足迹的 1.28 km 间隔。地理块来源和影像内容的残余配准误差需由配对数据制作记录确认。

```csv
pair_id,block_id,region,split,source_image,source_label,source_date,target_image,target_date,target_label,cloud_fraction
```

输入为 10 m 投影网格的原始反射率 RGB GeoTIFF，波段依次为 R、G、B。读取后除以 10000，裁剪至 `[0,1]`，再使用 ImageNet 均值和标准差。标签为单波段，Sea=0，Land=1，Ignore=255，栅格的 NoData 元数据可留空或设为 255。数据加载需要 `rasterio`，监督目标与评价需要 SciPy。旧的独立域 `patch_manifest.csv` 与此入口采用不同的数据协议。

默认把 `pair_manifest.csv` 放在项目根目录。图像和标签可放入任意子目录，清单记录它们相对于项目根目录的路径。若将整个数据包放在 `geotopo_data/` 子目录，训练时覆写三个数据加载器的 `data_root` 为 `geotopo_data`，独立评估时传入 `--data-root geotopo_data`。在已安装本项目及运行依赖的环境下，训练与评估命令如下。

```bash
python tools/validate_geotopo_manifest.py
python tools/train.py configs/sentinel2/geotopo_adanet.py
python tools/evaluate.py configs/sentinel2/geotopo_adanet.py \
  work_dirs/geotopo_adanet/best_mIoU_iter_XXXX.pth \
  --subset target_test --output-dir work_dirs/geotopo_adanet/target_test
python tools/infer_geotopo.py configs/sentinel2/geotopo_adanet.py \
  work_dirs/geotopo_adanet/best_mIoU_iter_XXXX.pth target_rgb.tif prediction.tif
```

单图入口从 checkpoint 严格加载学生权重，输入一张 512×512 原始反射率 RGB GeoTIFF，输出保持原地理参考的单波段分类图。当前训练入口对应论文的单 GPU 流程。

`geotopo_holdout_r01.py` 在训练和选模中只使用 R02、R03，测试读取 R01 的测试集。以下配置复用主实验的清单、训练预算、源域选模和目标域指标。每个配置有独立的工作目录。

| 配置 | 训练内容 |
|---|---|
| `geotopo_source_only.py` | SegFormer 与源域语义监督 |
| `geotopo_ema.py` | SegFormer、源域语义监督与仅按教师置信度筛选的目标域自训练 |
| `geotopo_geometry_control.py` | 完整几何监督、可靠伪监督与配对对齐，两个注意力模块均关闭 |
| `geotopo_tsa_only.py` | 同一几何对照训练，启用 TSA |
| `geotopo_cacr_only.py` | 同一几何对照训练，启用 CACR-CA |
| `geotopo_adanet.py` | 同时启用 TSA 和 CACR-CA 的完整模型 |

关闭配对对齐的对照设置 `model.align_weight=0.0`。关闭云量分组输出可覆写 `test_evaluator.cloud_groups=False`。

论文未指定方向退化的具体数值判据。实现以 3×3 邻域的最近组件一致性、双角方向相干度 ≥0.5 和有效邻域筛选方向，用软边界覆盖率分别加权正负 BCE。结构损失和伪监督中遇到空有效集时对应项为 0，伪监督按图归一化再取批内均值。配对对齐读取各自阶段在该尺度 TSA 写回前的特征，因此 F3 仍接收经 F2 TSA 更新的输入。编码端新增模块随编码器学习率，CACR-CA 随解码头学习率。双侧无岸线的图块仅进入区域指标。输出的 `HD95_m_mean` 与 `HD95_m_median` 来自新版逐图定义。

下文记录原有 M0–M5 和 Cloud_SLSD 的运行协议。

M0 Source-only 与 M1 EMA Teacher-Student pseudo-label UDA 是冻结的两个
基线。第 8 节另列后续模块实验 M2--M5；这些新增实验不追溯修改 M0/M1，也不
宣称 M5 已经取得协同增益。discriminator、MMD、contrastive loss、frequency
module、DACS/ClassMix 均未加入这些实验。

## 1. 原项目真实结构检查

- 训练入口：`tools/train.py`，通过 MMEngine `Runner.from_cfg` 运行。
- 测试入口：原有 `tools/test.py`；本实验新增统一入口 `tools/evaluate.py`。
- 网络：MMSegmentation 原生 `EncoderDecoder`，backbone 为已有
  `MixVisionTransformer`（MiT-B2，层数 `[3,4,6,3]`），decode head 为已有
  `SegformerHead`。没有重写网络。
- Dataset：`mmseg/datasets/sentinel2_manifest.py` 从
  `sentinel2data/patch_manifest.csv` 读取既定 subset，不在代码中随机划分。
- 监督损失：原有 `CrossEntropyLoss`，`ignore_index=255`，
  `avg_non_ignore=True`。
- Optimizer：AdamW，backbone LR `6e-5`，decode head LR 为 10 倍，
  `betas=(0.9,0.999)`，`weight_decay=0.01`。
- Scheduler：按 iteration 的 `CosineAnnealingLR`，`T_max=40000`，
  `eta_min=1e-6`。
- 训练循环：`IterBasedTrainLoop`，40000 steps，每 1000 steps 只在
  `source_val` 验证，并按 `mIoU` 保存 best checkpoint。

## 2. 固定数据协议

将数据集目录放到项目根目录，最终结构为：

```text
mmsegmentation-main/
├── sentinel2data/
│   ├── patch_manifest.csv
│   ├── source/...
│   └── target/...
├── configs/
├── mmseg/
└── tools/
```

所有配置只使用相对路径 `sentinel2data`。manifest 中的 `subset` 是唯一划分
依据：

- `source_train`：清晰无云、有标签，仅用于 M0/M1 源域监督；
- `source_val`：有标签，仅按 mIoU 选 best checkpoint；
- `target_train`：真实含云、无标签，仅 M1 读取图像；
- `target_test`：有标签，只作最终主要跨域评估；
- `target_val`/`target_test` 标签绝不参与反向传播、checkpoint 选择、early
  stopping 或参数调优。

禁止重新随机划分 Train/Val/Test。manifest 校验器会检查 domain/subset 对应、
R01/R02/R03、重复样本、同一 scene 跨 split、相对路径、文件存在性以及
`target_train` 标签为空。Dataset 本身还有第二道硬约束：`target_train` 若要求
加载标签，或 manifest 中出现非空标签路径，初始化立即失败。

先执行数据审计：

```bash
python tools/validate_sentinel2_manifest.py \
  --data-root sentinel2data \
  --manifest patch_manifest.csv
```

Source 与 Target 必须在制作 manifest 前按原始大景/空间块完成地理隔离。
当前 manifest 只有 region、scene、patch、row、column，没有 CRS 与空间范围
字段，因此代码能检查 scene/split 泄漏，却不能独立证明两个域的地理包络不
相交；这一项必须由数据制作阶段的空间审计保证。

## 3. M0：Source-only supervised baseline

数据流：`source_train Image + GT -> 原有 SegFormer -> supervised CE`。
训练过程中不会构造、读取或采样任何 Target 数据。

```bash
python tools/train.py configs/sentinel2/m0_source_only.py
```

输出目录为 `work_dirs/m0_source_only/`。最终使用其中由 `source_val mIoU`
选出的 `best_mIoU_iter_*.pth`，不得人工改用 target 指标更高的 checkpoint。

## 4. M1：EMA Teacher-Student pseudo-label UDA baseline

每个 step 固定读取一个 source batch（4）与一个 target batch（4），所以与
M0 一样均为 40000 次 source 更新、每次 source batch size=4：

1. Student 在 `source_train Image + GT` 上计算原有 supervised CE；
2. EMA Teacher 对 target weak view 预测；
3. 最大类别置信度低于 `0.95` 的像素设为 `ignore_index=255`；
4. Student 对同一 target 的 strong view 计算 masked CE；
5. `L = L_source + lambda_u * L_target`，`lambda_u=1.0`，前 4000
   steps 线性 warmup；
6. 每次 Student optimizer step 后以 `decay=0.999` 更新 Teacher；Teacher
   始终 `eval`、`requires_grad=False`，不参与反向传播。

Target 的水平/垂直翻转等几何变换只执行一次，然后保存 weak view；strong
view 仅额外应用 `PhotoMetricDistortion` 与轻度 Gaussian blur。因此 teacher
伪标签和 student prediction 像素严格对齐。Target pipeline 没有
`LoadAnnotations`。

```bash
python tools/train.py configs/sentinel2/m1_ema_teacher_student.py
```

输出目录为 `work_dirs/m1_ema_teacher_student/`，同样只按 `source_val mIoU`
保存 best checkpoint。M0/M1 固定相同 SegFormer、MiT-B2 预训练初始化、source
augmentation、AdamW、Cosine scheduler、学习率、source batch size、seed=42、
max_steps=40000 和 source_val 选模规则。

## 5. 统一 Evaluation

以下命令中的 checkpoint 文件名替换为对应目录实际生成的
`best_mIoU_iter_*.pth`：

```bash
python tools/evaluate.py \
  configs/sentinel2/m0_source_only.py \
  work_dirs/m0_source_only/best_mIoU_iter_XXXX.pth \
  --subset target_test \
  --output-dir work_dirs/m0_source_only/target_test

python tools/evaluate.py \
  configs/sentinel2/m1_ema_teacher_student.py \
  work_dirs/m1_ema_teacher_student/best_mIoU_iter_XXXX.pth \
  --subset target_test \
  --output-dir work_dirs/m1_ema_teacher_student/target_test
```

统一输出 Accuracy、mIoU、mF1、Boundary_F1（默认容差 3 pixels）和 mPA。
汇总维度包括 Overall、R01/R02/R03、thin/medium/heavy，并生成：

- `evaluation_summary.csv`
- `evaluation_per_tile.csv`

`target_test` 是论文/报告的主要跨域结果。`source_val` 仅用于选模；如需诊断
可由同一脚本显式指定 `--subset source_val`，但不得据 target split 结果重新
选择 checkpoint 或调参。

## 6. 更换外部数据集

原则上不新增 Dataset 类。准备同字段 manifest：`domain, region, subset,
scene, patch, row, column, label`；图像可使用默认目录推导规则，也可增加
显式 `image` 列。所有 image/label 路径必须相对 data root。

更换数据时只需：

1. 替换项目根目录下的 `sentinel2data/` 与 `patch_manifest.csv`；或
2. 在 M0/M1 配置中修改 `data_root`、`manifest`、类别 metainfo；或
3. 运行评估时通过 `--data-root`、`--manifest` 指定另一个项目相对路径。

只要新数据仍是 manifest 所描述的语义分割样本，无需修改
`Sentinel2ManifestDataset`。

## 7. 与旧文档/真实代码的冲突及处理

- 旧 `experiment.md` 把 M1 写成尚未实现的 EMA-MIC，并包含 block masking、
  熵/一致性可靠度及大量后续模块；本次协议要求最基础 EMA 伪标签，因此已经
  删除那些未实现内容，只保留 confidence-threshold masked CE。
- 旧文档记录 `target_train=1632`、`target_test=992`；当前实际 manifest 为
  `target_train=2009`、`target_test=489`（删除全海/全陆切片后的数据），因此
  运行时始终以 manifest 为准，不硬编码数量。
- 对用户当前给出的外部数据目录进行审计时，manifest 中 489 个
  `target_test` 条目仍使用 `_rXX_cXX` 文件名，而现有目录是 `_xXXXX_yXXXX`
  切片，并且 R01 `target_test/labels` 为空，共形成 978 个缺失引用。该数据包
  移入项目根目录前必须同步 manifest 并补齐 R01 测试标签；训练协议与代码不
  会静默跳过这些样本，以免评估集合被无意改变。
- 原评估实现输出 OA、F1_Score、BIoU，且旧指标说明曾排除
  Accuracy/mF1/Boundary_F1；本次明确要求的统一指标优先，现已改为
  Accuracy、mIoU、mF1、Boundary_F1、mPA。
- 原 Dataset 在 `require_label=False` 时仍可能暴露非空 label 路径；现已从
  Dataset、pipeline 与 data preprocessor 三层阻断 target_train GT。
- manifest 缺少 CRS/空间包络，故无法仅凭现有字段计算 Source/Target 地理
  相交；实验协议保持“地理范围无重叠”，实现按真实字段执行可验证的
  scene/split 隔离，并明确要求上游空间审计。

## 8. 后续模块实验：M2/M3/M4/M5

后续实验沿用 M1 的原始 MiT-B2、SegFormer Head 投影/融合、EMA 教师、
`0.95` 伪标签阈值、目标强弱视图几何配准、AdamW、Cosine scheduler、
source batch size 4、seed 42、40000 steps 和 `source_val` mIoU 选模。它们
只读取 `source_train` 标签与 `target_train` 图像，目标域 GT 不进入训练。

| ID | 共享预测拓扑分支 | CACR-CA v2 | TSA F2/F3 | 作用 |
|---|---:|---:|---:|---|
| M2 | 是 | 否 | 否 | 必需的共享分支对照 |
| M3 | 是 | 是 | 否 | 单独测 CACR-CA |
| M4 | 是 | 否 | 是 | 单独测 TSA |
| M5 | 是 | 是 | 是 | 检验组合与交互 |

共享分支从 F2 **预测**岸线概率 `B`、有符号距离 `D`、无方向朝向 `O`、
海/陆粗分类及最多 8 个可变组件槽加 1 个 void 槽。Source GT 只在该分支
的训练损失中生成岸线、距离、方向、语义及局部同组件监督；前向和推理不
喂入 GT 或目标教师伪拓扑。四组的共享分支与源域拓扑辅助损失完全相同。
CACR-CA 在 SegFormer 四尺度特征融合后、最终分类前，仅传递同组件内的
海↔岸↔陆以及空间相邻、朝向连续的岸线组件关系。TSA 在 F2/F3 让拓扑
token 局部读取 MiT 特征序列，再用零初始化有界残差门控写回。两模块
都从零门控开始；四组均以相同顺序实例化参数，但关闭的模块不参与前向、
不接受梯度，以确保已启用模块在相同种子下初始化一致。目标域仍只用
M1 原有伪标签 CE。M5 的执行顺序是 `F2/F3 → TSA → SegFormer 融合 →
CACR-CA → 分类`，所以 CACR-CA 在同一前向中处理经过 TSA 增强的语义，
而不是把两组最终预测简单平均。

这与提供的 `CoastTSA-Net.md` 原稿有两个有意的实现适配：原稿的 CACR
位置是 UPerNet 的 1/8 FPN `P2`，当前基线没有该节点，因此这里放在
SegFormer Head 的 1/4 融合特征；原稿还同时规划 MIC、条件原型对齐、
可靠性多视图损失与浅层支路，这些均不混入 M3--M5，以便单独归因。

训练命令（数据目录仍放在项目根目录）：

```bash
python tools/train.py configs/sentinel2/m2_topology_control.py
python tools/train.py configs/sentinel2/m3_cacr_ca.py
python tools/train.py configs/sentinel2/m4_tsa.py
python tools/train.py configs/sentinel2/m5_cacr_ca_tsa.py
```

测试时逐一使用**各自**由 `source_val` 选出的 `best_mIoU_iter_*.pth`，例如：

```bash
python tools/evaluate.py \
  configs/sentinel2/m3_cacr_ca.py \
  work_dirs/m3_cacr_ca/best_mIoU_iter_XXXX.pth \
  --subset target_test --output-dir work_dirs/m3_cacr_ca/target_test
```

M2/M4/M5 同样将配置、检查点与输出目录替换成自己的路径。所有实验先
固定配置、再统一运行；不得用 `target_test` 指标挑选步数或调门控/损失
权重。M5 是否真的“协同”需在同一批目标测试样本和相同指标上计算
`I = metric(M5) - metric(M3) - metric(M4) + metric(M2)`，同时检查
mIoU、Boundary_F1、分区/云层结果；最好再用至少 3 个预定种子报告
波动。当前代码只实现训练与评估途径，未预先宣称 `I>0`。

## 9. 独立外部实验：M5 + Cloud_SLSD

将用户提供的整个 `Cloud_SLSD/` 放在项目根目录。此实验使用新的
`configs/sentinel2/m5_cloud_slsd.py`、`work_dirs/m5_cloud_slsd/` 和
`configs/sentinel2/cloud_slsd_manifest.csv`，**不覆盖**旧 M5 的
`sentinel2data/`、配置或 `work_dirs/m5_cacr_ca_tsa/`。

Cloud_SLSD 的原始 `split_manifest.csv` 是裁块级清单；目标域每个裁块的
thin/medium/heavy 图像分别记录在 `metadata.csv`。已按这两个既定清单
生成通用 manifest：source_train 666、source_val 132、source_test 116，
target_train 771、target_val 201、target_test 255。没有重新随机划分。
`target_train` 的 label 字段为空且其标签目录不存在；source_train 用彩色
PNG 标签监督，target_test 标签只用于最后评估。RGB `(163,204,255)`
映射 sea=0、`(223,223,223)` 映射 land=1；未识别颜色会立即报错。
评估汇总中的云层由 manifest 的显式 `cloud` 列提供，而非从数字 scene
ID 猜测。

文件夹放入项目后先检查：

```bash
python tools/validate_sentinel2_manifest.py \
  --data-root . \
  --manifest configs/sentinel2/cloud_slsd_manifest.csv
```

若 Cloud_SLSD 的原始两份清单后来确实变更，才重新生成 manifest：

```bash
python tools/prepare_cloud_slsd_manifest.py \
  --data-root Cloud_SLSD \
  --output configs/sentinel2/cloud_slsd_manifest.csv \
  --overwrite
```

启动与最终评估：

```bash
python tools/train.py configs/sentinel2/m5_cloud_slsd.py

python tools/evaluate.py \
  configs/sentinel2/m5_cloud_slsd.py \
  work_dirs/m5_cloud_slsd/best_mIoU_iter_XXXX.pth \
  --subset target_test \
  --output-dir work_dirs/m5_cloud_slsd/target_test
```

新配置仍从 M5 继承同一 MiT-B2、CACR-CA、TSA、EMA、40k step 和
`source_val` mIoU 选模规则。该数据集是**人工加云**外部实验；它的
R01/R02/R03 是文件名前缀形成的逻辑分区，不能当成 Sentinel-2
R01/R02/R03 的地理对应区域，也不能把这组 M5 数值与旧 M5 数值直接作
同数据增益比较。原报告只确认 source/target scene ID 互斥，没有提供
地理范围证明。若要在 Cloud_SLSD 上声称 CACR-CA/TSA“协同”，仍需在
**同一 Cloud_SLSD 划分**上补齐 M2/M3/M4 对照。
