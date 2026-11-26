# 双塔多模态微调框架 (Dual-Tower Multimodal Fine-Tuning Framework)

[English](README.md) | **简体中文**

本项目是一个基于 PyTorch Lightning、HuggingFace `transformers` 与 `peft` 构建的**双塔多模态视觉-语言对比学习微调、评估、诊断与 TensorRT 部署框架**。在常规图像分类的基础上引入细粒度图像-文本对比对齐微调，同时支持**动态零样本开集推理（Zero-Shot）**与**闭集分类器固化导出（Classifier）**（支持 ONNX / TensorRT 引擎及 ModelOpt FP8/FP4 离线量化）。

---

## 目录

1. [模型简介](#1-模型简介)
2. [模型选型](#2-模型选型)
3. [安装说明](#3-安装说明)
4. [使用说明](#4-使用说明)
   - [4.1 项目结构](#41-项目结构)
   - [4.2 数据集构建](#42-数据集构建)
   - [4.3 配置文件说明](#43-配置文件说明)
   - [4.4 模型训练](#44-模型训练)
   - [4.5 LoRA 权重合并](#45-lora-权重合并)
   - [4.6 离线验证与原型诊断](#46-离线验证与原型诊断)
   - [4.7 PyTorch 零样本推理](#47-pytorch-零样本推理)
   - [4.8 ONNX / TensorRT 导出与部署](#48-onnx--tensorrt-导出与部署)

---

## 1. 模型简介

常规闭集图像分类模型将类别语义绑定在固定的线性分类头索引上，在面对细粒度物种分类、高相似混淆类别或新增未见类别时扩展性有限。本框架采用**双塔多模态对比学习**架构，将图像编码器（Vision Tower）与文本编码器（Text Tower）的特征映射至统一的 L2 归一化语义空间，实现图像表征与丰富文本描述的细粒度对齐。

### 核心特性

- **多类型对比学习损失（`models/loss.py`）**：
  - **`SiglipSigmoidLoss`（`siglip`）**：基于逐对 Sigmoid 二分类的对比损失；支持 `label_constrain` 掩码机制，妥善处理无配对文本的 `negative` / `nonobject` 背景负样本，避免误排斥或错误正样本对齐。
  - **`InfoNCELoss`（`infonce`）**：对称交叉熵对比损失，支持 `label_smoothing`。
  - **`TIPsv2Loss`（`tipsv2`）**：支持通过 `loss.tips_global` 切换 `infonce` 或 `sigmoid` 全局对比目标。
  - 支持可学习或固定的 `logit_scale`（受 `max_scale` 截断保护）与 `logit_bias`，当配置为 `auto` 时自动从预训练权重同步初始尺度。
- **高效参数微调（PEFT / LoRA / QLoRA）与全量微调（`models/dual_tower_multimodal.py`）**：
  - 支持全量微调（`use_lora: false`）与多种 PEFT 适配器：`lora`、`dora`、`loha`、`lokr`（支持 `use_rslora`，以及基于 `bitsandbytes` 的 4-bit NF4 `qlora`）。
  - 支持通过 `--freeze_mode`（`none` / `vision` / `text` / `both`）与 `lora.apply_to`（`["vision", "text"]`）灵活控制双塔冻结与微调范围。
  - **动态长文本位置编码外推**：当 `max_text_length` 大于主干模型原生长度时，自动对位置编码执行 1D 线性插值并冻结 Token Embedding，同时在策略层面禁止纯全量微调文本塔（强制文本侧使用 LoRA 或冻结）以防止语言表征崩溃。
- **训练工程化特性（`utils/trainer.py`、`models/optimizer.py`、`utils/callbacks.py`）**：
  - **优化器**：支持 `AdamW` 与 `MuSGD`（2D 矩阵参数走 Newton-Schulz 正交化 Muon 分支，非 2D 参数走 SGD 动量分支）。
  - **逐层学习率衰减（LLRD）与差异化学习率**：支持视觉/文本塔按 Block 深度衰减（`optimizer.layer_decay`），以及对池化头/投影头与 Logit 标量施加放大倍数（`head_lr_scale`）。
  - **学习率调度器**：支持 `cosine`、`linear`、`onecycle`、`multistep`，可选 `step` 或 `epoch` 调度粒度。
  - **双轨 EMA 评估**：训练过程中维护指数滑动平均权重（`ema`），每轮结束同时评估常规权重与 EMA 权重，择优保存 `best(-lora).safetensors`。
  - **显存与分布式加速**：支持 `bf16` / `fp16` / `fp32` 混合精度、梯度累积、Gradient Checkpointing（含针对 `TIPSv2` 的原生 Block 级重算注入）以及 PyTorch Lightning `ddp` 多卡训练。
- **数据管线与混淆引导难例采样（`dataset/`）**：
  - 支持单文件 **LMDB**（`multimodal.lmdb`）高效读取或普通磁盘读取，支持多 Caption 采样（`random` / `first` / `concat`）。
  - 基于 Albumentations 的增强管线：支持 `letterbox` / `shortest_edge` / `direct` 缩放、`hybrid`（随机+单侧定向整刀裁切）/ `directional` / `random` / `center` 裁剪、几何与色彩扰动、随机擦除，以及按轮次自动关闭增强（`close_augment_epoch`）。
  - **混淆度引导 PK 批次采样器（`HardNegativeBatchSampler`）**：读取验证阶段产出的 `confusion_intensity.json`，在每个 Batch 中将锚点类别与高混淆竞争类别组合（`P=batch_size, K=1`），强化细粒度区分能力同时避免同批同类误杀。
- **生产部署导出（`export.py`、`trt_engine.py`）**：
  - 支持**闭集固化分类器**（`classifier.onnx` / `classifier.engine`，图内固化文本原型矩阵、`logit_scale`、`logit_bias` 与 `sigmoid`/`softmax` 激活）及**解耦双塔**（`vision.*` + `text.*`）导出，内置各架构 Dynamo 兼容补丁与 **NVIDIA ModelOpt PTQ**（`fp8` / `fp4`）离线量化支持。

---

## 2. 模型选型

目前框架在 `models/dual_tower_multimodal.py`（`_ARCH_MAP`）中支持以下 4 种双塔架构：

| `arch` | 预训练权重示例 | 默认输入分辨率与归一化 | 原生文本长度 | 默认损失（`auto`） | 推荐 `lora.target_modules` | 特点与适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`siglip2`** | `./huggingface_models/siglip2-base-256`（或 `siglip2-base-224`） | `256` / `224`（`mean=0.5, std=0.5`） | `64`（超长自动插值） | `siglip`（Sigmoid） | `["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]` | 通用首选基座；Sigmoid 损失对 Batch Size 更鲁棒，语义理解均衡，ONNX / TensorRT 导出兼容性成熟。 |
| **`tipsv2`** | `./huggingface_models/tipsv2-b14` | `448`（`patch=14`, `mean=0, std=1`） | `64`（超长自动插值） | `tipsv2`（`infonce` / `sigmoid`） | `["qkv", "attn.proj", "fc1", "fc2", "out_proj", "c_fc", "c_proj"]` | 具备空间感知能力的对比预训练模型（`B/14` 视觉 86M / 文本 110M）；448×448 高分辨率适合小目标与局部细节特征，需开启 `trust_remote_code: true`。 |
| **`fgclip2`** | `./huggingface_models/fg-clip2-base` | `256` / `224`（`patch=16`） | `64`（短文本）/ `196`（长文本） | `siglip`（Sigmoid） | `["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]` | **中英双语**细粒度图文对齐模型；原生支持长达 `196` Token 的长文本分支（`longtext_head`），无需位置插值；强制 `text_padding: max_length` 与 `trust_remote_code: true`。 |
| **`bioclip2`** | `./huggingface_models/bioclip-2` | `224`（`patch=14`, ViT-L/14 视觉塔） | `77`（超长自动插值） | `infonce`（InfoNCE） | `["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]` | 基于 **TreeOfLife-200M** 生物分类学层级数据预训练；非常适合动植物、害虫等生物物种细粒度识别与拉丁学名 Prompt 场景。 |

### 选型与切换注意事项

1. **同步调整 `configs/data.yaml` 中的分辨率与归一化参数**：
   - `siglip2` / `fgclip2`：通常使用 `size: 256`（或 `224`）、`mean: [0.5, 0.5, 0.5]`、`std: [0.5, 0.5, 0.5]`。
   - `tipsv2`：通常使用 `size: 448`（或 `patch_size=14` 的整数倍）、`mean: [0.0, 0.0, 0.0]`、`std: [1.0, 1.0, 1.0]`。
   - `bioclip2`：通常使用 `size: 224`（`patch_size=14`），归一化参数需与对应预处理器保持一致。
2. **切换 `tipsv2` 时务必修改 `lora.target_modules`**：
   - `tipsv2` 内部注意力层命名采用 `qkv`、`attn.proj`、`c_fc`、`c_proj`；而 `siglip2`、`fgclip2`、`bioclip2` 采用 `q_proj`、`k_proj`、`v_proj`、`out_proj`、`fc1`、`fc2`。
3. **长文本描述（超过 64~77 Tokens）**：
   - 若需要中文或原生细粒度长文本描述（`<=196`），优先选择 `fgclip2`。
   - 若在 `siglip2` / `tipsv2` / `bioclip2` 上设置 `max_text_length: 192`，需保持 `use_lora: true` 且 `lora.apply_to` 包含 `"text"`（或将 `--freeze_mode` 设为 `text` / `both`）。

---

## 3. 安装说明

### 环境要求

- **操作系统**：Linux（TensorRT 编译与推理部署需 Linux + NVIDIA GPU）
- **Python**：>= 3.10（已在 Python 3.12 / 3.13 环境验证）
- **CUDA 与显卡驱动**：需与所安装的 PyTorch 及 TensorRT 版本匹配

### 3.1 一键安装（推荐：`scripts/install.sh`）

项目提供了 [pyproject.toml](pyproject.toml) 与一键安装脚本 [scripts/install.sh](scripts/install.sh)。执行 `./scripts/install.sh gpu`（不传参默认也是 `gpu`）即可自动完成 PyTorch 与 `pyproject.toml` 全部核心依赖的安装：

```bash
conda create -n dual-tower python=3.12 -y
conda activate dual-tower

# 默认：安装 GPU 版 PyTorch + 训练/验证/推理核心依赖
./scripts/install.sh gpu

# 可选：指定 PyTorch CUDA wheel 标签（如 cu124、cu126、cu128）
./scripts/install.sh gpu --cuda cu126

# 可选：安装 CPU 版 PyTorch（仅使用 CPU wheel 源）
./scripts/install.sh cpu
```

[scripts/install.sh](scripts/install.sh) 外显的可调参数与命令行选项如下：

| 参数 | 说明 |
| :--- | :--- |
| `gpu` / `--gpu` | 安装 GPU 版 PyTorch（**默认**） |
| `cpu` / `--cpu` | 安装纯 CPU 版 PyTorch |
| `--cuda <tag>` | 指定 PyTorch CUDA wheel 索引标签（如 `cu124`、`cu126`、`cu128`） |
| `--qlora` | 额外安装 4-bit QLoRA 依赖（`bitsandbytes`，仅 GPU） |
| `--onnx` | 额外安装 ONNX 导出与校验依赖（GPU 为 `onnxruntime-gpu`，CPU 为 `onnxruntime`） |
| `--deploy` | 额外安装完整 TensorRT 部署与 PTQ 量化栈（`onnx`、`onnxscript`、`onnxruntime-gpu`、`tensorrt`、`polygraphy`、`nvidia-modelopt`） |
| `--all` | 安装全部可选依赖（GPU 下含 `qlora` + `deploy`，CPU 下含 `onnx`） |
| `--no-editable` | 使用常规安装（`pip install .`）替代可编辑安装（`pip install -e .`） |

### 3.2 手动通过 `pyproject.toml` 安装

若当前环境已预先安装好 PyTorch，也可直接使用 `pip` 安装项目与可选扩展：

```bash
# 安装核心依赖
pip install -e .

# 按需安装扩展依赖 (qlora / onnx / onnx-gpu / deploy)
pip install -e ".[qlora,deploy]"
```

### 3.3 包导入说明（命名空间隔离）

为避免与外部项目中的同名目录（`models`、`dataset`、`utils`）产生冲突，打包安装后所有公开接口均统一收口在 `dual_tower_model_finetune` 命名空间下：

```python
from dual_tower_model_finetune import (
    Trainer,
    build_model,
    ZeroShotImageClassifier,
    DualTowerExporter,
    TowerClassifier,
    TRTZeroShotClassifier,
)
```

### 3.4 准备预训练基座权重

将下载好的 HuggingFace 模型放置于项目根目录的 `./huggingface_models/` 下（也可在 `configs/model_config.yaml` 的 `pretrained_path` 中指定任意本地路径或 HF 模型 ID）：

```text
huggingface_models/
├── siglip2-base-256/
├── tipsv2-b14/
├── fg-clip2-base/
└── bioclip-2/
```

---

## 4. 使用说明

### 4.1 项目结构

```text
dual-tower-model-finetune/
├── pyproject.toml                 # 项目元信息、核心依赖与可选扩展配置
├── dual_tower_model_finetune/
│   └── __init__.py                # 统一命名空间 Python API 导出入口
├── configs/
│   ├── data.yaml                  # 数据集路径、采样、混淆难例挖掘与图像增强配置
│   └── model_config.yaml          # 模型架构、优化器、调度器、损失、LoRA 与评估配置
├── dataset/
│   ├── augment.py                 # Albumentations 增强流水线 (letterbox、hybrid crop 等)
│   ├── dataset.py                 # LMDB/磁盘读取 Dataset、HardNegativeBatchSampler、DataModule
│   └── make_dataset.py            # 细粒度解剖知识库 Caption 合成与 LMDB 打包工具
├── models/
│   ├── dual_tower_multimodal.py   # BaseDualTowerModel 及 Siglip/TIPsv2/FGClip/BioClip2 实现
│   ├── loss.py                    # SiglipSigmoidLoss、InfoNCELoss、TIPsv2Loss
│   ├── merger.py                  # LoRA 独立融合工具 (merge_and_unload -> 全量 safetensors)
│   └── optimizer.py               # LLRD 参数分组、AdamW、MuSGD、WarmupLRScheduler
├── utils/
│   ├── callbacks.py               # EpochEvalCallback、MergeCallback、MetricsCSVCallback
│   ├── config.py                  # Dataclass 配置树、CLI 解析、TaxonomyClasses
│   ├── engine_base.py             # TensorRT 10.x 推理基类与 GPU ImageProcessor
│   ├── evaluator.py               # 图文检索 Recall@K、零样本 F1/Acc、混淆矩阵与混淆强度导出
│   ├── logger.py                  # Loguru 日志与进度条封装
│   └── trainer.py                 # PyTorch Lightning 训练编排器
├── scripts/                       # 安装及各阶段启动脚本 (install.sh、train.sh 等)
├── train.py                       # 训练主入口
├── valid.py                       # 离线验证与混淆强度导出脚本
├── diagnose.py                    # 零召回与原型碰撞诊断脚本
├── infer.py                       # PyTorch 独立零样本推理与向量抽取脚本
├── export.py                      # ONNX / TensorRT / ModelOpt PTQ 导出工具
└── trt_engine.py                  # TensorRT 推理封装 (TowerClassifier / TRTZeroShotClassifier)
```

---

### 4.2 数据集构建

您可以直接准备符合规范的 JSON 清单，或使用 `dataset/make_dataset.py` 从分类标注 CSV 与细粒度特征知识库生成训练/验证集并打包 LMDB。

#### 数据格式规范

1. **训练/验证集清单（`train.json`、`valid.json`）**：
   以 `{alias}+{image_name}` 为 Key，值为该图像的多条文本描述列表：
   ```json
   {
     "species_a+img_0001.jpg": [
       "A photo of Latin name, a beetle belonging to family ..., order .... ...",
       "另一条采样的形态描述..."
     ],
     "negative+bg_0012.jpg": [""]
   }
   ```
2. **物种分类映射表（`class_map_csv`，如 `taxonomy.csv`）**：
   必须包含 `alias`、`pest_latin_name`、`is_positive`（`1` 为正类，`0` 为命名负类）列，可选包含 `family`（或 `pest_family`）与 `order`（或 `pest_order`）列。

#### 运行数据集构建工具

```bash
python -m dataset.make_dataset \
    --img_root /path/to/imgs/ \
    --dataset_csv /path/to/annotations.csv \
    --class_map_json /path/to/class_map.json \
    --taxonomy_csv /path/to/taxonomy.csv \
    --caption_jsons /path/to/corpus_kb.json \
    --anchors_yaml /path/to/anchors.yaml \
    --out_dir /path/to/captions/v1 \
    --prompt_prefix "A photo of" \
    --ratios 0.7 0.3 0.0 \
    --num_captions 3 \
    --diagnostic_prob 0.2 \
    --make_lmdb \
    --lmdb_out /path/to/multimodal.lmdb \
    --min_dims 1 \
    --max_dims 3 \
    --seed 42
```

*（参考模板见 [scripts/make_dataset.sh](scripts/make_dataset.sh)。）*

---

### 4.3 配置文件说明

在开始训练前，请按需修改 `configs/data.yaml` 与 `configs/model_config.yaml`：

- **`configs/data.yaml`**：
  - `root`、`images`（`.lmdb` 文件路径或图像目录）、`train`、`val`、`class_map_csv`、`anchors_yaml`。
  - `caption_sample`（`random` / `first` / `concat`）与 `val_caption_sample`（建议验证集固定为 `first` 以保证指标可复现）。
  - `confusion_json` 与 `hard_prob`：填入上一轮验证产出的 `confusion_intensity.json` 路径即可开启 `HardNegativeBatchSampler` 混淆难例采样。
  - `augment`：配置 `close_augment_epoch`（到达该轮次后自动关闭数据增强）、`resize`（`letterbox` / `shortest_edge` / `direct`、`size`、`pad_value`）、`crop`（`hybrid` / `directional` / `random` / `center`）、几何/颜色扰动及 `normalize`（`mean`、`std`）。

- **`configs/model_config.yaml`**：
  - `arch`（`siglip2` / `tipsv2` / `fgclip2` / `bioclip2`）、`pretrained_path`、`trust_remote_code`、`max_text_length`、`text_padding`。
  - `optimizer`：`enable`（`AdamW` 或 `MuSGD`）、`layer_decay`（LLRD）、`head_lr_scale` 以及 `musgd` 子配置。
  - `scheduler`：`enable`（`cosine` / `linear` / `onecycle` / `multistep`）、`warmup_epochs`、`interval`（`step` / `epoch`）。
  - `amp`（`bf16` / `fp16` / `false`）、`ema`（如 `0.999`，设为 `1` 关闭）、`grad_clip`、`gradient_checkpointing`、`compile`（注意不可与 `use_lora: true` 同时开启）。
  - `loss`：`name`（`auto` / `siglip` / `tipsv2` / `infonce`）、`label_constrain`（开启后在 SigLIP 损失中屏蔽 `negative` 和 `nonobject` 文本行）、`init_scale`、`init_bias`。
  - `use_lora` 与 `lora`：`type`（`lora` / `dora` / `loha` / `lokr`）、`qlora`、`use_rslora`、`r`、`alpha`、`dropout`、`bias`、`apply_to`、`target_modules`。
  - `eval`：`save_metric`（如 `zeroshot_f1`）、`save_metric_mode`（`max` / `min`）、`retrieval_topk`、`zeroshot`、`prompt_template`。

---

### 4.4 模型训练

通过 `train.py` 启动训练：

```bash
python train.py \
    --model_config configs/model_config.yaml \
    --data_config configs/data.yaml \
    --output_dir ./outputs/siglip2-exp1 \
    --freeze_mode none \
    --batch_size 32 \
    --accumulate 4 \
    --epochs 50 \
    --num_workers 6 \
    --patience 6 \
    --devices auto \
    --seed 42
```

**断点续训**（自动恢复优化器、调度器、EMA 状态与最佳指标记录）：

```bash
python train.py \
    --model_config configs/model_config.yaml \
    --data_config configs/data.yaml \
    --output_dir ./outputs/siglip2-exp1 \
    --ckpt_path ./outputs/siglip2-exp1/last-lora.safetensors \
    --resume \
    --epochs 50
```

#### 常用 CLI 参数说明（`train.py`）

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--model_config` | `configs/model_config.yaml` | 模型/优化器/LoRA 配置文件路径 |
| `--data_config` | `configs/data.yaml` | 数据集与图像增强配置文件路径 |
| `--output_dir` | *(必填)* | 实验输出目录 |
| `--freeze_mode` | `none` | 冻结策略：`none`、`vision`、`text`、`both` |
| `--batch_size` | `64` | 单步批大小 |
| `--accumulate` | `1` | 梯度累积步数 |
| `--epochs` | `20` | 最大训练轮次 |
| `--num_workers` | `8` | DataLoader 工作进程数 |
| `--patience` | `3` | 早停耐心轮数 |
| `--resume` | `False` | 是否从 `--ckpt_path` 恢复训练进度与优化器状态 |
| `--ckpt_path` | `None` | 初始化或续训加载的 `.safetensors` 权重路径 |
| `--save_interval` | `0` | 每隔 N 轮额外保存 `checkpoint-{epoch}(-lora).safetensors`（`0` 表示关闭） |
| `--devices` | `auto` | 计算设备：`auto`、`0`、`0,1` 或 `-1`（CPU） |
| `--strategy` | `auto` | 分布式策略（`auto`、`ddp` 等） |
| `--precision` | `None` | 覆盖 `model_config.amp` 的训练精度 |
| `--seed` | `42` | 随机种子 |

#### 训练输出物

`--output_dir` 目录下会生成以下文件：
- `set_model_config.json` 与 `set_data_config.json`：当前实验的配置快照，供合并、验证、推理与导出阶段自动读取。
- `best-lora.safetensors`（全量微调时为 `best.safetensors`）：经 Regular / EMA 双轨评估择优保存的最佳权重。
- `last-lora.safetensors`（或 `last.safetensors`）：包含优化器、调度器及 EMA 状态的完整断点权重。
- `best-confusion-matrix.png`：最佳轮次的混淆矩阵可视化图。
- `training-metrics.csv` 与 TensorBoard 日志（`events.out.tfevents.*`）。
- `merged/`：当 `use_lora: true` 且训练正常结束时，`MergeCallback` 会自动将 `best-lora.safetensors` 合并输出至该目录。

---

### 4.5 LoRA 权重合并

使用 LoRA 微调后，在执行 `valid.py` 离线验证或 `export.py` 导出前，必须先将 LoRA 增量权重融合回主干模型（也可直接使用训练结束后自动生成的 `merged/` 目录）：

```bash
python -m models.merger \
    --checkpoint_path outputs/siglip2-exp1/best-lora.safetensors \
    --output_path outputs/siglip2-exp1/merged \
    --save_processor
```

- `--output_path`：支持传入目录（自动命名为 `<arch>-YYYYMMDD.safetensors`）或具体的 `.safetensors` 文件路径。
- `--base_model_path`：可选，用于覆盖配置快照中的 `pretrained_path`。
- `--save_processor`：同时保存 Tokenizer / Processor、模型 `config.json` 以及已关闭 `use_lora` 的 `set_model_config.json` 和 `set_data_config.json`。

---

### 4.6 离线验证与原型诊断

#### 离线验证（`valid.py`）

仅支持**已合并的全量 `.safetensors` 权重**，默认自动读取权重同级目录下的 `set_model_config.json` 和 `set_data_config.json`（也可通过 `--data_config` 覆盖测试集配置）：

```bash
python valid.py \
    --ckpt_path outputs/siglip2-exp1/merged/siglip2-20261120.safetensors \
    --output_dir outputs/siglip2-exp1/valid1 \
    --num_workers 4 \
    --save_confusion_matrix
```

输出物位于 `--output_dir`：
- `valid_metrics.json`：包含 `loss`、`zeroshot_f1`、`zeroshot_acc`、`i2t_R@K`、`t2i_R@K`。
- `confusion_matrix.png`：正类行归一化混淆矩阵。
- `confusion_intensity.json` 与 `full_confusion_matrix.png`（传入 `--save_confusion_matrix` 时导出）：融合经验错判率与文本原型余弦相似度（`alpha=0.7`），可直接回填至 `configs/data.yaml` 的 `confusion_json` 用于下一轮难例采样训练。

#### 零召回与原型碰撞诊断（`diagnose.py`）

用于排查 `Recall=0` 的正类物种，或查看指定 `--targets` 类别的 Top-K 最近邻文本原型竞争者与验证集实际预测去向：

```bash
python diagnose.py \
    --ckpt_path outputs/siglip2-exp1/merged/siglip2-20261120.safetensors \
    --targets species_alias_1 species_alias_2
```

---

### 4.7 PyTorch 零样本推理

使用 `infer.py` 对单张图像或整个目录进行批量推理：

```bash
python infer.py \
    --ckpt_path outputs/siglip2-exp1/merged/siglip2-20261120.safetensors \
    --images tests/test-batch1/ \
    --text_txt tests/candidates.txt \
    --output outputs/infer-results/ \
    --save_sheet \
    --topk 5 \
    --batch_size 32 \
    --dtype fp16 \
    --embed_img
```

- `--text_txt`：候选文本文件（每行一条文本）；若不传则默认读取 `set_data_config.json` 中的 `class_map_csv`。
- `--output`：支持输出目录（自动生成 `result.jsonl`）或指定 `.json`/`.jsonl` 文件路径。
- `--save_sheet`：额外导出 `result_sheet.xlsx`（含 `predictions` 与 `candidate_texts` 两个 Sheet，需安装 `openpyxl`）。
- `--embed_img`：在输出的 JSONL 记录中附带归一化后的图像特征向量。

---

### 4.8 ONNX / TensorRT 导出与部署

`export.py` 仅接收已合并的全量 `.safetensors` 权重，支持两种部署导出形态：

#### 模式一：闭集固化分类器（`classifier.onnx` / `classifier.engine`）

将所有候选类别的归一化文本原型矩阵、`logit_scale`、`logit_bias` 及 `sigmoid`/`softmax` 激活直接固化到视觉模型计算图中（输入 `images` -> 输出 `probs`）：

```bash
python export.py \
    --ckpt_path outputs/siglip2-exp1/merged/siglip2-20261120.safetensors \
    --output_dir tests/siglip2 \
    --target_format engine \
    --precision bf16 \
    --max_batch_size 32 \
    --text close-set
```

- `--text close-set`（或 `1`）读取配置中的 `class_map_csv` 与 `eval.prompt_template`；传入 `.txt` 文件路径则使用自定义候选词表。
- 如需开启 **FP8 / FP4 离线量化（ModelOpt PTQ）**，可附加 `--quant_mode fp8`（或 `fp4`）、`--precision fp16`、`--calib_dir /path/to/calib_imgs/` 与 `--calib_num 128`。

#### 模式二：解耦双塔导出（`vision.engine` + `text.engine`）

不传 `--text` 参数即可分别导出视觉塔与文本塔，用于动态更新候选词表的 Zero-Shot 推理：

```bash
python export.py \
    --ckpt_path outputs/siglip2-exp1/merged/siglip2-20261120.safetensors \
    --output_dir tests/siglip2-decoupled \
    --target_format engine \
    --precision fp16 \
    --max_batch_size 32
```

#### TensorRT Python 推理调用示例（`trt_engine.py`）

```python
import cv2
from dual_tower_model_finetune import TowerClassifier, TRTZeroShotClassifier

img_rgb = cv2.cvtColor(cv2.imread("sample.jpg"), cv2.COLOR_BGR2RGB)

# 1. 闭集固化分类器
clf = TowerClassifier({
    "model_path": "tests/siglip2/classifier.engine",
    "input_size": 256,
    "batch_size": 32,
    "preprocess": {"resize_mode": "letterbox", "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
    "classes": {0: "class_a", 1: "class_b"},
})
pred_ids, confs = clf.classify([img_rgb])

# 2. 解耦动态 Zero-Shot 分类器
zs_clf = TRTZeroShotClassifier({
    "model_path": "tests/siglip2-decoupled/vision.engine",
    "text_engine_path": "tests/siglip2-decoupled/text.engine",
    "tokenizer_path": "outputs/siglip2-exp1/merged",
    "input_size": 256,
    "max_text_length": 192,
    "conf_thresh": 0.25,
    "preprocess": {"resize_mode": "letterbox", "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
})
pred_ids, confs = zs_clf.classify([img_rgb], candidate_texts=["A photo of class A.", "A photo of class B."])
```
