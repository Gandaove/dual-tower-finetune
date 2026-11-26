# Dual-Tower Multimodal Fine-Tuning Framework

**English** | [简体中文](README_CN.md)

A unified PyTorch Lightning framework for **contrastive fine-tuning, evaluation, diagnostics, and TensorRT deployment** of dual-tower vision-language models. Extending conventional image classification with fine-grained image-text contrastive alignment, it supports both **dynamic zero-shot open-vocabulary inference** and **closed-set classifier export** (ONNX / TensorRT with optional FP8/FP4 PTQ).

---

## Table of Contents

1. [Model Introduction](#1-model-introduction)
2. [Model Selection](#2-model-selection)
3. [Installation](#3-installation)
4. [Usage](#4-usage)
   - [4.1 Project Structure](#41-project-structure)
   - [4.2 Dataset Preparation](#42-dataset-preparation)
   - [4.3 Configuration](#43-configuration)
   - [4.4 Training](#44-training)
   - [4.5 Merging LoRA Weights](#45-merging-lora-weights)
   - [4.6 Validation & Diagnostics](#46-validation--diagnostics)
   - [4.7 Zero-Shot Inference (PyTorch)](#47-zero-shot-inference-pytorch)
   - [4.8 ONNX / TensorRT Export & Deployment](#48-onnx--tensorrt-export--deployment)

---

## 1. Model Introduction

Traditional closed-set image classifiers bind category semantics to fixed linear head indices, making them brittle when scaling to fine-grained taxonomy, visually confusable classes, or unseen labels. This framework replaces or augments standard classification with **dual-tower multimodal contrastive learning**, aligning visual representations and rich textual descriptions in a shared normalized embedding space.

### Key Features

- **Flexible Contrastive Objectives (`models/loss.py`)**:
  - **`SiglipSigmoidLoss` (`siglip`)**: Pairwise sigmoid binary cross-entropy loss with optional `label_constrain` masking to safely handle unpaired `negative` / `nonobject` background samples without false-positive alignment.
  - **`InfoNCELoss` (`infonce`)**: Symmetric cross-entropy contrastive loss with configurable `label_smoothing`.
  - **`TIPsv2Loss` (`tipsv2`)**: Wraps `infonce` or `sigmoid` global objectives (`loss.tips_global`).
  - Supports learnable or frozen `logit_scale` (clamped by `max_scale`) and `logit_bias`, initialized automatically from pretrained weights when `init_scale: auto` / `init_bias: auto`.
- **PEFT / LoRA / QLoRA & Full Fine-Tuning (`models/dual_tower_multimodal.py`)**:
  - Supports full-parameter fine-tuning (`use_lora: false`) as well as PEFT adapters: `lora`, `dora`, `loha`, and `lokr` (with optional `use_rslora` and 4-bit NF4 `qlora` via `bitsandbytes` for `lora`/`dora`).
  - Independent tower control via `--freeze_mode` (`none`, `vision`, `text`, `both`) and `lora.apply_to` (`["vision", "text"]`).
  - **Dynamic Context Length Extension**: When `max_text_length` exceeds the backbone's native limit, the framework automatically performs 1D linear interpolation on positional embeddings, freezes token embeddings, and enforces safe fine-tuning guards (requiring LoRA on the text tower or freezing text to prevent representation collapse).
- **Training Engineering (`utils/trainer.py`, `models/optimizer.py`, `utils/callbacks.py`)**:
  - **Optimizers**: `AdamW` and `MuSGD` (hybrid Muon via Newton-Schulz orthogonalization on 2D matrices + SGD momentum on non-2D parameters).
  - **LLRD & Differential LR**: Layer-wise Learning Rate Decay (`optimizer.layer_decay`) across vision/text transformer blocks, plus `head_lr_scale` for pooling/projection heads and logit scalars.
  - **Schedulers**: `cosine`, `linear`, `onecycle`, and `multistep` with `step` or `epoch` scheduling intervals.
  - **Dual-Track EMA Evaluation**: Maintains Exponential Moving Average (`ema`) weights and evaluates both Regular and EMA tracks after each epoch, saving `best(-lora).safetensors` from whichever track wins `save_metric`.
  - **Memory & Multi-GPU**: `bf16` / `fp16` / `fp32` mixed precision, gradient accumulation, gradient checkpointing (including custom block-level checkpointing for `TIPSv2`), and PyTorch Lightning `ddp` strategy.
- **Data Pipeline & Hard Negative Mining (`dataset/`)**:
  - Supports **single-file LMDB** (`multimodal.lmdb`) or filesystem image loading, multi-caption sampling (`random`, `first`, `concat`), and Albumentations augmentations (`letterbox`, `shortest_edge`, direct resize, `hybrid`/`directional`/`random`/`center` crop, geometric/color transforms, scheduled disablement at `close_augment_epoch`).
  - **Confusion-Guided PK Batch Sampler (`HardNegativeBatchSampler`)**: Uses `confusion_intensity.json` exported from validation (`valid.py`) to pack visually and semantically confusable classes into the same batch (`P=batch_size, K=1`) while avoiding intra-class collisions.
- **Production Deployment (`export.py`, `trt_engine.py`)**:
  - Exports **Closed-Set Classifier** (`classifier.onnx` / `classifier.engine` with baked text prototypes, scale/bias, and `sigmoid`/`softmax`) or **Decoupled Dual Towers** (`vision.*` + `text.*`) with Dynamo export patches and optional **NVIDIA ModelOpt PTQ** (`fp8` / `fp4`).

---

## 2. Model Selection

Currently, four dual-tower architectures are registered in `models/dual_tower_multimodal.py` (`_ARCH_MAP`):

| `arch` | Example Pretrained Path | Default Input Size | Native Text Length | Default Loss (`auto`) | Recommended `lora.target_modules` | Highlights & Best Use Cases |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`siglip2`** | `./huggingface_models/siglip2-base-256` (or `siglip2-base-224`) | `256` / `224` (`mean=0.5, std=0.5`) | `64` (interpolated if larger) | `siglip` (Sigmoid) | `["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]` | Strong general-purpose baseline; sigmoid loss scales cleanly across batch sizes; fast and mature ONNX/TensorRT export. |
| **`tipsv2`** | `./huggingface_models/tipsv2-b14` | `448` (`patch=14`, `mean=0, std=1`) | `64` (interpolated if larger) | `tipsv2` (`infonce` / `sigmoid`) | `["qkv", "attn.proj", "fc1", "fc2", "out_proj", "c_fc", "c_proj"]` | Spatial-aware vision-text pretraining (`B/14`: 86M vision / 110M text); high 448×448 resolution suits small targets and fine local details; requires `trust_remote_code: true`. |
| **`fgclip2`** | `./huggingface_models/fg-clip2-base` | `256` / `224` (`patch=16`) | `64` (short) / `196` (long) | `siglip` (Sigmoid) | `["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]` | **Bilingual (English & Chinese)** fine-grained alignment; native long-text branch up to `196` tokens (`longtext_head`) without interpolation; forces `text_padding: max_length` and `trust_remote_code: true`. |
| **`bioclip2`** | `./huggingface_models/bioclip-2` | `224` (`patch=14`, ViT-L/14 vision) | `77` (interpolated if larger) | `infonce` (InfoNCE) | `["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]` | Trained on **TreeOfLife-200M** with taxonomic hierarchy; ideal for biological species / pest / organismal classification and Latin scientific prompts. |

### Selection & Configuration Tips

1. **Match normalization and resolution in `configs/data.yaml` to the chosen backbone**:
   - `siglip2` / `fgclip2`: typically `size: 256` (or `224`), `mean: [0.5, 0.5, 0.5]`, `std: [0.5, 0.5, 0.5]`.
   - `tipsv2`: typically `size: 448` (or a multiple of `patch_size=14`), `mean: [0.0, 0.0, 0.0]`, `std: [1.0, 1.0, 1.0]`.
   - `bioclip2`: typically `size: 224` (`patch_size=14`), with CLIP normalization matching your preprocessor config.
2. **Switch `lora.target_modules` when switching to/from `tipsv2`**:
   - `tipsv2` uses fused `qkv` / `attn.proj` / `c_fc` / `c_proj` naming, whereas `siglip2`, `fgclip2`, and `bioclip2` use `q_proj`, `k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2`.
3. **Long captions (> 64–77 tokens)**:
   - Use `fgclip2` for native long-text (`<=196`) and bilingual Chinese/English support.
   - For `siglip2`, `tipsv2`, or `bioclip2`, setting `max_text_length: 192` works via 1D positional embedding interpolation, provided `use_lora: true` with `"text"` in `lora.apply_to` (or `freeze_mode` set to `text` / `both`).

---

## 3. Installation

### Prerequisites

- **OS**: Linux (required for TensorRT / CUDA deployment; PyTorch training works on Linux with NVIDIA GPUs)
- **Python**: >= 3.10 (tested on Python 3.12 / 3.13)
- **CUDA & Driver**: Compatible with your PyTorch and TensorRT builds

### 3.1 Quick Install via `scripts/install.sh` (Recommended)

A unified [pyproject.toml](pyproject.toml) and [scripts/install.sh](scripts/install.sh) are provided. Running `./scripts/install.sh gpu` (or `./scripts/install.sh`, which defaults to `gpu`) installs PyTorch and all core dependencies from `pyproject.toml`:

```bash
conda create -n dual-tower python=3.12 -y
conda activate dual-tower

# Default: GPU build + core training/validation/inference dependencies
./scripts/install.sh gpu

# Optional: specify a PyTorch CUDA wheel tag (e.g., cu124, cu126, cu128)
./scripts/install.sh gpu --cuda cu126

# Optional: CPU-only build (uses PyTorch CPU wheel index)
./scripts/install.sh cpu
```

Common parameters exposed in [scripts/install.sh](scripts/install.sh):

| Argument | Description |
| :--- | :--- |
| `gpu` / `--gpu` | Install GPU PyTorch build **(default)** |
| `cpu` / `--cpu` | Install CPU-only PyTorch build |
| `--cuda <tag>` | Specify PyTorch CUDA wheel index tag (e.g. `cu124`, `cu126`, `cu128`) |
| `--qlora` | Add 4-bit QLoRA dependency (`bitsandbytes`, GPU only) |
| `--onnx` | Add ONNX export/runtime (`onnx`, `onnxscript`, `onnxruntime-gpu` or `onnxruntime` on CPU) |
| `--deploy` | Add full deployment stack (`onnx`, `onnxscript`, `onnxruntime-gpu`, `tensorrt`, `polygraphy`, `nvidia-modelopt`) |
| `--all` | Install all optional extras (`qlora` + `deploy` on GPU; `onnx` on CPU) |
| `--no-editable` | Install as a standard package (`pip install .`) instead of editable (`pip install -e .`) |

### 3.2 Manual Install via `pyproject.toml`

If PyTorch is already installed in your environment, you can install directly via `pip`:

```bash
# Core dependencies
pip install -e .

# With optional extras (qlora / onnx / onnx-gpu / deploy)
pip install -e ".[qlora,deploy]"
```

### 3.3 Namespaced Package Import

To avoid colliding with generic top-level module names (`models`, `dataset`, `utils`) in other projects, the package exposes all public APIs strictly under the `dual_tower_model_finetune` namespace:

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

### 3.4 Prepare Pretrained Models

Place your HuggingFace model directories under `./huggingface_models/` (or specify any local path / HuggingFace model ID via `pretrained_path` in `configs/model_config.yaml`):

```text
huggingface_models/
├── siglip2-base-256/
├── tipsv2-b14/
├── fg-clip2-base/
└── bioclip-2/
```

---

## 4. Usage

### 4.1 Project Structure

```text
dual-tower-model-finetune/
├── pyproject.toml                 # Package metadata, dependencies & optional extras
├── dual_tower_model_finetune/
│   └── __init__.py                # Namespaced public Python API entrypoint
├── configs/
│   ├── data.yaml                  # Dataset paths, sampling, hard-mining & augmentation config
│   └── model_config.yaml          # Backbone, optimizer, scheduler, loss, LoRA & eval config
├── dataset/
│   ├── augment.py                 # Albumentations transforms (letterbox, hybrid crop, etc.)
│   ├── dataset.py                 # LMDB/disk Dataset, HardNegativeBatchSampler, DataModule
│   └── make_dataset.py            # Knowledge-base caption synthesis & LMDB builder
├── models/
│   ├── dual_tower_multimodal.py   # BaseDualTowerModel, Siglip, TIPsv2, FGClip, BioClip2
│   ├── loss.py                    # SiglipSigmoidLoss, InfoNCELoss, TIPsv2Loss
│   ├── merger.py                  # Standalone LoRA merge_and_unload -> full safetensors
│   └── optimizer.py               # LLRD parameter grouping, AdamW, MuSGD, WarmupLRScheduler
├── utils/
│   ├── callbacks.py               # EpochEvalCallback, MergeCallback, MetricsCSVCallback
│   ├── config.py                  # Dataclass configs, CLI parser, TaxonomyClasses
│   ├── engine_base.py             # TensorRT 10.x runtime base & GPU ImageProcessor
│   ├── evaluator.py               # Retrieval Recall@K, Zero-Shot F1/Acc, Confusion Matrices
│   ├── logger.py                  # Loguru logger & progress wrapper
│   └── trainer.py                 # PyTorch Lightning Trainer orchestrator
├── scripts/                       # Install & stage runner scripts (install.sh, train.sh, etc.)
├── train.py                       # Training entry point
├── valid.py                       # Standalone validation & confusion intensity export
├── diagnose.py                    # Zero-recall & prototype collision diagnostic tool
├── infer.py                       # PyTorch zero-shot inference & embedding extractor
├── export.py                      # ONNX / TensorRT / ModelOpt PTQ exporter
└── trt_engine.py                  # TensorRT TowerClassifier & TRTZeroShotClassifier
```

---

### 4.2 Dataset Preparation

You can either prepare manifests directly in the expected JSON format or generate them from a classification dataset + morphological knowledge base using `dataset/make_dataset.py`.

#### Expected Manifest & Taxonomy Formats

1. **Train / Val Manifest (`train.json`, `valid.json`)**:
   Maps `{alias}+{image_name}` keys to a list of captions:
   ```json
   {
     "species_a+img_0001.jpg": [
       "A photo of Latin name, a beetle belonging to family ..., order .... ...",
       "Another sampled caption..."
     ],
     "negative+bg_0012.jpg": [""]
   }
   ```
2. **Taxonomy CSV (`class_map_csv`, e.g., `taxonomy.csv`)**:
   Must contain columns `alias`, `pest_latin_name`, `is_positive` (`1` for positive classes, `0` for named negative classes), and optionally `family` (or `pest_family`) and `order` (or `pest_order`).

#### Build Dataset & LMDB via `dataset.make_dataset`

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

*(See [scripts/make_dataset.sh](scripts/make_dataset.sh) for a template.)*

---

### 4.3 Configuration

Edit `configs/data.yaml` and `configs/model_config.yaml` before training:

- **`configs/data.yaml`**:
  - `root`, `images` (`.lmdb` file or image directory), `train`, `val`, `class_map_csv`, `anchors_yaml`.
  - `caption_sample` (`random` / `first` / `concat`) and `val_caption_sample` (`first` recommended for reproducibility).
  - `confusion_json` & `hard_prob`: set `confusion_json` to a previously exported `confusion_intensity.json` to enable `HardNegativeBatchSampler`.
  - `augment`: configure `close_augment_epoch`, `resize` (`letterbox` / `shortest_edge` / `direct`, `size`, `pad_value`), `crop` (`hybrid` / `directional` / `random` / `center`), geometric/color transforms, and `normalize` (`mean`, `std`).

- **`configs/model_config.yaml`**:
  - `arch` (`siglip2` / `tipsv2` / `fgclip2` / `bioclip2`), `pretrained_path`, `trust_remote_code`, `max_text_length`, `text_padding`.
  - `optimizer`: `enable` (`AdamW` or `MuSGD`), `layer_decay`, `head_lr_scale`, and `musgd` parameters.
  - `scheduler`: `enable` (`cosine` / `linear` / `onecycle` / `multistep`), `warmup_epochs`, `interval` (`step` / `epoch`).
  - `amp` (`bf16` / `fp16` / `false`), `ema` (`0.999`; set `1.0` to disable), `grad_clip`, `gradient_checkpointing`, `compile` (cannot be `true` when `use_lora: true`).
  - `loss`: `name` (`auto` / `siglip` / `tipsv2` / `infonce`), `label_constrain` (masks `negative` and `nonobject` pairs in SigLIP loss), `init_scale`, `init_bias`.
  - `use_lora` & `lora`: `type` (`lora` / `dora` / `loha` / `lokr`), `qlora`, `use_rslora`, `r`, `alpha`, `dropout`, `bias`, `apply_to`, `target_modules`.
  - `eval`: `save_metric` (e.g. `zeroshot_f1`), `save_metric_mode` (`max` / `min`), `retrieval_topk`, `zeroshot`, `prompt_template`.

---

### 4.4 Training

Launch training with `train.py`:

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

To **resume** from an interrupted run (restoring optimizer, scheduler, EMA, and best metric):

```bash
python train.py \
    --model_config configs/model_config.yaml \
    --data_config configs/data.yaml \
    --output_dir ./outputs/siglip2-exp1 \
    --ckpt_path ./outputs/siglip2-exp1/last-lora.safetensors \
    --resume \
    --epochs 50
```

#### Common CLI Arguments (`train.py`)

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--model_config` | `configs/model_config.yaml` | Path to model/optimizer/LoRA YAML config |
| `--data_config` | `configs/data.yaml` | Path to dataset/augmentation YAML config |
| `--output_dir` | *(required)* | Experiment output directory |
| `--freeze_mode` | `none` | Tower freezing mode: `none`, `vision`, `text`, `both` |
| `--batch_size` | `64` | Per-step batch size |
| `--accumulate` | `1` | Gradient accumulation steps |
| `--epochs` | `20` | Total training epochs |
| `--num_workers` | `8` | DataLoader worker count |
| `--patience` | `3` | Early stopping patience (in epochs) |
| `--resume` | `False` | Resume epoch, optimizer, scheduler, and EMA from `--ckpt_path` |
| `--ckpt_path` | `None` | Checkpoint `.safetensors` path for initialization or resume |
| `--save_interval` | `0` | Save `checkpoint-{epoch}(-lora).safetensors` every N epochs (`0` disables) |
| `--devices` | `auto` | GPU selection: `auto`, `0`, `0,1`, or `-1` (CPU) |
| `--strategy` | `auto` | Lightning strategy (`auto`, `ddp`, etc.) |
| `--precision` | `None` | Overrides `model_config.amp` when set |
| `--seed` | `42` | Random seed |

#### Training Outputs

Inside `--output_dir`:
- `set_model_config.json` & `set_data_config.json`: Frozen configuration snapshots used by downstream scripts.
- `best-lora.safetensors` (or `best.safetensors`): Clean best weights (selected via Regular vs. EMA dual-track evaluation).
- `last-lora.safetensors` (or `last.safetensors`): Full checkpoint including optimizer, scheduler, and EMA states for `--resume`.
- `best-confusion-matrix.png`: Confusion matrix of the best epoch.
- `training-metrics.csv` & TensorBoard event files (`events.out.tfevents.*`).
- `merged/`: When `use_lora: true`, `MergeCallback` automatically merges `best-lora.safetensors` into `merged/` upon normal training completion.

---

### 4.5 Merging LoRA Weights

Before running `valid.py` or `export.py` on a LoRA-trained checkpoint, merge the adapter weights into the base backbone (or use the auto-generated `merged/` directory from training end):

```bash
python -m models.merger \
    --checkpoint_path outputs/siglip2-exp1/best-lora.safetensors \
    --output_path outputs/siglip2-exp1/merged \
    --save_processor
```

- `--output_path`: Accepts either a directory (auto-named `<arch>-YYYYMMDD.safetensors`) or an explicit `.safetensors` path.
- `--base_model_path`: Optional override for `pretrained_path` stored in `set_model_config.json`.
- `--save_processor`: Saves the tokenizer/processor alongside `config.json`, `set_model_config.json` (`use_lora: false`), and `set_data_config.json`.

---

### 4.6 Validation & Diagnostics

#### Standalone Validation (`valid.py`)

Evaluates a **merged** full `.safetensors` checkpoint (auto-loads `set_model_config.json` and `set_data_config.json` from the checkpoint directory unless `--data_config` is overridden):

```bash
python valid.py \
    --ckpt_path outputs/siglip2-exp1/merged/siglip2-20261120.safetensors \
    --output_dir outputs/siglip2-exp1/valid1 \
    --num_workers 4 \
    --save_confusion_matrix
```

Outputs in `--output_dir`:
- `valid_metrics.json`: `loss`, `zeroshot_f1`, `zeroshot_acc`, `i2t_R@K`, `t2i_R@K`.
- `confusion_matrix.png`: Positive-class normalized confusion matrix.
- `confusion_intensity.json` & `full_confusion_matrix.png` (when `--save_confusion_matrix` is passed): Fuses empirical misclassification rates and text-prototype cosine similarity (`alpha=0.7`). Point `data.yaml`'s `confusion_json` to this file for hard-negative PK mining in subsequent training runs.

#### Prototype Collision & Sinkhole Diagnostics (`diagnose.py`)

Diagnose zero-recall classes or inspect top-K nearest text-prototype competitors and actual validation misrouting for specific `--targets`:

```bash
python diagnose.py \
    --ckpt_path outputs/siglip2-exp1/merged/siglip2-20261120.safetensors \
    --targets species_alias_1 species_alias_2
```

---

### 4.7 Zero-Shot Inference (PyTorch)

Run standalone inference on a single image or directory using `infer.py`:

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

- `--text_txt`: Optional `.txt` file with one candidate prompt per line. If omitted, falls back to `class_map_csv` from `set_data_config.json`.
- `--output`: Output directory (writes `result.jsonl`) or explicit `.json`/`.jsonl` file path.
- `--save_sheet`: Exports `result_sheet.xlsx` with `predictions` and `candidate_texts` sheets (requires `openpyxl`).
- `--embed_img`: Includes normalized image embeddings in the JSONL output.

---

### 4.8 ONNX / TensorRT Export & Deployment

`export.py` supports two deployment modes using merged `.safetensors` weights:

#### Mode A: Closed-Set Classifier (`classifier.onnx` / `classifier.engine`)

Bakes normalized text prototypes, `logit_scale`, `logit_bias`, and `sigmoid`/`softmax` directly into the vision graph (`input: images -> output: probs`):

```bash
python export.py \
    --ckpt_path outputs/siglip2-exp1/merged/siglip2-20261120.safetensors \
    --output_dir tests/siglip2 \
    --target_format engine \
    --precision bf16 \
    --max_batch_size 32 \
    --text close-set
```

- Pass `--text close-set` (or `1`) to use `class_map_csv` + `eval.prompt_template`, or `--text path/to/classes.txt` for custom candidate lines.
- For **FP8 / FP4 PTQ quantization**, add `--quant_mode fp8` (or `fp4`), `--precision fp16`, `--calib_dir /path/to/calib_imgs/`, and `--calib_num 128`.

#### Mode B: Decoupled Dual-Tower (`vision.engine` + `text.engine`)

Omit `--text` to export independent vision and text encoders (`vision.onnx`/`vision.engine` and `text.onnx`/`text.engine`) for dynamic zero-shot classification:

```bash
python export.py \
    --ckpt_path outputs/siglip2-exp1/merged/siglip2-20261120.safetensors \
    --output_dir tests/siglip2-decoupled \
    --target_format engine \
    --precision fp16 \
    --max_batch_size 32
```

#### TensorRT Python Runtime (`trt_engine.py`)

Use `TowerClassifier` for closed-set `classifier.engine`, or `TRTZeroShotClassifier` for decoupled `vision.engine` + `text.engine` with dynamic candidate compilation:

```python
import cv2
from dual_tower_model_finetune import TowerClassifier, TRTZeroShotClassifier

img_rgb = cv2.cvtColor(cv2.imread("sample.jpg"), cv2.COLOR_BGR2RGB)

# 1. Closed-set Classifier
clf = TowerClassifier({
    "model_path": "tests/siglip2/classifier.engine",
    "input_size": 256,
    "batch_size": 32,
    "preprocess": {"resize_mode": "letterbox", "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
    "classes": {0: "class_a", 1: "class_b"},
})
pred_ids, confs = clf.classify([img_rgb])

# 2. Dynamic Zero-Shot Classifier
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
