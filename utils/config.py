"""参数配置系统。

对外主要入口:
  - get_args(argv=None) -> Config        # 解析 argv / sys.argv
  - Config.from_yaml(...)                # 仅从 yaml 构造 (供测试/复用)
  - Config.to_dict()                     # 序列化快照 (set_*_config.json)
  - resolve_precision(model_cfg, cli)    # amp 字符串 -> PL precision 字符串
"""
from __future__ import annotations

import argparse
import copy
import json
import pandas as pd
from dataclasses import dataclass, field, fields, is_dataclass, MISSING as DATACLASS_MISSING
from pathlib import Path
from typing import Any, List, Optional, Dict, Union, get_args as t_get_args, get_origin

import yaml


# --------------------------------------------------------------------------- #
# 基础配置片段 (字段定义保持完全一致)
# --------------------------------------------------------------------------- #
@dataclass
class OptimizerConfig:
    enable: str = "AdamW"                       # ["AdamW", "MuSGD"]
    weight_decay: float = 0.001
    betas: List[float] = field(default_factory=lambda: [0.9, 0.999])
    eps: float = 1e-8
    layer_decay: float = 0.85                   # <=0 或 None 关闭 LLRD
    head_lr_scale: float = 1.0                 # logit 头 / 投影层 lr 放大
    musgd: dict = field(default_factory=lambda: {
        "use_muon": True, "muon_weight": 0.5, "sgd_weight": 0.5,
        "momentum": 0.95, "nesterov": True, "ns_steps": 5,
    })


@dataclass
class SchedulerConfig:
    enable: str = "cosine"                       # ["linear","cosine","onecycle","multistep"]
    warmup_epochs: float = 1.0
    warmup_start_factor: float = 0.01
    interval: str = "step"                       # ["step","epoch"]
    multistep: dict = field(default_factory=lambda: {"milestones": [10, 16], "gamma": 0.1})
    onecycle: dict = field(default_factory=lambda: {
        "pct_start": 0.1, "div_factor": 25.0, "final_div_factor": 10000.0,
    })


@dataclass
class LoRAConfig:
    type: str = "dora"
    qlora: bool = False
    r: int = 16
    alpha: int = 32
    use_rslora: bool = False
    dropout: float = 0.05
    bias: str = "none"                           # ["none","all","lora_only"]
    apply_to: List[str] = field(default_factory=lambda: ["vision"])
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "out_proj"])


@dataclass
class LossConfig:
    name: str = "auto"                           # ["auto","siglip","tipsv2","infonce"]
    tips_global: str = "sigmoid"                 # ["infonce", "sigmoid"]
    learnable_logit: bool = True
    max_scale: float = 100.0
    label_constrain: bool = False
    init_scale: Optional[Union[str, float]] = "auto"
    init_bias: Optional[Union[str, float]] = "auto"
    consistency_lambda: float = 0.0              # 开启 Clean vs Degraded 一致性损失; <=0 停用


@dataclass
class EvalConfig:
    save_metric: str = "zeroshot_f1"
    save_metric_mode: str = "max"                # ["max","min"]
    retrieval_topk: List[int] = field(default_factory=lambda: [1, 5, 10])
    zeroshot: bool = True
    prompt_template: str = "a photo of {}."
    batch_size: Optional[int] = None


@dataclass
class VisionNeckConfig:
    enabled: bool = False
    num_layers: int = 4
    num_parts: int = 8
    num_heads: int = 8
    num_decoder_layers: int = 2
    mlp_ratio: float = 2.0
    dropout: float = 0.1
    diversity_lambda: float = 0.05


@dataclass
class MetricHeadConfig:
    enabled: bool = False
    num_subcenters: int = 3
    scale: float = 30.0
    margin: float = 0.20
    metric_lambda: float = 0.5
    sep_threshold: float = 0.75
    sep_lambda: float = 0.2
    init_from_text: bool = True


@dataclass
class ModelConfig:
    arch: str = "siglip2"                        # ["siglip2","tipsv2"]
    pretrained_path: str = "./huggingface_models/siglip2-base-patch16-224"
    trust_remote_code: bool = False
    max_text_length: int = 64
    text_padding: Union[str, bool] = False       # [max_length, longest, False]
    lr: float = 1e-6
    min_lr: float = 1e-9
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    amp: str = "bf16"                            # ["bf16","fp16", false->""]
    dropout: float = 0.01
    ema: float = 0.999
    grad_clip: Optional[float] = 1.0
    label_smoothing: float = 0.0
    compile: bool = False
    gradient_checkpointing: bool = False
    loss: LossConfig = field(default_factory=LossConfig)
    use_lora: bool = True
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    vision_neck: VisionNeckConfig = field(default_factory=VisionNeckConfig)
    metric_head: MetricHeadConfig = field(default_factory=MetricHeadConfig)

    @staticmethod
    def from_dict(d: dict) -> "ModelConfig":
        return _build(ModelConfig, copy.deepcopy(d))


@dataclass
class AugResize:
    method: str = "letterbox"
    size: int = 256
    interp: str = "auto"                    # ["auto", "bilinear", "bicubic", "nearest", "area", "lanczos"]
    random_interp: bool = False             # 训练期随机采样插值核 (area/bilinear/bicubic)
    pad_value: int = 114


@dataclass
class AugDegrade:
    """画质退化增强组 (SomeOf): 模拟前端压缩、重采样、传感器噪点与轻度锐化。"""
    enabled: bool = True
    prob: float = 0.5
    num_ops: int = 2
    jpeg_quality: List[int] = field(default_factory=lambda: [35, 95])
    downscale: List[float] = field(default_factory=lambda: [0.35, 0.85])
    gauss_noise: List[float] = field(default_factory=lambda: [0.01, 0.04])
    sharpen_alpha: List[float] = field(default_factory=lambda: [0.1, 0.3])


@dataclass
class AugCrop:
    enabled: bool = False
    method: str = "hybrid"                  # ["random", "center", "directional", "hybrid"]
    scale: List[float] = field(default_factory=lambda: [0.72, 0.95])
    directional_prob: float = 0.5
    prob: float = 0.5


@dataclass
class AugRotate:
    limit: List[int] = field(default_factory=lambda: [-10, 10])
    prob: float = 0.2


@dataclass
class AugAffine:
    percent: float = 0.12
    scale: List[float] = field(default_factory=lambda: [0.9, 1.1])
    shear: int = 10
    prob: float = 0.4


@dataclass
class AugPerspective:
    scale: List[float] = field(default_factory=lambda: [0.005, 0.01])
    prob: float = 0.15


@dataclass
class AugHSV:
    h: float = 0.03
    s: float = 0.5
    v: float = 0.45
    prob: float = 0.6


@dataclass
class AugGaussBlur:
    blur: List[int] = field(default_factory=lambda: [3, 5])
    sigma: List[float] = field(default_factory=lambda: [0.3, 1.0])
    prob: float = 0.2


@dataclass
class AugErase:
    prob: float = 0.4
    range: List[float] = field(default_factory=lambda: [0.05, 0.12])
    max_holes: int = 8


@dataclass
class AugNormalize:
    mean: List[float] = field(default_factory=lambda: [0, 0, 0])
    std: List[float] = field(default_factory=lambda: [1, 1, 1])


@dataclass
class AugmentConfig:
    enabled: bool = True
    close_last_epochs: int = 5              # 距离训练结束还剩 N 轮时关闭增强; <=0 不关闭
    close_augment_epoch: Optional[int] = None
    resize: AugResize = field(default_factory=AugResize)
    crop: AugCrop = field(default_factory=AugCrop)
    flip: float = 0.5
    vflip: float = 0.0
    rotate: AugRotate = field(default_factory=AugRotate)
    affine: AugAffine = field(default_factory=AugAffine)
    perspective: AugPerspective = field(default_factory=AugPerspective)
    hsv: AugHSV = field(default_factory=AugHSV)
    gauss_blur: AugGaussBlur = field(default_factory=AugGaussBlur)
    erase: AugErase = field(default_factory=AugErase)
    degrade: AugDegrade = field(default_factory=AugDegrade)
    normalize: AugNormalize = field(default_factory=AugNormalize)


@dataclass
class TaxonomyClasses:
    """物种分类层级映射管理器 (保持 CSV 原始行序)"""
    cnames: List[str]
    latins: List[str]
    is_positive: List[bool]
    families: List[str]
    orders: List[str]
    anchors: Optional[List[str]] = None

    @property
    def total_count(self) -> int:
        return len(self.cnames)

    @property
    def pos_indices(self) -> List[int]:
        """正类索引列表"""
        return [i for i, pos in enumerate(self.is_positive) if pos]

    @property
    def neg_indices(self) -> List[int]:
        """负类索引列表"""
        return [i for i, pos in enumerate(self.is_positive) if not pos]

    @property
    def pos_cnames(self) -> List[str]:
        return [self.cnames[i] for i in self.pos_indices]

    @property
    def pos_latins(self) -> List[str]:
        return [self.latins[i] for i in self.pos_indices]

    @property
    def alias_to_idx(self) -> Dict[str, int]:
        return {name: i for i, name in enumerate(self.cnames)}

    @property
    def idx_to_cname(self) -> Dict[int, str]:
        return {i: name for i, name in enumerate(self.cnames)}

    @property
    def alias_to_latin(self) -> Dict[str, str]:
        """别名至拉丁学名的映射字典"""
        return {c.lower(): l for c, l in zip(self.cnames, self.latins)}

    @property
    def alias_to_is_pos(self) -> Dict[str, bool]:
        """别名至正负类标识的映射字典"""
        return {c.lower(): p for c, p in zip(self.cnames, self.is_positive)}

    def get_latin(self, alias: str) -> Optional[str]:
        """依据别名获取标准拉丁学名"""
        return self.alias_to_latin.get(alias.strip().lower())

    def format_prompts(self, template: str) -> List[str]:
        """
        支持 {latin}, {anchor}, {family}, {order} 以及位置占位符 {}
        """
        prompts = []
        is_positional = "{}" in template
        for i, (latin, family, order) in enumerate(zip(self.latins, self.families, self.orders)):
            if is_positional:
                prompts.append(template.format(latin))
                continue

            fam_clean = family.strip()
            ord_clean = order.strip()
            anchor_clean = self.anchors[i] if (self.anchors and i < len(self.anchors)) else "insect"

            prompt = template.format(
                latin=latin,
                anchor=anchor_clean,
                family=fam_clean,
                order=ord_clean
            )
            prompts.append(prompt)
        return prompts

    def is_pos(self, alias: str) -> bool:
        """判定该别名是否属于正类"""
        return self.alias_to_is_pos.get(alias.strip().lower(), False)

    @classmethod
    def from_csv(cls, csv_path: Union[str, Path], anchors_yaml: Optional[Union[str, Path]] = None) -> "TaxonomyClasses":
        p = Path(csv_path)
        if not p.is_file():
            raise FileNotFoundError(f"未找到物种映射表 class_map_csv: {p}")

        df = pd.read_csv(p)
        required_cols = {"alias", "pest_latin_name", "is_positive"}
        if not required_cols.issubset(df.columns):
            raise ValueError(f"class_map_csv 必须包含以下列: {str(required_cols)}")

        fam_col = "family" if "family" in df.columns else ("pest_family" if "pest_family" in df.columns else None)
        ord_col = "order" if "order" in df.columns else ("pest_order" if "pest_order" in df.columns else None)

        cnames, latins, is_pos, families, orders = [], [], [], [], []

        for idx, row in df.iterrows():
            cname = str(row["alias"]).strip()
            latin = str(row["pest_latin_name"]).strip()
            pos_flag = int(row["is_positive"]) == 1
            fam = str(row[fam_col]).strip() if (fam_col and pd.notna(row[fam_col])) else ""
            ord_ = str(row[ord_col]).strip() if (ord_col and pd.notna(row[ord_col])) else ""

            if not cname or not latin or cname.lower() == "nan" or latin.lower() == "nan":
                raise ValueError(f"第 {idx + 2} 行存在空值或非法 'nan': alias='{cname}', latin='{latin}'")

            cnames.append(cname)
            latins.append(latin)
            is_pos.append(pos_flag)
            families.append("" if fam.lower() == "nan" else fam)
            orders.append("" if ord_.lower() == "nan" else ord_)

        from dataset.make_dataset import AnchorManager
        anchor_mgr = AnchorManager(anchors_yaml)
        anchors = [anchor_mgr.resolve(fam, ord_) for fam, ord_ in zip(families, orders)]

        return cls(cnames=cnames, latins=latins, is_positive=is_pos, families=families, orders=orders, anchors=anchors)


@dataclass
class SamplerConfig:
    class_balance: float = 0.0                   # [0.0 ~ 1.0] 0=自然分布(纯shuffle); 越大越均衡且越排斥batch内同类重复
    confusion_json: Optional[str] = None
    hard_prob: float = 0.0


@dataclass
class DataConfig:
    root: str = "/home/syk/pest_cls_dataset"
    images: str = "captions/multimodal.lmdb"
    train: str = "captions/train_captions.json"
    val: str = "captions/val_captions.json"
    class_map_csv: str = "captions/pest_filted.csv"
    anchors_yaml: str = "captions/anchors.yaml"
    caption_sample: str = "random"
    val_caption_sample: str = "first"
    consistency_ratio: float = 0.0
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)

    @staticmethod
    def from_dict(d: dict) -> "DataConfig":
        return _build(DataConfig, copy.deepcopy(d))


@dataclass
class TrainConfig:
    """CLI 运行期参数 (不会出现在 yaml 内)。"""
    model_config: str = "configs/model_config.yaml"
    data_config: str = "configs/data.yaml"
    output_dir: str = "./outputs/exp1"
    freeze_mode: str = "none"                    # ["vision","text","both","none"]
    batch_size: int = 64
    accumulate: int = 1
    epochs: int = 20
    num_workers: int = 8
    patience: int = 3
    resume: bool = False
    ckpt_path: Optional[str] = None
    save_interval: int = 0                       # >0 时额外保存间隔 epoch 的 checkpoint
    seed: int = 42
    devices: str = "auto"                        # ["auto","1","0,1", "-1"(cpu)]
    strategy: str = "auto"                       # ["auto","ddp","deepspeed",...]
    precision: Optional[str] = None               # None -> 跟随 model_config.amp


@dataclass
class Config:
    """合并后的全局配置树。"""
    model: ModelConfig
    data: DataConfig
    train: TrainConfig = field(default_factory=TrainConfig)

    @staticmethod
    def from_yaml(model_yaml: str, data_yaml: str) -> "Config":
        mcfg = ModelConfig.from_dict(_load_yaml(model_yaml))
        dcfg = DataConfig.from_dict(_load_yaml(data_yaml))
        return Config(model=mcfg, data=dcfg)

    def to_dict(self) -> dict:
        return dataclass_to_dict(self)


# --------------------------------------------------------------------------- #
# CLI 解析
# --------------------------------------------------------------------------- #
def get_args(argv: Optional[List[str]] = None) -> Config:
    p = argparse.ArgumentParser("Dual-Tower Fine-Tuning Framework", add_help=True)
    p.add_argument("--model_config", default="configs/model_config.yaml")
    p.add_argument("--data_config", default="configs/data.yaml")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--freeze_mode", default="none", choices=["vision", "text", "both", "none"])
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--accumulate", type=int, default=1)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--ckpt_path", default=None)
    p.add_argument("--save_interval", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--devices", default="auto")
    p.add_argument("--strategy", default="auto")
    p.add_argument("--precision", default=None)
    args = p.parse_args(argv)

    cfg = Config.from_yaml(args.model_config, args.data_config)

    cfg.train = TrainConfig(
        model_config=str(Path(args.model_config).resolve()) if Path(args.model_config).is_file() else args.model_config,
        data_config=str(Path(args.data_config).resolve()) if Path(args.data_config).is_file() else args.data_config,
        output_dir=str(Path(args.output_dir).resolve()),
        freeze_mode=args.freeze_mode,
        batch_size=args.batch_size,
        accumulate=args.accumulate,
        epochs=args.epochs,
        num_workers=args.num_workers,
        patience=args.patience,
        resume=args.resume,
        ckpt_path=args.ckpt_path,
        save_interval=args.save_interval,
        seed=args.seed,
        devices=args.devices,
        strategy=args.strategy,
        precision=args.precision,
    )

    cfg.model.pretrained_path = _resolve_pretrained(cfg.model.pretrained_path)
    return cfg


# --------------------------------------------------------------------------- #
# 精度映射
# --------------------------------------------------------------------------- #
def resolve_precision(model_cfg: ModelConfig, cli_precision: Optional[str] = None) -> str:
    p = cli_precision or model_cfg.amp
    if not p or p is False or str(p).lower() in ("false", "none", ""):
        return "32-true"
    p = str(p).lower()
    if p.startswith("bf16"):
        return "bf16-mixed"
    if p.startswith("fp16") or p == "16":
        return "16-mixed"
    return "32-true"


# --------------------------------------------------------------------------- #
# 内部工具
# --------------------------------------------------------------------------- #
def _load_yaml(path: str) -> dict:
    p = Path(path)
    if not p.is_file():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def write_set_config(out_dir: Path, dataclass_cfg: Any, file_name: str):
    with open(out_dir / file_name, "w", encoding="utf-8") as f:
        json.dump(dataclass_to_dict(dataclass_cfg), f, ensure_ascii=False, indent=2)


def resolve_device(devices_arg: str = "auto"):
    """统一解析计算设备字符串 ('auto', '0', '0,1', '-1'/cpu) -> torch.device。"""
    import torch

    dev = str(devices_arg).strip() if devices_arg is not None else "auto"
    if dev in ("-1", "cpu") or not torch.cuda.is_available():
        return torch.device("cpu")
    if dev in ("auto", ""):
        return torch.device("cuda:0")
    first_dev = dev.split(",")[0].strip()
    if first_dev.startswith("cuda"):
        return torch.device(first_dev)
    return torch.device(f"cuda:{first_dev}")


def load_checkpoint_configs(
    ckpt_path: Union[str, Path],
    data_config_override: Optional[Union[str, Path]] = None,
) -> tuple[ModelConfig, DataConfig]:
    """从检查点同级目录加载 set_model_config.json 与 set_data_config.json（支持外部 data_config 覆盖）。"""
    ckpt_dir = Path(ckpt_path).resolve().parent
    model_json = ckpt_dir / "set_model_config.json"
    if not model_json.is_file():
        raise FileNotFoundError(f"未在检查点同级目录下找到模型配置快照: {model_json}")
    with open(model_json, "r", encoding="utf-8") as f:
        model_cfg = ModelConfig.from_dict(json.load(f))

    if data_config_override:
        d_path = Path(data_config_override).resolve()
        if not d_path.is_file():
            raise FileNotFoundError(f"指定的 data_config 不存在: {d_path}")
        data_cfg = DataConfig.from_dict(_load_yaml(str(d_path)))
    else:
        data_json = ckpt_dir / "set_data_config.json"
        if not data_json.is_file():
            raise FileNotFoundError(f"未在检查点同级目录下找到数据配置快照: {data_json}")
        with open(data_json, "r", encoding="utf-8") as f:
            data_cfg = DataConfig.from_dict(json.load(f))

    return model_cfg, data_cfg


def verify_merged_checkpoint(ckpt_path: Union[str, Path]) -> None:
    """校验权重文件名、元数据与参数键，拦截未合并的 LoRA 检查点。"""
    import safetensors

    p = Path(ckpt_path).resolve()
    if "-lora" in p.name.lower():
        raise RuntimeError(
            f"输入权重 '{p.name}' 包含 '-lora' 后缀，属于未合并的 LoRA 增量检查点。"
            "仅支持全量合并权重，请先调用 models/merger.py 完成融合。"
        )

    with safetensors.safe_open(str(p), framework="pt") as f:
        meta = f.metadata() or {}
        if str(meta.get("use_lora", "")).lower() == "true":
            raise RuntimeError(
                f"权重文件 '{p.name}' 元数据标记 use_lora=True。"
                "请先调用 models/merger.py 完成融合。"
            )
        if any("lora_" in k for k in f.keys()):
            raise RuntimeError(
                f"权重文件 '{p.name}' 内部检测到 'lora_' 增量参数键。"
                "请先调用 models/merger.py 完成融合。"
            )


def assert_no_peft_model(model: Any) -> None:
    """防御性断言：确保模型内部不含未解耦的 PeftModel 实例。"""
    import peft

    for mod in model.modules():
        if isinstance(mod, peft.PeftModel):
            raise RuntimeError("模型中存在未解耦的 PeftModel 实例，请检查配置并确认模型已合并。")


def _resolve_pretrained(path: str) -> str:
    p = Path(path)
    if p.is_absolute() or p.exists():
        return str(p.resolve())

    # 锚定项目根目录 (utils 上一级) 的 huggingface_models
    repo_root = Path(__file__).resolve().parent.parent
    cand = repo_root / "huggingface_models" / p.name
    if cand.exists():
        return str(cand.resolve())

    # 再次尝试相对 repo_root 路径
    direct_cand = repo_root / path
    if direct_cand.exists():
        return str(direct_cand.resolve())

    return path


def _unwrap_optional(tp: Any) -> Any:
    """解包 Optional[T] 为真实类型 T"""
    origin = get_origin(tp)
    if origin is Union:
        args = [a for a in t_get_args(tp) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return tp


def _build(cls, d: Union[dict, Any]):
    if not is_dataclass(cls) or not isinstance(d, dict):
        return d
    from typing import get_type_hints
    hints = get_type_hints(cls)
    kwargs = {}
    for f in fields(cls):
        raw_type = hints.get(f.name, f.type)
        ftype = _unwrap_optional(raw_type)

        if f.name not in d or d[f.name] is None:
            if f.name in d and d[f.name] is None:
                kwargs[f.name] = None
            elif f.default_factory is not DATACLASS_MISSING:
                kwargs[f.name] = f.default_factory()
            elif f.default is not DATACLASS_MISSING:
                kwargs[f.name] = f.default
            else:
                kwargs[f.name] = None
            continue

        val = d[f.name]
        if is_dataclass(ftype) and isinstance(val, dict):
            kwargs[f.name] = _build(ftype, val)
        else:
            kwargs[f.name] = val
    return cls(**kwargs)


def dataclass_to_dict(obj) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: dataclass_to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [dataclass_to_dict(x) for x in obj]
    if isinstance(obj, dict):
        return {k: dataclass_to_dict(v) for k, v in obj.items()}
    return obj


if __name__ == "__main__":
    c = get_args([
        "--model_config", "configs/model_config.yaml",
        "--data_config", "configs/data.yaml",
        "--output_dir", "./outputs/selfcheck",
        "--freeze_mode", "text",
        "--batch_size", "32",
    ])
    print(c.model.arch, c.train.freeze_mode, c.train.batch_size)
    print("OK")
