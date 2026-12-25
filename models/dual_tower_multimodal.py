from __future__ import annotations

import datetime as dt
import json
import pickle
from abc import ABC, abstractmethod
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import peft
import safetensors.torch as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from transformers import AutoModel, AutoModelForCausalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig

from models.finegrained import DiscriminativeMetricHead, FineGrainedPartNeck
from models.loss import build_loss
from models.optimizer import build_optimizer, build_scheduler
from utils.config import Config, LoRAConfig as LoraSettingConfig, ModelConfig, TrainConfig, resolve_device
from utils.logger import get_logger

_log = get_logger("model")


def _list_to_tensor(obj: Any) -> torch.Tensor:
    return torch.frombuffer(bytearray(pickle.dumps(obj)), dtype=torch.uint8).clone()


def _build_peft_config(cfg: LoraSettingConfig, targets: List[str]):
    t = getattr(cfg, "type", "lora").lower()
    is_qlora = cfg.qlora
    if is_qlora and t not in ("lora", "dora"):
        raise ValueError(f"QLoRA (4-bit) 仅支持 'lora' 或 'dora'，当前配置为: {t}")
    if is_qlora and t == "dora":
        _log.warning(
            "[QLoRA] 当前同时启用了 qlora=True 与 lora.type='dora'。"
            "DoRA 在 4-bit NF4 底座上会触发额外反量化与 weight_norm 除法，显著拖慢训练并易导致数值不稳定(NaN)，"
            "建议切换为 lora.type='lora' 或关闭 qlora。"
        )
    if t in ("lora", "dora"):
        return peft.LoraConfig(
            r=cfg.r, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout,
            bias=cfg.bias, target_modules=targets, use_dora=(t == "dora"), use_rslora=cfg.use_rslora
        )
    cls_map = {"loha": peft.LoHaConfig, "lokr": peft.LoKrConfig}
    if t in cls_map:
        return cls_map[t](r=cfg.r, alpha=cfg.alpha, module_dropout=cfg.dropout, target_modules=targets)
    raise ValueError(f"不支持的 LoRA 类型: {t}")


class BaseDualTowerModel(LightningModule, ABC):
    def __init__(
        self,
        model_cfg: ModelConfig,
        train_cfg: TrainConfig,
        classes: Optional[List[str]] = None,
        transform=None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["transform"])
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.classes = classes or []
        self.transform = transform
        self.arch = model_cfg.arch.lower()
        self.max_text_length = model_cfg.max_text_length if model_cfg else 64

        if model_cfg.compile and model_cfg.use_lora:
            raise ValueError("配置冲突: compile=True 与 use_lora=True 无法同时开启。")

        self._is_kbit = bool(model_cfg.use_lora and model_cfg.lora.qlora)
        self.model, self.processor = self._build_backbone()

        self.customize_text_length(self.max_text_length)
        self._preloaded_base_ckpt: Optional[str] = None
        self._maybe_preload_merged_ckpt()

        self._configure_freezing()
        if model_cfg.gradient_checkpointing:
            self._enable_gradient_checkpointing()

        self._apply_dropout_trunk(self.model, model_cfg.dropout)
        if model_cfg.compile:
            self._setup_compile()

        self._build_finegrained_modules()
        self.loss_fn = build_loss(model_cfg)
        if hasattr(self.loss_fn, "sync_from_model_params"):
            self.loss_fn.sync_from_model_params(self.model)

        self._init_ema()
        self._optimizer = None
        self._scheduler = None
        self._sched_interval = "step"
        self._opt_extra = None
        self._log_total, self._log_train_loss = 0.0, 0.0
        self.padding_func = self.model_cfg.text_padding
        if self.arch == "fgclip2" or self.model_cfg.compile:
            self.padding_func = "max_length"

    @property
    def ckpt_suffix(self) -> str:
        """根据微调模式动态派生保存文件名后缀"""
        return "-lora" if self.model_cfg.use_lora else ""

    def to(self, *args, **kwargs):
        '''重写防止强转4-bit时报错'''
        if self._is_kbit:
            # 仅对其余非 4-bit 模块（如 loss_fn、自定义 head 等）执行显式迁移
            for name, child in self.named_children():
                if name != "model":
                    child.to(*args, **kwargs)
            return self
        return super().to(*args, **kwargs)
    
    @abstractmethod
    def get_vision_tower(self) -> nn.Module:
        pass

    @abstractmethod
    def set_vision_tower(self, module: nn.Module) -> None:
        pass

    @abstractmethod
    def get_text_tower(self) -> nn.Module:
        pass

    @abstractmethod
    def set_text_tower(self, module: nn.Module) -> None:
        pass

    @property
    def vision_tower(self) -> nn.Module:
        return self.get_vision_tower()

    @property
    def text_tower(self) -> nn.Module:
        return self.get_text_tower()

    @staticmethod
    def _unwrap_peft(tower: nn.Module) -> nn.Module:
        """剥离 LoRA/PEFT 与 torch.compile 包装，获取底层原生塔对象"""
        if isinstance(tower, peft.PeftModel):
            return tower.base_model.model
        return getattr(tower, "_orig_mod", tower)

    @property
    def raw_vision_tower(self) -> nn.Module:
        """剥离 LoRA/PEFT 包装，直接获取底层原生视觉塔对象"""
        return self._unwrap_peft(self.vision_tower)

    @property
    def raw_text_tower(self) -> nn.Module:
        """剥离 LoRA/PEFT 包装，直接获取底层原生文本塔对象"""
        return self._unwrap_peft(self.text_tower)

    @property
    def vision_prefix_tokens(self) -> int:
        return 0

    @abstractmethod
    def get_vision_blocks(self) -> nn.ModuleList:
        """返回视觉主干 Transformer Block 列表"""
        pass

    @abstractmethod
    def get_vision_dims(self) -> Tuple[int, int]:
        """返回 (patch_dim, embed_dim)"""
        pass

    @abstractmethod
    def _build_backbone(self) -> Tuple[nn.Module, Any]:
        """加载各自权重并完成专用属性修复"""
        pass

    @abstractmethod
    def get_default_text_length(self) -> int:
        """获取模型原生的最大文本长度"""
        pass

    @abstractmethod
    def _get_token_embeddings(self) -> List[Union[nn.Module, nn.Parameter]]:
        """提供待冻结的 Token Embedding 模块/参数"""
        pass

    @abstractmethod
    def _get_position_embeddings(self) -> List[Union[nn.Module, nn.Parameter]]:
        """提供待插值的位置编码模块/参数"""
        pass

    @abstractmethod
    def _update_text_config_length(self, target_len: int):
        """同步更新具体模型内部 config 中的长度定义"""
        pass

    def _enable_gradient_checkpointing(self):
        if self.arch == "tipsv2":
            self._enable_tipsv2_block_checkpointing()
            return
        gc_kwargs = {"use_reentrant": False}
        try:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
            _log.info(f"[{self.arch.upper()}] 主干已通过 HuggingFace 原生 API 激活 Gradient Checkpointing")
        except TypeError:
            self.model.gradient_checkpointing_enable()
            _log.info(f"[{self.arch.upper()}] 主干已激活 Gradient Checkpointing (默认参数)")

    def _get_quantization_config(self) -> Optional[BitsAndBytesConfig]:
        if not self._is_kbit:
            return None
        amp_str = str(self.model_cfg.amp).lower()
        if "bf16" in amp_str:
            compute_dtype = torch.bfloat16
        elif "fp16" in amp_str or amp_str == "16":
            compute_dtype = torch.float16
            _log.warning(
                "[QLoRA] 当前 amp='fp16'，4-bit 量化配合 FP16 计算动态范围较窄，容易在 ViT 残差/注意力下溢出产生 NaN；"
                "若显卡支持建议改用 amp='bf16'。"
            )
        else:
            compute_dtype = (
                torch.bfloat16
                if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
                else torch.float32
            )
        _log.info(f"[{self.arch.upper()}] 启用 NF4 量化构建 QLoRA (compute_dtype={compute_dtype})...")
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    def _get_qlora_device_map(self) -> Optional[Dict[str, int]]:
        if not (self._is_kbit and torch.cuda.is_available()):
            return None
        dev_arg = str(self.train_cfg.devices or "auto").strip()
        if dev_arg not in ("auto", "", "-1") and "," not in dev_arg:
            dev = resolve_device(dev_arg)
            if dev.type == "cuda":
                return {"": dev.index if dev.index is not None else 0}
        return {"": torch.cuda.current_device()}

    @staticmethod
    def _interpolate_weight(weight_tensor: torch.Tensor, target_len: int) -> torch.Tensor:
        """对权重张量在序列长度维度进行 1D 线性插值"""
        old_len = weight_tensor.shape[0]
        w_3d = weight_tensor.unsqueeze(0).permute(0, 2, 1)  # [1, Dim, old_len]
        new_w = F.interpolate(
            w_3d, size=target_len, mode="linear", align_corners=True
        ).permute(0, 2, 1).squeeze(0).contiguous()          # [target_len, Dim]
        return new_w

    def _interpolate_item(self, item: Union[nn.Module, nn.Parameter], target_len: int):
        """执行原位替换，避免破坏模块引用结构。"""
        if isinstance(item, nn.Embedding):
            if target_len <= item.weight.shape[0]:
                return
            new_w = self._interpolate_weight(item.weight.data, target_len)
            item.weight = nn.Parameter(new_w.to(device=item.weight.device, dtype=item.weight.dtype))
            item.num_embeddings = target_len

        elif isinstance(item, nn.Parameter):
            if target_len <= item.shape[0]:
                return
            new_w = self._interpolate_weight(item.data, target_len)
            item.data = new_w.to(device=item.device, dtype=item.dtype)

        elif isinstance(item, nn.Module) and hasattr(item, "weight"):
            if target_len <= item.weight.shape[0]:
                return
            new_w = self._interpolate_weight(item.weight.data, target_len)
            item.weight = nn.Parameter(new_w.to(device=item.weight.device, dtype=item.weight.dtype))

    def _freeze_token_embedding(self):
        '''冻结 Token Embeddings'''
        token_embs = self._get_token_embeddings()
        for te in token_embs:
            if isinstance(te, nn.Module):
                for p in te.parameters():
                    p.requires_grad = False
            elif isinstance(te, nn.Parameter):
                te.requires_grad = False
        _log.info(f"[{self.arch.upper()}] 已冻结 Token Embedding 参数")

    def _sync_tokenizer_max_length(self, target_len: int):
        """(for TIPsv2 only)同步更新 processor 的 model_max_length，防止tokenizer静默截断"""
        if self.processor is None:
            return

        tok = getattr(self.processor, "tokenizer", self.processor)
        if hasattr(tok, "model_max_length"):
            tok.model_max_length = target_len
            _log.info(f"[{self.arch.upper()}] 同步更新 Tokenizer.model_max_length = {target_len}")

    def customize_text_length(self, target_length: int):
        """仅在目标长度超过模型原生基准时，激活插值与 Token Embedding 冻结。"""
        default_len = self.get_default_text_length()
        if target_length <= default_len:
            self.is_text_extended = False
            return
        
        self.is_text_extended = True
        _log.info(
            f"[{self.arch.upper()}] 检测到最大文本长度设置变大: 设置 {target_length} > 基准 {default_len}。"
            "正在执行 1D 位置编码插值，并冻结 Token Embedding..."
        )

        for pos_item in self._get_position_embeddings():
            self._interpolate_item(pos_item, target_length)

        self._update_text_config_length(target_length)
        if self.arch == "tipsv2":
            self._sync_tokenizer_max_length(target_length)
            

    @abstractmethod
    def encode_vision(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """实现前向图像抽取，返回 (pooler_output, last_hidden_state)"""
        pass

    @abstractmethod
    def encode_text(self, text_inputs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """实现前向文本抽取，返回 (pooler_output, last_hidden_state)"""
        pass

    def _configure_freezing(self):
        vt, tt = self.vision_tower, self.text_tower
        fm = self.train_cfg.freeze_mode
        lora = self.model_cfg.lora
        use_lora = self.model_cfg.use_lora

        text_is_trainable = fm not in ("both", "text")
        # 仅当实际触发了文本最大长度扩展、且text_tower全量微调时，拦截操作
        if self.is_text_extended and text_is_trainable:
            if not use_lora or "text" not in lora.apply_to:
                raise ValueError(
                    f"安全策略拦截: 禁止在 max_text_length={self.max_text_length} 超过了 "
                    f"[{self.arch.upper()}] 的原始设置时于text端采用全量微调。\n"
                    "在此扩展适配模式下，触发了自定义位置编码插值；为防止语言表征崩溃，文本塔禁止全量微调，暂时仅允许通过 LoRA 微调！\n"
                    "请在 model_config 中设置 use_lora=True 且 lora.apply_to 包含 'text'；"
                    "或将 freeze_mode 设置为 'text' / 'both' 以确保文本端冻结。"
                )

        # 针对 QLoRA 的特殊预处理
        if self._is_kbit:
            self.model = peft.prepare_model_for_kbit_training(
                self.model,
                use_gradient_checkpointing=False,
            )
            if self.model_cfg.gradient_checkpointing and self.arch != "tipsv2":
                if hasattr(self.model, "enable_input_require_grads"):
                    self.model.enable_input_require_grads()
            vt, tt = self.vision_tower, self.text_tower
        else:
            if self.model_cfg.gradient_checkpointing:
                if hasattr(self.model, "enable_input_require_grads"):
                    self.model.enable_input_require_grads()

            if fm in ("both", "vision") and vt: vt.requires_grad_(False)
            elif vt: vt.requires_grad_(True)

            if fm in ("both", "text") and tt: tt.requires_grad_(False)
            elif tt: tt.requires_grad_(True)

        if use_lora:
            if "vision" in lora.apply_to and vt:
                peft_vt = peft.get_peft_model(
                    vt, _build_peft_config(lora, lora.target_modules)
                )
                self.set_vision_tower(peft_vt)
            if "text" in lora.apply_to and tt:
                peft_tt = peft.get_peft_model(
                    tt, _build_peft_config(lora, lora.target_modules)
                )
                self.set_text_tower(peft_tt)

        if self.is_text_extended:
            self._freeze_token_embedding()
            # 显式解冻位置编码
            for pos_item in self._get_position_embeddings():
                if isinstance(pos_item, nn.Module):
                    for p in pos_item.parameters():
                        p.requires_grad = True
                elif isinstance(pos_item, nn.Parameter):
                    pos_item.requires_grad = True
            _log.info(f"[{self.arch.upper()}] 已激活 Position Embedding 进行微调")

        if fm in ("vision", "both") and ("vision" not in lora.apply_to or not use_lora) and self.vision_tower:
            self.vision_tower.eval()
        if fm in ("text", "both") and ("text" not in lora.apply_to or not use_lora) and self.text_tower:
            self.text_tower.eval()

    def _apply_dropout_trunk(self, model: nn.Module, p: float):
        if not p or p <= 0: return
        for m in model.modules():
            if isinstance(m, nn.Dropout): m.p = p

    def _setup_compile(self):
        if self.train_cfg.freeze_mode not in ("vision", "both") and self.vision_tower:
            self.set_vision_tower(torch.compile(self.vision_tower, dynamic=True))
        if self.train_cfg.freeze_mode not in ("text", "both") and self.text_tower:
            self.set_text_tower(torch.compile(self.text_tower, dynamic=True))

    def tokenize_text(self, texts: Union[str, List[str]]) -> Dict[str, torch.Tensor]:
        if isinstance(texts, str): texts = [texts]
        if self.processor is not None:
            encoded = self.processor(
                text=texts, return_tensors="pt", truncation=True,
                padding=self.padding_func,
                max_length=self.max_text_length,
            )
            return dict(encoded)
        raise RuntimeError("未找到可用的 Processor")

    def _create_metric_head(self, num_classes: int, embed_dim: int) -> DiscriminativeMetricHead:
        mh_cfg = self.model_cfg.metric_head
        head = DiscriminativeMetricHead(
            num_classes=num_classes,
            embed_dim=embed_dim,
            num_subcenters=mh_cfg.num_subcenters,
            scale=mh_cfg.scale,
        )
        if self.train_cfg.freeze_mode == "both":
            head.requires_grad_(False)
            head.eval()
        return head

    def _build_finegrained_modules(self) -> None:
        self._last_neck_aux: Optional[Dict[str, torch.Tensor]] = None
        self._metric_head_loaded: bool = False
        self._pending_taxonomy = None
        self._alias_to_idx: Dict[str, int] = {
            str(c).strip().lower(): i for i, c in enumerate(self.classes)
        }

        patch_dim, embed_dim = self.get_vision_dims()
        vn_cfg = self.model_cfg.vision_neck
        if vn_cfg and vn_cfg.enabled:
            self.vision_neck = FineGrainedPartNeck(
                patch_dim=patch_dim,
                embed_dim=embed_dim,
                num_layers=vn_cfg.num_layers,
                num_parts=vn_cfg.num_parts,
                num_heads=vn_cfg.num_heads,
                num_decoder_layers=vn_cfg.num_decoder_layers,
                mlp_ratio=vn_cfg.mlp_ratio,
                dropout=vn_cfg.dropout,
            )
            if self.train_cfg.freeze_mode == "both":
                self.vision_neck.requires_grad_(False)
                self.vision_neck.eval()
            _log.info(
                f"[{self.arch.upper()}] 启用 FineGrainedPartNeck "
                f"(layers={vn_cfg.num_layers}, parts={vn_cfg.num_parts}, dim={patch_dim}->{embed_dim})"
            )
        else:
            self.vision_neck = None

        mh_cfg = self.model_cfg.metric_head
        if mh_cfg and mh_cfg.enabled and len(self.classes) > 0:
            self.metric_head = self._create_metric_head(len(self.classes), embed_dim)
            _log.info(
                f"[{self.arch.upper()}] 启用 DiscriminativeMetricHead "
                f"(classes={len(self.classes)}, subcenters={mh_cfg.num_subcenters}, margin={mh_cfg.margin})"
            )
        else:
            self.metric_head = None

    @torch.no_grad()
    def init_metric_head_from_taxonomy(self, taxonomy) -> None:
        if (
            self.metric_head is None
            or not self.model_cfg.metric_head.init_from_text
            or self._metric_head_loaded
            or taxonomy is None
            or not getattr(taxonomy, "latins", None)
        ):
            return
        tmpl = self.model_cfg.eval.prompt_template or "A photo of a {latin}, belonging to family {family}, order {order}."
        prompts = taxonomy.format_prompts(tmpl)
        if len(prompts) != self.metric_head.num_classes:
            _log.warning(
                f"[MetricHead] taxonomy 类别数 ({len(prompts)}) 与 metric_head ({self.metric_head.num_classes}) 不一致，跳过文本初始化"
            )
            return

        prev_modes = {m: m.training for m in self.modules()}
        self.eval()
        try:
            text_dev = next(self.text_tower.parameters()).device
            is_zero = (
                not torch.distributed.is_available()
                or not torch.distributed.is_initialized()
                or torch.distributed.get_rank() == 0
            )
            if is_zero:
                _log.info(f"[MetricHead] 正在编码 {len(prompts)} 个类别文本原型初始化子原型 (device={text_dev})...")
            feats = []
            for i in range(0, len(prompts), 64):
                tok = self.tokenize_text(prompts[i : i + 64])
                tok = {k: v.to(text_dev) for k, v in tok.items()}
                emb = self.get_text_embedding(tok, to_float32=True, return_dense=False)
                feats.append(F.normalize(emb, dim=-1).cpu())
            prototypes = torch.cat(feats, dim=0)
            self.metric_head.init_from_prototypes(prototypes)
            if self.ema_shadow is not None and "metric_head.sub_centers" in self.ema_shadow:
                self.ema_shadow["metric_head.sub_centers"] = self.metric_head.sub_centers.detach().clone()
            self._metric_head_loaded = True
            if is_zero:
                _log.info(
                    f"[MetricHead] 已用文本原型初始化 {self.metric_head.num_classes}x{self.metric_head.num_subcenters} 子原型 (device={text_dev})"
                )
        finally:
            for m, mode in prev_modes.items():
                m.train(mode)

    def on_fit_start(self) -> None:
        if self._pending_taxonomy is not None:
            tax = self._pending_taxonomy
            self._pending_taxonomy = None
            self.init_metric_head_from_taxonomy(tax)

    def get_vision_embedding(self, pixel_values: torch.Tensor, to_float32: bool = True, return_dense: bool = False):
        if self.vision_neck is not None:
            blocks = self.get_vision_blocks()
            num_layers = min(self.vision_neck.num_layers, len(blocks))
            target_indices = list(range(len(blocks) - num_layers, len(blocks)))
            captured: Dict[int, torch.Tensor] = {}
            hooks = []
            for idx in target_indices:
                def _make_hook(layer_idx: int):
                    def _hook(_mod, _inp, out):
                        captured[layer_idx] = out[0] if isinstance(out, (tuple, list)) else out
                    return _hook
                hooks.append(blocks[idx].register_forward_hook(_make_hook(idx)))
            try:
                feats, patch_feats = self.encode_vision(pixel_values)
            finally:
                for h in hooks:
                    h.remove()

            prefix = self.vision_prefix_tokens
            layer_tokens = [
                captured[i][:, prefix:, :] if prefix > 0 else captured[i]
                for i in target_indices
            ]
            feats, neck_aux = self.vision_neck(feats, layer_tokens)
            if self.training and torch.is_grad_enabled():
                self._last_neck_aux = neck_aux
        else:
            feats, patch_feats = self.encode_vision(pixel_values)

        if to_float32:
            feats = feats.float()
            patch_feats = patch_feats.float() if patch_feats is not None else None
        return (feats, patch_feats) if return_dense else feats

    def get_text_embedding(self, text_inputs: Dict[str, torch.Tensor], to_float32: bool = True, return_dense: bool = False):
        feats, word_feats = self.encode_text(text_inputs)
        if to_float32:
            feats = feats.float()
            word_feats = word_feats.float() if word_feats is not None else None
        return (feats, word_feats) if return_dense else feats

    def get_embeddings(
        self, images: Optional[Dict[str, torch.Tensor]] = None,
        texts: Optional[Dict[str, torch.Tensor]] = None,
        to_float32: bool = True, return_dense: bool = False,
    ):
        res = []
        if images is not None:
            res.append(self.get_vision_embedding(images.get("pixel_values", images.get("image")), to_float32, return_dense))
        if texts is not None:
            res.append(self.get_text_embedding(texts, to_float32, return_dense))

        if len(res) == 2:
            return (res[0][0], res[1][0], res[0][1], res[1][1]) if return_dense else tuple(res)
        return res[0] if res else None

    # ---------------- EMA / 训练 / 验证 ---------------- #
    def _init_ema(self):
        self.ema_decay = self.model_cfg.ema if (self.model_cfg.ema and 0 < self.model_cfg.ema < 1.0) else None
        if not self.ema_decay:
            self.ema_shadow = None
            return
        self.ema_shadow = {
            name: p.detach().clone() for name, p in self.named_parameters() if p.requires_grad and p.is_floating_point()
        }

    @torch.no_grad()
    def update_ema(self):
        if self.ema_shadow is None: return
        for name, p in self.named_parameters():
            if name not in self.ema_shadow: continue
            sp = self.ema_shadow[name]
            if sp.device != p.device: sp = sp.to(p.device); self.ema_shadow[name] = sp
            sp.mul_(self.ema_decay).add_(p.data, alpha=1.0 - self.ema_decay)

    @contextmanager
    def use_ema(self):
        if self.ema_shadow is None:
            yield
            return
        backup = {name: p.data for name, p in self.named_parameters() if name in self.ema_shadow}
        for name in backup:
            p = self.get_parameter(name)
            sp = self.ema_shadow[name]
            if sp.device != p.device:
                sp = sp.to(p.device)
                self.ema_shadow[name] = sp
            p.data = sp
        try: yield
        finally:
            for name, data in backup.items(): self.get_parameter(name).data = data

    @abstractmethod
    def get_num_blocks(self) -> Tuple[int, int]:
        """返回 (n_vision_blocks, n_text_blocks)"""
        pass

    def configure_optimizers(self):
        n_v_blocks, n_t_blocks = self.get_num_blocks()

        opt, extra = build_optimizer(
            self, 
            self.model_cfg, 
            n_v_blocks=n_v_blocks, 
            n_t_blocks=n_t_blocks
        )
        self._optimizer, self._opt_extra = opt, extra
        if self.trainer and self.trainer.estimated_stepping_batches:
            total_opt_steps = int(self.trainer.estimated_stepping_batches)
            eff_steps_per_epoch = max(1, total_opt_steps // max(1, self.train_cfg.epochs))
        else:
            eff_steps_per_epoch = max(1, getattr(self, "_steps_per_epoch", 2000) // max(1, self.train_cfg.accumulate))

        sched, interval = build_scheduler(
            opt, 
            self.model_cfg, 
            self.train_cfg.epochs, 
            steps_per_epoch=eff_steps_per_epoch,
            accumulate=1,
            interval=self.model_cfg.scheduler.interval
        )
        self._scheduler, self._sched_interval = sched, interval
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": interval}}

    def _prepare_consistency_view(
        self, images: torch.Tensor, batch: Dict[str, Any]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """按配置比例对抽中样本提取 no_grad 干净特征，并用退化视图替换进主干前向。"""
        cons_lambda = float(self.model_cfg.loss.consistency_lambda or 0.0)
        if not (self.training and cons_lambda > 0.0 and "deg_indices" in batch and batch["deg_indices"].numel() > 0):
            return images, None, None

        deg_idx = batch["deg_indices"].to(self.device)
        with torch.no_grad():
            e_clean = self.get_vision_embedding(images[deg_idx], to_float32=True, return_dense=False)
            e_clean = F.normalize(e_clean, dim=-1)

        mixed_images = images.clone()
        mixed_images[deg_idx] = batch["image_deg"].to(device=images.device, dtype=images.dtype)
        return mixed_images, deg_idx, e_clean

    def base_step(self, batch, return_losses: bool = False):
        self._last_neck_aux = None
        images = batch["image"]
        text_inputs = {k: v.to(self.device) for k, v in self.tokenize_text(batch["text"]).items()}

        vis_images, deg_idx, e_clean = self._prepare_consistency_view(images, batch)
        img_emb = self.get_vision_embedding(vis_images, to_float32=False, return_dense=False)
        txt_emb = self.get_text_embedding(text_inputs, to_float32=False, return_dense=False)

        aux: Dict[str, Any] = {}
        if e_clean is not None and deg_idx is not None:
            aux["deg_emb"] = img_emb[deg_idx]
            aux["clean_emb"] = e_clean

        if self._last_neck_aux:
            aux.update(self._last_neck_aux)
        self._last_neck_aux = None

        labels = batch.get("label", None)
        if self.metric_head is not None and self.training and labels is not None:
            aux["metric_cos"] = self.metric_head(img_emb)
            aux["metric_targets"] = torch.tensor(
                [self._alias_to_idx.get(str(lbl).strip().lower(), -1) for lbl in labels],
                device=img_emb.device,
                dtype=torch.long,
            )
            aux["sub_centers"] = self.metric_head.sub_centers

        return self.loss_fn(img_emb, txt_emb, labels=labels, aux=aux, return_dict=return_losses)

    def training_step(self, batch, batch_idx):
        loss, loss_dict = self.base_step(batch, return_losses=True)
        if torch.isfinite(loss):
            self._log_total += 1
            self._log_train_loss += loss.detach().float().item()
        else:
            target_loss = getattr(self.loss_fn, "global_loss", self.loss_fn)
            ls = getattr(target_loss, "logit_scale", None)
            ls_val = f"{ls.detach().float().item():.4f}" if isinstance(ls, torch.Tensor) else "N/A"
            _log.warning(
                f"[Train] 检测到非有限 Loss ({loss.detach().float().item()}) @ batch={batch_idx}, logit_scale={ls_val}"
            )
        bs = batch["image"].size(0)
        self.log("train/loss", loss, prog_bar=True, sync_dist=True, batch_size=bs)
        self.log("loss/total", loss, prog_bar=False, sync_dist=True, batch_size=bs)
        for name, val in loss_dict.items():
            if val is not None:
                self.log(f"loss/{name}", val, prog_bar=False, sync_dist=True, batch_size=bs)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self.base_step(batch)
        self.log("loss/val_instance", loss, prog_bar=True, sync_dist=True, batch_size=batch["image"].size(0))
        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        accum = getattr(self.trainer, "accumulate_grad_batches", 1)
        if (batch_idx + 1) % accum == 0 or (batch_idx + 1) == getattr(self, "_steps_per_epoch", 0):
            self.update_ema()

    def _pack_model_and_loss(self) -> Dict[str, torch.Tensor]:
        if self.model_cfg.use_lora:
            trainable = {n for n, p in self.model.named_parameters() if p.requires_grad}
            sd = {
                k.replace("_orig_mod.", ""): v.cpu().contiguous()
                for k, v in self.model.state_dict().items()
                if k.replace("_orig_mod.", "") in trainable
            }
        else:
            sd = {k.replace("_orig_mod.", ""): v.cpu().contiguous() for k, v in self.model.state_dict().items()}

        sd.update({f"loss_fn.{k}": v.cpu().contiguous() for k, v in self.loss_fn.state_dict().items()})
        if self.vision_neck is not None:
            sd.update({f"vision_neck.{k}": v.cpu().contiguous() for k, v in self.vision_neck.state_dict().items()})
        if self.metric_head is not None:
            sd.update({f"metric_head.{k}": v.cpu().contiguous() for k, v in self.metric_head.state_dict().items()})
        return sd

    def _pack_ema(self) -> Dict[str, torch.Tensor]:
        if self.ema_shadow is None:
            return {}
        return {f"ema.{k}": v.cpu().contiguous() for k, v in self.ema_shadow.items()}

    def _pack_optimizer(self) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
        if self._optimizer is None:
            return {}, {}
        tensors, meta = {}, {}
        opt_sd = self._optimizer.state_dict()
        for pid, state_dict in opt_sd.get("state", {}).items():
            for k, v in state_dict.items():
                if isinstance(v, torch.Tensor):
                    tensors[f"optimizer.state.{pid}.{k}"] = v.cpu().contiguous()
                else:
                    meta[f"optimizer.scalar.{pid}.{k}"] = json.dumps(v)

        pgs = [{k: v for k, v in pg.items() if k != "params"} for pg in opt_sd.get("param_groups", [])]
        tensors["optimizer.param_groups"] = _list_to_tensor(pgs)
        return tensors, meta

    def _pack_scheduler(self) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
        if self._scheduler is None:
            return {}, {}
        tensors, meta = {}, {}
        for k, v in self._scheduler.state_dict().items():
            if isinstance(v, torch.Tensor):
                tensors[f"scheduler.{k}"] = v.cpu().contiguous()
            else:
                meta[f"scheduler.{k}"] = json.dumps(v)
        return tensors, meta

    def pack_checkpoint(
        self,
        epoch: int,
        metric: float,
        save_optimizer: bool,
        train_config: dict,
        best_metric: Optional[float] = None,
        best_epoch: int = -1,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
        sd = self._pack_model_and_loss()
        meta = {
            "model": "dual_tower",
            "arch": self.arch,
            "epoch": str(epoch),
            "save_metric": str(float(metric)),
            "best_metric": str(float(best_metric if best_metric is not None else metric)),
            "best_epoch": str(best_epoch),
            "time": dt.datetime.now().isoformat(),
            "use_lora": str(self.model_cfg.use_lora),
            "max_text_length": str(self.max_text_length),
            "num_classes": str(self.metric_head.num_classes) if self.metric_head is not None else "0",
            "optimizer": "present" if save_optimizer else "none",
            "scheduler": "present" if save_optimizer else "none",
            "train_config": json.dumps(train_config, ensure_ascii=False),
        }
        if not save_optimizer:
            return sd, meta

        sd.update(self._pack_ema())
        for pack_fn in (self._pack_optimizer, self._pack_scheduler):
            t_dict, m_dict = pack_fn()
            sd.update(t_dict)
            meta.update(m_dict)
        return sd, meta

    def save_safetensors(
        self,
        path: str,
        epoch: int,
        metric: float,
        save_optimizer: bool,
        train_config: dict,
        best_metric: Optional[float] = None,
        best_epoch: int = -1,
    ):
        tensors, meta = self.pack_checkpoint(epoch, metric, save_optimizer, train_config, best_metric, best_epoch)
        st.save_file(tensors, path, metadata=meta)

    @staticmethod
    def _is_lora_ckpt(meta: Dict[str, str], keys: List[str]) -> bool:
        return str(meta.get("use_lora", "")).lower() == "true" or any("lora_" in k for k in keys)

    def _validate_ckpt_arch(self, meta: Dict[str, str], path: str) -> None:
        ckpt_arch = str(meta.get("arch", "")).strip().lower()
        if ckpt_arch and ckpt_arch != self.arch:
            raise ValueError(
                f"检查点架构与当前配置不匹配: ckpt='{ckpt_arch}' vs config='{self.arch}' ({path})"
            )

    def _maybe_preload_merged_ckpt(self) -> None:
        """在 PEFT 包装之前预加载已合并/全量检查点，确保主干权重全匹配且 DoRA magnitude 基于新权重初始化。"""
        ckpt_path = self.train_cfg.ckpt_path
        if not (ckpt_path and Path(ckpt_path).is_file()):
            return

        resolved = str(Path(ckpt_path).resolve())
        with st.safe_open(resolved, framework="pt") as f:
            meta, keys = f.metadata() or {}, list(f.keys())
            self._validate_ckpt_arch(meta, resolved)
            if self._is_lora_ckpt(meta, keys):
                if not self.model_cfg.use_lora:
                    raise RuntimeError(
                        f"输入权重 '{Path(resolved).name}' 为未合并的 LoRA 检查点，无法直接用于全量微调 (use_lora=False)。"
                        "请先调用 models/merger.py 完成合并。"
                    )
                return

            if self._is_kbit:
                raise RuntimeError(
                    f"QLoRA (4-bit) 模式下不支持从合并后的全精度 safetensors '{Path(resolved).name}' 直接覆盖量化底座；"
                    "请将合并权重保存为 HuggingFace 目录并在 pretrained_path 中指定，或关闭 qlora。"
                )

            model_state = self.model.state_dict()
            skip_prefixes = ("optimizer.", "scheduler.", "loss_fn.", "ema.", "vision_neck.", "metric_head.")
            clean_sd = {}
            unmatched = []
            for k in keys:
                if k.startswith(skip_prefixes):
                    continue
                if k in model_state:
                    clean_sd[k] = self._align_shape(f.get_tensor(k), model_state[k])
                else:
                    unmatched.append(k)

            missing, unexpected = self.model.load_state_dict(clean_sd, strict=False)
            self._preloaded_base_ckpt = resolved
            _log.info(
                f"[Preload] PEFT 注入前已加载基座权重 '{Path(resolved).name}': "
                f"命中 {len(clean_sd)}/{len(model_state)} 个张量"
            )
            if unmatched:
                _log.warning(f"[Preload] 检查点存在 {len(unmatched)} 个未匹配键 (示例: {unmatched[:3]})")
            if unexpected:
                _log.warning(f"[Preload] 存在 {len(unexpected)} 个意外键 (示例: {unexpected[:3]})")

    @staticmethod
    def _align_shape(src: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if src.numel() == target.numel() and src.shape != target.shape:
            return src.view_as(target)
        return src

    def _remap_key_to_peft(self, k: str, model_state: Dict[str, torch.Tensor]) -> Optional[str]:
        if k in model_state:
            return k
        # 兼容将未包装的 merged 权重直接 load_safetensors 到 PEFT 包装模型
        for prefix in ("vision_model.", "text_model.", "vision_encoder.", "text_encoder."):
            if k.startswith(prefix):
                rest = k[len(prefix) :]
                cand_plain = f"{prefix}base_model.model.{rest}"
                if cand_plain in model_state:
                    return cand_plain
                if "." in rest:
                    mod_path, attr = rest.rsplit(".", 1)
                    cand_base = f"{prefix}base_model.model.{mod_path}.base_layer.{attr}"
                    if cand_base in model_state:
                        return cand_base
        return None

    def _unpack_model_and_loss(self, f, keys: List[str], meta: Dict[str, str], path: str = ""):
        self._validate_ckpt_arch(meta, path)
        is_lora_ckpt = self._is_lora_ckpt(meta, keys)
        if is_lora_ckpt and not self.model_cfg.use_lora:
            raise RuntimeError(
                f"输入权重 '{Path(path).name}' 为未合并的 LoRA 检查点，无法加载到 use_lora=False 的全量模型。"
                "请先调用 models/merger.py 完成合并。"
            )

        skip_model_reload = bool(
            path and self._preloaded_base_ckpt and str(Path(path).resolve()) == self._preloaded_base_ckpt
        )
        if not skip_model_reload:
            model_state = self.model.state_dict()
            skip_prefixes = ("optimizer.", "scheduler.", "loss_fn.", "ema.", "vision_neck.", "metric_head.")
            clean_sd = {}
            unmatched = []
            for k in keys:
                if k.startswith(skip_prefixes):
                    continue
                target_k = self._remap_key_to_peft(k, model_state)
                if target_k is not None:
                    clean_sd[target_k] = self._align_shape(f.get_tensor(k), model_state[target_k])
                else:
                    unmatched.append(k)

            self.model.load_state_dict(clean_sd, strict=False)
            _log.info(f"[Load] 模型权重已载入 '{Path(path).name}': 命中 {len(clean_sd)} 个张量")
            if unmatched:
                _log.warning(f"[Load] 检查点存在 {len(unmatched)} 个未匹配权重键 (示例: {unmatched[:3]})")

        loss_state = self.loss_fn.state_dict()
        loss_sd = {}
        for k in keys:
            raw_k = k[8:] if k.startswith("loss_fn.") else (k if k in ("logit_scale", "logit_bias") else None)
            if not raw_k:
                continue
            for sk, target_p in loss_state.items():
                if sk == raw_k or sk.endswith(f".{raw_k}"):
                    loss_sd[sk] = self._align_shape(f.get_tensor(k), target_p)
        if loss_sd:
            self.loss_fn.load_state_dict(loss_sd, strict=False)
        elif hasattr(self.loss_fn, "sync_from_model_params"):
            self.loss_fn.sync_from_model_params(self.model)

        if self.vision_neck is not None:
            vn_state = self.vision_neck.state_dict()
            vn_sd = {
                k[12:]: self._align_shape(f.get_tensor(k), vn_state[k[12:]])
                for k in keys
                if k.startswith("vision_neck.") and k[12:] in vn_state
            }
            if vn_sd:
                self.vision_neck.load_state_dict(vn_sd, strict=False)
                _log.info(f"[Load] vision_neck 权重已载入: 命中 {len(vn_sd)}/{len(vn_state)} 个张量")

        if self.model_cfg.metric_head.enabled and self.metric_head is None and "metric_head.sub_centers" in keys:
            sc_shape = f.get_tensor("metric_head.sub_centers").shape
            if len(sc_shape) == 3:
                _, embed_dim = self.get_vision_dims()
                target_dev = next(self.vision_tower.parameters()).device
                self.metric_head = self._create_metric_head(int(sc_shape[0]), embed_dim).to(target_dev)

        if self.metric_head is not None:
            mh_state = self.metric_head.state_dict()
            mh_sd = {}
            for k in keys:
                if k.startswith("metric_head.") and k[12:] in mh_state:
                    t = self._align_shape(f.get_tensor(k), mh_state[k[12:]])
                    if t.shape == mh_state[k[12:]].shape:
                        mh_sd[k[12:]] = t
                    else:
                        _log.warning(
                            f"[Load] metric_head.{k[12:]} 形状不匹配: ckpt={tuple(t.shape)} vs model={tuple(mh_state[k[12:]].shape)}，已跳过"
                        )
            if mh_sd:
                self.metric_head.load_state_dict(mh_sd, strict=False)
                self._metric_head_loaded = True
                _log.info(f"[Load] metric_head 权重已载入: 命中 {len(mh_sd)}/{len(mh_state)} 个张量")

    def _unpack_ema(self, f, keys: List[str]):
        if self.ema_shadow is None:
            return
        ema_keys = [k for k in keys if k.startswith("ema.")]
        if ema_keys:
            loaded = set()
            for k in ema_keys:
                name = k[4:]
                if name in self.ema_shadow:
                    self.ema_shadow[name].copy_(f.get_tensor(k).to(self.ema_shadow[name].device))
                    loaded.add(name)
            # 若检查点仅包含部分 ema.* 键（如旧检查点缺 neck/head），将缺失键对齐当前参数
            if len(loaded) < len(self.ema_shadow):
                for name, p in self.named_parameters():
                    if name in self.ema_shadow and name not in loaded:
                        self.ema_shadow[name].copy_(p.detach().to(self.ema_shadow[name].device))
            return
        # 若权重无独立 ema 字段（如加载 best 或预训练模型），直接对齐当前主干参数
        for name, p in self.named_parameters():
            if name in self.ema_shadow:
                self.ema_shadow[name].copy_(p.detach().to(self.ema_shadow[name].device))

    def _unpack_optimizer(self, f, keys: List[str], meta: Dict[str, str]):
        if self._optimizer is None:
            return
        state = {}
        for k in (k for k in keys if k.startswith("optimizer.state.")):
            pid, sk = k[16:].split(".", 1)
            state.setdefault(int(pid), {})[sk] = f.get_tensor(k)
        for mk, mv in (item for item in meta.items() if item[0].startswith("optimizer.scalar.")):
            pid, sk = mk[17:].split(".", 1)
            state.setdefault(int(pid), {})[sk] = json.loads(mv)

        if not state:
            return
        cur_pgs = self._optimizer.state_dict()["param_groups"]
        if "optimizer.param_groups" in keys:
            saved_pgs = pickle.loads(bytes(f.get_tensor("optimizer.param_groups").numpy()))
            for cur_pg, saved_pg in zip(cur_pgs, saved_pgs):
                cur_pg.update({k: v for k, v in saved_pg.items() if k != "params"})

        self._optimizer.load_state_dict({"state": state, "param_groups": cur_pgs})
        for p, st_dict in self._optimizer.state.items():
            for k, v in st_dict.items():
                if isinstance(v, torch.Tensor) and v.device != p.device:
                    st_dict[k] = v.to(p.device)

    def _unpack_scheduler(self, f, keys: List[str], meta: Dict[str, str]):
        if self._scheduler is None:
            return
        sched_sd = {k[10:]: f.get_tensor(k) for k in keys if k.startswith("scheduler.")}
        sched_sd.update({mk[10:]: json.loads(mv) for mk, mv in meta.items() if mk.startswith("scheduler.")})
        if sched_sd:
            self._scheduler.load_state_dict(sched_sd)

    def load_safetensors(self, path: str, load_opt: bool = True) -> Dict[str, str]:
        with st.safe_open(path, framework="pt") as f:
            meta, keys = f.metadata() or {}, list(f.keys())
            self._unpack_model_and_loss(f, keys, meta, path=path)
            self._unpack_ema(f, keys)
            if load_opt:
                self._unpack_optimizer(f, keys, meta)
                self._unpack_scheduler(f, keys, meta)
        return meta


class Siglip(BaseDualTowerModel):
    def get_vision_tower(self) -> nn.Module: return self.model.vision_model
    def set_vision_tower(self, module: nn.Module): self.model.vision_model = module
    def get_text_tower(self) -> nn.Module: return self.model.text_model
    def set_text_tower(self, module: nn.Module): self.model.text_model = module

    def get_num_blocks(self) -> Tuple[int, int]:
        vt = self.raw_vision_tower
        tt = self.raw_text_tower
        return len(vt.encoder.layers), len(tt.encoder.layers)

    def get_vision_blocks(self) -> nn.ModuleList:
        return self.raw_vision_tower.encoder.layers

    def get_vision_dims(self) -> Tuple[int, int]:
        dim = int(self.raw_vision_tower.config.hidden_size)
        return dim, dim

    def _build_backbone(self):
        q_cfg = self._get_quantization_config()
        device_map = self._get_qlora_device_map() if q_cfg else None
        m = AutoModel.from_pretrained(
            self.model_cfg.pretrained_path, 
            trust_remote_code=self.model_cfg.trust_remote_code,
            device_map=device_map, 
            quantization_config=q_cfg
        )
        try: p = AutoProcessor.from_pretrained(self.model_cfg.pretrained_path, trust_remote_code=self.model_cfg.trust_remote_code)
        except Exception: p = AutoTokenizer.from_pretrained(self.model_cfg.pretrained_path, trust_remote_code=self.model_cfg.trust_remote_code)
        return m, p

    def get_default_text_length(self) -> int:
        return getattr(self.model.config.text_config, "max_position_embeddings", 64)

    def _get_token_embeddings(self) -> List[Union[nn.Module, nn.Parameter]]:
        return [self.raw_text_tower.embeddings.token_embedding]

    def _get_position_embeddings(self) -> List[Union[nn.Module, nn.Parameter]]:
        return [self.raw_text_tower.embeddings.position_embedding]

    def _update_text_config_length(self, target_len: int):
        self.model.config.text_config.max_position_embeddings = target_len
        emb = self.raw_text_tower.embeddings
        emb.register_buffer(
            "position_ids",
            torch.arange(target_len, device=emb.position_embedding.weight.device).expand((1, -1)),
            persistent=False,
        )

    def encode_vision(self, pixel_values: torch.Tensor):
        vt = self.vision_tower if self.training else getattr(self.vision_tower, "_orig_mod", self.vision_tower)
        out = vt(pixel_values=pixel_values)
        return out.pooler_output, getattr(out, "last_hidden_state", None)

    def encode_text(self, text_inputs: Dict[str, torch.Tensor]):
        tt = self.text_tower if self.training else getattr(self.text_tower, "_orig_mod", self.text_tower)
        out = tt(**text_inputs)
        return out.pooler_output, getattr(out, "last_hidden_state", None)


class TIPsv2(BaseDualTowerModel):
    def get_vision_tower(self) -> nn.Module: return self.model.vision_encoder
    def set_vision_tower(self, module: nn.Module): self.model.vision_encoder = module
    def get_text_tower(self) -> nn.Module: return self.model.text_encoder
    def set_text_tower(self, module: nn.Module): self.model.text_encoder = module

    def get_num_blocks(self) -> Tuple[int, int]:
        vt = self.raw_vision_tower
        tt = self.raw_text_tower
        return len(vt.blocks), len(tt.transformer.resblocks)

    @property
    def vision_prefix_tokens(self) -> int:
        return 1 + int(getattr(self.raw_vision_tower, "num_register_tokens", 0))

    def get_vision_blocks(self) -> nn.ModuleList:
        return self.raw_vision_tower.blocks

    def get_vision_dims(self) -> Tuple[int, int]:
        raw_vt = self.raw_vision_tower
        dim = int(getattr(raw_vt, "embed_dim", None) or self.model.config.vision_config.hidden_size)
        return dim, dim

    def _build_backbone(self):
        q_cfg = self._get_quantization_config()
        device_map = self._get_qlora_device_map() if q_cfg else None
        m = AutoModel.from_pretrained(
            self.model_cfg.pretrained_path,
            trust_remote_code=True,
            quantization_config=q_cfg,
            device_map=device_map,
        )
        try: p = AutoProcessor.from_pretrained(self.model_cfg.pretrained_path, trust_remote_code=True)
        except Exception: p = AutoTokenizer.from_pretrained(self.model_cfg.pretrained_path, trust_remote_code=True)
        return m, p

    def get_default_text_length(self) -> int:
        return getattr(self.model.config, "max_len", 64)

    def _get_token_embeddings(self) -> List[Union[nn.Module, nn.Parameter]]:
        return [self.raw_text_tower.token_embedding]

    def _get_position_embeddings(self) -> List[Union[nn.Module, nn.Parameter]]:
        return [self.raw_text_tower.pos_embedder]

    def _update_text_config_length(self, target_len: int):
        self.model.config.max_len = target_len
        if hasattr(self.raw_text_tower, "context_length"):
            self.raw_text_tower.context_length = target_len

    def encode_vision(self, pixel_values: torch.Tensor):
        vt = self.vision_tower if self.training else getattr(self.vision_tower, "_orig_mod", self.vision_tower)
        out = vt(pixel_values)
        return out[0].squeeze(1), out[2]

    def encode_text(self, text_inputs: Dict[str, torch.Tensor]):
        tt = self.text_tower if self.training else getattr(self.text_tower, "_orig_mod", self.text_tower)
        input_ids = text_inputs.get("input_ids", text_inputs.get("ids"))
        padding_mask = text_inputs.get("padding_mask")
        if padding_mask is None and "attention_mask" in text_inputs:
            padding_mask = 1.0 - text_inputs["attention_mask"].float()
        out = tt(input_ids, padding_mask)
        return out, None

    def _enable_tipsv2_block_checkpointing(self):
        """针对 TIPSv2 非标双塔的纯原生算子级重算注入"""
        def _make_inputs_require_grad(module, input, output):
            if not torch.is_grad_enabled():
                return
            if isinstance(output, torch.Tensor):
                output.requires_grad_(True)
            elif isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
                output[0].requires_grad_(True)

        def _wrap_block_forward(block: nn.Module):
            old_forward = block.forward
            def custom_forward(*args, **kwargs):
                # 仅在训练且启用梯度时激活重算，避免 no_grad 视图或验证阶段误触发重算
                if block.training and torch.is_grad_enabled():
                    return torch.utils.checkpoint.checkpoint(
                        old_forward, *args, use_reentrant=False, **kwargs
                    )
                return old_forward(*args, **kwargs)

            block.forward = custom_forward

        # 视觉塔劫持: vision_encoder.blocks
        vt = getattr(self.model, "vision_encoder", None)
        if vt is not None:
            # 确保输入 patch 具有梯度，防止 autograd 链在冻结主干处中断
            if hasattr(vt, "patch_embed"):
                vt.patch_embed.register_forward_hook(_make_inputs_require_grad)
            if hasattr(vt, "blocks"):
                for block in vt.blocks:
                    _wrap_block_forward(block)
                _log.info(f"[TIPSV2] 视觉塔成功注入原生 Block 级重算 ({len(vt.blocks)} 层)")

        # 文本塔劫持: text_encoder.transformer.resblocks
        tt = getattr(self.model, "text_encoder", None)
        if tt is not None:
            if hasattr(tt, "token_embedding"):
                tt.token_embedding.register_forward_hook(_make_inputs_require_grad)
            resblocks = getattr(getattr(tt, "transformer", None), "resblocks", None)
            if resblocks is not None:
                for block in resblocks:
                    _wrap_block_forward(block)
                _log.info(f"[TIPSV2] 文本塔成功注入原生 Block 级重算 ({len(resblocks)} 层)")


class FGClip(BaseDualTowerModel):
    def get_vision_tower(self) -> nn.Module: return self.model.vision_model
    def set_vision_tower(self, module: nn.Module): self.model.vision_model = module
    def get_text_tower(self) -> nn.Module: return self.model.text_model
    def set_text_tower(self, module: nn.Module): self.model.text_model = module

    def get_num_blocks(self) -> Tuple[int, int]:
        vt = self.raw_vision_tower
        tt = self.raw_text_tower
        return len(vt.encoder.layers), len(tt.encoder.layers)

    def get_vision_blocks(self) -> nn.ModuleList:
        return self.raw_vision_tower.encoder.layers

    def get_vision_dims(self) -> Tuple[int, int]:
        dim = int(self.raw_vision_tower.config.hidden_size)
        return dim, dim

    def customize_text_length(self, target_length: int):
        """支持任意文本长度配置 (涵盖短文本 64、原生 196 及超长外推插值)"""
        self.max_text_length = target_length
        default_len = self.get_default_text_length()

        if target_length <= 64:
            # 模式 1: 回退至原生短文本体系
            self.is_text_extended = False
            _log.info(f"[FGCLIP2] 配置短文本长度 {target_length} <= 64，启用 Short-Text 编码分支")
            return

        if target_length <= default_len:
            # 模式 2: 落在 [65, 196] 预训练区间，利用原生权重切片，无需插值
            self.is_text_extended = False
            self._update_text_config_length(target_length)
            _log.info(f"[FGCLIP2] 配置长文本长度 {target_length} <= {default_len}，启用 Long-Text 编码分支")
            return

        # 模式 3: 超过 196，激活 1D 线性外推插值
        self.is_text_extended = True
        _log.info(f"[FGCLIP2] 配置超长文本长度 {target_length} > {default_len}，激活双轨位置编码外推插值...")
        for pos_item in self._get_position_embeddings():
            self._interpolate_item(pos_item, target_length)

        self._update_text_config_length(target_length)

    def _build_backbone(self):
        q_cfg = self._get_quantization_config()
        device_map = self._get_qlora_device_map() if q_cfg else None
        m = AutoModelForCausalLM.from_pretrained(
            self.model_cfg.pretrained_path,
            trust_remote_code=True,
            low_cpu_mem_usage=False,
            quantization_config=q_cfg,
            device_map=device_map,
        )
        self._patch_text_embeddings(m)
        p = AutoProcessor.from_pretrained(self.model_cfg.pretrained_path, trust_remote_code=True)
        # p = AutoTokenizer.from_pretrained(self.model_cfg.pretrained_path, trust_remote_code=True)
        return m, p

    def get_default_text_length(self) -> int:
        cfg = getattr(self.model.config, "text_config", self.model.config)
        return getattr(cfg, "longtext_len", 196)

    def _get_token_embeddings(self) -> List[Union[nn.Module, nn.Parameter]]:
        tt = self.raw_text_tower
        return [tt.embeddings.token_embedding]

    def _get_position_embeddings(self) -> List[Union[nn.Module, nn.Parameter]]:
        emb = self.raw_text_tower.embeddings
        items = []
        if self.max_text_length <= 64:
            items.append(emb.position_embedding)
        else:
            for extra in ("position_embedding_res", "position_embedding_ori"):
                if hasattr(emb, extra):
                    items.append(getattr(emb, extra))
        return items

    def _update_text_config_length(self, target_len: int):
        cfg = getattr(self.model.config, "text_config", self.model.config)
        cfg.longtext_len = target_len
        keep_len = getattr(cfg, "keep_len", 64)

        emb = self.raw_text_tower.embeddings
        target_device = emb.token_embedding.weight.device
        mask1 = torch.zeros([target_len, 1], dtype=torch.float32, device=target_device)
        mask2 = torch.zeros([target_len, 1], dtype=torch.float32, device=target_device)
        mask1[:keep_len, :] = 1.0
        mask2[keep_len:, :] = 1.0
        pos = torch.arange(target_len, dtype=torch.long, device=target_device).unsqueeze(0)

        for name, tensor in (("mask1", mask1), ("mask2", mask2), ("position_ids", pos)):
            if hasattr(emb, name):
                delattr(emb, name)
            emb.register_buffer(name, tensor, persistent=False)

    def _patch_text_embeddings(self, model: nn.Module):
        """解决 FG-CLIP2 源码中 (text)Embedding 的 mask 与 position_ids 未随权重初始化导致的 meta 空置缺陷"""
        tt = getattr(model, "text_model", None)
        emb = getattr(tt, "embeddings", None)
        if emb is None: return
        cfg = getattr(model.config, "text_config", model.config)
        l_len, k_len = getattr(cfg, "longtext_len", 196), getattr(cfg, "keep_len", 64)

        target_device = emb.token_embedding.weight.device
        m1, m2 = torch.zeros([l_len, 1], dtype=torch.float32, device=target_device), torch.zeros([l_len, 1], dtype=torch.float32, device=target_device)
        m1[:k_len, :] = 1.0
        m2[k_len:, :] = 1.0
        pos = torch.arange(l_len, dtype=torch.long).unsqueeze(0)

        for name, tensor in (("mask1", m1), ("mask2", m2), ("position_ids", pos)):
            if hasattr(emb, name): delattr(emb, name)
            emb.register_buffer(name, tensor, persistent=False)

    def encode_vision(self, pixel_values: torch.Tensor):
        vt = self.vision_tower if self.training else getattr(self.vision_tower, "_orig_mod", self.vision_tower)
        b, c, h, w = pixel_values.shape
        raw_vt = self._unwrap_peft(vt)
        p = getattr(getattr(raw_vt, "config", None), "patch_size", 16)
        h_p, w_p = h // p, w // p

        patches = (
            pixel_values.permute(0, 2, 3, 1).reshape(-1, h_p, p, w_p, p, c)
            .permute(0, 1, 3, 2, 4, 5).contiguous().reshape(-1, h_p * w_p, p * p * c)
        )

        shapes = torch.tensor([[h_p, w_p]], device=pixel_values.device, dtype=torch.long).expand(b, -1)
        mask = torch.ones((b, h_p * w_p), device=pixel_values.device, dtype=torch.bool)
        out = vt(pixel_values=patches, spatial_shapes=shapes, attention_mask=mask)
        return out.pooler_output, getattr(out, "last_hidden_state", None)

    def encode_text(self, text_inputs: Dict[str, torch.Tensor]):
        tt = self.text_tower if self.training else getattr(self.text_tower, "_orig_mod", self.text_tower)
        walk_type = "long" if self.max_text_length > 64 else "short"
        out = tt(**text_inputs, walk_type=walk_type)
        pooler = out.pooler_output
        if walk_type == "long" and hasattr(self.model, "longtext_head"):
            pooler = self.model.longtext_head(pooler)
        return pooler, getattr(out, "last_hidden_state", None)


class BioClip2(BaseDualTowerModel):
    def get_vision_tower(self) -> nn.Module: return self.model.vision_model
    def set_vision_tower(self, module: nn.Module): self.model.vision_model = module
    def get_text_tower(self) -> nn.Module: return self.model.text_model
    def set_text_tower(self, module: nn.Module): self.model.text_model = module

    def get_num_blocks(self) -> Tuple[int, int]:
        vt = self.raw_vision_tower
        tt = self.raw_text_tower
        return len(vt.encoder.layers), len(tt.encoder.layers)

    @property
    def vision_prefix_tokens(self) -> int:
        return 1

    def get_vision_blocks(self) -> nn.ModuleList:
        return self.raw_vision_tower.encoder.layers

    def get_vision_dims(self) -> Tuple[int, int]:
        raw_vt = self.raw_vision_tower
        patch_dim = int(raw_vt.config.hidden_size)
        proj_dim = getattr(raw_vt.config, "projection_dim", None)
        embed_dim = int(proj_dim if proj_dim is not None else raw_vt.head.out_features)
        return patch_dim, embed_dim

    def _build_backbone(self):
        q_cfg = self._get_quantization_config()
        device_map = self._get_qlora_device_map() if q_cfg else None
        m = AutoModel.from_pretrained(
            self.model_cfg.pretrained_path,
            trust_remote_code=self.model_cfg.trust_remote_code,
            device_map=device_map,
            quantization_config=q_cfg,
        )
        if hasattr(m, "visual_projection"):
            m.vision_model.head = m.visual_projection
            delattr(m, "visual_projection")
        if hasattr(m, "text_projection"):
            m.text_model.head = m.text_projection
            delattr(m, "text_projection")

        p = AutoTokenizer.from_pretrained(self.model_cfg.pretrained_path, trust_remote_code=self.model_cfg.trust_remote_code)
        # 内存态指定 pad_token_id = 0，避免修改 JSON 污染 BPE 特殊词元表
        tok = getattr(p, "tokenizer", p)
        tok.pad_token_id = 0
        return m, p

    def get_default_text_length(self) -> int:
        return getattr(self.model.config.text_config, "max_position_embeddings", 77)

    def _get_token_embeddings(self) -> List[Union[nn.Module, nn.Parameter]]:
        return [self.raw_text_tower.embeddings.token_embedding]

    def _get_position_embeddings(self) -> List[Union[nn.Module, nn.Parameter]]:
        return [self.raw_text_tower.embeddings.position_embedding]

    def _update_text_config_length(self, target_len: int):
        self.model.config.text_config.max_position_embeddings = target_len
        emb = self.raw_text_tower.embeddings
        emb.register_buffer(
            "position_ids",
            torch.arange(target_len, device=emb.position_embedding.weight.device).expand((1, -1)),
            persistent=False,
        )

    def encode_vision(self, pixel_values: torch.Tensor):
        vt = self.vision_tower if self.training else getattr(self.vision_tower, "_orig_mod", self.vision_tower)
        raw_vt = self._unwrap_peft(vt)
        out = vt(pixel_values=pixel_values)
        feats = raw_vt.head(out.pooler_output)
        return feats, getattr(out, "last_hidden_state", None)

    def encode_text(self, text_inputs: Dict[str, torch.Tensor]):
        tt = self.text_tower if self.training else getattr(self.text_tower, "_orig_mod", self.text_tower)
        raw_tt = self._unwrap_peft(tt)
        input_ids = text_inputs.get("input_ids", text_inputs.get("ids"))
        out = tt(input_ids=input_ids, attention_mask=None)
        feats = raw_tt.head(out.pooler_output)
        return feats, getattr(out, "last_hidden_state", None)
    

_ARCH_MAP = {
    "siglip2": Siglip,
    "tipsv2": TIPsv2,
    "fgclip2": FGClip,
    "bioclip2": BioClip2,
}


def build_dual_tower_model(
    cfg: Config,
    classes: Optional[List[str]] = None,
    transform=None,
) -> BaseDualTowerModel:
    arch = cfg.model.arch.lower()
    if arch not in _ARCH_MAP:
        raise ValueError(f"不支持的架构类型: {arch}，可选: {list(_ARCH_MAP.keys())}")

    cls = _ARCH_MAP[arch]
    return cls(
        model_cfg=cfg.model,
        train_cfg=cfg.train,
        classes=classes,
        transform=transform,
    )


build_model = build_dual_tower_model
