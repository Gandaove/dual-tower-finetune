"""损失函数集合。

设计原则: 模型 forward 输出的是 原始归一化前的嵌入 (image_emb, text_emb);
温度/偏置为可学习标量, 由本模块持有并在 forward 内对 logits 施加。
这样冻结文本塔时, logit_scale/bias 仍可被训练, 满足 Skill §2.1 工程注意。
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Tuple, Union

from utils.logger import get_logger

_log = get_logger("loss")


class SiglipSigmoidLoss(nn.Module):
    """逐对 Sigmoid 二分类对比损失 (采用数值稳定的 BCEWithLogits 实现)。

    对齐 SigLIP 标准论文与 Google 原生实现：
    - 正样本目标为 1，负样本目标为 0
    - logit_scale 施加上限截断保护，防止混合精度下溢或溢出
    """

    def __init__(
        self, 
        learnable_logit: bool = True, 
        init_scale: Union[str, float, None] = "auto",
        init_bias: Union[str, float, None] = "auto",
        max_scale: float = 100.0,
        label_constrain: bool = False,
    ):
        super().__init__()
        self.learnable = learnable_logit
        self.cfg_scale = init_scale
        self.cfg_bias = init_bias
        self.pos_set = None

        default_log_scale = math.log(10.0)
        default_bias = -10.0
        if isinstance(init_scale, (int, float)):
            default_log_scale = math.log(float(init_scale))
        if isinstance(init_bias, (int, float)):
            default_bias = float(init_bias)

        if self.learnable:
            self.logit_scale = nn.Parameter(torch.tensor(default_log_scale, dtype=torch.float32))
            self.logit_bias = nn.Parameter(torch.tensor(default_bias, dtype=torch.float32))
        else:
            self.register_buffer("logit_scale", torch.tensor(default_log_scale, dtype=torch.float32))
            self.register_buffer("logit_bias", torch.tensor(default_bias, dtype=torch.float32))

        self.max_scale = math.log(max_scale)
        self.label_constrain = label_constrain

    def set_positive_alias(self, positive_alias_list):
        self.pos_set = set(positive_alias_list)

    def sync_from_model_params(self, model: nn.Module):
        '''从权重同步logit_scale, logit_bias'''
        with torch.no_grad():
            if str(self.cfg_scale).lower() in ("auto", "none"):
                if hasattr(model, "logit_scale") and isinstance(model.logit_scale, (nn.Parameter, torch.Tensor)):
                    self.logit_scale.fill_(model.logit_scale.detach().cpu().item())
            if str(self.cfg_bias).lower() in ("auto", "none"):
                if hasattr(model, "logit_bias") and isinstance(model.logit_bias, (nn.Parameter, torch.Tensor)):
                    self.logit_bias.fill_(model.logit_bias.detach().cpu().item())

    def forward(self, image_emb: torch.Tensor, text_emb: torch.Tensor, labels: Optional[List[str]] = None, **kwargs) -> torch.Tensor:
        image_emb = F.normalize(image_emb.float(), dim=-1)
        text_emb = F.normalize(text_emb.float(), dim=-1)

        # 约束 scale 范围，避免梯度爆炸或下溢归零
        scale = torch.clamp(self.logit_scale, min=math.log(1e-3), max=self.max_scale).exp()
        logits = scale * (image_emb @ text_emb.t()) + self.logit_bias  # [B, B]

        b = logits.size(0)
        if labels is not None and self.label_constrain:
            lbl_arr = np.array(labels)
            target_matrix = (lbl_arr[:, None] == lbl_arr[None, :])

            is_neg_bg = (lbl_arr == "negative")
            is_nonobj = (lbl_arr == "nonobject")
            is_unpaired = is_neg_bg | is_nonobj

            target_matrix[is_unpaired, :] = False
            target_matrix[:, is_unpaired] = False
            target_t = torch.tensor(target_matrix, device=logits.device, dtype=logits.dtype)

            # 构造损失计算权重掩码 weight_mask [B, B]
            weight_mask = torch.ones((b, b), device=logits.device, dtype=logits.dtype)

            # 屏蔽所有 negative 和 nonobject 的 text 行
            unpaired_t = torch.tensor(is_unpaired, device=logits.device, dtype=torch.bool)
            weight_mask[:, unpaired_t] = 0.0

            # 对于 nonobject 的 image 行：只排斥正类文本
            if self.pos_set and is_nonobj.any():
                is_named_neg_col = np.array([(lbl not in self.pos_set) and (lbl not in ("negative", "nonobject")) for lbl in lbl_arr])
                if is_named_neg_col.any():
                    nonobj_row_t = torch.tensor(is_nonobj, device=logits.device, dtype=torch.bool)
                    named_neg_col_t = torch.tensor(is_named_neg_col, device=logits.device, dtype=torch.bool)
                    weight_mask[nonobj_row_t[:, None] & named_neg_col_t[None, :]] = 0.0

            loss_mat = F.binary_cross_entropy_with_logits(logits, target_t, reduction="none")
            loss = (loss_mat * weight_mask).sum() / b
        else:
            target_t = torch.eye(b, device=logits.device, dtype=logits.dtype)
            loss = F.binary_cross_entropy_with_logits(logits, target_t, reduction="sum") / b
        return loss


class InfoNCELoss(nn.Module):
    """对称 InfoNCE (带温度截断保护)。"""

    def __init__(
        self, 
        learnable_logit: bool = True, 
        init_scale: Union[str, float, None] = "auto",
        label_smoothing: float = 0.0, 
        max_scale: float = 100.0
    ):
        super().__init__()
        self.learnable = learnable_logit
        self.cfg_scale = init_scale
        self.pos_set = None
        default_log_scale = math.log(10.0)
        if isinstance(init_scale, (int, float)):
            default_log_scale = math.log(float(init_scale))

        if self.learnable:
            self.logit_scale = nn.Parameter(torch.tensor(default_log_scale, dtype=torch.float32))
        else:
            self.register_buffer("logit_scale", torch.tensor(default_log_scale, dtype=torch.float32))

        self.label_smoothing = label_smoothing
        self.max_scale = math.log(max_scale)

    def set_positive_alias(self, positive_alias_list):
        self.pos_set = set(positive_alias_list)

    def sync_from_model_params(self, model: nn.Module):
        '''从权重同步logit_scale'''
        with torch.no_grad():
            if str(self.cfg_scale).lower() in ("auto", "none"):
                if hasattr(model, "logit_scale") and isinstance(model.logit_scale, (nn.Parameter, torch.Tensor)):
                    self.logit_scale.fill_(model.logit_scale.detach().cpu().item())

    def forward(self, image_emb: torch.Tensor, text_emb: torch.Tensor, **kwargs) -> torch.Tensor:
        image_emb = F.normalize(image_emb.float(), dim=-1)
        text_emb = F.normalize(text_emb.float(), dim=-1)

        scale = torch.clamp(self.logit_scale, min=math.log(1e-3), max=self.max_scale).exp()
        logits = scale * (image_emb @ text_emb.t())  # [B, B]

        labels = torch.arange(logits.size(0), device=logits.device)
        loss_i = F.cross_entropy(logits, labels, label_smoothing=self.label_smoothing)
        loss_t = F.cross_entropy(logits.t(), labels, label_smoothing=self.label_smoothing)
        return 0.5 * (loss_i + loss_t)


class TIPsv2Loss(nn.Module):
    """TIPsv2 损失 (补齐 Mask 屏蔽与局部协同防崩机制)"""

    def __init__(
        self,
        learnable_logit: bool = True,
        global_name: str = "siglip",
        label_smoothing: float = 0.0,
        init_scale: Union[str, float, None] = "auto",
        init_bias: Union[str, float, None] = "auto",
        max_scale: float = 100.0,
        label_constrain: bool = False,
    ):
        super().__init__()
        if global_name == "infonce":
            self.global_loss = InfoNCELoss(
                learnable_logit,
                init_scale=init_scale,
                label_smoothing=label_smoothing, 
                max_scale=max_scale,
            )
        elif global_name == "sigmoid":
            self.global_loss = SiglipSigmoidLoss(
                learnable_logit, 
                init_scale=init_scale,
                init_bias=init_bias,
                max_scale=max_scale,
                label_constrain=label_constrain,
            )
        else:
            raise ValueError(f"Not support {global_name} of TIPsv2 Loss choice!")

    def set_positive_alias(self, positive_alias_list):
        if isinstance(self.global_loss, SiglipSigmoidLoss):
            self.global_loss.set_positive_alias(positive_alias_list)

    def sync_from_model_params(self, model: nn.Module):
        if hasattr(self.global_loss, "sync_from_model_params"):
            self.global_loss.sync_from_model_params(model)
        if not hasattr(model, "logit_scale") and str(getattr(self.global_loss, "cfg_scale", "")).lower() in ("auto", "none"):
            temp = getattr(getattr(model, "config", None), "temperature", None)
            if isinstance(temp, (int, float)) and temp > 0 and hasattr(self.global_loss, "logit_scale"):
                with torch.no_grad():
                    init_val = min(math.log(1.0 / float(temp)), self.global_loss.max_scale)
                    self.global_loss.logit_scale.fill_(init_val)

    def forward(
        self,
        image_emb: torch.Tensor,
        text_emb: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        loss = self.global_loss(image_emb, text_emb, **kwargs)

        return loss


class ConsistencyLoss(nn.Module):
    """Clean / Degraded 双视图余弦一致性损失。"""

    def forward(self, deg_emb: torch.Tensor, clean_emb: torch.Tensor) -> torch.Tensor:
        e_deg = F.normalize(deg_emb.float(), dim=-1)
        e_clean = F.normalize(clean_emb.float(), dim=-1)
        return (1.0 - (e_deg * e_clean).sum(dim=-1)).mean()


class PartDiversityLoss(nn.Module):
    """部件空间注意力图与部件输出特征的正交多样性正则。"""

    @staticmethod
    def _off_diag_ms(x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x.float(), dim=-1)
        gram = torch.bmm(x_norm, x_norm.transpose(1, 2))
        m = gram.size(1)
        eye = torch.eye(m, device=gram.device, dtype=gram.dtype).unsqueeze(0)
        off_diag = gram * (1.0 - eye)
        return (off_diag.pow(2).sum(dim=(1, 2)) / max(1, m * (m - 1))).mean()

    def forward(self, attn_weights: torch.Tensor, part_feats: torch.Tensor) -> torch.Tensor:
        div_attn = self._off_diag_ms(attn_weights.float().mean(dim=1))
        div_feat = self._off_diag_ms(part_feats)
        return 0.5 * (div_attn + div_feat)


class SubCenterCosFaceLoss(nn.Module):
    """全类 Sub-Center CosFace 角度间隔交叉熵损失（全 FP32 数值稳定）。"""

    def __init__(self, scale: float = 30.0, margin: float = 0.20, label_smoothing: float = 0.02):
        super().__init__()
        self.scale = float(scale)
        self.margin = float(margin)
        self.label_smoothing = float(label_smoothing)

    def forward(self, cos_cls: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid_mask = targets >= 0
        if valid_mask.any():
            valid_cos = cos_cls[valid_mask].float()
            valid_targets = targets[valid_mask]
            one_hot = F.one_hot(valid_targets, num_classes=valid_cos.size(-1)).to(valid_cos.dtype)
            logits = self.scale * (valid_cos - one_hot * self.margin)
            return F.cross_entropy(logits, valid_targets, label_smoothing=self.label_smoothing)
        # 无有效正样本标签时保留零权重连接，防止 DDP find_unused_parameters=False 报错
        return cos_cls.sum() * 0.0


class PrototypeSeparationLoss(nn.Module):
    """高相似原型排斥正则：推开子原型类均值与同 batch 不同类文本嵌入中超过阈值的近邻对。"""

    def __init__(self, sep_threshold: float = 0.75):
        super().__init__()
        self.sep_threshold = float(sep_threshold)

    def forward(
        self,
        sub_centers: torch.Tensor,
        text_emb: Optional[torch.Tensor] = None,
        labels: Optional[List[str]] = None,
    ) -> torch.Tensor:
        cls_proto = F.normalize(
            F.normalize(sub_centers.float(), dim=-1).mean(dim=1), dim=-1
        )
        sim_c = torch.matmul(cls_proto, cls_proto.t())
        eye_c = torch.eye(sim_c.size(0), device=sim_c.device, dtype=torch.bool)
        excess_c = F.relu(sim_c.masked_fill(eye_c, 0.0) - self.sep_threshold)
        cnt_c = (excess_c > 0).float().sum().clamp(min=1.0)
        sep_loss = excess_c.pow(2).sum() / cnt_c

        if text_emb is not None and labels is not None and len(labels) == text_emb.size(0):
            txt_norm = F.normalize(text_emb.float(), dim=-1)
            sim_t = torch.matmul(txt_norm, txt_norm.t())
            clean_lbls = [str(lbl).strip().lower() for lbl in labels]
            n_b = len(clean_lbls)
            diff_mask = torch.tensor(
                [[clean_lbls[i] != clean_lbls[j] for j in range(n_b)] for i in range(n_b)],
                device=sim_t.device,
                dtype=torch.bool,
            )
            excess_t = F.relu(sim_t.masked_fill(~diff_mask, 0.0) - self.sep_threshold)
            cnt_t = (excess_t > 0).float().sum().clamp(min=1.0)
            sep_loss = sep_loss + excess_t.pow(2).sum() / cnt_t

        return sep_loss


class DualTowerCompositeLoss(nn.Module):
    """统一损失组合器：承接主对比损失与全部辅助正则，通过 aux dict 解耦模型与损失。"""

    def __init__(
        self,
        contrastive_loss: nn.Module,
        consistency_lambda: float = 0.0,
        diversity_lambda: float = 0.0,
        metric_lambda: float = 0.0,
        sep_lambda: float = 0.0,
        metric_scale: float = 30.0,
        metric_margin: float = 0.20,
        sep_threshold: float = 0.75,
        label_smoothing: float = 0.02,
    ):
        super().__init__()
        self.contrastive_loss = contrastive_loss
        self.consistency_loss = ConsistencyLoss()
        self.part_diversity_loss = PartDiversityLoss()
        self.metric_margin_loss = SubCenterCosFaceLoss(
            scale=metric_scale,
            margin=metric_margin,
            label_smoothing=label_smoothing,
        )
        self.proto_sep_loss = PrototypeSeparationLoss(sep_threshold=sep_threshold)

        self.consistency_lambda = float(consistency_lambda)
        self.diversity_lambda = float(diversity_lambda)
        self.metric_lambda = float(metric_lambda)
        self.sep_lambda = float(sep_lambda)

    @property
    def global_loss(self) -> nn.Module:
        return getattr(self.contrastive_loss, "global_loss", self.contrastive_loss)

    def set_positive_alias(self, positive_alias_list) -> None:
        if hasattr(self.contrastive_loss, "set_positive_alias"):
            self.contrastive_loss.set_positive_alias(positive_alias_list)

    def sync_from_model_params(self, model: nn.Module) -> None:
        if hasattr(self.contrastive_loss, "sync_from_model_params"):
            self.contrastive_loss.sync_from_model_params(model)

    def forward(
        self,
        image_emb: torch.Tensor,
        text_emb: torch.Tensor,
        labels: Optional[List[str]] = None,
        aux: Optional[Dict[str, Any]] = None,
        return_dict: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Optional[torch.Tensor]]]]:
        contrast_loss = self.contrastive_loss(image_emb, text_emb, labels=labels)
        total_loss = contrast_loss

        loss_dict: Dict[str, Optional[torch.Tensor]] = {
            "contrastive": contrast_loss,
            "consistency": None,
            "part_diversity": None,
            "metric_margin": None,
            "proto_sep": None,
        }

        if aux:
            if (
                self.consistency_lambda > 0.0
                and aux.get("deg_emb") is not None
                and aux.get("clean_emb") is not None
            ):
                cons_loss = self.consistency_loss(aux["deg_emb"], aux["clean_emb"])
                loss_dict["consistency"] = cons_loss
                total_loss = total_loss + self.consistency_lambda * cons_loss

            if (
                self.diversity_lambda > 0.0
                and aux.get("attn_weights") is not None
                and aux.get("part_feats") is not None
            ):
                div_loss = self.part_diversity_loss(aux["attn_weights"], aux["part_feats"])
                loss_dict["part_diversity"] = div_loss
                total_loss = total_loss + self.diversity_lambda * div_loss

            if aux.get("metric_cos") is not None and aux.get("metric_targets") is not None:
                margin_loss = self.metric_margin_loss(aux["metric_cos"], aux["metric_targets"])
                loss_dict["metric_margin"] = margin_loss
                if self.metric_lambda > 0.0:
                    total_loss = total_loss + self.metric_lambda * margin_loss

            if aux.get("sub_centers") is not None:
                sep_loss = self.proto_sep_loss(
                    aux["sub_centers"], text_emb=text_emb, labels=labels
                )
                loss_dict["proto_sep"] = sep_loss
                if self.sep_lambda > 0.0:
                    total_loss = total_loss + self.sep_lambda * sep_loss

        return (total_loss, loss_dict) if return_dict else total_loss


def build_loss(model_cfg) -> nn.Module:
    lc = model_cfg.loss
    name = lc.name
    if name == "auto":
        if model_cfg.arch == "tipsv2":
            name = "tipsv2"
        elif model_cfg.arch == "bioclip2":
            name = "infonce"
        else:
            name = "siglip"

    if name == "siglip":
        contrastive_loss = SiglipSigmoidLoss(
            learnable_logit=lc.learnable_logit,
            init_scale=lc.init_scale,
            init_bias=lc.init_bias,
            max_scale=lc.max_scale,
            label_constrain=lc.label_constrain,
        )
    elif name == "infonce":
        contrastive_loss = InfoNCELoss(
            learnable_logit=lc.learnable_logit,
            init_scale=lc.init_scale,
            label_smoothing=model_cfg.label_smoothing,
            max_scale=lc.max_scale,
        )
    elif name == "tipsv2":
        contrastive_loss = TIPsv2Loss(
            learnable_logit=lc.learnable_logit,
            global_name=lc.tips_global,
            label_smoothing=model_cfg.label_smoothing,
            init_scale=lc.init_scale,
            init_bias=lc.init_bias,
            max_scale=lc.max_scale,
            label_constrain=lc.label_constrain,
        )
    else:
        raise ValueError(f"Unknown loss configuration: {name}")

    vn_cfg = getattr(model_cfg, "vision_neck", None)
    mh_cfg = getattr(model_cfg, "metric_head", None)
    loss_obj = DualTowerCompositeLoss(
        contrastive_loss=contrastive_loss,
        consistency_lambda=float(lc.consistency_lambda or 0.0),
        diversity_lambda=float(getattr(vn_cfg, "diversity_lambda", 0.0) or 0.0),
        metric_lambda=float(getattr(mh_cfg, "metric_lambda", 0.0) or 0.0),
        sep_lambda=float(getattr(mh_cfg, "sep_lambda", 0.0) or 0.0),
        metric_scale=float(getattr(mh_cfg, "scale", 30.0)),
        metric_margin=float(getattr(mh_cfg, "margin", 0.20)),
        sep_threshold=float(getattr(mh_cfg, "sep_threshold", 0.75)),
        label_smoothing=float(getattr(model_cfg, "label_smoothing", 0.0)),
    )
    parts = [type(loss_obj.global_loss).__name__]
    if loss_obj.consistency_lambda > 0.0:
        parts.append("consistency")
    if vn_cfg and getattr(vn_cfg, "enabled", False) and loss_obj.diversity_lambda > 0.0:
        parts.append("part_diversity")
    if mh_cfg and getattr(mh_cfg, "enabled", False) and loss_obj.metric_lambda > 0.0:
        parts.append("metric_margin")
    if mh_cfg and getattr(mh_cfg, "enabled", False) and loss_obj.sep_lambda > 0.0:
        parts.append("proto_sep")
    _log.info(f"[Loss] {type(loss_obj).__name__} ({' + '.join(parts)}) 已构建完成")
    return loss_obj
