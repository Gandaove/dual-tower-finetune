"""细粒度视觉增强与多子原型分类头模块（纯结构前向，不含任何损失计算）。

提供 4 个与具体双塔基座解耦的通用结构组件：
1. ExplicitMultiHeadAttention: 纯原生线性+矩阵乘多头注意力（兼容 Dynamo ONNX 与动态批次 TRT）；
2. MultiLayerTokenFusion: 跨层空间 Patch Token 加权融合（自动适配不同主干特征维度）；
3. FineGrainedPartNeck: 前景显著性加权 + 多部件 Query 解码 + 零初始化输出投影残差融合；
4. DiscriminativeMetricHead: 全类 Sub-Center 多子原型余弦相似度分类头。
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ExplicitMultiHeadAttention(nn.Module):
    """纯原生算子多头注意力，支持 QK-Norm 防止细粒度场景注意力均匀坍缩。"""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, qk_norm: bool = True):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) 必须能被 num_heads ({num_heads}) 整除")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qk_norm = bool(qk_norm)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self._max_log_scale = math.log(50.0)

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)
        if self.qk_norm:
            self.logit_scale = nn.Parameter(torch.full((1, num_heads, 1, 1), math.log(10.0)))
        else:
            self.register_parameter("logit_scale", None)

    @staticmethod
    def _l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x / torch.sqrt(torch.sum(x * x, dim=-1, keepdim=True) + eps)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, q_len, dim = query.shape
        k_len = key.shape[1]

        q = self.q_proj(query).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(bsz, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(bsz, k_len, self.num_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q = self._l2_norm(q)
            k = self._l2_norm(k)
            scale = torch.clamp(self.logit_scale, max=self._max_log_scale).exp().to(dtype=q.dtype)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        attn_weights = F.softmax(scores, dim=-1)
        attn_probs = self.attn_drop(attn_weights)

        out = torch.matmul(attn_probs, v).transpose(1, 2).contiguous().view(bsz, q_len, dim)
        return self.out_proj(out), attn_weights


class MultiLayerTokenFusion(nn.Module):
    """多层空间 Patch Token 可学习加权融合与维度对齐。"""

    def __init__(self, num_layers: int, in_dim: int, out_dim: int):
        super().__init__()
        self.num_layers = max(1, int(num_layers))
        self.layer_logits = nn.Parameter(torch.zeros(self.num_layers))
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, layer_tokens: List[torch.Tensor]) -> torch.Tensor:
        if not layer_tokens:
            raise ValueError("MultiLayerTokenFusion 接收到空的 layer_tokens")
        n = len(layer_tokens)
        weights = F.softmax(self.layer_logits[:n], dim=0).to(dtype=layer_tokens[0].dtype)
        fused = layer_tokens[0] * weights[0]
        for w, tok in zip(weights[1:], layer_tokens[1:]):
            fused = fused + tok.to(dtype=fused.dtype) * w
        return self.proj(self.norm(fused))


class _PartDecoderLayer(nn.Module):
    """Pre-LN 多部件解码层：Cross-Attention -> Self-Attention -> FFN。"""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 2.0, dropout: float = 0.1):
        super().__init__()
        self.norm_q1 = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.cross_attn = ExplicitMultiHeadAttention(embed_dim, num_heads, dropout=dropout, qk_norm=True)

        self.norm_q2 = nn.LayerNorm(embed_dim)
        self.self_attn = ExplicitMultiHeadAttention(embed_dim, num_heads, dropout=dropout, qk_norm=True)

        self.norm_ffn = nn.LayerNorm(embed_dim)
        hidden_dim = max(embed_dim, int(embed_dim * mlp_ratio))
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mem = self.norm_kv(memory)
        q_cross, attn_w = self.cross_attn(self.norm_q1(queries), mem, mem)
        queries = queries + q_cross
        q_self, _ = self.self_attn(self.norm_q2(queries), queries, queries)
        queries = queries + q_self
        queries = queries + self.ffn(self.norm_ffn(queries))
        return queries, attn_w


class FineGrainedPartNeck(nn.Module):
    """多层融合 + 前景显著性加权 + 多部件 Query 解码 + 零初始化输出投影残差融合。"""

    def __init__(
        self,
        patch_dim: int,
        embed_dim: int,
        num_layers: int = 4,
        num_parts: int = 8,
        num_heads: int = 8,
        num_decoder_layers: int = 2,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_layers = max(1, int(num_layers))
        self.num_parts = max(1, int(num_parts))

        self.token_fusion = MultiLayerTokenFusion(self.num_layers, patch_dim, embed_dim)
        self.salience_scorer = nn.Sequential(
            nn.Linear(embed_dim, max(64, embed_dim // 4)),
            nn.GELU(),
            nn.Linear(max(64, embed_dim // 4), 1),
        )

        self.part_queries = nn.Parameter(torch.empty(1, self.num_parts, embed_dim))
        if self.num_parts <= embed_dim:
            nn.init.orthogonal_(self.part_queries[0])
        else:
            nn.init.normal_(self.part_queries, std=0.02)

        self.decoder_layers = nn.ModuleList([
            _PartDecoderLayer(embed_dim, num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(max(1, int(num_decoder_layers)))
        ])

        self.part_pool_norm = nn.LayerNorm(embed_dim)
        self.part_pool_proj = nn.Linear(embed_dim, embed_dim)
        # 零初始化输出投影：第 0 步保持恒等映射不破坏预训练表征，同时保证各解码层第 0 步后即获方向梯度
        nn.init.zeros_(self.part_pool_proj.weight)
        nn.init.zeros_(self.part_pool_proj.bias)

    def forward(
        self,
        global_emb: torch.Tensor,
        layer_tokens: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        tokens = self.token_fusion(layer_tokens)
        sal = torch.sigmoid(self.salience_scorer(tokens))
        tokens = tokens * (0.5 + sal)

        bsz = tokens.shape[0]
        queries = self.part_queries.to(dtype=tokens.dtype).expand(bsz, -1, -1)

        last_attn: Optional[torch.Tensor] = None
        for layer in self.decoder_layers:
            queries, last_attn = layer(queries, tokens)

        normed_parts = self.part_pool_norm(queries)
        part_feat = self.part_pool_proj(normed_parts.mean(dim=1))
        out = global_emb + part_feat.to(dtype=global_emb.dtype)

        aux: Dict[str, torch.Tensor] = {}
        if self.training and last_attn is not None:
            aux["attn_weights"] = last_attn
            aux["part_feats"] = normed_parts
        return out, aux


class DiscriminativeMetricHead(nn.Module):
    """全类 Sub-Center 多子原型分类头（仅负责参数维护与余弦相似度前向）。"""

    def __init__(
        self,
        num_classes: int,
        embed_dim: int,
        num_subcenters: int = 3,
        scale: float = 30.0,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.embed_dim = int(embed_dim)
        self.num_subcenters = max(1, int(num_subcenters))
        self.scale = float(scale)

        self.sub_centers = nn.Parameter(
            torch.empty(self.num_classes, self.num_subcenters, self.embed_dim)
        )
        with torch.no_grad():
            nn.init.normal_(self.sub_centers, std=0.02)
            self.sub_centers.copy_(F.normalize(self.sub_centers, dim=-1))

    @torch.no_grad()
    def init_from_prototypes(self, prototypes: torch.Tensor, noise_std: float = 0.02, seed: int = 42) -> None:
        if prototypes.shape != (self.num_classes, self.embed_dim):
            raise ValueError(
                f"原型形状不匹配: 期望 {(self.num_classes, self.embed_dim)}, 实际 {tuple(prototypes.shape)}"
            )
        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(
            self.num_classes,
            self.num_subcenters,
            self.embed_dim,
            generator=gen,
            dtype=torch.float32,
        ) * float(noise_std)
        base = F.normalize(prototypes.detach().float().cpu(), dim=-1).unsqueeze(1).expand(
            -1, self.num_subcenters, -1
        )
        init_w = F.normalize(base + noise, dim=-1).to(
            device=self.sub_centers.device,
            dtype=self.sub_centers.dtype,
        )
        self.sub_centers.copy_(init_w)

    def infer_logits(self, image_emb_norm: torch.Tensor) -> torch.Tensor:
        centers = F.normalize(self.sub_centers.float(), dim=-1).reshape(
            self.num_classes * self.num_subcenters, self.embed_dim
        )
        cos_all = torch.matmul(image_emb_norm.float(), centers.t()).view(
            -1, self.num_classes, self.num_subcenters
        )
        return cos_all.max(dim=-1).values

    def forward(self, image_emb: torch.Tensor) -> torch.Tensor:
        img_norm = F.normalize(image_emb.float(), dim=-1)
        return self.infer_logits(img_norm)
