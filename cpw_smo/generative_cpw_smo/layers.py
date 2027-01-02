import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

def _require_bool(mask: Tensor, what: str) -> None:
    if mask.dtype != torch.bool:
        raise TypeError(
            f"{what} must be boolean (True = may attend), got {mask.dtype}; "
            f"scaled_dot_product_attention reads a float mask as additive, so 0/1 floats "
            f"would attend to every padded position"
        )

def from_key_mask(key_mask: Optional[Tensor], n_query: int) -> Optional[Tensor]:

    if key_mask is None:
        return None
    _require_bool(key_mask, "key_mask")
    m = key_mask.unsqueeze(-2)
    return m.expand(*m.shape[:-2], n_query, m.shape[-1])

def _head_axis(attn_mask: Optional[Tensor]) -> Optional[Tensor]:

    if attn_mask is None:
        return None
    _require_bool(attn_mask, "attn_mask")
    return attn_mask.unsqueeze(-3)

class MultiheadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model {d_model} must be divisible by n_heads {n_heads}")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x: Tensor, attn_mask: Optional[Tensor] = None) -> Tensor:
        B, L, D = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.d_head)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=_head_axis(attn_mask),
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(y.transpose(1, 2).reshape(B, L, D))

class CrossAttention(nn.Module):

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.kv = nn.Linear(d_model, 2 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(
        self, x: Tensor, context: Tensor, context_mask: Optional[Tensor] = None
    ) -> Tensor:
        B, L, D = x.shape
        S = context.shape[1]
        q = self.q(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        kv = self.kv(context).view(B, S, 2, self.n_heads, self.d_head)
        k, v = kv.permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=_head_axis(from_key_mask(context_mask, L)),
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(y.transpose(1, 2).reshape(B, L, D))

class FeedForward(nn.Module):
    def __init__(self, d_model: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * mult, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)

class EncoderLayer(nn.Module):

    def __init__(self, d_model: int, n_heads: int, ff_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiheadSelfAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, ff_mult, dropout)

    def forward(self, x: Tensor, attn_mask: Optional[Tensor] = None) -> Tensor:
        x = x + self.attn(self.norm1(x), attn_mask)
        return x + self.ff(self.norm2(x))

class DecoderLayer(nn.Module):

    def __init__(self, d_model: int, n_heads: int, ff_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiheadSelfAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = CrossAttention(d_model, n_heads, dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, ff_mult, dropout)

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        self_mask: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None,
    ) -> Tensor:
        x = x + self.self_attn(self.norm1(x), self_mask)
        x = x + self.cross_attn(self.norm2(x), context, context_mask)
        return x + self.ff(self.norm3(x))

def masked_mean(x: Tensor, mask: Optional[Tensor]) -> Tensor:

    if mask is None:
        return x.mean(dim=1)
    w = mask.to(x.dtype).unsqueeze(-1)
    total = w.sum(dim=1).clamp(min=1.0)
    return (x * w).sum(dim=1) / total


def freq_positional_encoding(
    fx: Tensor, fy: Tensor, d_model: int, f_scale: float
) -> Tensor:

    if d_model % 4 != 0:
        raise ValueError(f"d_model must be divisible by 4, got {d_model}")
    n = d_model // 4
    freqs = torch.exp(
        torch.linspace(0.0, math.log(10000.0), n, device=fx.device, dtype=fx.dtype) * -1.0
    )
    ax = (fx / f_scale).unsqueeze(-1) * freqs
    ay = (fy / f_scale).unsqueeze(-1) * freqs
    return torch.cat(
        [torch.sin(ax), torch.cos(ax), torch.sin(ay), torch.cos(ay)], dim=-1
    )
