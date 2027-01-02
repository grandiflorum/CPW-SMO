from __future__ import annotations

import math
import os
import sys
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

try:
    from scipy.spatial import cKDTree
except Exception:
    cKDTree = None


class FourierCoordMLP(nn.Module):

    def __init__(self, out_dim: int, n_freq: int = 8, hidden: int = 128,
                 input_scale: float = 1.0):
        super().__init__()
        self.n_freq = int(n_freq)
        self.input_scale = float(input_scale)
        in_dim = 2 + 4 * self.n_freq
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def encode(self, coords: Tensor) -> Tensor:

        c = coords * self.input_scale
        feats = [c]
        for i in range(self.n_freq):
            w = (2.0 ** i) * math.pi
            x = c[..., 0:1] * w
            y = c[..., 1:2] * w
            feats.extend([torch.sin(x), torch.cos(x), torch.sin(y), torch.cos(y)])
        return torch.cat(feats, dim=-1)

    def forward(self, coords: Tensor) -> Tensor:
        return self.net(self.encode(coords))


def knn_indices(coords: Tensor, k: int) -> Tensor:
    n = int(coords.shape[0])
    k = min(int(k), n)
    if cKDTree is not None:
        pts = coords.detach().cpu().numpy()
        tree = cKDTree(pts)
        dist, idx = tree.query(pts, k=k)
        idx = idx.reshape(n, k)
        return torch.from_numpy(idx.astype("int64"))

    c = coords.detach().cpu()
    d = torch.cdist(c, c)
    return d.topk(k, largest=False).indices


class PointTransformerBlock(nn.Module):

    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.0,
                 dropout: float = 0.0, chunk_size: Optional[int] = None):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.chunk_size = chunk_size
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

        self.pos_mlp = FourierCoordMLP(dim, n_freq=6, hidden=max(64, dim // 2),
                                       input_scale=1.0)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
        self._checkpoint = True

    def _chunk(self, F_all: Tensor, coords: Tensor, idx: Tensor,
               nbr_c: Tensor) -> Tensor:

        B, _, d = F_all.shape
        x_raw = F_all[:, idx]
        q_in = self.norm1(x_raw)
        k_in = self.norm1(F_all[:, nbr_c])

        qkv_q = self.qkv(q_in).reshape(B, idx.numel(), 3, self.num_heads,
                                       self.head_dim)
        q = qkv_q[:, :, 0].permute(0, 2, 1, 3)

        qkv_k = self.qkv(k_in).reshape(B, idx.numel(), k_in.shape[2], 3,
                                       self.num_heads, self.head_dim)

        rel = coords[nbr_c] - coords[idx].unsqueeze(1)
        pos = self.pos_mlp(rel)
        pos = pos.view(idx.numel(), k_in.shape[2], self.num_heads,
                       self.head_dim).permute(2, 0, 1, 3)
        pos = pos.unsqueeze(0)

        k = qkv_k[:, :, :, 1].permute(0, 3, 1, 2, 4)
        v = qkv_k[:, :, :, 2].permute(0, 3, 1, 2, 4)
        k = k + pos
        v = v + pos

        logits = torch.einsum("bhid,bhikd->bhik", q, k) * self.scale
        attn = torch.softmax(logits, dim=-1)
        out = torch.einsum("bhik,bhikd->bhid", attn, v)
        out = out.permute(0, 2, 1, 3).reshape(B, idx.numel(), d)
        out = self.proj(out)
        out = self.drop(out)

        h = x_raw + out
        h = h + self.ff(self.norm2(h))
        return h

    def forward(self, F_in: Tensor, coords: Tensor, nbr: Tensor) -> Tensor:
        N = F_in.shape[1]
        chunk = int(self.chunk_size or N)
        chunk = max(1, min(chunk, N))
        outs = []
        use_ckpt = self._checkpoint and torch.is_grad_enabled() and chunk < N
        for start in range(0, N, chunk):
            end = min(N, start + chunk)
            idx = torch.arange(start, end, device=F_in.device)
            nbr_c = nbr[start:end]
            if use_ckpt:
                out = checkpoint(
                    self._chunk, F_in, coords, idx, nbr_c,
                    use_reentrant=False,
                )
            else:
                out = self._chunk(F_in, coords, idx, nbr_c)
            outs.append(out)
        return torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]


class CrossAttentionBlock(nn.Module):

    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.0,
                 dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, 2 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim), nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, q_in: Tensor, kv_in: Tensor,
                kv_mask: Optional[Tensor] = None) -> Tensor:
        B, Lq, d = q_in.shape
        Lk = kv_in.shape[1]
        q = self.norm_q(q_in)
        kv = self.norm_kv(kv_in)
        q = self.q_proj(q).reshape(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(kv).reshape(B, Lk, 2, self.num_heads, self.head_dim)
        k = kv[:, :, 0].permute(0, 2, 1, 3)
        v = kv[:, :, 1].permute(0, 2, 1, 3)
        logits = torch.einsum("bhid,bhkd->bhik", q, k) * self.scale
        if kv_mask is not None:
            logits = logits.masked_fill(~kv_mask[:, None, None, :], -1e9)
        attn = torch.softmax(logits, dim=-1)
        out = torch.einsum("bhik,bhkd->bhid", attn, v)
        out = out.transpose(1, 2).reshape(B, Lq, d)
        out = self.drop(self.out_proj(out))
        h = q_in + out
        h = h + self.ff(self.norm2(h))
        return h


class GlobalSelfAttentionBlock(nn.Module):

    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.0,
                 dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim), nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, F_in: Tensor) -> Tensor:
        B, N, d = F_in.shape
        x = self.norm1(F_in)
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        out = out.transpose(1, 2).reshape(B, N, d)
        out = self.drop(self.proj(out))
        h = F_in + out
        h = h + self.ff(self.norm2(h))
        return h


class AttentionPool(nn.Module):

    def __init__(self, dim: int, n_latents: int = 32, num_heads: int = 4,
                 mlp_ratio: float = 2.0, dropout: float = 0.0):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(n_latents, dim) * 0.02)
        self.block1 = CrossAttentionBlock(dim, num_heads, mlp_ratio, dropout)
        self.block2 = CrossAttentionBlock(dim, num_heads, mlp_ratio, dropout)

    def forward(self, tokens: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        B = tokens.shape[0]
        q = self.latents.unsqueeze(0).expand(B, -1, -1)
        q = self.block1(q, tokens, kv_mask=mask)
        q = self.block2(q, tokens, kv_mask=mask)
        return q


def grid_support_points(n_f: int, sigma_max: float, device=None):
    fmax = 1.0 + float(sigma_max)
    x = torch.linspace(-fmax, fmax, n_f, device=device)
    fx, fy = torch.meshgrid(x, x, indexing="xy")
    r2 = fx * fx + fy * fy
    return fx, fy, r2


__all__ = [
    "FourierCoordMLP",
    "knn_indices",
    "PointTransformerBlock",
    "CrossAttentionBlock",
    "GlobalSelfAttentionBlock",
    "AttentionPool",
    "grid_support_points",
]
