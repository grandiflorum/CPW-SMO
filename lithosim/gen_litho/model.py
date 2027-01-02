from __future__ import annotations

import os
import sys
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

_HERE = os.path.dirname(os.path.abspath(__file__))
_HOPKINS = os.path.join(os.path.dirname(_HERE), "gen_hopkins")
if _HOPKINS not in sys.path:
    sys.path.insert(0, _HOPKINS)

from .config import GenLithoConfig
from .point_transformer import (
    AttentionPool,
    FourierCoordMLP,
    GlobalSelfAttentionBlock,
    PointTransformerBlock,
    knn_indices,
)


class GenLitho(nn.Module):

    def __init__(self, config: GenLithoConfig):
        super().__init__()
        self.config = config
        d = int(config.d_model)
        heads = int(config.num_heads)
        dk = int(config.attn_k)
        chunk = int(config.query_chunk)

        self.input_proj = nn.Sequential(
            nn.Linear(4, d), nn.GELU(), nn.Linear(d, d)
        )
        self.coord_enc = FourierCoordMLP(d, n_freq=8, hidden=128)
        self.encoder = nn.ModuleList([
            PointTransformerBlock(d, heads, config.mlp_ratio,
                                  config.dropout, chunk_size=chunk)
            for _ in range(int(config.encoder_depth))
        ])
        self.global_blocks = nn.ModuleList([
            GlobalSelfAttentionBlock(d, heads, config.mlp_ratio, config.dropout)
            for _ in range(int(getattr(config, "global_attn_layers", 1)))
        ])
        self.pool = AttentionPool(d, n_latents=32, num_heads=heads,
                                  mlp_ratio=config.mlp_ratio,
                                  dropout=config.dropout)

        k0 = int(config.n_kernels_tcc0)
        k2 = int(config.n_kernels_tcc2)
        fh = max(256, 2 * d)
        in_dim = 2 * d + 4
        self.coef_head_tcc0 = nn.Sequential(
            nn.Linear(in_dim, fh), nn.GELU(),
            nn.Linear(fh, fh), nn.GELU(), nn.Linear(fh, k0),
        )

        self.coef_head_tcc2 = nn.Sequential(
            nn.Linear(in_dim, fh), nn.GELU(),
            nn.Linear(fh, fh), nn.GELU(), nn.Linear(fh, 3 * k2),
        )
        self.lam_head_tcc0 = nn.Sequential(
            nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, k0)
        )
        self.lam_head_tcc2 = nn.Sequential(
            nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, k2)
        )
        self.lam_raw_scale_tcc0 = nn.Parameter(torch.tensor(200.0))
        nn.init.zeros_(self.lam_head_tcc0[-1].bias)


        nn.init.constant_(self.lam_head_tcc2[-1].bias, 0.05)
        nn.init.normal_(self.lam_head_tcc2[-1].weight, std=1e-3)


        for head in (self.coef_head_tcc0, self.coef_head_tcc2):
            nn.init.normal_(head[-1].weight, std=1e-3)
            nn.init.zeros_(head[-1].bias)

        self._grid_cache: Dict[Tuple[int, str], Dict[str, Tensor]] = {}
        self._k = dk


    def _grid(self, n_f: int, device: torch.device) -> Dict[str, Tensor]:
        key = (int(n_f), str(device))
        if key in self._grid_cache:
            return self._grid_cache[key]
        cfg = self.config
        fmax = 1.0 + float(cfg.sigma_max)
        x = torch.linspace(-fmax, fmax, n_f, dtype=torch.float32)
        fx, fy = torch.meshgrid(x, x, indexing="xy")
        r2 = fx * fx + fy * fy
        src_r = min(float(cfg.sigma_max), 1.0)
        src_mask = r2 <= (src_r * src_r + 1e-12)
        src_idx = torch.nonzero(src_mask.reshape(-1), as_tuple=False).reshape(-1)
        iy = torch.div(src_idx, n_f, rounding_mode="floor")
        ix = src_idx - iy * n_f
        c = n_f // 2
        shift_idx = (((iy - c) % n_f) * n_f + ((ix - c) % n_f))
        src_xy_abs = torch.stack([fx.reshape(-1)[src_idx],
                                  fy.reshape(-1)[src_idx]], dim=-1)
        src_xy = src_xy_abs / fmax
        src_nbr = knn_indices(src_xy, self._k).to(device)


        r2_dev = (fx.to(device) ** 2 + fy.to(device) ** 2)
        p0 = (r2_dev <= 1.0).to(torch.float32)
        rad = torch.clamp(
            float(cfg.n_medium) ** 2 - float(cfg.na) ** 2 * r2_dev, min=0.0
        )
        pa = p0 * rad
        palpha = p0 * torch.sqrt(rad)
        rfft0 = torch.fft.rfft2(p0)
        rffta = torch.fft.rfft2(pa)
        rfftal = torch.fft.rfft2(palpha)

        g = {
            "src_idx": src_idx.to(device),
            "shift_idx": shift_idx.to(device),
            "src_xy": src_xy.to(device),
            "src_nbr": src_nbr,
            "rfft_p0": rfft0,
            "rfft_pa": rffta,
            "rfft_palpha": rfftal,
        }
        self._grid_cache[key] = g
        return g

    def _source_tokens(self, source: Tensor, g: Dict[str, Tensor]):
        B = source.shape[0]
        nf = source.shape[-1]
        flat = source.reshape(B, nf * nf)
        vals = flat[:, g["src_idx"]]
        smax = vals.amax(dim=1, keepdim=True).clamp_min(1e-12)
        s_norm = vals / smax
        log_s = torch.log10(s_norm.clamp_min(1e-6)) / 6.0 + 1.0
        log_s = log_s.clamp(0.0, 1.0)
        active = (vals > float(self.config.source_threshold) * smax).to(torch.float32)
        power = vals * (float(self.config.df) ** 2)
        feats = torch.stack([s_norm, log_s, active, power * 100.0], dim=-1)
        coord_feat = self.coord_enc(g["src_xy"]).unsqueeze(0).expand(B, -1, -1)
        x = self.input_proj(feats) + coord_feat
        return x, active, feats, coord_feat

    def _render(self, coef: Tensor, g: Dict[str, Tensor],
                rfft_basis: Tensor) -> Tensor:
        B, M, K = coef.shape
        nf = int(g["rfft_p0"].shape[0])
        vals = coef.transpose(1, 2)
        idx = g["shift_idx"].view(1, 1, -1).expand(B, K, -1)
        cgrid = torch.zeros(B, K, nf * nf, device=coef.device,
                            dtype=coef.dtype)
        cgrid = cgrid.scatter(2, idx, vals).reshape(B, K, nf, nf)
        cr = torch.fft.rfft2(cgrid)
        out = torch.fft.irfft2(cr * rfft_basis.unsqueeze(0), s=(nf, nf))
        return out


    def forward(self, source: Tensor,
                heads: Tuple[str, ...] = ("tcc0", "tcc2")) -> Dict[str, Tensor]:
        if source.dim() == 2:
            source = source.unsqueeze(0)
        if source.dim() != 3 or source.shape[-1] != source.shape[-2]:
            raise ValueError(f"source must be (B,N_f,N_f), got {tuple(source.shape)}")
        B, nf, _ = source.shape
        device = source.device
        g = self._grid(nf, device)
        src_xy = g["src_xy"]

        x, active, feats, coord_feat = self._source_tokens(source, g)
        for layer in self.encoder:
            x = layer(x, src_xy, g["src_nbr"])
        for layer in self.global_blocks:
            x = layer(x)
        summary = self.pool(x)
        gvec = torch.cat([summary.mean(dim=1), x.mean(dim=1)], dim=-1)
        coef_in = torch.cat([x, coord_feat, feats], dim=-1)

        out: Dict[str, Tensor] = {}

        def _normalize(field: Tensor) -> Tensor:
            if bool(getattr(self.config, "orthonormalize_fields", True)):


                B_, K_, H_, W_ = field.shape
                X = field.reshape(B_, K_, H_ * W_)
                Q, R = torch.linalg.qr(X.transpose(1, 2), mode="reduced")
                return Q.transpose(1, 2).reshape(B_, K_, H_, W_)
            norm = field.flatten(2).norm(dim=-1, keepdim=True).clamp_min(
                float(self.config.field_norm_eps)
            )
            return field / norm.view(field.shape[0], field.shape[1], 1, 1)

        if "tcc0" in heads:
            c0 = self.coef_head_tcc0(coef_in) * active.unsqueeze(-1)
            phi0 = _normalize(self._render(c0, g, g["rfft_p0"]))
            scale0 = F.softplus(self.lam_raw_scale_tcc0)
            lam0 = F.softplus(self.lam_head_tcc0(gvec)) * scale0
            out["phi_tcc0"] = phi0
            out["lam_tcc0"] = lam0
        if "tcc2" in heads:
            k2 = int(self.config.n_kernels_tcc2)
            c2 = self.coef_head_tcc2(coef_in) * active.unsqueeze(-1)
            c20, c2a, c2al = torch.chunk(c2, 3, dim=-1)
            field2 = (self._render(c20, g, g["rfft_p0"])
                      + self._render(c2a, g, g["rfft_pa"])
                      + self._render(c2al, g, g["rfft_palpha"]))
            phi2 = _normalize(field2)
            lam2 = self.lam_head_tcc2(gvec)
            out["phi_tcc2"] = phi2
            out["lam_tcc2"] = lam2
        return out

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


__all__ = ["GenLitho"]
