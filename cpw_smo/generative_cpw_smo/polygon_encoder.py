from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import GenerativeConfig
from .layers import EncoderLayer, from_key_mask, freq_positional_encoding, masked_mean

class PolygonEncoder(nn.Module):

    def __init__(self, cfg: GenerativeConfig):
        super().__init__()
        m = cfg.model
        d = m.d_model
        self.cfg = cfg

        self.vertex_embed = nn.Linear(2, d)
        self.vertex_pos = nn.Embedding(cfg.n_vertices_per_polygon, d)

        self.contour_size = nn.Linear(1, d)
        self.contour_index = nn.Embedding(cfg.max_contours_per_target, d)

        self.bbox = nn.Linear(4, d)

        self.vertex_layers = nn.ModuleList(
            EncoderLayer(d, m.n_heads, m.ff_mult, m.dropout)
            for _ in range(m.n_layers_vertex)
        )
        self.polygon_layers = nn.ModuleList(
            EncoderLayer(d, m.n_heads, m.ff_mult, m.dropout)
            for _ in range(m.n_layers_polygon)
        )
        self.set_layers = nn.ModuleList(
            EncoderLayer(d, m.n_heads, m.ff_mult, m.dropout)
            for _ in range(m.n_layers_set)
        )

        p = cfg.source_patch
        self.patch = p
        self.patch_embed = nn.Linear(p * p, d)
        self.token_norm = nn.LayerNorm(d)
        self.per_target_spectral = bool(getattr(m, "per_target_spectral", True))
        self.cpw_pool = bool(getattr(m, "cpw_pool", True))
        self.set_pool = nn.Linear(2 * d, d) if self.cpw_pool else None

    def _patch_tokens(self, support: Tensor, N_s: int) -> Tensor:

        p = self.patch
        M = support.shape[0]
        pad = (p - N_s % p) % p
        if pad:
            support = F.pad(support, (0, pad, 0, pad))
        n_p = (N_s + pad) // p
        x = support.reshape(M, n_p, p, n_p, p).permute(0, 1, 3, 2, 4)
        x = x.reshape(M, n_p * n_p, p * p)
        tok = self.patch_embed(x)

        ds = 2.0 * self.cfg.cpw.so.sigma_max / (N_s - 1)
        idx = torch.arange(n_p, device=support.device, dtype=support.dtype)
        centre = idx * p + (p - 1) / 2.0 - N_s // 2
        fx, fy = torch.meshgrid(centre * ds, centre * ds, indexing="xy")
        pe = freq_positional_encoding(
            fx.reshape(-1), fy.reshape(-1), tok.shape[-1], self.cfg.cpw.so.sigma_max
        )
        return tok + pe.unsqueeze(0)

    def _spectral_tokens(self, support: Tensor, N_s: int) -> Tensor:

        return self._patch_tokens(support, N_s)

    def forward(
        self, batch: Dict[str, Tensor], support: Tensor, N_s: int,
        support_per_target: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:

        verts = batch["verts"]
        B, T, C, V, _ = verts.shape
        d = self.cfg.model.d_model

        x = self.vertex_embed(verts.reshape(B * T * C, V, 2))
        x = x + self.vertex_pos.weight.unsqueeze(0)
        vm = batch["vert_mask"].reshape(B * T * C, V)
        vm = vm.clone()
        vm[:, 0] = True
        mask1 = from_key_mask(vm, V)
        for layer in self.vertex_layers:
            x = layer(x, mask1)
        vc = min(C, int(self.cfg.model.max_ctx_contours))
        vv = min(V, int(getattr(self.cfg.model, "max_ctx_vertices", 12)))
        tm_ref = batch["target_mask"].reshape(B, T)
        cm_ref = batch["contour_mask"].reshape(B, T, C)
        vtok = x.reshape(B, T, C, V, d)[:, :, :vc, :vv].reshape(B, T, vc * vv, d)
        vmask = vm.reshape(B, T, C, V)[:, :, :vc, :vv]
        vmask = vmask & cm_ref[:, :, :vc, None] & tm_ref[:, :, None, None]
        vmask = vmask.reshape(B, T, vc * vv)
        poly = masked_mean(x, vm).reshape(B * T, C, d)

        nv = batch["vert_mask"].sum(dim=-1)
        poly = poly + self.contour_size(nv.reshape(B * T, C, 1).log1p())
        cidx = torch.arange(C, device=poly.device).clamp(max=self.cfg.max_contours_per_target - 1)
        poly = poly + self.contour_index(cidx).unsqueeze(0)
        cm = batch["contour_mask"].reshape(B * T, C)
        cm = cm.clone()
        cm[:, 0] = True
        if self.per_target_spectral and support_per_target is not None:
            spt = support_per_target
            if spt.dim() == 3:
                spt = spt.unsqueeze(0)
            spt = spt.reshape(B * T, spt.shape[-2], spt.shape[-1])
            per = self._patch_tokens(spt, N_s).to(poly.dtype)
            seq2 = torch.cat([poly, per], dim=1)
            mask2_full = torch.cat(
                [cm, torch.ones(B * T, per.shape[1], dtype=torch.bool, device=poly.device)],
                dim=1,
            )
            mask2 = from_key_mask(mask2_full, C + per.shape[1])
            for layer in self.polygon_layers:
                seq2 = layer(seq2, mask2)
            contour_out = seq2[:, :C]
            tgt = masked_mean(seq2, mask2_full).reshape(B, T, d)
        else:
            mask2 = from_key_mask(cm, C)
            for layer in self.polygon_layers:
                poly = layer(poly, mask2)
            contour_out = poly
            tgt = masked_mean(poly, cm).reshape(B, T, d)

        tgt = tgt + self.bbox(batch["bbox"])
        spec = self._spectral_tokens(support, N_s)
        P = spec.shape[1]
        seq = torch.cat([tgt, spec], dim=1)
        tm = batch["target_mask"]
        ext_mask = torch.cat(
            [tm, torch.ones(B, P, dtype=torch.bool, device=tm.device)], dim=1
        )
        mask3 = from_key_mask(ext_mask, T + P)
        for layer in self.set_layers:
            seq = layer(seq, mask3)

        embed_targets = seq[:, :T]
        spectral = seq[:, T:]
        if self.set_pool is not None:
            w = tm.unsqueeze(-1).to(embed_targets.dtype)
            mean = (embed_targets * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
            neg = torch.finfo(embed_targets.dtype).min
            mx = embed_targets.masked_fill(~tm.unsqueeze(-1), neg).amax(dim=1)
            mx = torch.where(tm.any(dim=1, keepdim=True), mx, torch.zeros_like(mx))
            set_token = self.set_pool(torch.cat([mean, mx], dim=-1))
        else:
            set_token = masked_mean(embed_targets, tm)
        return {
            "embed_targets": self.token_norm(embed_targets),
            "set_token": self.token_norm(set_token),
            "spectral": self.token_norm(spectral),
            "contour_tokens": self.token_norm(contour_out.reshape(B, T, C, d)),
            "contour_mask": cm.reshape(B, T, C) & tm.unsqueeze(-1),
            "vertex_tokens": None if vtok is None else self.token_norm(vtok),
            "vertex_token_mask": vmask,
        }
