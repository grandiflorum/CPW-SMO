from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import GenerativeConfig
from .layers import DecoderLayer, freq_positional_encoding


def _standardize_feature(x: Tensor, eps: float = 1e-5) -> Tensor:
    if x.dim() == 1:
        x = x.unsqueeze(0)
    return F.layer_norm(x, (x.shape[-1],), eps=eps)


class HarmonicHead(nn.Module):

    def __init__(self, in_dim: int = 3 * 16 * 16, out_dim: int = 8,
                 spec_size: int = 64, mask_dim: int = 256, epe_dim: int = 84,
                 set_dim: Optional[int] = None,
                 conditioning_v2: bool = False):
        super().__init__()
        self.spec_size = int(spec_size)
        self.conditioning_v2 = bool(conditioning_v2)
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.GELU(),
            nn.Linear(512, 256), nn.GELU(),
            nn.Linear(256, out_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.spec_net = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128), nn.GELU(),
            nn.Linear(128, out_dim),
        )
        nn.init.zeros_(self.spec_net[-1].weight)
        nn.init.zeros_(self.spec_net[-1].bias)
        self.mask_dim = int(mask_dim)
        self.mask_net = nn.Sequential(
            nn.Linear(self.mask_dim, 128), nn.GELU(),
            nn.Linear(128, out_dim),
        )
        nn.init.zeros_(self.mask_net[-1].weight)
        nn.init.zeros_(self.mask_net[-1].bias)
        self.epe_dim = int(epe_dim)
        self.epe_net = nn.Sequential(
            nn.Linear(self.epe_dim, 128), nn.GELU(),
            nn.Linear(128, out_dim),
        )
        nn.init.zeros_(self.epe_net[-1].weight)
        nn.init.zeros_(self.epe_net[-1].bias)
        self.set_dim = int(set_dim) if set_dim is not None else 0
        self.set_net = None
        if self.set_dim > 0:
            self.set_net = nn.Sequential(
                nn.LayerNorm(self.set_dim),
                nn.Linear(self.set_dim, 128), nn.GELU(),
                nn.Linear(128, out_dim),
            )
            nn.init.zeros_(self.set_net[-1].weight)
            nn.init.zeros_(self.set_net[-1].bias)
        self.branch_scale = nn.Parameter(torch.ones(5)) if self.conditioning_v2 \
            else None

    def set_conditioning_v2(self, enabled: bool = True) -> None:
        self.conditioning_v2 = bool(enabled)
        if self.conditioning_v2 and self.branch_scale is None:
            device = self.net[0].weight.device
            self.branch_scale = nn.Parameter(torch.ones(5, device=device))

    def _scale(self, idx: int, tensor: Tensor) -> Tensor:
        if self.branch_scale is None:
            return tensor
        return tensor * self.branch_scale[idx]

    def forward(self, x: Tensor, spec: Optional[Tensor] = None,
                mask_feat: Optional[Tensor] = None,
                epe_feat: Optional[Tensor] = None,
                set_feat: Optional[Tensor] = None) -> Tensor:
        if self.conditioning_v2:
            out = self._scale(0, self.net(_standardize_feature(x)))
        else:
            out = self.net(x)
        if spec is not None:
            if spec.dim() == 2:
                spec = spec.unsqueeze(0)
            if spec.shape[0] != x.shape[0]:
                spec = spec.expand(x.shape[0], -1, -1)
            spec = spec.to(dtype=x.dtype, device=x.device)
            if spec.shape[-2:] != (self.spec_size, self.spec_size):
                spec = F.interpolate(
                    spec.unsqueeze(1), size=(self.spec_size, self.spec_size),
                    mode="bilinear", align_corners=False,
                )
            else:
                spec = spec.unsqueeze(1)
            out = out + self._scale(1, self.spec_net(spec))
        if mask_feat is not None and self.mask_net is not None:
            mf = mask_feat.to(dtype=out.dtype, device=out.device)
            if mf.dim() != 2:
                mf = mf.reshape(mf.shape[0], -1)
            if mf.shape[-1] != self.mask_dim:
                mf = F.pad(mf, (0, max(0, self.mask_dim - mf.shape[-1])))[
                    :, : self.mask_dim
                ]
            if self.conditioning_v2:
                mf = _standardize_feature(mf)
            out = out + self._scale(2, self.mask_net(mf))
        if epe_feat is not None and self.epe_net is not None:
            ef = epe_feat.to(dtype=out.dtype, device=out.device)
            if ef.dim() == 1:
                ef = ef.unsqueeze(0)
            if ef.dim() != 2:
                ef = ef.reshape(ef.shape[0], -1)
            if ef.shape[-1] != self.epe_dim:
                ef = F.pad(ef, (0, max(0, self.epe_dim - ef.shape[-1])))[
                    :, : self.epe_dim
                ]
            if self.conditioning_v2:
                out = out + self._scale(3, self.epe_net(_standardize_feature(ef)))
            else:
                out = out + self.epe_net(ef / 10.0)
        if set_feat is not None and self.set_net is not None:
            sf = set_feat.to(dtype=out.dtype, device=out.device)
            if sf.dim() == 1:
                sf = sf.unsqueeze(0)
            out = out + self._scale(4, self.set_net(sf))
        return out

def physical_spectrum_from_batch(
    batch: Dict[str, Tensor],
    out_size: int = 64,
    canvas: int = 256,
    pixel_size_nm: float = 8.0,
    device: Optional[torch.device] = None,
) -> Tensor:

    import cv2
    import numpy as np

    device = device if device is not None else next(
        (v.device for v in batch.values() if isinstance(v, Tensor)), torch.device("cpu")
    )
    verts = batch["verts"].detach().cpu().numpy()
    vert_mask = batch["vert_mask"].detach().cpu().numpy()
    contour_mask = batch["contour_mask"].detach().cpu().numpy()
    if "target_mask" in batch:
        target_mask = batch["target_mask"].detach().cpu().numpy().astype(bool)
    else:
        target_mask = contour_mask.any(axis=2)
    bbox = batch["bbox"].detach().cpu().numpy()
    B = verts.shape[0]
    half = out_size // 2
    out = np.zeros((B, out_size, out_size), dtype=np.float32)
    for b in range(B):
        specs = []
        for t in range(verts.shape[1]):
            if not target_mask[b, t]:
                continue
            img = np.zeros((canvas, canvas), dtype=np.uint8)
            has = False
            w, h = float(bbox[b, t, 2]), float(bbox[b, t, 3])
            if w <= 0 or h <= 0:
                continue
            for c in range(verts.shape[2]):
                if not contour_mask[b, t, c]:
                    continue
                k = int(vert_mask[b, t, c].sum())
                if k < 3:
                    continue
                pts = verts[b, t, c, :k]
                x = pts[:, 0] * w / pixel_size_nm + canvas / 2.0
                y = pts[:, 1] * h / pixel_size_nm + canvas / 2.0
                poly = np.round(np.stack([x, y], axis=1)).astype(np.int32)
                cv2.fillPoly(img, [poly], 1)
                has = True
            if not has:
                continue
            a = img.astype(np.float32)
            a -= a.mean()
            spec = torch.fft.fftshift(torch.fft.fft2(torch.from_numpy(a)))
            power = (spec.real ** 2 + spec.imag ** 2).numpy()
            specs.append(
                power[canvas // 2 - half: canvas // 2 + half,
                      canvas // 2 - half: canvas // 2 + half]
            )
        if specs:
            sp = np.mean(specs, axis=0).astype(np.float32)
            out[b] = np.log1p(sp / (float(sp.max()) + 1e-12))
    return torch.from_numpy(out).to(device)

def harmonic_features(support: Optional[Tensor], geometry: Optional[Tensor],
                      N_s: int, B: int, device, dtype) -> Tensor:

    if support is None:
        sup = torch.zeros(B, N_s, N_s, device=device, dtype=torch.float32)
    else:
        sup = support.to(device=device, dtype=torch.float32)
        if sup.dim() == 2:
            sup = sup.unsqueeze(0)
        if sup.shape[0] != B:
            sup = sup.expand(B, -1, -1)
    n = sup.shape[-1]
    c = (n - 1) / 2.0
    ys, xs = torch.meshgrid(
        torch.arange(n, device=device, dtype=torch.float32),
        torch.arange(n, device=device, dtype=torch.float32), indexing="ij",
    )
    r = torch.sqrt((xs - c) ** 2 + (ys - c) ** 2)
    contrast = torch.zeros_like(sup)
    for rr in range(n // 2 + 1):
        m = (r >= rr - 0.5) & (r < rr + 0.5)
        if m.any():
            v = sup[:, m]
            contrast[:, m] = (v - v.mean(dim=-1, keepdim=True)) / (
                v.std(dim=-1, unbiased=False, keepdim=True) + 1e-6)
    f1 = F.adaptive_avg_pool2d(sup[:, None], (16, 16))[:, 0].reshape(B, -1)
    f2 = F.adaptive_avg_pool2d(contrast[:, None], (16, 16))[:, 0].reshape(B, -1)
    if geometry is None:
        g = torch.zeros(B, 16, 16, device=device, dtype=torch.float32)
    else:
        geo = geometry.to(device=device, dtype=torch.float32)
        if geo.dim() == 2:
            geo = geo.unsqueeze(0)
        if geo.shape[0] != B:
            geo = geo.expand(B, -1, -1)
        g = F.adaptive_avg_pool2d(geo[:, None], (16, 16))[:, 0]
    f3 = g.reshape(B, -1)
    return torch.cat([f1, f2, f3], dim=1).to(dtype)

def harmonic_modulation(init_source: Tensor, coeffs: Tensor) -> Tensor:

    B, N, _ = init_source.shape
    c = (N - 1) / 2.0
    ys, xs = torch.meshgrid(
        torch.arange(N, device=init_source.device, dtype=torch.float32),
        torch.arange(N, device=init_source.device, dtype=torch.float32), indexing="ij",
    )
    th = torch.atan2(ys - c, xs - c).reshape(1, N, N)
    g = torch.zeros(B, N, N, device=init_source.device, dtype=torch.float32)
    for i, m in enumerate((2, 4, 6, 8)):
        ar = coeffs[:, 2 * i].float().view(B, 1, 1)
        ai = coeffs[:, 2 * i + 1].float().view(B, 1, 1)
        g = g + 2.0 * (ar * torch.cos(m * th) - ai * torch.sin(m * th))
    mod = (1.0 + g).clamp(0.05, 4.0)
    out = init_source.float() * mod
    out = _symmetrize(out)
    out = out.clamp_min(0.0)
    return (out / out.sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)).to(init_source.dtype)

class SourceDecoder(nn.Module):

    def __init__(self, cfg: GenerativeConfig):
        super().__init__()
        m = cfg.model
        d = m.d_model
        self.cfg = cfg
        self.patch = cfg.source_patch
        p = cfg.source_patch

        self.patch_embed = nn.Linear(p * p, d)
        self.patch_embed_support = nn.Linear(p * p, d)
        self.patch_embed_geometry = nn.Linear(p * p, d)
        self.patch_out = nn.Linear(d, p * p)
        self.conv_head = nn.Sequential(
            nn.Conv2d(d + 2 * p * p, max(d // 2, 16), 3, padding=1),
            nn.GELU(),
            nn.Conv2d(max(d // 2, 16), max(d // 4, 8), 3, padding=1),
            nn.GELU(),
        )
        self.conv_out = nn.Conv2d(max(d // 4, 8), 1, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)
        self.geo_out = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, 3, padding=1),
        )
        nn.init.zeros_(self.geo_out[-1].weight)
        nn.init.zeros_(self.geo_out[-1].bias)
        self.harmonic = HarmonicHead(
            mask_dim=d,
            set_dim=d,
            epe_dim=3 * int(cfg.pw.n_conditions),
            conditioning_v2=bool(
                getattr(cfg.model, "source_conditioning_v2", False)
            ),
        )
        self.layers = nn.ModuleList(
            DecoderLayer(d, m.n_heads, m.ff_mult, m.dropout)
            for _ in range(m.n_layers_source)
        )
        self.norm = nn.LayerNorm(d)
        self.set_role = nn.Parameter(torch.zeros(1, 1, d))
        self.mask_role = nn.Parameter(torch.zeros(1, 1, d))

        nn.init.zeros_(self.patch_out.weight)
        nn.init.zeros_(self.patch_out.bias)

    def set_conditioning_v2(self, enabled: bool = True) -> None:
        self.harmonic.set_conditioning_v2(enabled)

    def _patchify(self, source: Tensor) -> Tensor:
        p = self.patch
        B, N_s, _ = source.shape
        pad = (p - N_s % p) % p
        if pad:
            source = F.pad(source, (0, pad, 0, pad))
        n_p = (N_s + pad) // p
        x = source.reshape(B, n_p, p, n_p, p).permute(0, 1, 3, 2, 4)
        return x.reshape(B, n_p * n_p, p * p), n_p

    def _patch_pe(self, n_p: int, N_s: int, device, dtype) -> Tensor:

        p = self.patch
        ds = 2.0 * self.cfg.cpw.so.sigma_max / (N_s - 1)
        idx = torch.arange(n_p, device=device, dtype=dtype)
        centre = idx * p + (p - 1) / 2.0 - N_s // 2
        fx, fy = torch.meshgrid(centre * ds, centre * ds, indexing="xy")
        return freq_positional_encoding(
            fx.reshape(-1), fy.reshape(-1), self.cfg.model.d_model,
            self.cfg.cpw.so.sigma_max,
        )

    def forward(
        self,
        init_source: Tensor,
        embed_targets: Tensor,
        spectral: Tensor,
        target_mask: Optional[Tensor] = None,
        set_token: Optional[Tensor] = None,
        mask_token: Optional[Tensor] = None,
        eps: float = 1e-12,
        support: Optional[Tensor] = None,
        geometry: Optional[Tensor] = None,
        phys_spec: Optional[Tensor] = None,
        epe_feat: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:

        B, N_s, _ = init_source.shape
        scale = init_source.amax(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        tokens, n_p = self._patchify(init_source / scale)
        x = self.patch_embed(tokens)
        sup_tokens = None
        sup_res = None
        if support is not None:
            sup = support
            if sup.dim() == 2:
                sup = sup.unsqueeze(0)
            sup = sup.to(x.dtype)
            sup_scale = sup.amax(dim=(1, 2), keepdim=True).clamp_min(1e-12)
            sup_res = sup / sup_scale
            sup_tokens, _ = self._patchify(sup_res)
            x = x + self.patch_embed_support(sup_tokens)
        geo_tokens = None
        geo_res = None
        if geometry is not None:
            geo = geometry.to(x.dtype)
            if geo.dim() == 2:
                geo = geo.unsqueeze(0)
            if geo.shape[-1] != N_s or geo.shape[-2] != N_s:
                geo = F.interpolate(
                    geo.unsqueeze(1), size=(N_s, N_s),
                    mode="bilinear", align_corners=False,
                ).squeeze(1)
            geo_scale = geo.amax(dim=(1, 2), keepdim=True).clamp_min(1e-12)
            geo_res = geo / geo_scale
            geo_tokens, _ = self._patchify(geo_res)
            x = x + self.patch_embed_geometry(geo_tokens)
        x = x + self._patch_pe(n_p, N_s, x.device, x.dtype).unsqueeze(0)

        if set_token is not None:
            context = torch.cat(
                [embed_targets, spectral, set_token.unsqueeze(1) + self.set_role], dim=1
            )
        else:
            context = torch.cat([embed_targets, spectral], dim=1)
        if mask_token is not None:
            mt_ctx = mask_token
            if bool(getattr(self.cfg.model, "source_conditioning_v2", False)):
                mt_ctx = F.layer_norm(
                    mt_ctx.reshape(-1, mt_ctx.shape[-1]),
                    (mt_ctx.shape[-1],), eps=1e-5,
                ).reshape_as(mt_ctx)
            context = torch.cat(
                [context, mt_ctx + self.mask_role.to(mt_ctx.dtype)], dim=1
            )
        if target_mask is not None:
            ctx_mask = torch.cat(
                [
                    target_mask,
                    torch.ones(
                        B, spectral.shape[1], dtype=torch.bool, device=target_mask.device
                    ),
                ],
                dim=1,
            )
            if set_token is not None:
                ctx_mask = torch.cat(
                    [ctx_mask, torch.ones(B, 1, dtype=torch.bool, device=ctx_mask.device)],
                    dim=1,
                )
            if mask_token is not None:
                ctx_mask = torch.cat(
                    [ctx_mask, target_mask.to(device=ctx_mask.device)], dim=1
                )
        else:
            ctx_mask = None

        for layer in self.layers:
            x = layer(x, context, None, ctx_mask)
        x = self.norm(x)

        scale = init_source.mean(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        grid = x.reshape(B, n_p, n_p, -1).permute(0, 3, 1, 2)
        if sup_tokens is not None:
            sup_grid = sup_tokens.reshape(B, n_p, n_p, -1).permute(0, 3, 1, 2)
        else:
            sup_grid = torch.zeros(
                B, self.patch * self.patch, n_p, n_p,
                device=grid.device, dtype=grid.dtype,
            )
        if geo_tokens is not None:
            geo_grid = geo_tokens.reshape(B, n_p, n_p, -1).permute(0, 3, 1, 2)
        else:
            geo_grid = torch.zeros(
                B, self.patch * self.patch, n_p, n_p,
                device=grid.device, dtype=grid.dtype,
            )
        h = self.conv_head(torch.cat([grid, sup_grid, geo_grid], dim=1))
        h = F.interpolate(h, size=(N_s, N_s), mode="bilinear", align_corners=False)
        residual = self.conv_out(h).squeeze(1) * scale
        if sup_res is not None or geo_res is not None:
            zero = torch.zeros(
                B, N_s, N_s, device=grid.device, dtype=grid.dtype,
            )
            g_in = torch.stack(
                [zero if sup_res is None else sup_res,
                 zero if geo_res is None else geo_res],
                dim=1,
            )
            residual = residual + self.geo_out(g_in).squeeze(1) * scale
        residual = _symmetrize(residual)
        raw = torch.clamp(init_source + residual, min=0.0)
        source = raw / raw.sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        source = _symmetrize(source)
        if self.harmonic is not None and (
            mask_token is not None
            or getattr(self.cfg.model, "harmonic_unconditional", False)
        ):
            mask_feat = None
            if mask_token is not None:
                mt = mask_token.to(device=grid.device, dtype=grid.dtype)
                if mt.dim() == 2:
                    mt = mt.unsqueeze(1)
                if target_mask is not None:
                    mw = target_mask.to(device=mt.device, dtype=mt.dtype)
                    mw = mw.reshape(B, -1, 1)
                    if mw.shape[1] != mt.shape[1]:
                        mw = mw[:, :1].expand(B, mt.shape[1], 1)
                    mask_feat = (mt * mw).sum(dim=1) / mw.sum(dim=1).clamp_min(1.0)
                else:
                    mask_feat = mt.mean(dim=1)
            hf = harmonic_features(support, geometry, N_s, B, init_source.device, init_source.dtype)
            coeff = self.harmonic(hf, phys_spec, mask_feat=mask_feat,
                                  epe_feat=epe_feat, set_feat=set_token)
            init_n = init_source / init_source.sum(
                dim=(1, 2), keepdim=True).clamp_min(1e-12)
            init_prev = _symmetrize(init_n)
            hsrc = harmonic_modulation(init_n, coeff)
            source = torch.clamp(source + (hsrc - init_prev), min=0.0)
            source = source / source.sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
            source = _symmetrize(source)
        gain = float(getattr(self.cfg.model, "source_residual_gain", 1.0))
        if gain != 1.0:
            init_p = init_source / init_source.sum(
                dim=(1, 2), keepdim=True
            ).clamp_min(1e-12)
            init_p = _symmetrize(init_p)
            raw = (init_p + gain * (source - init_p)).clamp_min(0.0)
            source = raw / raw.sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
            source = _symmetrize(source)
        return {"source": source, "residual": residual}

def _symmetrize(source: Tensor) -> Tensor:

    return (
        source
        + torch.flip(source, dims=[-2])
        + torch.flip(source, dims=[-1])
        + torch.flip(torch.flip(source, dims=[-2]), dims=[-1])
    ) / 4.0
