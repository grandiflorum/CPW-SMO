from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .layers import DecoderLayer, freq_positional_encoding
from .curves import CurveSet, MAIN, SRAF

def _gn(channels: int, groups: int = 8) -> nn.GroupNorm:
    g = min(groups, channels)
    while channels % g != 0:
        g -= 1
    return nn.GroupNorm(g, channels)

class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            _gn(c_out),
            nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            _gn(c_out),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)

class Down(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride=2, padding=1),
            _gn(c_out),
            nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            _gn(c_out),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)

class Up(nn.Module):
    def __init__(self, c_in: int, c_skip: int, c_out: int):
        super().__init__()
        self.block = ConvBlock(c_in + c_skip, c_out)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))

class DenseMaskDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m = cfg.model
        self.cfg = cfg
        self.R = int(getattr(m, "dense_map_size", 384))
        w = int(getattr(m, "dense_width", 32))
        d = int(getattr(m, "dense_model_dim", 128))
        heads = int(getattr(m, "dense_heads", 4))
        self.dense_dim = d
        self.context_dim = int(m.d_model)
        self.context_in = self.context_dim
        self.stem = ConvBlock(4, w)
        self.down1 = Down(w, 2 * w)
        self.down2 = Down(2 * w, 3 * w)
        self.down3 = Down(3 * w, 4 * w)
        self.down4 = Down(4 * w, 4 * w)
        self.to_tok = nn.Linear(4 * w, d)
        self.tok_norm = nn.LayerNorm(d)
        self.ctx_proj = nn.Linear(self.context_dim, d)
        self.role = nn.Parameter(torch.zeros(64, d))
        self.layers = nn.ModuleList(
            DecoderLayer(d, heads, 4, 0.0)
            for _ in range(int(getattr(m, "dense_layers", 2)))
        )
        self.out_norm = nn.LayerNorm(d)
        self.from_tok = nn.Linear(d, 4 * w)
        self.up3 = Up(4 * w, 4 * w, 4 * w)
        self.up2 = Up(4 * w, 3 * w, 3 * w)
        self.up1 = Up(3 * w, 2 * w, 2 * w)
        self.up0 = Up(2 * w, w, w)
        self.head = nn.Conv2d(w, 2, 3, padding=1)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([-2.0, -3.2]))
        self.calib = nn.Sequential(
            nn.Linear(2 * 8 * 8 + 8 * 8 + self.context_dim, 96),
            nn.GELU(),
            nn.Linear(96, 2),
        )
        with torch.no_grad():
            self.calib[-1].weight.zero_()
            self.calib[-1].bias.zero_()

    def _calib_bias(self, logits, target_map, context, context_mask=None):
        N = logits.shape[0]
        l8 = F.adaptive_avg_pool2d(logits.float(), 8).reshape(N, -1)
        t8 = F.adaptive_avg_pool2d(target_map.float().unsqueeze(1), 8).reshape(N, -1)
        c = context.float()
        if context_mask is not None:
            w = context_mask.float().unsqueeze(-1)
            cavg = (c * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        else:
            cavg = c.mean(dim=1)
        feat = torch.cat([l8, t8, cavg], dim=1)
        b = self.calib(feat.to(logits.dtype))
        return b[:, :, None, None]

    def _input_maps(self, target_map: Tensor, source_map: Optional[Tensor]) -> Tensor:
        if target_map.dim() == 3:
            target_map = target_map.unsqueeze(1)
        target_map = target_map.float()
        N = target_map.shape[0]
        R = target_map.shape[-1]
        dil = F.max_pool2d(target_map, 3, stride=1, padding=1)
        for _ in range(2):
            dil = F.max_pool2d(dil, 3, stride=1, padding=1)
        far = F.max_pool2d(dil, 3, stride=1, padding=1)
        for _ in range(2):
            far = F.max_pool2d(far, 3, stride=1, padding=1)
        if source_map is not None:
            if source_map.dim() == 2:
                source_map = source_map.unsqueeze(0)
            if source_map.shape[0] == 1 and N > 1:
                source_map = source_map.expand(N, -1, -1)
            sm = source_map.to(target_map.dtype).unsqueeze(1)
            sm = sm / sm.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
            sm = F.interpolate(sm, size=(R, R), mode="bilinear", align_corners=False)
        else:
            sm = torch.zeros_like(target_map)
        return torch.cat([target_map, dil, far, sm], dim=1)

    def forward(
        self,
        target_map: Tensor,
        context: Tensor,
        context_mask: Optional[Tensor] = None,
        source_map: Optional[Tensor] = None,
    ) -> Tensor:

        x = self._input_maps(target_map, source_map)
        x = x.to(self.head.weight.dtype)
        s0 = self.stem(x)
        s1 = self.down1(s0)
        s2 = self.down2(s1)
        s3 = self.down3(s2)
        s4 = self.down4(s3)
        N, _, n, _ = s4.shape
        tok = self.to_tok(s4.reshape(N, -1, n * n).transpose(1, 2))
        c = (torch.arange(n, device=tok.device, dtype=tok.dtype) + 0.5) / n - 0.5
        fxx, fyy = torch.meshgrid(c, c, indexing="xy")
        pe = freq_positional_encoding(
            fxx.reshape(-1), fyy.reshape(-1), self.dense_dim, 0.5,
        ).to(tok.dtype)
        tok = self.tok_norm(tok + pe.unsqueeze(0))
        ctx = self.ctx_proj(context.to(tok.dtype))
        L = ctx.shape[1]
        roles = torch.arange(L, device=tok.device).clamp(max=self.role.shape[0] - 1)
        ctx = ctx + self.role[roles].unsqueeze(0)
        for layer in self.layers:
            tok = layer(tok, ctx, None, context_mask)
        tok = self.out_norm(tok)
        b = self.from_tok(tok).transpose(1, 2).reshape(N, -1, n, n)
        u = self.up3(b, s3)
        u = self.up2(u, s2)
        u = self.up1(u, s1)
        u = self.up0(u, s0)
        logits = self.head(u)
        logits = logits + self._calib_bias(logits, target_map, context, context_mask)
        return logits


def rasterize_target_maps_from_batch(
    batch: Dict[str, Tensor], R: int, ss: int = 0,
) -> Tensor:

    verts = batch["verts"].detach().cpu().numpy()
    vmask = batch["vert_mask"].detach().cpu().numpy()
    cmask = batch["contour_mask"].detach().cpu().numpy()
    bbox = batch["bbox"].detach().cpu().numpy()
    B, T = verts.shape[:2]
    N = B * T
    out = np.zeros((N, R, R), dtype=np.float32)
    Rs = R * max(1, int(ss))
    for b in range(B):
        for t in range(T):
            n = b * T + t
            cx, cy, sx, sy = [float(v) for v in bbox[b, t]]
            ext = 1.5 * max(sx, sy, 1e-1)
            m = np.zeros((Rs, Rs), dtype=np.uint8)
            for c in range(int(cmask[b, t].sum())):
                v = verts[b, t, c][vmask[b, t, c]].astype(np.float64)
                if len(v) < 3:
                    continue
                x = (v[:, 0] * sx / ext + 0.5) * Rs
                y = (v[:, 1] * sy / ext + 0.5) * Rs
                poly = np.round(np.stack([x, y], axis=1)).astype(np.int32)
                cv2.fillPoly(m, [poly], 1)
            if ss and ss > 1:
                out[n] = m.reshape(R, int(ss), R, int(ss)).mean(axis=(1, 3)).astype(np.float32)
            else:
                out[n] = m.astype(np.float32)
    return torch.from_numpy(out)

def extract_curves_from_logits(
    logits: Tensor,
    bbox: Tensor,
    cfg,
    max_curves: Optional[int] = None,
    threshold: Optional[float] = None,
    upscale: Optional[int] = None,
    main_threshold: Optional[float] = None,
    sraf_threshold: Optional[float] = None,
    target_map: Optional[Tensor] = None,
    main_match_area: Optional[bool] = None,
    main_area_ratio: Optional[float] = None,
    sraf_match_area: Optional[bool] = None,
    sraf_area_ratio: Optional[float] = None,
) -> List[CurveSet]:

    from mo.B_spline_mo.initialization import fit_closed_bspline

    if threshold is None:
        threshold = float(getattr(cfg.model, "dense_threshold", 0.5))
    if main_threshold is None:
        main_threshold = getattr(cfg.model, "dense_main_threshold", None)
        if main_threshold is None:
            main_threshold = threshold
    if sraf_threshold is None:
        sraf_threshold = getattr(cfg.model, "dense_sraf_threshold", None)
        if sraf_threshold is None:
            sraf_threshold = threshold
    thresholds = (float(main_threshold), float(sraf_threshold))
    if upscale is None:
        upscale = int(getattr(cfg.model, "dense_upscale", 2))
    min_main = float(getattr(cfg.model, "dense_main_min_area", 0.4))
    min_sraf = float(getattr(cfg.model, "dense_sraf_min_area", 0.12))
    if main_match_area is None:
        main_match_area = bool(getattr(cfg.model, "dense_main_match_area", False))
    if main_area_ratio is None:
        main_area_ratio = float(getattr(cfg.model, "dense_main_area_ratio", 0.998))
    if sraf_match_area is None:
        sraf_match_area = bool(getattr(cfg.model, "dense_sraf_match_area", False))
    if sraf_area_ratio is None:
        sraf_area_ratio = float(getattr(cfg.model, "dense_sraf_area_ratio", 0.0))
    tm_np = None
    if target_map is not None:
        tm_np = target_map.detach().float().cpu().numpy()
        if tm_np.ndim == 2:
            tm_np = tm_np[None]
    probs = torch.sigmoid(logits.float()).detach().cpu().numpy()
    bboxes = bbox.detach().cpu().numpy()
    N, _, R, _ = probs.shape
    out: List[CurveSet] = []
    n_main = int(cfg.n_ctrl_pts)
    n_sraf = int(cfg.n_sraf_ctrl_pts)
    cap = int(max_curves or cfg.max_curves)
    for n in range(N):
        cx, cy, sx, sy = [float(v) for v in bboxes[n]]
        ext = 1.5 * max(sx, sy, 1e-1)
        curves_main: List[Tuple[float, Tensor]] = []
        curves_sraf: List[Tuple[float, Tensor]] = []
        for ch, (n_ctrl, bucket, min_area) in enumerate(
            ((n_main, curves_main, min_main), (n_sraf, curves_sraf, min_sraf))
        ):
            pm = probs[n, ch]
            thr = thresholds[ch]
            if tm_np is not None and n < len(tm_np):
                match = (main_match_area if ch == 0 else sraf_match_area)
                ratio = (main_area_ratio if ch == 0 else sraf_area_ratio)
                if match and ratio > 0:
                    target_area = float(tm_np[n].sum()) * ratio
                    flat = pm.reshape(-1)
                    k = int(round(target_area))
                    if k <= 0:
                        thr = 1.01
                    elif k >= flat.size:
                        thr = -1.0
                    else:
                        kth = np.partition(flat, flat.size - k)[flat.size - k]
                        thr = float(kth)
            if upscale > 1:
                big = cv2.resize(pm, (R * upscale, R * upscale),
                                 interpolation=cv2.INTER_LINEAR)
            else:
                big = pm
            binary = (big >= thr).astype(np.uint8)
            cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for cnt in cnts:
                if len(cnt) < 4:
                    continue
                area = cv2.contourArea(cnt) / (upscale * upscale)
                if area < min_area:
                    continue
                xy = cnt[:, 0, :].astype(np.float64)
                xg = (xy[:, 0] + 0.5) / (R * upscale) - 0.5
                yg = (xy[:, 1] + 0.5) / (R * upscale) - 0.5
                pts = np.stack([cx + xg * ext, cy + yg * ext], axis=1)
                v = torch.tensor(pts, dtype=torch.float32)
                ctrl = fit_closed_bspline(v, n_ctrl)
                bucket.append((float(area), ctrl))
        mains = [c for _, c in sorted(curves_main, key=lambda z: -z[0])]
        srafs = [c for _, c in sorted(curves_sraf, key=lambda z: -z[0])]
        room = max(0, cap - len(mains))
        srafs = srafs[:room]
        out.append(CurveSet(
            mains + srafs,
            [MAIN] * len(mains) + [SRAF] * len(srafs),
        ))
    return out
