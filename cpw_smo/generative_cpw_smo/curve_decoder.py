import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import GenerativeConfig
from .curves import END, MAIN, SRAF, CurveSet
from .layers import EncoderLayer, freq_positional_encoding

N_CTX = 3
N_ROLES = 8
N_SPLINE_ROLE = 4
N_RASTER_ROLE = 5
N_SOURCE_ROLE = 6
N_VERTEX_ROLE = 7
GEOM_FEATURES = 7
RASTER_EXTENT_FACTOR = 1.5

def curve_descriptors(pts: Tensor, valid: Tensor) -> Tensor:

    N, V, _ = pts.shape
    idx = torch.arange(V, device=pts.device).unsqueeze(0)
    w = valid.to(pts.dtype)
    count = valid.sum(dim=1).clamp(min=1)
    nxt = (idx + 1).remainder(count.unsqueeze(1))
    p_next = torch.gather(pts, 1, nxt.unsqueeze(-1).expand(-1, -1, 2))

    x, y = pts[..., 0], pts[..., 1]
    area = 0.5 * ((x * p_next[..., 1] - y * p_next[..., 0]) * w).sum(dim=1)
    perimeter = (((p_next - pts).norm(dim=-1)) * w).sum(dim=1)
    centroid = (pts * w.unsqueeze(-1)).sum(dim=1) / count.to(pts.dtype).unsqueeze(-1)

    big = torch.finfo(pts.dtype).max
    lo = torch.where(valid, x, torch.full_like(x, big)).amin(dim=1)
    hi = torch.where(valid, x, torch.full_like(x, -big)).amax(dim=1)
    bbox_w = (hi - lo).clamp(min=0.0)
    lo = torch.where(valid, y, torch.full_like(y, big)).amin(dim=1)
    hi = torch.where(valid, y, torch.full_like(y, -big)).amax(dim=1)
    bbox_h = (hi - lo).clamp(min=0.0)

    return torch.stack(
        [
            torch.sign(area) * torch.log1p(area.abs()),
            torch.log1p(perimeter),
            centroid[..., 0],
            centroid[..., 1],
            torch.log1p(bbox_w),
            torch.log1p(bbox_h),
            torch.log1p(perimeter ** 2 / (area.abs() + 1e-6)),
        ],
        dim=-1,
    )

class CurveDecoder(nn.Module):

    def __init__(self, cfg: GenerativeConfig):
        super().__init__()
        m = cfg.model
        d = m.d_model
        self.cfg = cfg
        self.n_main = cfg.n_ctrl_pts
        self.n_sraf = cfg.n_sraf_ctrl_pts
        if self.n_main < self.n_sraf:
            raise ValueError(
                f"n_ctrl_pts ({self.n_main}) must be >= n_sraf_ctrl_pts ({self.n_sraf}) so "
                f"the SRAF head can be padded up to the main head's width"
            )
        self.max_curves = cfg.max_curves
        self.max_ctx_contours = m.max_ctx_contours
        self.d_model = d
        self.spline_residual = bool(getattr(m, "spline_residual", True))
        self.self_feed = bool(getattr(m, "self_feed", False))
        self.set_sraf_queries = int(getattr(m, "set_sraf_queries", 96))
        self.query_sraf = nn.Parameter(torch.randn(self.set_sraf_queries, d) * 0.02)
        self.query_pos = nn.Linear(2, d)
        cols = max(1, int(round((self.set_sraf_queries * 1.5) ** 0.5)))
        rows = max(1, (self.set_sraf_queries + cols - 1) // cols)
        gx = torch.linspace(-0.75, 0.75, cols)
        gy = torch.linspace(-0.75, 0.75, rows)
        gy_, gx_ = torch.meshgrid(gy, gx, indexing="ij")
        grid = torch.stack([gx_.reshape(-1), gy_.reshape(-1)], dim=-1)[: self.set_sraf_queries]
        self.register_buffer("query_grid", grid)
        self.set_head_sraf = nn.Linear(d, 2 * self.n_sraf)
        nn.init.normal_(self.set_head_sraf.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.set_head_sraf.bias)
        self.exist_head = nn.Linear(d, 1)
        self.spline_context = bool(getattr(m, "spline_context", True))
        self.bbox_normalized = bool(getattr(m, "bbox_normalized", True))
        self.sraf_prev_residual = bool(getattr(m, "sraf_prev_residual", False))
        self.use_target_raster = bool(getattr(m, "use_target_raster", True))
        self.target_raster_size = int(getattr(m, "target_raster_size", 64))
        self.target_patch = int(getattr(m, "target_patch", 8))
        self.raster_extent_factor = RASTER_EXTENT_FACTOR
        self.raster_patch_embed = nn.Linear(
            4 * self.target_patch * self.target_patch, d
        )
        self.use_source_context = bool(getattr(m, "use_source_context", True))
        self.source_ctx_size = int(getattr(m, "source_ctx_size", 32))
        self.source_ctx_patch = int(getattr(m, "source_ctx_patch", 4))
        self.source_patch_embed = nn.Linear(
            self.source_ctx_patch * self.source_ctx_patch, d
        )
        self.sraf_center_head = bool(getattr(m, "sraf_center_head", False))
        self.center_q = nn.Linear(d, d)
        self.center_off = nn.Linear(d, 2)
        self.sraf_map_head = bool(getattr(m, "sraf_map_head", True))
        if self.sraf_map_head:
            self.map_layers = nn.ModuleList(
                EncoderLayer(d, m.n_heads, m.ff_mult, m.dropout)
                for _ in range(2)
            )
            self.map_out = nn.Linear(d, self.target_patch * self.target_patch)
        else:
            self.map_layers = None
            self.map_out = None

        self.embed_main = nn.Linear(2 * self.n_main, d)
        self.embed_sraf = nn.Linear(2 * self.n_sraf, d)
        self.class_embed = nn.Embedding(3, d)
        self.start_token = nn.Parameter(torch.zeros(1, 1, d))
        self.step_pos = nn.Embedding(self.max_curves + 1, d)
        self.role = nn.Embedding(N_ROLES, d)
        self.geom_embed = nn.Linear(GEOM_FEATURES, d)
        self.bbox_proj = nn.Linear(4, d)

        self.layers = nn.ModuleList(
            EncoderLayer(d, m.n_heads, m.ff_mult, m.dropout)
            for _ in range(m.n_layers_ar)
        )
        self.norm = nn.LayerNorm(d)
        self.head_class = nn.Linear(d, 3)
        self.head_main = nn.Linear(d, 2 * self.n_main)
        self.head_sraf = nn.Linear(d, 2 * self.n_sraf)

    def _curve_features(
        self, flat: Tensor, classes: Tensor, n_valid: Optional[Tensor] = None
    ) -> Tensor:

        pts = flat.reshape(-1, self.n_main, 2)
        V = pts.shape[1]
        device = flat.device
        width = torch.where(
            classes == MAIN,
            torch.full_like(classes, V),
            torch.full_like(classes, self.n_sraf),
        )
        idx = torch.arange(V, device=device).unsqueeze(0)
        valid = idx < width.unsqueeze(1)
        if n_valid is not None:
            valid = valid & (idx < n_valid.unsqueeze(1))
        return curve_descriptors(pts, valid)

    def _embed_curve(
        self, flat: Tensor, classes: Tensor, n_valid: Optional[Tensor] = None
    ) -> Tensor:

        main = self.embed_main(flat)
        sraf = self.embed_sraf(flat[:, : 2 * self.n_sraf])
        base = torch.where((classes == MAIN).unsqueeze(-1), main, sraf)
        return (
            base
            + self.class_embed(classes)
            + self.geom_embed(self._curve_features(flat, classes, n_valid))
        )

    def _flatten_conditioning(
        self, embed_targets: Tensor, contour_tokens, contour_mask, target_bbox
    ):

        B, T = embed_targets.shape[:2]
        N = B * T
        tokens = None if contour_tokens is None else contour_tokens.reshape(
            N, contour_tokens.shape[2], contour_tokens.shape[3]
        )
        mask = None if contour_mask is None else contour_mask.reshape(
            N, contour_mask.shape[-1]
        ).to(torch.bool)
        bbox = None if target_bbox is None else target_bbox.reshape(N, 4)
        return tokens, mask, bbox

    def _raw_to_canvas(self, raw: Tensor, bbox: Optional[Tensor]) -> Tensor:

        if bbox is None or not self.bbox_normalized:
            return raw
        squeeze = raw.dim() == 2
        r = raw.unsqueeze(1) if squeeze else raw
        N, L, W2 = r.shape
        n = W2 // 2
        pts = r.reshape(N, L, n, 2)
        cx = bbox[:, 0].to(r.dtype).view(N, 1, 1)
        cy = bbox[:, 1].to(r.dtype).view(N, 1, 1)
        sx = bbox[:, 2].to(r.dtype).clamp_min(1e-3).view(N, 1, 1)
        sy = bbox[:, 3].to(r.dtype).clamp_min(1e-3).view(N, 1, 1)
        x = pts[..., 0] * sx + cx
        y = pts[..., 1] * sy + cy
        out = torch.stack([x, y], dim=-1).reshape(N, L, W2)
        return out.squeeze(1) if squeeze else out

    def _raw_delta_to_canvas(self, raw: Tensor, bbox: Optional[Tensor]) -> Tensor:
        if bbox is None or not self.bbox_normalized:
            return raw
        squeeze = raw.dim() == 2
        r = raw.unsqueeze(1) if squeeze else raw
        N, L, W2 = r.shape
        n = W2 // 2
        pts = r.reshape(N, L, n, 2)
        sx = bbox[:, 2].to(r.dtype).clamp_min(1e-3).view(N, 1, 1)
        sy = bbox[:, 3].to(r.dtype).clamp_min(1e-3).view(N, 1, 1)
        out = torch.stack([pts[..., 0] * sx, pts[..., 1] * sy], dim=-1).reshape(N, L, W2)
        return out.squeeze(1) if squeeze else out

    def _spline_anchor_flat(
        self, spline_ctrl: Optional[Tensor], spline_mask: Optional[Tensor],
        B: int, T: int,
    ):

        if spline_ctrl is None:
            return None, None
        N = B * T
        if spline_ctrl.dim() == 5:
            C = spline_ctrl.shape[2]
            flat = spline_ctrl.reshape(N, C, -1)
            mask = spline_mask.reshape(N, C).to(torch.bool) if spline_mask is not None else torch.ones(
                N, C, dtype=torch.bool, device=flat.device
            )
        else:
            flat = spline_ctrl
            mask = spline_mask.to(torch.bool) if spline_mask is not None else torch.ones(
                flat.shape[0], flat.shape[1], dtype=torch.bool, device=flat.device
            )
        return flat, mask

    def _spline_context_tokens(
        self, spline_flat: Optional[Tensor], spline_mask: Optional[Tensor],
    ):

        if spline_flat is None or not self.spline_context or self.max_ctx_contours <= 0:
            return None, None
        c = min(spline_flat.shape[1], self.max_ctx_contours)
        if c <= 0:
            return None, None
        s = spline_flat[:, :c]
        tok = self.embed_main(s.reshape(-1, s.shape[-1])).reshape(
            s.shape[0], c, self.d_model
        )
        m = spline_mask[:, :c].to(torch.bool) if spline_mask is not None else None
        return tok, m

    def _raster_tokens(
        self, target_raster: Optional[Tensor], bbox: Optional[Tensor],
        target_mask: Optional[Tensor], N: int,
        source_ctx: Optional[Tensor] = None,
    ):

        if target_raster is None or not self.use_target_raster:
            return None, None, None, None
        if target_raster.dim() == 3:
            target_raster = target_raster.unsqueeze(0)
        B, T = target_raster.shape[0], target_raster.shape[1]
        r = target_raster.reshape(N, target_raster.shape[-2], target_raster.shape[-1])
        R = r.shape[-1]
        p = self.target_patch
        rr = r.to(self.raster_patch_embed.weight.dtype)
        dil = F.max_pool2d(rr.unsqueeze(1), 3, stride=1, padding=1)
        for _ in range(3):
            dil = F.max_pool2d(dil, 3, stride=1, padding=1)
        far = F.max_pool2d(dil, 3, stride=1, padding=1)
        far = F.max_pool2d(far, 3, stride=1, padding=1)
        if source_ctx is not None:
            if source_ctx.dim() == 3:
                B = target_raster.shape[0]
                T = target_raster.shape[1]
                ns = source_ctx.shape[-1]
                src = source_ctx.unsqueeze(1).expand(B, T, ns, ns).reshape(N, 1, ns, ns)
            elif source_ctx.dim() == 4:
                src = source_ctx.reshape(N, 1, source_ctx.shape[-2], source_ctx.shape[-1])
            else:
                src = None
        else:
            src = None
        if src is not None:
            src = src.to(rr.dtype)
            src = src / src.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
            src = F.adaptive_avg_pool2d(src, (R, R)).squeeze(1)
        else:
            src = torch.zeros_like(rr)
        r = torch.stack(
            [rr, dil.squeeze(1), far.squeeze(1), src], dim=1
        )
        pad = (p - R % p) % p
        if pad:
            r = F.pad(r, (0, pad, 0, pad))
        n_p = (R + pad) // p
        n_pix = n_p * p
        x = r.reshape(N, 4, n_p, p, n_p, p).permute(0, 2, 4, 1, 3, 5)
        x = x.reshape(N, n_p * n_p, 4 * p * p)
        tok = self.raster_patch_embed(x)

        sx = bbox[:, 2].to(tok.dtype).clamp_min(1e-3) if bbox is not None else torch.ones(
            N, device=tok.device, dtype=tok.dtype
        )
        sy = bbox[:, 3].to(tok.dtype).clamp_min(1e-3) if bbox is not None else torch.ones(
            N, device=tok.device, dtype=tok.dtype
        )
        extent = self.raster_extent_factor * torch.maximum(sx, sy)
        centre_px = (
            torch.arange(n_p, device=tok.device, dtype=tok.dtype) * p + p / 2.0
        )
        offset = (centre_px / float(n_pix)) * extent.unsqueeze(1) - extent.unsqueeze(1) / 2.0
        fx = offset / sx.unsqueeze(1)
        fy = offset / sy.unsqueeze(1)
        fxx = fx.unsqueeze(1).expand(N, n_p, n_p)
        fyy = fy.unsqueeze(2).expand(N, n_p, n_p)
        pe = freq_positional_encoding(
            fxx.reshape(-1), fyy.reshape(-1), self.d_model, 1.0,
        ).reshape(N, n_p * n_p, self.d_model)
        tok = tok + pe.to(tok.dtype)
        if target_mask is None:
            tm = torch.ones(B * T, dtype=torch.bool, device=tok.device)
        else:
            tm = target_mask.reshape(B * T).to(torch.bool)
        mask = tm.unsqueeze(1).expand(N, n_p * n_p)
        pos = torch.stack(
            [fxx.reshape(-1), fyy.reshape(-1)], dim=-1
        ).reshape(N, n_p * n_p, 2)
        map_logits = None
        if self.sraf_map_head and self.map_layers is not None:
            for layer in self.map_layers:
                tok = layer(tok)
            raw_map = self.map_out(tok)
            map_logits = raw_map.reshape(N, n_p, n_p, p, p).permute(
                0, 1, 3, 2, 4
            ).reshape(N, n_p * p, n_p * p)[:, :R, :R]
        return tok, mask, pos, map_logits

    def _source_tokens(
        self, source_ctx: Optional[Tensor], target_mask: Optional[Tensor],
        B: int, T: int,
    ):

        if source_ctx is None or not self.use_source_context:
            return None, None
        N = B * T
        if source_ctx.dim() == 3:
            ns = source_ctx.shape[-1]
            s = source_ctx.unsqueeze(1).expand(B, T, ns, ns).reshape(N, 1, ns, ns)
        elif source_ctx.dim() == 4:
            s = source_ctx.reshape(N, 1, source_ctx.shape[-2], source_ctx.shape[-1])
        else:
            return None, None
        s = s.to(self.source_patch_embed.weight.dtype)
        peak = s.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
        s = s / peak
        S = self.source_ctx_size
        s = F.adaptive_avg_pool2d(s, (S, S))
        p = self.source_ctx_patch
        pad = (p - S % p) % p
        if pad:
            s = F.pad(s, (0, pad, 0, pad))
        n_p = (S + pad) // p
        x = s.reshape(N, n_p, p, n_p, p).permute(0, 1, 3, 2, 4).reshape(
            N, n_p * n_p, p * p
        )
        tok = self.source_patch_embed(x)
        sigma_max = self.cfg.cpw.so.sigma_max
        centre = (
            (torch.arange(n_p, device=tok.device, dtype=tok.dtype) * p + p / 2.0)
            / float(S) * 2.0 - 1.0
        ) * sigma_max
        fxx = centre.unsqueeze(1).expand(n_p, n_p)
        fyy = centre.unsqueeze(0).expand(n_p, n_p)
        pe = freq_positional_encoding(
            fxx.reshape(-1), fyy.reshape(-1), self.d_model, sigma_max,
        ).to(tok.dtype)
        tok = tok + pe.unsqueeze(0)
        if target_mask is None:
            tm = torch.ones(N, dtype=torch.bool, device=tok.device)
        else:
            tm = target_mask.reshape(N).to(torch.bool)
        return tok, tm.unsqueeze(1).expand(N, n_p * n_p)

    def _with_center(self, raw: Tensor, center: Tensor) -> Tensor:

        n = raw.shape[-1] // 2
        c = center.unsqueeze(-2).expand(*center.shape[:-1], n, 2).reshape(raw.shape)
        return raw + c

    def _sraf_center(
        self, hidden: Tensor, raster_tokens: Optional[Tensor],
        raster_pos: Optional[Tensor], raster_mask: Optional[Tensor],
        return_details: bool = False,
    ):

        if (
            not self.sraf_center_head or raster_tokens is None
            or raster_pos is None
        ):
            return None
        squeeze = hidden.dim() == 2
        h = hidden.unsqueeze(1) if squeeze else hidden
        N, Q, D = h.shape
        q = self.center_q(h)
        logits = torch.einsum("nqd,npd->nqp", q, raster_tokens.to(q.dtype))
        logits = logits / math.sqrt(D)
        any_valid = None
        if raster_mask is not None:
            m = raster_mask.to(torch.bool)
            logits = logits.masked_fill(
                ~m.unsqueeze(1), torch.finfo(logits.dtype).min,
            )
            any_valid = m.any(dim=1).view(N, 1, 1)
        attn = torch.softmax(logits, dim=-1)
        if any_valid is not None:
            attn = torch.where(any_valid, attn, torch.zeros_like(attn))
        center = torch.einsum("nqp,npd->nqd", attn, raster_pos.to(q.dtype))
        center = center + self.center_off(h)
        center = center.squeeze(1) if squeeze else center
        if return_details:
            return center, logits, raster_pos
        return center

    def _compose_geometry(
        self, raw: Tensor, cls: Tensor, anchor: Optional[Tensor],
        anchor_ok: Optional[Tensor], bbox: Optional[Tensor],
        prev_sraf: Optional[Tensor] = None,
        has_prev_sraf: Optional[Tensor] = None,
        sraf_center: Optional[Tensor] = None,
    ) -> Tensor:

        absolute = self._raw_to_canvas(raw, bbox)
        delta = self._raw_delta_to_canvas(raw, bbox)
        out = absolute
        if anchor is not None and self.spline_residual:
            ok = anchor_ok
            out = torch.where(ok.unsqueeze(-1), anchor + delta, out)
        used_center = False
        if sraf_center is not None and self.sraf_center_head:
            sraf_abs = self._raw_to_canvas(self._with_center(raw, sraf_center), bbox)
            out = torch.where((cls == SRAF).unsqueeze(-1), sraf_abs, out)
            used_center = True
        if (
            not used_center and self.sraf_prev_residual
            and prev_sraf is not None and has_prev_sraf is not None
            and self.n_sraf > 0
        ):
            ok = (cls == SRAF) & has_prev_sraf
            out = torch.where(ok.unsqueeze(-1), prev_sraf + delta, out)
        return out

    def _context(
        self,
        ctx: Tensor,
        contour_tokens: Optional[Tensor] = None,
        contour_mask: Optional[Tensor] = None,
        target_bbox: Optional[Tensor] = None,
        spline_tokens: Optional[Tensor] = None,
        spline_mask: Optional[Tensor] = None,
        raster_tokens: Optional[Tensor] = None,
        raster_mask: Optional[Tensor] = None,
        source_tokens: Optional[Tensor] = None,
        source_mask: Optional[Tensor] = None,
        vertex_tokens: Optional[Tensor] = None,
        vertex_token_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:

        n = ctx.shape[0]
        parts = [ctx + self.role(torch.arange(N_CTX, device=ctx.device)).unsqueeze(0)]
        key_masks = [torch.ones(n, N_CTX, dtype=torch.bool, device=ctx.device)]
        if contour_tokens is not None and self.max_ctx_contours > 0:
            c = min(contour_tokens.shape[1], self.max_ctx_contours)
            tok = contour_tokens[:, :c]
            if target_bbox is not None:
                tok = tok + self.bbox_proj(target_bbox.to(tok.dtype)).unsqueeze(1)
            roles = torch.full((c,), N_CTX, dtype=torch.long, device=ctx.device)
            parts.append(tok + self.role(roles).unsqueeze(0))
            if contour_mask is not None:
                key_masks.append(contour_mask[:, :c].to(torch.bool))
            else:
                key_masks.append(torch.ones(n, c, dtype=torch.bool, device=ctx.device))
        if spline_tokens is not None and spline_tokens.shape[1] > 0:
            cs = spline_tokens.shape[1]
            roles = torch.full((cs,), N_SPLINE_ROLE, dtype=torch.long, device=ctx.device)
            parts.append(spline_tokens + self.role(roles).unsqueeze(0))
            if spline_mask is not None:
                key_masks.append(spline_mask[:, :cs].to(torch.bool))
            else:
                key_masks.append(torch.ones(n, cs, dtype=torch.bool, device=ctx.device))
        if raster_tokens is not None and raster_tokens.shape[1] > 0:
            cr = raster_tokens.shape[1]
            roles = torch.full((cr,), N_RASTER_ROLE, dtype=torch.long, device=ctx.device)
            parts.append(raster_tokens + self.role(roles).unsqueeze(0))
            if raster_mask is not None:
                key_masks.append(raster_mask[:, :cr].to(torch.bool))
            else:
                key_masks.append(torch.ones(n, cr, dtype=torch.bool, device=ctx.device))
        if source_tokens is not None and source_tokens.shape[1] > 0:
            cs = source_tokens.shape[1]
            roles = torch.full((cs,), N_SOURCE_ROLE, dtype=torch.long, device=ctx.device)
            parts.append(source_tokens + self.role(roles).unsqueeze(0))
            if source_mask is not None:
                key_masks.append(source_mask[:, :cs].to(torch.bool))
            else:
                key_masks.append(torch.ones(n, cs, dtype=torch.bool, device=ctx.device))
        if vertex_tokens is not None and vertex_tokens.shape[1] > 0:
            cv = vertex_tokens.shape[1]
            tok = vertex_tokens
            if target_bbox is not None:
                tok = tok + self.bbox_proj(target_bbox.to(tok.dtype)).unsqueeze(1)
            roles = torch.full((cv,), N_VERTEX_ROLE, dtype=torch.long, device=ctx.device)
            parts.append(tok + self.role(roles).unsqueeze(0))
            if vertex_token_mask is not None:
                key_masks.append(vertex_token_mask[:, :cv].to(torch.bool))
            else:
                key_masks.append(torch.ones(n, cv, dtype=torch.bool, device=ctx.device))
        if len(parts) == 1:
            return parts[0], None
        return torch.cat(parts, dim=1), torch.cat(key_masks, dim=1)

    def _curve_head(self, x: Tensor, classes: Tensor) -> Tensor:

        main = self.head_main(x)
        sraf = F.pad(self.head_sraf(x), (0, 2 * self.n_main - 2 * self.n_sraf))
        sel = (classes == MAIN).reshape(*x.shape[:-1], 1)
        return torch.where(sel, main, sraf)


    def _decode_mask(self, ctx_key_mask: Optional[Tensor], length: int) -> Optional[Tensor]:

        if ctx_key_mask is None:
            return None
        extended = torch.ones(
            ctx_key_mask.shape[0], length,
            dtype=torch.bool, device=ctx_key_mask.device,
        )
        extended[:, : ctx_key_mask.shape[1]] = ctx_key_mask
        return extended.unsqueeze(1).expand(-1, length, -1)

    def _init_seq(
        self,
        embed_targets: Tensor,
        set_token: Tensor,
        spline_token: Tensor,
        contour_tokens: Optional[Tensor],
        contour_mask: Optional[Tensor],
        target_bbox: Optional[Tensor],
        spline_ctrl: Optional[Tensor] = None,
        spline_mask: Optional[Tensor] = None,
        target_raster: Optional[Tensor] = None,
        target_mask: Optional[Tensor] = None,
        source_ctx: Optional[Tensor] = None,
        vertex_tokens: Optional[Tensor] = None,
        vertex_token_mask: Optional[Tensor] = None,
        sraf_map: Optional[Tensor] = None,
    ):

        B, T, d = embed_targets.shape
        N = B * T
        ctx = torch.stack(
            [
                set_token.unsqueeze(1).expand(B, T, d).reshape(N, d),
                embed_targets.reshape(N, d),
                spline_token.reshape(N, d),
            ],
            dim=1,
        )
        tokens, mask, bbox = self._flatten_conditioning(
            embed_targets, contour_tokens, contour_mask, target_bbox
        )
        if vertex_tokens is not None and vertex_tokens.dim() == 4:
            vertex_tokens = vertex_tokens.reshape(
                N, vertex_tokens.shape[2], vertex_tokens.shape[3],
            )
        if vertex_token_mask is not None and vertex_token_mask.dim() == 3:
            vertex_token_mask = vertex_token_mask.reshape(
                N, vertex_token_mask.shape[-1],
            )
        spline_flat, spline_mask_flat = self._spline_anchor_flat(
            spline_ctrl, spline_mask, B, T,
        )
        spline_tokens, spline_tok_mask = self._spline_context_tokens(
            spline_flat, spline_mask_flat,
        )
        raster_tokens, raster_mask, raster_pos, _map_logits = self._raster_tokens(
            target_raster, bbox, target_mask, N, source_ctx=source_ctx,
        )
        source_tokens, source_mask = self._source_tokens(
            source_ctx, target_mask, B, T,
        )
        ctx, ctx_key_mask = self._context(
            ctx, tokens, mask, bbox,
            spline_tokens=spline_tokens, spline_mask=spline_tok_mask,
            raster_tokens=raster_tokens, raster_mask=raster_mask,
            source_tokens=source_tokens, source_mask=source_mask,
            vertex_tokens=vertex_tokens,
            vertex_token_mask=vertex_token_mask,
        )
        seq = torch.cat([ctx, self.start_token.expand(N, 1, d)], dim=1)
        return (
            seq, ctx_key_mask, spline_flat, spline_mask_flat, bbox,
            raster_tokens, raster_mask, raster_pos,
        )

    def _step_geometry(
        self, raw: Tensor, cls: Tensor, main_rank: Tensor,
        spline_flat: Optional[Tensor], spline_mask_flat: Optional[Tensor],
        bbox: Optional[Tensor], prev_sraf: Optional[Tensor] = None,
        has_prev_sraf: Optional[Tensor] = None,
        hidden: Optional[Tensor] = None,
        raster_tokens: Optional[Tensor] = None,
        raster_pos: Optional[Tensor] = None,
        raster_mask: Optional[Tensor] = None,
    ) -> Tensor:

        anchor = None
        ok = None
        if (
            spline_flat is not None and spline_flat.shape[1] > 0
            and self.spline_residual
        ):
            N = raw.shape[0]
            C = spline_flat.shape[1]
            D = spline_flat.shape[-1]
            rank_safe = main_rank.clamp(0, C - 1)
            anchor = torch.gather(
                spline_flat, 1, rank_safe.view(N, 1, 1).expand(N, 1, D)
            ).squeeze(1)
            ok = (cls == MAIN) & (main_rank < C)
            if spline_mask_flat is not None:
                ok = ok & torch.gather(
                    spline_mask_flat.long(), 1, rank_safe.view(N, 1)
                ).squeeze(1).bool()
        sraf_center = None
        if hidden is not None:
            sraf_center = self._sraf_center(
                hidden, raster_tokens, raster_pos, raster_mask,
            )
        return self._compose_geometry(
            raw, cls, anchor, ok, bbox, prev_sraf, has_prev_sraf,
            sraf_center=sraf_center,
        )

    def decode_forced(
        self,
        embed_targets: Tensor,
        set_token: Tensor,
        spline_token: Tensor,
        main_counts: Tensor,
        sraf_extra: int,
        grad_window: int = 0,
        contour_tokens: Optional[Tensor] = None,
        contour_mask: Optional[Tensor] = None,
        target_bbox: Optional[Tensor] = None,
        spline_ctrl: Optional[Tensor] = None,
        spline_mask: Optional[Tensor] = None,
        target_raster: Optional[Tensor] = None,
        source_ctx: Optional[Tensor] = None,
        vertex_tokens: Optional[Tensor] = None,
        vertex_token_mask: Optional[Tensor] = None,
        target_mask: Optional[Tensor] = None,
        sraf_map: Optional[Tensor] = None,
    ) -> List[List[Tensor]]:

        B, T, d = embed_targets.shape
        N = B * T
        (
            seq, ctx_key_mask, spline_flat, spline_mask_flat, bbox,
            raster_tokens, raster_mask, raster_pos,
        ) = self._init_seq(
            embed_targets, set_token, spline_token,
            contour_tokens, contour_mask, target_bbox,
            spline_ctrl=spline_ctrl, spline_mask=spline_mask,
            target_raster=target_raster, target_mask=target_mask,
            source_ctx=source_ctx,
            vertex_tokens=vertex_tokens, vertex_token_mask=vertex_token_mask,
        )
        main_counts = main_counts.reshape(N).to(torch.long)
        total_each = main_counts + int(sraf_extra)
        cap = int(total_each.max().item()) if N else 0
        collected: List[List[Tensor]] = [[] for _ in range(N)]
        main_rank = torch.zeros(N, dtype=torch.long, device=seq.device)
        for k in range(cap):
            h = self.norm(self._run(seq, self._decode_mask(ctx_key_mask, seq.shape[1])))
            last = h[:, -1]
            active = k < total_each
            cls = torch.where(
                k < main_counts,
                torch.full((N,), MAIN, dtype=torch.long, device=seq.device),
                torch.full((N,), SRAF, dtype=torch.long, device=seq.device),
            )
            raw = self._curve_head(last.unsqueeze(1), cls).squeeze(1)
            geom = self._step_geometry(
                raw, cls, main_rank, spline_flat, spline_mask_flat, bbox,
                hidden=last, raster_tokens=raster_tokens,
                raster_pos=raster_pos, raster_mask=raster_mask,
            )
            for i in range(N):
                if bool(active[i]):
                    n = self.n_main if int(cls[i]) == MAIN else self.n_sraf
                    collected[i].append(geom[i, : 2 * n].reshape(n, 2))
            main_rank = main_rank + (active & (cls == MAIN)).long()
            tok = self._embed_curve(geom, cls) + self.step_pos(
                torch.full((N,), k, dtype=torch.long, device=seq.device)
            )
            seq = torch.cat([seq, tok.unsqueeze(1)], dim=1)
            if grad_window > 0 and seq.shape[1] > N_CTX + 1 + grad_window:
                cut = seq.shape[1] - grad_window
                seq = torch.cat([seq[:, :cut].detach(), seq[:, cut:]], dim=1)
        return collected

    def decode_set_sraf(
        self,
        embed_targets: Tensor,
        set_token: Tensor,
        spline_token: Tensor,
        contour_tokens: Optional[Tensor] = None,
        contour_mask: Optional[Tensor] = None,
        target_bbox: Optional[Tensor] = None,
        spline_ctrl: Optional[Tensor] = None,
        spline_mask: Optional[Tensor] = None,
        target_raster: Optional[Tensor] = None,
        source_ctx: Optional[Tensor] = None,
        vertex_tokens: Optional[Tensor] = None,
        vertex_token_mask: Optional[Tensor] = None,
        target_mask: Optional[Tensor] = None,
        sraf_map: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:

        B, T, d = embed_targets.shape
        N = B * T
        (
            seq, ctx_key_mask, spline_flat, spline_mask_flat, bbox,
            raster_tokens, raster_mask, raster_pos,
        ) = self._init_seq(
            embed_targets, set_token, spline_token,
            contour_tokens, contour_mask, target_bbox,
            spline_ctrl=spline_ctrl, spline_mask=spline_mask,
            target_raster=target_raster, target_mask=target_mask,
            source_ctx=source_ctx,
            vertex_tokens=vertex_tokens, vertex_token_mask=vertex_token_mask,
        )
        n0 = seq.shape[1]
        q = (self.query_sraf + self.query_pos(self.query_grid.to(d)))
        q = q.unsqueeze(0).expand(N, self.set_sraf_queries, d)
        seq_all = torch.cat([seq, q], dim=1)
        mask = None
        if ctx_key_mask is not None:
            ext = torch.cat(
                [ctx_key_mask, torch.ones(N, seq.shape[1] - ctx_key_mask.shape[1],
                                          dtype=torch.bool, device=ctx_key_mask.device),
                 torch.ones(N, self.set_sraf_queries, dtype=torch.bool,
                            device=ctx_key_mask.device)],
                dim=1,
            )
            mask = ext.unsqueeze(1).expand(N, seq_all.shape[1], ext.shape[1])
        for layer in self.layers:
            seq_all = layer(seq_all, mask)
        h = self.norm(seq_all[:, n0:])
        raw = self.set_head_sraf(h)
        raw_pad = F.pad(raw, (0, 2 * (self.n_main - self.n_sraf)))
        delta = self._raw_delta_to_canvas(raw_pad, bbox)[..., : 2 * self.n_sraf].reshape(
            N, self.set_sraf_queries, self.n_sraf, 2,
        )
        if bbox is not None:
            gx = self.query_grid[:, 0].to(h.dtype).view(1, self.set_sraf_queries)
            gy = self.query_grid[:, 1].to(h.dtype).view(1, self.set_sraf_queries)
            cx = bbox[:, 0].to(h.dtype).view(N, 1)
            cy = bbox[:, 1].to(h.dtype).view(N, 1)
            sx = bbox[:, 2].to(h.dtype).clamp_min(1e-3).view(N, 1)
            sy = bbox[:, 3].to(h.dtype).clamp_min(1e-3).view(N, 1)
            anchor = torch.stack([cx + gx * sx, cy + gy * sy], dim=-1)
            pts = anchor.unsqueeze(2) + delta
        else:
            pts = delta
        logits = self.exist_head(h).squeeze(-1)
        return {"ctrl_pts": pts, "exist_logits": logits, "bbox": bbox}

    @torch.no_grad()
    def generate_mains(
        self,
        embed_targets: Tensor,
        set_token: Tensor,
        spline_token: Tensor,
        max_curves: Optional[int] = None,
        contour_tokens: Optional[Tensor] = None,
        contour_mask: Optional[Tensor] = None,
        target_bbox: Optional[Tensor] = None,
        spline_ctrl: Optional[Tensor] = None,
        spline_mask: Optional[Tensor] = None,
        target_raster: Optional[Tensor] = None,
        source_ctx: Optional[Tensor] = None,
        vertex_tokens: Optional[Tensor] = None,
        vertex_token_mask: Optional[Tensor] = None,
        target_mask: Optional[Tensor] = None,
        sraf_map: Optional[Tensor] = None,
    ) -> List[CurveSet]:

        self.eval()
        B, T, d = embed_targets.shape
        N = B * T
        (
            seq, ctx_key_mask, spline_flat, spline_mask_flat, bbox,
            raster_tokens, raster_mask, raster_pos,
        ) = self._init_seq(
            embed_targets, set_token, spline_token,
            contour_tokens, contour_mask, target_bbox,
            spline_ctrl=spline_ctrl, spline_mask=spline_mask,
            target_raster=target_raster, target_mask=target_mask,
            source_ctx=source_ctx,
            vertex_tokens=vertex_tokens, vertex_token_mask=vertex_token_mask,
        )
        if spline_mask_flat is None:
            return [CurveSet([], []) for _ in range(N)]
        n_main = spline_mask_flat.sum(dim=1).long()
        cap = int(n_main.max().item())
        collected: List[List[Tensor]] = [[] for _ in range(N)]
        main_rank = torch.zeros(N, dtype=torch.long, device=seq.device)
        cls_main = torch.full((N,), MAIN, dtype=torch.long, device=seq.device)
        for k in range(cap):
            h = self.norm(self._run(seq, self._decode_mask(ctx_key_mask, seq.shape[1])))
            last = h[:, -1]
            raw = self._curve_head(last.unsqueeze(1), cls_main).squeeze(1)
            geom = self._step_geometry(
                raw, cls_main, main_rank, spline_flat, spline_mask_flat, bbox,
                hidden=last, raster_tokens=raster_tokens,
                raster_pos=raster_pos, raster_mask=raster_mask,
            )
            active = main_rank < n_main
            for i in range(N):
                if bool(active[i]):
                    collected[i].append(
                        geom[i, : 2 * self.n_main].reshape(self.n_main, 2).detach().cpu()
                    )
            tok = self._embed_curve(geom, cls_main) + self.step_pos(
                torch.full((N,), k, dtype=torch.long, device=seq.device)
            )
            seq = torch.cat([seq, tok.unsqueeze(1)], dim=1)
            main_rank = main_rank + active.long()
        return [
            CurveSet(ctrl_pts=collected[i], classes=[MAIN] * len(collected[i]))
            for i in range(N)
        ]

    @torch.no_grad()
    def generate(
        self,
        embed_targets: Tensor,
        set_token: Tensor,
        spline_token: Tensor,
        max_curves: Optional[int] = None,
        contour_tokens: Optional[Tensor] = None,
        contour_mask: Optional[Tensor] = None,
        target_bbox: Optional[Tensor] = None,
        spline_ctrl: Optional[Tensor] = None,
        spline_mask: Optional[Tensor] = None,
        target_raster: Optional[Tensor] = None,
        target_mask: Optional[Tensor] = None,
        source_ctx: Optional[Tensor] = None,
        vertex_tokens: Optional[Tensor] = None,
        vertex_token_mask: Optional[Tensor] = None,
        sraf_map: Optional[Tensor] = None,
    ) -> List[CurveSet]:

        self.eval()
        B, T, d = embed_targets.shape
        N = B * T
        cap = max_curves if max_curves is not None else self.max_curves

        (
            seq, ctx_key_mask, spline_flat, spline_mask_flat, bbox,
            raster_tokens, raster_mask, raster_pos,
        ) = self._init_seq(
            embed_targets, set_token, spline_token,
            contour_tokens, contour_mask, target_bbox,
            spline_ctrl=spline_ctrl, spline_mask=spline_mask,
            target_raster=target_raster, target_mask=target_mask,
            source_ctx=source_ctx,
            vertex_tokens=vertex_tokens, vertex_token_mask=vertex_token_mask,
        )

        collected: List[List[Tensor]] = [[] for _ in range(N)]
        collected_cls: List[List[int]] = [[] for _ in range(N)]
        done = torch.zeros(N, dtype=torch.bool, device=seq.device)
        main_rank = torch.zeros(N, dtype=torch.long, device=seq.device)
        prev_sraf = torch.zeros(
            N, 2 * self.n_main, device=seq.device, dtype=self.start_token.dtype,
        )
        has_prev_sraf = torch.zeros(N, dtype=torch.bool, device=seq.device)

        for k in range(cap):
            h = self.norm(self._run(seq, self._decode_mask(ctx_key_mask, seq.shape[1])))
            last = h[:, -1]
            cls = self.head_class(last).argmax(dim=-1)
            raw = self._curve_head(last.unsqueeze(1), cls).squeeze(1)
            geom = self._step_geometry(
                raw, cls, main_rank, spline_flat, spline_mask_flat, bbox,
                prev_sraf=prev_sraf, has_prev_sraf=has_prev_sraf,
                hidden=last, raster_tokens=raster_tokens,
                raster_pos=raster_pos, raster_mask=raster_mask,
            )

            emit = (~done) & (cls != END)
            for i in range(N):
                if not bool(emit[i]):
                    continue
                n = self.n_main if int(cls[i]) == MAIN else self.n_sraf
                collected[i].append(geom[i, : 2 * n].reshape(n, 2).detach().cpu())
                collected_cls[i].append(int(cls[i]))
            main_rank = main_rank + (emit & (cls == MAIN)).long()
            is_emit_sraf = emit & (cls == SRAF)
            if bool(is_emit_sraf.any()):
                new_prev = torch.zeros_like(prev_sraf)
                new_prev[:, : 2 * self.n_sraf] = geom[:, : 2 * self.n_sraf]
                prev_sraf = torch.where(
                    is_emit_sraf.unsqueeze(-1), new_prev, prev_sraf,
                )
                has_prev_sraf = has_prev_sraf | is_emit_sraf
            done = done | (cls == END)
            if bool(done.all()):
                break

            tok = self._embed_curve(geom, cls) + self.step_pos(
                torch.full((N,), k, dtype=torch.long, device=seq.device)
            )
            tok = torch.where(done.unsqueeze(-1), torch.zeros_like(tok), tok)
            seq = torch.cat([seq, tok.unsqueeze(1)], dim=1)

        return [
            CurveSet(ctrl_pts=collected[i], classes=collected_cls[i])
            for i in range(N)
        ]

    def _run(self, seq: Tensor, attn_mask: Optional[Tensor] = None) -> Tensor:
        for layer in self.layers:
            seq = layer(seq, attn_mask)
        return seq
