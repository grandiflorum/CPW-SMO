from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .curve_refiner import signed_distance_map
from .point_refiner import _grad_fields, point_features


P_DIM = 16 + 28 * 3 + 1 + 6
G_DIM = 28 + 28 + 256 + 8


def refiner_dims(n_cond: int) -> Tuple[int, int]:
    c = int(n_cond)
    return 16 + 3 * c + 1 + 6, 2 * c + 256 + 8


def epe_feat_from_G(G: torch.Tensor, n_cond: int) -> torch.Tensor:
    n = int(n_cond)
    if G.dim() == 1:
        G = G.unsqueeze(0)
    G = G[:, : 2 * n].float()
    g_abs, g_signed = G[:, :n], G[:, n: 2 * n]
    feat = torch.cat(
        [g_abs.mean(dim=0), g_abs.max(dim=0).values, g_signed.mean(dim=0)],
        dim=0,
    )
    return feat / 10.0


def compute_epe_matrix(
    curves_full,
    H: int,
    W: int,
    edge_pos: torch.Tensor,
    edge_norm: torch.Tensor,
    socs0,
    socs2,
    cfg,
    device,
    working_pixel_nm: Optional[float] = None,
) -> torch.Tensor:
    from imaging.aerial import compute_intensity, working_stride
    from mo.B_spline_mo.polygon_ft import mask_spectrum_from_curves
    from ret_loss.implicit_epe import ImplicitEPE

    mo = cfg.cpw.mo
    so = cfg.cpw.so
    wp = float(working_pixel_nm if working_pixel_nm is not None
               else getattr(mo, "working_pixel_nm", 1.0))
    stride = working_stride(H, W, mo.pixel_size_nm, wp)
    h, w = H // stride, W // stride
    ps = mo.pixel_size_nm * stride
    with torch.no_grad():
        spec = mask_spectrum_from_curves(
            list(curves_full), h, w, ps, mo.wavelength_nm, mo.na,
            mo.freq_margin, mo.polygon_samples_per_segment,
        )
        I0 = compute_intensity(spec, socs0, ps, mo.wavelength_nm, mo.na,
                               float(getattr(so, "sigma_max", 1.0)))
        I2 = compute_intensity(spec, socs2, ps, mo.wavelength_nm, mo.na,
                               float(getattr(so, "sigma_max", 1.0)))
        t_samples = torch.linspace(
            -cfg.pw.max_search_nm / ps, cfg.pw.max_search_nm / ps,
            int(cfg.pw.K_samples), device=device,
        )
        pos_px = edge_pos.to(device).float() / ps
        norm = edge_norm.to(device).float()
        cols = []
        for dose, z in cfg.pw.process_conditions:
            Ic = float(dose) * (I0 + (float(z) ** 2) * I2)
            epe = ImplicitEPE.apply(
                Ic, pos_px, norm, t_samples, float(mo.resist_threshold), ps,
                float(cfg.pw.max_search_nm),
            )
            cols.append(epe)
        return torch.stack(cols, dim=1).detach().float()


def _curve_geom(pb: torch.Tensor, ext: float) -> Tuple[float, float, float, float, float, float]:
    p = pb.detach().cpu().numpy().astype(np.float64)
    x, y = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    area = 0.5 * abs(float(np.sum(x * y1 - x1 * y)))
    perim = float(np.sum(np.hypot(x1 - x, y1 - y)))
    bx = (float(x.max() - x.min()), float(y.max() - y.min()))
    return (area / (ext * ext), perim / ext, bx[0] / ext, bx[1] / ext,
            float(x.mean()), float(y.mean()))


def build_pattern_features(
    curve_list: Sequence[torch.Tensor],
    classes: Sequence[int],
    tmap_np: np.ndarray,
    logits: torch.Tensor,
    ctx: torch.Tensor,
    ctx_mask: Optional[torch.Tensor],
    bbox,
    offset,
    e_pos: torch.Tensor,
    E: torch.Tensor,
    cfg,
    R: int,
) -> Dict:
    cx, cy, sx, sy = [float(v) for v in bbox]
    ext = 1.5 * max(sx, sy, 1e-1)
    tmap = torch.from_numpy(np.asarray(tmap_np, dtype=np.float32))
    sdf = torch.from_numpy(signed_distance_map(np.asarray(tmap_np), ext, R))
    sgx, sgy = _grad_fields(sdf)
    area = float((np.asarray(tmap_np) > 0.5).mean())
    if logits.dim() == 4:
        logits = logits[0]
    logits = logits.detach().cpu().float()
    lgs = {}
    for ch in (0, 1):
        gx, gy = _grad_fields(logits[ch])
        lgs[ch] = (logits[ch], gx, gy)

    ox, oy = float(offset[0]), float(offset[1])
    epos = e_pos.to(E.device).float()
    Ea = E.abs()
    C = E.shape[1]

    Xs, ys, us, vs, slices, base_pts = [], [], [], [], [], []
    xp = 0
    for pb, cls in zip(curve_list, classes):
        pb = pb.detach().cpu().float().reshape(-1, 2)
        n = pb.shape[0]
        ch = 0 if n == cfg.n_ctrl_pts else 1
        X, u, v = point_features(
            pb, int(cls), cx, cy, sx, sy, ext, area, tmap, sdf, sgx, sgy,
            lgs[ch][0], lgs[ch][1], lgs[ch][2], R,
        )
        pfull = pb.to(E.device) + torch.tensor([ox, oy], device=E.device)
        d = torch.cdist(pfull, epos)
        w1 = torch.softmax(-d / 15.0, dim=1)
        w2 = torch.softmax(-d / 60.0, dim=1)
        wsig15 = w1 @ E
        wabs15 = w1 @ Ea
        wsig60 = w2 @ E
        dmin = d.min(dim=1).values.unsqueeze(1) / 100.0
        phys = torch.cat([wsig15, wabs15, wsig60, dmin], dim=1).cpu()
        X = torch.cat([X.float(), phys], dim=1)
        ag, pg, bx_, by_, mx_, my_ = _curve_geom(pb, ext)
        cg = torch.tensor([
            ag, pg, bx_, by_, (mx_ - cx) / ext, (my_ - cy) / ext,
        ], dtype=torch.float32).expand(n, 6)
        X = torch.cat([X, cg], dim=1)
        Xs.append(X)
        slices.append((xp, xp + n))
        xp += n
        base_pts.append(pb)
        us.append(u); vs.append(v)

    if not Xs:
        Xp = torch.zeros((0, refiner_dims(C)[0]), dtype=torch.float32)
        slices, base_pts = [], []
    else:
        Xp = torch.cat(Xs, dim=0)

    g_abs = E.abs().mean(dim=0)
    g_signed = E.mean(dim=0)
    c = ctx.float()
    if c.dim() == 3:
        c = c[0]
    if ctx_mask is not None:
        cm = ctx_mask.float()
        if cm.dim() == 2:
            cm = cm[0]
        cm = cm.reshape(-1)
        if cm.numel() == c.shape[0]:
            wsum = cm.sum().clamp_min(1.0)
            cpool = (c * cm.unsqueeze(-1)).sum(0) / wsum
        else:
            cpool = c.mean(0)
    else:
        cpool = c.mean(0)
    if cpool.shape[0] != 256:
        cpool = F.pad(cpool, (0, max(0, 256 - cpool.shape[0])))[:256]
    n_main = sum(1 for cl in classes if int(cl) == 0)
    n_sraf = len(classes) - n_main
    scal = torch.tensor([
        area, sx / ext, sy / ext, float(E.shape[0]) / 1000.0,
        n_main / 10.0, n_sraf / 50.0, float(Xp.shape[0]) / 1000.0,
        ext / 2000.0,
    ], dtype=torch.float32)
    G = torch.cat([g_abs.cpu().float(), g_signed.cpu().float(),
                   cpool.cpu().float(), scal], dim=0)
    return {"Xp": Xp, "G": G, "slices": slices, "base_pts": base_pts,
            "bbox": [cx, cy, sx, sy], "ext": ext, "offset": [ox, oy],
            "classes": [int(cl) for cl in classes]}


class PointAttnBlock(nn.Module):
    def __init__(self, d: int, n_heads: int = 4, ff_mult: int = 2, dropout: float = 0.0):
        super().__init__()
        self.d = d
        self.h = n_heads
        self.hd = d // n_heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, d * ff_mult), nn.GELU(), nn.Linear(d * ff_mult, d),
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor, key_mask: Optional[torch.Tensor] = None):
        B, N, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_mask = None
        if key_mask is not None:
            attn_mask = key_mask[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        a = a.transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(a)
        x = x + self.ff(self.n2(x))
        return x


class PointTransformerRefiner(nn.Module):
    def __init__(self, p_dim: int = P_DIM, g_dim: int = G_DIM, d_model: int = 128,
                 n_layers: int = 3, n_heads: int = 4, ff_mult: int = 2,
                 delta_scale: float = 5.0, extra_dim: int = 0):
        super().__init__()
        self.extra_dim = int(extra_dim)
        self.p_norm = nn.LayerNorm(p_dim)
        self.p_in = nn.Linear(p_dim, d_model)
        if self.extra_dim > 0:
            self.extra_in = nn.Linear(self.extra_dim, d_model)
            nn.init.zeros_(self.extra_in.weight)
            nn.init.zeros_(self.extra_in.bias)
        else:
            self.extra_in = None
        self.g_norm = nn.LayerNorm(g_dim)
        self.g_in = nn.Linear(g_dim, d_model)
        self.blocks = nn.ModuleList([
            PointAttnBlock(d_model, n_heads, ff_mult) for _ in range(n_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)
        self.out = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 2),
        )
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        self.scale_head = nn.Linear(d_model, 1)
        self.shift_head = nn.Linear(d_model, 2)
        nn.init.zeros_(self.scale_head.weight)
        nn.init.zeros_(self.scale_head.bias)
        nn.init.zeros_(self.shift_head.weight)
        nn.init.zeros_(self.shift_head.bias)
        self.delta_scale = float(delta_scale)
        self.scale_max = 0.2

    def forward(self, x: torch.Tensor, g: torch.Tensor,
                key_mask: Optional[torch.Tensor] = None,
                rel: Optional[torch.Tensor] = None,
                curve_ids: Optional[torch.Tensor] = None,
                extra: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.p_in(self.p_norm(x)) + self.g_in(self.g_norm(g)).unsqueeze(1)
        if extra is not None and self.extra_in is not None:
            h = h + self.extra_in(extra)
        for blk in self.blocks:
            h = blk(h, key_mask)
        hn = self.out_norm(h)
        delta = self.out(hn) * self.delta_scale
        self.last_log_s = None
        self.last_shift = None
        if rel is not None:
            raw_s = self.scale_head(hn)
            raw_sh = self.shift_head(hn)
            if curve_ids is not None:
                raw_s = _curve_mean(raw_s, curve_ids, key_mask)
                raw_sh = _curve_mean(raw_sh, curve_ids, key_mask)
            log_s = raw_s.clamp(-2.5, self.scale_max)
            shift = raw_sh.clamp(-30.0, 30.0)
            self.last_log_s = log_s
            self.last_shift = shift
            delta = delta + (torch.exp(log_s) - 1.0) * rel + shift
        return delta


def _curve_mean(vals: torch.Tensor, curve_ids: torch.Tensor,
                key_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    out = torch.zeros_like(vals)
    for b in range(vals.shape[0]):
        if key_mask is not None:
            valid = key_mask[b].to(torch.bool)
        else:
            valid = torch.ones(curve_ids.shape[1], dtype=torch.bool,
                               device=curve_ids.device)
        if not bool(valid.any()):
            continue
        idb = curve_ids[b][valid]
        vb = vals[b][valid]
        maxid = int(idb.max().item()) + 1
        s = torch.zeros(maxid, vals.shape[-1], device=vals.device, dtype=vals.dtype)
        cnt = torch.zeros(maxid, device=vals.device, dtype=vals.dtype)
        s.index_add_(0, idb, vb)
        cnt.index_add_(0, idb, torch.ones_like(idb, dtype=vals.dtype))
        mean = (s / cnt.clamp_min(1.0).unsqueeze(-1)).to(vals.dtype)
        out[b][valid] = mean[idb]
    return out


def curve_rel(p):
    out = torch.zeros(p["Xp"].shape[0], 2)
    pos = 0
    for bp in p["base_pts"]:
        b = bp.float().reshape(-1, 2)
        n = b.shape[0]
        out[pos:pos + n] = b - b.mean(0, keepdim=True)
        pos += n
    return out


def collate_rel(patterns, dev):
    B = len(patterns)
    Nmax = max(p["Xp"].shape[0] for p in patterns)
    rel = torch.zeros(B, Nmax, 2)
    for b, p in enumerate(patterns):
        r = curve_rel(p)
        rel[b, :r.shape[0]] = r
    return rel.to(dev)


def pattern_curve_ids(p):
    ids = torch.zeros(p["Xp"].shape[0], dtype=torch.long)
    for ci, (s, e) in enumerate(p["slices"]):
        ids[int(s):int(e)] = ci
    return ids


def collate_curve_ids(patterns, dev):
    B = len(patterns)
    Nmax = max(p["Xp"].shape[0] for p in patterns)
    ids = torch.zeros(B, Nmax, dtype=torch.long)
    for b, p in enumerate(patterns):
        idp = pattern_curve_ids(p)
        ids[b, :idp.shape[0]] = idp
    return ids.to(dev)


def collate_patterns(patterns, stats, dev, with_y=False):
    p_mean, p_std, g_mean, g_std = stats
    B = len(patterns)
    Nmax = max(p["Xp"].shape[0] for p in patterns)
    pdim = int(patterns[0]["Xp"].shape[1])
    x = torch.zeros(B, Nmax, pdim)
    g = torch.stack([p["G"] for p in patterns])
    mask = torch.zeros(B, Nmax, dtype=torch.bool)
    y = torch.zeros(B, Nmax, 2)
    for b, p in enumerate(patterns):
        n = p["Xp"].shape[0]
        x[b, :n] = p["Xp"]
        mask[b, :n] = True
        if with_y and "Y" in p:
            y[b, :n] = p["Y"]
    x = (x - p_mean) / p_std
    g = (g - g_mean) / g_std
    return x.to(dev), g.to(dev), mask.to(dev), y.to(dev)


def collate_extra(patterns, dev, dim=None):
    if not patterns or "Xe" not in patterns[0]:
        return None
    B = len(patterns)
    Nmax = max(p["Xp"].shape[0] for p in patterns)
    k = int(patterns[0]["Xe"].shape[1])
    if dim is not None:
        k = min(k, int(dim))
    extra = torch.zeros(B, Nmax, k)
    for b, p in enumerate(patterns):
        n = p["Xp"].shape[0]
        extra[b, :n] = p["Xe"][:, :k]
    return extra.to(dev)


def predict_patterns(model, patterns, stats, dev, batch_size=1):
    out = []
    use_cid = bool(getattr(model, "use_curve_ids", False))
    use_extra = int(getattr(model, "extra_dim", 0)) > 0
    for start in range(0, len(patterns), batch_size):
        part = patterns[start:start + batch_size]
        x, g, mask, _ = collate_patterns(part, stats, dev, with_y=False)
        rel = collate_rel(part, dev)
        cid = collate_curve_ids(part, dev) if use_cid else None
        extra = (collate_extra(part, dev, dim=int(getattr(model, "extra_dim", 0)))
                 if use_extra else None)
        with torch.no_grad():
            d = model(x, g, mask, rel=rel, curve_ids=cid, extra=extra)
        for b, p in enumerate(part):
            out.append(d[b, :p["Xp"].shape[0]].detach().cpu().float())
    return out


def load_refiner_v2(path, device):
    if isinstance(path, (str, bytes)) or hasattr(path, "__fspath__"):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        label = path
    else:
        payload = path
        label = "<payload>"
    if payload.get("arch") != "point2":
        raise ValueError(f"{label} is not a point2 refiner payload")
    model = PointTransformerRefiner(
        p_dim=int(payload["p_dim"]), g_dim=int(payload["g_dim"]),
        d_model=int(payload["d_model"]), n_layers=int(payload["n_layers"]),
        n_heads=int(payload["n_heads"]), delta_scale=float(payload["delta_scale"]),
        extra_dim=int(payload.get("extra_dim", 0)),
    )
    own = model.state_dict()
    filt = {k: v for k, v in payload["state"].items()
            if k in own and own[k].shape == v.shape}
    model.load_state_dict(filt, strict=False)
    model.use_curve_ids = bool(payload.get("use_curve_ids", False))
    model.scale_max = float(payload.get("scale_max", 0.2))
    model.to(device).eval()
    stats = (
        payload["p_mean"].cpu(), payload["p_std"].cpu(),
        payload["g_mean"].cpu(), payload["g_std"].cpu(),
    )
    return {"model": model, "stats": stats, "device": device}


def build_features_for_patterns(
    curves_list, classes_list, tmaps, logits, ctx, ctx_mask, bboxes, offsets,
    edges_feat, s0, s2, cfg, H, W, dev, working_pixel_nm=4.0,
):
    from mo.B_spline_mo.bspline import ClosedCubicBSpline

    R = int(cfg.model.dense_map_size)
    feats = []
    for i in range(len(curves_list)):
        ox, oy = offsets[i]
        off_t = torch.tensor([float(ox), float(oy)], device=dev)
        curves_full = [ClosedCubicBSpline(p.detach().to(dev).float() + off_t, _clone=False)
                       for p in curves_list[i]]
        E = compute_epe_matrix(
            curves_full, H, W, edges_feat[i].positions, edges_feat[i].normals,
            s0, s2, cfg, dev, working_pixel_nm=working_pixel_nm)
        cm = None
        if ctx_mask is not None:
            cm = ctx_mask[i]
        pd = build_pattern_features(
            curves_list[i], classes_list[i],
            np.asarray(tmaps[i], dtype=np.float32),
            logits[i], ctx[i], cm, bboxes[i], offsets[i],
            edges_feat[i].positions, E, cfg, R,
        )
        feats.append(pd)
    return feats


def apply_deltas(cs_list, deltas):
    from .curves import CurveSet

    out = []
    for cset, d in zip(cs_list, deltas):
        new_pts = []
        pos = 0
        for p, cls in zip(cset.ctrl_pts, cset.classes):
            p = p.detach().cpu().float().reshape(-1, 2)
            n = p.shape[0]
            new_pts.append(p + d[pos:pos + n].float())
            pos += n
        out.append(CurveSet(new_pts, list(cset.classes), cset.samples_per_segment))
    return out


def metric_edges_from_crops(crops_t, offsets, fulls_shape, cfg, dev):
    from ret_loss.edge_target import EdgeTarget, extract_edges_general
    from metrics.cpw.corner_filter import filter_corner_edges

    out = []
    H, W = int(fulls_shape[0]), int(fulls_shape[1])
    for i, tc in enumerate(crops_t):
        tf = tc.detach().float()
        e = extract_edges_general(tf, cfg.pw.num_points, device=dev)
        fe = filter_corner_edges(
            e, tf, angle_deg=cfg.pw.corner_angle_deg,
            exclude_nm=cfg.pw.metric_corner_exclude_nm,
            pixel_size_nm=cfg.cpw.mo.pixel_size_nm)
        ox, oy = float(offsets[i][0]), float(offsets[i][1])
        pos = fe.positions.clone()
        pos[:, 0] += ox
        pos[:, 1] += oy
        out.append(EdgeTarget(positions=pos, normals=fe.normals.clone(), H=H, W=W))
    return out
