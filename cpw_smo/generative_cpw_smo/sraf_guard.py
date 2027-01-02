from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch import Tensor

from .curves import CurveSet, MAIN, SRAF


def _curve_area(pts: Tensor) -> float:
    from mo.B_spline_mo.bspline import ClosedCubicBSpline

    c = ClosedCubicBSpline(pts.detach().cpu().float(), _clone=False)
    verts = c.sample_polygon(4)
    x, y = verts[:, 0], verts[:, 1]
    return float(0.5 * torch.abs((x * y.roll(-1) - y * x.roll(-1)).sum()).item())


def _curve_areas(cset: CurveSet) -> List[float]:
    return [_curve_area(p) for p in cset.ctrl_pts]


def _rasterize_curves(
    cset: CurveSet,
    H: int,
    W: int,
    keep: Optional[Sequence[int]] = None,
    coord_scale: float = 1.0,
) -> np.ndarray:
    from mo.B_spline_mo.bspline import ClosedCubicBSpline

    keep_set = set(range(cset.n_curves)) if keep is None else set(keep)
    canvas = np.zeros((H, W), dtype=np.uint8)
    for k, pts in enumerate(cset.ctrl_pts):
        if k not in keep_set:
            continue
        c = ClosedCubicBSpline(pts.detach().cpu().float(), _clone=False)
        verts = c.sample_polygon(4).detach().cpu().numpy()
        poly = np.round(verts / float(coord_scale)).astype(np.int32)
        cv2.fillPoly(canvas, [poly], 1)
    return canvas.astype(bool)


def _shift_cset(cset: CurveSet, offset: Tuple[float, float]) -> CurveSet:
    off = torch.tensor([float(offset[0]), float(offset[1])], dtype=torch.float32)
    return CurveSet(
        [p.detach().cpu().float() + off for p in cset.ctrl_pts],
        list(cset.classes),
        cset.samples_per_segment,
    )


def _shrink_curve(pts: Tensor, factor: float) -> Tensor:
    p = pts.detach().cpu().float()
    ctr = p.mean(dim=0, keepdim=True)
    return ctr + (p - ctr) * float(factor)


def _working_grid_params(cfg, H: int, W: int):
    from imaging.aerial import working_stride

    mo = cfg.cpw.mo
    wp = float(getattr(mo, "working_pixel_nm", 4.0) or 4.0)
    stride = int(working_stride(H, W, mo.pixel_size_nm, wp))
    return stride, H // stride, W // stride, mo.pixel_size_nm * stride


def _simulate_resists(
    cset: CurveSet,
    target_shape: Tuple[int, int],
    cfg,
    s0,
    s2,
    conditions: Sequence[Tuple[float, float]],
    device: torch.device,
) -> List[np.ndarray]:
    from imaging.aerial import compute_aerial_image, compute_intensity
    from imaging.resist import sigmoid_threshold
    from mo.B_spline_mo.bspline import ClosedCubicBSpline
    from mo.B_spline_mo.polygon_ft import mask_spectrum_from_curves

    mo = cfg.cpw.mo
    H, W = int(target_shape[0]), int(target_shape[1])
    stride, h, w, ps = _working_grid_params(cfg, H, W)
    curves = [
        ClosedCubicBSpline(p.detach().to(device).float())
        for p in cset.ctrl_pts
    ]
    if not curves:
        return [np.zeros((h, w), dtype=np.float32) for _ in conditions]
    spec = mask_spectrum_from_curves(
        curves, h, w, ps, mo.wavelength_nm, mo.na, mo.freq_margin,
        mo.polygon_samples_per_segment,
    )
    I0 = compute_intensity(spec, s0, ps, mo.wavelength_nm, mo.na)
    I2 = compute_intensity(spec, s2, ps, mo.wavelength_nm, mo.na)
    out = []
    for dose, z in conditions:
        aerial = compute_aerial_image(I0, I2, float(dose), float(z))
        resist = sigmoid_threshold(
            aerial, float(mo.resist_threshold), float(mo.resist_resist_steepness)
            if hasattr(mo, "resist_resist_steepness") else float(mo.resist_steepness),
        )
        out.append(resist.detach().cpu().numpy().astype(np.float32))
    return out


def _sraf_geometry(
    cset: CurveSet, areas: Optional[Sequence[float]] = None,
    target_area: float = 1.0,
) -> Tuple[float, float, int]:
    if areas is None:
        areas = _curve_areas(cset)
    sa = [a for a, c in zip(areas, cset.classes) if int(c) == SRAF]
    return (
        float(sum(sa) / max(target_area, 1.0)),
        float(max(sa) / max(target_area, 1.0)) if sa else 0.0,
        len(sa),
    )


def _sanitize_one(
    cset_crop: CurveSet,
    target_full: Tensor,
    offset: Tuple[float, float],
    cfg,
    s0,
    s2,
    device: torch.device,
    conditions: Sequence[Tuple[float, float]],
) -> Tuple[CurveSet, Dict]:
    m = cfg.model
    H, W = int(target_full.shape[0]), int(target_full.shape[1])
    target_np = target_full.detach().cpu().numpy() > 0.5
    target_area = max(float(target_np.sum()), 1.0)
    cset_full = _shift_cset(cset_crop, offset)
    areas = _curve_areas(cset_full)
    before_ratio, before_max, before_n = _sraf_geometry(
        cset_full, areas, target_area,
    )

    keep = []
    for k, (cls, area) in enumerate(zip(cset_full.classes, areas)):
        if int(cls) == MAIN:
            keep.append(k)
        elif area <= float(m.sraf_guard_component_cap) * target_area:
            keep.append(k)
    cap = float(m.sraf_guard_area_cap) * target_area
    while True:
        sraf_k = [k for k in keep if int(cset_full.classes[k]) == SRAF]
        total = sum(areas[k] for k in sraf_k)
        if total <= cap or not sraf_k:
            break
        worst = max(sraf_k, key=lambda k: areas[k])
        keep.remove(worst)
    min_area = float(m.sraf_guard_min_area_ratio) * target_area
    keep = [
        k for k in keep
        if int(cset_full.classes[k]) == MAIN
        or _curve_area(cset_full.ctrl_pts[k]) >= min_area
    ]
    pts = [cset_full.ctrl_pts[k].detach().cpu().float().clone() for k in keep]
    classes = [int(cset_full.classes[k]) for k in keep]
    cur = CurveSet(pts, classes, cset_full.samples_per_segment)
    areas = _curve_areas(cur)

    stride, Hg, Wg, ps = _working_grid_params(cfg, H, W)
    t_u8 = target_np.astype(np.uint8) * 255
    target_coarse = cv2.resize(
        t_u8, (Wg, Hg), interpolation=cv2.INTER_AREA,
    ) > 127
    target_area_c = max(float(target_coarse.sum()), 1.0)
    r_dil_c = max(1, int(round(float(m.sraf_guard_print_dilate_nm) / ps)))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * r_dil_c + 1, 2 * r_dil_c + 1),
    )
    outside = ~cv2.dilate(target_coarse.astype(np.uint8), kernel).astype(bool)
    margin = float(m.sraf_guard_print_margin)
    near_r = max(1, int(round(float(getattr(m, "sraf_guard_near_nm", 8.0)) / ps)))
    near_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * near_r + 1, 2 * near_r + 1),
    )

    nom_idx = 0
    for j, (d, z) in enumerate(conditions):
        if abs(float(d) - 1.0) < 1e-9 and abs(float(z)) < 1e-9:
            nom_idx = j
            break

    rounds_done = 0
    for rnd in range(max(0, int(m.sraf_guard_rounds))):
        sraf_k = [k for k in range(cur.n_curves) if int(cur.classes[k]) == SRAF]
        if not sraf_k:
            break
        resists = _simulate_resists(
            cur, (H, W), cfg, s0, s2, conditions, device,
        )
        printed = np.zeros((Hg, Wg), dtype=bool)
        for R in resists:
            printed |= (R > margin) & outside
        if not printed.any():
            break
        rounds_done += 1
        flagged = []
        footprints = {}
        for k in sraf_k:
            fp = _rasterize_curves(cur, Hg, Wg, keep=[k], coord_scale=ps)
            footprints[k] = fp
            if not fp.any():
                flagged.append(k)
                continue
            peak = max(float(R[fp].max()) for R in resists)
            near = cv2.dilate(fp.astype(np.uint8), near_k).astype(bool)
            hit = int((printed & near).sum())
            if peak > margin or hit > 0:
                flagged.append(k)
        if not flagged:
            break
        flagged_set = set(flagged)
        new_pts, new_classes = [], []
        for k in range(cur.n_curves):
            if k not in flagged_set:
                new_pts.append(cur.ctrl_pts[k])
                new_classes.append(cur.classes[k])
                continue
            fp = footprints.get(k)
            if fp is not None and not fp.any():
                continue
            shrunk = _shrink_curve(cur.ctrl_pts[k], m.sraf_guard_shrink_factor)
            if _curve_area(shrunk) >= min_area:
                new_pts.append(shrunk)
                new_classes.append(SRAF)
        cur = CurveSet(new_pts, new_classes, cur.samples_per_segment)
        areas = _curve_areas(cur)

    resists_final = _simulate_resists(
        cur, (H, W), cfg, s0, s2, [conditions[nom_idx]], device,
    )
    r_nom = resists_final[0]
    printed_final = ((r_nom > margin) & outside)
    sraf_fp_final = _rasterize_curves(
        cur, Hg, Wg,
        keep=[k for k in range(cur.n_curves) if int(cur.classes[k]) == SRAF],
        coord_scale=ps,
    )
    sraf_printed_final = (
        float((printed_final & sraf_fp_final).sum())
        / max(1, int(sraf_fp_final.sum()))
        if sraf_fp_final.any() else 0.0
    )
    after_ratio, after_max, after_n = _sraf_geometry(cur, areas, target_area)

    off = torch.tensor([float(offset[0]), float(offset[1])], dtype=torch.float32)
    out_cs = CurveSet(
        [p.detach().cpu().float() - off for p in cur.ctrl_pts],
        list(cur.classes),
        cur.samples_per_segment,
    )
    report = {
        "sraf_curves_before": int(before_n),
        "sraf_curves_after": int(after_n),
        "sraf_area_ratio_before": round(float(before_ratio), 5),
        "sraf_area_ratio_after": round(float(after_ratio), 5),
        "sraf_max_component_ratio_before": round(float(before_max), 5),
        "sraf_max_component_ratio_after": round(float(after_max), 5),
        "printed_outside_target_ratio_nominal": round(
            float(printed_final.sum()) / target_area_c, 6,
        ),
        "sraf_printed_fraction_nominal": round(float(sraf_printed_final), 6),
        "rounds": int(rounds_done),
    }
    return out_cs, report


@torch.no_grad()
def sanitize_sraf_curves(
    cs_list: Sequence[CurveSet],
    targets_full: Sequence[Tensor],
    offsets: Sequence[Tuple[float, float]],
    cfg,
    s0,
    s2,
    device: torch.device,
    conditions: Optional[Sequence[Tuple[float, float]]] = None,
) -> Tuple[List[CurveSet], List[Dict]]:
    if not bool(getattr(cfg.model, "sraf_guard_enabled", False)):
        return list(cs_list), []
    conds = list(conditions or getattr(cfg.model, "sraf_guard_conditions"))
    out, reports = [], []
    for cs, target, off in zip(cs_list, targets_full, offsets):
        c2, rep = _sanitize_one(
            cs, target, (float(off[0]), float(off[1])), cfg, s0, s2, device, conds,
        )
        out.append(c2)
        reports.append(rep)
    return out, reports


def clean_recovery_extra_curves(cs_list, fulls, offsets, cfg, s0, s2, device):
    import torch.nn.functional as F

    conds = list(cfg.model.sraf_guard_conditions)
    outs = []
    for cset, full, off in zip(cs_list, fulls, offsets):
        H, W = int(full.shape[0]), int(full.shape[1])
        off_t = torch.tensor([float(off[0]), float(off[1])], dtype=torch.float32)
        pts_c = [p.detach().cpu().float().reshape(-1, 2) for p in cset.ctrl_pts]
        cfull = CurveSet(
            [p + off_t for p in pts_c], list(cset.classes),
            cset.samples_per_segment,
        )
        resists = _simulate_resists(cfull, (H, W), cfg, s0, s2, conds, device)
        stride, Hg, Wg, ps = _working_grid_params(cfg, H, W)
        target_np = full.detach().cpu().numpy() > 0.5
        tc = cv2.resize(
            target_np.astype(np.uint8) * 255, (Wg, Hg),
            interpolation=cv2.INTER_AREA,
        ) > 127
        r_dil = max(1, int(round(float(cfg.model.sraf_guard_print_dilate_nm) / ps)))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * r_dil + 1, 2 * r_dil + 1))
        outside = ~cv2.dilate(tc.astype(np.uint8), kernel).astype(bool)
        if not pts_c:
            outs.append(torch.zeros(0, len(conds) + 2))
            continue
        pts = torch.cat([p + off_t for p in pts_c], dim=0)
        gx = 2.0 * (pts[:, 0] / ps) / (Wg - 1) - 1.0
        gy = 2.0 * (pts[:, 1] / ps) / (Hg - 1) - 1.0
        grid = torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2).to(device).float()
        vals = []
        for R in resists:
            f = torch.from_numpy(np.asarray(R, dtype=np.float32)).to(device)[None, None]
            vals.append(F.grid_sample(
                f, grid, mode="bilinear", padding_mode="border", align_corners=True,
            ).reshape(-1))
        f = torch.from_numpy(outside.astype(np.float32)).to(device)[None, None]
        vals.append(F.grid_sample(
            f, grid, mode="nearest", padding_mode="border", align_corners=True,
        ).reshape(-1))
        st = torch.stack(vals, dim=1)
        mx = st[:, :len(conds)].max(dim=1).values.unsqueeze(1)
        outs.append(torch.cat([st, mx], dim=1).detach().cpu().float())
    return outs


def curve_peak_guard_features(cs_list, targets_full, offsets, cfg, s0, s2, device):
    conds = list(cfg.model.sraf_guard_conditions)
    margin = float(cfg.model.sraf_guard_print_margin)
    dil_nm = float(getattr(cfg.model, "sraf_guard_print_dilate_nm", 10.0))
    outs = []
    for cset, full, off in zip(cs_list, targets_full, offsets):
        H, W = int(full.shape[0]), int(full.shape[1])
        off_t = torch.tensor([float(off[0]), float(off[1])], dtype=torch.float32)
        npts = sum(p.reshape(-1, 2).shape[0] for p in cset.ctrl_pts)
        extra = torch.zeros(npts, 9)
        if npts == 0:
            outs.append(extra)
            continue
        cfull = CurveSet(
            [p.detach().cpu().float().reshape(-1, 2) + off_t for p in cset.ctrl_pts],
            list(cset.classes), cset.samples_per_segment,
        )
        resists = _simulate_resists(cfull, (H, W), cfg, s0, s2, conds, device)
        stride, Hg, Wg, ps = _working_grid_params(cfg, H, W)
        target_np = full.detach().cpu().numpy() > 0.5
        tc = cv2.resize(target_np.astype(np.uint8) * 255, (Wg, Hg),
                        interpolation=cv2.INTER_AREA) > 127
        r_dil = max(1, int(round(dil_nm / ps)))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_dil + 1, 2 * r_dil + 1))
        outside = ~cv2.dilate(tc.astype(np.uint8), ker).astype(bool)
        pos = 0
        for k, p in enumerate(cfull.ctrl_pts):
            n = p.reshape(-1, 2).shape[0]
            fp = _rasterize_curves(cfull, Hg, Wg, keep=[k], coord_scale=ps)
            if fp.any():
                peaks = [float(R[fp].max()) for R in resists]
                pf = [float(((R > margin) & outside & fp).sum()) / float(fp.sum())
                      for R in resists]
                extra[pos:pos + n] = torch.tensor(
                    peaks + [max(peaks), max(pf)], dtype=torch.float32)
            pos += n
        outs.append(extra)
    return outs
