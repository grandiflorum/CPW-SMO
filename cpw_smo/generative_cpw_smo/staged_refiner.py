from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch

from .curves import CurveSet
from .sraf_guard import (
    _curve_area,
    _curve_areas,
    _rasterize_curves,
    _shift_cset,
    _simulate_resists,
    _working_grid_params,
)


def apply_aniso_print_guard(
    cs: CurveSet,
    target: torch.Tensor,
    off: Tuple[float, float],
    cfg,
    s0,
    s2,
    conds: Sequence[Tuple[float, float]],
    device: torch.device,
    *,
    rounds: int = 30,
    lo: float = 0.8,
    hi: float = 0.985,
    power: float = 0.1,
    aniso_major: float = 1.0,
    margin: float = 0.5,
) -> CurveSet:
    m = cfg.model
    H, W = int(target.shape[0]), int(target.shape[1])
    target_np = target.detach().cpu().numpy() > 0.5
    target_area = max(float(target_np.sum()), 1.0)
    cset_full = _shift_cset(cs, off)
    areas = _curve_areas(cset_full)
    keep = []
    for k, (cls, area) in enumerate(zip(cset_full.classes, areas)):
        if int(cls) == 0 or area <= float(m.sraf_guard_component_cap) * target_area:
            keep.append(k)
    cap = float(m.sraf_guard_area_cap) * target_area
    while True:
        sraf_k = [k for k in keep if int(cset_full.classes[k]) == 1]
        if sum(areas[k] for k in sraf_k) <= cap or not sraf_k:
            break
        keep.remove(max(sraf_k, key=lambda k: areas[k]))
    min_area = float(m.sraf_guard_min_area_ratio) * target_area
    keep = [k for k in keep if int(cset_full.classes[k]) == 0
            or _curve_area(cset_full.ctrl_pts[k]) >= min_area]
    cur = CurveSet(
        [cset_full.ctrl_pts[k].detach().cpu().float().clone() for k in keep],
        [int(cset_full.classes[k]) for k in keep],
    )
    stride, Hg, Wg, ps = _working_grid_params(cfg, H, W)
    t_u8 = target_np.astype(np.uint8) * 255
    target_coarse = cv2.resize(t_u8, (Wg, Hg), interpolation=cv2.INTER_AREA) > 127
    r_dil = max(1, int(round(float(m.sraf_guard_print_dilate_nm) / ps)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_dil + 1, 2 * r_dil + 1))
    outside = ~cv2.dilate(target_coarse.astype(np.uint8), kernel).astype(bool)
    margin = float(margin)
    near_r = max(1, int(round(float(getattr(m, "sraf_guard_near_nm", 8.0)) / ps)))
    near_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * near_r + 1, 2 * near_r + 1))
    for _rnd in range(int(rounds)):
        sraf_k = [k for k in range(cur.n_curves) if int(cur.classes[k]) == 1]
        if not sraf_k:
            break
        resists = _simulate_resists(cur, (H, W), cfg, s0, s2, conds, device)
        printed = np.zeros((Hg, Wg), dtype=bool)
        for R in resists:
            printed |= (R > margin) & outside
        if not printed.any():
            break
        printed_near = cv2.dilate(printed.astype(np.uint8), near_k).astype(bool)
        new_pts, new_cls = [], []
        any_change = False
        flags = {}
        for k in sraf_k:
            fp = _rasterize_curves(cur, Hg, Wg, keep=[k], coord_scale=ps)
            if not fp.any():
                flags[k] = None
                continue
            fp_out = fp & outside
            peak = max(float(R[fp_out].max()) for R in resists) if fp_out.any() else 0.0
            near = cv2.dilate(fp.astype(np.uint8), near_k).astype(bool)
            hit = int((printed & near).sum())
            if peak > margin:
                f = float(np.clip((margin / max(peak, 1e-6)) ** power, lo, hi))
                flags[k] = f
            elif hit > 0:
                flags[k] = hi
        if not flags:
            break
        any_change = True
        for k in range(cur.n_curves):
            if k not in flags:
                new_pts.append(cur.ctrl_pts[k])
                new_cls.append(int(cur.classes[k]))
                continue
            f = flags[k]
            if f is None:
                continue
            b = cur.ctrl_pts[k].detach().cpu().float().reshape(-1, 2)
            c = b.mean(0)
            rel = b - c
            cov = rel.T @ rel
            _evals, evecs = torch.linalg.eigh(cov)
            u = evecs[:, -1]
            v = evecs[:, -2]
            a = rel @ u
            bq = rel @ v
            shr = c + (aniso_major * a)[:, None] * u[None] + (f * bq)[:, None] * v[None]
            if _curve_area(shr) >= min_area:
                new_pts.append(shr)
                new_cls.append(1)
        cur = CurveSet(new_pts, new_cls)
        if not any_change:
            break
    off_t = torch.tensor([float(off[0]), float(off[1])], dtype=torch.float32)
    return CurveSet(
        [p.detach().cpu().float() - off_t for p in cur.ctrl_pts],
        list(cur.classes),
    )


def apply_cpw_heal(
    cs_list: Sequence[CurveSet],
    fulls: Sequence[torch.Tensor],
    offsets: Sequence[Tuple[float, float]],
    edges_feat,
    cfg,
    s0,
    s2,
    device: torch.device,
    *,
    beta: float = 0.1,
    min_count: int = 5,
    max_m: float = 15.0,
    thr: float = 5.8,
) -> List[CurveSet]:
    from ret_loss.edge_target import extract_edges_epe_metric
    from .point_refiner_v2 import compute_epe_matrix
    from mo.B_spline_mo.bspline import ClosedCubicBSpline

    new_cs = []
    for i, cset in enumerate(cs_list):
        H_i, W_i = int(fulls[i].shape[0]), int(fulls[i].shape[1])
        off_t = torch.tensor([float(offsets[i][0]), float(offsets[i][1])],
                             dtype=torch.float32)
        curves_full = [
            ClosedCubicBSpline(pt.detach().cpu().float().reshape(-1, 2) + off_t).to(device)
            for pt in cset.ctrl_pts
        ]
        m_edges = edges_feat[i]
        E = compute_epe_matrix(
            curves_full, H_i, W_i, m_edges.positions, m_edges.normals,
            s0, s2, cfg, device, working_pixel_nm=8.0,
        )
        M = E.abs().mean(dim=0)
        reachable = M < float(max_m)
        nfail = int(((M >= float(thr)) & reachable).sum())
        if (not bool(reachable.any())
                or float(torch.where(reachable, M, torch.zeros_like(M)).max())
                < float(thr)
                or nfail < int(min_count)):
            new_cs.append(cset)
            continue
        cstar = int(torch.argmax(torch.where(
            reachable, M, torch.full_like(M, -1.0))))
        e = E[:, cstar]
        epos = m_edges.positions.to(device).float()
        enor = m_edges.normals.to(device).float()
        ptsout = []
        for bp, cl in zip(cset.ctrl_pts, cset.classes):
            b = bp.detach().cpu().float().reshape(-1, 2)
            if int(cl) == 0:
                pfull = (b + off_t).to(device)
                dmat = torch.cdist(pfull, epos)
                w = torch.softmax(-dmat / 20.0, dim=1)
                vec = w @ (e[:, None] * enor)
                delta = -float(beta) * vec
                dn = delta.norm(dim=1, keepdim=True).clamp_min(1e-6)
                delta = delta * torch.clamp(6.0 / dn, max=1.0)
                b = b + delta.cpu()
            ptsout.append(b)
        new_cs.append(CurveSet(ptsout, list(cset.classes), cset.samples_per_segment))
    return new_cs


def apply_epe_bias(
    cs_list: Sequence[CurveSet],
    fulls: Sequence[torch.Tensor],
    offsets: Sequence[Tuple[float, float]],
    cfg,
    s0,
    s2,
    device: torch.device,
    *,
    beta: float = 0.17,
    max_step: float = 6.0,
    group_thresh: float = 1.9,
    group_beta2: float = 0.08,
) -> List[CurveSet]:
    from ret_loss.edge_target import extract_edges_epe_metric
    from .point_refiner_v2 import compute_epe_matrix
    from mo.B_spline_mo.bspline import ClosedCubicBSpline

    epe_edges = [
        extract_edges_epe_metric(fulls[i].detach().float(), device=device)
        for i in range(len(fulls))
    ]
    nom_idx = next(
        j for j, (dd, zz) in enumerate(cfg.pw.process_conditions)
        if abs(float(dd) - 1.0) < 1e-9 and abs(float(zz)) < 1e-9
    )

    def _pass(cs_in, b):
        out_cs = []
        for i, cset in enumerate(cs_in):
            H_i, W_i = int(fulls[i].shape[0]), int(fulls[i].shape[1])
            off_t = torch.tensor([float(offsets[i][0]), float(offsets[i][1])],
                                 dtype=torch.float32)
            curves_full = [
                ClosedCubicBSpline(pt.detach().cpu().float().reshape(-1, 2) + off_t).to(device)
                for pt in cset.ctrl_pts
            ]
            E = compute_epe_matrix(
                curves_full, H_i, W_i, epe_edges[i].positions, epe_edges[i].normals,
                s0, s2, cfg, device, working_pixel_nm=4.0,
            )
            e = E[:, nom_idx]
            epos = epe_edges[i].positions.to(device).float()
            enor = epe_edges[i].normals.to(device).float()
            ptsout = []
            for bp, cl in zip(cset.ctrl_pts, cset.classes):
                bpt = bp.detach().cpu().float().reshape(-1, 2)
                if int(cl) == 0:
                    pfull = (bpt + off_t).to(device)
                    dmat = torch.cdist(pfull, epos)
                    w = torch.softmax(-dmat / 20.0, dim=1)
                    vec = w @ (e[:, None] * enor)
                    delta = -float(b) * vec
                    dn = delta.norm(dim=1, keepdim=True).clamp_min(1e-6)
                    delta = delta * torch.clamp(float(max_step) / dn, max=1.0)
                    bpt = bpt + delta.cpu()
                ptsout.append(bpt)
            out_cs.append(CurveSet(ptsout, list(cset.classes), cset.samples_per_segment))
        return out_cs

    cs = _pass(cs_list, beta)
    if group_beta2 > 0:
        vals = []
        for i, cset in enumerate(cs):
            H_i, W_i = int(fulls[i].shape[0]), int(fulls[i].shape[1])
            off_t = torch.tensor([float(offsets[i][0]), float(offsets[i][1])],
                                 dtype=torch.float32)
            curves_full = [
                ClosedCubicBSpline(pt.detach().cpu().float().reshape(-1, 2) + off_t).to(device)
                for pt in cset.ctrl_pts
            ]
            E = compute_epe_matrix(
                curves_full, H_i, W_i, epe_edges[i].positions, epe_edges[i].normals,
                s0, s2, cfg, device, working_pixel_nm=4.0,
            )
            vals.append(E[:, nom_idx].abs())
        gm = float(torch.cat(vals).mean())
        if gm > float(group_thresh):
            cs = _pass(cs, group_beta2)
    return cs


def nominal_sraf_reports(
    cs_list: Sequence[CurveSet],
    fulls: Sequence[torch.Tensor],
    offsets: Sequence[Tuple[float, float]],
    cfg,
    s0,
    s2,
    device: torch.device,
) -> List[Dict]:
    from .sraf_guard import _sraf_geometry

    m = cfg.model
    margin = float(getattr(m, "sraf_guard_print_margin", 0.5))
    reports = []
    for cs, target, off in zip(cs_list, fulls, offsets):
        H, W = int(target.shape[0]), int(target.shape[1])
        target_np = target.detach().cpu().numpy() > 0.5
        target_area = max(float(target_np.sum()), 1.0)
        cfull = _shift_cset(cs, off)
        areas = _curve_areas(cfull)
        stride, Hg, Wg, ps = _working_grid_params(cfg, H, W)
        target_coarse = cv2.resize(
            target_np.astype(np.uint8) * 255, (Wg, Hg),
            interpolation=cv2.INTER_AREA,
        ) > 127
        target_area_c = max(float(target_coarse.sum()), 1.0)
        r_dil = max(1, int(round(float(m.sraf_guard_print_dilate_nm) / ps)))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * r_dil + 1, 2 * r_dil + 1))
        outside = ~cv2.dilate(
            target_coarse.astype(np.uint8), kernel).astype(bool)
        r_nom = _simulate_resists(
            cfull, (H, W), cfg, s0, s2, [(1.0, 0.0)], device)[0]
        printed = (r_nom > margin) & outside
        sraf_fp = _rasterize_curves(
            cfull, Hg, Wg,
            keep=[k for k in range(cfull.n_curves) if int(cfull.classes[k]) == 1],
            coord_scale=ps,
        )
        sraf_printed = (
            float((printed & sraf_fp).sum()) / max(1, int(sraf_fp.sum()))
            if sraf_fp.any() else 0.0
        )
        ratio, maxc, n_sraf = _sraf_geometry(cfull, areas, target_area)
        reports.append({
            "sraf_curves_before": int(n_sraf),
            "sraf_curves_after": int(n_sraf),
            "sraf_area_ratio_before": round(float(ratio), 5),
            "sraf_area_ratio_after": round(float(ratio), 5),
            "sraf_max_component_ratio_before": round(float(maxc), 5),
            "sraf_max_component_ratio_after": round(float(maxc), 5),
            "printed_outside_target_ratio_nominal": round(
                float(printed.sum()) / target_area_c, 6),
            "sraf_printed_fraction_nominal": round(float(sraf_printed), 6),
            "rounds": 0,
        })
    return reports
