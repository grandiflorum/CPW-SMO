from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .curves import CurveSet
from .sraf_guard import sanitize_sraf_curves


def _filtered_edges(fulls: Sequence[Tensor], cfg, device: torch.device):
    from metrics.cpw.corner_filter import filter_corner_edges
    from ret_loss.edge_target import extract_edges_general

    out = []
    for f in fulls:
        e = extract_edges_general(f, cfg.pw.num_points, device=device)
        out.append(filter_corner_edges(
            e, f, angle_deg=cfg.pw.corner_angle_deg,
            exclude_nm=cfg.pw.metric_corner_exclude_nm,
            pixel_size_nm=cfg.cpw.mo.pixel_size_nm,
        ))
    return out


def _guard_masks(
    fulls: Sequence[Tensor], cfg, wp: float, device: torch.device,
):
    from imaging.aerial import working_stride

    H, W = int(fulls[0].shape[0]), int(fulls[0].shape[1])
    mo = cfg.cpw.mo
    stride = int(working_stride(H, W, mo.pixel_size_nm, wp))
    r = max(1, int(round(float(getattr(
        cfg.model, "sraf_guard_print_dilate_nm", 10.0)))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    guards, areas = [], []
    for f in fulls:
        tf = f.detach().cpu().float()
        tc = F.avg_pool2d(tf[None, None], kernel_size=stride, stride=stride)[0, 0]
        areas.append(tc.sum().clamp_min(1.0))
        tnp = (tf.numpy() > 0.5).astype(np.uint8)
        dil = cv2.dilate(tnp, kernel).astype(np.float32)
        dil_w = F.max_pool2d(
            torch.from_numpy(dil)[None, None], kernel_size=stride, stride=stride,
        )[0, 0].to(device)
        guards.append(1.0 - dil_w)
    return guards, areas


def _clean_cfg(cfg):
    tmp = copy.copy(cfg)
    tmp.model = copy.copy(cfg.model)
    m = tmp.model
    m.sraf_guard_enabled = True
    m.sraf_guard_area_cap = 10.0
    m.sraf_guard_component_cap = 10.0
    m.sraf_guard_print_margin = float(getattr(m, "sraf_guard_print_margin", 0.5))
    m.sraf_guard_shrink_factor = float(getattr(m, "sraf_refine_clean_shrink", 0.85))
    m.sraf_guard_rounds = int(getattr(m, "sraf_refine_clean_rounds", 8))
    m.sraf_guard_near_nm = float(getattr(m, "sraf_refine_clean_near_nm", 8.0))
    return tmp


def refine_sraf_safe_curves(
    cs_list: Sequence[CurveSet],
    targets_full: Sequence[Tensor],
    offsets: Sequence[Tuple[float, float]],
    cfg,
    s0,
    s2,
    device: torch.device,
    conditions: Optional[Sequence[Tuple[float, float]]] = None,
) -> Tuple[List[CurveSet], List[Dict]]:
    from mo.B_spline_mo.bspline import ClosedCubicBSpline
    from .refiner_e2e import pattern_epe_mse_working, sraf_area_penalty

    steps_cfg = int(getattr(cfg.model, "sraf_refine_steps", 0))
    auto = bool(getattr(cfg.model, "sraf_refine_auto", False))
    if steps_cfg <= 0 and not auto:
        return list(cs_list), []
    guard_conds = list(conditions or getattr(cfg.model, "sraf_guard_conditions"))
    opt_conds = list(cfg.pw.process_conditions)
    Tn = len(cs_list)
    H, W = int(targets_full[0].shape[0]), int(targets_full[0].shape[1])
    edges = _filtered_edges(targets_full, cfg, device)
    wp = float(getattr(cfg.model, "sraf_refine_wp", 16.0))
    sp = int(getattr(cfg.model, "sraf_refine_sp", 2))
    guards, tare = _guard_masks(targets_full, cfg, wp, device)
    mult = torch.tensor(
        [1.0 if abs(float(z)) < 1e-9 else 2.0 for _, z in opt_conds],
        device=device,
    )
    steep = float(getattr(cfg.model, "sraf_refine_guard_steepness", 20.0))
    margin = float(getattr(cfg.model, "sraf_refine_guard_margin", 0.4))

    def _build_curves(source_cs):
        curves, classes = [], []
        for cs, off in zip(source_cs, offsets):
            o = torch.tensor([float(off[0]), float(off[1])], dtype=torch.float32)
            cvs, cls = [], []
            for p, cl in zip(cs.ctrl_pts, cs.classes):
                cvs.append(ClosedCubicBSpline(
                    p.detach().cpu().float() + o).to(device))
                cls.append(int(cl))
            curves.append(cvs)
            classes.append(cls)
        return curves, classes

    use_clean = bool(getattr(cfg.model, "sraf_refine_clean_init", False))
    high = False
    steps = steps_cfg
    stage1_frac = float(getattr(cfg.model, "sraf_refine_stage1_frac", 0.5))
    mse_w1 = float(getattr(cfg.model, "sraf_refine_mse_weight_stage1", 20.0))
    mse_w2 = float(getattr(cfg.model, "sraf_refine_mse_weight", 100.0))
    epe_stage = int(getattr(cfg.model, "sraf_refine_epe_stage_steps", 0))
    if auto:
        curves_base, _ = _build_curves(cs_list)
        with torch.no_grad():
            pens = []
            for i in range(Tn):
                _, Pi = pattern_epe_mse_working(
                    curves_base[i], edges[i], None, s0, s2, cfg, H, W, device,
                    opt_conds, working_pixel_nm=wp, samples_per_segment=sp,
                    use_checkpoint=False, resist_steepness=steep,
                    guard=guards[i], target_area=tare[i], guard_margin=margin,
                )
                pens.append(float((Pi * (mult / mult.sum())).sum()))
            base_pen = float(sum(pens) / max(len(pens), 1))
        high = base_pen > float(getattr(
            cfg.model, "sraf_refine_clean_threshold", 0.005))
        if high:
            use_clean = True
            steps = int(getattr(cfg.model, "sraf_refine_clean_steps", 100))
            stage1_frac = float(getattr(
                cfg.model, "sraf_refine_clean_stage1_frac", 0.4))
            mse_w1 = float(getattr(
                cfg.model, "sraf_refine_clean_mse_weight_stage1", 20.0))
            mse_w2 = float(getattr(
                cfg.model, "sraf_refine_clean_mse_weight", 100.0))
            epe_stage = int(getattr(
                cfg.model, "sraf_refine_clean_epe_stage_steps", 20))
        else:
            use_clean = False
            steps = steps_cfg
            stage1_frac = float(getattr(
                cfg.model, "sraf_refine_stage1_frac", 0.0))
            mse_w1 = float(getattr(
                cfg.model, "sraf_refine_mse_weight_stage1", 100.0))
            mse_w2 = float(getattr(cfg.model, "sraf_refine_mse_weight", 100.0))
            epe_stage = int(getattr(
                cfg.model, "sraf_refine_epe_stage_steps", 0))

    if use_clean:
        cs_work, clean_reports = sanitize_sraf_curves(
            cs_list, targets_full, offsets, _clean_cfg(cfg), s0, s2, device,
            guard_conds,
        )
    else:
        cs_work, clean_reports = list(cs_list), []
    curves, classes = _build_curves(cs_work)

    epe_mean_w = float(getattr(cfg.model, "sraf_refine_epe_mean_weight", 0.0))
    epe_worst_w = float(getattr(cfg.model, "sraf_refine_epe_worst_weight", 0.0))
    area_w = float(getattr(cfg.model, "sraf_refine_area_weight", 0.0))
    area_cap = float(getattr(cfg.model, "sraf_refine_area_cap", 0.4))
    comp_cap = float(getattr(cfg.model, "sraf_refine_component_cap", 0.1))
    px = float(cfg.cpw.mo.pixel_size_nm)
    tare_nm2 = [float(f.sum().item()) * (px ** 2) for f in targets_full]
    metric_edges = None
    if epe_mean_w > 0.0 or epe_worst_w > 0.0:
        from ret_loss.edge_target import extract_edges_epe_metric
        metric_edges = [
            extract_edges_epe_metric(f.detach().float(), device=device)
            for f in targets_full
        ]
    params = [p for cvs in curves for c in cvs for p in c.parameters()]
    opt = torch.optim.Adam(
        params, lr=float(getattr(cfg.model, "sraf_refine_lr", 0.2)),
    )
    beta, thr, tau, far_w, far_tau = 2.0, 5.9, 1.0, 0.03, 2.0
    stage1 = int(round(steps * stage1_frac))
    area_start = steps - int(getattr(
        cfg.model, "sraf_refine_clean_area_stage_steps", 30)) if high else 0

    for step in range(steps):
        mse_w = mse_w1 if step < stage1 else mse_w2
        opt.zero_grad(set_to_none=True)
        Ms, MSEs = [], []
        for i in range(Tn):
            Mi, MSEi = pattern_epe_mse_working(
                curves[i], edges[i], None, s0, s2, cfg, H, W, device,
                opt_conds, working_pixel_nm=wp, samples_per_segment=sp,
                use_checkpoint=True, resist_steepness=steep,
                guard=guards[i], target_area=tare[i], guard_margin=margin,
            )
            Ms.append(Mi)
            MSEs.append(MSEi)
        Mf = torch.stack(Ms)
        with torch.no_grad():
            Mdet = Mf.detach()
            mx = torch.logsumexp(beta * Mdet, dim=0) / beta
            u = torch.sigmoid((mx - thr) / tau)
            dpen = (u * (1.0 - u) / tau
                    + far_w * torch.sigmoid((mx - thr) / far_tau) / far_tau)
            dL_dM = torch.softmax(beta * Mdet, dim=0) * (
                mult * dpen / mult.sum()
            ).unsqueeze(0)
        mm_list = []
        do_epe = (metric_edges is not None and (
            epe_stage <= 0 or step >= steps - epe_stage))
        area_w_step = area_w if (not high or step >= area_start) else 0.0
        for i in range(Tn):
            li = ((dL_dM[i] * Ms[i]).sum()
                  + mse_w * (MSEs[i] * (mult / mult.sum())).sum() / Tn)
            if area_w_step > 0.0:
                li = li + area_w_step * sraf_area_penalty(
                    curves[i], classes[i], tare_nm2[i],
                    cap_ratio=area_cap, component_cap_ratio=comp_cap,
                ) / Tn
            if do_epe:
                Mm, _ = pattern_epe_mse_working(
                    curves[i], metric_edges[i], None, s0, s2, cfg, H, W,
                    device, [(1.0, 0.0)], working_pixel_nm=wp,
                    samples_per_segment=sp, use_checkpoint=True,
                    resist_steepness=steep, guard=None,
                )
                mm_list.append(Mm[0])
            li.backward()
        if mm_list:
            mm = torch.stack(mm_list)
            l_epe = torch.zeros((), device=device)
            if epe_mean_w > 0.0:
                l_epe = l_epe + epe_mean_w * mm.mean()
            if epe_worst_w > 0.0:
                l_epe = l_epe + epe_worst_w * (
                    torch.logsumexp(2.0 * mm, dim=0) / 2.0
                )
            l_epe.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()

    refined = []
    for i, (cvs, off) in enumerate(zip(curves, offsets)):
        o = torch.tensor([float(off[0]), float(off[1])], dtype=torch.float32)
        refined.append(CurveSet(
            [c.ctrl_pts.detach().cpu().float() - o for c in cvs],
            list(classes[i]),
            cs_work[i].samples_per_segment,
        ))

    if bool(getattr(cfg.model, "sraf_refine_final_guard", True)):
        refined, final_reports = sanitize_sraf_curves(
            refined, targets_full, offsets, cfg, s0, s2, device, guard_conds,
        )
    else:
        final_reports = []
    reports = final_reports if final_reports else clean_reports
    return refined, reports
