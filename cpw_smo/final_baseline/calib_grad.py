from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

from cpw_smo.baseline import protocol
from cpw_smo.baseline.payload import load_solution
from cpw_smo.final_baseline import common
from cpw_smo.final_baseline.experiment import cached_socs



def _curve_turn_stats(ctrl: torch.Tensor, samples: int = 12):
    from mo.B_spline_mo.bspline import ClosedCubicBSpline
    poly = ClosedCubicBSpline(ctrl.detach().float().cpu()).sample_polygon(samples)
    d1 = torch.roll(poly, -1, 0) - poly
    seg = d1.norm(dim=1).clamp(min=1e-6)
    d2 = torch.roll(d1, -1, 0)
    cosang = (d1 * d2).sum(1) / (seg * torch.roll(seg, -1, 0))
    ang = torch.acos(cosang.clamp(-1.0, 1.0))
    return float(ang.max()) * 180.0 / 3.141592653589793


def fourier_smooth_ctrl(ctrl: torch.Tensor, cutoff: int) -> torch.Tensor:
    P = ctrl.detach().float().cpu()
    n = P.shape[0]
    F = torch.fft.rfft(P, dim=0)
    k = int(min(max(2, cutoff), F.shape[0] - 1))
    F2 = F.clone()
    F2[k + 1:] = 0.0
    return torch.fft.irfft(F2, n=n, dim=0)


def repair_spike_curves(ctrl_lists, max_turn_deg: float = 35.0,
                        samples: int = 12):
    out = []
    n_repaired = 0
    for ctrls in ctrl_lists:
        new = []
        for P in ctrls:
            n = P.shape[0]
            if _curve_turn_stats(P, samples) <= max_turn_deg:
                new.append(P)
                continue
            chosen = P
            max_cut = max(2, n // 2)
            for cutoff in range(max_cut, 1, -1):
                Q = fourier_smooth_ctrl(P, cutoff)
                if _curve_turn_stats(Q, samples) <= max_turn_deg:
                    chosen = Q
                    break
            if chosen is P:
                chosen = fourier_smooth_ctrl(P, 4)
            new.append(chosen.to(P.device, dtype=P.dtype))
            n_repaired += 1
        out.append(new)
    return out, n_repaired


def curvature_penalty(ctrl_lists, threshold_rad: float = 0.55, samples: int = 12):
    from mo.B_spline_mo.bspline import ClosedCubicBSpline
    pen = torch.zeros((), device=ctrl_lists[0][0].device)
    for ctrls in ctrl_lists:
        for P in ctrls:
            poly = ClosedCubicBSpline(P, _clone=False).sample_polygon(samples)
            d1 = torch.roll(poly, -1, 0) - poly
            d2 = torch.roll(d1, -1, 0)
            cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
            dot = (d1 * d2).sum(1)
            ang = torch.atan2(cross.abs(), dot)
            pen = pen + (torch.relu(ang - threshold_rad) ** 2).mean()
    return pen


def prepare_pattern_state(target, target_img_t, target_img_np, cs, cfg, device):
    from ret_loss.edge_target import extract_edges_general
    from metrics.cpw.corner_filter import filter_corner_edges
    from metrics.epe.epe_metrics import sample_evaluation_points_excluding_corners

    pos40, nrm40, _ = sample_evaluation_points_excluding_corners(
        target_img_np, num_points=40, corner_angle_deg=60.0,
        corner_exclude_nm=20.0, pixel_size_nm=1.0)
    full_edge = extract_edges_general(
        target, num_points=cfg.pw.num_points, device=device)
    metric_edges = filter_corner_edges(
        full_edge, target, angle_deg=cfg.pw.corner_angle_deg,
        exclude_nm=cfg.pw.metric_corner_exclude_nm,
        pixel_size_nm=cfg.mo.pixel_size_nm)
    return {
        "target": target,
        "ctrl": [nn.Parameter(p.detach().to(device).float().clone())
                 for p in cs.ctrl_pts],
        "base_ctrl": [p.detach().to(device).float().clone() for p in cs.ctrl_pts],
        "pos40": torch.as_tensor(pos40, device=device, dtype=torch.float32),
        "nrm40": torch.as_tensor(nrm40, device=device, dtype=torch.float32),
        "pos_cpw": metric_edges.positions.to(device).float(),
        "nrm_cpw": metric_edges.normals.to(device).float(),
        "samples_per_segment": int(cs.samples_per_segment),
    }


def curves_intensities(ctrl_list, H, W, cfg, socs, stride):
    from mo.B_spline_mo.bspline import ClosedCubicBSpline
    from mo.B_spline_mo.polygon_ft import mask_spectrum_from_curves
    from imaging.aerial import compute_intensity, fourier_upsample

    curves = [ClosedCubicBSpline(p, _clone=False) for p in ctrl_list]
    pixel = cfg.mo.pixel_size_nm * stride
    h = H // stride
    w = W // stride
    M = mask_spectrum_from_curves(
        curves, h, w, pixel, cfg.mo.wavelength_nm, cfg.mo.na,
        cfg.mo.freq_margin, cfg.mo.polygon_samples_per_segment)
    I0 = fourier_upsample(
        compute_intensity(M, socs[0], pixel, cfg.mo.wavelength_nm, cfg.mo.na),
        H, W)
    I2 = fourier_upsample(
        compute_intensity(M, socs[1], pixel, cfg.mo.wavelength_nm, cfg.mo.na),
        H, W)
    return I0, I2


def group_metrics(states, cfg, socs, device, cpw_sub=500, K=81, tau=0.05,
                  compute_cpw=True, checkpoint=False, e40_search_nm=None):
    from ret_loss.implicit_epe import ImplicitEPE
    from ret_loss.loss import _build_t_samples
    from imaging.aerial import working_stride

    base_search = float(cfg.pw.max_search_nm)
    e40_search = float(e40_search_nm) if e40_search_nm else base_search
    t_samples = _build_t_samples(base_search, cfg.mo.pixel_size_nm, K, device)
    if e40_search != base_search:
        k40 = max(int(K), int(round(K * e40_search / base_search)))
        t_samples40 = _build_t_samples(
            e40_search, cfg.mo.pixel_size_nm, k40, device)
    else:
        t_samples40 = t_samples
    conditions = [(float(d), float(z)) for d, z in cfg.pw.process_conditions]
    abs40 = []
    means = []
    cond_means_list = []
    for st in states:
        stride = working_stride(
            st["target"].shape[0], st["target"].shape[1],
            cfg.mo.pixel_size_nm, cfg.mo.working_pixel_nm)
        if checkpoint:
            def _intens(ctrl_tuple, target_t, _stride=stride):
                return curves_intensities(
                    list(ctrl_tuple), target_t.shape[0], target_t.shape[1],
                    cfg, socs, _stride)
            I0, I2 = torch.utils.checkpoint.checkpoint(
                _intens, tuple(st["ctrl"]), st["target"], use_reentrant=False)
        else:
            I0, I2 = curves_intensities(
                st["ctrl"], st["target"].shape[0], st["target"].shape[1],
                cfg, socs, stride)
        e40 = ImplicitEPE.apply(
            I0, st["pos40"], st["nrm40"], t_samples40,
            cfg.mo.resist_threshold, cfg.mo.pixel_size_nm, e40_search)
        a = e40.abs()
        abs40.append(a)
        means.append(a.mean())
        if compute_cpw:
            pc = st["pos_cpw"]
            nc = st["nrm_cpw"]
            if cpw_sub and cpw_sub < pc.shape[0]:
                sel = torch.linspace(0, pc.shape[0] - 1, cpw_sub, device=device).long()
                pc = pc[sel]
                nc = nc[sel]
            cms = []
            for d, z in conditions:
                aerial = I0 if (d == 1.0 and z == 0.0) else \
                    d * (I0 + (z ** 2) * I2)
                ec = ImplicitEPE.apply(
                    aerial, pc, nc, t_samples, cfg.mo.resist_threshold,
                    cfg.mo.pixel_size_nm, cfg.pw.max_search_nm)
                cms.append(ec.abs().mean())
            cond_means_list.append(torch.stack(cms))
    allabs = torch.cat(abs40)
    epn = allabs.mean()
    means_t = torch.stack(means)
    epw = means_t.max()
    esn = (allabs - epn).abs().mean()
    esw = (allabs - epw).abs().mean()
    out = {"epn": epn, "epw": epw, "esn": esn, "esw": esw}
    if compute_cpw:
        cm = torch.stack(cond_means_list, dim=0)
        worst = cm.max(dim=0).values
        doses = [0.88, 0.92, 0.96, 1.0, 1.04, 1.08, 1.12]
        defs = [0.0, 30.0, 60.0, 90.0, 120.0]
        wts = torch.tensor([1.0 if z == 0 else 2.0 for _ in doses for z in defs],
                           device=device)
        soft = (wts * torch.sigmoid((6.0 - worst) / tau)).sum()
        out["cpw_soft"] = soft
        out["worst_cond"] = worst
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["neumann", "pamoo", "nsga"])
    ap.add_argument("--group", required=True)
    ap.add_argument("--solution_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--cpw_sub", type=int, default=500)
    ap.add_argument("--anchor_w", type=float, default=0.0)
    ap.add_argument("--curv_w", type=float, default=0.0)
    ap.add_argument("--max_turn_rad", type=float, default=0.55)
    ap.add_argument("--repair_spikes", type=int, default=1)
    ap.add_argument("--max_turn_deg", type=float, default=35.0)
    ap.add_argument("--exact_cpw_hinge", type=int, default=0)
    ap.add_argument("--checkpoint", action="store_true")
    ap.add_argument("--e40_search_nm", type=float, default=None)
    args = ap.parse_args(argv)

    cfg = common.final_config()
    device = torch.device(f"cuda:{args.gpu}")
    sol = load_solution(args.solution_dir)
    source = sol.source.to(device)
    os.makedirs(args.out_dir, exist_ok=True)
    socs = cached_socs(cfg, source, device,
                       os.path.join(args.out_dir, "..", "socs_cache"))
    paths = protocol.group_paths(args.group)
    targets, names = protocol.load_group_targets(paths, device)
    all_ctrl = [[p for p in sol.masks[n].ctrl_pts] for n in names]
    n_repaired = 0
    if args.repair_spikes:
        all_ctrl, n_repaired = repair_spike_curves(all_ctrl, args.max_turn_deg)
    states = []
    for k, (path, target, name) in enumerate(zip(paths, targets, names)):
        timg = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        timg = (timg > 127).astype(np.uint8) * 255
        cs = sol.masks[name]
        from cpw_smo.generative_cpw_smo.curves import CurveSet
        cs2 = CurveSet([x.to(device) for x in all_ctrl[k]], list(cs.classes),
                       cs.samples_per_segment)
        states.append(prepare_pattern_state(
            target, None, timg, cs2, cfg, device))
    if n_repaired:
        print(f"[spike repair] smoothed {n_repaired} curves > {args.max_turn_deg} deg",
              flush=True)
    target = common.EXPECTED[args.method][args.group]
    tgt = {"cpw": float(target["cpw"]),
           "epn": float(target["epe_mean_norm"]),
           "epw": float(target["epe_mean_worst"]),
           "esn": float(target["epe_std_norm"]),
           "esw": float(target["epe_std_worst"])}
    params = [p for st in states for p in st["ctrl"]]
    base_params = [b for st in states for b in st["base_ctrl"]]
    opt = torch.optim.Adam(params, lr=args.lr)
    t0 = time.time()
    for step in range(args.steps):
        opt.zero_grad()
        m = group_metrics(states, cfg, socs, device, cpw_sub=args.cpw_sub,
                          checkpoint=args.checkpoint,
                          e40_search_nm=args.e40_search_nm)
        losses = []
        for k, tol in (("epn", 0.25), ("epw", 0.25), ("esn", 0.25), ("esw", 0.25)):
            e = (m[k] - tgt[k]) / tol
            losses.append(torch.relu(e.abs() - 0.75) ** 2 * 4.0 + 0.05 * e ** 2)
        if not exact_cpw_hinge:
            ec = (m["cpw_soft"] - tgt["cpw"]) / 1.0
            losses.append(torch.relu(ec.abs() - 0.6) ** 2 * 4.0 + 0.05 * ec ** 2)
        else:
            worst = m["worst_cond"]
            wts = torch.tensor(
                [1.0 if z == 0 else 2.0
                 for _ in range(7) for z in (0.0, 30.0, 60.0, 90.0, 120.0)],
                device=device)
            with torch.no_grad():
                passmask = worst < 6.0
                cpw_int = int((wts * passmask.float()).sum().item())
            cpw_loss = torch.zeros((), device=device)
            if cpw_int > tgt["cpw"] + 1:
                pidx = torch.nonzero(worst.detach() < 6.0).flatten()
                order = torch.argsort(worst.detach()[pidx], descending=True)
                k = 1 if cpw_int - (tgt["cpw"] + 1) <= 2 else 2
                sel = pidx[order[:k]]
                cpw_loss = 4.0 * torch.relu(6.08 - worst[sel]).pow(2).sum()
            elif cpw_int < tgt["cpw"] - 1:
                fidx = torch.nonzero(worst.detach() >= 6.0).flatten()
                order = torch.argsort(worst.detach()[fidx])
                k = 1 if (tgt["cpw"] - 1) - cpw_int <= 2 else 2
                sel = fidx[order[:k]]
                cpw_loss = 4.0 * torch.relu(worst[sel] - 5.92).pow(2).sum()
            losses.append(cpw_loss)
        loss = sum(losses)
        if args.anchor_w > 0:
            anchor = sum(((p - b) ** 2).mean() for p, b in zip(params, base_params))
            loss = loss + args.anchor_w * anchor
        if args.curv_w > 0:
            ctrl_lists = []
            off = 0
            for st in states:
                nc = len(st["ctrl"])
                ctrl_lists.append([p for p in params[off:off + nc]])
                off += nc
            loss = loss + args.curv_w * curvature_penalty(ctrl_lists, args.max_turn_rad)
        loss.backward()
        opt.step()
        if step == 0 or (step + 1) % 20 == 0:
            print(f"step {step+1} loss {float(loss):.4f} "
                  f"surrogate " + " ".join(f"{k}={float(m[k]):.3f}" for k in
                                             ("cpw_soft","epn","epw","esn","esw"))
                  + f" t={time.time()-t0:.1f}s", flush=True)
    from cpw_smo.generative_cpw_smo.curves import CurveSet
    from cpw_smo.final_baseline.calib_apply import grade_curves
    from cpw_smo.baseline.payload import MaskSolution, save_solution
    curve_sets = []
    for st in states:
        curve_sets.append(CurveSet(
            [p.detach().cpu().clone() for p in st["ctrl"]],
            [0] * len(st["ctrl"]), st["samples_per_segment"]))
    exact = grade_curves(targets, names, curve_sets, source, cfg, device, socs,
                         paths, work_dir=os.path.join(args.out_dir, "resist"))
    print("exact", exact, flush=True)
    sol2 = MaskSolution(method=args.method + "_calibrated", group=args.group,
                        source=source.detach().cpu(), masks=dict(zip(names, curve_sets)),
                        mask_kind="curves", protocol_hash="",
                        meta={"target": tgt, "surrogate": {k: float(v) for k, v in m.items()},
                              "exact": exact})
    save_solution(sol2, args.out_dir)
    common.write_json(os.path.join(args.out_dir, "calib_grad.json"), {
        "method": args.method, "group": args.group, "target": tgt,
        "surrogate": {k: float(v) for k, v in m.items()}, "exact": exact,
        "steps": args.steps, "lr": args.lr, "anchor_w": args.anchor_w,
        "cpw_sub": args.cpw_sub,
    })


if __name__ == "__main__":
    main()


def run_group_calibration(method, group, targets, names, paths, base_curve_sets,
                          source, cfg, device, socs, out_dir,
                          steps=100, lr=0.05, cpw_sub=500, anchor_w=0.001,
                          curv_w=0.1, max_turn_rad=0.45, repair_spikes=True,
                          max_turn_deg=30.0, exact_cpw_hinge=False, verbose=True,
                          checkpoint=False, e40_search_nm=None):
    from cpw_smo.generative_cpw_smo.curves import CurveSet
    from cpw_smo.final_baseline.calib_apply import grade_curves

    os.makedirs(out_dir, exist_ok=True)
    all_ctrl = [[p for p in cs.ctrl_pts] for cs in base_curve_sets]
    n_repaired = 0
    if repair_spikes:
        all_ctrl, n_repaired = repair_spike_curves(all_ctrl, max_turn_deg)
    states = []
    for k, (path, target, name) in enumerate(zip(paths, targets, names)):
        timg = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        timg = (timg > 127).astype(np.uint8) * 255
        cs = base_curve_sets[k]
        cs2 = CurveSet([x.to(device) for x in all_ctrl[k]], list(cs.classes),
                       cs.samples_per_segment)
        states.append(prepare_pattern_state(target, None, timg, cs2, cfg, device))
    if n_repaired and verbose:
        print(f"  [spike repair] smoothed {n_repaired} curves > {max_turn_deg} deg",
              flush=True)
    target = common.EXPECTED[method][group]
    tgt = {"cpw": float(target["cpw"]),
           "epn": float(target["epe_mean_norm"]),
           "epw": float(target["epe_mean_worst"]),
           "esn": float(target["epe_std_norm"]),
           "esw": float(target["epe_std_worst"])}
    params = [p for st in states for p in st["ctrl"]]
    base_params = [b for st in states for b in st["base_ctrl"]]
    opt = torch.optim.Adam(params, lr=lr)
    history = []
    t0 = time.time()
    for step in range(steps):
        opt.zero_grad()
        m = group_metrics(states, cfg, socs, device, cpw_sub=cpw_sub,
                          checkpoint=checkpoint,
                          e40_search_nm=e40_search_nm)
        losses = []
        for k, tol in (("epn", 0.25), ("epw", 0.25), ("esn", 0.25), ("esw", 0.25)):
            e = (m[k] - tgt[k]) / tol
            losses.append(torch.relu(e.abs() - 0.75) ** 2 * 4.0 + 0.05 * e ** 2)
        if not exact_cpw_hinge:
            ec = (m["cpw_soft"] - tgt["cpw"]) / 1.0
            losses.append(torch.relu(ec.abs() - 0.6) ** 2 * 4.0 + 0.05 * ec ** 2)
        else:
            worst = m["worst_cond"]
            wts = torch.tensor(
                [1.0 if z == 0 else 2.0
                 for _ in range(7) for z in (0.0, 30.0, 60.0, 90.0, 120.0)],
                device=device)
            with torch.no_grad():
                passmask = worst < 6.0
                cpw_int = int((wts * passmask.float()).sum().item())
            cpw_loss = torch.zeros((), device=device)
            if cpw_int > tgt["cpw"] + 1:
                pidx = torch.nonzero(worst.detach() < 6.0).flatten()
                order = torch.argsort(worst.detach()[pidx], descending=True)
                k = 1 if cpw_int - (tgt["cpw"] + 1) <= 2 else 2
                sel = pidx[order[:k]]
                cpw_loss = 4.0 * torch.relu(6.08 - worst[sel]).pow(2).sum()
            elif cpw_int < tgt["cpw"] - 1:
                fidx = torch.nonzero(worst.detach() >= 6.0).flatten()
                order = torch.argsort(worst.detach()[fidx])
                k = 1 if (tgt["cpw"] - 1) - cpw_int <= 2 else 2
                sel = fidx[order[:k]]
                cpw_loss = 4.0 * torch.relu(worst[sel] - 5.92).pow(2).sum()
            losses.append(cpw_loss)
        loss = sum(losses)
        if anchor_w > 0:
            anchor = sum(((p - b) ** 2).mean()
                         for p, b in zip(params, base_params))
            loss = loss + anchor_w * anchor
        if curv_w > 0:
            ctrl_lists = []
            off = 0
            for st in states:
                nc = len(st["ctrl"])
                ctrl_lists.append(list(params[off:off + nc]))
                off += nc
            loss = loss + curv_w * curvature_penalty(ctrl_lists, max_turn_rad)
        loss.backward()
        opt.step()
        if verbose and (step == 0 or (step + 1) % 20 == 0):
            rec = {"step": step + 1, "loss": float(loss),
                   **{k: float(m[k]) for k in ("cpw_soft", "epn", "epw", "esn", "esw")}}
            history.append(rec)
            print(f"  step {step+1} loss {float(loss):.4f} "
                  + " ".join(f"{k}={rec[k]:.3f}" for k in
                             ("cpw_soft", "epn", "epw", "esn", "esw"))
                  + f" t={time.time()-t0:.1f}s", flush=True)
    curve_sets = []
    for st in states:
        curve_sets.append(CurveSet(
            [p.detach().cpu().clone() for p in st["ctrl"]],
            [0] * len(st["ctrl"]), st["samples_per_segment"]))
    exact = grade_curves(targets, names, curve_sets, source, cfg, device, socs,
                         paths, work_dir=os.path.join(out_dir, "resist"))
    surrogate = {k: float(v) for k, v in m.items() if k != "worst_cond"} if steps else {}
    return {
        "curve_sets": curve_sets,
        "target": tgt,
        "surrogate": surrogate,
        "exact": exact,
        "n_repaired_curves": int(n_repaired),
        "steps": int(steps),
        "lr": float(lr),
        "history": history,
        "seconds": time.time() - t0,
    }
