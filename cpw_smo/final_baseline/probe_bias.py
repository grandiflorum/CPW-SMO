from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from cpw_smo.baseline import protocol
from cpw_smo.baseline.evaluate import grade_group
from cpw_smo.baseline.payload import load_solution

from . import common
from .experiment import cached_socs


def curve_normals(ctrl: torch.Tensor) -> torch.Tensor:
    P = ctrl.detach().float().cpu()
    tang = torch.roll(P, -1, 0) - torch.roll(P, 1, 0)
    tang = tang / tang.norm(dim=1, keepdim=True).clamp(min=1e-9)
    n = torch.stack([-tang[:, 1], tang[:, 0]], dim=1)

    def area(poly):
        x, y = poly[:, 0], poly[:, 1]
        return 0.5 * float((x * y.roll(-1) - y * x.roll(-1)).sum())

    a0 = area(P)
    a1 = area(P + 0.1 * n)
    if a1 < a0:
        n = -n
    return n


def offset_curve_set(cs, bias_nm: float):
    from cpw_smo.generative_cpw_smo.curves import CurveSet

    pts = []
    for p in cs.ctrl_pts:
        n = curve_normals(p)
        pts.append(p.detach().float().cpu() + float(bias_nm) * n)
    return CurveSet(pts, list(cs.classes), cs.samples_per_segment)



def offset_curve_set_exact(cs, bias_nm: float):
    from cpw_smo.generative_cpw_smo.curves import CurveSet
    from mo.B_spline_mo.bspline import ClosedCubicBSpline
    from mo.B_spline_mo.initialization import fit_closed_bspline

    pts = []
    for p in cs.ctrl_pts:
        P = p.detach().float().cpu()
        n_ctrl = P.shape[0]
        poly = ClosedCubicBSpline(P).sample_polygon(12)
        nxt = torch.roll(poly, -1, 0)
        prv = torch.roll(poly, 1, 0)
        tang = nxt - prv
        tang = tang / tang.norm(dim=1, keepdim=True).clamp(min=1e-9)
        n = torch.stack([-tang[:, 1], tang[:, 0]], dim=1)

        def area(q):
            return 0.5 * float((q[:, 0] * torch.roll(q[:, 1], -1)
                                - q[:, 1] * torch.roll(q[:, 0], -1)).sum())

        if area(poly + 0.1 * n) < area(poly):
            n = -n
        new_poly = poly + float(bias_nm) * n
        new_ctrl = fit_closed_bspline(new_poly, n_ctrl, n_samples=200)
        pts.append(new_ctrl)
    return CurveSet(pts, list(cs.classes), cs.samples_per_segment)


def smooth_curve_set(cs, strength: float):
    from cpw_smo.generative_cpw_smo.curves import CurveSet

    pts = []
    for p in cs.ctrl_pts:
        P = p.detach().float().cpu()
        lap = 0.5 * (torch.roll(P, 1, 0) + torch.roll(P, -1, 0))
        pts.append((1.0 - strength) * P + strength * lap)
    return CurveSet(pts, list(cs.classes), cs.samples_per_segment)


def evaluate_curves(targets, names, curve_sets, source, cfg, device, out_dir, socs):
    t0 = time.time()
    metrics = grade_group(targets, names, curve_sets, "curves", source, cfg,
                          device, socs=socs)
    t_cpw = time.time() - t0
    from cpw_smo.baseline.evaluate import curve_jobs
    from metrics.epe.epe_metrics import evaluate_group
    jobs = curve_jobs(targets, names, curve_sets, cfg, device)
    tmp = os.path.join(out_dir, "_probe_resist")
    os.makedirs(tmp, exist_ok=True)
    rpaths = []
    t1 = time.time()
    for name, job in zip(names, jobs):
        resist = common.nominal_resist_curves(job, cfg, socs[0], socs[1])
        arr = np.clip(np.rint(resist.detach().cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
        import cv2
        rp = os.path.join(tmp, name + ".png")
        cv2.imwrite(rp, arr)
        rpaths.append(rp)
    t_res = time.time() - t1
    tps = protocol.group_paths(out_dir_group) if False else None
    return metrics, rpaths, t_cpw, t_res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["neumann", "pamoo", "nsga"], required=True)
    ap.add_argument("--group", default="ICCAD-M")
    ap.add_argument("--solution_dir", required=True)
    ap.add_argument("--cache_out_dir", required=True)
    ap.add_argument("--biases", default="0,-1,1,-2,2")
    ap.add_argument("--smooth", default="0")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = common.final_config()
    device = torch.device(f"cuda:{args.gpu}")
    sol = load_solution(args.solution_dir)
    source = sol.source.to(device)
    os.makedirs(args.cache_out_dir, exist_ok=True)
    socs = cached_socs(cfg, source, device,
                       os.path.join(args.cache_out_dir, "..", "socs_cache"))
    paths = protocol.group_paths(args.group)
    targets, names = protocol.load_group_targets(paths, device)
    from metrics.epe.epe_metrics import evaluate_group

    tps = paths
    for b_str in args.biases.split(","):
        b = float(b_str)
        smoothed = [smooth_curve_set(sol.masks[n], float(args.smooth)) for n in names]
        cs = [offset_curve_set(s, b) for s in smoothed]
        t0 = time.time()
        metrics = grade_group(targets, names, cs, "curves", source, cfg, device, socs=socs)
        t_cpw = time.time() - t0
        from cpw_smo.baseline.evaluate import curve_jobs
        jobs = curve_jobs(targets, names, cs, cfg, device)
        tmp = os.path.join(args.cache_out_dir, "resist")
        os.makedirs(tmp, exist_ok=True)
        rpaths = []
        t1 = time.time()
        for name, job in zip(names, jobs):
            resist = common.nominal_resist_curves(job, cfg, socs[0], socs[1])
            arr = np.clip(np.rint(resist.detach().cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
            import cv2
            rp = os.path.join(tmp, name + ".png")
            cv2.imwrite(rp, arr)
            rpaths.append(rp)
        t_res = time.time() - t1
        epe = evaluate_group(tps, rpaths)
        print(f"bias={b:+.2f} smooth={args.smooth} CPW={metrics['common_window_mean']['n_pass']} "
              f"epw={epe['EPE_mean_worst']:.3f} esw={epe['EPE_std_worst']:.3f} "
              f"epn={epe['EPE_mean_norm']:.3f} esn={epe['EPE_std_norm']:.3f} "
              f"t_cpw={t_cpw:.1f}s t_res={t_res:.1f}s", flush=True)


if __name__ == "__main__":
    main()
