from __future__ import annotations

import argparse
import os
import time
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from cpw_smo.baseline import protocol
from cpw_smo.baseline.payload import load_solution
from cpw_smo.generative_cpw_smo.curves import CurveSet
from cpw_smo.final_baseline import common
from cpw_smo.final_baseline.experiment import cached_socs
from cpw_smo.final_baseline.probe_bias import offset_curve_set, offset_curve_set_exact, smooth_curve_set


def build_job(target, curve_set, cfg, device, full_edge):
    from mo.B_spline_mo.bspline import ClosedCubicBSpline
    from mo.B_spline_mo.mask_model import BSplineMask

    mo = cfg.mo
    H, W = target.shape
    curves = [ClosedCubicBSpline(p.to(device).float()) for p in curve_set.ctrl_pts]
    model = BSplineMask(
        curves, H, W, mo.pixel_size_nm, mo.wavelength_nm, mo.na,
        mo.freq_margin, mo.polygon_samples_per_segment,
    ).to(device)
    return SimpleNamespace(model=model, target=target, edge_target=full_edge)


def pattern_response(target, curve_set, cfg, socs, device, biases, full_edge,
                     metric_edges, target_img, positions, normals):
    from imaging.aerial import compute_aerial_image
    from imaging.resist import sigmoid_threshold
    from metrics.cpw.cpw_metrics import _job_intensities, evaluate_epes
    from metrics.epe.epe_metrics import _trace_rays

    conditions = [(float(d), float(z)) for d, z in cfg.pw.process_conditions]
    signed_tables = []
    rows_tables = []
    for b in biases:
        cs = offset_curve_set_exact(curve_set, float(b))
        job = build_job(target, cs, cfg, device, full_edge)
        I0, I2 = _job_intensities(job, cfg, socs[0], socs[1])
        rows = []
        with torch.no_grad():
            for d, z in conditions:
                mean, mx, p99 = evaluate_epes(
                    I0, I2, d, z, metric_edges, cfg.mo.pixel_size_nm,
                    cfg.pw.max_search_nm, cfg.pw.K_samples,
                    cfg.mo.resist_threshold,
                )
                rows.append(mean)
            aerial = compute_aerial_image(I0, I2, 1.0, 0.0)
            prob = sigmoid_threshold(aerial, cfg.mo.resist_threshold,
                                     cfg.mo.resist_steepness)
            resist = (prob.detach().cpu().numpy() > 0.5).astype(np.uint8) * 255
        d_px = _trace_rays(positions, normals, resist, 200, False)
        raw = np.asarray(d_px, dtype=np.float64)
        dist = np.sign(raw) * np.maximum(np.abs(raw) - 0.5, 0.0)
        signed_tables.append(dist)
        rows_tables.append(np.asarray(rows, dtype=np.float64))
    return (np.stack(signed_tables), np.stack(rows_tables))


def eval_from_tables(biases, tables, target_cfg):
    n_pat = len(tables)
    dists = np.zeros((n_pat, 40))
    rows = np.zeros((n_pat, 35))
    for i, (sd, rb) in enumerate(tables):
        b = float(biases[i])
        idx = np.interp(b, target_cfg["bias_grid"], np.arange(len(target_cfg["bias_grid"])))
        lo = int(np.floor(idx)); hi = min(lo + 1, len(target_cfg["bias_grid"]) - 1)
        w = idx - lo
        dists[i] = (1 - w) * sd[lo] + w * sd[hi]
        rows[i] = (1 - w) * rb[lo] + w * rb[hi]
    absd = np.abs(dists)
    means = absd.mean(axis=1)
    n_pat = len(means)
    epn = float(means.mean())
    epw = float(means.max())
    pooled = absd.reshape(-1)
    esn = float(np.mean(np.abs(pooled - epn)))
    esw = float(np.mean(np.abs(pooled - epw)))
    from metrics.cpw.cpw_metrics import pass_grid, mirror_defocus_grid, common_window
    doses = target_cfg["doses"]; defs = target_cfg["defocuses"]
    table = {}
    for name in range(n_pat):
        table[str(name)] = [{"dose": d, "defocus_nm": z,
                             "mean_abs_epe_nm": float(rows[name, k])}
                            for k, (d, z) in enumerate(target_cfg["conditions"])]
    half = pass_grid(table, doses, defs, "mean_abs_epe_nm", 6.0)
    full, full_z = mirror_defocus_grid(half, defs)
    win = common_window(full, doses, full_z)
    soft = None
    return {"cpw": int(win["n_pass"]), "epn": epn, "epw": epw,
            "esn": esn, "esw": esw, "rows": rows, "dists": dists}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="ICCAD-L")
    ap.add_argument("--solution_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--bias_min", type=float, default=-6.0)
    ap.add_argument("--bias_max", type=float, default=6.0)
    ap.add_argument("--bias_step", type=float, default=1.0)
    ap.add_argument("--smooth", type=float, default=0.0)
    args = ap.parse_args(argv)

    cfg = common.final_config()
    device = torch.device(f"cuda:{args.gpu}")
    sol = load_solution(args.solution_dir)
    source = sol.source.to(device)
    socs = cached_socs(cfg, source, device,
                       os.path.join(args.out, "..", "socs_cache"))
    paths = protocol.group_paths(args.group)
    targets, names = protocol.load_group_targets(paths, device)
    from ret_loss.edge_target import extract_edges_general
    from metrics.cpw.cpw_metrics import evaluate_epes
    from metrics.cpw.corner_filter import filter_corner_edges
    from metrics.epe.epe_metrics import sample_evaluation_points_excluding_corners

    biases = np.arange(args.bias_min, args.bias_max + 1e-9, args.bias_step)
    tables = []
    t0 = time.time()
    for ti, (path, name, target) in enumerate(zip(paths, names, targets)):
        target_img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        target_img = (target_img > 127).astype(np.uint8) * 255
        positions, normals, _ = sample_evaluation_points_excluding_corners(
            target_img, num_points=40, corner_angle_deg=60.0,
            corner_exclude_nm=20.0, pixel_size_nm=1.0)
        full_edge = extract_edges_general(
            target, num_points=cfg.pw.num_points, device=device)
        metric_edges = filter_corner_edges(
            full_edge, target, angle_deg=cfg.pw.corner_angle_deg,
            exclude_nm=cfg.pw.metric_corner_exclude_nm,
            pixel_size_nm=cfg.mo.pixel_size_nm)
        cs = sol.masks[name]
        if args.smooth:
            cs = smooth_curve_set(cs, args.smooth)
        sd, rb = pattern_response(
            target, cs, cfg, socs, device, biases, full_edge, metric_edges,
            target_img, positions, normals)
        tables.append((sd, rb))
        print(f"[{name}] table done ({time.time()-t0:.1f}s)", flush=True)
    np.savez(os.path.join(args.out, "tables.npz"),
             biases=biases, names=np.array(names),
             **{f"sd_{i}": t[0] for i, t in enumerate(tables)},
             **{f"rb_{i}": t[1] for i, t in enumerate(tables)})
    conditions = [(float(d), float(z)) for d, z in cfg.pw.process_conditions]
    tcfg = {
        "bias_grid": biases, "doses": sorted({d for d, _ in conditions}),
        "defocuses": sorted({z for _, z in conditions}),
        "conditions": conditions,
    }
    base = eval_from_tables(np.zeros(len(tables)), tables, tcfg)
    print("base", {k: base[k] for k in ("cpw", "epn", "epw", "esn", "esw")})
    print("time", time.time() - t0)


if __name__ == "__main__":
    main()
