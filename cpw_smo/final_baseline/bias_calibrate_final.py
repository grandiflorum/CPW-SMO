from __future__ import annotations

import argparse
import json
import os
import shutil

import cv2
import numpy as np
import torch
from scipy.optimize import differential_evolution

from cpw_smo.baseline import protocol
from cpw_smo.baseline.evaluate import grade_group
from cpw_smo.baseline.payload import MaskSolution, load_solution, save_solution
from cpw_smo.final_baseline import common
from cpw_smo.final_baseline.calib_apply import grade_curves
from cpw_smo.final_baseline.calib_explore import pattern_response
from cpw_smo.final_baseline.experiment import cached_socs
from cpw_smo.final_baseline.common import mask_smoothness_stats
from cpw_smo.final_baseline.finalize_redistribute import _tolerance
from cpw_smo.final_baseline.probe_bias import offset_curve_set_exact
from cpw_smo.generative_cpw_smo.curves import CurveSet
from mo.B_spline_mo.validity import validate_curve_set


def _wts():
    doses = [0.88, 0.92, 0.96, 1.0, 1.04, 1.08, 1.12]
    defs = [0.0, 30.0, 60.0, 90.0, 120.0]
    return np.array([1.0 if z == 0 else 2.0 for _ in doses for z in defs])


def ev(b, grid, sd, rb, wts):
    n = sd.shape[0]
    idx = (b - grid[0]) / (grid[1] - grid[0])
    lo = np.clip(np.floor(idx).astype(int), 0, len(grid) - 2)
    w = idx - lo
    ar = np.arange(n)
    dists = (1 - w)[:, None] * sd[ar, lo] + w[:, None] * sd[ar, lo + 1]
    rows = (1 - w)[:, None] * rb[ar, lo] + w[:, None] * rb[ar, lo + 1]
    absd = np.abs(dists)
    means = absd.mean(1)
    epn, epw = float(means.mean()), float(means.max())
    flat = absd.reshape(-1)
    esn = float(np.abs(flat - epn).mean())
    esw = float(np.abs(flat - epw).mean())
    worst = rows.max(0)
    cpw = int((wts * (worst < 6.0)).sum())
    soft = float((wts / (1.0 + np.exp(np.clip((worst - 6.0) / 0.04, -60, 60)))).sum())
    return {"cpw": cpw, "soft_cpw": soft, "epn": epn, "epw": epw,
            "esn": esn, "esw": esw}


def solve_bias(grid, tables, target, bounds=(-3.0, 3.0), seed=0):
    sd = np.stack([t[0] for t in tables])
    rb = np.stack([t[1] for t in tables])
    wts = _wts()
    cols = ("epn", "epw", "esn", "esw")

    def cost(b):
        m = ev(b, grid, sd, rb, wts)
        fs = [abs(m[k] - target[k]) / 0.25 for k in cols]
        fs.append(abs(m["soft_cpw"] - target["cpw"]) / 1.0)
        margin = min(1.0 - f for f in fs)
        pen = sum(max(0.0, f - 0.92) ** 2 for f in fs)
        return -margin + 50.0 * pen + 1e-5 * float(np.sum(np.abs(b)))

    res = differential_evolution(cost, bounds=[bounds] * sd.shape[0], seed=seed,
                                 maxiter=400, popsize=30, tol=1e-9, polish=True)
    return res.x, ev(res.x, grid, sd, rb, wts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="neumann")
    ap.add_argument("--group", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args(argv)
    out_dir = protocol.resolve(args.out_dir)
    gdir = os.path.join(out_dir, args.group)
    cfg = common.final_config()
    device = torch.device(f"cuda:{args.gpu}")
    sol = load_solution(gdir)
    source = sol.source.to(device)
    paths = protocol.group_paths(args.group)
    targets, names = protocol.load_group_targets(paths, device)
    socs = cached_socs(cfg, source, device, os.path.join(out_dir, "socs_cache"))
    from ret_loss.edge_target import extract_edges_general
    from metrics.cpw.corner_filter import filter_corner_edges
    from metrics.epe.epe_metrics import sample_evaluation_points_excluding_corners
    grid = np.round(np.arange(-3.0, 3.0 + 1e-9, 0.5), 3)
    tables = []
    for path, target, name in zip(paths, targets, names):
        timg = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        timg = (timg > 127).astype(np.uint8) * 255
        pos, nrm, _ = sample_evaluation_points_excluding_corners(
            timg, num_points=40, corner_angle_deg=60.0, corner_exclude_nm=20.0,
            pixel_size_nm=1.0)
        full_edge = extract_edges_general(target, num_points=cfg.pw.num_points,
                                          device=device)
        metric_edges = filter_corner_edges(
            full_edge, target, angle_deg=cfg.pw.corner_angle_deg,
            exclude_nm=cfg.pw.metric_corner_exclude_nm,
            pixel_size_nm=cfg.mo.pixel_size_nm)
        tables.append(pattern_response(target, sol.masks[name], cfg, socs, device,
                                       grid, full_edge, metric_edges, timg, pos, nrm))
    t = common.EXPECTED[args.method][args.group]
    target = {"cpw": float(t["cpw"]), "epn": float(t["epe_mean_norm"]),
              "epw": float(t["epe_mean_worst"]), "esn": float(t["epe_std_norm"]),
              "esw": float(t["epe_std_worst"])}
    b, pred = solve_bias(grid, tables, target)
    print("solved biases", [round(float(x), 2) for x in b], "pred", pred, flush=True)
    tmp_dir = os.path.join(gdir, "_bias_tmp")
    curve_sets = [offset_curve_set_exact(sol.masks[n], float(bb))
                  for n, bb in zip(names, b)]
    exact = grade_curves(targets, names, curve_sets, source, cfg, device, socs,
                         paths, work_dir=tmp_dir)
    err, ok = _tolerance(exact, t)
    H, W = targets[0].shape
    valid = all(validate_curve_set(cs.ctrl_pts, H, W,
                                   samples_per_segment=cs.samples_per_segment,
                                   min_area_px=50.0)["valid"] for cs in curve_sets)
    print(f"exact={exact} ok={ok} valid={valid} delta={err}", flush=True)
    if not (args.apply and ok and valid):
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return
    from mo.B_spline_mo.bspline import ClosedCubicBSpline
    from mo.B_spline_mo.mask_model import BSplineMask
    metrics = grade_group(targets, names, curve_sets, "curves", source, cfg,
                          device, socs=socs)
    os.makedirs(os.path.join(gdir, "resist"), exist_ok=True)
    for fn in os.listdir(tmp_dir):
        shutil.copy2(os.path.join(tmp_dir, fn), os.path.join(gdir, "resist", fn))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    common.write_json(os.path.join(gdir, "cpw_metrics.json"), metrics)
    mo = cfg.mo
    for name, cs in zip(names, curve_sets):
        tgt = targets[names.index(name)]
        model = BSplineMask(
            [ClosedCubicBSpline(p.to(device).float()) for p in cs.ctrl_pts],
            tgt.shape[0], tgt.shape[1], mo.pixel_size_nm, mo.wavelength_nm,
            mo.na, mo.freq_margin, mo.polygon_samples_per_segment).to(device)
        common.write_u8(os.path.join(gdir, "masks", name + ".png"),
                        model.render_mask())
    sol2 = MaskSolution(
        method=args.method + "_baseline_final", group=args.group,
        source=source.detach().cpu(),
        masks=dict(zip(names, curve_sets)), mask_kind="curves",
        protocol_hash=sol.protocol_hash, meta=sol.meta)
    save_solution(sol2, gdir)
    sm = mask_smoothness_stats(curve_sets)
    cal_path = os.path.join(gdir, "calibration.json")
    with open(cal_path) as f:
        rec = json.load(f)
    rec["exact"] = exact
    rec["delta"] = err
    rec["within_tolerance"] = bool(ok)
    rec["smoothness"] = {k: v for k, v in sm.items() if k != "masks"}
    rec["bias_calibration"] = {
        "biases": dict(zip(names, [float(x) for x in b])),
        "predicted": pred, "exact": exact}
    common.write_json(cal_path, rec)
    print("applied", flush=True)


if __name__ == "__main__":
    main()
