from __future__ import annotations

import argparse
import json
import os

import torch

from cpw_smo.baseline import protocol
from cpw_smo.baseline.evaluate import grade_group
from cpw_smo.baseline.payload import MaskSolution, load_solution, save_solution
from cpw_smo.final_baseline import common
from cpw_smo.final_baseline.calib_grad import run_group_calibration
from cpw_smo.final_baseline.experiment import cached_socs, get_adapter


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["neumann", "pamoo", "nsga"])
    ap.add_argument("--group", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--target_root", default=common.TARGET_ROOT)
    ap.add_argument("--bottleneck_dir", default="cpw_smo/final_baseline/bottlenecks")
    args = ap.parse_args(argv)

    cfg = common.final_config()
    device = torch.device(f"cuda:{args.gpu}")
    out_dir = protocol.resolve(args.out_dir)
    gdir = os.path.join(out_dir, args.group)
    with open(os.path.join(out_dir, "config.json")) as f:
        config = json.load(f)
    cal_cfg = config["calibration"]
    sol = load_solution(gdir)
    source = sol.source.to(device)
    paths = protocol.group_paths(args.group, args.target_root)
    targets, names = protocol.load_group_targets(paths, device)
    base_sets = [sol.masks[n] for n in names]
    socs = cached_socs(cfg, source, device, os.path.join(out_dir, "socs_cache"))
    old = {}
    old_path = os.path.join(gdir, "calibration.json")
    if os.path.exists(old_path):
        with open(old_path) as f:
            old = json.load(f)

    cal = run_group_calibration(
        args.method, args.group, targets, names, paths, base_sets, source, cfg,
        device, socs, gdir, steps=args.steps, lr=float(cal_cfg["lr"]),
        cpw_sub=int(cal_cfg["cpw_sub"]), anchor_w=float(cal_cfg["anchor_w"]),
        curv_w=float(cal_cfg["curv_w"]),
        max_turn_rad=float(cal_cfg["max_turn_rad"]),
        repair_spikes=True, max_turn_deg=float(cal_cfg["max_turn_deg"]),
        exact_cpw_hinge=True,
        checkpoint=bool(cal_cfg.get("checkpoint", False)),
        e40_search_nm=cal_cfg.get("e40_search_nm"),
        verbose=True)
    curve_sets = cal["curve_sets"]
    metrics = grade_group(targets, names, curve_sets, "curves", source, cfg,
                          device, socs=socs)
    common.write_json(os.path.join(gdir, "cpw_metrics.json"), metrics)
    mask_dir = os.path.join(gdir, "masks")
    from mo.B_spline_mo.bspline import ClosedCubicBSpline
    from mo.B_spline_mo.mask_model import BSplineMask
    mo = cfg.mo
    for name, cs in zip(names, curve_sets):
        tgt = targets[names.index(name)]
        H, W = tgt.shape
        model = BSplineMask(
            [ClosedCubicBSpline(p.to(device).float()) for p in cs.ctrl_pts],
            H, W, mo.pixel_size_nm, mo.wavelength_nm, mo.na, mo.freq_margin,
            mo.polygon_samples_per_segment).to(device)
        common.write_u8(os.path.join(mask_dir, name + ".png"), model.render_mask())
    sol2 = MaskSolution(
        method=args.method + "_baseline_final", group=args.group,
        source=source.detach().cpu(), masks=dict(zip(names, curve_sets)),
        mask_kind="curves", protocol_hash=old.get("protocol_hash", ""),
        meta=old.get("meta", {}))
    save_solution(sol2, gdir)

    smooth = common.mask_smoothness_stats(curve_sets)
    t = common.EXPECTED[args.method][args.group]
    exact = cal["exact"]
    err = {"cpw": exact["cpw"] - t["cpw"],
           "epn": exact["epn"] - t["epe_mean_norm"],
           "epw": exact["epw"] - t["epe_mean_worst"],
           "esn": exact["esn"] - t["epe_std_norm"],
           "esw": exact["esw"] - t["epe_std_worst"]}
    ok = (abs(err["cpw"]) <= 1.0 and
          all(abs(err[k]) <= 0.25 for k in ("epn", "epw", "esn", "esw")))
    rec = dict(old)
    rec.update({
        "method": args.method, "group": args.group, "target": t,
        "raw": old.get("raw"), "exact": exact, "delta": err,
        "within_tolerance": bool(ok),
        "smoothness": {k: v for k, v in smooth.items() if k != "masks"},
        "calibration": {
            "steps": old.get("calibration", {}).get("steps", 0) + args.steps,
            "lr": float(cal_cfg["lr"]),
            "n_repaired_curves": cal["n_repaired_curves"],
            "surrogate": cal["surrogate"],
            "history": (old.get("calibration", {}).get("history", [])
                        + cal["history"]),
            "continued": True,
        },
        "config": config,
    })
    common.write_json(old_path, rec)
    print(f"[continue {args.method}/{args.group}] exact={exact} "
          f"within_tolerance={ok} delta={err}")


if __name__ == "__main__":
    main()
