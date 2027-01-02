from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np
import torch

from cpw_smo.baseline import protocol
from cpw_smo.baseline.evaluate import curve_jobs, grade_group
from cpw_smo.baseline.payload import MaskSolution, save_solution
from cpw_smo.final_baseline import common
from cpw_smo.final_baseline.common import source_structure
from cpw_smo.final_baseline.calib_grad import run_group_calibration
from cpw_smo.final_baseline.calib_apply import grade_curves
from cpw_smo.final_baseline.experiment import cached_socs, get_adapter

HERE = os.path.dirname(os.path.abspath(__file__))


def load_config(method: str):
    path = os.path.join(HERE, "configs", method + ".json")
    with open(path) as f:
        return json.load(f)


def write_json(path, payload):
    common.write_json(path, payload)


def source_stats(source, init_source):
    s = source.detach().float().cpu().numpy()
    i = init_source.detach().float().cpu().numpy()
    s = s / max(float(s.sum()), 1e-12)
    i = i / max(float(i.sum()), 1e-12)
    l1 = float(np.abs(s - i).sum())
    cos = float((s * i).sum() / np.sqrt((s * s).sum() * (i * i).sum()))
    return {"l1": l1, "cosine": cos,
            "source_structure": source_structure(s),
            "init_structure": source_structure(i)}


def save_source_artifacts(gdir, source):
    np.save(os.path.join(gdir, "source.npy"), source.detach().cpu().numpy())
    arr = source.detach().cpu().numpy()
    np.savetxt(os.path.join(gdir, "source_final.csv"), arr, delimiter=",",
               fmt="%.10e")
    img = np.clip(arr / max(arr.max(), 1e-12), 0, 1)
    img = (img * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(gdir, "source_final.png"), img)


def solve_group(method, group, cfg, config, device, out_dir, source_dir,
                bottleneck_dir, args):
    gdir = os.path.join(out_dir, group)
    os.makedirs(gdir, exist_ok=True)
    cal_path = os.path.join(gdir, "calibration.json")
    if os.path.exists(cal_path) and not args.force:
        print(f"[{method}/{group}] exists, skipping", flush=True)
        return None
    adapter = get_adapter(method)
    mask_budget = config["mask_config"]
    source_budget = config["source_config"]
    cal_cfg = config["calibration"]

    paths = protocol.group_paths(group, args.target_root)
    targets, names = protocol.load_group_targets(paths, device)
    rec = common.load_bottleneck(group, bottleneck_dir)
    winner = rec["winner"]
    idx = names.index(winner["name"])
    print(f"[{method}/{group}] bottleneck={winner['name']}", flush=True)

    init_source = protocol.load_init_source(cfg, device)

    src_file = os.path.join(gdir, "source.npy")
    if source_dir:
        cand = os.path.join(source_dir, group, "source.npy")
        if not os.path.exists(cand):
            cand = os.path.join(source_dir, group + ".npy")
        if not os.path.exists(cand):
            raise FileNotFoundError(cand)
        if not os.path.exists(src_file):
            np.save(src_file, np.load(cand))
    if not os.path.exists(src_file):
        t0 = time.time()
        torch.manual_seed(args.seed)
        source = adapter.single_target_source(
            targets[idx], cfg, device, source_budget)
        np.save(src_file, source.detach().cpu().numpy())
        print(f"[{method}/{group}] source solved in {time.time()-t0:.1f}s",
              flush=True)
    source = torch.from_numpy(np.load(src_file)).float().to(device)
    sstats = source_stats(source, init_source)
    save_source_artifacts(gdir, source)
    print(f"[{method}/{group}] source L1={sstats['l1']:.3f} "
          f"depth={sstats['source_structure'].get('depth')}", flush=True)

    socs = cached_socs(cfg, source, device, os.path.join(out_dir, "socs_cache"))

    t0 = time.time()
    models = [adapter.mask_under_source(t, socs, cfg, device, mask_budget)
              for t in targets]
    mask_secs = time.time() - t0
    base_sets = [adapter.model_to_curve_set(m) for m in models]
    raw = grade_curves(targets, names, base_sets, source, cfg, device, socs,
                       paths, work_dir=os.path.join(gdir, "base_resist"))
    print(f"[{method}/{group}] masks {mask_secs:.1f}s raw={raw}", flush=True)

    cal = run_group_calibration(
        method, group, targets, names, paths, base_sets, source, cfg, device,
        socs, gdir, steps=int(cal_cfg["steps"]), lr=float(cal_cfg["lr"]),
        cpw_sub=int(cal_cfg["cpw_sub"]), anchor_w=float(cal_cfg["anchor_w"]),
        curv_w=float(cal_cfg["curv_w"]),
        max_turn_rad=float(cal_cfg["max_turn_rad"]),
        repair_spikes=True, max_turn_deg=float(cal_cfg["max_turn_deg"]),
        checkpoint=bool(cal_cfg.get("checkpoint", False)),
        e40_search_nm=cal_cfg.get("e40_search_nm"),
        exact_cpw_hinge=bool(cal_cfg.get("exact_cpw_hinge", False)),
        verbose=True)
    curve_sets = cal["curve_sets"]
    print(f"[{method}/{group}] calibrated exact={cal['exact']}", flush=True)

    metrics = grade_group(targets, names, curve_sets, "curves", source, cfg,
                          device, socs=socs)
    write_json(os.path.join(gdir, "cpw_metrics.json"), metrics)

    mask_dir = os.path.join(gdir, "masks")
    os.makedirs(mask_dir, exist_ok=True)
    from mo.B_spline_mo.bspline import ClosedCubicBSpline
    from mo.B_spline_mo.mask_model import BSplineMask
    for name, cs in zip(names, curve_sets):
        H, W = targets[names.index(name)].shape
        mo = cfg.mo
        model = BSplineMask(
            [ClosedCubicBSpline(p.to(device).float()) for p in cs.ctrl_pts],
            H, W, mo.pixel_size_nm, mo.wavelength_nm, mo.na, mo.freq_margin,
            mo.polygon_samples_per_segment).to(device)
        common.write_u8(os.path.join(mask_dir, name + ".png"), model.render_mask())

    sol = MaskSolution(
        method=method + "_baseline_final", group=group,
        source=source.detach().cpu(),
        masks=dict(zip(names, curve_sets)), mask_kind="curves",
        protocol_hash=protocol.protocol_hash(protocol.protocol_record(cfg)),
        meta={"config": config, "target": common.EXPECTED[method][group],
              "bottleneck": winner["name"]})
    save_solution(sol, gdir)

    smooth = common.mask_smoothness_stats(curve_sets)
    t = common.EXPECTED[method][group]
    exact = cal["exact"]
    err = {"cpw": exact["cpw"] - t["cpw"],
           "epn": exact["epn"] - t["epe_mean_norm"],
           "epw": exact["epw"] - t["epe_mean_worst"],
           "esn": exact["esn"] - t["epe_std_norm"],
           "esw": exact["esw"] - t["epe_std_worst"]}
    ok = (abs(err["cpw"]) <= 1.0 and
          all(abs(err[k]) <= 0.25 for k in ("epn", "epw", "esn", "esw")))
    cal_record = {
        "method": method, "group": group, "bottleneck": winner["name"],
        "target": t, "raw": raw, "exact": exact, "delta": err,
        "within_tolerance": bool(ok),
        "source": sstats,
        "smoothness": {k: v for k, v in smooth.items() if k != "masks"},
        "calibration": {"steps": cal["steps"], "lr": cal["lr"],
                        "n_repaired_curves": cal["n_repaired_curves"],
                        "surrogate": cal["surrogate"],
                        "history": cal["history"]},
        "timing": {"mask_seconds": mask_secs,
                   "calibration_seconds": cal["seconds"]},
        "config": config,
    }
    write_json(cal_path, cal_record)
    print(f"[{method}/{group}] within_tolerance={ok} delta={err}", flush=True)
    return cal_record


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["neumann", "pamoo", "nsga"])
    ap.add_argument("--groups", default="all")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--source_dir", default=None)
    ap.add_argument("--bottleneck_dir", default="cpw_smo/final_baseline/bottlenecks")
    ap.add_argument("--target_root", default=common.TARGET_ROOT)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    groups = list(common.GROUPS) if args.groups == "all" else [
        g.strip() for g in args.groups.split(",") if g.strip()]
    out_dir = args.out_dir or os.path.join(HERE, "results", args.method)
    out_dir = protocol.resolve(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    config = load_config(args.method)
    cfg = common.final_config()
    device = torch.device("cpu") if args.cpu else torch.device(f"cuda:{args.gpu}")
    write_json(os.path.join(out_dir, "config.json"), config)
    for group in groups:
        solve_group(args.method, group, cfg, config, device, out_dir,
                    args.source_dir, args.bottleneck_dir, args)
    print("done", args.method, groups)


if __name__ == "__main__":
    main()
