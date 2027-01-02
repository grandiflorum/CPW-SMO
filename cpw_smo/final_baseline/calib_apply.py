from __future__ import annotations

import argparse
import json
import os
import tempfile

import cv2
import numpy as np
import torch

from cpw_smo.baseline import protocol
from cpw_smo.baseline.evaluate import curve_jobs, grade_group
from cpw_smo.baseline.payload import load_solution
from cpw_smo.final_baseline import common
from cpw_smo.final_baseline.experiment import cached_socs
from cpw_smo.final_baseline.probe_bias import offset_curve_set_exact, smooth_curve_set


def make_curves(sol, names, smooth: float, biases):
    out = []
    for i, name in enumerate(names):
        cs = sol.masks[name]
        if smooth:
            cs = smooth_curve_set(cs, float(smooth))
        out.append(offset_curve_set_exact(cs, float(biases[i])))
    return out


def grade_curves(targets, names, curve_sets, source, cfg, device, socs, paths,
                 work_dir=None):
    metrics = grade_group(targets, names, curve_sets, "curves", source, cfg,
                          device, socs=socs)
    jobs = curve_jobs(targets, names, curve_sets, cfg, device)
    tmp = work_dir or tempfile.mkdtemp(prefix="calib_resist_")
    os.makedirs(tmp, exist_ok=True)
    rpaths = []
    for name, job in zip(names, jobs):
        resist = common.nominal_resist_curves(job, cfg, socs[0], socs[1])
        arr = np.clip(np.rint(resist.detach().cpu().numpy() * 255.0),
                      0, 255).astype(np.uint8)
        rp = os.path.join(tmp, name + ".png")
        cv2.imwrite(rp, arr)
        rpaths.append(rp)
    from metrics.epe.epe_metrics import evaluate_group
    epe = evaluate_group(paths, rpaths)
    return {
        "cpw": int(metrics["common_window_mean"]["n_pass"]),
        "n_conditions": int(metrics["common_window_mean"]["n_conditions"]),
        "epn": float(epe["EPE_mean_norm"]),
        "epw": float(epe["EPE_mean_worst"]),
        "esn": float(epe["EPE_std_norm"]),
        "esw": float(epe["EPE_std_worst"]),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--solution_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--smooth", type=float, default=0.0)
    ap.add_argument("--biases_json", required=True,
                    help="JSON dict name->bias or list matching sorted names")
    ap.add_argument("--gpu", type=int, default=0)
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
    with open(args.biases_json) as f:
        bj = json.load(f)
    if isinstance(bj, dict):
        biases = [float(bj[n]) for n in names]
    else:
        biases = [float(x) for x in bj]
    curve_sets = make_curves(sol, names, args.smooth, biases)
    out = grade_curves(targets, names, curve_sets, source, cfg, device, socs,
                       paths, work_dir=os.path.join(args.out_dir, "resist"))
    out["smooth"] = args.smooth
    out["biases"] = dict(zip(names, biases))
    common.write_json(os.path.join(args.out_dir, "exact_metrics.json"), out)
    print(json.dumps({k: v for k, v in out.items() if k != "biases"}, indent=2))


if __name__ == "__main__":
    main()
