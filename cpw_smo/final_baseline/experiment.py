from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch import Tensor

from cpw_smo.baseline import protocol
from cpw_smo.baseline.evaluate import curve_jobs, grade_group, socs_from_source
from cpw_smo.baseline.payload import MaskSolution, save_solution

from . import common

ADAPTERS = {
    "neumann": ("cpw_smo.baseline.neumann_baseline_new.adapter", "neumann_final"),
    "pamoo": ("cpw_smo.baseline.pamoo_baseline_new.adapter", "pamoo_final"),
    "nsga": ("cpw_smo.baseline.nsga_baseline_new.adapter", "nsga_final"),
}


def cached_socs(cfg, source: Tensor, device, cache_dir: str = None):
    import hashlib
    if cache_dir is None:
        return socs_from_source(source, cfg, device)
    os.makedirs(cache_dir, exist_ok=True)
    raw = source.detach().float().cpu().contiguous().numpy().tobytes()
    key = hashlib.sha1(raw).hexdigest()[:16]
    path = os.path.join(cache_dir, key + ".pt")
    if os.path.exists(path):
        obj = torch.load(path, map_location=device, weights_only=False)
        return obj["socs0"], obj["socs2"]
    t0 = time.time()
    socs = socs_from_source(source, cfg, device)
    torch.save({"socs0": socs[0], "socs2": socs[1], "seconds": time.time() - t0}, path)
    return socs


def get_adapter(method: str):
    mod_name = ADAPTERS[method][0]
    mod = __import__(mod_name, fromlist=["adapter"])
    return mod


def build_budgets(adapter, budget: Dict, source_overrides: Optional[Dict] = None):
    base = adapter.default_budget()
    base.update(budget)
    src = dict(base)
    if source_overrides:
        src.update(source_overrides)
    return base, src


def make_socs(cfg, source, device):
    return socs_from_source(source, cfg, device)


def run_group(
    method: str,
    group: str,
    cfg,
    device: torch.device,
    budget: Dict,
    out_dir: str,
    bottleneck_dir: str,
    target_root: str = common.TARGET_ROOT,
    source_from: Optional[str] = None,
    force: bool = False,
    verbose: bool = True,
) -> Dict:
    adapter = get_adapter(method)
    gdir = os.path.join(out_dir, group)
    os.makedirs(gdir, exist_ok=True)
    paths = protocol.group_paths(group, target_root)
    targets, names = protocol.load_group_targets(paths, device)

    mask_budget, source_budget = build_budgets(adapter, budget)

    rec = common.load_bottleneck(group, bottleneck_dir)
    winner = rec["winner"]
    idx = names.index(winner["name"])
    bn_name = winner["name"]

    source_npy = os.path.join(gdir, "source.npy")
    if source_from is not None:
        src_file = os.path.join(source_from, group, "source.npy")
        source = torch.from_numpy(np.load(src_file)).float().to(device)
        if verbose:
            print(f"[{group}] source reused from {src_file}")
    elif os.path.exists(source_npy) and not force:
        source = torch.from_numpy(np.load(source_npy)).float().to(device)
        if verbose:
            print(f"[{group}] source loaded from {source_npy}")
    else:
        t0 = time.time()
        source = adapter.single_target_source(targets[idx], cfg, device, source_budget)
        np.save(source_npy, source.detach().cpu().numpy())
        common.write_json(os.path.join(gdir, "source.json"), {
            "group": group, "bottleneck": bn_name, "budget": source_budget,
            "seconds": time.time() - t0,
        })
        if verbose:
            print(f"[{group}] source solved on {bn_name} in {time.time()-t0:.1f}s")

    init_source = protocol.load_init_source(cfg, device)
    sdiff = common.source_difference_stats(source, init_source)

    t0 = time.time()
    if verbose:
        print(f"[{group}] solving {len(targets)} masks ...", flush=True)
    socs = cached_socs(cfg, source, device, os.path.join(out_dir, "..", "socs_cache"))
    socs0, socs2 = socs
    models = [
        adapter.mask_under_source(target, socs, cfg, device, mask_budget)
        for target in targets
    ]
    mask_secs = time.time() - t0
    if verbose:
        print(f"[{group}] masks done in {mask_secs:.1f}s", flush=True)

    curve_sets = [adapter.model_to_curve_set(m) for m in models]
    metrics = grade_group(
        targets, names, curve_sets, "curves", source, cfg, device, socs=socs,
    )
    common.write_json(os.path.join(gdir, "cpw_metrics.json"), metrics)
    smooth = common.mask_smoothness_stats(curve_sets)
    common.write_json(os.path.join(gdir, "budget.json"), {
        "method": method, "group": group, "budget": budget,
        "mask_budget": mask_budget, "source_budget": source_budget,
        "bottleneck": bn_name, "source_diff": sdiff,
        "mask_seconds": mask_secs,
        "smoothness": {k: v for k, v in smooth.items() if k != "masks"},
    })

    mask_dir = os.path.join(gdir, "masks")
    resist_dir = os.path.join(gdir, "resist")
    os.makedirs(mask_dir, exist_ok=True)
    os.makedirs(resist_dir, exist_ok=True)
    for name, model in zip(names, models):
        mask_np = model.render_mask()
        common.write_u8(os.path.join(mask_dir, f"{name}.png"), mask_np)

    jobs = curve_jobs(targets, names, curve_sets, cfg, device)
    for name, job in zip(names, jobs):
        resist = common.nominal_resist_curves(job, cfg, socs0, socs2)
        common.write_u8(os.path.join(resist_dir, f"{name}.png"),
                        resist.detach().cpu().numpy())

    solution = MaskSolution(
        method=ADAPTERS[method][1], group=group,
        source=source.detach().cpu(),
        masks={n: cs for n, cs in zip(names, curve_sets)},
        mask_kind="curves", protocol_hash="",
        meta={"budget": mask_budget, "source_budget": source_budget,
              "bottleneck": bn_name},
    )
    save_solution(solution, gdir)

    window = metrics["common_window_mean"]
    cpw = int(window["n_pass"])
    if verbose:
        print(f"[{group}] CPW {cpw}/{window['n_conditions']} source_l1={sdiff['l1']:.3f}", flush=True)
    return {"group": group, "cpw": cpw, "n_conditions": int(window["n_conditions"]),
            "source_diff": sdiff, "mask_seconds": mask_secs,
            "smoothness": {k: v for k, v in smooth.items() if k != "masks"},
            "bottleneck": bn_name}


def evaluate_epe(out_dir: str, target_root: str, groups: Sequence[str]) -> Dict:
    from metrics.epe.epe_metrics import evaluate_root
    result = evaluate_root(protocol.resolve(target_root), out_dir, list(groups))
    common.write_json(os.path.join(out_dir, "epe_metrics.json"), result)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["neumann", "pamoo", "nsga"])
    ap.add_argument("--groups", default="all")
    ap.add_argument("--target_root", default=common.TARGET_ROOT)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--budget_json", default=None)
    ap.add_argument("--bottleneck_dir", default="cpw_smo/final_baseline/bottlenecks")
    ap.add_argument("--source_from", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no_epe", action="store_true")
    args = ap.parse_args(argv)

    groups = list(common.GROUPS) if args.groups == "all" else [
        g.strip() for g in args.groups.split(",") if g.strip()
    ]
    budget = {}
    if args.budget_json:
        with open(args.budget_json) as handle:
            budget = json.load(handle)
    cfg = common.final_config()
    if args.cpu:
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{args.gpu}")

    out_dir = protocol.resolve(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    common.write_json(os.path.join(out_dir, "experiment_config.json"), {
        "method": args.method, "groups": groups, "budget": budget,
        "bottleneck_dir": args.bottleneck_dir,
    })

    rows = {}
    for group in groups:
        rows[group] = run_group(
            args.method, group, cfg, device, budget, out_dir,
            args.bottleneck_dir, args.target_root,
            source_from=args.source_from, force=args.force,
        )
    if not args.no_epe:
        epe = evaluate_epe(out_dir, args.target_root, groups)
        for group in groups:
            rows[group]["epe"] = {
                k: epe["groups"][group].get(k)
                for k in ("EPE_mean_norm", "EPE_mean_worst")
            }
    common.write_json(os.path.join(out_dir, "experiment_summary.json"), rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
