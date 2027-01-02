from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from cpw_smo.baseline import protocol

from . import common
from .common import source_structure
from .experiment import build_budgets, get_adapter


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["neumann", "pamoo", "nsga"])
    ap.add_argument("--group", default="ICCAD-M")
    ap.add_argument("--budget_json", required=True)
    ap.add_argument("--source_budget_json", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--bottleneck_dir", default="cpw_smo/final_baseline/bottlenecks")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)

    with open(args.budget_json) as f:
        budget = json.load(f)
    source_overrides = None
    if args.source_budget_json:
        with open(args.source_budget_json) as f:
            source_overrides = json.load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    adapter = get_adapter(args.method)
    mask_budget, source_budget = build_budgets(adapter, budget)
    if source_overrides:
        source_budget.update(source_overrides)

    cfg = common.final_config()
    device = torch.device(f"cuda:{args.gpu}")
    paths = protocol.group_paths(args.group)
    targets, names = protocol.load_group_targets(paths, device)
    rec = common.load_bottleneck(args.group, args.bottleneck_dir)
    winner = rec["winner"]
    idx = names.index(winner["name"])
    target = targets[idx]

    t0 = time.time()
    source = adapter.single_target_source(target, cfg, device, source_budget)
    secs = time.time() - t0
    np.save(os.path.join(args.out_dir, "source.npy"), source.detach().cpu().numpy())

    init = protocol.load_init_source(cfg, device)
    s = source.detach().cpu().numpy()
    s = s / s.sum()
    i = init.detach().cpu().numpy()
    i = i / i.sum()
    l1 = float(np.abs(s - i).sum())
    cos = float((s * i).sum() / np.sqrt((s * s).sum() * (i * i).sum()))
    stats = {
        "method": args.method, "group": args.group, "bottleneck": winner["name"],
        "source_budget": source_budget, "seconds": secs,
        "l1": l1, "cosine": cos,
        "source_structure": source_structure(s),
        "init_structure": source_structure(i),
    }
    common.write_json(os.path.join(args.out_dir, "source_probe.json"), stats)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
