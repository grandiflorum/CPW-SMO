
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image


def _parse_args():
    p = argparse.ArgumentParser(
        description="Pure B-spline curvilinear mask optimization (no CTM/SRAFs)"
    )
    p.add_argument("--source_path", default="init_source.npy")
    p.add_argument("--target_path", default="testdata/ICCAD-M/CAD-M-1.png")
    p.add_argument("--save_dir", default="./results/pure_bspline_mo/")
    p.add_argument("--gpu", type=int, default=None)
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.5)
    p.add_argument("--n_ctrl_pts", type=int, default=120)
    p.add_argument("--N_s", type=int, default=65)
    p.add_argument("--resist_threshold", type=float, default=0.225)
    p.add_argument("--loss_resist_steepness", type=float, default=20.0)
    return p.parse_args()


def _resolve_path(path_str: str) -> str:
    if os.path.isabs(path_str):
        return path_str
    proj_root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)
    )))
    return os.path.join(proj_root, path_str)


def _load_target_png(path: str, device: torch.device) -> torch.Tensor:
    img = Image.open(path).convert("L")
    data = np.array(img, dtype=np.float32) / 255.0
    t = torch.tensor(data, dtype=torch.float32, device=device)
    return (t >= 0.5).float()


def main():
    args = _parse_args()
    proj_root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)
    )))
    if proj_root not in sys.path:
        sys.path.insert(0, proj_root)

    from mo.pure_B_spline_mo.config import PureBSplineMOConfig
    from mo.pure_B_spline_mo.optimizer import run_optimization

    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    source_path = _resolve_path(args.source_path)
    target_path = _resolve_path(args.target_path)
    target = _load_target_png(target_path, device)
    print(f"Target: {target.shape}, bright fraction {target.mean().item():.4f}")

    config = PureBSplineMOConfig(
        N_s=args.N_s,
        n_ctrl_pts=args.n_ctrl_pts,
        lr=args.lr,
        resist_threshold=args.resist_threshold,
        loss_resist_steepness=args.loss_resist_steepness,
        mo_outer_iters=1,
        mo_inner_iters=args.iterations,
        save_dir=args.save_dir,
    )
    mask_model, history = run_optimization(config, target, source_path, device)
    mask = mask_model.render_mask()
    print(f"Final mask: {len(mask_model.curves)} curves, "
          f"binary values {sorted(np.unique(mask).tolist())}")


if __name__ == "__main__":
    main()
