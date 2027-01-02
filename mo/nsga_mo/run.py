
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image


def _parse_args():
    p = argparse.ArgumentParser(
        description="NSGA-II B-spline mask optimization (main features only)"
    )
    p.add_argument("--source_path", default="init_source.npy")
    p.add_argument("--target_path", default="testdata/ICCAD-M/CAD-M-1.png")
    p.add_argument("--save_dir", default="./results/nsga_mo/")
    p.add_argument("--gpu", type=int, default=None)
    p.add_argument("--N_s", type=int, default=65)
    p.add_argument("--n_kernels_socs0", type=int, default=128)
    p.add_argument("--n_kernels_socs2", type=int, default=64)
    p.add_argument("--pop_size", type=int, default=12)
    p.add_argument("--n_generations", type=int, default=5)
    p.add_argument("--n_ctrl_pts", type=int, default=120)
    p.add_argument("--max_disp_nm", type=float, default=20.0)
    p.add_argument("--init_noise_nm", type=float, default=4.0)
    p.add_argument("--samples_per_segment", type=int, default=6)
    p.add_argument("--working_pixel_nm", type=float, default=4.0)
    p.add_argument("--resist_threshold", type=float, default=0.225)
    p.add_argument("--seed", type=int, default=0)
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

    from mo.nsga_mo.config import NSGAMOConfig
    from mo.nsga_mo.optimizer import run_optimization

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

    config = NSGAMOConfig(
        N_s=args.N_s,
        n_kernels_socs0=args.n_kernels_socs0,
        n_kernels_socs2=args.n_kernels_socs2,
        population_size=args.pop_size,
        n_generations=args.n_generations,
        n_ctrl_pts=args.n_ctrl_pts,
        max_disp_nm=args.max_disp_nm,
        init_noise_nm=args.init_noise_nm,
        samples_per_segment=args.samples_per_segment,
        working_pixel_nm=args.working_pixel_nm,
        resist_threshold=args.resist_threshold,
        seed=args.seed,
        save_dir=args.save_dir,
    )
    model, _history = run_optimization(config, target, source_path, device)
    mask = model.render_mask()
    print(f"Final mask: {len(model.curves)} curves, "
          f"binary values {sorted(np.unique(mask).tolist())}")


if __name__ == "__main__":
    main()
