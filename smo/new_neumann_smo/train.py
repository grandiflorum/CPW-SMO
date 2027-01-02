
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image


def _parse_args():
    p = argparse.ArgumentParser(
        description="Neumann-series bilevel SMO (pure B-spline mask follower)"
    )
    p.add_argument("--source_path", "--init_source",
                   default="init_source.npy")
    p.add_argument("--target_path", default="testdata/ICCAD-M/CAD-M-1.png")
    p.add_argument("--save_dir", default="./results/new_neumann_smo/")
    p.add_argument("--gpu", type=int, default=None)

    p.add_argument("--N_s", type=int, default=65)

    p.add_argument("--neumann_terms", type=int, default=5)
    p.add_argument("--no_auto_tune_alpha", action="store_true")
    p.add_argument("--alpha_safety_factor", type=float, default=1.5)
    p.add_argument("--power_iter_steps", type=int, default=5)
    p.add_argument("--hvp_eps_nm", type=float, default=0.05)

    p.add_argument("--n_outer_iters", type=int, default=30)
    p.add_argument("--lr_source", type=float, default=0.01)
    p.add_argument("--lower_iterations", type=int, default=200)

    p.add_argument("--n_kernels_socs0", type=int, default=128)
    p.add_argument("--n_kernels_socs2", type=int, default=64)
    p.add_argument("--adjoint_batch_size", type=int, default=16)
    p.add_argument("--init_source_steps", type=int, default=500)

    p.add_argument("--n_ctrl_pts", type=int, default=120)
    p.add_argument("--lr_mask", type=float, default=0.5)
    p.add_argument("--cold_start_lower", action="store_true")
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

    from smo.new_neumann_smo.config import NewNeumannSMOConfig
    from smo.new_neumann_smo.neumann_smo import NewNeumannSMO
    from so.doe_so.config import SOConfig
    from mo.pure_B_spline_mo.config import PureBSplineMOConfig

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
    print(f"Target: {target.shape}, bright fraction: {target.mean().item():.4f}")

    config = NewNeumannSMOConfig(
        so=SOConfig(
            N_s=args.N_s,
            n_kernels_socs0=args.n_kernels_socs0,
            n_kernels_socs2=args.n_kernels_socs2,
        ),
        mo=PureBSplineMOConfig(
            N_s=args.N_s,
            n_kernels_socs0=args.n_kernels_socs0,
            n_kernels_socs2=args.n_kernels_socs2,
            n_ctrl_pts=args.n_ctrl_pts,
            lr=args.lr_mask,
        ),
        neumann_terms=args.neumann_terms,
        auto_tune_alpha=not args.no_auto_tune_alpha,
        alpha_safety_factor=args.alpha_safety_factor,
        power_iter_steps=args.power_iter_steps,
        hvp_eps_nm=args.hvp_eps_nm,
        n_outer_iters=args.n_outer_iters,
        lr_source=args.lr_source,
        lower_iterations=args.lower_iterations,
        adjoint_batch_size=args.adjoint_batch_size,
        init_source_steps=args.init_source_steps,
        cold_start_lower=args.cold_start_lower,
        save_dir=args.save_dir,
    )

    smo = NewNeumannSMO(config, device)
    smo.initialize(target, source_path=source_path)
    so_opt, mask_model, history = smo.run()

    mask = mask_model.render_mask()
    print(f"\nResults saved to: {args.save_dir}")
    print(f"  Curves: {len(mask_model.curves)}")
    print(f"  Binary mask values: {sorted(np.unique(mask).tolist())}")


if __name__ == "__main__":
    main()
