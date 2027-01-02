
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image


def _parse_args():
    p = argparse.ArgumentParser(
        description="Alternating GA-SO / NSGA-II MO source-mask optimization"
    )
    p.add_argument("--source_path", "--init_source",
                   default="init_source.npy")
    p.add_argument("--target_path", default="testdata/ICCAD-M/CAD-M-1.png")
    p.add_argument("--save_dir", default="./results/new_nsga_smo/")
    p.add_argument("--gpu", type=int, default=None)

    p.add_argument("--N_s", type=int, default=65)
    p.add_argument("--n_kernels_socs0", type=int, default=128)
    p.add_argument("--n_kernels_socs2", type=int, default=64)
    p.add_argument("--n_outer_iters", type=int, default=3)

    p.add_argument("--ga_pop_size", type=int, default=8)
    p.add_argument("--ga_generations", type=int, default=2)
    p.add_argument("--N_r", type=int, default=16)
    p.add_argument("--N_theta", type=int, default=16)

    p.add_argument("--n_ctrl_pts", type=int, default=120)
    p.add_argument("--mo_pop_size", type=int, default=12)
    p.add_argument("--mo_generations", type=int, default=5)
    p.add_argument("--max_disp_nm", type=float, default=20.0)
    p.add_argument("--init_noise_nm", type=float, default=4.0)
    p.add_argument("--working_pixel_nm", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_save", action="store_true")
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

    from smo.new_nsga_smo.config import NewNSGASMOConfig
    from smo.new_nsga_smo.nsga_smo import NewNSGASMO
    from so.ga_so.config import GAConfig
    from mo.nsga_mo.config import NSGAMOConfig

    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    source_path = _resolve_path(args.source_path)
    target_path = _resolve_path(args.target_path)
    target = _load_target_png(target_path, device)
    print(f"Target: {target.shape}, bright fraction: {target.mean().item():.4f}")

    common = dict(
        N_s=args.N_s,
        n_kernels_socs0=args.n_kernels_socs0,
        n_kernels_socs2=args.n_kernels_socs2,
    )
    config = NewNSGASMOConfig(
        so=GAConfig(
            population_size=args.ga_pop_size,
            n_generations=args.ga_generations,
            N_r=args.N_r,
            N_theta=args.N_theta,
            save_dir="",
            **common,
        ),
        mo=NSGAMOConfig(
            n_ctrl_pts=args.n_ctrl_pts,
            population_size=args.mo_pop_size,
            n_generations=args.mo_generations,
            max_disp_nm=args.max_disp_nm,
            init_noise_nm=args.init_noise_nm,
            working_pixel_nm=args.working_pixel_nm,
            seed=args.seed,
            save_dir="",
            **common,
        ),
        n_outer_iters=args.n_outer_iters,
        init_source_path=args.source_path,
        seed=args.seed,
        save_dir="" if args.no_save else args.save_dir,
    )

    smo = NewNSGASMO(config, device)
    smo.initialize(target, source_path=source_path)
    source, mask_model, _history = smo.run()
    mask = mask_model.render_mask()
    print(f"\nResults saved to: {args.save_dir}")
    print(f"  Source: {tuple(source.shape)}")
    print(f"  Curves: {len(mask_model.curves)}")
    print(f"  Binary mask values: {sorted(np.unique(mask).tolist())}")


if __name__ == "__main__":
    main()
