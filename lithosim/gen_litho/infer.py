from __future__ import annotations

import os
import sys
from typing import Optional, Tuple, Union

import torch
from torch import Tensor

_HERE = os.path.dirname(os.path.abspath(__file__))
_HOPKINS = os.path.join(os.path.dirname(_HERE), "gen_hopkins")
if _HOPKINS not in sys.path:
    sys.path.insert(0, _HOPKINS)

from optics.socs import SOCKernels
from .config import GenLithoConfig
from .model import GenLitho
from .socs_solver import FactorizedTCC, solve_topk


def canonicalize_fields(phi: Tensor, lam: Tensor) -> Tuple[Tensor, Tensor]:
    if phi.dim() != 3:
        raise ValueError(f"phi must be (K,N,N), got {tuple(phi.shape)}")
    K, H, Wt = phi.shape
    X = phi.to(torch.float64).reshape(K, H * Wt)
    norms = X.norm(dim=1).clamp_min(1e-12)


    X = X / norms[:, None]
    lam64 = lam.to(device=phi.device, dtype=torch.float64) * (norms ** 2)

    Q, R = torch.linalg.qr(X.transpose(0, 1), mode="reduced")
    B = R @ torch.diag(lam64) @ R.transpose(0, 1)
    B = 0.5 * (B + B.transpose(0, 1))
    mu, V = torch.linalg.eigh(B)
    order = torch.argsort(mu.abs(), descending=True)
    mu = mu[order]
    V = V[:, order]
    fields = (Q @ V).transpose(0, 1).reshape(K, H, Wt)

    flat = fields.reshape(K, -1)
    pivot = flat.abs().argmax(dim=1)
    signs = torch.sign(flat[torch.arange(K, device=phi.device), pivot])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    fields = fields * signs[:, None, None]
    return mu.to(torch.float32), fields.to(torch.float32)


def canonicalize_batch(phi: Tensor, lam: Tensor):
    outs_lam = []
    outs_phi = []
    for b in range(phi.shape[0]):
        l, f = canonicalize_fields(phi[b], lam[b])
        outs_lam.append(l)
        outs_phi.append(f)
    return torch.stack(outs_lam, 0), torch.stack(outs_phi, 0)


def load_model(checkpoint_path: str, device: Union[str, torch.device] = "cpu") -> GenLitho:
    device = torch.device(device)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg_raw = ckpt.get("config", {})
    if isinstance(cfg_raw, GenLithoConfig):
        cfg = cfg_raw
    elif isinstance(cfg_raw, dict):
        cfg = GenLithoConfig.from_dict(cfg_raw)
    else:
        raise ValueError("checkpoint has no usable config")
    model = GenLitho(cfg)
    state = ckpt.get("model", ckpt)

    if state and next(iter(state)).startswith("module."):
        state = {k[len("module."):]: v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def _load_source_png(path: str, config: GenLithoConfig,
                     device: torch.device) -> Tensor:
    import numpy as np
    from PIL import Image

    img = Image.open(path).convert("L")
    data = torch.from_numpy(
        np.array(img, dtype=np.float32) / 255.0
    ).to(device=device)
    src_fx, src_fy, fx, fy, _, _, _ = config.grids(device=device)

    def _sample(base: Tensor, gx: Tensor, gy: Tensor) -> Tensor:
        grid = torch.stack(
            [gx / config.sigma_max, gy / config.sigma_max], dim=-1,
        ).unsqueeze(0)
        out = torch.nn.functional.grid_sample(
            base.unsqueeze(0).unsqueeze(0), grid, mode="bilinear",
            padding_mode="zeros", align_corners=True,
        ).squeeze()
        return out * ((gx ** 2 + gy ** 2) <= 1.0).to(out.dtype)

    src = _sample(data, src_fx, src_fy)
    return _sample(src, fx, fy)


def prepare_source(source: Union[str, Tensor], config: GenLithoConfig,
                   device: Union[str, torch.device]) -> Tensor:
    device = torch.device(device)
    if isinstance(source, str):
        src = _load_source_png(source, config, device)
    else:
        src = source.to(device=device, dtype=torch.float32)
        if src.dim() == 3:
            if src.shape[0] != 1:
                raise ValueError("prepare_source expects a single source")
            src = src[0]
    if src.shape != (config.N_f, config.N_f):
        raise ValueError(
            f"source shape {tuple(src.shape)} != expected "
            f"({config.N_f},{config.N_f}) for N_s={config.N_s}"
        )
    total = float(src.double().sum().item()) * (config.df ** 2)
    if total > 0:
        src = src / total
    return src


def _to_sockernels(eigvals: Tensor, eigfuncs_real: Tensor,
                   grid_shape: Tuple[int, int]) -> SOCKernels:
    return SOCKernels(
        eigenvalues=eigvals.to(torch.float32),
        eigenfunctions=eigfuncs_real.to(torch.complex64),
        grid_shape=tuple(int(x) for x in grid_shape),
    )


@torch.no_grad()
def predict_socks(
    source: Union[str, Tensor],
    model: GenLitho,
    config: GenLithoConfig,
    tcc_type: str = "both",
    device: Optional[Union[str, torch.device]] = None,
    project_iters: int = 2,
    refine_tol: Optional[float] = 1e-8,
):
    device = torch.device(device) if device is not None else next(model.parameters()).device
    src = prepare_source(source, config, device)
    heads = ("tcc0", "tcc2") if tcc_type == "both" else (tcc_type,)
    out = model(src.unsqueeze(0), heads=heads)
    results = {}
    for tag in heads:
        if project_iters is not None and project_iters >= 0:
            if refine_tol is not None:
                mu, fields, _ = refine_socs_to_convergence(
                    src, out[f"phi_{tag}"][0], config, tag,
                    tol=float(refine_tol), device=device,
                )
            else:
                mu, fields = project_onto_exact_tcc(
                    src, out[f"phi_{tag}"][0], config, tag,
                    n_iter=project_iters, device=device,
                )
        else:
            mu, fields = canonicalize_fields(out[f"phi_{tag}"][0], out[f"lam_{tag}"][0])
        results[tag] = _to_sockernels(mu, fields, (config.N_f, config.N_f))
    if tcc_type == "both":
        return results["tcc0"], results["tcc2"]
    return results[tcc_type]


def predict_socks_from_path(
    source_path: str,
    model: GenLitho,
    config: GenLithoConfig,
    device: Optional[Union[str, torch.device]] = None,
    project_iters: int = 2,
):
    return predict_socks(source_path, model, config, tcc_type="both",
                         device=device, project_iters=project_iters)


def predict_socks_from_source(
    source: Tensor,
    config: GenLithoConfig,
    model: GenLitho,
    tcc_type: str = "tcc0",
    device: Optional[Union[str, torch.device]] = None,
    project_iters: int = 2,
) -> SOCKernels:
    return predict_socks(source, model, config, tcc_type=tcc_type,
                         device=device, project_iters=project_iters)


def project_onto_exact_tcc(
    source: Tensor,
    phi: Tensor,
    config: GenLithoConfig,
    tcc_type: str,
    *,
    n_iter: int = 0,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.float64,
) -> Tuple[Tensor, Tensor]:
    device = torch.device(device) if device is not None else phi.device
    source = source.to(device=device, dtype=dtype)
    Q = phi.to(device=device, dtype=dtype).reshape(phi.shape[0], -1)

    Q = torch.linalg.qr(Q.transpose(0, 1), mode="reduced")[0].transpose(0, 1)
    _, _, fx, fy, _, _, _ = config.grids(device=device)
    op = FactorizedTCC(
        source, fx, fy, config, tcc_type, df=config.df,
        dtype=dtype, device=device,
    )

    for _ in range(max(0, int(n_iter))):
        if tcc_type == "tcc0":
            Z = op.W0.T @ (op.W0 @ Q.transpose(0, 1))
        else:
            P0 = op.W0 @ Q.transpose(0, 1)
            Pa = op.Wa @ Q.transpose(0, 1)
            Pal = op.Wal @ Q.transpose(0, 1)
            Z = op._tcc2_scale * (
                op.Wa.T @ P0 + op.W0.T @ Pa - 2.0 * op.Wal.T @ Pal
            )
        Q = torch.linalg.qr(Z, mode="reduced")[0].transpose(0, 1)

    if tcc_type == "tcc0":
        P0 = op.W0 @ Q.transpose(0, 1)
        T = P0.transpose(0, 1) @ P0
    else:
        P0 = op.W0 @ Q.transpose(0, 1)
        Pa = op.Wa @ Q.transpose(0, 1)
        Pal = op.Wal @ Q.transpose(0, 1)
        T = op._tcc2_scale * (
            Pa.transpose(0, 1) @ P0 + P0.transpose(0, 1) @ Pa
            - 2.0 * Pal.transpose(0, 1) @ Pal
        )
    T = 0.5 * (T + T.transpose(0, 1))
    mu, U = torch.linalg.eigh(T.to(torch.float64))
    order = torch.argsort(mu.abs(), descending=True)
    mu = mu[order]
    U = U[:, order]
    fields = (U.transpose(0, 1) @ Q).reshape(
        Q.shape[0], config.N_f, config.N_f
    )
    fields = fields.to(torch.float32)

    flat = fields.reshape(fields.shape[0], -1)
    pivot = flat.abs().argmax(dim=1)
    signs = torch.sign(flat[torch.arange(fields.shape[0], device=device), pivot])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    fields = fields * signs[:, None, None]
    return mu.to(torch.float32), fields


def refine_socs_to_convergence(
    source: Tensor,
    phi_init: Tensor,
    config: GenLithoConfig,
    tcc_type: str,
    *,
    n_kernels: Optional[int] = None,
    tol: float = 1e-8,
    oversample: int = 64,
    max_iters: int = 100,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.float64,
):
    device = torch.device(device) if device is not None else phi_init.device
    if n_kernels is None:
        n_kernels = (
            config.n_kernels_tcc0 if tcc_type == "tcc0"
            else config.n_kernels_tcc2
        )
    source64 = source.to(device=device, dtype=dtype)
    fx, fy = config.grids(device=device)[2:4]
    op = FactorizedTCC(
        source64, fx, fy, config, tcc_type, df=config.df,
        dtype=dtype, device=device,
    )
    Q0 = phi_init.reshape(phi_init.shape[0], -1).transpose(0, 1)
    Q0 = Q0.to(device=device, dtype=dtype)
    vals, fields, residual = solve_topk(
        op, int(n_kernels), oversample=oversample, max_iters=max_iters,
        tol=float(tol), seed=0, verbose=False, init_Q=Q0,
    )
    return vals.to(torch.float32), fields.to(torch.float32), float(residual)


__all__ = [
    "canonicalize_fields",
    "project_onto_exact_tcc",
    "refine_socs_to_convergence",
    "canonicalize_batch",
    "load_model",
    "prepare_source",
    "predict_socks",
    "predict_socks_from_path",
    "predict_socks_from_source",
]

def main(argv=None):
    import argparse
    p = argparse.ArgumentParser("GenLitho inference")
    p.add_argument("--source", required=True, help="source PNG path or .pt/.npy tensor")
    p.add_argument("--checkpoint", required=True)
    p.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--project_iters", type=int, default=2)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    model = load_model(args.checkpoint, args.device)
    cfg = model.config
    src = args.source
    if src.endswith((".pt", ".npy")):
        if src.endswith(".npy"):
            import numpy as np
            src = torch.from_numpy(np.load(src))
        else:
            src = torch.load(src, map_location="cpu", weights_only=False)
    socs0, socs2 = predict_socks(
        src, model, cfg, tcc_type="both", device=args.device,
        project_iters=args.project_iters,
    )
    print(f"tcc0: K={len(socs0.eigenvalues)} "
          f"top|lam|={socs0.eigenvalues.abs()[:5].tolist()}")
    print(f"tcc2: K={len(socs2.eigenvalues)} "
          f"top|lam|={socs2.eigenvalues.abs()[:5].tolist()}")
    if args.out:
        torch.save({
            "tcc0": {"eigenvalues": socs0.eigenvalues,
                     "eigenfunctions": socs0.eigenfunctions},
            "tcc2": {"eigenvalues": socs2.eigenvalues,
                     "eigenfunctions": socs2.eigenfunctions},
            "config": cfg.to_dict(),
            "project_iters": args.project_iters,
        }, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
