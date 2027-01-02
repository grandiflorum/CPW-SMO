from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor

_HERE = os.path.dirname(os.path.abspath(__file__))
_HOPKINS = os.path.join(os.path.dirname(_HERE), "gen_hopkins")
if _HOPKINS not in sys.path:
    sys.path.insert(0, _HOPKINS)

from optics.socs import SOCKernels


@dataclass
class RealSOCKernels:

    eigenvalues: Tensor
    eigenfunctions: Tensor
    grid_shape: Tuple[int, int]
    residual: float = 0.0
    frobenius_fraction: float = 1.0

    def to_sockernels(self) -> SOCKernels:
        return SOCKernels(
            eigenvalues=self.eigenvalues.to(dtype=torch.float32),
            eigenfunctions=self.eigenfunctions.to(dtype=torch.complex64),
            grid_shape=tuple(self.grid_shape),
        )


def _pupil_terms(fx: Tensor, fy: Tensor, config, dtype=torch.float64):
    r2 = fx ** 2 + fy ** 2
    p0 = (r2 <= 1.0).to(dtype)
    radicand = float(config.n_medium) ** 2 - float(config.na) ** 2 * r2
    radicand = torch.clamp(radicand, min=0.0)
    pa = p0 * radicand.to(dtype)
    palpha = p0 * torch.sqrt(radicand).to(dtype)
    return p0, pa, palpha


class FactorizedTCC:

    def __init__(
        self,
        source: Tensor,
        fx: Tensor,
        fy: Tensor,
        config,
        tcc_type: str = "tcc0",
        *,
        df: Optional[float] = None,
        threshold: float = 0.0,
        dtype: torch.dtype = torch.float64,
        device: Optional[torch.device] = None,
    ):
        if tcc_type not in ("tcc0", "tcc2"):
            raise ValueError(f"tcc_type must be 'tcc0' or 'tcc2', got {tcc_type!r}")
        self.tcc_type = tcc_type
        self.config = config
        self.device = device or source.device
        self.dtype = dtype

        source = source.to(device=self.device, dtype=dtype)
        fx = fx.to(device=self.device, dtype=dtype)
        fy = fy.to(device=self.device, dtype=dtype)
        n_f = source.shape[0]
        if source.shape != (n_f, n_f):
            raise ValueError(f"source must be square, got {tuple(source.shape)}")
        self.n_f = n_f
        self.n2 = n_f * n_f
        self.df = float(df if df is not None else 2.0 * config.sigma_max / (config.N_s - 1))

        if threshold > 0:
            mask = source > (source.max() * threshold)
        else:
            mask = source > 0
        idx = torch.nonzero(mask, as_tuple=False)
        self.n_active = int(idx.shape[0])
        if self.n_active == 0:
            raise ValueError("source has no positive pixels")

        p0, pa, palpha = _pupil_terms(fx, fy, config, dtype=dtype)
        c = n_f // 2
        shifts = [(int(i) - c, int(j) - c) for i, j in idx.tolist()]
        sqrt_s = torch.sqrt(source[idx[:, 0], idx[:, 1]].clamp_min(0.0))
        weight = (sqrt_s * self.df).to(dtype=dtype)

        def _stack(pupil: Tensor) -> Tensor:
            rows = [
                torch.roll(pupil, shifts=(di, dj), dims=(0, 1)).reshape(-1)
                for di, dj in shifts
            ]
            return torch.stack(rows, dim=0) * weight.unsqueeze(1)

        self.W0 = _stack(p0)
        if tcc_type == "tcc2":
            k = 2.0 * torch.pi / float(config.wavelength_nm)
            self._tcc2_scale = -0.5 * (k ** 2)
            self.Wa = _stack(pa)
            self.Wal = _stack(palpha)
        else:
            self._tcc2_scale = None
            self.Wa = None
            self.Wal = None


    def matmat(self, V: Tensor) -> Tensor:
        V = V.to(device=self.device, dtype=self.dtype)
        if self.tcc_type == "tcc0":
            return self.W0.T @ (self.W0 @ V)
        t0 = self.Wa.T @ (self.W0 @ V)
        t1 = self.W0.T @ (self.Wa @ V)
        t2 = self.Wal.T @ (self.Wal @ V)
        return self._tcc2_scale * (t0 + t1 - 2.0 * t2)

    def matvec(self, v: Tensor) -> Tensor:
        return self.matmat(v.reshape(-1, 1)).reshape(-1)

    def dense_matrix(self) -> Tensor:
        eye = torch.eye(self.n2, device=self.device, dtype=self.dtype)
        return self.matmat(eye)

    def frobenius_norm_sq(self) -> Tensor:

        if self.tcc_type == "tcc0":
            gram = self.W0 @ self.W0.T
            return (gram * gram).sum()


        blocks = [(self.Wa, self.W0, 1.0), (self.W0, self.Wa, 1.0),
                  (self.Wal, self.Wal, -2.0)]
        M = self.n_active


        total = torch.zeros((), device=self.device, dtype=self.dtype)
        for L1, R1, c1 in blocks:
            for L2, R2, c2 in blocks:


                A = L1 @ L2.T
                B = R2 @ R1.T
                total = total + (c1 * c2) * (A * B.T).sum()
        return (self._tcc2_scale ** 2) * total

    def energy_fraction_of(self, eigenvalues: Tensor) -> float:


        denom = float(self.frobenius_norm_sq().clamp_min(0.0).item())
        num = float((eigenvalues.to(self.dtype) ** 2).sum().item())
        if denom <= 0:
            return 1.0
        return min(1.0, num / denom)


def _qr_orth(A: Tensor) -> Tensor:
    Q, _ = torch.linalg.qr(A, mode="reduced")
    return Q


def _rayleigh_ritz(Q: Tensor, AQ: Tensor, k: int):
    H = Q.T @ AQ
    H = 0.5 * (H + H.T)
    vals, vecs = torch.linalg.eigh(H)
    order = torch.argsort(vals.abs(), descending=True)
    keep = order[:k]
    U = Q @ vecs[:, keep]
    AU = AQ @ vecs[:, keep]
    return vals[keep], U, AU


def solve_topk(
    op: FactorizedTCC,
    k: int,
    *,
    oversample: int = 32,
    max_iters: int = 80,
    tol: float = 1e-6,
    seed: int = 0,
    check_every: int = 4,
    verbose: bool = False,
    init_Q: Optional[Tensor] = None,
):
    n2 = op.n2
    k = min(int(k), n2)
    b = min(n2, k + max(0, int(oversample)))
    if k == 0:
        return (
            torch.empty(0, dtype=torch.float32),
            torch.empty(0, op.n_f, op.n_f, dtype=torch.float32),
            0.0,
        )

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    if init_Q is not None:
        Qi = init_Q.to(device=op.device, dtype=op.dtype)
        if Qi.dim() != 2 or Qi.shape[0] != n2:
            raise ValueError(f"init_Q must be (N^2, K), got {tuple(Qi.shape)}")
        Qi = _qr_orth(Qi)
        if Qi.shape[1] > b:
            Qi = Qi[:, :b]
        if Qi.shape[1] < b:
            R = torch.randn(n2, b - Qi.shape[1], generator=gen,
                            dtype=torch.float64).to(device=op.device, dtype=op.dtype)
            R = R - Qi @ (Qi.T @ R)
            R = _qr_orth(R)
            R = R - Qi @ (Qi.T @ R)
            R = _qr_orth(R)
            Q = torch.cat([Qi, R], dim=1)
        else:
            Q = Qi
    else:
        Q = torch.randn(n2, b, generator=gen, dtype=torch.float64).to(
            device=op.device, dtype=op.dtype
        )
        Q = _qr_orth(Q)

    best_vals = None
    best_U = None
    best_res = None
    last_scale = None

    for it in range(max_iters):
        AQ = op.matmat(Q)
        Q = _qr_orth(AQ)
        if it == max_iters - 1 or ((it + 1) % check_every == 0):
            AQ = op.matmat(Q)
            vals, U, AU = _rayleigh_ritz(Q, AQ, k)
            scale = float(vals.abs().max().clamp_min(1e-30).item())
            resid = (AU - U * vals).norm(dim=0)
            max_res = float((resid / scale).max().item())
            best_vals, best_U, best_res, last_scale = vals, U, max_res, scale
            if verbose:
                print(f"  [socs] it={it+1:3d} max|lam|={scale:.4g} resid={max_res:.3e}")
            if max_res <= tol:
                break


    U = best_U
    flat = U.T.reshape(k, -1)
    pivot = flat.abs().argmax(dim=1)
    signs = torch.sign(flat[torch.arange(k, device=U.device), pivot])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    U = U * signs[None, :]

    vals = best_vals.to(torch.float32)
    U = U.T.to(torch.float32).reshape(k, op.n_f, op.n_f)
    return vals, U, float(best_res or 0.0)


def topk_socs(
    source: Tensor,
    fx: Tensor,
    fy: Tensor,
    config,
    tcc_type: str = "tcc0",
    n_kernels: Optional[int] = None,
    *,
    df: Optional[float] = None,
    threshold: float = 0.0,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device] = None,
    oversample: int = 32,
    max_iters: int = 80,
    tol: float = 1e-6,
    seed: int = 0,
    verbose: bool = False,
) -> RealSOCKernels:
    if n_kernels is None:
        n_kernels = (
            config.n_kernels_tcc0 if tcc_type == "tcc0" else config.n_kernels_tcc2
        )
    op = FactorizedTCC(
        source, fx, fy, config, tcc_type,
        df=df, threshold=threshold, dtype=dtype, device=device,
    )
    vals, fields, residual = solve_topk(
        op, n_kernels, oversample=oversample, max_iters=max_iters,
        tol=tol, seed=seed, verbose=verbose,
    )
    frac = op.energy_fraction_of(vals)
    return RealSOCKernels(
        eigenvalues=vals,
        eigenfunctions=fields,
        grid_shape=(op.n_f, op.n_f),
        residual=residual,
        frobenius_fraction=frac,
    )


__all__ = [
    "RealSOCKernels",
    "FactorizedTCC",
    "topk_socs",
    "solve_topk",
]
