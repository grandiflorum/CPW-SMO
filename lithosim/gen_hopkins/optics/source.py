from __future__ import annotations
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class SourceConfig:
    wavelength_nm: float = 193.0
    na: float = 1.35
    n_medium: float = 1.414
    source_polarization: str = "unpolarized"
    sigma_max: float = 1.00
    N_s: int = 33


def build_hopkins_grids(
    N_s: int,
    sigma_max: float = 1.0,
    device: torch.device = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, int, int, float]:

    if N_s % 2 != 1:
        raise ValueError(f"N_s must be odd so that f=0 is included; got {N_s}")

    ds = 2.0 * sigma_max / (N_s - 1)
    N_f_raw = (1.0 + sigma_max) / sigma_max * (N_s - 1) + 1
    N_f = round(N_f_raw)

    if abs(N_f - N_f_raw) > 1e-8:
        raise ValueError(
            f"Grid constraint violated: N_s={N_s}, sigma_max={sigma_max} "
            f"gives non-integer N_f = {N_f_raw:.6f}. "
            f"Choose N_s such that (1+σ_max)/σ_max · (N_s-1) is an integer. "
            f"Use find_nearest_valid_Ns({sigma_max}, target_Ns) to find one."
        )

    src_x = torch.linspace(-sigma_max, sigma_max, N_s, device=device)
    src_fx, src_fy = torch.meshgrid(src_x, src_x, indexing="xy")

    f_max = 1.0 + sigma_max
    x = torch.linspace(-f_max, f_max, N_f, device=device)
    fx, fy = torch.meshgrid(x, x, indexing="xy")

    return src_fx, src_fy, fx, fy, N_s, N_f, ds

def find_nearest_valid_Ns(
    sigma_max: float,
    target_Ns: int = 33,
    step: int = 2,
    max_search: int = 200,
) -> int:

    if target_Ns % 2 != 1:
        target_Ns = target_Ns + 1 if target_Ns % 2 == 0 else target_Ns

    best = None
    best_dist = float("inf")

    for offset in range(0, max_search * step, step):
        signs = [+1] if offset == 0 else [+1, -1]
        for sign in signs:
            candidate = target_Ns + sign * offset
            if candidate <= 1 or candidate % 2 != 1:
                continue
            N_f_raw = (1.0 + sigma_max) / sigma_max * (candidate - 1) + 1
            N_f = round(N_f_raw)
            if abs(N_f - N_f_raw) < 1e-8:
                dist = abs(candidate - target_Ns)
                if dist < best_dist:
                    best_dist = dist
                    best = candidate
        if best is not None:
            return best

    raise RuntimeError(
        f"No valid N_s found near {target_Ns} for sigma_max={sigma_max}. "
        f"Try a different target_Ns or sigma_max."
    )
