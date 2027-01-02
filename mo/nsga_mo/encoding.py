
from typing import List, Optional, Tuple

import torch
from torch import Tensor

from mo.B_spline_mo.bspline import ClosedCubicBSpline, _bspline_basis
from mo.B_spline_mo.initialization import initialize_main_features


def _build_design_matrix(t: Tensor, n: int, device: torch.device) -> Tensor:
    M = t.shape[0]
    j = torch.floor(t).long() % n
    u = t - torch.floor(t)
    basis = _bspline_basis(u)
    A = torch.zeros(M, n, device=device, dtype=torch.float32)
    cols_base = j.unsqueeze(-1) - 1
    for b in range(4):
        A.scatter_add_(1, (cols_base + b) % n, basis[:, b:b + 1])
    return A


def _compute_pinv(A: Tensor, reg: float = 1e-4) -> Tensor:
    n = A.shape[1]
    AtA = A.T @ A
    eye = reg * torch.eye(n, device=A.device, dtype=A.dtype)
    L = torch.linalg.cholesky(AtA + eye)
    return torch.cholesky_solve(A.T, L)


def _outward_normals(V_ref: Tensor) -> Tensor:
    V_next = torch.roll(V_ref, -1, dims=0)
    area = 0.5 * torch.sum(
        V_ref[:, 0] * V_next[:, 1] - V_next[:, 0] * V_ref[:, 1]
    )
    sign = torch.where(area >= 0, torch.ones_like(area), -torch.ones_like(area))
    tang = torch.roll(V_ref, -1, dims=0) - torch.roll(V_ref, 1, dims=0)
    tang = tang / tang.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    normals = torch.stack([tang[:, 1], -tang[:, 0]], dim=-1) * sign
    return normals


def init_curves_from_target(
    target: Tensor,
    config,
    device: torch.device,
    ref_curves: Optional[List[Tensor]] = None,
) -> Tuple[List[ClosedCubicBSpline], List[dict]]:
    if ref_curves is None:
        ctrl_list = initialize_main_features(target, config.n_ctrl_pts, device)
    else:
        ctrl_list = [p.detach().to(device).float() for p in ref_curves]
    if not ctrl_list:
        raise ValueError("target has no contours to initialize B-spline curves from")

    curves: List[ClosedCubicBSpline] = []
    curves_data: List[dict] = []
    for ctrl in ctrl_list:
        curve = ClosedCubicBSpline(ctrl.detach().clone())
        curves.append(curve)
        n = curve.n
        M = n * int(config.samples_per_segment)
        t_samples = torch.linspace(
            0.0, float(n), M + 1, device=device, dtype=torch.float32
        )[:-1]
        V_ref = curve.evaluate(t_samples).detach()
        normals = _outward_normals(V_ref)
        A = _build_design_matrix(t_samples, n, device)
        pinv = _compute_pinv(A)
        curves_data.append({
            "n_ctrl_pts": int(n),
            "n_genes": int(M),
            "V_ref": V_ref,
            "normals": normals,
            "pinv": pinv,
        })
    return curves, curves_data


def rebuild_curves_from_genes(
    genes: Tensor,
    curves_data: List[dict],
) -> List[ClosedCubicBSpline]:
    curves: List[ClosedCubicBSpline] = []
    offset = 0
    for cd in curves_data:
        M = cd["n_genes"]
        g = genes[offset:offset + M]
        offset += M
        V = cd["V_ref"] + g.unsqueeze(-1) * cd["normals"]
        P = cd["pinv"] @ V
        curves.append(ClosedCubicBSpline(P, _clone=False))
    if offset != genes.numel():
        raise ValueError(
            f"gene vector has {genes.numel()} entries, expected {offset}"
        )
    return curves


def total_genes(curves_data: List[dict]) -> int:
    return int(sum(cd["n_genes"] for cd in curves_data))


def gene_bounds(
    curves_data: List[dict], max_disp_nm: float
) -> Tuple[Tensor, Tensor]:
    D = total_genes(curves_data)
    lower = torch.full((D,), -float(max_disp_nm))
    upper = torch.full((D,), float(max_disp_nm))
    return lower, upper


def init_population(
    n_genes: int,
    n_pop: int,
    device: torch.device,
    noise_std_nm: float,
    generator: Optional[torch.Generator] = None,
    bias_nm: float = 0.0,
) -> Tensor:
    pop = torch.zeros(n_pop, n_genes, device=device, dtype=torch.float32)
    n_bias = min(int(n_pop), 7)
    if n_bias % 2 == 0:
        n_bias -= 1
    if n_bias <= 0:
        n_bias = 1
    if n_bias == 1 or bias_nm <= 0:
        biases = torch.zeros(n_bias, device=device, dtype=torch.float32)
    else:
        biases = torch.linspace(
            -float(bias_nm), float(bias_nm), n_bias,
            device=device, dtype=torch.float32,
        )
    pop[:n_bias] = biases.unsqueeze(1)
    if n_pop > n_bias and noise_std_nm > 0:
        pick = torch.randint(
            0, n_bias, (n_pop - n_bias, 1), device=device,
            generator=generator,
        )
        noise = torch.randn(
            n_pop - n_bias, n_genes, device=device, generator=generator,
        )
        pop[n_bias:] = biases[pick.squeeze(1)].unsqueeze(1) + noise * float(
            noise_std_nm
        )
    return pop
