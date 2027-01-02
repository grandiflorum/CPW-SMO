
from typing import List, Optional
import warnings

import torch
from torch import Tensor


def project_simplex(v: Tensor, z: float = 1.0) -> Tensor:
    K = v.numel()
    if K == 0:
        return v
    if K == 1:
        return torch.full_like(v, z)

    u, _ = torch.sort(v, descending=True)
    css = torch.cumsum(u, dim=0)
    theta = (css - z) / torch.arange(1, K + 1, device=v.device, dtype=v.dtype)
    mask = u > theta
    rho = mask.long().sum().clamp(min=1)
    theta_star = (css[rho - 1] - z) / rho.float()
    return torch.clamp(v - theta_star, min=0.0)


def _build_gram_matrix(grads: List[Tensor]) -> Tensor:
    K = len(grads)
    flat_raw = []
    nan_mask = torch.zeros(K, dtype=torch.bool)
    for i, g in enumerate(grads):
        f = g.detach().flatten()
        if torch.isnan(f).any() or torch.isinf(f).any():
            nan_mask[i] = True
            f = torch.zeros_like(f)
        flat_raw.append(f)

    norms = torch.tensor([f.norm() for f in flat_raw])
    eps = 1e-30
    flat = [f / (n + eps) for f, n in zip(flat_raw, norms)]

    device = flat[0].device
    G = torch.zeros(K, K, device=device)
    for i in range(K):
        G[i, i] = flat[i].dot(flat[i])
        for j in range(i + 1, K):
            dot = flat[i].dot(flat[j])
            G[i, j] = dot
            G[j, i] = dot
    return G, nan_mask, norms


def _power_iteration(G: Tensor, n_iters: int = 20) -> Tensor:
    K = G.shape[0]
    v = torch.randn(K, device=G.device, dtype=G.dtype)
    for _ in range(n_iters):
        v = G @ v
        v_norm = v.norm()
        if v_norm > 1e-30:
            v = v / v_norm
    Gv = G @ v
    lam = torch.dot(v, Gv) / torch.dot(v, v)
    return lam


def solve_pamoo_weights(
    losses: Tensor,
    grads: List[Tensor],
    eta: float = 1.0,
    gamma: float = 10.0,
    reg_relative: float = 1e-1,
    n_iters: int = 500,
    tol: float = 1e-7,
    warm_start: Optional[Tensor] = None,
) -> Tensor:
    K = len(grads)
    if K == 0:
        return torch.tensor([])
    if K == 1:
        return torch.ones(1, device=losses.device)

    delta = losses.detach().to(dtype=torch.float32)

    losses_nan = torch.isnan(delta).any() or torch.isinf(delta).any()
    G_corr, nan_mask, _norms = _build_gram_matrix(grads)
    grads_nan = nan_mask.any().item()

    if losses_nan or grads_nan:
        msg = []
        if losses_nan:
            msg.append("losses")
        if grads_nan:
            msg.append(f"{nan_mask.sum().item()}/{K} grads")
        warnings.warn(
            f"PAMOO: NaN/inf detected in {', '.join(msg)}. "
            f"Falling back to uniform weights."
        )
        return torch.full((K,), 1.0 / K, device=delta.device, dtype=torch.float32)

    delta_max = delta.max().clamp(min=1e-30)
    delta_norm = delta / delta_max

    G_reg = G_corr + reg_relative * torch.eye(K, device=G_corr.device, dtype=G_corr.dtype)

    lr_qp = 1.0 / (2.0 * gamma + 1e-30)

    if warm_start is not None:
        w = warm_start.clone().detach().to(dtype=torch.float32, device=G_corr.device)
        w = project_simplex(w)
    else:
        w = torch.full((K,), 1.0 / K, device=G_corr.device, dtype=torch.float32)

    for _ in range(n_iters):
        grad = 2.0 * gamma * (G_reg @ w) - 2.0 * delta_norm
        if torch.isnan(grad).any() or torch.isinf(grad).any():
            return torch.full((K,), 1.0 / K, device=delta.device, dtype=torch.float32)
        w_new = project_simplex(w - lr_qp * grad)
        if torch.isnan(w_new).any():
            return torch.full((K,), 1.0 / K, device=delta.device, dtype=torch.float32)
        change = (w_new - w).abs().max().item()
        w = w_new
        if change < tol:
            break

    return w
