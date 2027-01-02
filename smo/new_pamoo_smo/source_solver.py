
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from imaging.aerial import compute_aerial_image
from ret_loss import epe_pw_loss_so
from so.doe_so.adjoint import (
    _coarsen_for_adjoint,
    compute_adjoint_source_gradient_batched,
)
from so.doe_so.symmetry import symmetrize_source
from smo.pamoo_smo.pamoo_solver import solve_pamoo_weights


def per_condition_adjoints(
    I0: Tensor,
    I2: Tensor,
    doses: List[float],
    defocuses: List[float],
    edge_target,
    target: Tensor,
    config,
) -> Tuple[List[float], List[Tensor], List[Tensor]]:
    losses: List[float] = []
    dL_dI0_list: List[Tensor] = []
    dL_dI2_list: List[Tensor] = []
    H, W = target.shape
    adj_scale = 1.0 / float(H * W)
    cond_weights = getattr(config.mo, "condition_weights", None)
    for idx, (dose, defocus) in enumerate(zip(doses, defocuses)):
        aerial = compute_aerial_image(
            I0, I2, dose_ratio=float(dose), defocus_nm=float(defocus),
        )
        loss_c, dL0, dL2 = epe_pw_loss_so(
            [aerial], [float(dose)], [float(defocus)], edge_target,
            threshold=config.mo.resist_threshold,
            tau=config.pw.tau,
            epe_vio_nm=config.pw.epe_vio_nm,
            pixel_size_nm=config.mo.pixel_size_nm,
            max_search_nm=config.pw.max_search_nm,
            K=config.pw.K_samples,
            grad_scale=1.0,
            target=target,
            mse_weight=config.pw.mse_weight,
            resist_steepness=config.mo.loss_resist_steepness,
            w_epe_margin=config.pw.w_epe_margin,
        )
        value = float(loss_c.detach().item())
        if not torch.isfinite(loss_c.detach()).all():
            value = 0.0
        if cond_weights is not None:
            w = float(cond_weights[idx])
            value *= w
            dL0 = dL0 * w
            dL2 = dL2 * w
        losses.append(value)
        dL_dI0_list.append((dL0 * adj_scale).detach())
        dL_dI2_list.append((dL2 * adj_scale).detach())
    return losses, dL_dI0_list, dL_dI2_list


def source_gradient_pamoo(
    I0: Tensor,
    I2: Tensor,
    mask_spectrum: Tensor,
    so_opt,
    config,
    doses: List[float],
    defocuses: List[float],
    edge_target,
    target: Tensor,
    stride: int,
    warm_start: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Dict[str, float]]:
    losses, dL_dI0_list, dL_dI2_list = per_condition_adjoints(
        I0, I2, doses, defocuses, edge_target, target, config,
    )

    coarse_i0: List[Tensor] = []
    coarse_i2: List[Tensor] = []
    coarse_mask = mask_spectrum
    pixel_nm = config.mo.pixel_size_nm * stride
    for dL0, dL2 in zip(dL_dI0_list, dL_dI2_list):
        c0, c2, coarse_mask, pixel_nm = _coarsen_for_adjoint(
            dL0, dL2, mask_spectrum, config.mo.pixel_size_nm, stride,
        )
        coarse_i0.append(c0)
        coarse_i2.append(c2)

    dL_dS_list = compute_adjoint_source_gradient_batched(
        coarse_i0, coarse_i2, coarse_mask, pixel_nm,
        so_opt.fx_hop, so_opt.fy_hop,
        config.wavelength_nm, config.na, config.n_medium,
        sigma_max=config.sigma_max,
        batch_size=config.adjoint_batch_size,
    )

    source_raw = so_opt.forward_source()
    source_sym = symmetrize_source(source_raw)
    so_opt.source = source_sym

    K = len(dL_dS_list)
    grads: List[Tensor] = []
    for k in range(K):
        dL_dS_raw = symmetrize_source(dL_dS_list[k])
        retain = k < K - 1
        (grad_k,) = torch.autograd.grad(
            source_sym, so_opt.phase_q1,
            grad_outputs=dL_dS_raw,
            retain_graph=retain,
            create_graph=False,
        )
        if torch.isnan(grad_k).any() or torch.isinf(grad_k).any():
            grad_k = torch.zeros_like(grad_k)
        grads.append(grad_k)

    losses_t = torch.tensor(
        losses, device=grads[0].device, dtype=torch.float32,
    )
    weights = solve_pamoo_weights(
        losses=losses_t,
        grads=grads,
        gamma=float(config.pamoo_gamma),
        reg_relative=float(getattr(config, "pamoo_reg_relative", 0.1)),
        n_iters=int(config.pamoo_n_iters),
        warm_start=warm_start,
    )
    blend = float(getattr(config, "pamoo_mo_blend", 1.0))
    if blend < 1.0:
        uniform = torch.full_like(weights, 1.0 / weights.numel())
        weights = (1.0 - blend) * uniform + blend * weights
    combined = sum(weights[k] * grads[k] for k in range(K))
    combined = combined.detach()
    if torch.isnan(combined).any() or torch.isinf(combined).any():
        combined = torch.zeros_like(combined)

    combined_loss = float((weights * losses_t).sum().item())
    entropy = float(-(weights * (weights + 1e-12).log()).sum().item())
    diag = {
        "combined_loss": combined_loss,
        "weight_entropy": entropy,
        "||dphi||": float(combined.norm().item()),
        "weights": weights.detach().cpu().tolist(),
        "losses": losses,
    }
    return combined, weights.detach(), diag
