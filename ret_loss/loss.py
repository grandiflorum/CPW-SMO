
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from .edge_target import EdgeTarget
from .implicit_epe import ImplicitEPE


_DEFAULT_K_SAMPLES = 81


def _build_t_samples(
    max_search_nm: float,
    pixel_size_nm: float,
    K: int,
    device: torch.device,
) -> Tensor:
    max_search_px = max_search_nm / pixel_size_nm
    return torch.linspace(-max_search_px, max_search_px, K, device=device)




def epe_pw_loss_so(
    aerial_images: List[Tensor],
    dose_ratios: List[float],
    defocus_list_nm: List[float],
    edge_target: EdgeTarget,
    threshold: float = 0.3,
    tau: float = 10.0,
    epe_vio_nm: float = 1.0,
    pixel_size_nm: float = 1.0,
    max_search_nm: float = 200.0,
    K: int = _DEFAULT_K_SAMPLES,
    grad_scale: float = 1.0,
    target: Optional[Tensor] = None,
    mse_weight: float = 1.0,
    resist_steepness: float = 20.0,
    condition_weights: Optional[Sequence[float]] = None,
    w_epe_margin: float = 0.0,
) -> Tuple[Tensor, Tensor, Tensor]:
    C = len(aerial_images)
    H, W = aerial_images[0].shape
    device = aerial_images[0].device
    N = edge_target.num_points

    positions = edge_target.positions
    normals = edge_target.normals
    t_samples = _build_t_samples(max_search_nm, pixel_size_nm, K, device)

    total_loss = torch.tensor(0.0, device=device)
    dL_dI0 = torch.zeros(H, W, device=device)
    dL_dI2 = torch.zeros(H, W, device=device)

    for c in range(C):
        I_c = aerial_images[c]

        I_c_grad = I_c.detach().clone().requires_grad_(True)

        epes_nm = ImplicitEPE.apply(
            I_c_grad, positions, normals, t_samples,
            threshold, pixel_size_nm, max_search_nm,
        )

        over_by = torch.abs(epes_nm) - epe_vio_nm
        loss_c_epe = F.softplus(tau * over_by).sum()

        if condition_weights is not None:
            loss_c_epe = loss_c_epe * condition_weights[c]
        if w_epe_margin:
            loss_c_epe = loss_c_epe + w_epe_margin * torch.abs(epes_nm).sum()

        total_loss = total_loss + loss_c_epe.detach() / N

        loss_c_combined = loss_c_epe

        if target is not None:
            R_c = torch.sigmoid(resist_steepness * (I_c_grad - threshold))
            loss_c_mse_sum = F.mse_loss(R_c, target, reduction="sum")
            loss_c_combined = loss_c_combined + mse_weight * loss_c_mse_sum
            n_pixels = R_c.numel()
            total_loss = total_loss + mse_weight * loss_c_mse_sum.detach() / n_pixels

        grad_Ic = torch.autograd.grad(
            loss_c_combined, I_c_grad, retain_graph=False,
        )[0]

        dose_c = dose_ratios[c]
        z_c = defocus_list_nm[c]
        dL_dI0 = dL_dI0 + dose_c * grad_Ic
        dL_dI2 = dL_dI2 + dose_c * (z_c ** 2) * grad_Ic

    total_loss = total_loss / C

    if grad_scale != 1.0:
        dL_dI0 = dL_dI0 * grad_scale
        dL_dI2 = dL_dI2 * grad_scale

    return total_loss, dL_dI0, dL_dI2




def epe_pw_loss_mo(
    aerial_images: List[Tensor],
    edge_target: EdgeTarget,
    threshold: float = 0.3,
    tau: float = 10.0,
    epe_vio_nm: float = 1.0,
    pixel_size_nm: float = 1.0,
    max_search_nm: float = 200.0,
    K: int = _DEFAULT_K_SAMPLES,
    target: Optional[Tensor] = None,
    mse_weight: float = 1.0,
    resist_steepness: float = 20.0,
    condition_weights: Optional[Sequence[float]] = None,
    w_epe_margin: float = 0.0,
) -> Tensor:
    C = len(aerial_images)
    device = aerial_images[0].device
    N = edge_target.num_points

    positions = edge_target.positions
    normals = edge_target.normals
    t_samples = _build_t_samples(max_search_nm, pixel_size_nm, K, device)

    epes_all = []
    for I_c in aerial_images:
        epes_nm = ImplicitEPE.apply(
            I_c, positions, normals, t_samples,
            threshold, pixel_size_nm, max_search_nm,
        )
        epes_all.append(epes_nm)

    all_epes = torch.stack(epes_all)
    over_by = torch.abs(all_epes) - epe_vio_nm
    soft = F.softplus(tau * over_by)
    if condition_weights is not None:
        soft = soft * torch.as_tensor(
            condition_weights, device=device, dtype=soft.dtype
        ).reshape(-1, 1)
    total_loss = soft.sum()
    if w_epe_margin:
        total_loss = total_loss + w_epe_margin * torch.abs(all_epes).sum()

    if target is not None:
        for I_c in aerial_images:
            R_c = torch.sigmoid(resist_steepness * (I_c - threshold))
            total_loss = total_loss + mse_weight * F.mse_loss(R_c, target, reduction="sum")

    return total_loss
