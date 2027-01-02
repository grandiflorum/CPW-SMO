
from typing import List, Sequence, Tuple

import torch
from torch import Tensor

from mo.B_spline_mo.constraints import compute_shape_energy
from mo.B_spline_mo.mask_model import BSplineMask
from mo.B_spline_mo.optimizer import _forward_epe

from .params import curves_from_flat_shapes


def _lower_loss(
    flat: Tensor,
    shapes: Sequence[Tuple[int, ...]],
    proto_model: BSplineMask,
    socs0,
    socs2,
    target: Tensor,
    edge_target,
    config,
    doses: Tensor,
    defocuses: Tensor,
) -> Tensor:
    curves = curves_from_flat_shapes(flat, shapes)
    model = BSplineMask(
        curves,
        proto_model.H,
        proto_model.W,
        proto_model.pixel_size_nm,
        proto_model.wavelength_nm,
        proto_model.na,
        proto_model.freq_margin,
        proto_model.samples_per_segment,
    )
    condition_weights = getattr(config, "condition_weights", None)
    if condition_weights is not None:
        from mo.pure_B_spline_mo.optimizer import _forward_epe_weighted

        epe_loss, _, _, _, _ = _forward_epe_weighted(
            model, target, doses, defocuses, socs0, socs2, config,
            edge_target, condition_weights=condition_weights,
        )
    else:
        epe_loss, _, _, _, _ = _forward_epe(
            model, target, doses, defocuses, socs0, socs2, config, edge_target,
        )
    shape_e = compute_shape_energy(curves, config.w_tension, config.w_bend)
    return epe_loss + shape_e


def gradient_flat(
    flat: Tensor,
    shapes: Sequence[Tuple[int, ...]],
    proto_model: BSplineMask,
    socs0,
    socs2,
    target: Tensor,
    edge_target,
    config,
    doses: Tensor,
    defocuses: Tensor,
) -> Tensor:
    leaf = flat.detach().clone().requires_grad_(True)
    loss = _lower_loss(
        leaf, shapes, proto_model, socs0, socs2, target, edge_target,
        config, doses, defocuses,
    )
    grad = torch.autograd.grad(loss, leaf)[0]
    return grad.detach()


def hessian_vector_product(
    flat: Tensor,
    v: Tensor,
    shapes: Sequence[Tuple[int, ...]],
    proto_model: BSplineMask,
    socs0,
    socs2,
    target: Tensor,
    edge_target,
    config,
    doses: Tensor,
    defocuses: Tensor,
    eps_nm: float = 0.05,
    loss_scale: float = 1.0,
) -> Tensor:
    v_norm = float(v.norm().item())
    if v_norm < 1e-12:
        return torch.zeros_like(flat)
    eps = float(eps_nm) / v_norm
    v2 = v.reshape(flat.shape)
    grad_plus = gradient_flat(
        flat + eps * v2, shapes, proto_model, socs0, socs2, target,
        edge_target, config, doses, defocuses,
    )
    grad_minus = gradient_flat(
        flat - eps * v2, shapes, proto_model, socs0, socs2, target,
        edge_target, config, doses, defocuses,
    )
    return ((grad_plus - grad_minus) / (2.0 * eps)) * float(loss_scale)


def estimate_lambda_max(
    flat: Tensor,
    proto_model: BSplineMask,
    socs0,
    socs2,
    target: Tensor,
    edge_target,
    config,
    doses: Tensor,
    defocuses: Tensor,
    n_iters: int = 5,
    eps_nm: float = 0.05,
    loss_scale: float = 1.0,
) -> float:
    shapes = [tuple(c.ctrl_pts.shape) for c in proto_model.curves]
    device = flat.device
    u = torch.randn(flat.numel(), device=device, dtype=torch.float32)
    u = u / u.norm()

    lam_est = 0.0
    for _ in range(n_iters):
        w = hessian_vector_product(
            flat, u, shapes, proto_model, socs0, socs2, target, edge_target,
            config, doses, defocuses, eps_nm=eps_nm, loss_scale=loss_scale,
        )
        lam_est = float(torch.dot(u, w).item())
        w_norm = w.norm()
        if float(w_norm.item()) > 1e-12:
            u = w / w_norm

    return max(lam_est, 1e-8)
