
import time
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from imaging.aerial import (
    compute_aerial_image,
    compute_intensity,
    fourier_upsample,
    working_stride,
)
from mo.B_spline_mo.constraints import compute_shape_energy
from mo.B_spline_mo.optimizer import _maybe_redistribute
from mo.B_spline_mo.polygon_ft import mask_spectrum_from_curves
from ret_loss.implicit_epe import ImplicitEPE
from ret_loss.loss import _build_t_samples
from smo.pamoo_smo.pamoo_solver import solve_pamoo_weights

_MAX_GRAD_NORM = 100.0


def _forward_aerials(
    mask_model,
    doses: Tensor,
    defocuses: Tensor,
    socs0,
    socs2,
    config,
    curves_override=None,
):
    stride = working_stride(
        mask_model.H, mask_model.W, mask_model.pixel_size_nm,
        config.working_pixel_nm,
    )
    pixel_nm = mask_model.pixel_size_nm * stride
    curves = (
        curves_override if curves_override is not None
        else list(mask_model.curves)
    )
    if curves_override is not None or stride > 1:
        mask_spectrum = mask_spectrum_from_curves(
            curves, mask_model.H // stride, mask_model.W // stride,
            pixel_nm, mask_model.wavelength_nm, mask_model.na,
            mask_model.freq_margin, mask_model.samples_per_segment,
        )
    else:
        mask_spectrum = mask_model()
    I0 = fourier_upsample(
        compute_intensity(
            mask_spectrum, socs0, pixel_nm,
            config.wavelength_nm, config.na,
        ),
        mask_model.H, mask_model.W,
    )
    I2 = fourier_upsample(
        compute_intensity(
            mask_spectrum, socs2, pixel_nm,
            config.wavelength_nm, config.na,
        ),
        mask_model.H, mask_model.W,
    )
    aerials = []
    for dose in doses:
        for defocus in defocuses:
            aerials.append(compute_aerial_image(
                I0, I2,
                dose_ratio=(
                    float(dose.item()) if isinstance(dose, Tensor) else float(dose)
                ),
                defocus_nm=(
                    float(defocus.item()) if isinstance(defocus, Tensor)
                    else float(defocus)
                ),
            ))
    return I0, I2, aerials


def _condition_loss(
    aerial: Tensor,
    edge_target,
    target: Tensor,
    config,
    t_samples: Tensor,
):
    epes = ImplicitEPE.apply(
        aerial, edge_target.positions, edge_target.normals, t_samples,
        config.resist_threshold, config.pixel_size_nm,
        config.pw.max_search_nm,
    )
    over_by = torch.abs(epes) - config.pw.epe_vio_nm
    loss_epe = F.softplus(config.pw.tau * over_by).sum()
    if config.pw.w_epe_margin:
        loss_epe = loss_epe + config.pw.w_epe_margin * torch.abs(epes).sum()

    n_points = max(int(edge_target.num_points), 1)
    loss_value = loss_epe.detach() / n_points
    mse_value = 0.0
    loss = loss_epe
    if target is not None:
        R_c = torch.sigmoid(
            config.loss_resist_steepness * (aerial - config.resist_threshold)
        )
        loss_mse = F.mse_loss(R_c, target, reduction="sum")
        loss = loss + config.pw.mse_weight * loss_mse
        mse_value = float(loss_mse.detach().item() / max(R_c.numel(), 1))
        loss_value = loss_value + config.pw.mse_weight * mse_value
    return loss, float(loss_value.item()), mse_value


def optimize_pure_mask_pamoo(
    socs0,
    socs2,
    mask_model,
    edge_target,
    target: Tensor,
    config,
    device: torch.device,
    *,
    iterations: Optional[int] = None,
    pamoo_gamma: float = 10.0,
    pamoo_n_iters: int = 500,
    pamoo_blend: float = 1.0,
    pamoo_reg_relative: float = 0.1,
    pamoo_raw_losses: bool = False,
    verbose: bool = False,
) -> List[Dict]:
    if iterations is None:
        iterations = config.mo_outer_iters * config.mo_inner_iters

    doses = torch.tensor(config.pw.doses, device=device)
    defocuses = torch.tensor(config.pw.defocuses_nm, device=device)
    t_samples = _build_t_samples(
        config.pw.max_search_nm, config.pixel_size_nm, 81, device,
    )
    params = list(mask_model.parameters())
    optimizer = torch.optim.Adam(
        params, lr=config.lr, weight_decay=config.weight_decay,
    )
    warm_start = None
    history: List[Dict] = []
    t_start = time.time()
    log_every = max(1, int(config.save_interval))

    for iteration in range(iterations):
        optimizer.zero_grad()
        redist_curves = _maybe_redistribute(mask_model, iteration, config)
        active_curves = (
            redist_curves if redist_curves is not None
            else list(mask_model.curves)
        )
        shape_e = compute_shape_energy(
            active_curves, config.w_tension, config.w_bend,
        )
        if shape_e.requires_grad:
            shape_grads = torch.autograd.grad(
                shape_e, params, allow_unused=True, retain_graph=True,
                create_graph=False,
            )
        else:
            shape_grads = [None] * len(params)

        _, _, aerials = _forward_aerials(
            mask_model, doses, defocuses, socs0, socs2, config,
            curves_override=redist_curves,
        )

        losses_vals: List[float] = []
        epe_vals: List[float] = []
        mse_vals: List[float] = []
        grads_flat: List[Tensor] = []
        cond_weights = getattr(config, "condition_weights", None)
        for idx, aerial in enumerate(aerials):
            loss_c, loss_val, mse_val = _condition_loss(
                aerial, edge_target, target, config, t_samples,
            )
            if cond_weights is not None:
                w = float(cond_weights[idx])
                loss_c = loss_c * w
                loss_val *= w
                mse_val *= w
            retain = idx < len(aerials) - 1
            grads = torch.autograd.grad(
                loss_c, params, retain_graph=retain, create_graph=False,
                allow_unused=False,
            )
            grads_flat.append(torch.cat([g.reshape(-1) for g in grads]))
            losses_vals.append(
                float(loss_c.detach().item()) if pamoo_raw_losses else loss_val
            )
            mse_vals.append(mse_val)
            epe_vals.append(loss_val - config.pw.mse_weight * mse_val)

        losses_t = torch.tensor(
            losses_vals, device=device, dtype=torch.float32,
        )
        weights = solve_pamoo_weights(
            losses=losses_t,
            grads=grads_flat,
            gamma=float(pamoo_gamma),
            reg_relative=float(pamoo_reg_relative),
            n_iters=int(pamoo_n_iters),
            warm_start=warm_start,
        )
        if pamoo_blend < 1.0:
            uniform = torch.full_like(weights, 1.0 / weights.numel())
            weights = (1.0 - float(pamoo_blend)) * uniform + float(pamoo_blend) * weights
        warm_start = weights.detach().clone()
        combined_flat = sum(
            weights[k] * grads_flat[k] for k in range(len(grads_flat))
        )

        offset = 0
        for param, shape_g in zip(params, shape_grads):
            n = param.numel()
            grad = combined_flat[offset:offset + n].reshape(param.shape).clone()
            offset += n
            if shape_g is not None:
                grad = grad + shape_g
            param.grad = grad
        if offset != combined_flat.numel():
            raise RuntimeError("PAMOO gradient packing mismatch")
        torch.nn.utils.clip_grad_norm_(params, max_norm=_MAX_GRAD_NORM)
        optimizer.step()

        combined_loss = float((weights * losses_t).sum().item())
        metrics = {
            "iteration": iteration,
            "loss": combined_loss,
            "epe": float(sum(epe_vals) / max(len(epe_vals), 1)),
            "mse": float(sum(mse_vals) / max(len(mse_vals), 1)),
            "shape": float(shape_e.item()),
            "weight_entropy": float(
                -(weights * (weights + 1e-12).log()).sum().item()
            ),
        }
        history.append(metrics)

        if verbose and (iteration == 0 or (iteration + 1) % log_every == 0):
            elapsed = time.time() - t_start
            print(
                f"  [{iteration + 1:4d}/{iterations}] "
                f"loss={metrics['loss']:.4f} "
                f"epe={metrics['epe']:.4f} mse={metrics['mse']:.4f} "
                f"shape={metrics['shape']:.4f} "
                f"w_ent={metrics['weight_entropy']:.3f} t={elapsed:.1f}s"
            )

    if verbose:
        elapsed = time.time() - t_start
        print(f"\nPAMOO pure B-spline optimization finished in {elapsed:.1f}s")
    return history
