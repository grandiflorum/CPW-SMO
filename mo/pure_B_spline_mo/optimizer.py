
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from mo.B_spline_mo.constraints import compute_shape_energy
from mo.B_spline_mo.optimizer import (
    _forward_epe,
    _maybe_redistribute,
    _save_image,
    _setup_hopkins_import,
)

from .config import PureBSplineMOConfig
from .initialization import build_mask_model

_MAX_GRAD_NORM = 100.0


def _forward_epe_weighted(
    mask_model,
    target: Tensor,
    doses,
    defocuses,
    socs0,
    socs2,
    config: PureBSplineMOConfig,
    edge_target,
    condition_weights,
    curves_override=None,
):
    from imaging.aerial import (
        compute_aerial_image,
        compute_intensity,
        fourier_upsample,
        working_stride,
    )
    from mo.B_spline_mo.polygon_ft import mask_spectrum_from_curves
    from ret_loss.implicit_epe import ImplicitEPE
    from ret_loss.loss import _build_t_samples

    stride = working_stride(
        mask_model.H, mask_model.W, mask_model.pixel_size_nm,
        config.working_pixel_nm,
    )
    pixel_nm = mask_model.pixel_size_nm * stride
    if curves_override is not None:
        mask_spectrum = mask_spectrum_from_curves(
            curves_override, mask_model.H // stride, mask_model.W // stride,
            pixel_nm, mask_model.wavelength_nm, mask_model.na,
            mask_model.freq_margin, mask_model.samples_per_segment,
        )
    elif stride > 1:
        mask_spectrum = mask_spectrum_from_curves(
            list(mask_model.curves), mask_model.H // stride,
            mask_model.W // stride, pixel_nm, mask_model.wavelength_nm,
            mask_model.na, mask_model.freq_margin,
            mask_model.samples_per_segment,
        )
    else:
        mask_spectrum = mask_model()

    I0 = fourier_upsample(
        compute_intensity(
            mask_spectrum, socs0, pixel_nm, config.wavelength_nm, config.na,
        ),
        mask_model.H, mask_model.W,
    )
    I2 = fourier_upsample(
        compute_intensity(
            mask_spectrum, socs2, pixel_nm, config.wavelength_nm, config.na,
        ),
        mask_model.H, mask_model.W,
    )

    t_samples = _build_t_samples(
        config.pw.max_search_nm, config.pixel_size_nm, 81, target.device,
    )
    loss = torch.zeros((), device=target.device)
    epe_raw = 0.0
    mse_raw = 0.0
    idx = 0
    for dose in doses:
        for defocus in defocuses:
            w = float(condition_weights[idx])
            idx += 1
            aerial = compute_aerial_image(
                I0, I2,
                dose_ratio=dose.item() if isinstance(dose, Tensor) else float(dose),
                defocus_nm=defocus.item() if isinstance(defocus, Tensor) else float(defocus),
            )
            epes = ImplicitEPE.apply(
                aerial, edge_target.positions, edge_target.normals,
                t_samples, config.resist_threshold, config.pixel_size_nm,
                config.pw.max_search_nm,
            )
            over_by = torch.abs(epes) - config.pw.epe_vio_nm
            c_epe = F.softplus(config.pw.tau * over_by).sum()
            if config.pw.w_epe_margin:
                c_epe = c_epe + config.pw.w_epe_margin * torch.abs(epes).sum()
            c_loss = c_epe
            if target is not None:
                R_c = torch.sigmoid(
                    config.loss_resist_steepness * (aerial - config.resist_threshold)
                )
                c_mse = F.mse_loss(R_c, target, reduction="sum")
                c_loss = c_loss + config.pw.mse_weight * c_mse
                mse_raw += w * config.pw.mse_weight * c_mse.item()
            loss = loss + w * c_loss
            epe_raw += w * c_epe.item()
    return loss, I0, I2, epe_raw, mse_raw


def optimize_pure_mask(
    socs0,
    socs2,
    mask_model,
    edge_target,
    target: Tensor,
    config: PureBSplineMOConfig,
    device: torch.device,
    *,
    iterations: Optional[int] = None,
    verbose: bool = False,
) -> List[Dict]:
    if iterations is None:
        iterations = config.mo_outer_iters * config.mo_inner_iters

    doses = torch.tensor(config.pw.doses, device=device)
    defocuses = torch.tensor(config.pw.defocuses_nm, device=device)

    optimizer = torch.optim.Adam(
        mask_model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    history: List[Dict] = []
    t_start = time.time()
    log_every = max(1, int(config.save_interval))

    for iteration in range(iterations):
        optimizer.zero_grad()

        redist_curves = _maybe_redistribute(mask_model, iteration, config)
        if getattr(config, "condition_weights", None) is not None:
            epe_loss, I0, I2, epe_val, mse_val = _forward_epe_weighted(
                mask_model, target, doses, defocuses,
                socs0, socs2, config, edge_target,
                condition_weights=config.condition_weights,
                curves_override=redist_curves,
            )
        else:
            epe_loss, I0, I2, epe_val, mse_val = _forward_epe(
                mask_model, target, doses, defocuses,
                socs0, socs2, config, edge_target,
                curves_override=redist_curves,
            )
        active_curves = (
            redist_curves if redist_curves is not None
            else list(mask_model.curves)
        )
        shape_e = compute_shape_energy(
            active_curves, config.w_tension, config.w_bend,
        )
        loss = epe_loss + shape_e

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            mask_model.parameters(), max_norm=_MAX_GRAD_NORM,
        )
        optimizer.step()

        metrics = {
            "iteration": iteration,
            "loss": float(loss.item()),
            "epe": float(epe_val),
            "mse": float(mse_val),
            "shape": float(shape_e.item()),
        }
        history.append(metrics)

        if verbose and (iteration == 0 or (iteration + 1) % log_every == 0):
            elapsed = time.time() - t_start
            print(
                f"  [{iteration + 1:4d}/{iterations}] "
                f"loss={metrics['loss']:.4f} (epe={metrics['epe']:.4f} "
                f"mse={metrics['mse']:.4f} shape={metrics['shape']:.4f}) "
                f"t={elapsed:.1f}s"
            )

    if verbose:
        elapsed = time.time() - t_start
        print(f"\nPure B-spline optimization finished in {elapsed:.1f}s")

    return history


def run_optimization(
    config: PureBSplineMOConfig,
    target: Tensor,
    source_path: str,
    device: torch.device,
) -> tuple:
    _setup_hopkins_import()

    from so.doe_so.source_io import socs_from_png_source
    from ret_loss import extract_edges_general

    socs0, socs2 = socs_from_png_source(
        source_path, config,
        config.n_kernels_socs0, config.n_kernels_socs2, device,
        sigma_max=float(getattr(config, "sigma_max", 1.0)),
    )

    mask_model = build_mask_model(target, config, device)
    print(f"  Main features: {len(mask_model.curves)}")

    edge_target = extract_edges_general(
        target, num_points=config.pw.num_points, device=device,
    )
    print(f"  {edge_target.num_points} evaluation points placed")

    history = optimize_pure_mask(
        socs0, socs2, mask_model, edge_target, target,
        config, device, verbose=True,
    )

    if config.save_dir:
        _save_final(
            Path(config.save_dir), mask_model, target, config,
            socs0, socs2, history, device,
        )

    return mask_model, history


def _save_final(
    save_dir: Path,
    mask_model,
    target: Tensor,
    config: PureBSplineMOConfig,
    socs0,
    socs2,
    history: List[Dict],
    device: torch.device,
) -> None:
    from imaging.aerial import (
        compute_aerial_image,
        compute_intensity,
        fourier_upsample,
        working_stride,
    )
    from imaging.resist import sigmoid_threshold
    from mo.B_spline_mo.polygon_ft import mask_spectrum_from_curves

    save_dir.mkdir(parents=True, exist_ok=True)
    H, W = target.shape
    stride = working_stride(
        H, W, config.pixel_size_nm, config.working_pixel_nm,
    )
    pixel = config.pixel_size_nm * stride

    mask_np = mask_model.render_mask()
    if not set(np.unique(mask_np)).issubset({0.0, 1.0}):
        raise RuntimeError("pure B-spline mask render is not binary")
    _save_image(mask_np, save_dir / "mask_final.png", "Mask", "gray")

    with torch.no_grad():
        spectrum = mask_spectrum_from_curves(
            list(mask_model.curves), H // stride, W // stride, pixel,
            mask_model.wavelength_nm, mask_model.na, mask_model.freq_margin,
            mask_model.samples_per_segment,
        )
        I0 = fourier_upsample(
            compute_intensity(
                spectrum, socs0, pixel, config.wavelength_nm, config.na,
            ),
            H, W,
        )
        I2 = fourier_upsample(
            compute_intensity(
                spectrum, socs2, pixel, config.wavelength_nm, config.na,
            ),
            H, W,
        )
        aerial = compute_aerial_image(I0, I2, dose_ratio=1.0, defocus_nm=0.0)
        resist = sigmoid_threshold(
            aerial, config.resist_threshold, config.resist_steepness,
        )
    _save_image(resist.cpu().numpy(), save_dir / "resist_final.png", "Resist", "inferno")
    _save_image(aerial.cpu().numpy(), save_dir / "aerial_final.png", "Aerial", "inferno")
    _save_image(target.detach().cpu().numpy(), save_dir / "target.png", "Target", "gray")
    with open(save_dir / "history.json", "w") as handle:
        json.dump(history, handle, indent=2)
