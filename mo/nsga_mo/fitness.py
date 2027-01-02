
import os
import sys
from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

_proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_hopkins_root = os.path.join(_proj_root, "lithosim", "gen_hopkins")
for _p in (_proj_root, _hopkins_root):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from imaging.aerial import compute_aerial_image, compute_intensity, working_stride
from mo.B_spline_mo.polygon_ft import mask_spectrum_from_curves
from ret_loss.implicit_epe import ImplicitEPE

from .encoding import rebuild_curves_from_genes


@dataclass
class EvalContext:

    H: int
    W: int
    h: int
    w: int
    stride: int
    pixel: float
    target_coarse: Tensor
    positions: Tensor
    normals: Tensor
    t_samples: Tensor
    conditions: List[Tuple[float, float]]


def prepare_context(config, target: Tensor, edge_target) -> EvalContext:
    H, W = target.shape
    stride = working_stride(
        H, W, config.pixel_size_nm, config.working_pixel_nm,
    )
    pixel = float(config.pixel_size_nm) * stride
    h, w = H // stride, W // stride
    if stride > 1:
        target_coarse = F.avg_pool2d(
            target.float()[None, None], stride, stride,
        )[0, 0]
    else:
        target_coarse = target.float()
    max_search_px = float(config.pw.max_search_nm) / pixel
    t_samples = torch.linspace(
        -max_search_px, max_search_px, int(config.pw.K_samples),
        device=target.device,
    )
    return EvalContext(
        H=H, W=W, h=h, w=w, stride=stride, pixel=pixel,
        target_coarse=target_coarse,
        positions=edge_target.positions / float(stride),
        normals=edge_target.normals,
        t_samples=t_samples,
        conditions=[(float(d), float(z)) for d, z in config.pw.process_conditions],
    )


@torch.no_grad()
def evaluate_objectives(
    population: Tensor,
    curves_data: List[dict],
    context: EvalContext,
    socs0,
    socs2,
    config,
) -> Tensor:
    N = population.shape[0]
    C = len(context.conditions)
    objectives = torch.zeros(N, C, device=population.device, dtype=torch.float32)

    pw = config.pw
    tau = float(pw.tau)
    epe_vio = float(pw.epe_vio_nm)
    w_margin = float(getattr(pw, "w_epe_margin", 0.0))
    mse_weight = float(pw.mse_weight)
    steep = float(config.loss_resist_steepness)
    threshold = float(config.resist_threshold)
    n_full_pixels = float(context.H * context.W)

    for i in range(N):
        curves = rebuild_curves_from_genes(population[i], curves_data)
        spectrum = mask_spectrum_from_curves(
            curves, context.h, context.w, context.pixel,
            config.wavelength_nm, config.na, config.freq_margin,
            config.samples_per_segment,
        )
        I0 = compute_intensity(
            spectrum, socs0, context.pixel,
            config.wavelength_nm, config.na,
        )
        I2 = compute_intensity(
            spectrum, socs2, context.pixel,
            config.wavelength_nm, config.na,
        )
        for c, (dose, defocus) in enumerate(context.conditions):
            aerial = compute_aerial_image(I0, I2, dose, defocus)
            epes = ImplicitEPE.apply(
                aerial, context.positions, context.normals,
                context.t_samples, threshold, context.pixel,
                float(pw.max_search_nm),
            )
            loss = F.softplus(tau * (epes.abs() - epe_vio)).sum()
            if w_margin:
                loss = loss + w_margin * epes.abs().sum()
            if mse_weight:
                resist = torch.sigmoid(steep * (aerial - threshold))
                diff = resist - context.target_coarse
                loss = loss + mse_weight * diff.square().mean() * n_full_pixels
            objectives[i, c] = loss
    return objectives
