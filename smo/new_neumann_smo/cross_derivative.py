
import torch
from torch import Tensor

from mo.B_spline_mo.polygon_ft import mask_spectrum_from_curves
from so.doe_so.adjoint import (
    _build_mask_freq_hopkins,
    _coarsen_for_adjoint,
)
from so.doe_so.symmetry import symmetrize_source
from smo.neumann_smo.cross_derivative import _cross_tcc0, _cross_tcc2

from .params import curves_from_flat_shapes, curve_shapes, pack_control_points

_DEFAULT_SPECTRUM_EPS_NM = 0.1


def directional_spectrum(
    model,
    v_flat: Tensor,
    config,
    H: int,
    W: int,
    stride: int = 1,
    eps_nm: float = _DEFAULT_SPECTRUM_EPS_NM,
) -> Tensor:
    shapes = curve_shapes(model)
    h, w = H // stride, W // stride
    pixel = config.pixel_size_nm * stride
    theta = pack_control_points(model, detach=True).detach().float()
    v = v_flat.detach().float().reshape(-1)
    v_norm = float(v.norm().item())
    if v_norm < 1e-12:
        return torch.zeros(h, w, dtype=torch.complex64, device=theta.device)
    u = v / v_norm

    def spec(flat: Tensor) -> Tensor:
        curves = curves_from_flat_shapes(flat, shapes)
        with torch.no_grad():
            return mask_spectrum_from_curves(
                curves, h, w, pixel, config.wavelength_nm, config.na,
                config.freq_margin, config.polygon_samples_per_segment,
            )

    eps = float(eps_nm)
    tangent = (spec(theta + eps * u) - spec(theta - eps * u)) / (2.0 * eps)
    return (tangent * v_norm).to(torch.complex64)


def compute_cross_derivative(
    v_flat: Tensor,
    mask_model,
    dL_dI0: Tensor,
    dL_dI2: Tensor,
    so_opt,
    config,
    H: int,
    W: int,
    stride: int = 1,
    batch_size: int = 16,
    spectrum_eps_nm: float = _DEFAULT_SPECTRUM_EPS_NM,
) -> Tensor:
    device = dL_dI0.device

    with torch.no_grad():
        M_full = mask_spectrum_from_curves(
            list(mask_model.curves), H, W, config.pixel_size_nm,
            config.wavelength_nm, config.na, config.freq_margin,
            config.polygon_samples_per_segment,
        )
    V_coarse = directional_spectrum(
        mask_model, v_flat, config, H, W, stride=stride, eps_nm=spectrum_eps_nm,
    )

    dL0, dL2, M_coarse, pixel_c = _coarsen_for_adjoint(
        dL_dI0, dL_dI2, M_full, config.pixel_size_nm, stride,
    )
    h, w = M_coarse.shape

    sigma_max = float(getattr(getattr(so_opt, "config", None), "sigma_max", 1.0))
    FX_hop, FY_hop = _build_mask_freq_hopkins(
        h, w, pixel_c, config.wavelength_nm, config.na, device, sigma_max,
    )

    dL_dS = torch.zeros_like(so_opt.fx_hop)
    if dL0 is not None and torch.any(dL0 != 0):
        dL_dS += _cross_tcc0(
            dL0, M_coarse, V_coarse,
            FX_hop, FY_hop, so_opt.fx_hop, so_opt.fy_hop,
            h, w, batch_size,
        )
    if dL2 is not None and torch.any(dL2 != 0):
        dL_dS += _cross_tcc2(
            dL2, M_coarse, V_coarse,
            FX_hop, FY_hop, so_opt.fx_hop, so_opt.fy_hop,
            h, w, config.wavelength_nm, config.na, config.n_medium, batch_size,
        )

    dL_dS_raw = symmetrize_source(dL_dS)
    source_raw = so_opt.forward_source()
    source_sym = symmetrize_source(source_raw)
    so_opt.source = source_sym
    source_sym.backward(gradient=dL_dS_raw)
    return so_opt.phase_q1.grad.clone()
