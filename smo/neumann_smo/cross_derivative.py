
import os
import sys

import torch
from torch import Tensor


_proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_hopkins_dir = os.path.join(_proj_root, "lithosim", "gen_hopkins")
for _p in (_proj_root, _hopkins_dir):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from so.doe_so.adjoint import _build_mask_freq_hopkins, _single_pupil_field
from so.doe_so.symmetry import symmetrize_source




def _cross_tcc0(
    dL_dI: Tensor,
    m_spectrum: Tensor,
    v_spectrum: Tensor,
    FX_hop: Tensor,
    FY_hop: Tensor,
    fx_hop: Tensor,
    fy_hop: Tensor,
    H: int,
    W: int,
    batch_size: int = 64,
) -> Tensor:
    N = fx_hop.shape[0]
    device = dL_dI.device

    def pupil_fn(fx, fy):
        r2 = fx ** 2 + fy ** 2
        return (r2 <= 1.0).to(torch.complex64)

    hx_flat = fx_hop.flatten()
    hy_flat = fy_hop.flatten()
    total_points = hx_flat.shape[0]

    c_h_flat = torch.zeros(total_points, device=device)

    for start in range(0, total_points, batch_size):
        end = min(start + batch_size, total_points)
        hx_b = hx_flat[start:end]
        hy_b = hy_flat[start:end]

        a_b = _single_pupil_field(
            hx_b, hy_b, FX_hop, FY_hop, m_spectrum, pupil_fn,
        )

        b_b = _single_pupil_field(
            hx_b, hy_b, FX_hop, FY_hop, v_spectrum, pupil_fn,
        )

        cross = 2.0 * torch.real(torch.conj(a_b) * b_b)

        c_h_flat[start:end] = torch.einsum("bhw,hw->b", cross, dL_dI) * (H * W)

    dL_dS = c_h_flat.reshape(N, N)
    dL_dS = dL_dS - dL_dS.mean()
    return dL_dS




def _cross_tcc2(
    dL_dI: Tensor,
    m_spectrum: Tensor,
    v_spectrum: Tensor,
    FX_hop: Tensor,
    FY_hop: Tensor,
    fx_hop: Tensor,
    fy_hop: Tensor,
    H: int,
    W: int,
    wavelength_nm: float,
    na: float,
    n_medium: float,
    batch_size: int = 64,
) -> Tensor:
    N = fx_hop.shape[0]
    device = dL_dI.device
    k_sq = (2.0 * torch.pi / wavelength_nm) ** 2

    def p0_fn(fx, fy):
        r2 = fx ** 2 + fy ** 2
        return (r2 <= 1.0).to(torch.complex64)

    def pa_fn(fx, fy):
        r2 = fx ** 2 + fy ** 2
        inside = r2 <= 1.0
        rad = n_medium ** 2 - (na ** 2) * r2
        return (inside.float() * rad).to(torch.complex64)

    def palpha_fn(fx, fy):
        r2 = fx ** 2 + fy ** 2
        inside = r2 <= 1.0
        rad = n_medium ** 2 - (na ** 2) * r2
        return (inside.float() * torch.sqrt(torch.clamp(rad, min=0.0))).to(torch.complex64)

    hx_flat = fx_hop.flatten()
    hy_flat = fy_hop.flatten()
    total_points = hx_flat.shape[0]

    c_h_flat = torch.zeros(total_points, device=device)

    for start in range(0, total_points, batch_size):
        end = min(start + batch_size, total_points)
        hx_b = hx_flat[start:end]
        hy_b = hy_flat[start:end]

        a0_b = _single_pupil_field(hx_b, hy_b, FX_hop, FY_hop, m_spectrum, p0_fn)
        aa_b = _single_pupil_field(hx_b, hy_b, FX_hop, FY_hop, m_spectrum, pa_fn)
        aalpha_b = _single_pupil_field(hx_b, hy_b, FX_hop, FY_hop, m_spectrum, palpha_fn)

        b0_b = _single_pupil_field(hx_b, hy_b, FX_hop, FY_hop, v_spectrum, p0_fn)
        ba_b = _single_pupil_field(hx_b, hy_b, FX_hop, FY_hop, v_spectrum, pa_fn)
        balpha_b = _single_pupil_field(hx_b, hy_b, FX_hop, FY_hop, v_spectrum, palpha_fn)

        cross = -k_sq * (
            torch.real(torch.conj(a0_b) * ba_b + aa_b * torch.conj(b0_b))
            - 2.0 * torch.real(torch.conj(aalpha_b) * balpha_b)
        )

        c_h_flat[start:end] = torch.einsum("bhw,hw->b", cross, dL_dI) * (H * W)

    dL_dS = c_h_flat.reshape(N, N)
    dL_dS = dL_dS - dL_dS.mean()
    return dL_dS




def compute_cross_derivative(
    v: Tensor,
    m_star: Tensor,
    dL_dI0: Tensor,
    dL_dI2: Tensor,
    so_opt,
    H: int,
    W: int,
    pixel_size_nm: float,
    wavelength_nm: float,
    na: float,
    n_medium: float,
    sigma_max: float,
    batch_size: int = 64,
) -> Tensor:
    device = dL_dI0.device

    from mo.pixel_mo.optimizer import _thin_mask_spectrum

    v_2d = v.reshape(H, W)
    v_spectrum = _thin_mask_spectrum(v_2d)

    m_spectrum = _thin_mask_spectrum(m_star)

    FX_hop, FY_hop = _build_mask_freq_hopkins(
        H, W, pixel_size_nm, wavelength_nm, na, device, sigma_max,
    )

    dL_dS_cross = torch.zeros_like(so_opt.fx_hop)

    if dL_dI0 is not None and torch.any(dL_dI0 != 0):
        dL_dS_cross += _cross_tcc0(
            dL_dI0, m_spectrum, v_spectrum,
            FX_hop, FY_hop, so_opt.fx_hop, so_opt.fy_hop,
            H, W, batch_size,
        )

    if dL_dI2 is not None and torch.any(dL_dI2 != 0):
        dL_dS_cross += _cross_tcc2(
            dL_dI2, m_spectrum, v_spectrum,
            FX_hop, FY_hop, so_opt.fx_hop, so_opt.fy_hop,
            H, W,
            wavelength_nm, na, n_medium,
            batch_size,
        )

    dL_dS_raw = symmetrize_source(dL_dS_cross)

    source_raw = so_opt.forward_source()
    source_sym = symmetrize_source(source_raw)
    so_opt.source = source_sym

    source_sym.backward(gradient=dL_dS_raw)

    p = so_opt.phase_q1.grad.clone()
    return p
