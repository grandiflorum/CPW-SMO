from typing import List

import torch
from torch import Tensor

from .bspline import ClosedCubicBSpline

def _polygon_area(vertices: Tensor) -> Tensor:

    x = vertices[:, 0]
    y = vertices[:, 1]
    x_next = torch.roll(x, -1, dims=0)
    y_next = torch.roll(y, -1, dims=0)
    return 0.5 * torch.sum(x * y_next - x_next * y)

def polygon_fourier_transform(
    vertices: Tensor,
    fx_grid: Tensor,
    fy_grid: Tensor,
) -> Tensor:

    K = vertices.shape[0]
    device = vertices.device
    dtype = torch.float32

    Hf, Wf = fx_grid.shape

    kx = 2.0 * torch.pi * fx_grid
    ky = 2.0 * torch.pi * fy_grid
    k2 = kx * kx + ky * ky

    v_next = torch.roll(vertices, -1, dims=0)
    e_vec = v_next - vertices
    c_mid = 0.5 * (vertices + v_next)

    complex_dtype = (
        torch.complex128 if vertices.dtype == torch.float64 else torch.complex64
    )
    spectrum = torch.zeros(Hf, Wf, dtype=complex_dtype, device=device)

    area = _polygon_area(vertices)
    orient = torch.where(
        area >= 0.0, torch.ones_like(area), -torch.ones_like(area)
    )
    eps_k2 = 1e-12
    dc_mask = k2 < eps_k2
    spectrum[dc_mask] = torch.complex(area, torch.zeros_like(area))


    non_dc = ~dc_mask
    if not non_dc.any():
        return spectrum * orient

    kx_nz = kx[non_dc]
    ky_nz = ky[non_dc]
    k2_nz = k2[non_dc]

    M = kx_nz.shape[0]

    max_batch_edges = 500
    for start in range(0, K, max_batch_edges):
        end = min(start + max_batch_edges, K)
        e_batch = e_vec[start:end]
        c_batch = c_mid[start:end]
        B = e_batch.shape[0]

        ex = e_batch[:, 0].unsqueeze(1)
        ey = e_batch[:, 1].unsqueeze(1)
        cx = c_batch[:, 0].unsqueeze(1)
        cy = c_batch[:, 1].unsqueeze(1)

        kx_exp = kx_nz.unsqueeze(0)
        ky_exp = ky_nz.unsqueeze(0)

        cross_k_e = kx_exp * ey - ky_exp * ex

        k_dot_e = kx_exp * ex + ky_exp * ey
        k_dot_c = kx_exp * cx + ky_exp * cy

        sinc_val = torch.sinc(k_dot_e / (2.0 * torch.pi))

        phase = torch.exp(
            torch.complex(
                torch.zeros_like(k_dot_c),
                -k_dot_c,
            )
        )

        contrib = (
            1j
            * cross_k_e
            / k2_nz.unsqueeze(0)
            * phase
            * sinc_val
        )

        edge_sum = torch.sum(contrib, dim=0)

        spectrum_flat = spectrum.view(-1)
        idx_flat = torch.nonzero(non_dc.view(-1)).squeeze(-1)
        spectrum_flat[idx_flat] = spectrum_flat[idx_flat] + edge_sum

    return spectrum * orient

def mask_spectrum_from_curves(
    curves: List[ClosedCubicBSpline],
    H: int,
    W: int,
    pixel_size_nm: float,
    wavelength_nm: float,
    na: float,
    freq_margin: float = 0.002,
    samples_per_segment: int = 6,
) -> Tensor:

    device = curves[0].ctrl_pts.device if curves else torch.device("cpu")

    fx_full = torch.fft.fftfreq(H, d=pixel_size_nm, device=device)
    fy_full = torch.fft.fftfreq(W, d=pixel_size_nm, device=device)
    fx_full = torch.fft.fftshift(fx_full)
    fy_full = torch.fft.fftshift(fy_full)
    FX_full, FY_full = torch.meshgrid(fx_full, fy_full, indexing="xy")

    f_cutoff = 2.0 * na / wavelength_nm + freq_margin

    idx_x = torch.where(torch.abs(fx_full) <= f_cutoff)[0]
    idx_y = torch.where(torch.abs(fy_full) <= f_cutoff)[0]

    if len(idx_x) == 0 or len(idx_y) == 0:
        return torch.zeros(H, W, dtype=torch.complex64, device=device)

    x_start, x_end = idx_x[0].item(), idx_x[-1].item() + 1
    y_start, y_end = idx_y[0].item(), idx_y[-1].item() + 1

    FX_sub = FX_full[x_start:x_end, y_start:y_end]
    FY_sub = FY_full[x_start:x_end, y_start:y_end]

    spectrum_sub = torch.zeros(
        FX_sub.shape[0], FX_sub.shape[1], dtype=torch.complex64, device=device
    )

    for curve in curves:
        verts = curve.sample_polygon(samples_per_segment)
        contrib = polygon_fourier_transform(verts, FX_sub, FY_sub)
        spectrum_sub = spectrum_sub + contrib

    phase = torch.exp(
        1j * torch.pi * pixel_size_nm * (FX_sub * H + FY_sub * W)
    )
    spectrum_sub = spectrum_sub * phase

    spectrum_full = torch.zeros(H, W, dtype=torch.complex64, device=device)
    spectrum_full[x_start:x_end, y_start:y_end] = spectrum_sub

    return spectrum_full
