
from typing import Optional

import torch
from torch import Tensor


def _build_mask_freq_hopkins(
    H: int,
    W: int,
    pixel_size_nm: float,
    wavelength_nm: float,
    na: float,
    device: torch.device,
    sigma_max: float = 1.0,
) -> tuple[Tensor, Tensor]:
    fx_phys = torch.fft.fftfreq(H, d=pixel_size_nm, device=device)
    fy_phys = torch.fft.fftfreq(W, d=pixel_size_nm, device=device)
    fx_phys = torch.fft.fftshift(fx_phys)
    fy_phys = torch.fft.fftshift(fy_phys)
    FX_phys, FY_phys = torch.meshgrid(fx_phys, fy_phys, indexing="xy")

    scale = wavelength_nm / na / (1.0 + sigma_max)
    FX_hop = FX_phys * scale
    FY_hop = FY_phys * scale
    return FX_hop, FY_hop


def _coarsen_for_adjoint(
    dL_dI0: Optional[Tensor],
    dL_dI2: Optional[Tensor],
    mask_spectrum: Tensor,
    pixel_size_nm: float,
    stride: int,
):
    if stride <= 1:
        return dL_dI0, dL_dI2, mask_spectrum, pixel_size_nm

    H, W = mask_spectrum.shape
    h, w = H // stride, W // stride
    top, left = (H - h) // 2, (W - w) // 2

    def low_pass(tensor: Optional[Tensor]) -> Optional[Tensor]:
        if tensor is None:
            return None
        spectrum = torch.fft.fftshift(torch.fft.fft2(tensor))[top:top + h, left:left + w]
        return torch.fft.ifft2(torch.fft.ifftshift(spectrum)).real * ((h * w) / (H * W))

    return (
        low_pass(dL_dI0),
        low_pass(dL_dI2),
        mask_spectrum[top:top + h, left:left + w],
        pixel_size_nm * stride,
    )


def _single_pupil_field(
    hx: Tensor,
    hy: Tensor,
    FX_hop: Tensor,
    FY_hop: Tensor,
    mask_spectrum: Tensor,
    pupil_fn,
) -> Tensor:
    B = hx.shape[0]
    H, W = FX_hop.shape

    fx_batch = hx[:, None, None] + FX_hop.unsqueeze(0)
    fy_batch = hy[:, None, None] + FY_hop.unsqueeze(0)

    pupil_vals = pupil_fn(fx_batch, fy_batch)

    q_batch = pupil_vals * mask_spectrum.unsqueeze(0)

    q_shifted = torch.fft.ifftshift(q_batch, dim=(-2, -1))
    a_shifted = torch.fft.ifft2(q_shifted, dim=(-2, -1))
    a_batch = torch.fft.ifftshift(a_shifted, dim=(-2, -1))

    return a_batch


def compute_adjoint_source_gradient_tcc0(
    dL_dI: Tensor,
    mask_spectrum: Tensor,
    FX_hop: Tensor,
    FY_hop: Tensor,
    fx_hop: Tensor,
    fy_hop: Tensor,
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

    H, W = dL_dI.shape
    dL_dS_flat = torch.zeros(total_points, device=device)

    for start in range(0, total_points, batch_size):
        end = min(start + batch_size, total_points)
        hx_b = hx_flat[start:end]
        hy_b = hy_flat[start:end]

        a_b = _single_pupil_field(
            hx_b, hy_b, FX_hop, FY_hop, mask_spectrum, pupil_fn,
        )

        I_b = torch.abs(a_b) ** 2

        dL_dS_flat[start:end] = torch.einsum("bhw,hw->b", I_b, dL_dI) * (H * W)

    dL_dS = dL_dS_flat.reshape(N, N)
    dL_dS = dL_dS - dL_dS.mean()
    return dL_dS


def compute_adjoint_source_gradient_tcc2(
    dL_dI: Tensor,
    mask_spectrum: Tensor,
    FX_hop: Tensor,
    FY_hop: Tensor,
    fx_hop: Tensor,
    fy_hop: Tensor,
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

    H, W = dL_dI.shape
    dL_dS_flat = torch.zeros(total_points, device=device)

    for start in range(0, total_points, batch_size):
        end = min(start + batch_size, total_points)
        hx_b = hx_flat[start:end]
        hy_b = hy_flat[start:end]

        a0_b = _single_pupil_field(hx_b, hy_b, FX_hop, FY_hop, mask_spectrum, p0_fn)
        aa_b = _single_pupil_field(hx_b, hy_b, FX_hop, FY_hop, mask_spectrum, pa_fn)
        aalpha_b = _single_pupil_field(hx_b, hy_b, FX_hop, FY_hop, mask_spectrum, palpha_fn)

        cross_term = torch.real(aa_b * torch.conj(a0_b))
        alpha_intensity = torch.abs(aalpha_b) ** 2
        I_single = -k_sq * (cross_term - alpha_intensity)

        dL_dS_flat[start:end] = torch.einsum("bhw,hw->b", I_single, dL_dI) * (H * W)

    dL_dS = dL_dS_flat.reshape(N, N)
    dL_dS = dL_dS - dL_dS.mean()
    return dL_dS


def compute_adjoint_source_gradient(
    dL_dI0: Tensor,
    dL_dI2: Tensor,
    mask_spectrum: Tensor,
    pixel_size_nm: float,
    fx_hop: Tensor,
    fy_hop: Tensor,
    wavelength_nm: float,
    na: float,
    n_medium: float = 1.0,
    sigma_max: float = 1.0,
    batch_size: int = 64,
    stride: int = 1,
) -> Tensor:
    dL_dI0, dL_dI2, mask_spectrum, pixel_size_nm = _coarsen_for_adjoint(
        dL_dI0, dL_dI2, mask_spectrum, pixel_size_nm, stride,
    )
    H, W = mask_spectrum.shape

    FX_hop, FY_hop = _build_mask_freq_hopkins(
        H, W, pixel_size_nm, wavelength_nm, na, dL_dI0.device, sigma_max,
    )

    dL_dS = torch.zeros_like(fx_hop)

    if dL_dI0 is not None and torch.any(dL_dI0 != 0):
        dL_dS += compute_adjoint_source_gradient_tcc0(
            dL_dI0, mask_spectrum, FX_hop, FY_hop,
            fx_hop, fy_hop, batch_size,
        )

    if dL_dI2 is not None and torch.any(dL_dI2 != 0):
        dL_dS += compute_adjoint_source_gradient_tcc2(
            dL_dI2, mask_spectrum, FX_hop, FY_hop,
            fx_hop, fy_hop, wavelength_nm, na, n_medium, batch_size,
        )

    return dL_dS




def compute_adjoint_source_gradient_batched(
    dL_dI0_list,
    dL_dI2_list,
    mask_spectrum: Tensor,
    pixel_size_nm: float,
    fx_hop: Tensor,
    fy_hop: Tensor,
    wavelength_nm: float,
    na: float,
    n_medium: float = 1.0,
    sigma_max: float = 1.0,
    batch_size: int = 64,
):
    K = len(dL_dI0_list)
    if K == 0:
        return []

    H, W = mask_spectrum.shape
    ref = None
    for x in dL_dI0_list:
        if x is not None:
            ref = x; break
    if ref is None:
        for x in dL_dI2_list:
            if x is not None:
                ref = x; break
    device = ref.device if ref is not None else mask_spectrum.device
    N = fx_hop.shape[0]

    FX_hop, FY_hop = _build_mask_freq_hopkins(
        H, W, pixel_size_nm, wavelength_nm, na, device, sigma_max,
    )

    has_tcc0 = any(dI is not None and torch.any(dI != 0) for dI in dL_dI0_list)
    has_tcc2 = any(dI is not None and torch.any(dI != 0) for dI in dL_dI2_list)

    if not has_tcc0 and not has_tcc2:
        return [torch.zeros(N, N, device=device) for _ in range(K)]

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

    dL_dS_flat = [torch.zeros(total_points, device=device) for _ in range(K)]

    for start in range(0, total_points, batch_size):
        end = min(start + batch_size, total_points)
        hx_b = hx_flat[start:end]
        hy_b = hy_flat[start:end]

        if has_tcc0 or has_tcc2:
            a0_b = _single_pupil_field(
                hx_b, hy_b, FX_hop, FY_hop, mask_spectrum, p0_fn,
            )

        if has_tcc0:
            I0_b = torch.abs(a0_b) ** 2
            for k in range(K):
                dI0 = dL_dI0_list[k]
                if dI0 is None or not torch.any(dI0 != 0):
                    continue
                dL_dS_flat[k][start:end] += (
                    torch.einsum("bhw,hw->b", I0_b, dI0) * (H * W)
                )

        if has_tcc2:
            aa_b = _single_pupil_field(
                hx_b, hy_b, FX_hop, FY_hop, mask_spectrum, pa_fn,
            )
            aalpha_b = _single_pupil_field(
                hx_b, hy_b, FX_hop, FY_hop, mask_spectrum, palpha_fn,
            )
            cross_term = torch.real(aa_b * torch.conj(a0_b))
            alpha_intensity = torch.abs(aalpha_b) ** 2
            I2_b = -k_sq * (cross_term - alpha_intensity)

            for k in range(K):
                dI2 = dL_dI2_list[k]
                if dI2 is None or not torch.any(dI2 != 0):
                    continue
                dL_dS_flat[k][start:end] += (
                    torch.einsum("bhw,hw->b", I2_b, dI2) * (H * W)
                )

    result = []
    for k in range(K):
        dL_dS = dL_dS_flat[k].reshape(N, N)
        dL_dS = dL_dS - dL_dS.mean()
        result.append(dL_dS)

    return result
