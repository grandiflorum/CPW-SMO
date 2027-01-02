import math

import torch
import torch.nn.functional as F
from torch import Tensor

def layout_spectrum_power(target: Tensor, pixel_size_nm: float = 1.0) -> Tensor:

    ac = target.to(torch.float32) - target.to(torch.float32).mean()
    spec = torch.fft.fftshift(torch.fft.fft2(ac))
    return (spec.real ** 2 + spec.imag ** 2)

def pupil_pad_size(
    canvas: int,
    pixel_size_nm: float,
    wavelength_nm: float,
    na: float,
    pupil_samples_per_radius: float = 24.0,
) -> int:

    r = na / wavelength_nm
    need = pupil_samples_per_radius / (r * pixel_size_nm)
    n = int(math.ceil(need))
    n = max(n, canvas)
    return n + (n % 2)

def _pupil_disc(
    n: int, pixel_size_nm: float, wavelength_nm: float, na: float, device, dtype
) -> Tensor:

    f = torch.fft.fftshift(torch.fft.fftfreq(n, d=pixel_size_nm)).to(device=device, dtype=dtype)
    fx, fy = torch.meshgrid(f, f, indexing="xy")
    return ((fx ** 2 + fy ** 2) <= (na / wavelength_nm) ** 2).to(dtype)

def illumination_support(
    target: Tensor,
    N_s: int,
    sigma_max: float = 1.0,
    wavelength_nm: float = 193.0,
    na: float = 1.35,
    pixel_size_nm: float = 1.0,
    pupil_samples_per_radius: float = 24.0,
    log_compress: bool = True,
) -> Tensor:

    if N_s % 2 == 0:
        raise ValueError(f"N_s must be odd for f = 0 to be a grid point, got {N_s}")

    H, W = target.shape
    canvas = max(H, W)
    n = pupil_pad_size(canvas, pixel_size_nm, wavelength_nm, na, pupil_samples_per_radius)

    padded = torch.zeros(n, n, device=target.device, dtype=torch.float32)
    y0, x0 = (n - H) // 2, (n - W) // 2
    padded[y0:y0 + H, x0:x0 + W] = target.to(torch.float32)

    power = layout_spectrum_power(padded, pixel_size_nm)
    pupil = _pupil_disc(n, pixel_size_nm, wavelength_nm, na, power.device, power.dtype)

    df = 1.0 / (n * pixel_size_nm)
    conv = torch.fft.ifft2(torch.fft.fft2(power) * torch.fft.fft2(pupil)).real
    conv = torch.fft.fftshift(conv)
    conv = (conv * (df ** 2)).clamp(min=0.0)

    ds = 2.0 * sigma_max / (N_s - 1)
    pupil_radius = na / wavelength_nm
    ax = (torch.arange(N_s, device=conv.device, dtype=conv.dtype) - N_s // 2) * ds * pupil_radius
    sfx, sfy = torch.meshgrid(ax, ax, indexing="xy")
    idx_x = sfx * (n * pixel_size_nm) + n // 2
    idx_y = sfy * (n * pixel_size_nm) + n // 2
    gx = 2.0 * idx_x / (n - 1) - 1.0
    gy = 2.0 * idx_y / (n - 1) - 1.0
    out = F.grid_sample(
        conv[None, None],
        torch.stack([gx, gy], dim=-1).unsqueeze(0),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )[0, 0]

    in_pupil = ((sfx ** 2 + sfy ** 2) <= pupil_radius ** 2).to(out.dtype)
    out = (out * in_pupil).clamp(min=0.0)
    if log_compress:
        out = torch.log1p(out)
    peak = out.max()
    if float(peak) > 0:
        out = out / peak
    return out
