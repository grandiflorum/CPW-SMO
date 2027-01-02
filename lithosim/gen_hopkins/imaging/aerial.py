import torch
from torch import Tensor
from optics.socs import SOCKernels

def working_stride(
    H: int, W: int, pixel_size_nm: float, working_pixel_nm: float,
) -> int:

    if working_pixel_nm <= pixel_size_nm:
        return 1
    requested = max(1, int(round(working_pixel_nm / pixel_size_nm)))
    for stride in range(requested, 1, -1):
        if H % stride == 0 and W % stride == 0:
            return stride
    return 1

def fourier_upsample(image: Tensor, H: int, W: int) -> Tensor:

    h, w = image.shape
    if (h, w) == (H, W):
        return image

    spectrum = torch.fft.fft2(image)
    padded = torch.zeros(H, W, dtype=spectrum.dtype, device=spectrum.device)

    ph, pw = h // 2, w // 2
    nh, nw = h - ph - 1, w - pw - 1
    padded[:ph + 1, :pw + 1] = spectrum[:ph + 1, :pw + 1]
    if nw:
        padded[:ph + 1, W - nw:] = spectrum[:ph + 1, w - nw:]
    if nh:
        padded[H - nh:, :pw + 1] = spectrum[h - nh:, :pw + 1]
        if nw:
            padded[H - nh:, W - nw:] = spectrum[h - nh:, w - nw:]

    out = torch.fft.ifft2(padded).real
    return (out * ((H * W) / (h * w))).to(image.dtype)

def compute_intensity(
    mask_spectrum: Tensor,
    socs_kernels: SOCKernels,
    pixel_size_nm: float,
    wavelength_nm: float,
    na: float,
    sigma_max: float = 1.0,
    batch_size: int = 4,
) -> Tensor:

    H, W = mask_spectrum.shape
    N = socs_kernels.grid_shape[0]
    device = mask_spectrum.device
    K = len(socs_kernels.eigenvalues)

    if K == 0:
        return torch.zeros(H, W, dtype=torch.float32, device=device)

    fx_mask = torch.fft.fftfreq(H, d=pixel_size_nm, device=device)
    fy_mask = torch.fft.fftfreq(W, d=pixel_size_nm, device=device)
    fx_mask = torch.fft.fftshift(fx_mask)
    fy_mask = torch.fft.fftshift(fy_mask)
    FX, FY = torch.meshgrid(fx_mask, fy_mask, indexing="xy")

    scale = wavelength_nm / na / (1.0 + sigma_max)
    gx = FX * scale
    gy = FY * scale
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)

    lambdas = socs_kernels.eigenvalues
    sigmas = socs_kernels.eigenfunctions

    intensity = torch.zeros(H, W, dtype=torch.float32, device=device)

    for start in range(0, K, batch_size):
        end = min(start + batch_size, K)
        batch_lam = lambdas[start:end]
        batch_sigma = sigmas[start:end]
        B = end - start

        sigma_2ch = torch.stack([batch_sigma.real, batch_sigma.imag], dim=1)
        batch_grid = grid.expand(B, -1, -1, -1)

        sampled = torch.nn.functional.grid_sample(
            sigma_2ch, batch_grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        sigma_sampled = torch.complex(sampled[:, 0], sampled[:, 1])

        freq_fields = sigma_sampled * mask_spectrum.unsqueeze(0)

        spatial = torch.fft.ifftshift(
            torch.fft.ifft2(torch.fft.ifftshift(freq_fields, dim=(-2, -1))),
            dim=(-2, -1),
        )

        intensity += torch.einsum("b,bhw->hw", batch_lam, torch.abs(spatial) ** 2)

    return intensity / (pixel_size_nm ** 4)

def compute_aerial_image(
    I0: Tensor,
    I2: Tensor,
    dose_ratio: float = 1.0,
    defocus_nm: float = 0.0,
) -> Tensor:

    return dose_ratio * (I0 + (defocus_nm**2) * I2)
