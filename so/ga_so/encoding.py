
import math
import torch
from torch import Tensor


class SectorEncoder:

    def __init__(
        self,
        N_s: int,
        N_r: int,
        N_theta: int,
        sigma_max: float = 1.0,
        device: torch.device = None,
    ):
        if N_s % 2 != 1:
            raise ValueError(f"N_s must be odd, got {N_s}")
        if N_r < 2 or N_theta < 2:
            raise ValueError(f"N_r and N_theta must be >= 2 for bilinear interpolation")
        self.N_s = N_s
        self.N_r = N_r
        self.N_theta = N_theta
        self.sigma_max = sigma_max
        self.device = device

        self._M_q1 = N_s // 2 + 1
        self._c = N_s // 2
        self._ds = 2.0 * sigma_max / (N_s - 1)

        q1_size = self._M_q1
        i_idx = torch.arange(self._c, N_s, device=device)
        j_idx = torch.arange(self._c, N_s, device=device)
        II, JJ = torch.meshgrid(i_idx, j_idx, indexing="ij")
        x = (JJ - self._c).float() * self._ds
        y = (II - self._c).float() * self._ds

        r = torch.sqrt(x ** 2 + y ** 2).clamp(0.0, sigma_max)
        theta = torch.atan2(y, x)
        theta = torch.where(r < 1e-10, torch.zeros_like(theta), theta)

        r_ctrl = torch.linspace(0.0, sigma_max, N_r, device=device)
        t_ctrl = torch.linspace(0.0, math.pi / 2.0, N_theta, device=device)

        r_frac = (r / sigma_max) * (N_r - 1)
        t_frac = (theta / (math.pi / 2.0)) * (N_theta - 1)

        self._i0 = r_frac.long().clamp(0, N_r - 2)
        self._j0 = t_frac.long().clamp(0, N_theta - 2)
        self._i1 = (self._i0 + 1).clamp(0, N_r - 1)
        self._j1 = (self._j0 + 1).clamp(0, N_theta - 1)

        wr = r_frac - self._i0.float()
        wt = t_frac - self._j0.float()

        self._w00 = ((1.0 - wr) * (1.0 - wt)).unsqueeze(0)
        self._w01 = ((1.0 - wr) * wt).unsqueeze(0)
        self._w10 = (wr * (1.0 - wt)).unsqueeze(0)
        self._w11 = (wr * wt).unsqueeze(0)

    @property
    def n_genes(self) -> int:
        return self.N_r * self.N_theta

    def decode(self, genes: Tensor) -> Tensor:
        if genes.numel() != self.n_genes:
            raise ValueError(
                f"Expected {self.n_genes} genes, got {genes.numel()}"
            )

        genes_2d = genes.reshape(self.N_r, self.N_theta).clamp(0.0, 1.0)

        g00 = genes_2d[self._i0, self._j0]
        g01 = genes_2d[self._i0, self._j1]
        g10 = genes_2d[self._i1, self._j0]
        g11 = genes_2d[self._i1, self._j1]

        q1 = (self._w00 * g00 + self._w01 * g01 +
              self._w10 * g10 + self._w11 * g11).squeeze(0)

        source_full = _fill_quadrant_to_full_intensity(q1)

        source_on_freq = _map_to_freq_grid(source_full, self.N_s, self.sigma_max, self._ds)

        return source_on_freq

    def encode(self, source_full: Tensor) -> Tensor:
        q1 = source_full[self._c:, self._c:]

        genes = torch.zeros(self.N_r, self.N_theta, device=self.device)
        for i in range(self.N_r):
            r_i = self.sigma_max * i / max(self.N_r - 1, 1)
            for j in range(self.N_theta):
                theta_j = (math.pi / 2.0) * j / max(self.N_theta - 1, 1)
                x_px = r_i * math.cos(theta_j) / self._ds
                y_px = r_i * math.sin(theta_j) / self._ds
                x0 = int(math.floor(x_px))
                y0 = int(math.floor(y_px))
                x0 = max(0, min(self._M_q1 - 2, x0))
                y0 = max(0, min(self._M_q1 - 2, y0))
                x1 = x0 + 1
                y1 = y0 + 1
                wx = x_px - x0
                wy = y_px - y0
                genes[i, j] = (
                    (1 - wx) * (1 - wy) * q1[y0, x0] +
                    wx * (1 - wy) * q1[y0, x1] +
                    (1 - wx) * wy * q1[y1, x0] +
                    wx * wy * q1[y1, x1]
                )

        return genes.reshape(-1)

    def to(self, device: torch.device) -> "SectorEncoder":
        self._i0 = self._i0.to(device)
        self._j0 = self._j0.to(device)
        self._i1 = self._i1.to(device)
        self._j1 = self._j1.to(device)
        self._w00 = self._w00.to(device)
        self._w01 = self._w01.to(device)
        self._w10 = self._w10.to(device)
        self._w11 = self._w11.to(device)
        self.device = device
        return self


def _fill_quadrant_to_full_intensity(q1: Tensor) -> Tensor:
    M = q1.shape[0]
    N_s = 2 * (M - 1) + 1
    device = q1.device
    full = torch.empty(N_s, N_s, dtype=q1.dtype, device=device)
    c = N_s // 2
    full[:M, :M] = q1
    full[:M, c + 1:] = torch.flip(q1[:, :c], dims=[1])
    full[c + 1:, :M] = torch.flip(q1[:c, :], dims=[0])
    full[c + 1:, c + 1:] = torch.flip(
        torch.flip(q1[:c, :c], dims=[0]), dims=[1],
    )
    return full


def _map_to_freq_grid(
    source: Tensor,
    N_s: int,
    sigma_max: float,
    ds: float,
) -> Tensor:
    N_f = 2 * N_s - 1
    device = source.device
    f_max = 1.0 + sigma_max
    x = torch.linspace(-f_max, f_max, N_f, device=device)
    fx, fy = torch.meshgrid(x, x, indexing="xy")
    grid_x = fx / sigma_max
    grid_y = fy / sigma_max
    grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
    source_in = source.unsqueeze(0).unsqueeze(0)
    sampled = torch.nn.functional.grid_sample(
        source_in, grid, mode="bilinear", padding_mode="zeros", align_corners=True,
    )
    result = sampled.squeeze()
    r2 = fx ** 2 + fy ** 2
    result = result * (r2 <= 1.0).float()
    total = result.sum() * (ds ** 2)
    if total > 1e-10:
        result = result / total
    else:
        result = (r2 <= 1.0).float()
        result = result / (result.sum() * (ds ** 2))
    return result
