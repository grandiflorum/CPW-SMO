
from dataclasses import dataclass
from typing import Optional
import torch
from torch import Tensor


@dataclass
class DOEConfig:
    doe_grid_size: int = 64
    sigma_max: float = 1.0
    input_type: str = "uniform"
    input_waist: float = 0.5


def build_input_field(
    grid_size: int,
    input_type: str = "uniform",
    input_waist: float = 0.5,
    device: Optional[torch.device] = None,
) -> Tensor:
    x = torch.linspace(-1.0, 1.0, grid_size, device=device)
    xx, yy = torch.meshgrid(x, x, indexing="xy")
    r2 = xx**2 + yy**2

    if input_type == "uniform":
        return torch.ones(grid_size, grid_size, dtype=torch.float32, device=device)
    elif input_type == "gaussian":
        return torch.exp(-2.0 * r2 / (input_waist**2)).to(torch.float32)
    else:
        raise ValueError(f"Unknown input_type: {input_type!r}")


def _build_doe_freq_grid(grid_size: int, sigma_max: float, device: torch.device) -> tuple[Tensor, Tensor]:
    x = torch.linspace(-sigma_max, sigma_max, grid_size, device=device)
    fx, fy = torch.meshgrid(x, x, indexing="xy")
    return fx, fy


class DOEPhase:

    def __init__(
        self,
        config: DOEConfig,
        phase: Optional[Tensor] = None,
        device: Optional[torch.device] = None,
    ):
        self.config = config
        self.device = device or torch.device("cpu")
        self._grid_size = config.doe_grid_size

        self.input_field = build_input_field(
            self._grid_size, config.input_type, config.input_waist, self.device,
        )

        self.fx_doe, self.fy_doe = _build_doe_freq_grid(
            self._grid_size, config.sigma_max, self.device,
        )

        if phase is not None:
            self.phase = phase.to(device=self.device, dtype=torch.float32)
            if self.phase.shape != (self._grid_size, self._grid_size):
                raise ValueError(
                    f"phase shape {self.phase.shape} != "
                    f"({self._grid_size}, {self._grid_size})"
                )
        else:
            self.phase = torch.rand(
                self._grid_size, self._grid_size,
                dtype=torch.float32, device=self.device,
            ) * (2.0 * torch.pi)

    def forward(self) -> Tensor:
        e_doe = self.input_field.to(torch.complex64) * torch.exp(1j * self.phase.to(torch.complex64))

        e_pupil = torch.fft.fft2(e_doe)
        e_pupil = torch.fft.fftshift(e_pupil)

        s_raw = torch.abs(e_pupil) ** 2
        return s_raw

    def get_source_on_grid(
        self, fx: Tensor, fy: Tensor,
        N_f: int = None, df: float = None,
    ) -> Tensor:
        s_raw = self.forward()

        N_target = fx.shape[0]

        grid_x = fx / self.config.sigma_max
        grid_y = fy / self.config.sigma_max
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)

        s_in = s_raw.unsqueeze(0).unsqueeze(0)
        sampled = torch.nn.functional.grid_sample(
            s_in, grid, mode="bilinear", padding_mode="zeros", align_corners=True,
        )
        source = sampled.squeeze()

        r2 = fx**2 + fy**2
        source = source * (r2 <= 1.0).float()

        if df is None:
            df = 4.0 / (N_target - 1)
        total = source.sum() * (df ** 2)
        if total > 0:
            source = source / total

        return source

    def to(self, device: torch.device) -> "DOEPhase":
        self.device = device
        self.input_field = self.input_field.to(device)
        self.fx_doe = self.fx_doe.to(device)
        self.fy_doe = self.fy_doe.to(device)
        self.phase = self.phase.to(device)
        return self
