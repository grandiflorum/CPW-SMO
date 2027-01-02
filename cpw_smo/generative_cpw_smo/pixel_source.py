import torch
import torch.nn.functional as F
from torch import Tensor


def map_source_to_hopkins(
    source: Tensor, fx_hop: Tensor, fy_hop: Tensor, sigma_max: float, df: float
) -> Tensor:

    grid_x = fx_hop / sigma_max
    grid_y = fy_hop / sigma_max
    grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
    sampled = F.grid_sample(
        source.unsqueeze(0).unsqueeze(0), grid,
        mode="bilinear", padding_mode="zeros", align_corners=True,
    ).squeeze(1).squeeze(0)
    out = sampled * ((fx_hop ** 2 + fy_hop ** 2) <= 1.0).to(sampled.dtype)
    total = out.sum() * (df ** 2)
    return out / total.clamp(min=1e-12)
