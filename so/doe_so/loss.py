
import torch
from torch import Tensor
from typing import List, Tuple


def multi_condition_loss(
    resist_preds: List[Tensor],
    resist_target: Tensor,
    dose_ratios: List[float],
    defocus_list_nm: List[float],
    steepness: float = 50.0,
) -> Tuple[Tensor, Tensor, Tensor]:
    C = len(resist_preds)
    H, W = resist_target.shape
    device = resist_target.device
    n_pixels = H * W

    total_loss = torch.tensor(0.0, device=device)
    dL_dI0 = torch.zeros(H, W, device=device)
    dL_dI2 = torch.zeros(H, W, device=device)

    for c in range(C):
        R_c = resist_preds[c]
        dose_c = dose_ratios[c]
        z_c = defocus_list_nm[c]

        diff = R_c - resist_target
        loss_c = (diff ** 2).sum() / n_pixels
        total_loss = total_loss + loss_c

        dL_dR = 2.0 * diff / n_pixels

        dL_dI_c = dL_dR * steepness * R_c * (1.0 - R_c)

        dL_dI0 = dL_dI0 + dose_c * dL_dI_c
        dL_dI2 = dL_dI2 + dose_c * (z_c ** 2) * dL_dI_c

    total_loss = total_loss / C

    return total_loss, dL_dI0, dL_dI2
