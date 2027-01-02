
from typing import Dict, List

import torch
from torch import Tensor

from mo.pure_B_spline_mo.optimizer import optimize_pure_mask


def solve_lower_level(
    mask_model,
    socs0,
    socs2,
    target: Tensor,
    edge_target,
    mo_config,
    device: torch.device,
    iterations: int,
    verbose: bool = False,
) -> List[Dict]:
    return optimize_pure_mask(
        socs0, socs2, mask_model, edge_target, target,
        mo_config, device, iterations=iterations, verbose=verbose,
    )
