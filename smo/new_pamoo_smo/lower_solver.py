
from typing import Dict, List

import torch
from torch import Tensor

from .mo_solver import optimize_pure_mask_pamoo


def solve_lower_level(
    mask_model,
    socs0,
    socs2,
    target: Tensor,
    edge_target,
    mo_config,
    device: torch.device,
    iterations: int,
    pamoo_gamma: float = 10.0,
    pamoo_n_iters: int = 500,
    pamoo_blend: float = 1.0,
    pamoo_reg_relative: float = 0.1,
    pamoo_raw_losses: bool = False,
    verbose: bool = False,
) -> List[Dict]:
    return optimize_pure_mask_pamoo(
        socs0, socs2, mask_model, edge_target, target,
        mo_config, device, iterations=iterations,
        pamoo_gamma=pamoo_gamma, pamoo_n_iters=pamoo_n_iters,
        pamoo_blend=pamoo_blend,
        pamoo_reg_relative=pamoo_reg_relative,
        pamoo_raw_losses=pamoo_raw_losses, verbose=verbose,
    )
