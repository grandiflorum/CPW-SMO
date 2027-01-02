from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from mo.B_spline_mo.mask_model import BSplineMask


@dataclass
class MaskJob:
    name: str
    target: Tensor
    edge_target: object
    model: BSplineMask
    constraint: Optional[object] = None
    save_dir: Optional[str] = None
    device: torch.device = torch.device("cpu")
    n_main: Optional[int] = None

    @property
    def n_curves(self) -> int:
        return len(self.model.curves)
