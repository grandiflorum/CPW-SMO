from dataclasses import dataclass
import torch
from torch import Tensor

@dataclass
class SOCKernels:
    eigenvalues: Tensor
    eigenfunctions: Tensor
    grid_shape: tuple
