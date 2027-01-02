import torch
from torch import Tensor

def symmetrize_source(source: Tensor) -> Tensor:

    s_flip0 = torch.flip(source, dims=[0])
    s_flip1 = torch.flip(source, dims=[1])
    s_flip01 = torch.flip(s_flip0, dims=[1])
    return (source + s_flip0 + s_flip1 + s_flip01) / 4.0
