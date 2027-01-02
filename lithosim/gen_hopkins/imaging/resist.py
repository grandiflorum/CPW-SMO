import torch
from torch import Tensor


def sigmoid_threshold(aerial: Tensor, threshold: float = 0.3, steepness: float = 50.0) -> Tensor:
    return torch.sigmoid(steepness * (aerial - threshold))
