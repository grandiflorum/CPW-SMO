from typing import List

import torch.nn as nn
from torch import Tensor

from .bspline import ClosedCubicBSpline
from .polygon_ft import mask_spectrum_from_curves

class BSplineMask(nn.Module):

    def __init__(
        self,
        curves: List[ClosedCubicBSpline],
        H: int,
        W: int,
        pixel_size_nm: float,
        wavelength_nm: float,
        na: float,
        freq_margin: float = 0.002,
        samples_per_segment: int = 6,
    ):

        super().__init__()
        self.curves = nn.ModuleList(curves)
        self.H = H
        self.W = W
        self.pixel_size_nm = pixel_size_nm
        self.wavelength_nm = wavelength_nm
        self.na = na
        self.freq_margin = freq_margin
        self.samples_per_segment = samples_per_segment

    def forward(self) -> Tensor:

        curve_list = list(self.curves)
        return mask_spectrum_from_curves(
            curve_list,
            self.H,
            self.W,
            self.pixel_size_nm,
            self.wavelength_nm,
            self.na,
            self.freq_margin,
            self.samples_per_segment,
        )
