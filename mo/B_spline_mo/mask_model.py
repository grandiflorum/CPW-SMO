
from typing import List

import numpy as np
import torch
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

    def render_binary(self) -> np.ndarray:
        import cv2

        canvas = np.zeros((self.H, self.W), dtype=np.float32)

        for curve in self.curves:
            with torch.no_grad():
                verts = curve.sample_polygon(self.samples_per_segment)
            verts_np = verts.detach().cpu().numpy().astype(np.int32)
            cv2.fillPoly(canvas, [verts_np], color=1.0)

        return canvas

    def render_mask(self) -> np.ndarray:
        from .raster import polygons_from_curves, winding_raster

        polygons = polygons_from_curves(self.curves, self.samples_per_segment)
        covered = winding_raster(polygons, self.H, self.W) >= 1
        return covered.astype(np.float32)
