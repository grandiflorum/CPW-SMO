
from typing import List

from torch import Tensor

from mo.B_spline_mo.bspline import ClosedCubicBSpline
from mo.B_spline_mo.initialization import initialize_main_features
from mo.B_spline_mo.mask_model import BSplineMask


def initialize_mask_curves(
    target: Tensor, config, device=None
) -> List[ClosedCubicBSpline]:
    ctrl_pts = initialize_main_features(target, config.n_ctrl_pts, device)
    if not ctrl_pts:
        raise ValueError("target has no contours to initialize a B-spline mask from")
    return [ClosedCubicBSpline(pts) for pts in ctrl_pts]


def build_mask_model(target: Tensor, config, device=None) -> BSplineMask:
    H, W = target.shape
    curves = initialize_mask_curves(target, config, device)
    model = BSplineMask(
        curves,
        H,
        W,
        config.pixel_size_nm,
        config.wavelength_nm,
        config.na,
        config.freq_margin,
        config.polygon_samples_per_segment,
    )
    return model.to(device if device is not None else target.device)
