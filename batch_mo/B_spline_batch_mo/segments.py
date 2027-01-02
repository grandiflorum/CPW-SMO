import os
import sys
from typing import List, Optional, Sequence

from torch import Tensor

_proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_hopkins_dir = os.path.join(_proj_root, "lithosim", "gen_hopkins")
for _p in [_proj_root, _hopkins_dir]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from imaging.aerial import working_stride
from mo.B_spline_mo.bspline import ClosedCubicBSpline
from mo.B_spline_mo.polygon_ft import mask_spectrum_from_curves
from utils.segmented_checkpoint import checkpointed_sum, chunked

def chunked_spectrum(
    curves: Sequence[ClosedCubicBSpline],
    mask_model,
    *,
    chunk_size: int,
    use_checkpoint: bool,
    working_pixel_nm: Optional[float] = None,
) -> Tensor:
    ctrl_chunks = chunked([c.ctrl_pts for c in curves], chunk_size)

    working = getattr(mask_model, "working_pixel_nm", 1.0) if working_pixel_nm is None \
        else working_pixel_nm
    stride = working_stride(
        mask_model.H, mask_model.W, mask_model.pixel_size_nm, working,
    )

    def spectrum_of_chunk(ctrl_chunk: List[Tensor]) -> Tensor:
        group = [ClosedCubicBSpline(ctrl, _clone=False) for ctrl in ctrl_chunk]
        return mask_spectrum_from_curves(
            group,
            mask_model.H // stride,
            mask_model.W // stride,
            mask_model.pixel_size_nm * stride,
            mask_model.wavelength_nm,
            mask_model.na,
            mask_model.freq_margin,
            mask_model.samples_per_segment,
        )

    return checkpointed_sum(ctrl_chunks, spectrum_of_chunk, use_checkpoint=use_checkpoint)
