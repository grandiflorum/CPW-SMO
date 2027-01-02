
from typing import List, Sequence, Tuple

import torch
from torch import Tensor

from mo.B_spline_mo.bspline import ClosedCubicBSpline


def curve_shapes(model) -> List[Tuple[int, ...]]:
    return [tuple(c.ctrl_pts.shape) for c in model.curves]


def pack_control_points(model, detach: bool = True) -> Tensor:
    parts = [
        (c.ctrl_pts.detach() if detach else c.ctrl_pts).reshape(-1)
        for c in model.curves
    ]
    return torch.cat(parts, dim=0)


def unpack_flat(flat: Tensor, shapes: Sequence[Tuple[int, ...]]) -> List[Tensor]:
    out = []
    offset = 0
    for shape in shapes:
        n = 1
        for s in shape:
            n *= s
        out.append(flat[offset:offset + n].reshape(shape))
        offset += n
    if offset != flat.numel():
        raise ValueError(
            f"flat vector has {flat.numel()} entries, shapes expect {offset}"
        )
    return out


def curves_from_flat_shapes(
    flat: Tensor, shapes: Sequence[Tuple[int, ...]]
) -> List[ClosedCubicBSpline]:
    return [
        ClosedCubicBSpline(pts, _clone=False)
        for pts in unpack_flat(flat, shapes)
    ]


def curves_from_flat(model, flat: Tensor) -> List[ClosedCubicBSpline]:
    return curves_from_flat_shapes(flat, curve_shapes(model))
