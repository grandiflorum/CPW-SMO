from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

MAIN = 0
SRAF = 1
END = 2

def _shoelace(pts: Tensor) -> float:

    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * torch.abs((x * y.roll(-1) - y * x.roll(-1)).sum()).item())

@dataclass
class CurveSet:

    ctrl_pts: List[Tensor]
    classes: List[int]
    samples_per_segment: int = 6

    def __post_init__(self):
        if len(self.ctrl_pts) != len(self.classes):
            raise ValueError(
                f"ctrl_pts ({len(self.ctrl_pts)}) and classes ({len(self.classes)}) "
                f"must have the same length"
            )
        for i, pts in enumerate(self.ctrl_pts):
            if pts.dim() != 2 or pts.shape[-1] != 2:
                raise ValueError(f"curve {i} must be (n, 2), got {tuple(pts.shape)}")

    @property
    def n_curves(self) -> int:
        return len(self.ctrl_pts)

    def areas(self) -> List[float]:

        from mo.B_spline_mo.bspline import ClosedCubicBSpline

        out = []
        for pts in self.ctrl_pts:
            verts = ClosedCubicBSpline(pts, _clone=False).sample_polygon(
                self.samples_per_segment
            )
            out.append(_shoelace(verts))
        return out

    def centroids(self) -> List[Tuple[float, float]]:

        from mo.B_spline_mo.bspline import ClosedCubicBSpline

        out = []
        for pts in self.ctrl_pts:
            verts = ClosedCubicBSpline(pts, _clone=False).sample_polygon(
                self.samples_per_segment
            )
            out.append((float(verts[:, 0].mean().item()), float(verts[:, 1].mean().item())))
        return out

def canonical_start_index(pts: Tensor) -> int:

    arr = pts.detach().to(torch.float32).cpu().numpy()
    centre = arr.mean(axis=0) if arr.size else np.zeros(2)
    order = np.lexsort((arr[:, 0] - centre[0], arr[:, 1] - centre[1]))
    return int(order[0]) if len(order) else 0

def canonical_curve_points(pts: Tensor) -> Tensor:

    if pts.shape[0] <= 1:
        return pts
    idx = canonical_start_index(pts)
    if idx == 0:
        return pts
    return torch.roll(pts, shifts=-idx, dims=0)

def canonical_order(
    areas: Sequence[float],
    centroids: Sequence[Tuple[float, float]],
    spatial: bool = False,
) -> List[int]:

    if len(areas) != len(centroids):
        raise ValueError("areas and centroids must have the same length")
    if spatial:
        keys = [
            (round(float(cy), 3), round(float(cx), 3), -round(float(a), 6))
            for a, (cx, cy) in zip(areas, centroids)
        ]
    else:
        keys = [
            (-round(float(a), 6), round(float(cy), 3), round(float(cx), 3))
            for a, (cx, cy) in zip(areas, centroids)
        ]
    return sorted(range(len(keys)), key=keys.__getitem__)

def curve_set_in_canonical_order(
    curve_set: CurveSet, sraf_spatial: bool = False,
    preserve_main_order: bool = False,
) -> CurveSet:

    areas = curve_set.areas()
    centroids = curve_set.centroids()

    ctrl_pts: List[Tensor] = []
    classes: List[int] = []
    for cls in (MAIN, SRAF):
        idx = [i for i, c in enumerate(curve_set.classes) if c == cls]
        if not idx:
            continue
        if cls == MAIN and preserve_main_order:
            local = list(range(len(idx)))
        else:
            local = canonical_order(
                [areas[i] for i in idx], [centroids[i] for i in idx],
                spatial=bool(sraf_spatial and cls == SRAF),
            )
        for j in local:
            i = idx[j]
            ctrl_pts.append(canonical_curve_points(curve_set.ctrl_pts[i]))
            classes.append(cls)
    return CurveSet(ctrl_pts, classes, curve_set.samples_per_segment)

@dataclass
class ARTarget:

    classes: Tensor
    ctrl_pts: Tensor
    n_valid: Tensor
    mask: Tensor


    @property
    def n_curves(self) -> int:
        return int((self.classes != END).sum().item())

def to_ar_target(
    curve_set: CurveSet,
    max_curves: int,
    n_ctrl_max: Optional[int] = None,
    sraf_spatial: bool = False,
    preserve_main_order: bool = False,
) -> ARTarget:

    if max_curves < 1:
        raise ValueError(f"max_curves must be >= 1, got {max_curves}")
    ordered = curve_set_in_canonical_order(
        curve_set, sraf_spatial=sraf_spatial,
        preserve_main_order=preserve_main_order,
    )

    n_used = min(ordered.n_curves, max_curves)
    chosen = ordered.ctrl_pts[:n_used]
    chosen_classes = ordered.classes[:n_used]

    if n_ctrl_max is None:
        n_ctrl_max = max((int(p.shape[0]) for p in chosen), default=1)

    classes = torch.tensor(
        chosen_classes + [END], dtype=torch.long
    )
    ctrl_pts = torch.zeros(n_used, n_ctrl_max, 2, dtype=torch.float32)
    n_valid = torch.zeros(n_used, dtype=torch.long)
    for k, pts in enumerate(chosen):
        n = int(pts.shape[0])
        if n > n_ctrl_max:
            raise ValueError(
                f"curve {k} has {n} control points, exceeding n_ctrl_max={n_ctrl_max}"
            )
        ctrl_pts[k, :n] = pts.detach().to(torch.float32).cpu()
        n_valid[k] = n

    return ARTarget(
        classes=classes,
        ctrl_pts=ctrl_pts,
        n_valid=n_valid,
        mask=torch.ones(n_used + 1, dtype=torch.bool),
    )
