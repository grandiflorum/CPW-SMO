
from typing import List, Sequence

import numpy as np


def curve_winding(poly: np.ndarray, h: int, w: int) -> np.ndarray:
    winding = np.zeros((h, w), dtype=np.int32)
    if len(poly) < 3:
        return winding

    x1 = poly[:, 0].astype(np.float64)
    y1 = poly[:, 1].astype(np.float64)
    x2 = np.roll(x1, -1)
    y2 = np.roll(y1, -1)

    keep = y1 != y2
    x1, y1, x2, y2 = x1[keep], y1[keep], x2[keep], y2[keep]
    if x1.size == 0:
        return winding

    y_lo = np.minimum(y1, y2)
    y_hi = np.maximum(y1, y2)
    row_start = np.clip(np.ceil(y_lo - 0.5), 0, h).astype(np.int64)
    row_stop = np.clip(np.ceil(y_hi - 0.5), 0, h).astype(np.int64)
    per_edge = np.clip(row_stop - row_start, 0, None)
    total = int(per_edge.sum())
    if total == 0:
        return winding

    edge = np.repeat(np.arange(x1.size), per_edge)
    starts = np.repeat(row_start, per_edge)
    within = np.arange(total) - np.repeat(np.cumsum(per_edge) - per_edge, per_edge)
    rows = starts + within

    y_cross = rows + 0.5
    span = y2[edge] - y1[edge]
    frac = (y_cross - y1[edge]) / span
    xs = x1[edge] + frac * (x2[edge] - x1[edge])
    direction = np.where(span > 0, -1, 1)

    col = np.ceil(xs - 0.5).astype(np.int64)
    keeps = col < w
    rows, col, direction = rows[keeps], np.clip(col, 0, w - 1)[keeps], direction[keeps]

    delta = np.zeros((h, w), dtype=np.int32)
    np.add.at(delta, (rows, col), direction)
    return np.cumsum(delta, axis=1)


def curve_coverage(poly: np.ndarray, h: int, w: int) -> np.ndarray:
    winding = curve_winding(poly, h, w)
    x, y = poly[:, 0], poly[:, 1]
    area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return winding if area >= 0.0 else -winding


def winding_raster(polys: Sequence[np.ndarray], h: int, w: int) -> np.ndarray:
    total = np.zeros((h, w), dtype=np.int32)
    for poly in polys:
        total += curve_coverage(poly, h, w)
    return total


def polygons_from_curves(
    curves, samples_per_segment: int = 6
) -> List[np.ndarray]:
    out = []
    for curve in curves:
        verts = curve.sample_polygon(samples_per_segment)
        out.append(verts.detach().cpu().numpy().astype(np.float64))
    return out
