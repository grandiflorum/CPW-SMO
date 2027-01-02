from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import torch
from torch import Tensor

@dataclass
class PolygonSet:

    verts: Tensor
    n_valid_verts: Tensor
    mask: Tensor
    bbox_center: Tensor
    bbox_size: Tensor

    @property
    def n_contours(self) -> int:
        return int(self.mask.sum().item())

def _adaptive_approx(
    contour: np.ndarray,
    n_vertices: int,
    eps_lo: float = 0.05,
    eps_hi: float = 400.0,
    iters: int = 24,
) -> np.ndarray:

    import cv2

    lo, hi = eps_lo, eps_hi
    best = cv2.approxPolyDP(contour, eps_lo, True)
    if best.shape[0] <= n_vertices:
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            cand = cv2.approxPolyDP(contour, mid, True)
            if cand.shape[0] <= n_vertices:
                best, hi = cand, mid
            else:
                lo = mid
        return best
    return cv2.approxPolyDP(contour, eps_lo, True)

def target_to_polygons(
    target: Tensor,
    n_vertices: int = 64,
    max_contours: int = 64,
    min_vertices: int = 8,
) -> PolygonSet:

    import cv2

    img = (target.detach().cpu().numpy() * 255).astype(np.uint8)
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if c.shape[0] >= min_vertices]
    if not contours:
        raise ValueError(
            "no contours with at least "
            f"{min_vertices} vertices in the target; the layout is empty or degenerate"
        )

    def sort_key(c):
        x, y, w, h = cv2.boundingRect(c)
        return (-float(cv2.contourArea(c)), y, x)

    contours = sorted(contours, key=sort_key)[:max_contours]

    polys: List[np.ndarray] = []
    for cnt in contours:
        approx = _adaptive_approx(cnt, n_vertices)
        pts = approx[:, 0, :].astype(np.float64)
        if pts.shape[0] > n_vertices:
            pts_closed = np.concatenate([pts, pts[:1]], axis=0)
            d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts_closed, axis=0), axis=1))]
            if d[-1] <= 0:
                raise ValueError("degenerate contour with zero perimeter")
            t = np.linspace(0.0, d[-1], n_vertices, endpoint=False)
            pts = np.stack(
                [np.interp(t, d, pts_closed[:, 0]), np.interp(t, d, pts_closed[:, 1])],
                axis=1,
            )
        polys.append(pts)

    all_pts = np.concatenate(polys, axis=0)
    lo, hi = all_pts.min(axis=0), all_pts.max(axis=0)
    size = np.maximum(hi - lo, 1e-6)
    center = 0.5 * (lo + hi)

    C = len(polys)
    verts = np.zeros((C, n_vertices, 2), dtype=np.float32)
    n_valid = np.zeros(C, dtype=np.int64)
    for c, pts in enumerate(polys):
        k = pts.shape[0]
        norm = (pts - center) / size
        verts[c, :k] = norm.astype(np.float32)
        if k < n_vertices:
            verts[c, k:] = verts[c, k - 1]
        n_valid[c] = k

    return PolygonSet(
        verts=torch.from_numpy(verts),
        n_valid_verts=torch.from_numpy(n_valid),
        mask=torch.ones(C, dtype=torch.bool),
        bbox_center=torch.from_numpy(center.astype(np.float32)),
        bbox_size=torch.from_numpy(size.astype(np.float32)),
    )

def pad_polygon_sets(
    sets: List[PolygonSet],
    max_contours: int,
    n_vertices: int,
) -> dict:

    n_targets = len(sets)
    C = max(s.n_contours for s in sets)
    V = max(s.verts.shape[0] for s in sets)
    if V > max_contours:
        raise ValueError(
            f"a target has {V} contours, exceeding max_contours={max_contours}; it would be "
            f"silently truncated"
        )

    verts = torch.zeros(n_targets, C, n_vertices, 2)
    vert_mask = torch.zeros(n_targets, C, n_vertices, dtype=torch.bool)
    contour_mask = torch.zeros(n_targets, C, dtype=torch.bool)
    bbox = torch.zeros(n_targets, 4)

    for i, s in enumerate(sets):
        C_s = s.verts.shape[0]
        verts[i, :C_s] = s.verts
        for c in range(C_s):
            k = int(s.n_valid_verts[c])
            vert_mask[i, c, :k] = True
        contour_mask[i, :C_s] = True
        bbox[i, :2] = s.bbox_center
        bbox[i, 2:] = s.bbox_size

    return {
        "verts": verts,
        "vert_mask": vert_mask,
        "contour_mask": contour_mask,
        "target_mask": torch.ones(n_targets, dtype=torch.bool),
        "bbox": bbox,
    }

def batch_polygon_sets(
    groups: List[List[PolygonSet]],
    max_targets: int,
    max_contours: int,
    n_vertices: int,
) -> dict:

    if not groups:
        raise ValueError("groups must be non-empty")
    sizes = [len(g) for g in groups]
    if max(sizes) > max_targets:
        raise ValueError(
            f"a group has {max(sizes)} targets, exceeding max_targets={max_targets}"
        )
    T = max(sizes)

    per = [pad_polygon_sets(g, max_contours, n_vertices) for g in groups]
    B = len(groups)
    C = max(p["verts"].shape[1] for p in per)

    out = {
        "verts": torch.zeros(B, T, C, n_vertices, 2),
        "vert_mask": torch.zeros(B, T, C, n_vertices, dtype=torch.bool),
        "contour_mask": torch.zeros(B, T, C, dtype=torch.bool),
        "target_mask": torch.zeros(B, T, dtype=torch.bool),
        "bbox": torch.zeros(B, T, 4),
    }
    for b, p in enumerate(per):
        n = p["verts"].shape[0]
        c = p["verts"].shape[1]
        out["verts"][b, :n, :c] = p["verts"]
        out["vert_mask"][b, :n, :c] = p["vert_mask"]
        out["contour_mask"][b, :n, :c] = p["contour_mask"]
        out["bbox"][b, :n] = p["bbox"]
        out["target_mask"][b, :n] = True
    return out

def rasterize_polygon_set(
    poly_set: PolygonSet, size: int = 64, extent_factor: float = 1.5,
) -> Tensor:

    import cv2

    canvas = np.zeros((size, size), dtype=np.uint8)
    sx = max(float(poly_set.bbox_size[0]), 1e-6)
    sy = max(float(poly_set.bbox_size[1]), 1e-6)
    extent = extent_factor * max(sx, sy)
    verts = poly_set.verts.detach().cpu().numpy()
    n_valid = poly_set.n_valid_verts.detach().cpu().numpy()
    n_poly = int(poly_set.mask.sum().item())
    for c in range(n_poly):
        k = int(n_valid[c])
        pts = verts[c, :k].astype(np.float64)
        x = (pts[:, 0] * sx / extent + 0.5) * size
        y = (pts[:, 1] * sy / extent + 0.5) * size
        poly = np.stack([x, y], axis=1)
        cv2.fillPoly(canvas, [np.round(poly).astype(np.int32)], 1)
    return torch.from_numpy(canvas.astype(np.float32))

def order_splines_to_polygons(splines: Sequence[Tensor], poly_set: PolygonSet) -> List[Tensor]:

    splines = list(splines)
    n_poly = int(poly_set.mask.sum().item())
    if len(splines) != n_poly:
        return splines

    def _spline_centroid(pts: Tensor) -> np.ndarray:
        arr = pts.detach().to(torch.float32).cpu().numpy()
        return arr.mean(axis=0)

    verts = poly_set.verts.detach().cpu().numpy()
    center = poly_set.bbox_center.cpu().numpy()
    size = poly_set.bbox_size.cpu().numpy()
    n_valid = poly_set.n_valid_verts.cpu().numpy()
    poly_centroids = []
    for c in range(n_poly):
        k = int(n_valid[c])
        absolute = verts[c, :k] * size + center
        poly_centroids.append(absolute.mean(axis=0))
    spline_centroids = np.stack([_spline_centroid(s) for s in splines])
    if n_poly <= 1:
        return splines
    poly_centroids = np.stack(poly_centroids)
    cost = np.linalg.norm(
        poly_centroids[:, None, :] - spline_centroids[None, :, :], axis=-1
    )
    try:
        from scipy.optimize import linear_sum_assignment

        rows, cols = linear_sum_assignment(cost)
    except Exception:
        order = np.argsort(spline_centroids[:, 1] * 1e6 + spline_centroids[:, 0])
        rows, cols = np.arange(n_poly), order
    out: List[Optional[Tensor]] = [None] * n_poly
    for r, c in zip(rows, cols):
        out[int(r)] = splines[int(c)]
    return [s for s in out if s is not None]

def batch_main_splines(
    groups: List[List[List[Tensor]]],
    max_targets: int,
    max_contours: int,
    n_ctrl_pts: int,
) -> dict:

    B = len(groups)
    T = min(max(len(g) for g in groups), max_targets)
    C = 0
    for g in groups:
        for splines in g:
            C = max(C, len(splines))
    C = min(C, max_contours)

    ctrl = torch.zeros(B, T, C, n_ctrl_pts, 2)
    mask = torch.zeros(B, T, C, dtype=torch.bool)
    n_valid = torch.zeros(B, T, C, dtype=torch.long)
    for b, g in enumerate(groups):
        for t, splines in enumerate(g[:T]):
            for c, pts in enumerate(splines[:C]):
                n = int(pts.shape[0])
                if n > n_ctrl_pts:
                    raise ValueError(
                        f"spline ({b},{t},{c}) has {n} control points, more than "
                        f"n_ctrl_pts={n_ctrl_pts}; it would be truncated"
                    )
                ctrl[b, t, c, :n] = pts.detach().to(torch.float32)
                if n < n_ctrl_pts:
                    ctrl[b, t, c, n:] = pts.detach().to(torch.float32)[-1]
                mask[b, t, c] = True
                n_valid[b, t, c] = n
    return {"ctrl": ctrl, "mask": mask, "n_valid": n_valid}
