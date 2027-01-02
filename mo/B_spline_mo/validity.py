
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch import Tensor

from .bspline import ClosedCubicBSpline
from .initialization import fit_closed_bspline, redistribute_closed_bspline
from .raster import curve_coverage, polygons_from_curves


def validate_curve_set(
    ctrl_pts: Sequence[Tensor],
    h: int,
    w: int,
    *,
    samples_per_segment: int = 6,
    min_area_px: float = 50.0,
) -> Dict:
    curves = [ClosedCubicBSpline(p) for p in ctrl_pts]
    polys = polygons_from_curves(curves, samples_per_segment)

    covered_count = np.zeros((h, w), dtype=np.uint8)
    signed_sum = np.zeros((h, w), dtype=np.int32)
    n_folded = fold_mass = n_below_min_area = 0

    for poly in polys:
        winding = curve_coverage(poly, h, w)
        covered = winding != 0
        folded = covered & (winding != 1)
        if folded.any():
            n_folded += 1
            fold_mass += int(folded.sum())
        if abs(cv2.contourArea(poly.astype(np.float32))) < min_area_px:
            n_below_min_area += 1
        covered_count += covered
        signed_sum += winding

    overlap_px = int((covered_count >= 2).sum())
    evenodd_hole_px = int(((covered_count >= 1) & (signed_sum % 2 == 0)).sum())

    problems: List[str] = []
    if n_folded:
        problems.append(f"{n_folded} curve(s) are not simple")
    if overlap_px:
        problems.append(f"{overlap_px}px covered by more than one curve")
    if n_below_min_area:
        problems.append(f"{n_below_min_area} curve(s) below {min_area_px:g}px^2")

    return {
        "valid": not problems,
        "n_curves": len(curves),
        "n_folded": n_folded,
        "n_below_min_area": n_below_min_area,
        "fold_mass_px": fold_mass,
        "overlap_px": overlap_px,
        "evenodd_hole_px": evenodd_hole_px,
        "problems": problems,
    }


def _fit_valid_piece(
    verts: Tensor,
    n_ctrl_pts: int,
    h: int,
    w: int,
    *,
    samples_per_segment: int = 6,
    min_area_px: float = 50.0,
) -> Optional[Tensor]:
    for n in (n_ctrl_pts, max(8, n_ctrl_pts // 2), max(8, n_ctrl_pts // 4), 8):
        try:
            fitted = fit_closed_bspline(verts, n, n_samples=200)
            fitted = redistribute_closed_bspline(fitted, n, n_samples=400)
        except RuntimeError:
            continue
        curve = ClosedCubicBSpline(fitted)
        poly = curve.sample_polygon(samples_per_segment).detach().cpu().numpy()
        winding = curve_coverage(poly, h, w)
        covered = winding != 0
        if not covered.any():
            continue
        if (covered & (winding != 1)).any():
            continue
        if abs(cv2.contourArea(poly.astype(np.float32))) < min_area_px:
            continue
        return fitted
    return None


def repair_curve_set(
    ctrl_pts: Sequence[Tensor],
    h: int,
    w: int,
    *,
    samples_per_segment: int = 6,
    min_area_px: float = 50.0,
) -> Tuple[List[Tensor], Dict]:
    device = ctrl_pts[0].device if len(ctrl_pts) else torch.device("cpu")
    out: List[Tensor] = []
    sources: List[int] = []
    kinds: List[str] = []
    report = {
        "n_kept": 0, "n_repaired": 0, "n_dropped": 0,
        "n_dropped_invalid": 0, "n_dropped_small": 0, "n_pieces": 0,
        "n_dropped_overlap": 0,
    }

    for index, pts in enumerate(ctrl_pts):
        curve = ClosedCubicBSpline(pts)
        poly = curve.sample_polygon(samples_per_segment).detach().cpu().numpy()
        winding = curve_coverage(poly, h, w)
        covered = winding != 0

        if not (covered & (winding != 1)).any():
            if abs(cv2.contourArea(poly.astype(np.float32))) < min_area_px:
                report["n_dropped_small"] += 1
                continue
            out.append(pts.detach())
            sources.append(index)
            kinds.append("kept")
            report["n_kept"] += 1
            continue

        contours, _ = cv2.findContours(
            covered.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE,
        )
        pieces = [
            cnt[:, 0, :] for cnt in contours
            if abs(cv2.contourArea(cnt)) >= min_area_px
        ]
        if not pieces:
            report["n_dropped"] += 1
            continue

        for piece in pieces:
            verts = torch.from_numpy(piece.astype(np.float32)).to(device=device)
            fitted = _fit_valid_piece(
                verts, curve.n, h, w,
                samples_per_segment=samples_per_segment,
                min_area_px=min_area_px,
            )
            if fitted is None:
                report["n_dropped_invalid"] += 1
                continue
            out.append(fitted)
            sources.append(index)
            kinds.append("piece")
            report["n_pieces"] += 1

        report["n_repaired"] += 1

    out, sources = _drop_residual_overlaps(
        out, sources, kinds, h, w, samples_per_segment, report,
    )
    report["sources"] = sources
    return out, report


def _drop_residual_overlaps(
    out: List[Tensor],
    sources: List[int],
    kinds: List[str],
    h: int,
    w: int,
    samples_per_segment: int,
    report: Dict,
    max_drops: int = 8,
) -> Tuple[List[Tensor], List[int]]:
    if len(out) < 2:
        return out, sources
    for _ in range(max_drops):
        curves = [ClosedCubicBSpline(p) for p in out]
        polys = polygons_from_curves(curves, samples_per_segment)
        masks = [curve_coverage(p, h, w) != 0 for p in polys]
        covered_count = np.zeros((h, w), dtype=np.uint8)
        for mask in masks:
            covered_count += mask.astype(np.uint8)
        overlap = covered_count >= 2
        if not overlap.any():
            break
        involved = [i for i, mask in enumerate(masks) if (mask & overlap).any()]
        if not involved:
            break
        areas = [abs(cv2.contourArea(polys[i].astype(np.float32))) for i in involved]
        victim = involved[int(np.argmin(areas))]
        del out[victim], sources[victim]
        report["n_dropped_overlap"] += 1
        if kinds[victim] == "kept":
            report["n_kept"] -= 1
        else:
            report["n_pieces"] -= 1
        del kinds[victim]
    return out, sources
