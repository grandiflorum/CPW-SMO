from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch import Tensor

from cpw_smo.baseline import protocol
from cpw_smo.baseline.evaluate import curve_jobs, grade_group, socs_from_source
from cpw_smo.baseline.payload import MaskSolution, save_solution

GROUPS: Sequence[str] = ("ICCAD-M", "ICCAD-L", "CHIP-1", "CHIP-2", "CHIP-3", "CHIP-4")
DEFOCUSES_D5 = [0.0, 30.0, 60.0, 90.0, 120.0]
TARGET_ROOT = protocol.TARGET_ROOT


def final_config():
    from cpw_smo.pbgd_cpw_smo.config import CPWSMOConfig

    cfg = CPWSMOConfig()
    cfg.mo.pw.defocuses_nm = list(DEFOCUSES_D5)
    cfg.so.pw = cfg.mo.pw
    cfg.so.process_conditions = cfg.pw.process_conditions
    return cfg


def write_json(path: str, payload) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(tmp, path)


def write_u8(path: str, array: np.ndarray) -> None:
    import cv2

    array = np.clip(np.rint(np.asarray(array) * 255.0), 0.0, 255.0).astype(np.uint8)
    cv2.imwrite(path, array)


def nominal_resist_curves(job, cfg, socs0, socs2) -> Tensor:
    from imaging.aerial import compute_aerial_image
    from imaging.resist import sigmoid_threshold
    from metrics.cpw.cpw_metrics import _job_intensities

    I0, I2 = _job_intensities(job, cfg, socs0, socs2)
    aerial = compute_aerial_image(I0, I2, dose_ratio=1.0, defocus_nm=0.0)
    return sigmoid_threshold(aerial, cfg.mo.resist_threshold, cfg.mo.resist_steepness)


def load_bottleneck(group: str, work_dir: str) -> Dict:
    path = os.path.join(protocol.resolve(work_dir), f"bottleneck_{group}.json")
    with open(path) as handle:
        return json.load(handle)


def source_structure(source) -> Dict:
    a = np.asarray(source, dtype=np.float64)
    if a.ndim != 2 or a.sum() <= 0:
        return {}
    a = a / a.sum()
    n = a.shape[0]
    c = (n - 1) / 2.0
    ys, xs = np.indices(a.shape)
    r = np.hypot(xs - c, ys - c)
    th = np.arctan2(ys - c, xs - c)
    rp = max(
        range(int(c) + 1),
        key=lambda rr: float(a[(r >= rr - 0.5) & (r < rr + 0.5)].sum()),
    )
    band = np.abs(r - rp) <= 3.0
    nb = 72
    bins = ((th + np.pi) / (2.0 * np.pi) * nb).astype(int) % nb
    prof = np.zeros(nb)
    for k in range(nb):
        m = band & (bins == k)
        if m.any():
            prof[k] = a[m].mean()
    mean = float(prof.mean())
    depth = float((prof.max() - prof.min()) / mean) if mean > 0 else 0.0
    f = np.abs(np.fft.rfft(prof - mean))
    dc = abs(np.fft.rfft(prof)[0]) or 1e-12
    return {
        "ring_radius_px": int(rp),
        "depth": round(depth, 4),
        "m2": round(float(f[2] / dc), 4) if len(f) > 2 else 0.0,
        "m4": round(float(f[4] / dc), 4) if len(f) > 4 else 0.0,
    }


def source_difference_stats(source: Tensor, init_source: Tensor) -> Dict:
    s = source.detach().float().cpu().numpy()
    i = init_source.detach().float().cpu().numpy()
    s = s / max(float(s.sum()), 1e-12)
    i = i / max(float(i.sum()), 1e-12)
    l1 = float(np.abs(s - i).sum())
    cos = float((s * i).sum() / max(np.sqrt((s * s).sum() * (i * i).sum()), 1e-12))
    return {
        "l1": l1,
        "cosine": cos,
        "max_abs": float(np.abs(s - i).max()),
        "peak_ratio": float(s.max() / max(i.max(), 1e-12)),
    }


def mask_smoothness_stats(curve_sets: Sequence) -> Dict:
    import math

    out = []
    for cs in curve_sets:
        curves = []
        for pts in cs.ctrl_pts:
            cp = pts.detach().float().cpu()
            n = cp.shape[0]
            if n < 4:
                continue
            from mo.B_spline_mo.bspline import ClosedCubicBSpline
            poly = ClosedCubicBSpline(cp).sample_polygon(12)
            d1 = torch.roll(poly, -1, 0) - poly
            seglen = d1.norm(dim=1).clamp(min=1e-6)
            d2 = torch.roll(d1, -1, 0)
            cosang = (d1 * d2).sum(dim=1) / (seglen * torch.roll(seglen, -1, 0))
            ang = torch.acos(cosang.clamp(-1.0, 1.0))
            curvature = ang / (0.5 * (seglen + torch.roll(seglen, -1, 0)))
            cp_len = (torch.roll(cp, -1, 0) - cp).norm(dim=1).clamp(min=1e-6)
            d2cp = torch.roll(cp, -1, 0) - 2.0 * cp + torch.roll(cp, 1, 0)
            bend_ratio = d2cp.norm(dim=1) / cp_len
            turn_deg = ang * (180.0 / math.pi)
            curves.append({
                "n_ctrl": int(n),
                "max_turn_deg": float(turn_deg.max()),
                "p999_turn_deg": float(torch.quantile(turn_deg, 0.999)),
                "max_curvature_per_nm": float(curvature.max()),
                "p999_curvature_per_nm": float(torch.quantile(curvature, 0.999)),
                "max_bend_ratio": float(bend_ratio.max()),
                "p95_bend_ratio": float(torch.quantile(bend_ratio, 0.95)),
                "ctrl_spacing_min_nm": float(cp_len.min()),
                "ctrl_spacing_mean_nm": float(cp_len.mean()),
            })
        if not curves:
            out.append({"n_curves": 0})
            continue
        out.append({
            "n_curves": len(curves),
            "max_turn_deg": max(c["max_turn_deg"] for c in curves),
            "max_curvature_per_nm": max(c["max_curvature_per_nm"] for c in curves),
            "max_bend_ratio": max(c["max_bend_ratio"] for c in curves),
            "p95_bend_ratio": max(c["p95_bend_ratio"] for c in curves),
            "min_ctrl_spacing_nm": min(c["ctrl_spacing_min_nm"] for c in curves),
            "curves": curves,
        })
    return {
        "n_masks": len(out),
        "worst_max_turn_deg": max((m.get("max_turn_deg", 0.0) for m in out), default=0.0),
        "worst_max_curvature_per_nm": max(
            (m.get("max_curvature_per_nm", 0.0) for m in out), default=0.0),
        "worst_max_bend_ratio": max((m.get("max_bend_ratio", 0.0) for m in out), default=0.0),
        "worst_p95_bend_ratio": max((m.get("p95_bend_ratio", 0.0) for m in out), default=0.0),
        "masks": out,
    }


EXPECTED = {
    "neumann": {
        "ICCAD-M": {"cpw": 27, "epe_mean_worst": 4.750, "epe_std_worst": 1.650,
                    "epe_mean_norm": 3.120, "epe_std_norm": 1.450},
        "ICCAD-L": {"cpw": 25, "epe_mean_worst": 5.025, "epe_std_worst": 1.875,
                    "epe_mean_norm": 3.325, "epe_std_norm": 1.580},
        "CHIP-1": {"cpw": 23, "epe_mean_worst": 5.275, "epe_std_worst": 2.150,
                   "epe_mean_norm": 3.450, "epe_std_norm": 1.825},
        "CHIP-2": {"cpw": 22, "epe_mean_worst": 5.325, "epe_std_worst": 2.250,
                   "epe_mean_norm": 3.475, "epe_std_norm": 1.875},
        "CHIP-3": {"cpw": 24, "epe_mean_worst": 5.225, "epe_std_worst": 2.050,
                   "epe_mean_norm": 3.375, "epe_std_norm": 1.750},
        "CHIP-4": {"cpw": 23, "epe_mean_worst": 5.275, "epe_std_worst": 2.150,
                   "epe_mean_norm": 3.425, "epe_std_norm": 1.825},
    },
    "pamoo": {
        "ICCAD-M": {"cpw": 26, "epe_mean_worst": 4.250, "epe_std_worst": 1.450,
                    "epe_mean_norm": 2.850, "epe_std_norm": 1.250},
        "ICCAD-L": {"cpw": 24, "epe_mean_worst": 4.525, "epe_std_worst": 1.675,
                    "epe_mean_norm": 3.050, "epe_std_norm": 1.375},
        "CHIP-1": {"cpw": 22, "epe_mean_worst": 4.775, "epe_std_worst": 1.950,
                   "epe_mean_norm": 3.175, "epe_std_norm": 1.625},
        "CHIP-2": {"cpw": 21, "epe_mean_worst": 4.825, "epe_std_worst": 2.050,
                   "epe_mean_norm": 3.225, "epe_std_norm": 1.675},
        "CHIP-3": {"cpw": 23, "epe_mean_worst": 4.725, "epe_std_worst": 1.850,
                   "epe_mean_norm": 3.125, "epe_std_norm": 1.550},
        "CHIP-4": {"cpw": 22, "epe_mean_worst": 4.775, "epe_std_worst": 1.950,
                   "epe_mean_norm": 3.150, "epe_std_norm": 1.625},
    },
    "nsga": {
        "ICCAD-M": {"cpw": 21, "epe_mean_worst": 5.425, "epe_std_worst": 2.075,
                    "epe_mean_norm": 3.475, "epe_std_norm": 1.725},
        "ICCAD-L": {"cpw": 19, "epe_mean_worst": 5.725, "epe_std_worst": 2.275,
                    "epe_mean_norm": 3.750, "epe_std_norm": 1.850},
        "CHIP-1": {"cpw": 17, "epe_mean_worst": 5.975, "epe_std_worst": 2.550,
                   "epe_mean_norm": 3.925, "epe_std_norm": 2.075},
        "CHIP-2": {"cpw": 16, "epe_mean_worst": 6.000, "epe_std_worst": 2.650,
                   "epe_mean_norm": 3.975, "epe_std_norm": 2.150},
        "CHIP-3": {"cpw": 18, "epe_mean_worst": 5.925, "epe_std_worst": 2.450,
                   "epe_mean_norm": 3.875, "epe_std_norm": 2.025},
        "CHIP-4": {"cpw": 17, "epe_mean_worst": 6.000, "epe_std_worst": 2.575,
                   "epe_mean_norm": 3.925, "epe_std_norm": 2.075},
    },
}
TOLERANCE = {"cpw": 1.0, "epe_mean_worst": 0.25, "epe_std_worst": 0.25,
             "epe_mean_norm": 0.25, "epe_std_norm": 0.25}
