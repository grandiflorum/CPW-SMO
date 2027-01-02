from typing import Dict, List, Sequence, Tuple

import torch
from torch import Tensor

from imaging.aerial import (
    compute_aerial_image,
    compute_intensity,
    fourier_upsample,
    working_stride,
)
from mo.B_spline_mo.polygon_ft import mask_spectrum_from_curves
from ret_loss.implicit_epe import ImplicitEPE

from .corner_filter import filter_corner_edges


def evaluate_epes(
    I0: Tensor,
    I2: Tensor,
    dose: float,
    defocus_nm: float,
    edge_target,
    pixel_size_nm: float,
    max_search_nm: float,
    K: int,
    threshold: float,
) -> Tuple[float, float, float]:
    device = I0.device
    I_c = compute_aerial_image(I0, I2, dose_ratio=dose, defocus_nm=defocus_nm)
    max_search_px = max_search_nm / pixel_size_nm
    t_samples = torch.linspace(-max_search_px, max_search_px, K, device=device)

    epes_nm = ImplicitEPE.apply(
        I_c, edge_target.positions, edge_target.normals, t_samples,
        threshold, pixel_size_nm, max_search_nm,
    )
    epe_abs = epes_nm.abs()
    return (
        float(epe_abs.mean().item()),
        float(epe_abs.max().item()),
        float(torch.quantile(epe_abs, 0.99).item()),
    )


def _largest_rectangle(pass_grid: Sequence[Sequence[bool]]) -> Dict:
    n_dose = len(pass_grid)
    n_defocus = len(pass_grid[0]) if n_dose else 0
    best = None
    for i0 in range(n_dose):
        for i1 in range(i0 + 1, n_dose + 1):
            for j0 in range(n_defocus):
                for j1 in range(j0 + 1, n_defocus + 1):
                    if all(pass_grid[i][j] for i in range(i0, i1) for j in range(j0, j1)):
                        area = (i1 - i0) * (j1 - j0)
                        if best is None or area > best["area"]:
                            best = {
                                "area": area,
                                "dose_index_range": [i0, i1 - 1],
                                "defocus_index_range": [j0, j1 - 1],
                            }
    return best


def _latitude_line(pass_line: Sequence[bool], nominal: int) -> List[int]:
    if not pass_line[nominal]:
        return []
    lo = hi = nominal
    while lo > 0 and pass_line[lo - 1]:
        lo -= 1
    while hi < len(pass_line) - 1 and pass_line[hi + 1]:
        hi += 1
    return [lo, hi]


def _job_intensities(job, cfg, socs0, socs2):
    model = job.model
    H, W = model.H, model.W
    stride = working_stride(
        H, W, model.pixel_size_nm, getattr(cfg.mo, "working_pixel_nm", 1.0),
    )
    pixel = model.pixel_size_nm * stride
    if stride > 1:
        spectrum = mask_spectrum_from_curves(
            list(model.curves), H // stride, W // stride, pixel,
            model.wavelength_nm, model.na, model.freq_margin,
            model.samples_per_segment,
        )
    else:
        spectrum = model()
    I0 = compute_intensity(spectrum, socs0, pixel, model.wavelength_nm, model.na)
    I2 = compute_intensity(spectrum, socs2, pixel, model.wavelength_nm, model.na)
    return fourier_upsample(I0, H, W), fourier_upsample(I2, H, W)


def pass_grid(
    tables: Dict[str, List[Dict]],
    doses: Sequence[float],
    defocuses: Sequence[float],
    column: str,
    limit: float,
) -> List[List[bool]]:
    lookup = {
        name: {(row["dose"], row["defocus_nm"]): row[column] for row in rows}
        for name, rows in tables.items()
    }
    return [
        [
            all(lookup[name].get((dose, defocus), float("inf")) < limit for name in lookup)
            for defocus in defocuses
        ]
        for dose in doses
    ]


def mirror_defocus_grid(
    pass_grid: Sequence[Sequence[bool]],
    defocuses: Sequence[float],
) -> Tuple[List[List[bool]], List[float]]:
    lookup = {abs(float(z)): j for j, z in enumerate(defocuses)}
    full = sorted({float(z) for z in defocuses} | {-float(z) for z in defocuses})
    grid = [[bool(row[lookup[abs(z)]]) for z in full] for row in pass_grid]
    return grid, full


def common_window(
    pass_grid: Sequence[Sequence[bool]],
    doses: Sequence[float],
    defocuses: Sequence[float],
) -> Dict:
    n_dose, n_defocus = len(doses), len(defocuses)
    passing = [
        (float(doses[i]), float(defocuses[j]))
        for i in range(n_dose) for j in range(n_defocus) if pass_grid[i][j]
    ]
    result = {
        "n_conditions": n_dose * n_defocus,
        "n_pass": len(passing),
        "fraction_pass": len(passing) / (n_dose * n_defocus) if n_dose * n_defocus else 0.0,
        "conditions_pass": [{"dose": d, "defocus_nm": z} for d, z in passing],
    }

    rect = _largest_rectangle(pass_grid)
    if rect is None:
        result["largest_rectangle"] = None
    else:
        i_lo, i_hi = rect["dose_index_range"]
        j_lo, j_hi = rect["defocus_index_range"]
        z_lo, z_hi = float(defocuses[j_lo]), float(defocuses[j_hi])
        magnitudes = [abs(float(defocuses[j])) for j in range(j_lo, j_hi + 1)]
        result["largest_rectangle"] = {
            "n_conditions": rect["area"],
            "n_doses": i_hi - i_lo + 1,
            "n_defocuses": j_hi - j_lo + 1,
            "dose_range": [float(doses[i_lo]), float(doses[i_hi])],
            "defocus_range_nm": [z_lo, z_hi],
            "z_sq_range_nm2": [min(magnitudes) ** 2, max(magnitudes) ** 2],
        }

    i_nom = min(range(n_dose), key=lambda i: abs(float(doses[i]) - 1.0))
    j_nom = min(range(n_defocus), key=lambda j: abs(float(defocuses[j])))
    dose_run = _latitude_line([pass_grid[i][j_nom] for i in range(n_dose)], i_nom)
    defocus_run = _latitude_line([pass_grid[i_nom][j] for j in range(n_defocus)], j_nom)
    result["dose_latitude"] = [float(doses[i]) for i in dose_run] if dose_run else None
    result["defocus_latitude_nm"] = (
        [float(defocuses[j]) for j in defocus_run] if defocus_run else None
    )
    result["nominal"] = {"dose": float(doses[i_nom]), "defocus_nm": float(defocuses[j_nom])}
    return result


def summarize_tables(tables, n_points, n_excluded, cfg) -> Dict:
    conditions = [(float(d), float(z)) for d, z in cfg.pw.process_conditions]
    doses = sorted({d for d, _ in conditions})
    defocuses = sorted({z for _, z in conditions})
    violation = float(cfg.pw.epe_vio_nm)

    result = {
        "epe_vio_nm": violation,
        "doses": doses,
        "defocuses_nm": defocuses,
        "pass_statistic": "mean_abs_epe_nm",
        "corner_angle_deg": float(cfg.pw.corner_angle_deg),
        "metric_corner_exclude_nm": float(cfg.pw.metric_corner_exclude_nm),
        "n_eval_points": n_points,
        "n_corner_points_excluded": n_excluded,
        "targets": tables,
        "per_target_max_abs_epe_nm": {
            name: max(row["max_abs_epe_nm"] for row in rows)
            for name, rows in tables.items()
        },
        "per_target_worst_mean_abs_epe_nm": {
            name: max(row["mean_abs_epe_nm"] for row in rows)
            for name, rows in tables.items()
        },
    }

    statistics = (
        ("mean", "mean_abs_epe_nm"),
        ("p99", "p99_abs_epe_nm"),
        ("all_points", "max_abs_epe_nm"),
    )
    for label, column in statistics:
        half = pass_grid(tables, doses, defocuses, column, violation)
        full, full_defocuses = mirror_defocus_grid(half, defocuses)
        result[f"common_window_{label}"] = common_window(full, doses, full_defocuses)
        result[f"common_window_half_grid_{label}"] = common_window(
            half, doses, defocuses,
        )
    result["defocuses_full_nm"] = full_defocuses
    return result


def per_condition_table(jobs, config, socs0, socs2) -> Dict:
    cfg = config
    conditions = [(float(d), float(z)) for d, z in cfg.pw.process_conditions]

    tables: Dict[str, List[Dict]] = {}
    n_points: Dict[str, int] = {}
    n_excluded: Dict[str, int] = {}
    for job in jobs:
        metric_edges = filter_corner_edges(
            job.edge_target, job.target,
            angle_deg=cfg.pw.corner_angle_deg,
            exclude_nm=cfg.pw.metric_corner_exclude_nm,
            pixel_size_nm=cfg.mo.pixel_size_nm,
        )
        n_points[job.name] = int(metric_edges.num_points)
        n_excluded[job.name] = int(job.edge_target.num_points - metric_edges.num_points)

        with torch.no_grad():
            I0, I2 = _job_intensities(job, cfg, socs0, socs2)
            rows = []
            for dose, defocus in conditions:
                mean_abs, max_abs, p99_abs = evaluate_epes(
                    I0, I2, dose, defocus, metric_edges,
                    cfg.mo.pixel_size_nm, cfg.pw.max_search_nm,
                    cfg.pw.K_samples, cfg.mo.resist_threshold,
                )
                rows.append({
                    "dose": dose,
                    "defocus_nm": defocus,
                    "mean_abs_epe_nm": mean_abs,
                    "max_abs_epe_nm": max_abs,
                    "p99_abs_epe_nm": p99_abs,
                })
        tables[job.name] = rows

    return summarize_tables(tables, n_points, n_excluded, cfg)
