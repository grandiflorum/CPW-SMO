
from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

import torch
from torch import Tensor

from imaging.aerial import (
    compute_intensity,
    fourier_upsample,
    working_stride,
)
from metrics.cpw import evaluate_epes, filter_corner_edges
from metrics.cpw.cpw_metrics import per_condition_table, summarize_tables
from ret_loss.edge_target import extract_edges_general


def restrict_spectrum(spectrum: Tensor, stride: int) -> Tensor:
    H, W = spectrum.shape
    h, w = H // stride, W // stride
    if (h, w) == (H, W):
        return spectrum
    src = torch.fft.ifftshift(spectrum)
    out = torch.zeros(h, w, dtype=spectrum.dtype, device=spectrum.device)
    ph, pw = h // 2, w // 2
    nh, nw = h - ph - 1, w - pw - 1
    out[:ph + 1, :pw + 1] = src[:ph + 1, :pw + 1]
    if nw:
        out[:ph + 1, w - nw:] = src[:ph + 1, W - nw:]
    if nh:
        out[h - nh:, :pw + 1] = src[H - nh:, :pw + 1]
        if nw:
            out[h - nh:, w - nw:] = src[H - nh:, W - nw:]
    return torch.fft.fftshift(out)


def socs_from_source(source: Tensor, cfg, device: torch.device):
    from cpw_smo.generative_cpw_smo.physics import socs_from_sym
    from cpw_smo.generative_cpw_smo.pixel_source import map_source_to_hopkins
    from optics.source import build_hopkins_grids
    from so.doe_so.symmetry import symmetrize_source

    _, _, fx_hop, fy_hop, _, _, ds = build_hopkins_grids(
        cfg.so.N_s, cfg.so.sigma_max, device,
    )
    sym = symmetrize_source(map_source_to_hopkins(
        source.detach(), fx_hop, fy_hop, cfg.so.sigma_max, ds,
    ))
    with torch.no_grad():
        return socs_from_sym(
            sym, SimpleNamespace(cpw=cfg), device,
            fx_hop=fx_hop, fy_hop=fy_hop, df=ds,
            backend=cfg.socs_backend,
        )


def thin_mask_spectrum(mask: Tensor, pixel_size_nm: float = 1.0) -> Tensor:
    centered = torch.fft.ifftshift(mask)
    spectrum = torch.fft.fftshift(torch.fft.fft2(centered))
    return spectrum * (float(pixel_size_nm) ** 2)


def pixel_mask_intensities(mask: Tensor, socs0, socs2, cfg) -> tuple:
    H, W = mask.shape
    p = float(cfg.mo.pixel_size_nm)
    stride = working_stride(H, W, p, float(cfg.mo.working_pixel_nm))
    spectrum = thin_mask_spectrum(mask, p)
    if stride > 1:
        spectrum = restrict_spectrum(spectrum, stride)
    pixel = p * stride
    with torch.no_grad():
        I0 = compute_intensity(
            spectrum, socs0, pixel, cfg.mo.wavelength_nm, cfg.mo.na,
        )
        I2 = compute_intensity(
            spectrum, socs2, pixel, cfg.mo.wavelength_nm, cfg.mo.na,
        )
    if stride > 1:
        I0 = fourier_upsample(I0, H, W)
        I2 = fourier_upsample(I2, H, W)
    return I0, I2


def pixel_per_condition_table(
    targets: Sequence[Tensor],
    names: Sequence[str],
    masks: Sequence[Tensor],
    cfg,
    socs0,
    socs2,
) -> Dict:
    conditions = [(float(d), float(z)) for d, z in cfg.pw.process_conditions]
    tables: Dict[str, List[Dict]] = {}
    n_points: Dict[str, int] = {}
    n_excluded: Dict[str, int] = {}
    for target, name, mask in zip(targets, names, masks):
        edge = extract_edges_general(
            target, num_points=cfg.pw.num_points, device=target.device,
        )
        metric_edges = filter_corner_edges(
            edge, target,
            angle_deg=cfg.pw.corner_angle_deg,
            exclude_nm=cfg.pw.metric_corner_exclude_nm,
            pixel_size_nm=cfg.mo.pixel_size_nm,
        )
        n_points[name] = int(metric_edges.num_points)
        n_excluded[name] = int(edge.num_points - metric_edges.num_points)

        I0, I2 = pixel_mask_intensities(mask, socs0, socs2, cfg)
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
        tables[name] = rows
    return summarize_tables(tables, n_points, n_excluded, cfg)


def curve_jobs(
    targets: Sequence[Tensor],
    names: Sequence[str],
    curve_sets: Sequence[object],
    cfg,
    device: torch.device,
    edges: Optional[Sequence[object]] = None,
):
    from cpw_smo.generative_cpw_smo.infer import warm_start_jobs

    ring = SimpleNamespace(cpw=cfg, pw=cfg.pw)
    return warm_start_jobs(
        targets, names, curve_sets, ring, device,
        edges=edges,
    )


def grade_group(
    targets: Sequence[Tensor],
    names: Sequence[str],
    masks: Sequence[object],
    mask_kind: str,
    source: Tensor,
    cfg,
    device: torch.device,
    socs=None,
    edges: Optional[Sequence[object]] = None,
) -> Dict:
    if socs is None:
        socs = socs_from_source(source, cfg, device)
    socs0, socs2 = socs
    if mask_kind == "curves":
        jobs = curve_jobs(targets, names, masks, cfg, device, edges=edges)
        return per_condition_table(jobs, cfg, socs0, socs2)
    if mask_kind == "pixel":
        return pixel_per_condition_table(targets, names, masks, cfg, socs0, socs2)
    raise ValueError(f"mask_kind must be 'curves' or 'pixel', got {mask_kind!r}")
