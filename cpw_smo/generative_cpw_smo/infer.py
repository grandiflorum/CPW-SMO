import os
import sys
from typing import Dict, List, Sequence, Tuple

import torch
from torch import Tensor

_proj_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_hopkins_dir = os.path.join(_proj_root, "lithosim", "gen_hopkins")
for _p in [_proj_root, _hopkins_dir]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from .config import GenerativeConfig
from .curves import MAIN, CurveSet
from .model import GenerativeCPWSMO
from .polygons import (
    batch_main_splines, batch_polygon_sets, order_splines_to_polygons,
    rasterize_polygon_set, target_to_polygons,
)
from .spectral import illumination_support

def load_model(path: str, device: torch.device) -> Tuple[GenerativeCPWSMO, GenerativeConfig]:
    payload = torch.load(path, map_location=device, weights_only=False)
    embedded_post = None
    embedded_rec = None
    embedded_staged = None
    if (isinstance(payload, dict) and isinstance(payload.get("model"), dict)
            and "config" in payload["model"]):
        embedded_post = payload["model"].get("mask_postprocessor")
        embedded_rec = payload["model"].get("recovery_postprocessor")
        embedded_staged = payload["model"].get("staged_refinement")
        payload = payload["model"]
    cfg = payload["config"]
    model = GenerativeCPWSMO(cfg).to(device)
    try:
        model.load_state_dict(payload["model"])
    except RuntimeError:
        own = model.state_dict()
        filtered = {
            k: v for k, v in payload["model"].items()
            if k in own and own[k].shape == v.shape
        }
        model.load_state_dict(filtered, strict=False)
    model._bundle_postprocessor = embedded_post
    model._bundle_recovery = embedded_rec
    model._bundle_recovery_ref = None
    model._bundle_staged = embedded_staged
    model._bundle_staged_refs = None
    model.eval()
    return model, cfg


def build_inputs(
    targets: Sequence[Tensor], cfg: GenerativeConfig, device: torch.device
) -> Tuple[Dict[str, Tensor], Tensor, Dict[str, Tensor]]:

    from mo.B_spline_mo.initialization import initialize_main_features

    polys = [
        target_to_polygons(t, cfg.n_vertices_per_polygon, cfg.max_contours_per_target)
        for t in targets
    ]
    batch = batch_polygon_sets(
        [polys], cfg.max_targets, cfg.max_contours_per_target, cfg.n_vertices_per_polygon
    )
    support_maps = torch.stack(
        [
            illumination_support(
                t, cfg.N_s, cfg.cpw.so.sigma_max,
                cfg.cpw.so.wavelength_nm, cfg.cpw.so.na,
            )
            for t in targets
        ]
    )
    batch["support_per_target"] = support_maps.unsqueeze(0)
    if getattr(cfg.model, "use_target_raster", True):
        rsize = int(getattr(cfg.model, "target_raster_size", 64))
        rasters = torch.stack([
            rasterize_polygon_set(p, rsize) for p in polys
        ])
        batch["target_raster"] = rasters.unsqueeze(0)
    if getattr(cfg.model, "use_phys_source_features", True):
        from .source_decoder import physical_spectrum_from_batch

        batch["phys_spec"] = physical_spectrum_from_batch(batch, device=torch.device("cpu"))
    batch = {k: v.to(device) for k, v in batch.items()}
    support = support_maps.sum(dim=0, keepdim=True).to(device)
    mains = [initialize_main_features(t, cfg.n_ctrl_pts, device) for t in targets]
    mains = [order_splines_to_polygons(m, p) for m, p in zip(mains, polys)]
    splines = batch_main_splines(
        [mains], cfg.max_targets, cfg.max_contours_per_target, cfg.n_ctrl_pts
    )
    return batch, support, {k: v.to(device) for k, v in splines.items()}


def warm_start_jobs(
    targets: Sequence[Tensor],
    names: Sequence[str],
    curve_sets: Sequence[CurveSet],
    cfg: GenerativeConfig,
    device: torch.device,
    edges=None,
) -> List["object"]:
    from mo.B_spline_mo.bspline import ClosedCubicBSpline
    from mo.B_spline_mo.mask_model import BSplineMask
    from batch_mo.B_spline_batch_mo.batch_optimizer import MaskJob
    from ret_loss.edge_target import extract_edges_general

    mo = cfg.cpw.mo
    jobs = []
    for i, (target, name, cs) in enumerate(zip(targets, names, curve_sets)):
        if cs.n_curves == 0:
            raise ValueError(f"{name}: the generator produced no curves")
        H, W = target.shape
        curves = [ClosedCubicBSpline(p.to(device)) for p in cs.ctrl_pts]
        model = BSplineMask(
            curves, H, W, mo.pixel_size_nm, mo.wavelength_nm, mo.na,
            mo.freq_margin, mo.polygon_samples_per_segment,
        ).to(device)
        if edges is not None:
            edge = edges[i] if isinstance(edges, (list, tuple)) else edges
        else:
            edge = extract_edges_general(
                target, num_points=cfg.pw.num_points, device=device)
        jobs.append(
            MaskJob(
                name=name, target=target, edge_target=edge, model=model,
                constraint=None, save_dir=None, device=device,
                n_main=sum(1 for cls in cs.classes if cls == MAIN),
            )
        )
    return jobs
