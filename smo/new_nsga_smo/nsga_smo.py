
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch import Tensor

_proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_hopkins_dir = os.path.join(_proj_root, "lithosim", "gen_hopkins")
for _p in [_proj_root, _hopkins_dir]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from imaging.aerial import working_stride
from mo.B_spline_mo.bspline import ClosedCubicBSpline
from mo.B_spline_mo.mask_model import BSplineMask
from mo.B_spline_mo.optimizer import _save_image
from mo.B_spline_mo.polygon_ft import mask_spectrum_from_curves
from mo.nsga_mo.encoding import init_curves_from_target
from mo.nsga_mo.optimizer import optimize_mask_nsga
from optics.cache import compute_socks_from_source
from optics.source import SourceConfig as HopkinsSourceConfig
from ret_loss import EdgeTarget, extract_edges_general
from ret_loss.loss import _build_t_samples

from .config import NewNSGASMOConfig
from .source_solver import (
    build_source_encoder,
    optimize_source_ga,
    seed_genes_from_source,
    source_freq_to_source_grid,
)


def _resolve_path(path_str: str) -> str:
    if os.path.isabs(path_str):
        return path_str
    return os.path.join(_proj_root, path_str)


class NewNSGASMO:

    def __init__(self, config: NewNSGASMOConfig, device: torch.device):
        self.config = config
        self.device = device
        self.target: Optional[Tensor] = None
        self.edge_target = None
        self.grids: Optional[Dict] = None
        self.encoder = None
        self.seed_genes: Optional[Tensor] = None
        self.best_genes: Optional[Tensor] = None
        self.source_freq: Optional[Tensor] = None
        self.source_grid: Optional[Tensor] = None
        self.init_source_grid: Optional[Tensor] = None
        self.mask_ctrl: List[Tensor] = []
        self.mask_model = None
        self.socs0 = None
        self.socs2 = None
        self.history: List[Dict] = []


    def initialize(self, target: Tensor, source_path: Optional[str] = None) -> None:
        cfg = self.config
        torch.manual_seed(int(cfg.seed))
        self.target = target
        self.grids, self.encoder = build_source_encoder(cfg.so, self.device)

        src_path = _resolve_path(source_path or cfg.init_source_path)
        self.seed_genes = seed_genes_from_source(
            src_path, self.encoder, self.grids, cfg.so, self.device,
        )
        self.best_genes = self.seed_genes.detach().clone()

        self.edge_target = extract_edges_general(
            target, num_points=cfg.pw.num_points, device=self.device,
        )

        curves, _curves_data = init_curves_from_target(
            target, cfg.mo, self.device,
        )
        self.mask_ctrl = [
            c.ctrl_pts.detach().to(self.device).clone() for c in curves
        ]
        self.mask_model = self._build_mask_model()

        self.source_freq = self.encoder.decode(self.best_genes).detach()
        self.source_grid = source_freq_to_source_grid(self.source_freq, self.grids)
        self.init_source_grid = self.source_grid.detach().clone()
        self._refresh_socs()

    def _build_mask_model(self):
        cfg = self.config
        H, W = self.target.shape
        curves = [ClosedCubicBSpline(p.detach().clone()) for p in self.mask_ctrl]
        return BSplineMask(
            curves, H, W, cfg.mo.pixel_size_nm, cfg.mo.wavelength_nm,
            cfg.mo.na, cfg.mo.freq_margin, cfg.mo.samples_per_segment,
        ).to(self.device)

    def _refresh_socs(self) -> None:
        cfg = self.config
        hop = HopkinsSourceConfig(
            wavelength_nm=cfg.wavelength_nm, na=cfg.na, n_medium=cfg.n_medium,
        )
        self.socs0 = compute_socks_from_source(
            self.source_freq, hop,
            fx=self.grids["fx"], fy=self.grids["fy"],
            N_f=self.grids["N_f"], df=self.grids["ds"],
            n_kernels=cfg.n_kernels_socs0, tcc_type="tcc0", device=self.device,
        )
        self.socs2 = compute_socks_from_source(
            self.source_freq, hop,
            fx=self.grids["fx"], fy=self.grids["fy"],
            N_f=self.grids["N_f"], df=self.grids["ds"],
            n_kernels=cfg.n_kernels_socs2, tcc_type="tcc2", device=self.device,
        )


    def step(self) -> Dict[str, float]:
        cfg = self.config
        H, W = self.target.shape
        t_start = time.time()

        stride = working_stride(
            H, W, cfg.mo.pixel_size_nm, cfg.mo.working_pixel_nm,
        )
        pixel_c = cfg.mo.pixel_size_nm * stride
        h, w = H // stride, W // stride

        curves = [ClosedCubicBSpline(p, _clone=False) for p in self.mask_ctrl]
        with torch.no_grad():
            mask_spectrum = mask_spectrum_from_curves(
                curves, h, w, pixel_c, cfg.mo.wavelength_nm, cfg.mo.na,
                cfg.mo.freq_margin, cfg.mo.samples_per_segment,
            )
        edge_c = EdgeTarget(
            positions=self.edge_target.positions / float(stride),
            normals=self.edge_target.normals, H=h, W=w,
        )
        t_samples = _build_t_samples(
            cfg.pw.max_search_nm, pixel_c, cfg.pw.K_samples, self.device,
        )
        t_so = time.time()
        best_genes, best_fitness, ga_history = optimize_source_ga(
            mask_spectrum, pixel_c, edge_c, t_samples,
            cfg.so, self.grids, self.encoder, self.device,
            seed_genes=self.best_genes,
        )
        t_so = time.time() - t_so

        self.best_genes = best_genes.detach().clone()
        self.source_freq = self.encoder.decode(self.best_genes).detach()
        self.source_grid = source_freq_to_source_grid(self.source_freq, self.grids)

        t_mo = time.time()
        self._refresh_socs()
        model, mo_history = optimize_mask_nsga(
            self.socs0, self.socs2, self.target, cfg.mo, self.device,
            edge_target=self.edge_target, init_curves=self.mask_ctrl,
        )
        self.mask_model = model
        self.mask_ctrl = [
            c.ctrl_pts.detach().clone() for c in model.curves
        ]
        t_mo = time.time() - t_mo

        source_l1 = float(
            (self.source_grid - self.init_source_grid).abs().sum().item()
        )
        return {
            "so_best_fitness": float(best_fitness),
            "so_generations": len(ga_history),
            "mo_best_obj_sum": float(mo_history[-1]["best_obj_sum"]),
            "mo_initial_obj_sum": float(mo_history[0]["best_obj_sum"]),
            "source_l1_vs_init": source_l1,
            "t_so_s": t_so,
            "t_mo_s": t_mo,
            "t_total_s": time.time() - t_start,
        }


    def run(self):
        cfg = self.config
        print(f"\n{'=' * 60}")
        print(f"New NSGA SMO (GA-SO + NSGA-II MO): {cfg.n_outer_iters} outer iterations")
        print(f"  SO: GA pop={cfg.so.population_size}, "
              f"gens={cfg.so.n_generations}, N_r={cfg.so.N_r}, N_theta={cfg.so.N_theta}")
        print(f"  MO: NSGA-II pop={cfg.mo.population_size}, "
              f"gens={cfg.mo.n_generations}, n_ctrl_pts={cfg.mo.n_ctrl_pts}")
        print(f"  N_s={cfg.N_s}, PW: {cfg.pw.n_conditions} conditions")
        print(f"{'=' * 60}\n")

        t_run = time.time()
        for k in range(cfg.n_outer_iters):
            metrics = self.step()
            metrics["outer_iter"] = k
            self.history.append(metrics)
            if k == 0 or (k + 1) % max(int(cfg.log_interval), 1) == 0:
                print(
                    f"  [{k + 1:4d}/{cfg.n_outer_iters}] "
                    f"GA_best={metrics['so_best_fitness']:.2f} "
                    f"MO_obj={metrics['mo_best_obj_sum']:.4f} "
                    f"src_L1={metrics['source_l1_vs_init']:.3f} "
                    f"t_so={metrics['t_so_s']:.1f}s t_mo={metrics['t_mo_s']:.1f}s"
                )
        elapsed = time.time() - t_run
        print(f"\nNew NSGA SMO finished in {elapsed:.1f}s ({elapsed / 60:.1f} min)")
        if cfg.save_dir:
            self._save_final()
        return self.source_grid, self.mask_model, self.history


    def _save_final(self) -> None:
        out = Path(self.config.save_dir)
        out.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            source_np = self.source_grid.detach().float().cpu().numpy()
            mask_np = self.mask_model.render_mask()
        _save_image(source_np, out / "source_final.png", "Source", "inferno")
        np.savetxt(
            out / "source_final.csv", source_np, delimiter=",", fmt="%.10e",
        )
        _save_image(mask_np, out / "mask_final.png", "Mask", "gray")
        with open(out / "history.json", "w") as handle:
            json.dump(self.history, handle, indent=2)
        print(f"Results saved to: {self.config.save_dir}")
