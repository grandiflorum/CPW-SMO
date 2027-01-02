
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

_proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_hopkins_dir = os.path.join(_proj_root, "lithosim", "gen_hopkins")
for _p in [_proj_root, _hopkins_dir]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from so.doe_so.doe_optimizer import DOEPhaseOptimizer
from so.doe_so.symmetry import symmetrize_source, wrap_phase
from optics.cache import compute_socks_from_source
from optics.source import SourceConfig as HopkinsSourceConfig
from imaging.aerial import (
    compute_aerial_image,
    compute_intensity,
    fourier_upsample,
    working_stride,
)
from imaging.resist import sigmoid_threshold
from mo.B_spline_mo.polygon_ft import mask_spectrum_from_curves
from mo.B_spline_mo.optimizer import _save_image
from ret_loss import extract_edges_general, EdgeTarget

from .config import NewPAMOOConfig
from .lower_solver import solve_lower_level
from .source_solver import source_gradient_pamoo


class NewPAMOOSMO:

    def __init__(self, config: NewPAMOOConfig, device: torch.device):
        self.config = config
        self.device = device

        self.so_opt: Optional[DOEPhaseOptimizer] = None
        self.edge_target: Optional[EdgeTarget] = None
        self.target: Optional[Tensor] = None
        self.mask_model = None
        self.init_ctrl: List[Tensor] = []
        self.opt_source: Optional[torch.optim.Adam] = None

        self.socs0 = None
        self.socs2 = None
        self.history: List[Dict] = []


    def initialize(self, target: Tensor, source_path: Optional[str] = None) -> None:
        cfg = self.config
        self.target = target

        self.so_opt = DOEPhaseOptimizer(cfg.so, device=self.device)
        src_path = source_path or cfg.init_source_path
        print(f"[NewPAMOOSMO] Pre-optimising DOE to match: {src_path}")
        self.so_opt.init_from_target_source(
            src_path, n_steps=cfg.init_source_steps, verbose=True,
        )
        self.opt_source = torch.optim.Adam(
            [self.so_opt.phase_q1], lr=cfg.lr_source,
        )
        self.so_opt.optimizer = self.opt_source

        print("[NewPAMOOSMO] Extracting target edges...")
        self.edge_target = extract_edges_general(
            target, num_points=cfg.pw.num_points, device=self.device,
        )
        print(f"  {self.edge_target.num_points} evaluation points")
        self.so_opt.edge_target = self.edge_target
        self.so_opt.target_resist = target

        from mo.pure_B_spline_mo.initialization import build_mask_model

        self.mask_model = build_mask_model(target, cfg.mo, self.device)
        self.init_ctrl = [c.ctrl_pts.detach().clone() for c in self.mask_model.curves]
        n_ctrl = sum(c.ctrl_pts.shape[0] for c in self.mask_model.curves)
        print(f"  Main curves: {len(self.mask_model.curves)}, "
              f"control points: {n_ctrl}")

        with torch.no_grad():
            source_raw = self.so_opt.forward_source()
            source_sym = symmetrize_source(source_raw)
        self.socs0, self.socs2 = self.so_opt.compute_frozen_socs(source_sym)

    def _refresh_socs(self) -> Tensor:
        cfg = self.config
        with torch.no_grad():
            source_raw = self.so_opt.forward_source()
            source_sym = symmetrize_source(source_raw)
        hopkins_cfg = HopkinsSourceConfig(
            wavelength_nm=cfg.wavelength_nm,
            na=cfg.na, n_medium=cfg.n_medium,
        )
        self.socs0 = compute_socks_from_source(
            source_sym, hopkins_cfg,
            fx=self.so_opt.fx_hop, fy=self.so_opt.fy_hop,
            N_f=self.so_opt.N_f, df=self.so_opt.ds,
            n_kernels=cfg.n_kernels_socs0,
            tcc_type="tcc0", device=self.device,
        )
        self.socs2 = compute_socks_from_source(
            source_sym, hopkins_cfg,
            fx=self.so_opt.fx_hop, fy=self.so_opt.fy_hop,
            N_f=self.so_opt.N_f, df=self.so_opt.ds,
            n_kernels=cfg.n_kernels_socs2,
            tcc_type="tcc2", device=self.device,
        )
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return source_sym


    def _reset_mask_to_init(self) -> None:
        with torch.no_grad():
            for c, init in zip(self.mask_model.curves, self.init_ctrl):
                c.ctrl_pts.data.copy_(init)

    def _lower_solve(self) -> List[Dict]:
        cfg = self.config
        if cfg.cold_start_lower:
            self._reset_mask_to_init()
        return solve_lower_level(
            self.mask_model, self.socs0, self.socs2,
            self.target, self.edge_target, cfg.mo,
            self.device, iterations=cfg.lower_iterations,
            pamoo_gamma=cfg.pamoo_gamma,
            pamoo_n_iters=cfg.pamoo_n_iters,
            pamoo_blend=cfg.pamoo_mo_blend,
            pamoo_reg_relative=cfg.pamoo_reg_relative,
            pamoo_raw_losses=cfg.pamoo_raw_losses,
            verbose=False,
        )

    def _curves_intensities(
        self, mask_model, H: int, W: int, stride: int,
    ) -> Tuple[Tensor, Tensor]:
        cfg = self.config
        pixel = cfg.mo.pixel_size_nm * stride
        M_coarse = mask_spectrum_from_curves(
            list(mask_model.curves), H // stride, W // stride, pixel,
            cfg.mo.wavelength_nm, cfg.mo.na, cfg.mo.freq_margin,
            cfg.mo.polygon_samples_per_segment,
        )
        I0 = fourier_upsample(
            compute_intensity(
                M_coarse, self.socs0, pixel,
                cfg.mo.wavelength_nm, cfg.mo.na,
            ),
            H, W,
        )
        I2 = fourier_upsample(
            compute_intensity(
                M_coarse, self.socs2, pixel,
                cfg.mo.wavelength_nm, cfg.mo.na,
            ),
            H, W,
        )
        return I0, I2

    def _full_spectrum(self, mask_model, H: int, W: int) -> Tensor:
        cfg = self.config
        with torch.no_grad():
            return mask_spectrum_from_curves(
                list(mask_model.curves), H, W, cfg.mo.pixel_size_nm,
                cfg.mo.wavelength_nm, cfg.mo.na, cfg.mo.freq_margin,
                cfg.mo.polygon_samples_per_segment,
            )


    def step(self) -> Dict[str, float]:
        cfg = self.config
        H, W = self.target.shape
        t_start = time.time()

        doses = cfg.pw.flat_doses()
        defocuses = cfg.pw.flat_defocuses()

        self._refresh_socs()

        print("  [lower solve] ", end="", flush=True)
        t_lower = time.time()
        self._lower_solve()
        t_lower = time.time() - t_lower
        print(f"{t_lower:.1f}s")

        self.mask_model.zero_grad(set_to_none=True)
        stride = working_stride(
            H, W, cfg.mo.pixel_size_nm, cfg.mo.working_pixel_nm,
        )
        with torch.no_grad():
            I0, I2 = self._curves_intensities(self.mask_model, H, W, stride)
        mask_spectrum = self._full_spectrum(self.mask_model, H, W)

        dphi, _weights, diag = source_gradient_pamoo(
            I0, I2, mask_spectrum, self.so_opt, cfg,
            doses, defocuses, self.edge_target, self.target, stride,
        )

        self.opt_source.zero_grad()
        self.so_opt.phase_q1.grad = dphi
        self.opt_source.step()
        with torch.no_grad():
            self.so_opt.phase_q1.data = wrap_phase(self.so_opt.phase_q1.data)
        self.so_opt._sync_full_phase()

        elapsed = time.time() - t_start
        with torch.no_grad():
            aerial_nom = compute_aerial_image(I0, I2, 1.0, 0.0)
            from ret_loss.implicit_epe import ImplicitEPE
            from ret_loss.loss import _build_t_samples

            t_samples = _build_t_samples(
                cfg.pw.max_search_nm, cfg.mo.pixel_size_nm,
                cfg.pw.K_samples, self.device,
            )
            epes_nom = ImplicitEPE.apply(
                aerial_nom, self.edge_target.positions,
                self.edge_target.normals, t_samples,
                cfg.mo.resist_threshold, cfg.mo.pixel_size_nm,
                cfg.pw.max_search_nm,
            )
            mean_abs_epe = float(epes_nom.abs().mean().item())

        return {
            "f_loss": diag["combined_loss"],
            "|EPE|_nom": mean_abs_epe,
            "||dphi||": diag["||dphi||"],
            "weight_entropy": diag["weight_entropy"],
            "pamoo_weights": diag["weights"],
            "t_lower_s": t_lower,
            "t_total_s": elapsed,
        }


    def run(self):
        cfg = self.config
        print(f"\n{'=' * 60}")
        print(f"New PAMOO SMO (B-spline): {cfg.n_outer_iters} outer iterations")
        print(f"  PAMOO gamma={cfg.pamoo_gamma}, n_iters={cfg.pamoo_n_iters}")
        print(f"  lr_source={cfg.lr_source}")
        print(f"  Lower solve: {cfg.lower_iterations} B-spline iters")
        print(f"  N_s={cfg.N_s}, PW: {cfg.pw.n_conditions} conditions")
        print(f"{'=' * 60}\n")

        t_run_start = time.time()
        for k in range(cfg.n_outer_iters):
            metrics = self.step()
            metrics["outer_iter"] = k
            self.history.append(metrics)
            if k == 0 or (k + 1) % cfg.log_interval == 0:
                print(
                    f"  [{k + 1:4d}/{cfg.n_outer_iters}] "
                    f"f={metrics['f_loss']:.4f} "
                    f"|EPE|={metrics['|EPE|_nom']:.2f}nm "
                    f"||dphi||={metrics['||dphi||']:.4f} "
                    f"w_ent={metrics['weight_entropy']:.3f} "
                    f"t_lower={metrics['t_lower_s']:.1f}s "
                    f"t={metrics['t_total_s']:.1f}s"
                )
            if cfg.save_dir and (k == 0 or (k + 1) % cfg.save_interval == 0):
                self._save_intermediate(k)

        elapsed = time.time() - t_run_start
        print(f"\nNew PAMOO SMO finished in {elapsed:.1f}s ({elapsed / 60:.1f} min)")
        if cfg.save_dir:
            self._save_final()
            os.makedirs(cfg.save_dir, exist_ok=True)
            with open(os.path.join(cfg.save_dir, "history.json"), "w") as handle:
                json.dump(self.history, handle, indent=2)
        return self.so_opt, self.mask_model, self.history


    def _save_intermediate(self, iteration: int):
        cfg = self.config
        save_dir = Path(cfg.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        tag = f"iter_{iteration + 1:04d}"

        with torch.no_grad():
            source_true = self.so_opt.forward_source_true().cpu().numpy()
            mask_np = self.mask_model.render_mask()
            H, W = self.target.shape
            stride = working_stride(
                H, W, cfg.mo.pixel_size_nm, cfg.mo.working_pixel_nm,
            )
            I0, I2 = self._curves_intensities(self.mask_model, H, W, stride)
            aerial = compute_aerial_image(I0, I2, 1.0, 0.0)
            resist = sigmoid_threshold(
                aerial, cfg.mo.resist_threshold, cfg.mo.loss_resist_steepness,
            )
            resist_np = resist.cpu().numpy()

        _save_image(source_true, save_dir / f"source_{tag}.png", "Source", "inferno")
        np.savetxt(
            str(save_dir / f"source_{tag}.csv"), source_true,
            delimiter=",", fmt="%.10e",
        )
        _save_image(mask_np, save_dir / f"mask_{tag}.png", "Mask", "gray")
        _save_image(resist_np, save_dir / f"resist_{tag}.png", "Resist", "inferno")

    def _save_final(self):
        cfg = self.config
        self._save_intermediate(cfg.n_outer_iters - 1)
        phase_np = self.so_opt.phase_q1.data.cpu().numpy()
        np.save(os.path.join(cfg.save_dir, "phase_q1_final.npy"), phase_np)
        with torch.no_grad():
            source_true = self.so_opt.forward_source_true().cpu().numpy()
        np.savetxt(
            os.path.join(cfg.save_dir, "source_final.csv"), source_true,
            delimiter=",", fmt="%.10e",
        )
        print(f"Results saved to {cfg.save_dir}")
