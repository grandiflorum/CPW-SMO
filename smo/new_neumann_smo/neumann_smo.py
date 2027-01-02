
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
from so.doe_so.adjoint import compute_adjoint_source_gradient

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

from ret_loss import epe_pw_loss_so, extract_edges_general, EdgeTarget

from .config import NewNeumannSMOConfig
from .lower_solver import solve_lower_level
from .params import (
    curve_shapes,
    pack_control_points,
)
from .hvp import hessian_vector_product, estimate_lambda_max
from .cross_derivative import compute_cross_derivative


class NewNeumannSMO:

    def __init__(self, config: NewNeumannSMOConfig, device: torch.device):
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

        self.alpha: Optional[float] = None

        self.history: List[Dict] = []


    def initialize(
        self,
        target: Tensor,
        source_path: Optional[str] = None,
    ) -> None:
        cfg = self.config
        H, W = target.shape
        self.target = target

        self.so_opt = DOEPhaseOptimizer(cfg.so, device=self.device)

        src_path = source_path or cfg.init_source_path
        print(f"[NewNeumannSMO] Pre-optimising DOE to match: {src_path}")
        self.so_opt.init_from_target_source(
            src_path, n_steps=cfg.init_source_steps, verbose=True,
        )
        self.opt_source = torch.optim.Adam(
            [self.so_opt.phase_q1], lr=cfg.lr_source,
        )
        self.so_opt.optimizer = self.opt_source

        print("[NewNeumannSMO] Extracting target edges...")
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

        if cfg.auto_tune_alpha:
            self._estimate_alpha()

    def _estimate_alpha(self) -> float:
        cfg = self.config
        flat = pack_control_points(self.mask_model, detach=True).detach()
        doses_t, defocuses_t = self._condition_tensors()
        adj_scale = 1.0 / float(self.target.numel())
        lam_max = estimate_lambda_max(
            flat, self.mask_model, self.socs0, self.socs2,
            self.target, self.edge_target, cfg.mo,
            doses_t, defocuses_t,
            n_iters=cfg.power_iter_steps, eps_nm=cfg.hvp_eps_nm,
            loss_scale=adj_scale,
        )
        if lam_max <= 1e-8 or not np.isfinite(lam_max):
            lam_max = 1.0
            print(f"  lambda_max estimate degenerate, using alpha = "
                  f"{cfg.alpha_safety_factor:.1f} (fixed)")
        self.alpha = cfg.alpha_safety_factor / lam_max
        print(f"  Estimated lambda_max ~ {lam_max:.2e}, alpha = {self.alpha:.4f}")
        return lam_max

    def _condition_tensors(self) -> Tuple[Tensor, Tensor]:
        cfg = self.config
        return (
            torch.tensor(cfg.pw.doses, device=self.device, dtype=torch.float32),
            torch.tensor(cfg.pw.defocuses_nm, device=self.device, dtype=torch.float32),
        )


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
            self.device, iterations=cfg.lower_iterations, verbose=False,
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
            compute_intensity(M_coarse, self.socs0, pixel,
                              cfg.mo.wavelength_nm, cfg.mo.na),
            H, W,
        )
        I2 = fourier_upsample(
            compute_intensity(M_coarse, self.socs2, pixel,
                              cfg.mo.wavelength_nm, cfg.mo.na),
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


    def _direct_gradient(
        self,
        mask_spectrum: Tensor,
        dL_dI0: Tensor,
        dL_dI2: Tensor,
        stride: int,
    ) -> Tensor:
        cfg = self.config
        self.opt_source.zero_grad()
        source_raw = self.so_opt.forward_source()
        source_sym = symmetrize_source(source_raw)
        self.so_opt.source = source_sym

        with torch.no_grad():
            dL_dS_sym = compute_adjoint_source_gradient(
                dL_dI0, dL_dI2, mask_spectrum,
                cfg.mo.pixel_size_nm,
                self.so_opt.fx_hop, self.so_opt.fy_hop,
                cfg.wavelength_nm, cfg.na, cfg.n_medium,
                cfg.sigma_max,
                batch_size=cfg.adjoint_batch_size,
                stride=stride,
            )
        dL_dS_raw = symmetrize_source(dL_dS_sym)
        self.so_opt.source.backward(gradient=dL_dS_raw)
        return self.so_opt.phase_q1.grad.clone()

    def _grad_theta_f(
        self, I0: Tensor, I2: Tensor, dL_dI0: Tensor, dL_dI2: Tensor,
    ) -> Tensor:
        loss_lin = (I0 * dL_dI0).sum() + (I2 * dL_dI2).sum()
        params = [c.ctrl_pts for c in self.mask_model.curves]
        grads = torch.autograd.grad(loss_lin, params, allow_unused=False)
        return torch.cat([g.reshape(-1) for g in grads])


    def _compute_hypergradient(
        self,
        I0: Tensor,
        I2: Tensor,
        mask_spectrum: Tensor,
        dL_dI0: Tensor,
        dL_dI2: Tensor,
        stride: int,
    ) -> Tuple[Tensor, Dict]:
        cfg = self.config
        H, W = self.target.shape
        diag: Dict = {}

        direct = self._direct_gradient(mask_spectrum, dL_dI0, dL_dI2, stride)
        diag["||dphi_direct||"] = direct.norm().item()

        a_flat = self._grad_theta_f(I0, I2, dL_dI0, dL_dI2).detach()

        if cfg.auto_tune_alpha:
            flat_theta = pack_control_points(self.mask_model, detach=True).detach()
            doses_t, defocuses_t = self._condition_tensors()
            adj_scale = 1.0 / float(H * W)
            lam_max = estimate_lambda_max(
                flat_theta, self.mask_model, self.socs0, self.socs2,
                self.target, self.edge_target, cfg.mo,
                doses_t, defocuses_t,
                n_iters=cfg.power_iter_steps, eps_nm=cfg.hvp_eps_nm,
                loss_scale=adj_scale,
            )
            if lam_max <= 1e-8 or not np.isfinite(lam_max):
                lam_max = 1.0
            self.alpha = cfg.alpha_safety_factor / lam_max
            diag["lambda_max"] = lam_max

        alpha = self.alpha
        diag["alpha"] = alpha

        flat_theta = pack_control_points(self.mask_model, detach=True).detach()
        shapes = curve_shapes(self.mask_model)
        doses_t, defocuses_t = self._condition_tensors()
        adj_scale = 1.0 / float(H * W)

        v = a_flat.clone()
        indirect = torch.zeros_like(direct)
        v_norms = [v.norm().item()]

        for k in range(cfg.neumann_terms):
            self.opt_source.zero_grad()
            p_k = compute_cross_derivative(
                v, self.mask_model, dL_dI0, dL_dI2,
                self.so_opt, cfg.mo, H, W,
                stride=stride, batch_size=cfg.adjoint_batch_size,
            )
            term = alpha * p_k
            if torch.isnan(term).any() or torch.isinf(term).any():
                print(f"  [WARN] cross-derivative term k={k} is NaN/Inf, "
                      f"truncating Neumann series at k={k}")
                break
            indirect = indirect + term

            if k < cfg.neumann_terms - 1:
                hvp = hessian_vector_product(
                    flat_theta, v, shapes, self.mask_model,
                    self.socs0, self.socs2, self.target, self.edge_target,
                    cfg.mo, doses_t, defocuses_t, eps_nm=cfg.hvp_eps_nm,
                    loss_scale=adj_scale,
                )
                v_new = v - alpha * hvp
                if torch.isnan(v_new).any() or torch.isinf(v_new).any():
                    print(f"  [WARN] Neumann vector k={k} is NaN/Inf, "
                          f"truncating series")
                    break
                v = v_new
                v_norms.append(v.norm().item())

        diag["||dphi_indirect||"] = indirect.norm().item()
        diag["v_norms"] = v_norms
        diag["v_decay"] = v_norms[-1] / max(v_norms[0], 1e-10)

        return direct - indirect, diag


    def step(self) -> Dict[str, float]:
        cfg = self.config
        H, W = self.target.shape
        t_start = time.time()

        doses = cfg.pw.flat_doses()
        defocuses = cfg.pw.flat_defocuses()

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

        print("  [lower solve] ", end="", flush=True)
        t_lower = time.time()
        self._lower_solve()
        t_lower = time.time() - t_lower
        print(f"{t_lower:.1f}s")

        self.mask_model.zero_grad(set_to_none=True)
        stride = working_stride(
            H, W, cfg.mo.pixel_size_nm, cfg.mo.working_pixel_nm,
        )
        I0, I2 = self._curves_intensities(self.mask_model, H, W, stride)
        aerials = [
            compute_aerial_image(I0, I2, float(d), float(z))
            for d, z in zip(doses, defocuses)
        ]
        f_loss, dL_dI0, dL_dI2 = epe_pw_loss_so(
            aerials, doses, defocuses, self.edge_target,
            threshold=cfg.mo.resist_threshold,
            tau=cfg.pw.tau,
            epe_vio_nm=cfg.pw.epe_vio_nm,
            pixel_size_nm=cfg.mo.pixel_size_nm,
            max_search_nm=cfg.pw.max_search_nm,
            K=cfg.pw.K_samples,
            grad_scale=1.0,
            target=self.target,
            mse_weight=cfg.pw.mse_weight,
            resist_steepness=cfg.mo.loss_resist_steepness,
            w_epe_margin=cfg.pw.w_epe_margin,
        )
        adj_scale = 1.0 / float(H * W)
        dL_dI0 = dL_dI0 * adj_scale
        dL_dI2 = dL_dI2 * adj_scale
        mask_spectrum = self._full_spectrum(self.mask_model, H, W)

        dphi_total, diag = self._compute_hypergradient(
            I0, I2, mask_spectrum, dL_dI0, dL_dI2, stride,
        )

        self.opt_source.zero_grad()
        self.so_opt.phase_q1.grad = dphi_total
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
                cfg.pw.max_search_nm, cfg.pixel_size_nm, 81, self.device,
            )
            epes_nom = ImplicitEPE.apply(
                aerial_nom, self.edge_target.positions,
                self.edge_target.normals, t_samples,
                cfg.mo.resist_threshold, cfg.pixel_size_nm,
                cfg.pw.max_search_nm,
            )
            mean_abs_epe = epes_nom.abs().mean().item()

        metrics = {
            "f_loss": f_loss.item() if isinstance(f_loss, Tensor) else f_loss,
            "|EPE|_nom": mean_abs_epe,
            "||dphi_direct||": diag["||dphi_direct||"],
            "||dphi_indirect||": diag["||dphi_indirect||"],
            "alpha": diag.get("alpha", self.alpha),
            "lambda_max": diag.get("lambda_max", 0.0),
            "v_decay": diag["v_decay"],
            "t_lower_s": t_lower,
            "t_total_s": elapsed,
        }
        return metrics


    def run(self) -> Tuple[DOEPhaseOptimizer, object, List[Dict]]:
        cfg = self.config
        print(f"\n{'=' * 60}")
        print(f"New Neumann SMO (B-spline): {cfg.n_outer_iters} outer iterations")
        print(f"  Neumann terms K = {cfg.neumann_terms}")
        print(f"  alpha = {self.alpha:.4f} (auto_tune={cfg.auto_tune_alpha})")
        print(f"  lr_source = {cfg.lr_source}")
        print(f"  Lower solve: {cfg.lower_iterations} B-spline iters")
        print(f"  N_s = {cfg.N_s}, PW: {cfg.pw.n_conditions} conditions")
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
                    f"||dphi_dir||={metrics['||dphi_direct||']:.4f} "
                    f"||dphi_ind||={metrics['||dphi_indirect||']:.4f} "
                    f"v_decay={metrics['v_decay']:.4f} "
                    f"alpha={metrics['alpha']:.4f} "
                    f"t_lower={metrics['t_lower_s']:.1f}s "
                    f"t={metrics['t_total_s']:.1f}s"
                )

            if cfg.save_dir and (k == 0 or (k + 1) % cfg.save_interval == 0):
                self._save_intermediate(k)

        elapsed = time.time() - t_run_start
        print(f"\nNew Neumann SMO finished in {elapsed:.1f}s ({elapsed / 60:.1f} min)")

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
