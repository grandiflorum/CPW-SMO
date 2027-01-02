
from typing import List, Optional, Tuple
import sys
import os

import torch
from torch import Tensor

_proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_hopkins_dir = os.path.join(_proj_root, "lithosim", "gen_hopkins")
for _p in (_proj_root, _hopkins_dir):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from optics.source import SourceConfig, build_hopkins_grids, find_nearest_valid_Ns
from optics.socs import SOCKernels
from imaging.aerial import compute_intensity, compute_aerial_image
from imaging.resist import sigmoid_threshold

from .doe import DOEPhase, DOEConfig, build_input_field
from .config import SOConfig
from .symmetry import (
    fill_quadrant_to_full, accumulate_quadrant_gradient, wrap_phase, symmetrize_source,
)
from .adjoint import compute_adjoint_source_gradient
from .loss import multi_condition_loss

from ret_loss import epe_pw_loss_so, EdgeTarget


class DOEPhaseOptimizer:

    def __init__(
        self,
        config: SOConfig,
        device: Optional[torch.device] = None,
        seed: Optional[int] = None,
    ):
        self.config = config
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        print(f"[DOEPhaseOptimizer] device: {self.device}")

        _dg = config.doe_grid_size if config.doe_grid_size is not None else config.N_s
        doe_config = DOEConfig(
            doe_grid_size=_dg,
            sigma_max=config.sigma_max,
            input_type=config.doe_input_type,
            input_waist=config.doe_input_waist,
        )
        self.doe = DOEPhase(doe_config, device=self.device)

        M = _dg // 2 if _dg % 2 == 0 else _dg // 2 + 1
        if seed is None:
            phase_init = torch.rand(M, M, device=self.device)
        else:
            generator = torch.Generator().manual_seed(int(seed))
            phase_init = torch.rand(M, M, generator=generator).to(self.device)
        self.phase_q1 = torch.nn.Parameter(phase_init * (2.0 * torch.pi))
        self._sync_full_phase()

        self.src_config = SourceConfig(
            wavelength_nm=config.wavelength_nm,
            na=config.na,
            n_medium=config.n_medium,
            sigma_max=config.sigma_max,
            N_s=config.N_s,
        )

        _N_s = config.N_s
        if _N_s is None and config.freq_grid_size is not None:
            _N_s = find_nearest_valid_Ns(config.sigma_max, config.freq_grid_size // 2 + 1)

        (
            self.src_fx, self.src_fy,
            self.fx_hop, self.fy_hop,
            self.N_s, self.N_f, self.ds,
        ) = build_hopkins_grids(_N_s, config.sigma_max, self.device)

        self.optimizer = torch.optim.Adam([self.phase_q1], lr=config.learning_rate)

        self.socs0: Optional[SOCKernels] = None
        self.socs2: Optional[SOCKernels] = None
        self.source: Optional[Tensor] = None

        self.dose_list = [d for d in config.pw.doses for _ in config.pw.defocuses_nm]
        self.defocus_list = [z for _ in config.pw.doses for z in config.pw.defocuses_nm]

        self.edge_target: Optional[EdgeTarget] = None

        self.target_resist: Optional[Tensor] = None

    def _sync_full_phase(self):
        with torch.no_grad():
            self.doe.phase = fill_quadrant_to_full(self.phase_q1.data)

    def _build_analytical_target(self, sigma_in: float, sigma_out: float) -> Tensor:
        r = torch.sqrt(self.fx_hop ** 2 + self.fy_hop ** 2)
        target = ((r >= sigma_in) & (r <= sigma_out)).float()
        target = target * (r <= 1.0).float()
        df = self.ds
        t_sum = target.sum() * (df ** 2)
        if t_sum > 0:
            target = target / t_sum
        return target

    def init_from_target_source(
        self,
        target_source_path: str = "init_source.npy",
        n_steps: int = 200,
        lr: float = 0.1,
        verbose: bool = True,
    ):
        from .source_io import load_source_on_hopkins

        full_path = target_source_path
        if not os.path.isabs(full_path):
            full_path = os.path.join(_proj_root, full_path)
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Target source not found: {full_path}")

        target = load_source_on_hopkins(
            full_path, self.fx_hop, self.fy_hop, self.config.sigma_max, self.device,
        )
        df = self.ds
        t_sum = target.sum() * (df ** 2)
        if t_sum > 0:
            target = target / t_sum

        if verbose:
            print(f"[init] Target: {target_source_path}  →  {target.shape[0]}×{target.shape[1]} Hopkins grid")
            print(f"       ∫S dfdg = {target.sum() * df**2:.4f}")

        opt_init = torch.optim.Adam([self.phase_q1], lr=lr)
        report_every = max(1, n_steps // 5)

        for step in range(n_steps):
            opt_init.zero_grad()
            source_raw = self.forward_source()
            source = symmetrize_source(source_raw)
            loss = ((source - target) ** 2).mean()
            loss.backward()
            opt_init.step()
            with torch.no_grad():
                self.phase_q1.data = wrap_phase(self.phase_q1.data)
            self._sync_full_phase()
            if verbose and (step + 1) % report_every == 0:
                print(f"  [init] step {step+1:4d}/{n_steps}  mse={loss.item():.6f}")

        self.optimizer = torch.optim.Adam([self.phase_q1], lr=self.config.learning_rate)
        if verbose:
            print("[init] Complete, optimiser reset.")

    def forward_source(self) -> Tensor:
        phase_full = fill_quadrant_to_full(self.phase_q1)
        self.doe.phase = phase_full
        return self.doe.get_source_on_grid(
            self.fx_hop, self.fy_hop, N_f=self.N_f, df=self.ds,
        )

    def forward_source_true(self) -> Tensor:
        phase_full = fill_quadrant_to_full(self.phase_q1)
        self.doe.phase = phase_full
        s_raw = self.doe.forward()

        r2 = self.doe.fx_doe ** 2 + self.doe.fy_doe ** 2
        s_raw = s_raw * (r2 <= 1.0).float()

        total = s_raw.sum() * (self.ds ** 2)
        if total > 0:
            s_raw = s_raw / total
        return s_raw

    def compute_frozen_socs(self, source: Tensor) -> Tuple[SOCKernels, SOCKernels]:
        src_detached = source.detach()

        from optics.cache import compute_socks_from_source

        socs0 = compute_socks_from_source(
            src_detached, self.src_config,
            fx=self.fx_hop, fy=self.fy_hop, N_f=self.N_f, df=self.ds,
            n_kernels=self.config.n_kernels_socs0,
            tcc_type="tcc0", device=self.device,
        )
        socs2 = compute_socks_from_source(
            src_detached, self.src_config,
            fx=self.fx_hop, fy=self.fy_hop, N_f=self.N_f, df=self.ds,
            n_kernels=self.config.n_kernels_socs2,
            tcc_type="tcc2", device=self.device,
        )
        socs0.eigenvalues = socs0.eigenvalues.detach().requires_grad_(False)
        socs0.eigenfunctions = socs0.eigenfunctions.detach().requires_grad_(False)
        socs2.eigenvalues = socs2.eigenvalues.detach().requires_grad_(False)
        socs2.eigenfunctions = socs2.eigenfunctions.detach().requires_grad_(False)

        return socs0, socs2

    def forward(
        self,
        mask_spectrum: Tensor,
        pixel_size_nm: float,
        target_resist: Tensor,
    ) -> Tuple[Tensor, List[Tensor], Tensor, Tensor]:
        wavelength = self.src_config.wavelength_nm
        na = self.src_config.na

        source_raw = self.forward_source()
        source = symmetrize_source(source_raw)
        self.source = source

        self.socs0, self.socs2 = self.compute_frozen_socs(source)

        I0 = compute_intensity(
            mask_spectrum, self.socs0, pixel_size_nm, wavelength, na,
        )
        I2 = compute_intensity(
            mask_spectrum, self.socs2, pixel_size_nm, wavelength, na,
        )

        aerial_images = []
        resist_preds = []
        for dose_c, z_c in zip(self.dose_list, self.defocus_list):
            I_c = compute_aerial_image(I0, I2, dose_ratio=dose_c, defocus_nm=z_c)
            aerial_images.append(I_c)
            R_c = sigmoid_threshold(
                I_c,
                threshold=self.config.resist_threshold,
                steepness=self.config.resist_steepness,
            )
            resist_preds.append(R_c)

        if self.edge_target is not None:
            loss, dL_dI0, dL_dI2 = epe_pw_loss_so(
                aerial_images,
                self.dose_list,
                self.defocus_list,
                self.edge_target,
                threshold=self.config.resist_threshold,
                tau=self.config.pw.tau,
                epe_vio_nm=self.config.pw.epe_vio_nm,
                pixel_size_nm=pixel_size_nm,
                max_search_nm=self.config.pw.max_search_nm,
                grad_scale=self.config.pw.grad_scale,
                target=self.target_resist,
                mse_weight=self.config.pw.mse_weight,
                resist_steepness=self.config.resist_steepness,
            )
        else:
            loss, dL_dI0, dL_dI2 = multi_condition_loss(
                resist_preds,
                target_resist,
                self.dose_list,
                self.defocus_list,
                steepness=self.config.resist_steepness,
            )

        return loss, resist_preds, I0, I2, dL_dI0, dL_dI2

    def backward_adjoint(
        self,
        dL_dI0: Tensor,
        dL_dI2: Tensor,
        mask_spectrum: Tensor,
        pixel_size_nm: float,
    ):
        dL_dS_sym = compute_adjoint_source_gradient(
            dL_dI0, dL_dI2, mask_spectrum, pixel_size_nm,
            self.fx_hop, self.fy_hop,
            self.config.wavelength_nm, self.config.na, self.config.n_medium,
            sigma_max=self.config.sigma_max,
            batch_size=self.config.adjoint_batch_size,
        )

        dL_dS_raw = symmetrize_source(dL_dS_sym)

        self.source.backward(gradient=dL_dS_raw)

        if self.phase_q1.grad is None:
            raise RuntimeError(
                "No gradient on phase_q1 after adjoint backward. "
                "The DOE→Source autograd chain may be broken."
            )

    def step(
        self,
        mask_spectrum: Tensor,
        pixel_size_nm: float,
        target_resist: Tensor,
    ) -> Tuple[float, List[Tensor]]:
        self.optimizer.zero_grad()

        loss, resist_preds, I0, I2, dL_dI0, dL_dI2 = self.forward(
            mask_spectrum, pixel_size_nm, target_resist,
        )

        self.backward_adjoint(dL_dI0, dL_dI2, mask_spectrum, pixel_size_nm)

        self.optimizer.step()

        with torch.no_grad():
            self.phase_q1.data = wrap_phase(self.phase_q1.data)
        self._sync_full_phase()

        return loss.item(), resist_preds
