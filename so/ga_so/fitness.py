
import os
import sys

import torch
import torch.nn.functional as F
from torch import Tensor

_proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_hopkins_root = os.path.join(_proj_root, "lithosim", "gen_hopkins")
for _p in (_proj_root, _hopkins_root):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from optics.source import SourceConfig
from imaging.aerial import compute_intensity, compute_aerial_image
from ret_loss.implicit_epe import ImplicitEPE
from ret_loss.edge_target import EdgeTarget


@torch.no_grad()
def compute_fitness_population(
    population: Tensor,
    encoder,
    fx: Tensor,
    fy: Tensor,
    ds: float,
    config,
    mask_spectrum: Tensor,
    pixel_size_nm: float,
    edge_target: EdgeTarget,
    t_samples: Tensor,
    device: torch.device,
    verbose: bool = False,
) -> Tensor:
    N = population.shape[0]
    fitness = torch.empty(N, device=device)

    C = config.pw.n_conditions
    positions = edge_target.positions
    normals = edge_target.normals
    threshold = config.resist_threshold
    max_search_nm = config.pw.max_search_nm
    tau = config.pw.tau
    epe_vio_nm = config.pw.epe_vio_nm

    source_config = SourceConfig(
        wavelength_nm=config.wavelength_nm,
        na=config.na,
        n_medium=config.n_medium,
        sigma_max=config.sigma_max,
    )
    N_f = fx.shape[0]

    for i in range(N):
        genes = population[i]

        try:
            source_on_freq = encoder.decode(genes)

            from optics.cache import compute_socks_from_source as _compute_socs

            socs0 = _compute_socs(
                source_on_freq, source_config, fx, fy,
                N_f=N_f, df=ds,
                tcc_type="tcc0", n_kernels=config.n_kernels_socs0,
                device=device,
            )
            socs2 = _compute_socs(
                source_on_freq, source_config, fx, fy,
                N_f=N_f, df=ds,
                tcc_type="tcc2", n_kernels=config.n_kernels_socs2,
                device=device,
            )

            I0 = compute_intensity(
                mask_spectrum, socs0, pixel_size_nm,
                config.wavelength_nm, config.na,
            )
            I2 = compute_intensity(
                mask_spectrum, socs2, pixel_size_nm,
                config.wavelength_nm, config.na,
            )

            total_penalty = torch.tensor(0.0, device=device)
            for dose_c, defocus_c in config.pw.process_conditions:
                I_c = compute_aerial_image(I0, I2, dose_ratio=dose_c, defocus_nm=defocus_c)

                epes_nm = ImplicitEPE.apply(
                    I_c, positions, normals, t_samples,
                    threshold, pixel_size_nm, max_search_nm,
                )

                over_by = torch.abs(epes_nm) - epe_vio_nm
                penalty = F.softplus(tau * over_by).sum()
                total_penalty = total_penalty + penalty

            fitness[i] = -total_penalty.item()

        except Exception as exc:
            if verbose:
                print(f"  [warn] Individual {i}: {exc} — assigning worst fitness")
            fitness[i] = -1e10

        if torch.isnan(fitness[i]) or torch.isinf(fitness[i]):
            fitness[i] = -1e10

    return fitness


@torch.no_grad()
def evaluate_epes(
    source_on_freq: Tensor,
    fx: Tensor,
    fy: Tensor,
    ds: float,
    config,
    mask_spectrum: Tensor,
    pixel_size_nm: float,
    edge_target: EdgeTarget,
    t_samples: Tensor,
    device: torch.device,
) -> dict:
    source_config = SourceConfig(
        wavelength_nm=config.wavelength_nm,
        na=config.na,
        n_medium=config.n_medium,
        sigma_max=config.sigma_max,
    )
    N_f = fx.shape[0]
    device = device or source_on_freq.device

    from optics.cache import compute_socks_from_source as _compute_socs

    socs0 = _compute_socs(
        source_on_freq, source_config, fx, fy,
        N_f=N_f, df=ds,
        tcc_type="tcc0", n_kernels=config.n_kernels_socs0,
        device=device,
    )
    socs2 = _compute_socs(
        source_on_freq, source_config, fx, fy,
        N_f=N_f, df=ds,
        tcc_type="tcc2", n_kernels=config.n_kernels_socs2,
        device=device,
    )

    I0 = compute_intensity(
        mask_spectrum, socs0, pixel_size_nm,
        config.wavelength_nm, config.na,
    )
    I2 = compute_intensity(
        mask_spectrum, socs2, pixel_size_nm,
        config.wavelength_nm, config.na,
    )

    C = config.pw.n_conditions
    N_eval = edge_target.num_points
    epes_all = torch.zeros(C, N_eval, device=device)
    mean_abs = torch.zeros(C, device=device)
    max_abs = torch.zeros(C, device=device)
    per_condition = []

    for c, (dose_c, defocus_c) in enumerate(config.pw.process_conditions):
        I_c = compute_aerial_image(I0, I2, dose_ratio=dose_c, defocus_nm=defocus_c)
        epes_nm = ImplicitEPE.apply(
            I_c, edge_target.positions, edge_target.normals, t_samples,
            config.resist_threshold, pixel_size_nm, config.pw.max_search_nm,
        )
        epes_all[c] = epes_nm
        mean_abs[c] = epes_nm.abs().mean()
        max_abs[c] = epes_nm.abs().max()
        per_condition.append((
            dose_c, defocus_c,
            mean_abs[c].item(), max_abs[c].item(),
        ))

    worst_epe = max_abs.max().item()

    return {
        "epes_nm": epes_all,
        "mean_abs_epe": mean_abs,
        "max_abs_epe": max_abs,
        "worst_epe_nm": worst_epe,
        "per_condition": per_condition,
    }
