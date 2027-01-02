
import time
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from mo.B_spline_mo.bspline import ClosedCubicBSpline
from mo.B_spline_mo.mask_model import BSplineMask
from ret_loss.edge_target import extract_edges_general

from .config import NSGAMOConfig
from .encoding import (
    gene_bounds,
    init_curves_from_target,
    init_population,
    rebuild_curves_from_genes,
    total_genes,
)
from .fitness import evaluate_objectives, prepare_context
from .nsga2 import (
    crowding_distance,
    nondominated_sort,
    polynomial_mutation,
    sbx_crossover,
    select_top_n,
    tournament_select,
)


def optimize_mask_nsga(
    socs0,
    socs2,
    target: Tensor,
    config: NSGAMOConfig,
    device: torch.device,
    *,
    edge_target=None,
    init_curves: Optional[List[Tensor]] = None,
    verbose: bool = False,
) -> Tuple[BSplineMask, List[Dict]]:
    H, W = target.shape
    t_start = time.time()
    if edge_target is None:
        edge_target = extract_edges_general(
            target, num_points=config.pw.num_points, device=device,
        )
    _, curves_data = init_curves_from_target(
        target, config, device, ref_curves=init_curves,
    )
    D = total_genes(curves_data)
    lower, upper = gene_bounds(curves_data, config.max_disp_nm)
    lower, upper = lower.to(device), upper.to(device)

    generator = torch.Generator(device=device).manual_seed(int(config.seed))
    population = init_population(
        D, config.population_size, device, config.init_noise_nm, generator,
        bias_nm=float(getattr(config, "init_bias_nm", 0.0)),
    )
    population = torch.min(torch.max(population, lower), upper)

    context = prepare_context(config, target, edge_target)
    F_mat = evaluate_objectives(population, curves_data, context, socs0, socs2, config)
    fronts, ranks = nondominated_sort(F_mat)
    crowding = crowding_distance(F_mat, fronts)
    scalar = F_mat.sum(dim=1)

    best_idx = int(scalar.argmin().item())
    best_genes = population[best_idx].clone()
    best_obj = float(scalar[best_idx].item())

    history: List[Dict] = []
    T = max(int(config.n_generations), 1)

    def _record(gen: int) -> None:
        rec = {
            "gen": gen,
            "best_obj_sum": float(best_obj),
            "mean_obj_sum": float(F_mat.sum(dim=1).mean().item()),
            "front0_size": int(fronts[0].numel()) if fronts else 0,
            "n_genes": int(D),
            "elapsed_s": time.time() - t_start,
        }
        history.append(rec)
        if verbose and (gen == 0 or gen % max(int(config.log_interval), 1) == 0):
            print(
                f"  [nsga_mo gen {gen:3d}] best={rec['best_obj_sum']:.4f} "
                f"mean={rec['mean_obj_sum']:.4f} F0={rec['front0_size']} "
                f"t={rec['elapsed_s']:.1f}s", flush=True,
            )

    _record(0)

    for gen in range(1, int(config.n_generations) + 1):
        frac = 1.0 - (gen - 1) / T
        p_mut = config.p_mut_min + (config.p_mut_max - config.p_mut_min) * (
            frac ** config.decay_rate
        )
        sigma_mut = config.sigma_mut_min_nm + (
            config.sigma_mut_max_nm - config.sigma_mut_min_nm
        ) * (frac ** config.decay_rate)

        parent_idx = tournament_select(
            ranks, crowding, config.tournament_size,
            scalar_fitness=scalar, generator=generator,
        )
        children = sbx_crossover(
            population[parent_idx], config.crossover_rate, config.eta_c,
            lower, upper, generator,
        )
        children = polynomial_mutation(
            children, p_mut, sigma_mut, config.eta_m,
            lower, upper, generator,
        )
        F_children = evaluate_objectives(
            children, curves_data, context, socs0, socs2, config,
        )
        population, F_mat, fronts, ranks, crowding = select_top_n(
            torch.cat([population, children], dim=0),
            torch.cat([F_mat, F_children], dim=0),
            config.population_size,
        )
        scalar = F_mat.sum(dim=1)
        idx = int(scalar.argmin().item())
        if float(scalar[idx].item()) < best_obj:
            best_obj = float(scalar[idx].item())
            best_genes = population[idx].clone()
        if gen % max(int(config.log_interval), 1) == 0 or gen == config.n_generations:
            _record(gen)

    best_curves = rebuild_curves_from_genes(best_genes, curves_data)
    model = BSplineMask(
        [ClosedCubicBSpline(c.ctrl_pts.detach().clone()) for c in best_curves],
        H, W, config.pixel_size_nm, config.wavelength_nm, config.na,
        config.freq_margin, config.samples_per_segment,
    ).to(device)
    return model, history


def run_optimization(
    config: NSGAMOConfig,
    target: Tensor,
    source_path: str,
    device: torch.device,
) -> Tuple[BSplineMask, List[Dict]]:
    from so.doe_so.source_io import socs_from_png_source

    socs0, socs2 = socs_from_png_source(
        source_path, config,
        config.n_kernels_socs0, config.n_kernels_socs2, device,
        sigma_max=1.0,
    )
    model, history = optimize_mask_nsga(
        socs0, socs2, target, config, device, verbose=True,
    )
    if config.save_dir:
        _save_outputs(config, model, target, socs0, socs2, history, device)
    return model, history


def _save_outputs(config, model, target, socs0, socs2, history, device):
    from imaging.aerial import (
        compute_aerial_image, compute_intensity, fourier_upsample, working_stride,
    )
    from imaging.resist import sigmoid_threshold
    from mo.B_spline_mo.optimizer import _save_image
    from mo.B_spline_mo.polygon_ft import mask_spectrum_from_curves
    import json
    from pathlib import Path

    out = Path(config.save_dir)
    out.mkdir(parents=True, exist_ok=True)
    H, W = target.shape
    stride = working_stride(H, W, config.pixel_size_nm, config.working_pixel_nm)
    pixel = config.pixel_size_nm * stride
    mask_np = model.render_mask()
    _save_image(mask_np, out / "mask_final.png", "Mask", "gray")
    with torch.no_grad():
        spectrum = mask_spectrum_from_curves(
            list(model.curves), H // stride, W // stride, pixel,
            config.wavelength_nm, config.na, config.freq_margin,
            config.samples_per_segment,
        )
        I0 = fourier_upsample(
            compute_intensity(spectrum, socs0, pixel, config.wavelength_nm, config.na),
            H, W,
        )
        I2 = fourier_upsample(
            compute_intensity(spectrum, socs2, pixel, config.wavelength_nm, config.na),
            H, W,
        )
        aerial = compute_aerial_image(I0, I2, 1.0, 0.0)
        resist = sigmoid_threshold(
            aerial, config.resist_threshold, config.resist_steepness,
        )
    _save_image(resist.cpu().numpy(), out / "resist_final.png", "Resist", "inferno")
    _save_image(aerial.cpu().numpy(), out / "aerial_final.png", "Aerial", "inferno")
    _save_image(target.detach().cpu().numpy(), out / "target.png", "Target", "gray")
    with open(out / "history.json", "w") as handle:
        json.dump(history, handle, indent=2)
