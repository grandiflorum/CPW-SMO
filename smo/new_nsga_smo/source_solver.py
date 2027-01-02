
import os
import sys
from typing import Dict, Tuple

import torch
from torch import Tensor

_proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_hopkins_root = os.path.join(_proj_root, "lithosim", "gen_hopkins")
for _p in (_proj_root, _hopkins_root):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from optics.source import build_hopkins_grids
from so.doe_so.source_io import load_source_on_hopkins
from so.ga_so.config import GAConfig
from so.ga_so.encoding import SectorEncoder
from so.ga_so.fitness import compute_fitness_population
from so.ga_so.population import (
    compute_diversity,
    init_population,
    step_generation,
)


def build_source_encoder(
    so_config: GAConfig, device: torch.device,
) -> Tuple[Dict, SectorEncoder]:
    src_fx, src_fy, fx, fy, N_s, N_f, ds = build_hopkins_grids(
        so_config.N_s, so_config.sigma_max, device,
    )
    encoder = SectorEncoder(
        N_s=so_config.N_s,
        N_r=so_config.N_r,
        N_theta=so_config.N_theta,
        sigma_max=so_config.sigma_max,
        device=device,
    )
    grids = {
        "src_fx": src_fx, "src_fy": src_fy,
        "fx": fx, "fy": fy, "N_s": N_s, "N_f": N_f, "ds": ds,
    }
    return grids, encoder


def seed_genes_from_source(
    source_path: str,
    encoder: SectorEncoder,
    grids: Dict,
    so_config: GAConfig,
    device: torch.device,
) -> Tensor:
    source = load_source_on_hopkins(
        str(source_path), grids["src_fx"], grids["src_fy"],
        so_config.sigma_max, device,
    )
    peak = source.max().clamp(min=1e-12)
    return encoder.encode(source / peak).to(device)


def source_freq_to_source_grid(source_freq: Tensor, grids: Dict) -> Tensor:
    N_s = int(grids["N_s"])
    N_f = int(grids["N_f"])
    start = N_f // 2 - N_s // 2
    block = source_freq.detach()[start:start + N_s, start:start + N_s]
    block = block.float().clamp(min=0.0)
    total = block.sum()
    if total > 0:
        block = block / total
    return block


def optimize_source_ga(
    mask_spectrum: Tensor,
    pixel_size_nm: float,
    edge_target,
    t_samples: Tensor,
    so_config: GAConfig,
    grids: Dict,
    encoder: SectorEncoder,
    device: torch.device,
    seed_genes: Tensor,
    verbose: bool = False,
) -> Tuple[Tensor, float, list]:
    fx, fy, ds = grids["fx"], grids["fy"], grids["ds"]
    seed = seed_genes.to(device).float()
    population = init_population(
        n_individuals=int(so_config.population_size),
        n_genes=encoder.n_genes,
        device=device,
        strategy="seeded",
        N_r=so_config.N_r,
        N_theta=so_config.N_theta,
        seed_genes=seed,
    )
    population[0] = seed
    best_genes = seed.clone()
    best_fitness = -float("inf")
    diversity_history = []
    history = []
    n_gens = int(so_config.n_generations)

    for gen in range(n_gens):
        fitness = compute_fitness_population(
            population, encoder, fx, fy, ds, so_config,
            mask_spectrum, pixel_size_nm, edge_target, t_samples, device,
            verbose=False,
        )
        best_idx = int(fitness.argmax().item())
        gen_best = float(fitness[best_idx].item())
        if gen_best > best_fitness:
            best_fitness = gen_best
            best_genes = population[best_idx].clone()
        rec = {
            "gen": gen,
            "best_fitness": gen_best,
            "mean_fitness": float(fitness.mean().item()),
            "diversity": float(compute_diversity(fitness)),
        }
        history.append(rec)
        if verbose and (gen == 0 or gen % max(int(so_config.log_interval), 1) == 0):
            print(
                f"  [ga_so gen {gen:3d}] best={gen_best:.2f} "
                f"mean={rec['mean_fitness']:.2f} div={rec['diversity']:.4f}",
                flush=True,
            )
        if gen + 1 < n_gens:
            population, p_mut, sigma_mut, diversity_history = step_generation(
                population, fitness, so_config, gen, diversity_history,
            )
            rec["p_mut"] = float(p_mut)
            rec["sigma_mut"] = float(sigma_mut)
        else:
            rec["p_mut"] = 0.0
            rec["sigma_mut"] = 0.0

    return best_genes, best_fitness, history
