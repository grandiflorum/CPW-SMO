
from typing import List, Tuple
import math
import torch
from torch import Tensor



def init_population(
    n_individuals: int,
    n_genes: int,
    device: torch.device = None,
    strategy: str = "random",
    N_r: int = 12,
    N_theta: int = 12,
    seed_genes: Tensor = None,
) -> Tensor:
    device = device or torch.device("cpu")

    if strategy == "random":
        pop = 0.05 + 0.90 * torch.rand(n_individuals, n_genes, device=device)

    elif strategy == "annular":
        pop = _init_annular_diverse(n_individuals, N_r, N_theta, device)

    elif strategy == "seeded":
        if seed_genes is None:
            raise ValueError("seed_genes required for 'seeded' strategy")
        seed = seed_genes.to(device=device, dtype=torch.float32)
        pop = torch.zeros(n_individuals, n_genes, device=device)
        pop[0] = seed
        for i in range(1, n_individuals):
            noise = torch.randn(n_genes, device=device) * 0.15
            pop[i] = (seed + noise).clamp(0.0, 1.0)

    else:
        raise ValueError(f"Unknown init strategy: {strategy}")

    return pop.to(torch.float32)


def _init_annular_diverse(
    n_individuals: int,
    N_r: int,
    N_theta: int,
    device: torch.device,
) -> Tensor:
    n_genes = N_r * N_theta
    pop = torch.zeros(n_individuals, n_genes, device=device)

    for i in range(n_individuals):
        genes_2d = torch.zeros(N_r, N_theta, device=device)
        pattern = torch.randint(0, 4, (1,)).item()

        if pattern == 0:
            centre_r = torch.randint(N_r // 2, N_r - 1, (1,)).item()
            width = max(1, torch.randint(1, N_r // 3, (1,)).item())
            for r in range(N_r):
                dist = abs(r - centre_r)
                val = max(0.0, 1.0 - dist / width) * (0.5 + 0.5 * torch.rand(1).item())
                genes_2d[r, :] = val

        elif pattern == 1:
            cutoff = torch.randint(N_r // 3, N_r, (1,)).item()
            for r in range(N_r):
                val = 1.0 - r / cutoff if r < cutoff else 0.05 * torch.rand(1).item()
                genes_2d[r, :] = max(0.0, val)

        elif pattern == 2:
            pole_r = torch.randint(N_r // 3, N_r - 1, (1,)).item()
            for r in range(N_r):
                if r == pole_r:
                    for a in range(N_theta):
                        angle = a * (math.pi / 2.0) / N_theta
                        if abs(angle - math.pi / 4.0) < math.pi / 12.0:
                            genes_2d[r, a] = 0.8 + 0.2 * torch.rand(1).item()
                        else:
                            genes_2d[r, a] = 0.1 * torch.rand(1).item()
                else:
                    genes_2d[r, :] = 0.1 * torch.rand(1).item()

        else:
            genes_2d = 0.05 + 0.90 * torch.rand(N_r, N_theta, device=device)

        pop[i] = genes_2d.reshape(-1)

    return pop



def tournament_select(
    fitness: Tensor,
    tournament_size: int = 3,
) -> Tensor:
    N = fitness.shape[0]
    device = fitness.device

    candidates = torch.randint(0, N, (N, tournament_size), device=device)

    cand_fitness = fitness[candidates]

    best_in_tournament = cand_fitness.argmax(dim=1)

    selected = candidates[torch.arange(N, device=device), best_in_tournament]

    return selected



def arithmetic_crossover(
    parents: Tensor,
    crossover_rate: float = 0.80,
    alpha: float = 0.2,
) -> Tensor:
    N, G = parents.shape
    if N % 2 != 0:
        raise ValueError(f"Population size must be even, got {N}")
    device = parents.device

    p1 = parents[0::2]
    p2 = parents[1::2]
    half = N // 2

    a = (torch.rand(half, G, device=device) * (1.0 + 2.0 * alpha) - alpha)

    do_cross = torch.rand(half, G, device=device) < crossover_rate

    child1 = torch.where(do_cross, a * p1 + (1.0 - a) * p2, p1)
    child2 = torch.where(do_cross, (1.0 - a) * p1 + a * p2, p2)

    children = torch.empty(N, G, device=device)
    children[0::2] = child1
    children[1::2] = child2

    return children



def gaussian_mutation(
    population: Tensor,
    p_mut: float,
    sigma_mut: float,
) -> Tensor:
    mask = torch.rand_like(population) < p_mut
    noise = torch.randn_like(population) * sigma_mut
    return population + mask * noise



def compute_diversity(fitness: Tensor) -> float:
    denom = fitness.abs().mean()
    if denom < 1e-10:
        return 0.0
    return (fitness.std() / denom).item()



def step_generation(
    population: Tensor,
    fitness: Tensor,
    config,
    generation: int,
    diversity_history: List[float],
) -> Tuple[Tensor, float, float, List[float]]:
    N, G = population.shape
    device = population.device
    t = generation
    T = max(config.n_generations, 1)
    frac = 1.0 - t / T
    decay = config.decay_rate

    p_mut = config.p_mut_min + (config.p_mut_max - config.p_mut_min) * (frac ** decay)
    sigma_mut = config.sigma_mut_min + (config.sigma_mut_max - config.sigma_mut_min) * (frac ** decay)

    div = compute_diversity(fitness)
    diversity_history.append(div)
    if len(diversity_history) > config.diversity_patience:
        diversity_history = diversity_history[-config.diversity_patience:]
    if (
        len(diversity_history) >= config.diversity_patience
        and all(d < config.diversity_threshold for d in diversity_history)
    ):
        p_mut *= config.diversity_boost_factor
        sigma_mut *= config.diversity_boost_factor

    _, elite_idx = torch.topk(fitness, config.n_elite)
    elite = population[elite_idx].clone()

    parent_idx = tournament_select(fitness, config.tournament_size)
    parents = population[parent_idx]

    offspring = arithmetic_crossover(parents, config.crossover_rate, config.blx_alpha)

    offspring = gaussian_mutation(offspring, p_mut, sigma_mut)

    offspring[:config.n_elite] = elite

    return offspring, p_mut, sigma_mut, diversity_history
