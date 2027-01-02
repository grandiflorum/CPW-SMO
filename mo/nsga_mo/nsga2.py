
from typing import List, Optional, Tuple

import torch
from torch import Tensor


def nondominated_sort(F: Tensor) -> Tuple[List[Tensor], Tensor]:
    N = F.shape[0]
    if N == 0:
        return [], torch.empty(0, dtype=torch.long, device=F.device)

    not_worse = (F.unsqueeze(1) <= F.unsqueeze(0)).all(dim=2)
    strictly_better = (F.unsqueeze(1) < F.unsqueeze(0)).any(dim=2)
    dominates = not_worse & strictly_better

    n_p = dominates.sum(dim=0)
    S_p: List[List[int]] = [
        torch.where(dominates[i])[0].tolist() for i in range(N)
    ]

    fronts: List[Tensor] = []
    ranks = torch.full((N,), -1, dtype=torch.long, device=F.device)
    front = torch.where(n_p == 0)[0]
    if front.numel() == 0:
        front = torch.arange(N, device=F.device)
    fronts.append(front)
    ranks[front] = 0

    fi = 0
    while fi < len(fronts):
        nxt: List[int] = []
        for i in fronts[fi].tolist():
            for j in S_p[i]:
                n_p[j] -= 1
                if n_p[j] == 0:
                    nxt.append(j)
        if nxt:
            t = torch.tensor(nxt, dtype=torch.long, device=F.device)
            fronts.append(t)
            ranks[t] = fi + 1
        fi += 1
    return fronts, ranks


def crowding_distance(F: Tensor, fronts: List[Tensor]) -> Tensor:
    N, M = F.shape
    crowding = torch.zeros(N, dtype=torch.float32, device=F.device)
    for front in fronts:
        if front.numel() <= 2:
            crowding[front] = float("inf")
            continue
        F_f = F[front]
        for m in range(M):
            f_m = F_f[:, m]
            order = torch.argsort(f_m)
            f_sorted = f_m[order]
            f_min, f_max = f_sorted[0], f_sorted[-1]
            if f_max == f_min:
                continue
            sf = front[order]
            crowding[sf[0]] = float("inf")
            crowding[sf[-1]] = float("inf")
            crowding[sf[1:-1]] += (
                f_sorted[2:] - f_sorted[:-2]
            ) / (f_max - f_min)
    return crowding


def tournament_select(
    ranks: Tensor,
    crowding: Tensor,
    tournament_size: int = 2,
    scalar_fitness: Optional[Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    N = ranks.shape[0]
    device = ranks.device
    candidates = torch.randint(
        0, N, (N, tournament_size), device=device, generator=generator
    )
    cand_ranks = ranks[candidates]
    min_rank = cand_ranks.min(dim=1, keepdim=True).values
    is_best_rank = cand_ranks == min_rank
    if scalar_fitness is not None:
        cand_sums = scalar_fitness[candidates]
        lo = cand_sums.min(dim=1, keepdim=True).values
        hi = cand_sums.max(dim=1, keepdim=True).values
        norm_sum = (cand_sums - lo) / (hi - lo).clamp(min=1e-8)
        score = (1.0 - norm_sum) + crowding[candidates] * 1e-8
    else:
        score = crowding[candidates]
    score = torch.where(
        is_best_rank, score, torch.full_like(score, float("-inf"))
    )
    best = score.argmax(dim=1)
    return candidates[torch.arange(N, device=device), best]


def sbx_crossover(
    parents: Tensor,
    crossover_rate: float,
    eta_c: float,
    lower: Tensor,
    upper: Tensor,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    N, D = parents.shape
    if N % 2 != 0:
        raise ValueError(f"population size must be even for SBX, got {N}")
    device = parents.device
    p1, p2 = parents[0::2], parents[1::2]
    half = N // 2
    rand = lambda shape: torch.rand(
        shape, device=device, generator=generator
    )
    u = rand((half, D))
    beta = torch.where(
        u <= 0.5,
        (2.0 * u).pow(1.0 / (eta_c + 1.0)),
        (1.0 / (2.0 * (1.0 - u))).pow(1.0 / (eta_c + 1.0)),
    )
    c1 = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2)
    c2 = 0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2)
    do_cross = rand((half, D)) < crossover_rate
    c1 = torch.where(do_cross, c1, p1)
    c2 = torch.where(do_cross, c2, p2)
    children = torch.empty(N, D, device=device, dtype=parents.dtype)
    children[0::2] = c1
    children[1::2] = c2
    return torch.min(torch.max(children, lower), upper)


def polynomial_mutation(
    population: Tensor,
    p_mut: float,
    sigma_mut: float,
    eta_m: float,
    lower: Tensor,
    upper: Tensor,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    N, D = population.shape
    device = population.device
    mask = torch.rand(
        (N, D), device=device, generator=generator
    ) < p_mut
    r = torch.rand((N, D), device=device, generator=generator)
    delta = torch.where(
        r < 0.5,
        (2.0 * r).pow(1.0 / (eta_m + 1.0)) - 1.0,
        1.0 - (2.0 * (1.0 - r)).pow(1.0 / (eta_m + 1.0)),
    )
    mutated = population + mask.float() * delta * float(sigma_mut)
    return torch.min(torch.max(mutated, lower), upper)


def select_top_n(
    P_merged: Tensor,
    F_merged: Tensor,
    N: int,
) -> Tuple[Tensor, Tensor, List[Tensor], Tensor, Tensor]:
    fronts, _ = nondominated_sort(F_merged)
    crowding = crowding_distance(F_merged, fronts)
    scalar = F_merged.sum(dim=1)

    selected: List[Tensor] = []
    n_sel = 0
    for front in fronts:
        if n_sel + front.numel() <= N:
            selected.append(front)
            n_sel += front.numel()
        else:
            rem = N - n_sel
            if rem > 0:
                order = torch.argsort(scalar[front])
                selected.append(front[order[:rem]])
            break
    idx = torch.cat(selected)
    P_new = P_merged[idx]
    F_new = F_merged[idx]
    fronts_new, ranks_new = nondominated_sort(F_new)
    crowding_new = crowding_distance(F_new, fronts_new)
    return P_new, F_new, fronts_new, ranks_new, crowding_new
