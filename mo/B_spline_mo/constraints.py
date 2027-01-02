
from typing import Dict, List, Tuple

import torch
from torch import Tensor

from .bspline import ClosedCubicBSpline


class CurveDistanceConstraint:

    def __init__(
        self,
        curves: List[ClosedCubicBSpline],
        d_min: float,
        n_samples: int = 50,
        alpha: float = 10.0,
        beta: float = 5.0,
        self_d_min: float = 0.0,
        self_samples_per_segment: int = 6,
        self_max_samples: int = 1024,
        self_arc_frac: float = 0.08,
        self_weight: float = 1.0,
    ):
        self.curves = curves
        self.d_min = d_min
        self.n_samples = n_samples
        self.alpha = alpha
        self.beta = beta
        self.multipliers: Dict[Tuple[int, int], float] = {}
        self.rho: float = 10.0
        self.self_d_min = self_d_min
        self.self_samples_per_segment = self_samples_per_segment
        self.self_max_samples = self_max_samples
        self.self_arc_frac = self_arc_frac
        self.self_weight = self_weight
        self.self_violations: Dict[int, float] = {}


    def _sample_curve(self, curve: ClosedCubicBSpline) -> Tensor:
        n_seg = curve.n
        spp = max(1, self.n_samples // n_seg + 1)
        verts = curve.sample_polygon(spp)

        total = verts.shape[0]
        if total <= self.n_samples:
            return verts

        idx = torch.linspace(0, total - 1, self.n_samples,
                             device=verts.device).long()
        return verts[idx]


    def _curve_bbox(self, curve: ClosedCubicBSpline) -> Tuple[float, float, float, float]:
        with torch.no_grad():
            pts = curve.ctrl_pts
            xmin = pts[:, 0].min().item()
            xmax = pts[:, 0].max().item()
            ymin = pts[:, 1].min().item()
            ymax = pts[:, 1].max().item()
        return xmin, xmax, ymin, ymax

    def _bboxes_overlap(
        self,
        bb1: Tuple[float, float, float, float],
        bb2: Tuple[float, float, float, float],
    ) -> bool:
        xmin1, xmax1, ymin1, ymax1 = bb1
        xmin2, xmax2, ymin2, ymax2 = bb2
        m = self.d_min
        return not (
            xmax1 + m < xmin2 - m or xmax2 + m < xmin1 - m
            or ymax1 + m < ymin2 - m or ymax2 + m < ymin1 - m
        )

    def get_active_pairs(self) -> List[Tuple[int, int]]:
        M = len(self.curves)
        if M < 2:
            return []
        bboxes = [self._curve_bbox(c) for c in self.curves]
        pairs = []
        for i in range(M):
            for j in range(i + 1, M):
                if self._bboxes_overlap(bboxes[i], bboxes[j]):
                    pairs.append((i, j))
        return pairs


    def _soft_min_distance(
        self, sa: Tensor, sb: Tensor
    ) -> Tuple[Tensor, Tensor]:
        N = sa.shape[0]
        diff = sa.unsqueeze(1) - sb.unsqueeze(0)
        D = torch.norm(diff, dim=-1)

        neg_alpha_D = -self.alpha * D
        log_sum = torch.logsumexp(neg_alpha_D, dim=(0, 1))
        d_soft = -log_sum / self.alpha

        w = torch.softmax(neg_alpha_D.view(-1), dim=0).view(N, N)

        return d_soft, w


    def _self_samples(self, curve: ClosedCubicBSpline) -> Tensor:
        verts = curve.sample_polygon(self.self_samples_per_segment)
        if verts.shape[0] <= self.self_max_samples:
            return verts
        idx = torch.linspace(
            0, verts.shape[0] - 1, self.self_max_samples, device=verts.device
        ).long()
        return verts[idx]

    def _self_soft_min(self, curve: ClosedCubicBSpline) -> Tensor:
        pts = self._self_samples(curve)
        n = pts.shape[0]
        if n < 8:
            return torch.full((), float("inf"), device=pts.device)

        seg = torch.norm(torch.roll(pts, -1, dims=0) - pts, dim=-1)
        cum = torch.cat([torch.zeros(1, device=pts.device), torch.cumsum(seg, dim=0)])
        total = cum[-1]
        arc = (cum[:n, None] - cum[None, :n]).abs()
        arc = torch.minimum(arc, total - arc)

        dist = torch.norm(pts.unsqueeze(1) - pts.unsqueeze(0), dim=-1)
        masked = torch.where(arc <= self.self_arc_frac * total, torch.inf, dist)
        if bool(torch.isinf(masked).all()):
            return torch.full((), float("inf"), device=pts.device)
        return -torch.logsumexp(-self.alpha * masked, dim=(0, 1)) / self.alpha

    def compute_self_penalty(self) -> Tensor:
        if self.self_d_min <= 0.0:
            return torch.tensor(0.0)

        penalty = torch.tensor(0.0)
        self.self_violations = {}
        for index, curve in enumerate(self.curves):
            d_soft = self._self_soft_min(curve)
            C = torch.nn.functional.softplus(
                self.self_d_min - d_soft, beta=self.beta
            )
            penalty = penalty + self.self_weight * C * C
            self.self_violations[index] = C.detach().item()
        return penalty

    def max_self_violation(self) -> float:
        return max(self.self_violations.values()) if self.self_violations else 0.0


    def compute_violations_and_loss(self) -> Tuple[Tensor, Dict[Tuple[int, int], float]]:
        penalty = self.compute_self_penalty()
        violations: Dict[Tuple[int, int], float] = {}
        if self.d_min <= 0.0:
            return penalty, violations

        for i, j in self.get_active_pairs():
            sa = self._sample_curve(self.curves[i])
            sb = self._sample_curve(self.curves[j])

            d_soft, _ = self._soft_min_distance(sa, sb)

            arg = self.d_min - d_soft
            C = torch.nn.functional.softplus(arg, beta=self.beta)

            mu = self.multipliers.get((i, j), 0.0)

            penalty = penalty + mu * C + 0.5 * self.rho * C * C

            violations[(i, j)] = C.detach().item()

        return penalty, violations


    def update_multipliers(self, violations: Dict[Tuple[int, int], float]):
        for pair, C in violations.items():
            old = self.multipliers.get(pair, 0.0)
            self.multipliers[pair] = max(0.0, old + self.rho * C)

    def increase_penalty(self, factor: float = 1.5):
        self.rho *= factor

    def max_violation(self, violations: Dict[Tuple[int, int], float]) -> float:
        return max(violations.values()) if violations else 0.0

    def convergence_measure(self, violations: Dict[Tuple[int, int], float]) -> float:
        return max(self.max_violation(violations), self.max_self_violation())


def constraint_from_config(curves, config) -> "CurveDistanceConstraint | None":
    if not config.use_distance_constraint:
        return None
    if len(curves) < 2 and config.al_self_d_min_nm <= 0.0:
        return None

    constraint = CurveDistanceConstraint(
        curves,
        d_min=config.al_d_min_nm,
        n_samples=config.al_n_samples,
        alpha=config.al_soft_alpha,
        self_d_min=config.al_self_d_min_nm,
        self_samples_per_segment=config.polygon_samples_per_segment,
        self_arc_frac=config.al_self_arc_frac,
        self_weight=config.al_self_weight,
    )
    constraint.rho = config.al_rho_init
    return constraint


def compute_shape_energy(
    curves, w_tension: float = 0.0, w_bend: float = 0.0
) -> Tensor:
    if w_tension == 0.0 and w_bend == 0.0:
        return torch.tensor(0.0)
    if not curves:
        return torch.tensor(0.0)

    device = curves[0].ctrl_pts.device
    E = torch.tensor(0.0, device=device, dtype=torch.float32)

    for c in curves:
        P = c.ctrl_pts
        n = float(P.shape[0])

        if w_tension != 0.0:
            edges = torch.roll(P, -1, dims=0) - P
            E = E + w_tension * (edges ** 2).sum() / n

        if w_bend != 0.0:
            d2 = torch.roll(P, -1, dims=0) - 2.0 * P + torch.roll(P, 1, dims=0)
            E = E + w_bend * (d2 ** 2).sum() / n

    return E
