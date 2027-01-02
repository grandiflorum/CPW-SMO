from dataclasses import dataclass, field
from typing import List, Tuple

@dataclass
class PWConfig:

    doses: List[float] = field(default_factory=lambda: [0.88, 0.92, 0.96, 1.00, 1.04, 1.08, 1.12])
    defocuses_nm: List[float] = field(default_factory=lambda: [0.0, 30.0, 60.0, 90.0, 120.0])

    tau: float = 10.0
    epe_vio_nm: float = 6.0

    num_points: int = 500
    max_search_nm: float = 60.0

    use_pattern_softmax: bool = True
    pattern_softmax_alpha: float = 0.5

    w_epe_margin: float = 0.1

    corner_angle_deg: float = 60.0
    metric_corner_exclude_nm: float = 10.0

    K_samples: int = 81

    mse_weight: float = 5e-1

    grad_scale: float = 500.0


    @property
    def n_conditions(self) -> int:
        return len(self.doses) * len(self.defocuses_nm)

    @property
    def process_conditions(self) -> List[Tuple[float, float]]:
        return [(d, z) for d in self.doses for z in self.defocuses_nm]

    def flat_doses(self) -> List[float]:
        return [d for d in self.doses for _ in self.defocuses_nm]

    def flat_defocuses(self) -> List[float]:
        return [z for _ in self.doses for z in self.defocuses_nm]
