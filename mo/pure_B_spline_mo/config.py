
from dataclasses import dataclass
from typing import Optional, Tuple

from mo.B_spline_mo.config import BSplineMOConfig


@dataclass
class PureBSplineMOConfig(BSplineMOConfig):

    use_ctm_init: bool = False
    n_srafs: int = 0
    use_distance_constraint: bool = False

    condition_weights: Optional[Tuple[float, ...]] = None

    def __post_init__(self):
        if self.use_ctm_init:
            raise ValueError("pure_B_spline_mo does not use CTM initialization")
        if self.n_srafs:
            raise ValueError(
                "pure_B_spline_mo optimizes main features only (n_srafs must be 0)"
            )
        if self.use_distance_constraint:
            raise ValueError(
                "pure_B_spline_mo does not use the curve distance constraint"
            )
        if self.condition_weights is not None:
            n_expected = len(self.pw.doses) * len(self.pw.defocuses_nm)
            if len(self.condition_weights) != n_expected:
                raise ValueError(
                    f"condition_weights has {len(self.condition_weights)} entries, "
                    f"expected {n_expected} = {len(self.pw.doses)} doses x "
                    f"{len(self.pw.defocuses_nm)} defocuses"
                )
