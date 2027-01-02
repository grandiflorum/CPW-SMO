from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ret_loss.config import PWConfig

@dataclass
class SOConfig:

    wavelength_nm: float = 193.0
    na: float = 1.35
    n_medium: float = 1.414

    doe_grid_size: Optional[int] = None
    sigma_max: float = 1.0
    doe_input_type: str = "uniform"
    doe_input_waist: float = 0.8

    freq_grid_size: int = 129
    N_s: int = 65

    n_kernels_socs0: int = 128
    n_kernels_socs2: int = 64

    mask_path: str = "img/mask/K25.png"

    pw: PWConfig = field(default_factory=PWConfig)

    process_conditions: Optional[List[Tuple[float, float]]] = None

    def __post_init__(self):
        _doe_grid = self.doe_grid_size if self.doe_grid_size is not None else self.N_s
        if _doe_grid % 2 == 1 and _doe_grid % 4 != 1:
            raise ValueError(
                f"an odd DOE grid must be 1 mod 4 so its quadrant N // 2 + 1 is odd "
                f"and mirrors back to N; got doe_grid_size={self.doe_grid_size!r}, "
                f"N_s={self.N_s} → DOE grid {_doe_grid}.  Use 65/49/33, or set an "
                f"even doe_grid_size."
            )
        if self.process_conditions is not None:
            seen_d = {}
            seen_z = {}
            for d, z in self.process_conditions:
                if d not in seen_d:
                    seen_d[d] = None
                if z not in seen_z:
                    seen_z[z] = None
            self.pw.doses = list(seen_d.keys())
            self.pw.defocuses_nm = list(seen_z.keys())
        self.process_conditions = self.pw.process_conditions

    learning_rate: float = 0.01
    n_iterations: int = 200

    resist_threshold: float = 0.225
    resist_steepness: float = 50.0

    target_sigma_in: float = 0.68
    target_sigma_out: float = 0.83

    adjoint_batch_size: int = 64

    log_interval: int = 10
    save_interval: int = 10
