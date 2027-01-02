
from dataclasses import dataclass, field

from ret_loss.config import PWConfig


@dataclass
class NSGAMOConfig:

    wavelength_nm: float = 193.0
    na: float = 1.35
    n_medium: float = 1.414

    N_s: int = 65
    n_kernels_socs0: int = 128
    n_kernels_socs2: int = 64

    pixel_size_nm: float = 1.0
    working_pixel_nm: float = 4.0
    freq_margin: float = 0.002

    n_ctrl_pts: int = 120
    samples_per_segment: int = 6
    max_disp_nm: float = 20.0
    init_noise_nm: float = 4.0
    init_bias_nm: float = 4.0

    pw: PWConfig = field(default_factory=PWConfig)
    resist_threshold: float = 0.225
    resist_steepness: float = 50.0
    loss_resist_steepness: float = 20.0

    population_size: int = 12
    n_generations: int = 5
    tournament_size: int = 2
    crossover_rate: float = 0.9
    eta_c: float = 15.0
    eta_m: float = 20.0
    p_mut_max: float = 0.30
    p_mut_min: float = 0.02
    sigma_mut_max_nm: float = 10.0
    sigma_mut_min_nm: float = 0.5
    decay_rate: float = 2.0

    seed: int = 0
    save_dir: str = ""
    log_interval: int = 1

    def __post_init__(self):
        if self.N_s % 2 != 1:
            raise ValueError(f"N_s must be odd, got {self.N_s}")
        if self.population_size < 2 or self.population_size % 2 != 0:
            raise ValueError(
                "population_size must be an even integer >= 2, "
                f"got {self.population_size}"
            )
        if self.n_generations < 0:
            raise ValueError(f"n_generations must be >= 0, got {self.n_generations}")
        if self.max_disp_nm <= 0:
            raise ValueError(f"max_disp_nm must be positive, got {self.max_disp_nm}")

    @property
    def n_conditions(self) -> int:
        return self.pw.n_conditions

    @property
    def process_conditions(self):
        return self.pw.process_conditions
