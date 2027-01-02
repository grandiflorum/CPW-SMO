
from dataclasses import dataclass, field
from typing import List

from ret_loss.config import PWConfig


@dataclass
class GAConfig:

    wavelength_nm: float = 193.0
    na: float = 1.35
    n_medium: float = 1.414
    sigma_max: float = 1.0
    N_s: int = 65

    n_kernels_socs0: int = 128
    n_kernels_socs2: int = 64

    mask_path: str = "img/mask/K25.png"

    pw: PWConfig = field(default_factory=PWConfig)

    resist_threshold: float = 0.225
    resist_steepness: float = 50.0

    N_r: int = 16
    N_theta: int = 16

    population_size: int = 64
    n_generations: int = 200

    n_elite: int = 2

    tournament_size: int = 3

    crossover_rate: float = 0.80
    blx_alpha: float = 0.2

    p_mut_max: float = 0.30
    p_mut_min: float = 0.02
    sigma_mut_max: float = 0.15
    sigma_mut_min: float = 0.005
    decay_rate: float = 2.0

    diversity_threshold: float = 0.01
    diversity_patience: int = 3
    diversity_boost_factor: float = 3.0

    init_strategy: str = "random"

    save_dir: str = "./results/ga_so/"
    log_interval: int = 5
    save_interval: int = 20

    @property
    def n_genes(self) -> int:
        return self.N_r * self.N_theta
