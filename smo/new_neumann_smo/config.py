
from dataclasses import dataclass, field

from so.doe_so.config import SOConfig
from mo.pure_B_spline_mo.config import PureBSplineMOConfig


@dataclass
class NewNeumannSMOConfig:

    so: SOConfig = field(default_factory=SOConfig)
    mo: PureBSplineMOConfig = field(default_factory=PureBSplineMOConfig)

    neumann_terms: int = 5
    auto_tune_alpha: bool = True
    alpha_safety_factor: float = 1.5
    power_iter_steps: int = 5

    n_outer_iters: int = 30
    lr_source: float = 0.01
    lower_iterations: int = 200

    hvp_eps_nm: float = 0.05

    adjoint_batch_size: int = 16

    save_dir: str = "./results/new_neumann_smo/"
    init_source_path: str = "init_source.npy"
    init_source_steps: int = 500
    save_interval: int = 1
    log_interval: int = 1

    cold_start_lower: bool = False

    def __post_init__(self):
        if self.so.N_s != self.mo.N_s:
            raise ValueError(
                f"so.N_s ({self.so.N_s}) must equal mo.N_s ({self.mo.N_s})"
            )
        if self.neumann_terms < 1:
            raise ValueError(f"neumann_terms must be >= 1, got {self.neumann_terms}")
        if self.so.N_s % 2 != 1:
            raise ValueError(f"N_s must be odd, got {self.so.N_s}")


    @property
    def wavelength_nm(self) -> float: return self.so.wavelength_nm

    @property
    def na(self) -> float: return self.so.na

    @property
    def n_medium(self) -> float: return self.so.n_medium

    @property
    def sigma_max(self) -> float: return self.so.sigma_max

    @property
    def N_s(self) -> int: return self.so.N_s

    @property
    def n_kernels_socs0(self) -> int: return self.so.n_kernels_socs0

    @property
    def n_kernels_socs2(self) -> int: return self.so.n_kernels_socs2

    @property
    def pixel_size_nm(self) -> float: return self.mo.pixel_size_nm

    @property
    def resist_threshold(self) -> float: return self.mo.resist_threshold

    @property
    def resist_steepness(self) -> float: return self.so.resist_steepness

    @property
    def loss_resist_steepness(self) -> float: return self.mo.loss_resist_steepness

    @property
    def pw(self): return self.mo.pw
